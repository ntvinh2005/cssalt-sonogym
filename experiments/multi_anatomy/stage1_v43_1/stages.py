"""Single-case optimization repair, task addition and full training sweep."""
import sys
from .tiny import *
from .common import *


def reference(c):
    return score.verified_arrays(BLUE/'artifacts/stage1-model-b-v17-20261211/evaluation'/f'{c}.npz','reference_sha256')[0]


def trace(actor,pose):
    origin,basis=score.measured_frame(pose)
    local=(actor['xyz']-origin)@basis
    group,part=actor['group'],actor['part']
    sac=actor['measured_sacrum']
    gaps=[]
    if len(sac):
        edge=np.quantile(local[sac,0],.90)
        for j in np.unique(group[group>=0]):
            ix=np.flatnonzero(group==j)
            sp=ix[part[ix]==2]
            z=np.median(local[sp if len(sp)>=5 else ix,0])
            gaps.append([float(z-edge),float(np.average(actor['anchor'][ix,1],weights=actor['score'][ix])),
                         int(actor['levels'][ix].max())])
    return dict(accepted=int(actor['raw_count']),measured=len(group),sacrum=len(sac),
                candidate_sacrum=int(((part==3)&(actor['anchor'][:,0]>=.5)).sum()),
                groups=len(np.unique(group[group>=0])),unassigned=int((group<0).sum()),
                gap_evidence_level=gaps,numbered=int((actor['levels']>0).sum()))


def substitutions(actor,pose,ref):
    # Evaluator-only interventions on matched measured points. Never called on test.
    from scipy.spatial import cKDTree
    d,i=cKDTree(ref['xyz']).query(actor['xyz'])
    origin,basis=score.measured_frame(pose)
    local=(actor['xyz']-origin)@basis
    part=np.where(d<=2,ref['part'][i],4)
    level=np.where((d<=2)&(part<3),ref['owner'][i],0)
    sac=np.flatnonzero(part==3)
    side=score.laterality(local,part,sac)
    g=score.ordered_groups(local,part,actor['relation'],actor['score'])
    g=score.exclusive_sap(local,part,side,g)
    observed=score.sacrum(local,part,actor['anchor'][:,0],actor['lane'])
    correct=np.where(level>0,level,-1)
    results={}
    for key,groups,anchor,adj in [('parts',g,observed,actor['anchor'][:,1]),
        ('groups',correct,observed,actor['anchor'][:,1]),('attachment',correct,sac,level==5),
        ('numbering',correct,sac,level==5)]:
        levels=level if key=='numbering' else score.number_groups(local,part,groups,anchor,adj,actor['score'])
        ok=score.evidence(dict(actor,part=part,side=side),levels,ref)[2]
        results[key]=int((ok&(ref['part']<3)).sum())
    return results


def assess(bank,c,net,role='fit'):
    assert c in bank.roster(0,role)
    score.readout=model.readout
    a=score.infer(bank,c,net.eval(),'cuda')
    ref=reference(c)
    ev=score.evidence(a,a['levels'],ref)
    row=score.tally(a,a['levels'],ref,ev)[0]['lumbar']
    diag=trace(a,bank.public(c)[1])
    if role=='fit':
        diag['oracle']=substitutions(a,bank.public(c)[1],ref)
    return row,diag


def training():
    bank,state=setup('stages')
    net=model.Refiner('C').to(DEV)
    net.wide.load_state_dict(state)
    c,windows,cnt=freeze(bank,net)
    assert json.loads((ROOT/'tiny-private.json').read_text())==dict(case=c,indices=[x[-1] for x in windows])
    stats={'revision':os.environ['REV']}
    rng=np.random.default_rng(43043)
    order=[]
    for i in range(1200):
        weights=cnt[:,i//2%4]
        order.append(int(rng.integers(len(cnt))) if i%2 else int(rng.choice(len(cnt),p=weights/weights.sum())))
    # Repeated natural slots and balanced slots, decay to avoid catastrophic inter-window interference.
    for task,steps in [('decay',1200),('conditional',1200),('relation',400),('anchor',400)]:
        if task=='conditional' and stats['decay']['pass']:
            continue
        if task in ('decay','conditional'):
            net.load_state_dict(torch.load(ROOT/'balanced.pt',weights_only=True))
        lr=.0003 if task in ('decay','conditional') else .0001
        opt=torch.optim.AdamW(net.parameters(),lr=lr,weight_decay=.0001)
        schedule=torch.optim.lr_scheduler.CosineAnnealingLR(opt,steps)
        curve=[]
        counts=Counter()
        for step,i in enumerate(order[:steps],1):
            opt.zero_grad(set_to_none=True)
            item=windows[i]
            _,_,t,p,w,y,u,_=item
            o=cached(net,item)
            loss=balanced.balanced_part_loss(o,t,p)
            if task=='conditional':
                z=o['part'][u]
                fg=y[u]<4
                loss=loss+F.binary_cross_entropy_with_logits(z[:,4]-z[:,:4].logsumexp(1),(~fg).float())
                if fg.any():
                    loss=loss+F.cross_entropy(z[fg,:4],y[u][fg])
            if task in ('relation','anchor'):
                terms=simterms(o,t,p,w)
                loss=loss+terms['relation']
                if task=='anchor':
                    loss=loss+terms['anchor']
                counts.update(pairs(o,t,p,w))
            loss.backward()
            grad=float(torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True))
            opt.step()
            schedule.step()
            if step%200==0:
                result=test(net,windows)
                curve.append(dict(step=step,grad=grad,**result))
                print(task,step,result['all']['f1'])
        path=ROOT/(task+'.pt')
        torch.save(net.state_dict(),path)
        passed=min(result['all']['f1'][:4])>=(.95 if task in ('decay','conditional') else 1e-10)
        stats[task]={'curve':curve,'pairs':counts,'pass':passed,'hash':rt.digest(path),'exposure':cnt[order[:steps]].sum(0).tolist()}
        save(ROOT/'stages.json',stats)
        if task!='decay' and not passed:
            return
    row,diag=assess(bank,c,net)
    stats.update(lumbar=row,trace=diag)
    print('SWEEP',row,diag)
    save(ROOT/'stages.json',stats)

if __name__=='__main__':
    training()
