"""Shared-schedule fitting and inner sweep selection. No outer scoring in this module."""
import time, sys, math
from .stages import *
from .common import *
from .tiny import *
from ..stage1_v43.simulation import train as base

def grade(bank,fold,net,old=False):
    net.eval()
    score.readout=model.legacy.readout if old else model.readout
    total=Counter()
    cm=np.zeros((5,5),dtype=int)
    with torch.no_grad():
        for c in bank.roster(fold,'validation'):
            a=score.infer(bank,c,net,'cuda')
            ref=reference(c)
            ev=score.evidence(a,a['levels'],ref)
            row=score.tally(a,a['levels'],ref,ev)[0]['lumbar']
            total.update(row)
            total.update(anchors=int(a['anchor_valid']),sweeps=1,accepted=int(a['raw_count']),numbered=int((a['levels']>0).sum()))
            # Include missing support as a miss in the fixed-domain semantic recall.
            pred=np.where(ev[0],a['part'][ev[-1].clip(min=0)],4) if len(a['xyz']) else np.full(len(ev[0]),4)
            cm+=np.bincount(5*ref['part'].astype(int)+pred,minlength=25).reshape(5,5)
    m=metrics(cm)
    total.pop('old')
    return dict(counts=dict(total),classes=m,macro=float(np.mean(m['f1'][:4])),
        eligible=bool(total['joint']>0 and all(m['pred'][i]>0 for i in range(4) if m['support'][i])))


def train(bank,state,fold,seed,arm,limits,root):
    root.mkdir(exist_ok=True,parents=True)
    torch.manual_seed(seed+1009*fold)
    net=model.Refiner('E' if arm=='pool' else 'F',k=1 if arm=='K1' else 3).to(DEV)
    net.wide.load_state_dict(state)
    # V43 E froze Wide. In this joint comparison only the spatial mixer changes.
    if arm == "pool":
        net.wide.requires_grad_(True)
    assert all(p.requires_grad for p in net.wide.parameters())
    opt=rt.optimizer(net,'mixed_f')
    other=[p for name,p in net.named_parameters() if not name.startswith('wide.')]
    wide=list(net.wide.parameters())
    cfg=json.loads(score.PROTOCOL.read_text())['simulation']
    plan,_=base.plan(bank,fold,seed,400,8,4,False)
    # Use the same random stream across arms with stratified window centers.
    rng=np.random.default_rng(seed+1009*fold)
    cases=bank.roster(fold,'fit')
    slots={}
    for case in cases:
        n=bank.frame_count(case)
        p=bank.window(fold,case,np.arange(n))['part']
        for i in range(4):
            count=(p==i).sum(axis=1)
            slots[case,i]=np.flatnonzero(count>0)
    choices=[]
    for i in range(3200):
        batch=[]
        for j in range(4):
            c=cases[int(rng.integers(len(cases)))]
            subset=slots[c,(i+j)%4]
            center=rng.choice(subset) if len(subset) and i%2==0 else rng.integers(bank.frame_count(c))
            batch.append((c,int(center)))
        choices.append(batch)
    save(root/'trace.json',choices)
    rows=[]
    start=0
    curve=[]
    trace=dict(revision=os.environ['REV'],seed=seed,fold=fold,arm=arm,trace=rt.digest(root/'trace.json'),
               curve=curve,checkpoints=rows,gradients=[])
    for end in limits:
        if end==160:
            schedule=torch.optim.lr_scheduler.LambdaLR(opt,lambda i:rt.rate(i,640))
        if start>=640:
            for pg in opt.param_groups:
                pg['lr']=pg['initial_lr']*.25
            schedule=torch.optim.lr_scheduler.CosineAnnealingLR(opt,end-start)
        tick=time.monotonic()
        net.train()
        counts=Counter()
        running=Counter()
        for step in range(start,end):
            opt.zero_grad(set_to_none=True)
            for j,item in enumerate(choices[step]):
                a=rt.sim_batch(bank,fold,item,16,DEV)
                with torch.autocast('cuda',dtype=torch.bfloat16):
                    o=net(a['image'],a['origin'].float(),a['basis'].float(),view_id=a['lane'])
                targets=[a[key].long() for key in ('target','part','owner')]
                terms=simterms(o,*targets)
                if j==0 and step in (start,end-1):
                    for key in base.TERMS:
                        grads=torch.autograd.grad(terms[key],[net.wide.depth.weight,net.encode[0].weight],retain_graph=True,allow_unused=True)
                        trace['gradients'].append([step,key,*[float(g.norm()) if g is not None else 0. for g in grads]])
                with torch.no_grad():
                    y,u,_=labels(o,targets[0],targets[1])
                    counts.update({str(i):int(v) for i,v in enumerate(torch.bincount(y[u],minlength=5).tolist())})
                    counts.update(pairs(o,*targets))
                    running.update({key:float(terms[key])/4 for key in base.TERMS})
                anatomy=sum(terms[k] for k in base.TERMS[1:])/4
                if arm=='G':
                    anatomy.backward(inputs=other,retain_graph=True)
                    assert all(p.grad is None for p in wide) if j==0 else True
                    (terms['surface']/4).backward()
                else:
                    (anatomy+terms['surface']/4).backward()
            grad=float(torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True))
            opt.step()
            schedule.step()
            if (step+1)%40==0:
                curve.append(dict(step=step+1,losses={k:v/40 for k,v in running.items()},grad=grad,lr=schedule.get_last_lr()))
                running.clear()
        checkpoint=root/f'step-{end}.pt'
        torch.save(net.state_dict(),checkpoint)
        seconds=time.monotonic()-tick
        result=grade(bank,fold,net)
        row=dict(step=end,hash=rt.digest(checkpoint),seconds=seconds,exposures=dict(counts),**result)
        rows.append(row)
        print('INNER',arm,seed,fold,end,row['counts']['joint'],row['macro'],row['classes']['pred'],row['eligible'])
        trace['selection']=max(rows,key=lambda r:(r['counts']['joint'],r['macro'],-r['step']))['step']
        save(root/'summary.json',trace)
        start=end
        if end>=640 and len(rows)>1:
            prev=rows[-2]
            if not row['eligible'] or row['counts']['joint']-prev['counts']['joint']<.01*row['counts']['den'] or row['macro']<=prev['macro']:
                break
    return trace


def pilot():
    gate=json.loads((ROOT/'stages.json').read_text())
    assert gate['lumbar']['joint']>0 and gate['anchor']['pairs']['l5_links']>0 and gate['anchor']['pass']
    bank,state=setup('stability')
    path=OLD/'repair/balanced/seed-43043/fold-0/F/selected.pt'
    score.verified(path,json.loads(path.with_name('completed.json').read_text())['selected_sha256'])
    old=model.legacy.SonoFormer('F').to(DEV)
    data=torch.load(path,map_location='cpu',weights_only=True)
    old.load_state_dict(data['model'])
    result=grade(bank,0,old,True)
    save(ROOT/'inner-control.json',dict(result,hash=rt.digest(path),epoch=data['selection']['epoch']))
    print('CONTROL',result['counts']['joint'],result['macro'])
    train(bank,state,0,43043,'F',[160,640,1600,3200],ROOT/'sim/43043/0/F')

if __name__=='__main__':
    pilot()
