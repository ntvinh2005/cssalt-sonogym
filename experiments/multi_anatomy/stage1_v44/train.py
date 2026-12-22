"""One simulation recipe. Checkpoint atomically and reuse only authenticated training ancestors."""
from collections import Counter
from pathlib import Path
import inspect,sys,json,os,time,math
import torch
import numpy as np
from . import network,data
from .data import ROOT,SHARED,Expanded,DEV,rt,digest,verified,save,cover
from ..stage1_v43_1 import simulation as old
from ..stage1_v43_1.common import simterms,score,ARGS
from ..stage1_v43_1.tiny import labels,pairs

V431=SHARED/'cssalt-sonogym-v43-1/artifacts/stage1-v43-1'
PHASE=Path(__file__).parent
SEED=43043
infer_original=score.infer

def setup(tag):
    torch.set_num_threads(2)
    torch.backends.mha.set_fastpath_enabled(False)
    bank=Expanded()
    assert bank.seal==(ROOT/'manifest.sha256').read_text().split()[0]
    sources=[Path(inspect.getfile(m)) for m in (network,data,old,score,rt,simterms,network.residual,network.WideSurfaceUNet)]
    sources+=list(PHASE.glob('*.py'))
    save(ROOT/f"{tag}-{os.environ['SLURM_JOB_ID']}.json",dict(revision=os.environ['REV'],manifest=bank.seal,
         torch=torch.__version__,code={str(p):digest(p) for p in sources},gpu=torch.cuda.get_device_name()))
    return bank


def start(bank,fold):
    rt.checkpoint(ARGS,bank,fold)
    src=V431/'sim/43043'/str(fold)/'F'
    meta=json.loads((src/'summary.json').read_text())
    assert meta['fold']==fold and meta['seed']==43043 and meta['arm']=='F'
    verified(src/'trace.json',meta['trace'])
    fit={c for row in json.loads((src/'trace.json').read_text()) for c,i in row}
    assert fit==set(bank.roster(fold))-set(bank.extra)
    chosen=max(meta['checkpoints'],key=lambda x:(x['counts']['joint'],x['macro'],-x['step']))
    assert chosen['step']==meta['selection']
    path=src/f"step-{chosen['step']}.pt"
    verified(path,chosen['hash'])
    weights=torch.load(path,map_location='cpu',weights_only=True)
    net=network.MT()
    net.wide.load_state_dict({k[5:]:v for k,v in weights.items() if k.startswith('wide.')})
    return net.to(DEV),chosen['hash']


@torch.no_grad()
def infer(bank,c,net,device):
    net.eval()
    score.cover=cover
    score.readout=network.readout
    with torch.autocast('cuda',dtype=torch.bfloat16):
        net.memory=net.prepare(bank.summary(c))
    try:
        actor=infer_original(bank,c,net,device)
        assert len(actor['surface'])==bank.frame_count(c)
        assert np.isin(actor['levels'],np.arange(6)).all()
        assert actor['anchor_valid'] or not np.any(actor['levels'])
        return actor
    finally:
        net.memory=None


def sampler(bank,fold,n,seed):
    rng=np.random.default_rng(seed)
    roster=bank.roster(fold)
    keys={}
    for c in roster:
        part=bank._labels(c)['part']
        for k in range(4):
            keys[c,k]=np.flatnonzero((part==k).any(1))
    seq=[]
    while len(seq)<n:
        for c in rng.permutation(roster).tolist():
            indices=keys[c,len(seq)%4]
            a,b=rng.integers(bank.frame_count(c),size=2)
            if len(indices):
                a=rng.choice(indices)
            seq.append((c,int(a),int(b)))
    return seq[:n]


def simulator(net,bank,fold,batch,counts,parity=False):
    c,a,b=batch
    assert c in bank.roster(fold)
    memory=net.prepare(bank.summary(c))
    pieces=[]
    for center in [a,b]:
        ix=bank.context_indices(c,center,local=32,overview=0)
        sample=bank.window(fold,c,ix)
        image,origin,basis,view,t,p,w=[torch.as_tensor(sample[k],device=DEV) for k in
            ['image','origin','basis','lane','target','part','owner']]
        o=net(image,origin.float(),basis.float(),view_id=view,memory=memory)
        if parity:
            with torch.no_grad():
                raw=net.wide(image).float().softmax(1)
                torch.testing.assert_close(o['probability'],raw,atol=1e-6,rtol=0)
                r,m,z=network.readout(o)
                R,M,Z=network.readout(dict(o,probability=raw))
                assert torch.equal(r,R) and torch.equal((m>=.45)&(m>z),(M>=.45)&(M>Z))
                assert np.all(np.isin(sample['owner'],np.arange(6)))
        terms=simterms(o,t.long(),p.long(),w.long())
        y,u,_=labels(o,t,p)
        exposure=torch.bincount(y[u],minlength=5).tolist()
        counts.update({str(i):int(v) for i,v in enumerate(exposure)})
        if parity:
            counts.update(pairs(o,t,p,w))
        pieces.append(torch.stack([terms[k] for k in ('surface','part','relation','anchor')]))
    counts['memory_tokens']+=int((~memory[2]).sum())
    counts['memory_frames']+=int(bank.frame_count(c))
    return torch.stack(pieces).mean(0)


def schedule(i,n=3200):
    if i>=n:
        return .05+.20*(1+math.cos(math.pi*(i-n)/n))/2
    return .05+.95*rt.rate(i,n)


def persist(path,record):
    tmp=path.with_suffix('.tmp')
    torch.save(record,tmp)
    tmp.replace(path)


def fit(bank,fold):
    dest=ROOT/'sim'/str(fold)
    dest.mkdir(exist_ok=True,parents=True)
    if (dest/'completed.json').exists():
        return
    seed=SEED+1009*fold
    torch.manual_seed(seed)
    net,initial=start(bank,fold)
    opt=rt.optimizer(net,'mixed_f')
    batches=sampler(bank,fold,6400,seed)
    save(dest/'trace.json',batches)
    seal=dict(manifest=bank.seal,fold=fold,seed=seed,initial=initial,trace=digest(dest/'trace.json'),
        protocol=digest(PHASE/'protocol.json'),network=digest(PHASE/'network.py'))
    step=0
    path=dest/'resume.pt'
    rows=[]
    curves=[]
    counts=Counter()
    if path.exists():
        last=torch.load(path,map_location=DEV,weights_only=False)
        assert last['seal']==seal
        step,rows,curves,counts=last['step'],last['rows'],last['curves'],Counter(last['exposures'])
        net.load_state_dict(last['state'])
        opt.load_state_dict(last['opt'])
    score.infer=infer
    t0=time.time()
    torch.cuda.reset_peak_memory_stats()
    net.train()
    running=torch.zeros(4,device=DEV)
    for i in range(step,6400):
        for g,lr in zip(opt.param_groups,[3e-5,3e-4]):
            g['lr']=lr*schedule(i)
            assert g['lr']>0
        opt.zero_grad(set_to_none=True)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            terms=simulator(net,bank,fold,batches[i],counts,i==0)
        assert torch.isfinite(terms).all()
        terms.sum().backward()
        grad=float(torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True))
        if i==0:
            assert grad>0 and net.heads[0][-1].weight.grad.norm()>0
            print('PARITY',fold,'OK',torch.cuda.max_memory_allocated())
        opt.step()
        running+=terms.detach()
        step=i+1
        if step%100==0:
            curves.append(dict(step=step,loss=(running/100).tolist(),grad=grad,lr=g['lr']))
            running.zero_()
            print('TRAIN',fold,step,round(time.time()-t0,1),torch.cuda.max_memory_allocated())
        if step%800==0:
            assert min(counts[str(j)] for j in range(5))>0
            checkpoint=dest/f'{step}.pt'
            persist(checkpoint,net.state_dict())
            grade=old.grade(bank,fold,net)
            row=dict(step=step,hash=digest(checkpoint),**grade)
            rows.append(row)
            print('INNER',fold,step,row['eligible'],row['counts']['joint'],row['classes']['pred'],row['macro'])
            save(dest/'inner.json',rows)
            net.train()
        if step%200==0:
            persist(path,dict(seal=seal,state=net.state_dict(),opt=opt.state_dict(),rows=rows,step=step,
                              curves=curves,exposures=dict(counts)))
        if step%800==0:
            eligible=[r for r in rows if r['eligible'] and r['counts']['anchors']>0]
            if step>=1600 and not eligible:
                raise RuntimeError('Persistent collapse. Diagnose on inner training evidence.')
            if not eligible:
                continue
            best=max(eligible,key=lambda r:(r['counts']['joint'],r['macro'],-r['step']))
            if step-best['step']>=1600:
                break
            if step==3200 and (row['counts']['joint']-rows[-2]['counts']['joint']<.01*row['counts']['den']
                              or row['macro']<rows[-2]['macro'] or best!=row):
                break
    assert len({c for c,*_ in batches[:step]})==len(bank.roster(fold))
    save(dest/'completed.json',dict(**seal,step=step,selection=best['step'],checkpoint=best['hash'],rows=rows,
        coverage=net.coverage,curves=curves,exposures=dict(counts),peak=torch.cuda.max_memory_allocated(),
        revision=os.environ['REV'],parameters=sum(p.numel() for p in net.parameters())))
    print('COMPLETE SIM',fold,step,best['step'])


def selected(bank,fold):
    dest=ROOT/'sim'/str(fold)
    info=json.loads((dest/'completed.json').read_text())
    assert info['fold']==fold and info['manifest']==bank.seal and info['network']==digest(PHASE/'network.py')
    ck=dest/f"{info['selection']}.pt"
    verified(ck,info['checkpoint'])
    net=network.MT()
    net.load_state_dict(torch.load(ck,map_location='cpu',weights_only=True))
    return net.to(DEV),info


if __name__=='__main__':
    bank=setup('simulation')
    for fold in map(int,sys.argv[1:]):
        fit(bank,fold)
