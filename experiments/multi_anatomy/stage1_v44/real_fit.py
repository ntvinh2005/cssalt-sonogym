"""Private LOSO fits. Use eligibility, scoring and center draws from the historical study."""
from types import SimpleNamespace
from collections import Counter
import json,sys,os,time
import numpy as np
import torch
from . import network,data
from .train import (setup,selected,sampler,simulator,schedule,SEED,ROOT,ARGS,
                    DEV,rt,save,persist,digest,PHASE)
from ..stage1_v43_1.common import load_real,OLD
from ..stage1_v43.hybrid.losses import real_surface

PREDICT=rt.predict
ARM='mixed_f'

@torch.inference_mode()
def predict(net,arm,scan,indices,context):
    if not context or not scan['context'].eligible[indices].any():
        return PREDICT(net,arm,scan,indices,context)
    proxy=SimpleNamespace(eligible=scan['context'].eligible,inputs=lambda s,i,device:data.inputs(s,i))
    net.eval()
    with torch.autocast('cuda',dtype=torch.bfloat16):
        net.memory=net.prepare(scan['packet'])
    try:
        return PREDICT(net,arm,dict(scan,context=proxy),indices,context)
    finally:
        net.memory=None


def supervise(net,scans,batch,counts):
    # One normalized positive-set objective. No loss for rays with no positive marks.
    memories={}
    total=0.
    rays=0
    for j,i in batch:
        s=scans[j]
        pos=s['positive'][i:i+1].bool()
        valid=s['trace'].valid[None]
        assert not (pos & ~valid).any()
        n=pos.any(1).sum()
        if not s['context'].eligible[i]:
            value=rt.real_loss(net,ARM,scans,[(j,i)])
            counts['fallback']+=1
        else:
            features=data.inputs(s,i)
            if j not in memories:
                memories[j]=net.prepare(s['packet'])
                counts['memory_tokens']+=int((~memories[j][2]).sum())
                counts['scans']+=1
            out=net(**features,memory=memories[j])
            value=sum(.5*real_surface(dict(probability=out[k][:1],valid=valid),pos)
                      for k in ['probability','base_probability'])
            counts['tracked']+=1
            counts['neighbors']+=len(features['image'])-1
        total+=n*value
        rays+=n
    return total/rays.clamp_min(1)


def fit(bank,scans,row):
    fold=row['fold']
    f=fold%5
    out=ARGS.output/'fits'/ARM/f'fold_{fold:02d}'
    out.mkdir(parents=True,exist_ok=True)
    seed=SEED+1009*fold
    torch.manual_seed(seed)
    net,base=selected(bank,f)
    wide=OLD/'real/fits/wide_replay'/out.name
    w=json.loads((wide/'fit.json').read_text())
    assert rt.normalized_role(w['roles'])==rt.normalized_role(row) and w['seed']==seed
    assert w['real_centers']==1536 and w['simulator_frames']==24576
    batches=rt.real_trace(scans,row['train'],384,4,seed)
    assert {scans[j]['entry']['subject'] for b in batches for j,i in b}==set(row['train'])
    replay=sampler(bank,f,384,seed+10000)
    save(out/'trace.json',dict(replay=replay,real=batches))
    seal=dict(seed=seed,roles=row,initial=base['checkpoint'],manifest=bank.seal,
              trace=digest(out/'trace.json'),network=base['network'],protocol=digest(PHASE/'protocol.json'))
    if (out/'fit.json').exists():
        info=json.loads((out/'fit.json').read_text())
        assert all(info[k]==v for k,v in seal.items())
        return
    opt=rt.optimizer(net,ARM)
    validation=[s for s in scans if s['entry']['subject']==row['validation']]
    history=[]
    counts=Counter()
    sim=Counter()
    checks=[]
    state=out/'resume.pt'
    if state.exists():
        last=torch.load(state,map_location=DEV,weights_only=False)
        assert last['seal']==seal
        net.load_state_dict(last['model'])
        opt.load_state_dict(last['opt'])
        history,counts,sim,checks=last['status']
    torch.cuda.reset_peak_memory_stats()
    for epoch in range(len(history),8):
        net.train()
        tick=time.monotonic()
        loss=0.
        for i in range(epoch*48,(epoch+1)*48):
            opt.zero_grad(set_to_none=True)
            for g,lr in zip(opt.param_groups,[3e-5,3e-4]):
                g['lr']=lr*schedule(i,384)
                assert g['lr']>0
            with torch.autocast('cuda',dtype=torch.bfloat16):
                term=supervise(net,scans,batches[i],counts)
            assert torch.isfinite(term)
            term.backward()
            if i>=20 and len(checks)<=epoch and any(scans[j]['context'].eligible[t] for j,t in batches[i]):
                norms=[float(p.grad.norm()) for p in [net.heads[0][-1].weight,net.context.in_proj_weight,net.wide.depth.weight]]
                assert min(norms)>0 and np.isfinite(norms).all(),norms
                checks.append(norms)
            loss+=float(term.detach())
            with torch.autocast('cuda',dtype=torch.bfloat16):
                objective=simulator(net,bank,f,replay[i],sim).sum()
            assert torch.isfinite(objective)
            objective.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
            opt.step()
        assert checks
        exact,legacy,per=rt.calibrate(net,ARM,validation,1)
        save(out/f'calibration-{epoch}.json',dict(exact=exact,legacy=legacy,protocol_cutoffs=per))
        assert exact[1]>0
        path=out/f'epoch-{epoch}.pt'
        if not history or exact[1]>max(r['exact'][1] for r in history):
            persist(path,net.state_dict())
        history.append(dict(epoch=epoch,exact=exact,legacy=legacy,per=per,loss=loss/48,
                            seconds=time.monotonic()-tick,lr=g['lr']))
        persist(state,dict(seal=seal,status=(history,counts,sim,checks),model=net.state_dict(),opt=opt.state_dict()))
        print('CAL',fold,epoch+1,round(exact[1],4),round(history[-1]['seconds'],1))
    assert counts['tracked']+counts['fallback']==1536 and min(sim[str(i)] for i in range(5))>0
    best=max(history,key=lambda h:(h['exact'][1],-h['epoch']))
    src=out/("epoch-%d.pt"%best['epoch'])
    persist(out/'best.pt',torch.load(src,map_location='cpu',weights_only=True))
    save(out/'fit.json',dict(**seal,history=history,exact=best['exact'],protocol_cutoffs=best['per'],
        checkpoint_sha256=digest(out/'best.pt'),selection=best['epoch'],real=dict(counts),sim=dict(sim),
        coverage=net.coverage,gradients=checks,peak=torch.cuda.max_memory_allocated(),revision=os.environ['REV']))


if __name__=='__main__':
    bank=setup('real')
    ARGS.output=ROOT/'real'
    roles,scans=load_real()
    data.tracked(scans)
    rt.predict=predict
    rt.hybrid=SimpleNamespace(SonoFormer=network.MT,readout=network.readout)
    print('CACHED',len(scans),sum(len(s.get('raw',[])) for s in scans))
    for f in map(int,sys.argv[1:]):
        assert roles[f]['fold']==f
        fit(bank,scans,roles[f])
        if not (ARGS.output/'fits'/ARM/f'fold_{f:02d}'/'evaluation.json').exists():
            rt.evaluate_fold(ARGS,ARM,roles[f],scans,DEV)
        print('SCORED REAL',f)
