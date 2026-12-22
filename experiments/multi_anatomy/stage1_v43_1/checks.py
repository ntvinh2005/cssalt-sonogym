"""Pre-fit gates using fit role zero only."""
import numpy as np
from .common import *
from ..stage1_v43.real.cohort import rebase
from ..stage1_v43.hybrid.losses import real_surface


def real_loss(net,arm,scans,batch,mix=.5,counter=None):
    if arm!='mixed_f' or not mix:
        return original(net,arm,scans,batch)
    # Combine sums over qualified center rays with the same denominator.
    direct=original(net,arm,scans,batch)
    n=0
    correction=0.
    for j,i in batch:
        scan=scans[j]
        positive=scan['positive'][i:i+1].bool()
        valid=scan['trace'].valid[None]
        rays=(positive&valid).any(1).sum()
        n=n+rays
        if not scan['context'].eligible[i]:
            continue
        x=scan['context'].inputs(scan,i,DEV)
        if counter is not None:
            counter.update(tracked=1,neighbors=len(x['image'])-1)
        o=net(**x)
        def center(key):
            return real_surface(dict(probability=o[key][:1],valid=valid),positive)
        correction=correction+(center('probability')-center('base_probability'))*rays
    return direct+mix*correction/n.clamp_min(1)

original=rt.real_loss

def unit():
    p=torch.tensor([.29,.11,.10,.27,.23]).view(1,-1,1)
    valid=torch.ones_like(p[:,:4],dtype=torch.bool)
    axial=torch.arange(4)*.5
    r,a=model.legacy.peaks(p[:,:4].transpose(1,2),valid.transpose(1,2),3,axial)
    _,w=model.legacy.windows(p[:,:4].transpose(1,2),valid.transpose(1,2),r,a,axial)
    torch.testing.assert_close(w.sum(-1).flatten(),torch.tensor([.4,.37,0]))
    row,m,k=model.accept(dict(context=True,probability=p))
    assert row.item()==0 and abs(m.item()-.5)<1e-6 and k.item()
    for ray in ([.45,0,0,0,.45,.1],[0,0,0,0,.6,.4],[0,0,0,0,0,1.],[.5,0,0,0,0,.5]):
        prob=torch.tensor(ray).view(1,-1,1)
        row,m,k=model.accept(dict(context=True,probability=prob))
        assert row.item()==np.argmax(ray[:-1]) and k.item()==(max(ray[:-1])>=.45 and max(ray[:-1])>ray[-1])
    _,_,view=rebase(np.zeros((1,6)),np.zeros(3))
    assert list(view)==[0,0]
    owner=torch.arange(1,6)
    assert ((6-owner)==1).tolist()==[False]*4+[True]
    assert torch.equal(owner[:,None]==owner,(6-owner)[:,None]==6-owner)


def learned():
    # Two actual input views per toy observation. The same ambiguous center
    # has opposite targets conditioned only on the second image.
    from torch import nn
    torch.manual_seed(43043)
    m=nn.Sequential(nn.Linear(2,8),nn.Tanh(),nn.Linear(8,2,bias=False)).to(DEV)
    nn.init.zeros_(m[-1].weight)
    optim=torch.optim.AdamW(m.parameters(),lr=.03)
    inputs=torch.tensor([[.5,1.],[.5,0.]],device=DEV)
    p=torch.tensor([.50,0,0,0,0,.35,.15],device=DEV).repeat(2,1)[:,:,None]
    row=torch.tensor([0,5],device=DEV).repeat(2,1,1)
    for _ in range(60):
        gain=m(inputs)[:,None]
        out=model.residual(p.log(),p[:,:-1]>0,row,row>=0,gain,gain*0,gain[:,:,0]*0)
        loss=-(out[0,5,0].log()+out[1,0,0].log())
        optim.zero_grad()
        loss.backward()
        optim.step()
    return model.decode(out,2)[0].flatten().tolist()


def run():
    unit()
    bank,state=setup('checks')
    net=model.Refiner().to(DEV).eval()
    net.wide.load_state_dict(state)
    roles,scans=load_real()
    pairs=[(j,int(i)) for j,s in enumerate(scans) if s['entry']['subject'] in roles[0]['train']
           for i in s['train_indices'] if s['context'].eligible[i] and s['context'].available[i].sum()>=2]
    j,i=pairs[0]
    real=scans[j]['context'].inputs(scans[j],i,DEV)
    examples=[real]
    for c in bank.roster(0)[:2]:
        b=rt.sim_batch(bank,0,(c,bank.frame_count(c)//2),16,DEV)
        examples.append(dict(image=b['image'],basis=b['basis'].float(),origin=b['origin'].float(),view_id=b['lane']))
    record=dict(revision=os.environ['REV'],parity=[],toy=learned())
    with torch.no_grad():
        for amp in [False,True]:
            for k in [1,3,5]:
                net.k=k
                n=bad=0
                diff=0.
                for features in examples:
                    with torch.autocast('cuda',dtype=torch.bfloat16,enabled=amp):
                        a=net(**features,context=False)
                        o=net(**features)
                    r,m,q=model.accept(a)
                    R,M,Q=model.accept(o)
                    n+=r.numel()
                    bad+=int(((r!=R)|(q!=Q)).sum())
                    diff=max(diff,float(abs(M-m).max()))
                    lateral=(torch.arange(150,device=DEV)-75)*.5
                    xyz=model.legacy.project(features['origin'],features['basis'],lateral,r[...,None]*.5)
                    torch.testing.assert_close(o['xyz'][:,:,0][q],xyz[:,:,0][q],rtol=0,atol=1e-5)
                    torch.testing.assert_close(o['probability'].sum(1),torch.ones_like(m),atol=2e-6,rtol=0)
                record['parity'].append([amp,k,n,bad,diff])
        blank=net(**dict(real,valid=torch.zeros_like(real['valid'])))
        assert not model.accept(blank)[2].any()
    save(ROOT/'checks.json',record)
    assert all(r[3]==0 and r[4]<=1e-6 for r in record['parity'])
    net.k=3
    opt=rt.optimizer(net,'mixed_f')
    for stage,mix in [('disabled',0.),('neutral',.5),('updated',.5)]:
        opt.zero_grad(set_to_none=True)
        loss=real_loss(net,'mixed_f',scans,pairs[:2],mix)
        loss.backward()
        grad=lambda p: float(p.grad.norm()) if p.grad is not None else 0.
        record[stage]=[grad(net.validity.weight),grad(net.spatial.local[0].query.weight),grad(net.wide.depth.weight)]
        if stage=='neutral':
            opt.step()
    with torch.no_grad():
        def get(x):
            return net(**x)['probability'][0]
        ref=get(real)
        single={k:(v[:1] if k not in ['axial','lateral'] else v) for k,v in real.items()}
        other=dict(real,image=torch.cat((real['image'][:1],real['image'][1:].flip(0))))
        record['neighbor_max_change']=[float((ref-get(x)).abs().max()) for x in [single,other]]
    record['pass_real']=bool(record['disabled'][:2]==[0,0] and record['neutral'][1]==0 and
        all(np.isfinite(v) and v>0 for v in record['updated']+record['neighbor_max_change']))
    save(ROOT/'checks.json',record)
    print(record)


if __name__=='__main__':
    run()
