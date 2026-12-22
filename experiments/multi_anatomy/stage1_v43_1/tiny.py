"""Fitting-only, deterministic repeated windows. No held score is accessed."""
from collections import Counter
import numpy as np
import torch.nn.functional as F
from .common import *


def labels(o,t,p):
    r=o['row']
    fg=o['live'] & (t[...,None]>=0) & (t[...,None]<200) & ((r-t[...,None]).abs()<=2)
    use=o['live'] & (t[...,None]>=0) & (~fg | ((p[...,None]>=0)&(p[...,None]<4)))
    return torch.where(fg,p[...,None].long(),4),use,fg


def pairs(o,t,p,w):
    y,use,fg=labels(o,t,p)
    ids=w[...,None].expand_as(fg)
    xyz=o['candidate_xyz'].flatten(0,-2).detach()
    l=losses._samples(fg&(ids>0),192)
    s=losses._samples(fg&(y==3),128)
    near=torch.cdist(xyz[l],xyz[s])<=40
    owner=ids.flatten()[l]
    adj=owner==5
    distance=torch.cdist(xyz[l],xyz[l])
    d=(owner[:,None]-owner).abs()
    valid=(distance<=45).triu(1)
    return Counter(l5_links=int((near.any(1)&adj).sum()),negative_links=int((near.any(1)&~adj).sum()),
                   l5_pairs=int(near[adj].sum()),negative_pairs=int(near[~adj].sum()),
                   same=int((valid&(d==0)).sum()),adjacent=int((valid&(d==1)).sum()))


def metrics(cm):
    cm=np.array(cm)
    tp=np.diag(cm)
    div=lambda d:(tp/np.maximum(1,d)).tolist()
    return dict(confusion=cm.tolist(),support=cm.sum(1).tolist(),pred=cm.sum(0).tolist(),
        precision=div(cm.sum(0)),recall=div(cm.sum(1)),f1=div((cm.sum(1)+cm.sum(0))/2))


def freeze(bank,net):
    for c in bank.roster(0):
        n=bank.frame_count(c)
        sample=bank.window(0,c,np.arange(n))
        count=np.stack([(sample['part']==i).sum(1) for i in range(4)])
        if count.max(1).min()<5:
            continue
        # Peak-rich frames plus ordinary evenly spaced observations.
        indices=list(dict.fromkeys([*count.argmax(1),*np.linspace(0,n-1,6,dtype=int)]))
        windows=[]
        for i in indices:
            idx=bank.context_indices(c,i,local=2,overview=0)
            a=bank.window(0,c,idx)
            image,origin,basis,lane,t,p,w=[torch.as_tensor(a[k],device=DEV) for k in
                ('image','origin','basis','lane','target','part','owner')]
            cache=[]
            h1=net.encode.register_forward_pre_hook(lambda module,args:cache.append(args[0]))
            h2=net.spatial.register_forward_pre_hook(lambda module,args:cache.append((args[0],args[2],args[3])))
            with torch.no_grad():
                o=net(image,origin.float(),basis.float(),view_id=lane)
            h1.remove()
            h2.remove()
            y,use,fg=labels(o,t,p)
            windows.append((cache,o,t,p,w,y,use,idx.tolist()))
        cnt=torch.stack([torch.bincount(y[u],minlength=5) for *_,y,u,idx in windows]).cpu().numpy()
        if cnt.sum(0).min()>=10 and len(windows)>=6:
            return c,windows,cnt
    raise ValueError('No eligible tiny fit support')


def cached(net,item):
    (x,(xyz,mass,views)),o,t,p,w,y,u,idx=item
    token=net.encode(x)
    spatial=torch.zeros_like(token)
    live=o['live']
    spatial[live]=net.spatial(xyz,token[live],mass,views)
    z=net.both(torch.cat((token,spatial),-1))
    return dict(o,part=net.part(z),anchor=net.anchor(z),same=F.normalize(net.same(z),dim=-1))


@torch.no_grad()
def test(net,windows):
    matrix=[]
    for item in windows:
        *_,y,u,idx=item
        pred=cached(net,item)['part'].argmax(-1)
        matrix.append(torch.bincount(5*y[u]+pred[u],minlength=25).reshape(5,5))
    cm=torch.stack(matrix).cpu().numpy()
    return dict(all=metrics(cm.sum(0)),ordinary=metrics(cm[4:].sum(0)))


def run():
    assert json.loads((ROOT/'checks.json').read_text())['toy']==[5,0]
    bank,state=setup('tiny')
    net=model.Refiner('C').to(DEV)
    net.wide.load_state_dict(state)
    c,windows,cnt=freeze(bank,net)
    save(ROOT/'tiny-private.json',dict(case=c,indices=[x[-1] for x in windows]))
    x=torch.cat([a[0][u] for a,*_,u,idx in windows])
    y=torch.cat([y[u] for *_,y,u,idx in windows])
    _,inv=torch.unique(x,dim=0,return_inverse=True)
    unique=torch.unique(inv*5+y)
    summary=dict(revision=os.environ['REV'],distinct_inputs=int(inv.max()+1),conflicts=len(unique)-int(inv.max()+1),
                 windows=len(windows),support=cnt.sum(0).tolist())
    probe=torch.nn.Linear(x.shape[-1],5).to(DEV)
    opt=torch.optim.Adam(probe.parameters(),lr=.03)
    for _ in range(200):
        loss=F.cross_entropy(probe(x),y,weight=1./torch.bincount(y))
        opt.zero_grad()
        loss.backward()
        opt.step()
    summary['probe']=metrics(torch.bincount(5*y+probe(x).argmax(-1),minlength=25).cpu().numpy().reshape(5,5))
    for arm in ['uniform','balanced']:
        torch.manual_seed(43043)
        net=model.Refiner('C').to(DEV)
        net.wide.load_state_dict(state)
        rng=np.random.default_rng(43043)
        order=[]
        # Keep a natural window every other update. Cycle the four foreground classes.
        for step in range(1200):
            i=int(rng.integers(len(windows)))
            if arm=='balanced' and step%2==0:
                weights=cnt[:,step//2%4]
                i=int(rng.choice(len(cnt),p=weights/weights.sum()))
            order.append(i)
        opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=1e-4)
        curve=[]
        counts=Counter()
        for step,i in enumerate(order,1):
            opt.zero_grad(set_to_none=True)
            item=windows[i]
            _,_,t,p,w,*_=item
            o=cached(net,item)
            loss=balanced.balanced_part_loss(o,t,p)
            loss.backward()
            grad=float(torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True))
            opt.step()
            if step in (160,400,800,1200):
                row=dict(updates=step,grad=grad,**test(net,windows))
                curve.append(row)
                print(arm,step,row['all']['f1'])
        summary[arm]=dict(curve=curve,exposures=cnt[order].sum(0).tolist())
        path=ROOT/(arm+'.pt')
        torch.save(net.state_dict(),path)
        summary[arm]['hash']=rt.digest(path)
        save(ROOT/'tiny.json',summary)
    print('TINY',summary['support'],summary['conflicts'])

if __name__=='__main__':
    run()
