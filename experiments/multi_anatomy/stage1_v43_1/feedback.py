"""Directly compare F/G surface gradients, and learn a two-view ambiguity with the spatial network."""
from .common import *
from .checks import unit
from .tiny import labels

def gradient_gate(bank,state):
    net=model.Refiner().to(DEV)
    net.wide.load_state_dict(state)
    c=bank.roster(0)[0]
    a=rt.sim_batch(bank,0,(c,bank.frame_count(c)//2),16,DEV)
    target=[a[k].long() for k in ('target','part','owner')]
    out=net(a['image'],a['origin'].float(),a['basis'].float(),view_id=a['lane'])
    terms=simterms(out,*target)
    params=list(net.wide.parameters())
    other=[p for k,p in net.named_parameters() if not k.startswith('wide.')]
    result={}
    for name in ('part','relation','anchor','surface'):
        v=terms[name]
        net.zero_grad(set_to_none=True)
        v.backward(retain_graph=True)
        first=[p.grad.clone() if p.grad is not None else torch.zeros_like(p) for p in params]
        net.zero_grad(set_to_none=True)
        v.backward(retain_graph=True,inputs=other if name!='surface' else params+other)
        second=[p.grad if p.grad is not None else torch.zeros_like(p) for p in params]
        norm=lambda items:float(torch.cat([x.flatten() for x in items]).norm())
        result[name]=[norm(first),norm(second),norm([a-b for a,b in zip(first,second)])]
    return result


def two_view():
    # Same ambiguous beam. Move strong neighboring evidence between the two depths.
    # Inject logits only at the encoder boundary for this explicit synthetic test.
    import torch.nn as nn
    net=model.Refiner('C').to(DEV)
    origin=torch.tensor([[0.,0,0],[0.,.65,0]],device=DEV)
    basis=torch.eye(3,device=DEV).repeat(2,1,1)
    lane=torch.arange(2,device=DEV)
    x=torch.zeros(2,1,12,1,device=DEV)
    def features(wide,image):
        p=torch.full((2,13,1),1e-12,device=DEV)
        p[0,[2,9,12],0]=p.new_tensor([.51,.36,.13])
        p[1,[2,9,12],0]=p.new_tensor([.05,.92,.03] if image[1,0,0,0]>0 else [.92,.05,.03])
        return p.log(),p.new_zeros((2,8,12,1))
    original=model.legacy.wide_features
    model.legacy.wide_features=features
    try:
        opt=torch.optim.AdamW(net.parameters(),lr=.001)
        for step in range(90):
            opt.zero_grad()
            rows=[]
            for value,winner in ((1,9),(-1,2)):
                image=x.clone()
                image[1]=value
                out=net(image,origin,basis,view_id=lane,lateral=x.new_zeros(1))
                (-out['probability'][0,winner,0].log()).backward()
                r,m,keep=model.accept(out)
                rows.append([int(r[0,0]),float(m[0,0].detach()),bool(keep[0,0])])
            if step==0:
                before=rows
            torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
            opt.step()
        return {'before':before,'after':rows}
    finally:
        model.legacy.wide_features=original

if __name__=='__main__':
    unit()
    bank,state=setup('feedback')
    result=dict(revision=os.environ['REV'],grad=gradient_gate(bank,state),two_view=two_view())
    print(result)
    save(ROOT/'feedback.json',result)
