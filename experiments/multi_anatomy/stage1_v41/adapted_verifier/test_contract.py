import numpy as np
import torch
from fit_oof import Listwise,partition,ray_groups

fold=dict(test="A",validation="B",train=list("CDEFGHI"))
assert len(partition(fold))==7 and len(partition(fold,"C"))==6
assert not set(partition(fold,"C")) & set("ABC")
actor=dict(frame=np.array([0,0,0,1,1,2,2,2]),col=np.array([0,0,0,1,1,2,2,2]),
           label=np.array([-1,0,-1,0,0,0,1,-1]))
groups=list(ray_groups(actor,supervised=True))
assert [(g.tolist(), y) for g,y in groups]==[([3,4],0),([5,6],1)]
model=Listwise()
x=torch.rand(4,9)
image=torch.rand(4,2,21,21)
valid=torch.ones(1,4,dtype=torch.bool)
labels=torch.tensor([[False,True,False,False,False]])
opt=torch.optim.AdamW(model.parameters(),lr=.003)
history=[]
for _ in range(15):
    opt.zero_grad(set_to_none=True)
    logits=model(x,image,valid)
    loss=(logits.logsumexp(1)-logits.masked_fill(~labels,-1e4).logsumexp(1)).mean()
    loss.backward()
    opt.step()
    history.append(float(loss.detach()))
assert np.isfinite(history).all() and history[-1]<history[0]
print("Strict nested exclusions, trace-unknown handling, and listwise smoke passed")
