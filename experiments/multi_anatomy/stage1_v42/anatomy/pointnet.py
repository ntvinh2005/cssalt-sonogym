"""Fit a centered PointNet diagnostic on verified clean actor observations."""

import numpy as np
import torch

from experiments.multi_anatomy.stage1_v39.structure.archives import digest
from experiments.multi_anatomy.stage1_v40.sacrum_transition.train import json_out
from experiments.multi_anatomy.stage1_v41.pointnet_baselines.train import (
    EPOCHS, PATIENCE, POINTS, SEED, factory, features, loss_for,
)


def samples(bank,keys):
    packed={}
    for key in keys:
        r=bank.record(key,training=True)
        qualified=np.isin(r.target,(1,2,3,4,5))
        if qualified.any():
            packed[key]=(features(r.actor,"centered"),r.target-1,qualified)
    if not packed:
        raise ValueError("No qualified PointNet diagnostic subjects")
    return packed


def fit(bank,fold,device,output):
    """Reproduce the V41 centered training recipe with fold-clean input features."""
    training=samples(bank,fold["fit"])
    validation=samples(bank,fold["validation"])
    seed=SEED+fold["fold"]
    torch.manual_seed(seed)
    rng=np.random.default_rng(seed)
    model=factory("centered",3).to(device)
    opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.0001)
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(opt,EPOCHS,eta_min=.00005)
    best=float("inf")
    updates=0
    logs=[]
    for epoch in range(1,EPOCHS+1):
        model.train()
        losses=[]
        for case in rng.permutation(sorted(training)):
            pack=training[case]
            idx=rng.choice(len(pack[0]),min(POINTS,len(pack[0])),replace=False)
            if not pack[2][idx].any():
                idx[0]=np.flatnonzero(pack[2])[0]
            opt.zero_grad(set_to_none=True)
            loss=loss_for(model,"centered",pack,idx,device)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),5.,error_if_nonfinite=True)
            opt.step()
            updates+=1
            losses.append(float(loss.detach()))
        model.eval()
        with torch.no_grad():
            valid=np.mean([float(loss_for(model,"centered",r,np.arange(len(r[0])),device)) for r in validation.values()])
        logs.append((epoch,float(np.mean(losses)),float(valid)))
        if valid<best:
            best,selected=valid,epoch
            weights={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
        scheduler.step()
        if epoch-selected>=PATIENCE:
            break
    path=output/"centered_pointnet.pt"
    torch.save(weights,path)
    json_out(output/"centered_pointnet.json",dict(checkpoint_sha256=digest(path),fit=fold["fit"],
              validation=fold["validation"],test=fold["test"],selected_epoch=selected,
              seed=seed,updates=updates,curves=logs))
    model.load_state_dict(weights)
    return model.eval()


@torch.no_grad()
def infer(model,actor,device):
    x=features(actor,"centered")
    eligible=np.isin(actor["part"],(0,1,2))
    result=np.zeros(len(x),dtype=np.int8)
    if len(x):
        y=model(torch.from_numpy(x).to(device)).argmax(1).cpu().numpy()+1
        result[eligible]=y[eligible]
    return result
