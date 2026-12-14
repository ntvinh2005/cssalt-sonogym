"""Matched original-objective training with verified, separately budgeted examples."""

import argparse
from collections import Counter
import os
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.spatial import cKDTree
import torch
from torch import nn

from run_stage1_confirmation import file_sha256, read_json
from .stage1_landmark_v6_data import check, sealed
from .stage1_landmark_v11_data import V9
from .stage1_landmark_v11_model import centered, geometry
from .stage1_landmark_v17_data import FOLDS, paths
from .stage1_landmark_v26 import PROTOCOL as V26, model_card, network, targets, upstream
from .stage1_landmark_v26_train import objective_params, targeted_pairs
from .stage1_landmark_v31_data import PROTOCOL, load
from .stage1_landmark_v51_model import semantic_loss
from .stage1_landmark_v81_data import receipt
from .stage1_landmark_v92_evaluate import npz
from .stage1_landmark_v9_model import instance_loss, supervision


def initialization(out,fold):
    info=model_card(sealed(out.parent/"sonogym-v26"/"lineage.json"),fold,"E3")
    if info["held_overlap"]:
        raise ValueError("The E3 initialization is exposed to the current outer holdout")
    return info


def variants(out):
    gate=sealed(out/"observation_gate.json")["selected"]
    return ("B0","B1","B2") + (("B3","B3Geometry") if gate else ())


def observations(data,route,view=None):
    x=data["mean"] if view is None else data["view"][:,view].astype(np.float32)
    return (np.column_stack((x[:,:10],x[:,22:],data["meta"])) if route=="patch" else
            np.column_stack((x[:,10:],data["meta"])))


class ObservationExtension(nn.Module):
    """Small, bounded residual to the existing shared geometry features."""
    def __init__(self,backbone,dimension,geometry_only=False):
        super().__init__()
        self.backbone=backbone
        self.width=dimension
        self.geometry_only=geometry_only
        self.adapter=nn.Sequential(nn.Linear(56+dimension+1,24),nn.Tanh(),nn.Linear(24,56))
        nn.init.zeros_(self.adapter[-1].weight)
        nn.init.zeros_(self.adapter[-1].bias)

    def combine(self,shared,obs,mask,budget=None):
        g=shared if budget is None else shared[budget]
        if self.geometry_only:
            obs=torch.sin(g[:,:self.width])
            mask=torch.ones_like(mask)
        x=self.adapter(torch.cat((g,obs*mask[:,None],mask[:,None]),dim=1))
        return g+.25*torch.tanh(x)*mask[:,None]

    def forward(self,geo,xyz,obs,mask,instance_cfg=None):
        shared=self.backbone.r2.features(*geo)
        features=self.combine(shared,obs,mask)
        logits=self.backbone.r2.out(features)
        return logits,self.backbone.embed(xyz,features,logits.softmax(-1),instance_cfg),shared


def path_for(out,fold,arm,epoch):
    return out/"training"/fold/arm/f"pass-{epoch}.pt"


def load_checkpoint(out,fold,arm,epoch,device):
    info=initialization(out,fold)
    model=network(info["path"],info["sha256"],device)
    if arm=="B0":
        return model,info["sha256"]
    p=path_for(out,fold,arm,epoch)
    stamp=sealed(p.with_suffix(".json"))
    h=check(p,stamp["checkpoint"])
    if arm in ("B3","B3Geometry"):
        model=ObservationExtension(model,stamp["dimension"],arm=="B3Geometry").to(device)
    model.load_state_dict(torch.load(p,weights_only=True,map_location=device))
    return model.eval(),h


def balanced_pick(labels,ids,budget,rng):
    if budget<=0 or not len(ids):
        return np.empty(0,int)
    classes=np.unique(labels[ids])
    streams=[rng.permutation(ids[labels[ids]==c]) for c in classes]
    counts=np.zeros(len(streams),int)
    selected=[]
    while len(selected)<budget:
        active=[i for i,s in enumerate(streams) if counts[i]<len(s)]
        if not active:
            break
        step=max(1,(budget-len(selected))//len(active))
        for i in active:
            keep=min(step,budget-len(selected))
            part=streams[i][counts[i]:counts[i]+keep]
            selected.extend(part);counts[i]+=len(part)
            if len(selected)==budget:
                break
    return np.array(selected,int)


def sampled_semantic(label,hard,arm,cfg,rng):
    ordinary=np.flatnonzero(label>=0)
    hard_ids=np.flatnonzero(hard)
    limit=min(cfg["semantic_budget"],len(ordinary))
    cap=int(limit*cfg["hard_semantic_fraction"])
    targeted=(arm!="B1" and len(hard_ids)>=cfg["minimum_unique_hard"])
    ids=balanced_pick(label,hard_ids,cap,rng) if targeted else np.empty(0,int)
    keep=balanced_pick(label,np.setdiff1d(ordinary,ids),limit-len(ids),rng)
    return np.r_[keep,ids],ids


def pairs_for_epoch(old,new,arm,cfg,rng):
    output=[]
    added=[0,0]; ordinary=[0,0]
    for a,b in zip(old,new,strict=True):
        current=[]
        for j,(o,n) in enumerate(zip(a[3:],b[3:],strict=True)):
            extras=n[len(o):]
            if arm!="B1" and len(extras):
                allocated=min(len(extras),int(len(o)*cfg["instance_pair_fraction"]))
            else:
                allocated=0
            out=np.concatenate((o[rng.permutation(len(o))[:len(o)-allocated]],extras[rng.permutation(len(extras))[:allocated]]))
            current.append(out)
            added[j]+=allocated
            ordinary[j]+=len(o)-allocated
        output.append((*a[:3],*current))
    return output,added,ordinary


def prepare(root,out,v17,plan,fold,sid,model,device,cfg):
    data,r=load(out,"fit",fold,sid)
    t,seal=targets(v17,fold,sid,"D1",paths(root,v17,fold,sid,"D1"))
    pq=out.parent/"sonogym-v26"/"quality"/fold/"D1"/f"{sid}.npz"
    qc=sealed(pq.with_suffix(".json"))
    check(pq,qc["sha256"])
    if qc["target"]!=seal["sha256"] or qc["cloud"]!=r["cloud_seal"]:
        raise ValueError("Training QC lineage changed")
    q=npz(pq)
    np.testing.assert_array_equal(t["vertex_index"],data["vertex_index"])
    np.testing.assert_array_equal(t["vertex_index"],q["vertex_index"])
    x=data["xyz"]
    inp=geometry(x,device)
    inst=read_json(V9)
    xyz=torch.as_tensor(centered(x,inst),device=device)
    with torch.inference_mode():
        logits,embed=model(inp,xyz)
        p=logits.softmax(-1).cpu().numpy()
        e=embed.cpu().numpy()
    part=t["part"]
    truth=t["truth"]
    qualified=q["hard"]&(data["lanes"]>=2)&(data["correspondence_rms_mm"]<=1.2)
    top=p.argmax(1)
    tops=np.argsort(-p,axis=1)[:,:2]
    tp_sap=(part<2)&(tops<2).all(1)&((top!=part)|(abs(p[:,0]-p[:,1])<.12))
    lumbar_sac=(part>=0)&(part<3)&(p[:,3]>=.85)
    sacrum=np.flatnonzero(qualified&(part==3))
    lumbar=np.flatnonzero(qualified&(part>=0)&(part<3))
    negatives=np.zeros(len(x),bool)
    if len(sacrum) and len(lumbar):
        distance=cKDTree(x[lumbar]).query(x[sacrum])[0]
        negatives[sacrum]=(distance<=15.)&((p[sacrum,:3].sum(1)>=.08)|(top[sacrum]!=3))
    hard=qualified&(tp_sap|lumbar_sac|negatives)
    ordinary=supervision(x,truth,part,inst["hard_negative_distance_mm"],cfg["seed"])
    pair_cfg={**read_json(V26),"joint_extra_pair_cap_per_class":cfg["max_extra_pairs"]}
    target,n=targeted_pairs(x,t["owner"],truth,ordinary,qualified,e,pair_cfg)
    return {"input":inp,"xyz":xyz,"obs":data,"label":part.astype(int),"hard":hard,
            "ordinary":ordinary,"target":target,"multiview":np.flatnonzero(qualified & data["view_mask"][:,1]),
            "receipt":{"qualified":int((part>=0).sum()),"trusted":int(qualified.sum()),
            "hard_TP_SAP":int((qualified&tp_sap).sum()),"hard_lumbar_Sacrum":int((qualified&lumbar_sac).sum()),
            "true_cranial_Sacrum_hard":int(negatives.sum()),"unique_hard_points":int(hard.sum()),
            "unique_multiview_vertices":int((qualified&data["view_mask"][:,1]).sum()),
            "unique_instances":len(np.unique(truth[truth>=0])),"pairs":n,
            "targets":seal["sha256"],"observations":r["arrays"],"QC":qc["sha256"]}}


def train(root,out,v17,plan,fold,arms,cfg):
    if not torch.cuda.is_available():
        raise RuntimeError("V31 neural training requires the requested GPU")
    torch.set_num_threads(1)
    device=torch.device("cuda")
    info=initialization(out,fold)
    split=plan["splits"][fold]
    ids=sorted(split["fit"])
    if set(ids)&set(split["inner"]+split["held"]):
        raise ValueError("Invalid training split")
    seed=cfg["seed"]+(*FOLDS,"final").index(fold)
    base=network(info["path"],info["sha256"],device)
    cache={s:prepare(root,out,v17,plan,fold,s,base,device,cfg) for s in ids}
    del base
    gate=sealed(out/"observation_gate.json")
    route=gate["selected"]["source"] if gate["selected"] else None
    base_inst=read_json(V9)
    tensor=lambda x:torch.as_tensor(x,device=device)
    for arm in arms:
        started=perf_counter()
        torch.manual_seed(seed)
        backbone=network(info["path"],info["sha256"],device)
        extra=arm in ("B3","B3Geometry")
        dim=observations(cache[ids[0]]["obs"],route).shape[1] if extra else 0
        model=ObservationExtension(backbone,dim,arm=="B3Geometry").to(device) if extra else backbone
        params=objective_params(backbone,True,cfg["learning_rates"])
        if extra:
            params.append({"params":model.adapter.parameters(),"lr":.0001})
        optimizer=torch.optim.AdamW(params,weight_decay=.0001)
        network_cache={}
        if extra:
            network_cache={s:(tensor(observations(c["obs"],route)),tensor(c["obs"]["view_mask"].any(1)).float())
                           for s,c in cache.items()}
        history=[]
        exposed=Counter()
        gradients=[]
        diversity={s:{"semantic":set(),"hard":set(),"view":set(),"pair":set()} for s in ids}
        for epoch in range(1,cfg["passes"]+1):
            model.train()
            rng=np.random.default_rng(seed+epoch)
            samples=[]
            for j in rng.permutation(len(ids)):
                sid=ids[j];c=cache[sid]
                sem,hard=sampled_semantic(c["label"],c["hard"],arm,cfg,rng)
                pairs,hard_pair,ordinary_pair=pairs_for_epoch(c["ordinary"],c["target"],arm,cfg,rng)
                points=[(tensor(i),tensor(g),n,tensor(p),tensor(m)) for i,g,n,p,m in pairs]
                if extra:
                    logits,embedding,shared=model(c["input"],c["xyz"],*network_cache[sid],base_inst)
                else:
                    logits,embedding=model(c["input"],c["xyz"],base_inst)
                keep=torch.rand(len(embedding),device=device)<base_inst["point_keep_probability"]
                ins,parts=instance_loss(embedding,points,base_inst,keep)
                ce=semantic_loss(logits[tensor(sem)],tensor(c["label"][sem]))
                mv=ce.new_zeros(())
                views=np.empty(0,int)
                if arm=="B3":
                    views=rng.permutation(c["multiview"])[:int(cfg["semantic_budget"]*cfg["multiview_fraction"])]
                    if len(views):
                        i=tensor(views)
                        mask=torch.ones(len(views),device=device)
                        scene=c["obs"]
                        a,b=[model.combine(shared,tensor(observations(scene,route,v)[views]),mask,i) for v in (0,1)]
                        y,z=[backbone.r2.out(k).softmax(-1) for k in (a,b)]
                        e,f=[backbone.embed(c["xyz"][i],k,p,None) for k,p in ((a,y),(b,z))]
                        mv=((e-f).square().sum(-1)+(y-z).square().sum(-1)).mean()
                loss=ce+4*ins+.1*mv
                if not torch.isfinite(loss):
                    raise RuntimeError("Non-finite fine-tuning")
                optimizer.zero_grad(set_to_none=True);loss.backward()
                if not samples and epoch in (1,6,12):
                    gradients.append({"epoch":epoch,"shared":float(torch.sqrt(sum(p.grad.square().sum()
                        for p in backbone.r2.parameters() if p.grad is not None)))})
                optimizer.step()
                exposed.update({"updates":1,"ordinary_semantic":len(sem)-len(hard),"hard_semantic":len(hard),
                       "hard_positive_scheduled":hard_pair[0],"hard_negative_scheduled":hard_pair[1],
                       "ordinary_positive_scheduled":ordinary_pair[0],"ordinary_negative_scheduled":ordinary_pair[1],
                       "positive_after_dropout":sum(int(keep[x[3]].all(1).sum()) for x in points),
                       "negative_after_dropout":sum(int(keep[x[4]].all(1).sum()) for x in points),
                       "multiview":len(views)})
                dd=diversity[sid]
                dd["semantic"].update(map(int,sem));dd["hard"].update(map(int,hard));dd["view"].update(map(int,views))
                for p in pairs:
                    for matrix in p[3:]:
                        dd["pair"].update(map(tuple,matrix.tolist()))
                samples.append([float(v.detach()) for v in (loss,ce,ins,mv,*parts)])
            history.append({"pass":epoch,"loss":np.mean(samples,axis=0),"counts":dict(exposed)})
            if epoch in cfg["save_passes"]:
                p=path_for(out,fold,arm,epoch)
                p.parent.mkdir(parents=True,exist_ok=True)
                torch.save(model.state_dict(),p)
                receipt(p.with_suffix(".json"),{"checkpoint":file_sha256(p),"fold":fold,"arm":arm,
                    "pass":epoch,"dimension":dim,"route":route,"initializer":info["sha256"],
                    "gate":file_sha256(out/"observation_gate.json")})
            print(fold,arm,epoch,history[-1]["loss"][:4],flush=True)
        receipt(path_for(out,fold,arm,12).with_name("training.json"),{"fold":fold,"arm":arm,
             "history":history,"parameters":sum(p.numel() for p in model.parameters()),"gradient_receipts":gradients,
             "scheduled_and_actual_exposures":dict(exposed),"diversity":{s:{k:len(v) for k,v in c.items()} for s,c in diversity.items()},
             "dataset":{s:c["receipt"] for s,c in cache.items()},"train":ids,"inner":split["inner"],"held":split["held"],
             "initializer":info,"seconds":perf_counter()-started,"job":os.getenv("SLURM_JOB_ID"),
             "GPU":torch.cuda.get_device_name(),"torch":torch.__version__})


def main():
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path);p.add_argument("out",type=Path)
    p.add_argument("phase",choices=("outer","final"))
    a=p.parse_args()
    v17,plan=upstream(a.root);cfg=read_json(PROTOCOL)
    if a.phase=="outer":
        for fold in FOLDS:
            train(a.root,a.out,v17,plan,fold,variants(a.out)[1:],cfg)
    else:
        arm=sealed(a.out/"selection.json")["representation"]
        if arm!="B0":
            train(a.root,a.out,v17,plan,"final",(arm,),cfg)


if __name__=="__main__":
    main()
