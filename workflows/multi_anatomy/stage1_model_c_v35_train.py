"""Train compact matched event classifiers, symmetric links and directed relations."""

import argparse
from collections import defaultdict
import json
import os
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

from run_stage1_confirmation import file_sha256
from .stage1_landmark_v6_data import check,sealed
from .stage1_landmark_v19_evaluate import write_csv
from .stage1_landmark_v34_c3 import spatial_context
from .stage1_landmark_v34_counting import BONE,GAP
from .stage1_landmark_v81_data import emit,receipt
from .stage1_landmark_v92_evaluate import npz
from .stage1_model_c_v35_capture import PROTOCOL
from .stage1_model_c_v35_model import C4

ARMS=("C3-SLIDE","C3-Context","C3-Spatial","Geometry","C4-Image","C4-Association","C4-Relative")


def relative(position,rotation,i,j):
    dx=position[j]-position[i]
    direction=np.einsum("ni,nij->nj",dx,rotation[i])/85.
    orientation=(np.swapaxes(rotation[i],1,2)@rotation[j]).reshape(-1,9)
    return np.concatenate((direction,orientation),axis=1).astype(np.float32)


def images_for_model(image):
    h,w=image.shape[1:]
    measured=image.astype(np.float32).reshape(len(image),h//2,2,w//2,2).mean((2,4))
    lo,hi=np.quantile(measured,(.05,.95),axis=(1,2)).astype(np.float32)
    return np.clip((measured-lo[:,None,None])/np.maximum(hi-lo,1e-6)[:,None,None],0,1)[:,None]


def training_pairs(events, ordinal, xyz, max_radius):
    """Only verified GAP observations form a pair target."""
    ids=np.flatnonzero((events==GAP)&(ordinal>0))
    bins={}
    if len(ids)<2:
        return bins
    i,j=np.triu_indices(len(ids),k=1)
    first,second=ids[i],ids[j]
    dist=np.linalg.norm(xyz[first]-xyz[second],axis=1)
    keep=(dist<=max_radius)&(dist>=.8)
    first,second,dist=first[keep],second[keep],dist[keep]
    delta=ordinal[second]-ordinal[first]
    # Adjacent classes require the intervening verified physical BONE event.
    x=-xyz[:,0]
    bone=events==BONE
    centers={k:np.median(x[ids[ordinal[ids]==k]]) for k in np.unique(ordinal[ids])}
    verified={k:bool(k in centers and k+1 in centers and np.any(
        bone&(ordinal==k)&(x>centers[k])&(x<centers[k+1]))) for k in range(1,5)}
    qualify=np.array([verified.get(int(k),False) for k in np.minimum(ordinal[first],ordinal[second])],bool)
    relation=np.where(delta==0,0,np.where(abs(delta)==1,np.where(qualify,np.where(delta>0,1,2),-1),3))
    for i in np.unique(relation):
        for hard in (0,1):
            difficult=(dist>8 if i==0 else dist<30)
            chosen=(relation==i)&(difficult==bool(hard))
            if np.any(chosen):
                code=np.minimum(ordinal[first],ordinal[second])*8+np.maximum(ordinal[first],ordinal[second])
                for event_pair in np.unique(code[chosen]):
                    select=chosen&(code==event_pair)
                    bins[(int(i),hard,int(event_pair))]=np.column_stack((first[select],second[select],relation[select]))
    return bins


class Scan:
    def __init__(self, path, cfg, supervised):
        self.path=path
        self.card=sealed(path/"observations.json")
        check(path/"observations.npz",self.card["arrays"])
        self.data=npz(path/"observations.npz")
        self.image=images_for_model(self.data["ultrasound"])
        p,r=self.data["position"],self.data["rotation"]
        self.position,self.rotation=p,r
        self.context,self.relative,self.mask=spatial_context(p,r,self.data["valid"],k=4,radius_mm=24)
        if not supervised:
            return
        labels=sealed(path/"supervision.json")
        if labels["measurements"]!=self.card["arrays"]:
            raise ValueError("Training labels do not identify the sealed measured scan")
        check(path/"supervision.npz",labels["arrays"])
        y=npz(path/"supervision.npz")
        self.event,self.ordinal=y["event"],y["ordinal"]
        self.pairs=training_pairs(self.event,self.ordinal,p,cfg["candidate_radius_mm"])
        self.events={}
        for i in (0,1,2):
            at=np.flatnonzero(self.event==i)
            result=[at[self.ordinal[at]==o] for o in np.unique(self.ordinal[at])]
            if result:
                self.events[i]=result

    def single(self, idx):
        tags=np.column_stack((idx,self.context[idx]))
        return self.image[tags],self.relative[idx],self.mask[idx]


def batches(scans,steps,seed,batch):
    rng=np.random.default_rng(seed)
    names=sorted(scans)
    paired=[s for s in names if scans[s].pairs]
    for _ in range(steps):
        c,p=[],[]
        for name in rng.choice(names,batch):
            groups=scans[name].events
            label=int(rng.choice(sorted(groups)))
            by_event=groups[label]
            ids=by_event[int(rng.integers(len(by_event)))]
            c.append((name,int(rng.choice(ids)),label))
        for j in range(batch):
            is_same=(j%2==0)
            # Balance positive and negative cases before selecting a physical pair.
            compatible=[sid for sid in paired if any((kind==0)==is_same for kind,_,_ in scans[sid].pairs)]
            name=rng.choice(compatible)
            opts=sorted(k for k in scans[name].pairs if (k[0]==0)==is_same)
            group=scans[name].pairs[opts[int(rng.integers(len(opts)))]]
            a,b,y=group[int(rng.integers(len(group)))]
            if rng.random()<.5:
                a,b=b,a
                y={1:2,2:1}.get(int(y),int(y))
            p.append((name,int(a),int(b),int(y)))
        yield c,p


def batch_data(scans, choices, device):
    packed=[scans[case].single(np.array([i])) for case,i in choices]
    return tuple(torch.from_numpy(np.concatenate(parts)).to(device) for parts in zip(*packed,strict=True))


def encode_batch(net,pixels,context,mask):
    batch,width=pixels.shape[:2]
    embedding=net.raw_image(pixels.flatten(0,1)).reshape(batch,width,32)
    return net.embed(embedding[:,0],embedding[:,1:],context,mask)


def train_model(scans, arm, out, cfg, device):
    torch.manual_seed(cfg["seed"])
    net=C4(arm).to(device)
    opt=torch.optim.AdamW(net.parameters(),lr=cfg["learning_rate"],weight_decay=.0001)
    trace=[]
    unique=set()
    pair_types=np.zeros(5,dtype=int)
    pair_events=set()
    gradients={"association":[],"relative":[]}
    started=time.monotonic()
    for step,(c,links) in enumerate(batches(scans,cfg["updates"],cfg["seed"],cfg["batch_size"]),1):
        rows=[(s,i) for s,i,_ in c]
        unique.update(rows)
        if net.learned_assoc:
            rows += [(s,i) for s,i,_,_ in links]+[(s,j) for s,_,j,_ in links]
        encoded=encode_batch(net,*batch_data(scans,rows,device))
        n=len(c)
        cls=F.cross_entropy(net.classifier(encoded[:n]),torch.tensor([y for _,_,y in c],device=device))
        assoc=rel=torch.zeros((),device=device)
        if net.learned_assoc:
            a,b=encoded[n:n+len(links)],encoded[n+len(links):]
            rf,rev=[],[]
            for case,i,j,y in links:
                scan=scans[case]
                rf.append(relative(scan.position,scan.rotation,np.array([i]),np.array([j]))[0])
                rev.append(relative(scan.position,scan.rotation,np.array([j]),np.array([i]))[0])
                pair_types[y+1]+=1
                pair_events.add((case,*sorted((int(scan.ordinal[i]),int(scan.ordinal[j])))))
            forward=torch.from_numpy(np.asarray(rf)).to(device)
            backward=torch.from_numpy(np.asarray(rev)).to(device)
            target=torch.tensor([p[-1] for p in links],device=device)
            assoc=F.binary_cross_entropy_with_logits(net.link(a,b,forward,backward),(target==0).float())
            use=target>=0
            if net.learned_relative and use.any():
                rel=F.cross_entropy(net.order(a[use],b[use],forward[use],backward[use]),target[use])
        opt.zero_grad(set_to_none=True)
        objective=cls+cfg["association_weight"]*assoc+cfg["relative_weight"]*rel
        objective.backward()
        if step in (1,100,250,cfg["updates"]):
            for layer in gradients:
                head=getattr(net,layer)
                gradients[layer].append(float(sum(p.grad.square().sum().item() for p in head.parameters()
                                                   if p.grad is not None)**.5))
            trace.append(dict(update=step,classification=float(cls.detach()),association=float(assoc.detach()),
                              relative=float(rel.detach()),association_grad=gradients["association"][-1],
                              relative_grad=gradients["relative"][-1]))
        opt.step()
    out.mkdir(parents=True,exist_ok=True)
    path=out/"checkpoint.pt"
    torch.save(net.state_dict(),path)
    write_csv(out/"loss.csv",trace)
    receipt(out/"fit.json",dict(checkpoint=file_sha256(path),arm=arm,train=sorted(scans),updates=cfg["updates"],
            unique_classification_centers=len(unique),classification_draws=cfg["updates"]*cfg["batch_size"],
            ordered_pair_draws=pair_types.tolist(),unique_physical_event_pairs=len(pair_events),
            gradient_samples=gradients,seconds=time.monotonic()-started,job=os.getenv("SLURM_JOB_ID"),
            public_inputs={k:s.card["arrays"] for k,s in scans.items()},model_a_or_b_inputs=False))
    if net.learned_assoc and not max(gradients["association"]):
        raise ValueError("Association pseudo-training without gradients")
    if net.learned_relative and not max(gradients["relative"]):
        raise ValueError("Relative pseudo-training without gradients")
    return net


@torch.inference_mode()
def predictions(net,scan,cfg,device,shuffle=False):
    net.eval()
    pixels=torch.from_numpy(scan.image).to(device)
    indices=np.arange(len(pixels))
    if shuffle:
        indices=np.roll(indices,max(1,len(indices)//3))
    z=torch.cat([net.raw_image(pixels[i]) for i in np.array_split(indices,max(1,len(pixels)//64))])
    e=net.embed(z,z[scan.context],torch.from_numpy(scan.relative).to(device),torch.from_numpy(scan.mask).to(device))
    probability=net.classifier(e).softmax(dim=1).cpu().numpy()
    n=len(pixels)
    assoc=np.zeros((n,n),dtype=np.float32)
    order=np.zeros((n,n,4),dtype=np.float32)
    if not net.learned_assoc:
        return probability,assoc,order
    i,j=np.triu_indices(n,k=1)
    near=np.linalg.norm(scan.position[i]-scan.position[j],axis=1)<=cfg["candidate_radius_mm"]
    i,j=i[near],j[near]
    for ix in np.array_split(np.arange(len(i)),max(1,int(np.ceil(len(i)/4096)))):
        if not len(ix):
            continue
        a,b=i[ix],j[ix]
        rf=torch.from_numpy(relative(scan.position,scan.rotation,a,b)).to(device)
        rev=torch.from_numpy(relative(scan.position,scan.rotation,b,a)).to(device)
        confidence=net.link(e[a],e[b],rf,rev).sigmoid().cpu().numpy()
        assoc[a,b]=assoc[b,a]=confidence
        if net.learned_relative:
            vector=net.order(e[a],e[b],rf,rev).softmax(dim=1).cpu().numpy()
            order[a,b]=vector
            order[b,a]=vector[:,[0,2,1,3]]
    return probability,assoc,order


def run(dataset, out, cfg):
    card=sealed(dataset/"dataset.json")
    fit={}
    for source in card["records"]:
        case=source["case"]
        if source["role"]=="fit" and source.get("qualified",0)>0:
            if case not in cfg["fit"]:
                raise ValueError("Evaluation anatomy cannot enter fitting")
            fit[case]=Scan(dataset/case/"direct",cfg,True)
    supporting=[s for s,v in fit.items() if ({k for k,_,_ in v.pairs}>={0,1,3} or {k for k,_,_ in v.pairs}>={0,2,3})]
    n_observations=sum(int((s.event>=0).sum()) for s in fit.values())
    gate=len(fit)>=cfg["minimum_fitting_cases"] and len(supporting)>=6
    receipt(out/"training_gate.json",dict(fitting=list(fit),pair_supported=supporting,fit_unique_images=n_observations,
           target_images=cfg["minimum_fitting_observations"],dataset=file_sha256(dataset/"dataset.json"),
           decision="train_compact" if gate else "supervision_unavailable",
           rationale="Training feasibility requires 12 represented fitting anatomies and six with repeated GAP, observed adjacent, and nonadjacent relations. The 1,200-image target is reported separately."))
    if not gate:
        return
    inventories={}
    for row in card["records"]:
        key=(row["case"],row["arm"])
        if row["role"] in ("validation","held") and row.get("valid",0):
            inventories[key]=Scan(dataset/key[0]/key[1],cfg,False)
    for arm in ARMS:
        model=train_model(fit,arm,out/arm,cfg,torch.device("cuda" if torch.cuda.is_available() else "cpu"))
        fit_card=sealed(out/arm/"fit.json")
        for (case,mode),scan in inventories.items():
            for condition in (("native","shuffled") if arm=="C4-Relative" else ("native",)):
                t=time.monotonic()
                p,a,r=predictions(model,scan,cfg,next(model.parameters()).device,condition=="shuffled")
                file=out/arm/"predictions"/case/mode/f"{condition}.npz"
                sha=emit(file,probability=p,association=a,relation=r)
                receipt(file.with_suffix(".json"),dict(arrays=sha,scan=scan.card["arrays"],checkpoint=fit_card["checkpoint"],
                                                     duration_s=time.monotonic()-t))
        print("sealed",arm,fit_card["checkpoint"],flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("dataset",type=Path)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    torch.set_num_threads(1)
    run(a.dataset,a.out,json.loads(PROTOCOL.read_text()))


if __name__=="__main__":
    main()
