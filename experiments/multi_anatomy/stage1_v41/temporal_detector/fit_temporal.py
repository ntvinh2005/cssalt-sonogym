"""Matched contextual models on native served image streams."""
import argparse
from collections import defaultdict
import csv
from hashlib import sha256
import json
from pathlib import Path
from time import monotonic

import numpy as np
from scipy.spatial import cKDTree
import torch
from torch import nn

from prepare_context import OFFSETS
from real import evaluation_module
from score import checkpoint
from workflows.multi_anatomy.stage1_learned_surface import decode
from workflows.multi_anatomy.stage1_model_a_v2 import WideSurfaceUNet


GRID = np.asarray((.03,.06,.1,.2,.3,.45,.6,.75,.9))
VARIANTS = {"center":(), "native3":(-1,1), "native5":(-2,-1,1,2),
            "causal5":(-4,-3,-2,-1), "repeat5":(-2,-1,1,2), "shuffle5":(-2,-1,1,2),
            "native9":OFFSETS, "pose5":(-2,-1,1,2)}


class TemporalDetector(nn.Module):
    def __init__(self, initialization=None):
        super().__init__()
        self.base=WideSurfaceUNet()
        if initialization:
            self.base.load_state_dict(torch.load(initialization,map_location="cpu",weights_only=True))
        self.fuse=nn.Sequential(nn.Conv2d(17,8,3,padding=1),nn.SiLU(),nn.Conv2d(8,1,1))
        self.pose_gain=nn.Linear(48,8,bias=False)
        nn.init.zeros_(self.fuse[-1].weight)
        nn.init.zeros_(self.fuse[-1].bias)
        nn.init.zeros_(self.pose_gain.weight)

    def forward(self, center, neighboring, supported, poses):
        masks=supported[...,None,None].to(center.dtype)
        gains=1+.5*torch.tanh(self.pose_gain(poses.flatten(1)))[...,None,None]
        difference=(neighboring-center)*masks*gains
        change=self.fuse(torch.cat((center,difference,masks.expand_as(difference)),dim=1))
        return self.base(center+change*supported.any(1)[:,None,None,None])


class Sweep:
    def __init__(self,source,context,row,raster):
        self.row,self.raster=row,raster
        name=row["scan"]
        self.images=np.load(source/name/"images.npy",mmap_mode="r")
        self.targets=np.load(source/name/"positive.npy",mmap_mode="r")
        with np.load(source/name/"reference.npz") as f:
            self.ref,self.bounds,self.frames=(f[k] for k in ("points","offsets","frames"))
        self.held=np.flatnonzero(np.diff(self.bounds)>0)
        self.train=np.flatnonzero(self.targets.any(axis=(1,2)))
        self.trees={}
        if context is None:
            return
        path=context/name/"frames.npy"
        self.context=np.load(path,mmap_mode="r") if path.exists() else None
        with np.load(context/name/"contract.npz") as f:
            np.testing.assert_array_equal(self.frames,f["frame"])
            self.support,self.pose,self.pose_ok=(f[k] for k in ("valid","pose","motion_ok"))

    def read(self,frames,variant):
        center=np.asarray(self.images[frames])[:,None]
        n=len(frames)
        data=np.zeros((n,8,200,150),np.float16)
        support=np.zeros((n,8),bool)
        offsets=np.zeros((n,8,6),np.float32)
        selected=[OFFSETS.index(k) for k in VARIANTS[variant]]
        if selected and self.context is not None:
            for j,frame in enumerate(frames):
                order=(np.random.default_rng(410035+4297*int(frame)).permutation(selected)
                       if variant=="shuffle5" else selected)
                for dest,source in zip(selected,order,strict=True):
                    if not self.support[frame,source]:
                        continue
                    support[j,dest]=True
                    data[j,dest]=center[j,0] if variant=="repeat5" else self.context[frame,source]
                    if variant=="pose5" and self.pose_ok[frame,source]:
                        offsets[j,dest]=self.pose[frame,source]/np.array((5,5,5,.1,.1,.1))
        return center,data,support,offsets

    def target(self,frame):
        return np.unpackbits(self.targets[frame],axis=0,count=200).astype(bool)

    def ref_tree(self,frame):
        if int(frame) not in self.trees:
            lo,hi=self.bounds[frame:frame+2]
            self.trees[int(frame)]=cKDTree(self.ref[lo:hi])
        return self.trees[int(frame)]


def tensors(blobs,device):
    return tuple(torch.as_tensor(b,device=device,dtype=torch.bool if b.dtype==bool else torch.float32) for b in blobs)


def sampled(grouped,people,rng,n,device,variant=None):
    buffers=[[] for _ in range(6 if variant is not None else 3)]
    for person in rng.choice(people,n):
        groups=grouped[person]
        scans=groups[rng.choice(sorted(groups))]
        s=scans[rng.integers(len(scans))]
        i=int(rng.choice(s.train))
        images=tuple(v[0] for v in s.read([i],variant)) if variant is not None else (np.asarray(s.images[i])[None],)
        for place,value in zip(buffers,images+(s.target(i),s.raster.valid),strict=True):
            place.append(value)
    return tensors([np.stack(v) for v in buffers],device)


def loss_function(logits,positive,valid):
    rows=logits[:,:-1].float()
    allowed=rows.masked_fill(~positive,-1e4)
    all_depth=torch.cat((rows.masked_fill(~valid,-1e4),logits[:,-1:].float()),1)
    use=positive.any(1)
    return ((all_depth.logsumexp(1)-allowed.logsumexp(1))*use).sum()/use.sum().clamp_min(1)


def points_curve(sweep,index,rows,confidence,none):
    total=np.zeros((len(GRID),4))
    for i,fr in enumerate(index):
        y=rows[i]
        x=np.arange(len(y))
        good=(confidence[i]>none[i]) & sweep.raster.valid[y,x]
        scores=confidence[i,good]
        points=sweep.raster.prediction(y[good],x[good])
        ref=sweep.ref_tree(fr)
        best_ref=np.full(len(ref.data),-np.inf)
        matched=np.zeros(len(points),bool)
        if len(points):
            links=ref.sparse_distance_matrix(cKDTree(points),1,output_type="ndarray")
            matched[links["j"]]=True
            np.maximum.at(best_ref,links["i"],scores[links["j"]])
        for j,k in enumerate(GRID):
            keep=scores>=k
            total[j]+=(keep.sum(),(keep&matched).sum(),(best_ref>=k).sum(),len(best_ref))
    return total


def rates(counts):
    pred,hits,recovered,ref=counts.T
    p=hits/np.maximum(pred,1)
    r=recovered/np.maximum(ref,1)
    return np.column_stack((p,r,2*p*r/np.maximum(p+r,1e-15)))


def infer(model,sweep,index,device,variant=None):
    model.eval()
    batches=[]
    valid=torch.from_numpy(sweep.raster.valid).to(device)
    with torch.inference_mode():
        for a in range(0,len(index),32):
            batch=index[a:a+32]
            inputs=tensors(sweep.read(batch,variant) if variant is not None else (np.asarray(sweep.images[batch])[:,None],),device)
            logits=model(*inputs).float()
            logits[:,:-1]=logits[:,:-1].masked_fill(~valid,-1e4)
            batches.append([r.cpu().numpy() for r in decode(logits.softmax(1),2)])
    return [np.concatenate(group) for group in zip(*batches,strict=True)]


def select(model,sweeps,variant,device,stride):
    stats=defaultdict(lambda:np.zeros((len(GRID),4)))
    for sweep in sweeps:
        index=sweep.held[::stride]
        stats[sweep.row["modality"]]+=points_curve(sweep,index,*infer(model,sweep,index,device,variant))
    macro=np.mean([rates(group)[:,2] for group in stats.values()],axis=0)
    best=max(range(len(GRID)),key=lambda i:(macro[i],-abs(GRID[i]-.45),GRID[i]))
    return best,float(macro[best])


def write_csv(path,rows):
    with path.open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def fit(args,variant,fold,scans,grouped,init):
    device=torch.device(args.device)
    out=args.output/"fits"/variant/f"fold_{fold['fold']:02d}"
    out.mkdir(parents=True,exist_ok=True)
    if (out/"complete.json").exists():
        return
    torch.manual_seed(args.seed+fold["fold"])
    rng=np.random.default_rng(args.seed+fold["fold"])
    model=TemporalDetector(init).to(device)
    opt=torch.optim.AdamW([dict(params=model.base.parameters(),lr=.0001),
                           dict(params=list(model.fuse.parameters())+list(model.pose_gain.parameters()),lr=.0003)],
                          weight_decay=.0001)
    schedule=torch.optim.lr_scheduler.CosineAnnealingLR(opt,args.epochs)
    validation=[s for s in scans if s.row["subject"]==fold["validation"]]
    testing=[s for s in scans if s.row["subject"]==fold["test"]]
    best,best_epoch,step=-1,0,0
    history=[]
    t=monotonic()
    gradients=set()
    for epoch in range(1,args.epochs+1):
        total=0.
        model.train()
        for _ in range(args.exposure//args.batch_size):
            *inputs,positive,mask=sampled(grouped,fold["train"],rng,args.batch_size,device,variant)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type,dtype=torch.bfloat16,enabled=device.type=="cuda"):
                loss=loss_function(model(*inputs),positive,mask)
            loss.backward()
            if step<10:
                for name,p in model.named_parameters():
                    if p.grad is not None and torch.count_nonzero(p.grad):
                        gradients.add(name)
            torch.nn.utils.clip_grad_norm_(model.parameters(),10,error_if_nonfinite=True)
            opt.step()
            total+=float(loss.detach())
            step+=1
        which,score=select(model,validation,variant,device,8)
        history.append(dict(epoch=epoch,loss=total/(args.exposure//args.batch_size),validation_f1=score,
                            validation_threshold=float(GRID[which]),gradient_updates=step,
                            encoder_lr=opt.param_groups[0]["lr"],context_lr=opt.param_groups[1]["lr"]))
        schedule.step()
        if score>best+1e-6:
            best,best_epoch=score,epoch
            torch.save(model.state_dict(),out/"best.pt")
        if epoch-best_epoch>=args.patience:
            break
    if not any(k.startswith("base.") for k in gradients) or (
            variant!="center" and any(s.support.any() for s in scans if s.row["subject"] in fold["train"])
            and not any(k.startswith("fuse.") for k in gradients)):
        raise RuntimeError("Expected anatomy/context trainable parameters had no active gradient")
    write_csv(out/"history_private.csv",history)
    model.load_state_dict(torch.load(out/"best.pt",map_location=device,weights_only=True))
    which,score=select(model,validation,variant,device,1)
    rows=[]
    predictions=out/"predictions_private"
    predictions.mkdir(exist_ok=True)
    for scan in testing:
        index=scan.held
        decoded=infer(model,scan,index,device,variant)
        np.savez_compressed(predictions/(scan.row["scan"]+".npz"),index=index,row=decoded[0],
                            confidence=decoded[1],none=decoded[2],gate=float(GRID[which]))
        for label,use in (("all",np.ones(len(index),bool)),
                          ("native5_support",scan.support[index][:,[2,3,4,5]].any(1))):
            if not use.any():
                continue
            counts=points_curve(scan,index[use],*[d[use] for d in decoded])
            for i,v in enumerate(counts):
                rows.append(dict(subject=fold["test"],scan=scan.row["scan"],protocol=scan.row["protocol"],
                                 variant=variant,subgroup=label,threshold=float(GRID[i]),operating=i==which,
                                 prediction=int(v[0]),pred_hits=int(v[1]),ref_hits=int(v[2]),reference=int(v[3]),
                                 frames=int(use.sum())))
    write_csv(out/"held_private.csv",rows)
    receipt=dict(variant=variant,fold=fold,optimizer_steps=step,frame_exposures=step*args.batch_size,
                 epochs_executed=len(history),selected_epoch=best_epoch,val_selected_threshold=float(GRID[which]),
                 val_selected_f1=score,checkpoint_sha256=sha256((out/"best.pt").read_bytes()).hexdigest(),
                 initialization_sha256=sha256(init.read_bytes()).hexdigest(),
                 parameters=sum(p.numel() for p in model.parameters()),
                 active_fusion_first_ten=sum(n.startswith("fuse.") for n in gradients),
                 active_pose_first_ten=sum(n.startswith("pose_") for n in gradients),elapsed_s=monotonic()-t)
    (out/"complete.json").write_text(json.dumps(receipt,indent=2)+"\n")
    print(variant,fold["fold"],best_epoch,step,f"{score:.3f}",f"{receipt['elapsed_s']:.1f}s",flush=True)


def environment(args,context=None):
    source=json.loads((args.cache/"manifest.json").read_text())
    _, evaluator, _, _=evaluation_module(
        args.v4/"experiments/multi_anatomy/stage1_model_a_v4/vendor/cavalcanti_v3.py",args.external)
    evaluator.DATA=args.data
    rasters={m:evaluator.Raster(m) for m in ("robotic","handheld")}
    scans=[Sweep(args.cache,context,row,rasters[row["modality"]]) for row in source["scans"]]
    grouped=defaultdict(lambda:defaultdict(list))
    for scan in scans:
        grouped[scan.row["subject"]][scan.row["modality"]].append(scan)
    return source,scans,grouped


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("v4","external","data","cache","context","output","root","prior"):
        p.add_argument("--"+key,type=Path,required=True)
    p.add_argument("--variants",nargs="+",choices=VARIANTS,default=list(VARIANTS)[:6])
    p.add_argument("--folds",nargs="+",type=int)
    p.add_argument("--device",default="cuda")
    p.add_argument("--epochs",type=int,default=18)
    p.add_argument("--patience",type=int,default=5)
    p.add_argument("--exposure",type=int,default=768)
    p.add_argument("--batch-size",type=int,default=16)
    p.add_argument("--seed",type=int,default=414025)
    args=p.parse_args()
    if args.exposure%args.batch_size:
        raise ValueError("Exposure must fill complete batches")
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    geometry=json.loads((args.context/"manifest.json").read_text())
    if sha256((args.cache/"manifest.json").read_bytes()).hexdigest()!=geometry["adaptation_manifest_sha256"]:
        raise ValueError("V40 cache or fold seal changed")
    source,scans,grouped=environment(args,args.context)
    init,_=checkpoint(args.root,args.prior,args.v4/"artifacts/model-a-v4","A")
    for variant in args.variants:
        for fold in source["folds"]:
            if args.folds is None or fold["fold"] in args.folds:
                fit(args,variant,fold,scans,grouped,init)


if __name__=="__main__":
    main()
