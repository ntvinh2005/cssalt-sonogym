"""Train bounded Model A ablations and export synchronized measured reconstructions."""

import argparse
from pathlib import Path
from time import perf_counter
import os

import numpy as np
from scipy.spatial import cKDTree
import torch
from torch import nn
from torch.nn import functional as F

from run_stage1_confirmation import file_sha256,read_json
from .stage1_landmark_v6_data import check,sealed
from .stage1_landmark_v81_data import receipt
from .stage1_learned_labels import IGNORE
from .stage1_learned_surface import SurfaceUNet,block,decode,performance
from .stage1_multilane_clouds import fuse,write_cloud
from .stage1_model_a_v2_data import ARMS,SPEC,STAGES


class WideSurfaceUNet(SurfaceUNet):
    """Wider skip stages and dilated bottleneck with the archived column head."""
    def __init__(self):
        nn.Module.__init__(self)
        self.encoder0=block(1,12)
        self.encoder1=block(12,24)
        self.middle=block(24,32)
        self.middle[3]=nn.Conv2d(32,32,3,padding=2,dilation=2)
        self.decoder1=block(32+24,24)
        # Keep the eight-channel depth and NONE interface.
        self.decoder0=block(24+12,8)
        self.depth=nn.Conv2d(8,1,1)
        self.none=nn.Conv1d(16,1,1)


def model_for(arm):
    if arm not in ARMS:
        raise ValueError(arm)
    return WideSurfaceUNet() if arm=="MA3" else SurfaceUNet()


def losses(logits,target,spacing,weight):
    ce=F.cross_entropy(logits.float(),target,ignore_index=IGNORE,reduction="sum")/(target!=IGNORE).sum().clamp_min(1)
    if weight==0:
        return ce,ce,logits.new_zeros(())
    height=logits.shape[1]-1
    positive=(target>=0)&(target<height)
    distance=(torch.arange(height,device=target.device)[None,:,None]-target[:,None,:]).abs()*spacing
    mass=logits.float().softmax(1)[:,:height]
    depth=((mass*distance).sum(1)*positive).sum()/positive.sum().clamp_min(1)
    return ce+weight*depth,ce,depth


class Sample:
    def __init__(self,out,sid,dataset):
        p=out/"supervision"/sid
        for name,digest in dataset["cases"][sid]["files"].items():
            check(p/name,digest)
        self.images=np.load(p/"images.npy",mmap_mode="r")
        with np.load(p/"rays.npz",allow_pickle=False) as data:
            self.rays={k:data[k] for k in data.files}

    def batch(self,ix):
        return torch.from_numpy(np.asarray(self.images[ix],dtype=np.float32)).cuda(), torch.from_numpy(
            self.rays["target"][ix].astype(np.int64)).cuda()


def batches(records,frames,seed,batch_size):
    rng=np.random.default_rng(seed)
    samples=[(sid,int(i)) for sid,r in sorted(records.items())
             for i in rng.choice(len(r.images),frames,replace=len(r.images)<frames)]
    shuffled=rng.permutation(len(samples))
    for k in range(0,len(shuffled),batch_size):
        pairs=[samples[i] for i in shuffled[k:k+batch_size]]
        image=np.stack([records[s].images[i] for s,i in pairs]).astype(np.float32)
        target=np.stack([records[s].rays["target"][i] for s,i in pairs]).astype(np.int64)
        yield torch.from_numpy(image).cuda(),torch.from_numpy(target).cuda()


@torch.inference_mode()
def columns(model,sample,idx,cfg):
    parts=[]
    for ix in np.array_split(idx,max(1,int(np.ceil(len(idx)/cfg["batch_size"])))):
        image,_=sample.batch(ix)
        prob=model(image).float().softmax(1)
        parts.append([x.cpu().numpy() for x in decode(prob,round(cfg["neighborhood_mm"]/cfg["spacing_mm"]))])
    return [np.concatenate(x) for x in zip(*parts,strict=True)]


def assess(model,records,cfg,points):
    seen={}
    for sid,sample in records.items():
        rng=np.random.default_rng(cfg["seed"])
        ix=np.sort(rng.choice(len(sample.images),min(cfg["validation_frames_per_anatomy"],len(sample.images)),replace=False))
        decoded=columns(model,sample,ix,cfg)
        seen[sid]=[performance(sample.rays["target"][ix],*decoded,t,cfg) for t in points]
    result=[]
    for i,t in enumerate(points):
        metrics={s:r[i] for s,r in seen.items()}
        for r in metrics.values():
            if not r["positive_columns"] or not r["negative_columns"]:
                raise ValueError("Fitting-side sample needs positive and NONE targets")
        result.append({"threshold":t,"anatomy_macro_f1":float(np.mean([x["f1"] or 0 for x in metrics.values()])),
                       "macro_specificity":float(np.mean([x["none_specificity"] for x in metrics.values()])),
                       "case_metrics":metrics})
    return result


def train(out,stage,arm,records,split,cfg,dataset_hash):
    dest=out/"fits"/stage/arm
    p=dest/"seal.json"
    if p.exists():
        card=sealed(p)
        check(dest/"checkpoint.pt",card["checkpoint"])
        if card["dataset"]!=dataset_hash or card["split"]!=split:
            raise ValueError("Sealed training split differs")
        return card
    dest.mkdir(parents=True,exist_ok=True)
    torch.manual_seed(cfg["seed"]+STAGES.index(stage))
    model=model_for(arm).cuda()
    opt=torch.optim.AdamW(model.parameters(),lr=cfg["learning_rate"],weight_decay=.01)
    scale=torch.cuda.amp.GradScaler()
    torch.cuda.reset_peak_memory_stats()
    fit={s:records[s] for s in split["fit"]}
    selection={s:records[s] for s in split["selection"]}
    calibration={s:records[s] for s in split["calibration"]}
    best=-1.; updates=0; history=[]; started=perf_counter(); counts=np.zeros(3,dtype=np.int64)
    weight=cfg["depth_lambda_per_mm"] if arm=="MA2" else 0.
    for epoch in range(cfg["epochs"]):
        model.train()
        error=[]
        for image,target in batches(fit,cfg["frames_per_anatomy_per_epoch"],cfg["seed"]+epoch,cfg["batch_size"]):
            with torch.cuda.amp.autocast(dtype=torch.float16):
                loss,ce,depth=losses(model(image),target,cfg["spacing_mm"],weight)
            opt.zero_grad(set_to_none=True)
            scale.scale(loss).backward()
            scale.step(opt)
            scale.update()
            error.append([float(x.detach()) for x in (loss,ce,depth)])
            counts+=torch.stack((((target>=0)&(target<200)).sum(),(target==200).sum(),(target==IGNORE).sum())).cpu().numpy()
            updates+=1
        model.eval()
        val=assess(model,selection,cfg,[.53])[0]
        accuracy=val["anatomy_macro_f1"]
        history.append({"epoch":epoch+1,"loss_ce_depth":np.mean(error,axis=0),"validation":val})
        if accuracy>best:
            best=accuracy
            chosen=epoch+1
            torch.save(model.state_dict(),dest/"checkpoint.pt")
        receipt(dest/"history.json",history)
        print(stage,arm,epoch+1,round(accuracy,4),"elapsed",round(perf_counter()-started,1),flush=True)
    model.load_state_dict(torch.load(dest/"checkpoint.pt",map_location="cuda",weights_only=True))
    calibration_curve=assess(model,calibration,cfg,cfg["threshold_grid"])
    # Preserve the precision/recall operating criterion from the original study.
    operating=max(calibration_curve,key=lambda r:(r["anatomy_macro_f1"],r["macro_specificity"],r["threshold"]))
    receipt(dest/"calibration.json",calibration_curve)
    card={"stage":stage,"arm":arm,"split":split,"dataset":dataset_hash,"protocol":file_sha256(SPEC),
          "checkpoint":file_sha256(dest/"checkpoint.pt"),"history":file_sha256(dest/"history.json"),
          "calibration":file_sha256(dest/"calibration.json"),"threshold":operating["threshold"],
          "selection_f1":best,"calibration_f1":operating["anatomy_macro_f1"],"epoch":chosen,
          "parameters":sum(p.numel() for p in model.parameters()),"updates":updates,
          "frames_exposed":cfg["epochs"]*cfg["frames_per_anatomy_per_epoch"]*len(fit),
          "exposed_columns":dict(zip(("positive","none","ignore"),counts,strict=True)),
          "seconds":perf_counter()-started,"peak_cuda_bytes":torch.cuda.max_memory_allocated(),
          "job":os.environ.get("SLURM_JOB_ID"),"device":torch.cuda.get_device_name()}
    receipt(p,card)
    return card


def project(rays,row,col,frames):
    return (rays["origin"][frames]+((np.asarray(col,dtype=np.float32)-75)*.5)[:,None]*rays["basis"][frames,:,0]
            +(row*.5)[:,None]*rays["basis"][frames,:,2]).astype(np.float32)


def consensus(xyz,frame,lanes,origin,strong,radius,baseline):
    """Keep all individually qualified returns and add only corroborated weak returns."""
    keep=strong.copy()
    for lane in np.unique(lanes):
        query=np.flatnonzero((lanes==lane)&~strong)
        peers=np.flatnonzero((lanes!=lane)&strong)
        if not len(query) or not len(peers):
            continue
        tree=cKDTree(xyz[peers])
        distance,match=tree.query(xyz[query],k=min(8,len(peers)),distance_upper_bound=radius)
        distance=np.asarray(distance).reshape(len(query),-1)
        match=np.asarray(match).reshape(len(query),-1)
        j=peers[np.minimum(match,len(peers)-1)]
        separated=np.linalg.norm(origin[frame[query],None]-origin[frame[j]],axis=2)>=baseline
        keep[query]=np.any(np.isfinite(distance)&separated,axis=1)
    return keep


def raw_cloud(rays,decoded,threshold,cfg,adaptive=False):
    row,score,none=decoded
    low=threshold-cfg["fusion_score_band"] if adaptive else threshold
    fr,col=np.where((score>=low)&(score>none))
    depth=row[fr,col]
    xyz=project(rays,depth,col,fr)
    lane=rays["lane"][fr]
    keep=(consensus(xyz,fr,lane,rays["origin"],score[fr,col]>=threshold,cfg["agreement_radius_mm"],
                    cfg["min_view_baseline_mm"]) if adaptive else np.ones(len(fr),bool))
    return {"xyz_mm":xyz[keep],"frame":rays["frame"][fr[keep]].astype(np.int32),
            "lane":lane[keep].astype(np.int32),"pixel_row":depth[keep].astype(np.uint16),
            "pixel_col":col[keep].astype(np.uint16),"score":score[fr[keep],col[keep]].astype(np.float32)}


def reconstruct(out,sid,arm,sample,decoded,threshold,cfg,*,adaptive=False):
    from .stage1_multilane_clouds import read_cloud
    started=perf_counter()
    folder=out/"reconstruction"/arm/sid
    folder.mkdir(parents=True,exist_ok=True)
    raw=raw_cloud(sample.rays,decoded,threshold,cfg,adaptive)
    cloud=fuse(raw,cfg["voxel_mm"])
    for name,row in (("raw",raw),("fused",cloud)):
        path=folder/f"A_{name}"
        write_cloud(path,row)
        np.testing.assert_array_equal(read_cloud(path.with_suffix(".npz"))["xyz_mm"],row["xyz_mm"])
    np.savez_compressed(folder/"columns.npz",row=decoded[0],confidence=decoded[1],none=decoded[2],
        frame=sample.rays["frame"],image_sha256=sample.rays["image_sha256"])
    receipt(folder/"actor.json",{"anatomy":sid,"threshold":threshold,"adaptive":adaptive,
        "raw":len(raw["xyz_mm"]),"fused":len(cloud["xyz_mm"]),"seconds":perf_counter()-started,
        "files":{n:file_sha256(folder/n) for n in ("A_raw.npz","A_fused.npz","columns.npz")}})


def run(out):
    cfg=read_json(SPEC)
    dataset=sealed(out/"dataset.json")
    check(SPEC,dataset["protocol_sha256"])
    if not torch.cuda.is_available():
        raise RuntimeError("No GPU in the allocated training job")
    torch.set_num_threads(2)
    digest=file_sha256(out/"dataset.json")
    locks={}
    for stage,split in dataset["splits"].items():
        participants=sum((split[k] for k in ("fit","selection","calibration")),[])
        records={s:Sample(out,s,dataset) for s in participants}
        cards={arm:train(out,stage,arm,records,split,cfg,digest) for arm in ARMS}
        choice=max(cards,key=lambda a:(cards[a]["selection_f1"],-cards[a]["parameters"],a))
        locks[stage]={"selected":choice,"fits":cards}
        del records
    receipt(out/"detector_lock.json",{"stages":locks,"protocol":file_sha256(SPEC),"dataset":digest})
    for stage,lock in locks.items():
        held=dataset["splits"][stage]["held"]
        inputs={sid:Sample(out,sid,dataset) for sid in held}
        for arm,card in lock["fits"].items():
            model=model_for(arm).cuda().eval()
            model.load_state_dict(torch.load(out/"fits"/stage/arm/"checkpoint.pt",map_location="cuda",weights_only=True))
            for sid,sample in inputs.items():
                start=perf_counter()
                result=columns(model,sample,np.arange(len(sample.images)),cfg)
                infer=perf_counter()-start
                reconstruct(out,sid,arm,sample,result,card["threshold"],cfg)
                if arm==lock["selected"]:
                    reconstruct(out,sid,"MA4",sample,result,card["threshold"],cfg,adaptive=True)
                receipt(out/"reconstruction"/arm/sid/"inference.json",{"seconds":infer,"frames":len(sample.images),
                        "detector_checkpoint":card["checkpoint"],"split":stage})
                print("Reconstructed",stage,arm,sid,flush=True)
        del inputs
    products={arm:{sid:file_sha256(out/"reconstruction"/arm/sid/"actor.json")
                   for sid in dataset["cases"]} for arm in (*ARMS,"MA4")}
    receipt(out/"reconstruction_lock.json",{"actors":products,"detector_lock":file_sha256(out/"detector_lock.json")})


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("out",type=Path)
    run(cli.parse_args().out)
