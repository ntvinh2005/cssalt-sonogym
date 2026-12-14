"""Registered observation features from original emitted A2 echo hits."""

import argparse
from functools import lru_cache
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from run_stage1_confirmation import file_sha256, read_json
from .stage1_landmark_v6_data import check, sealed
from .stage1_landmark_v17_data import FOLDS, V3, measured, paths
from .stage1_landmark_v26 import phase_cases, upstream
from .stage1_landmark_v81_data import emit, receipt
from .stage1_landmark_v92_evaluate import npz
from .stage1_model_a_v2 import model_for

PROTOCOL=Path("experiments/multi_anatomy/stage1_model_b_v31/protocol.json")


def cases(plan,phase):
    if phase=="inner":
        return phase_cases(plan,"fitting")
    if phase=="held":
        return phase_cases(plan,"held")
    return [(f,s) for f in (*FOLDS,"final") for s in plan["splits"][f]["fit"]]


def observation_public(root,plan,sid):
    source=root/V3/"supervision"/sid
    manifest=plan["cases"][sid]["files"]
    for n,h in manifest.items():
        check(source/n,h)
    # This archive also stores evaluator arrays. Read only registered pose metadata.
    with np.load(source/"rays.npz",allow_pickle=False) as bank:
        pose={k:bank[k] for k in ("frame","lane","origin","basis","image_sha256")}
    return np.load(source/"images.npy",mmap_mode="r"),pose


def verify_hits(raw,pose):
    frame=np.searchsorted(pose["frame"],raw["frame"])
    if (frame>=len(pose["frame"])).any():
        raise ValueError("Unknown acquisition frame in measured hits")
    np.testing.assert_array_equal(pose["frame"][frame],raw["frame"])
    np.testing.assert_array_equal(pose["lane"][frame],raw["lane"])
    r,c=raw["pixel_row"],raw["pixel_col"]
    xyz=(pose["origin"][frame]+((c.astype(float)-75)*.5)[:,None]*pose["basis"][frame,:,0]
         +(r*.5)[:,None]*pose["basis"][frame,:,2])
    error=np.linalg.norm(xyz-raw["xyz_mm"],axis=1)
    if error.max(initial=0.)>0.001:
        raise ValueError("Registered echo pixel does not recover its measured world position")
    return frame,error


def representatives(member,lane,score,size,cap):
    """Choose one echo per distinct lane, before giving any repeats further weight."""
    order=np.lexsort((np.arange(len(member)),-score,lane,member))
    a=order[np.r_[True,(np.diff(member[order])!=0)|(np.diff(lane[order])!=0)]]
    a=a[np.lexsort((a,-score[a],member[a]))]
    count=np.bincount(member[a],minlength=size)
    rank=np.arange(len(a))-np.repeat(np.cumsum(count)-count,count)
    at=rank<cap
    return a[at],rank[at],count


def patch_bank(images,frame,r,c,radius):
    q=images.shape[-2:]
    i=np.arange(-radius,radius+1)
    y=np.clip(r[:,None,None]+i[None,:,None],0,q[0]-1)
    x=np.clip(c[:,None,None]+i[None,None,:],0,q[1]-1)
    patch=images[frame[:,None,None],0,y,x].astype(np.float32)
    l=len(i)//2
    upper=patch[:,:l].mean(axis=(1,2))
    lower=patch[:,l+1:].mean(axis=(1,2))
    return np.column_stack((patch.mean(axis=(1,2)),patch.std(axis=(1,2)),patch[:,l,l],lower,upper,
        lower-upper,abs(np.diff(patch,axis=1)).mean(axis=(1,2)),abs(np.diff(patch,axis=2)).mean(axis=(1,2)),
        patch[:,l].mean(axis=1),np.max(patch,axis=(1,2))))


@lru_cache(maxsize=5)
def encoder(checkpoint,digest):
    check(Path(checkpoint),digest)
    device="cuda" if torch.cuda.is_available() else "cpu"
    net=model_for("MA3").to(device)
    net.load_state_dict(torch.load(checkpoint,map_location=device,weights_only=True))
    return net.eval()


@torch.inference_mode()
def image_features(net,images,frame,row,col,batch):
    """Sample the exact first encoder activation at a registered raw echo pixel."""
    result=np.zeros((len(row),12),np.float32)
    device=next(net.parameters()).device
    keep=np.unique(frame)
    ix=np.argsort(frame,kind="stable")
    sorted_frame=frame[ix]
    for i in range(0,len(keep),batch):
        ff=keep[i:i+batch]
        keep_ids=ix[np.searchsorted(sorted_frame,ff[0]):np.searchsorted(sorted_frame,ff[-1],side="right")]
        f=torch.from_numpy(np.array(images[ff],dtype=np.float32)).to(device)
        encoded=net.encoder0(F.pad(f,(0,(-f.shape[-1])%4,0,0),mode="replicate")).permute(0,2,3,1)
        hit=tuple(torch.as_tensor(x,device=device) for x in (
            np.searchsorted(ff,frame[keep_ids]),row[keep_ids].astype(int),col[keep_ids].astype(int)))
        result[keep_ids]=encoded[hit].cpu().numpy()
    return result


def bounded_pose_features(raw,pose,frame,n,member):
    dirs=pose["basis"][frame,:,2]
    steps=np.zeros(len(pose["frame"]))
    steps[1:]=np.linalg.norm(np.diff(pose["origin"],axis=0),axis=1)
    bad=np.r_[True,(np.diff(pose["lane"])!=0)|(np.diff(pose["frame"])!=1)|(steps[1:]>8.0)]
    segments=np.cumsum(bad)
    scatter=np.zeros((n,3))
    np.add.at(scatter,member,dirs)
    support=np.bincount(member,minlength=n)
    diversity=1-np.clip(np.linalg.norm(scatter,axis=1)/np.maximum(support,1),0,1)
    return dirs,support,diversity,segments


def scene(root,out,v17,plan,fold,sid,phase,cfg,net_features):
    dest=out/"observation"/phase/fold/f"{sid}.npz"
    if dest.with_suffix(".sha256").exists():
        check(dest,sealed(dest.with_suffix(".json"))["arrays"])
        return
    t=perf_counter()
    cloud=paths(root,v17,fold,sid,"D1")
    raw,fused,member=measured(cloud)
    xyz=fused["xyz_mm"]
    n=len(xyz)
    images,pose=observation_public(root,plan,sid)
    frame,error=verify_hits(raw,pose)
    dirs,repeats,diversity,segments=bounded_pose_features(raw,pose,frame,n,member)
    use,rank,lanes=representatives(member,raw["lane"],raw["score"],n,cfg["view_cap"])
    picked_frame=frame[use]
    r,c=raw["pixel_row"][use],raw["pixel_col"][use]
    patches=patch_bank(images,picked_frame,r,c,cfg["patch_radius_px"])
    route=sealed(cloud/"inference.json")
    model_stage=route["stage"]
    # Final D28 training A2 clouds use the original compatible outer checkpoints.
    if phase!="fit" or fold!="final":
        if model_stage!=fold or route["checkpoint"]!=plan["model_a"][fold]["checkpoint"]:
            raise ValueError("Observation branch crossed its actor fold")
    enc=np.zeros((len(use),12),np.float32)
    if net_features:
        cp=root/V3/"fits"/model_stage/"A2"/"checkpoint.pt"
        enc=image_features(encoder(str(cp),route["checkpoint"]),images,picked_frame,r,c,cfg["encoder_batch"])
    vector=np.column_stack((patches,enc,dirs[use],r*.005,raw["score"][use])).astype(np.float32)
    mask=np.zeros((n,cfg["view_cap"]),bool)
    weights=np.zeros(mask.shape,np.float32)
    view=np.zeros((*mask.shape,vector.shape[1]),np.float32)
    mask[member[use],rank]=True
    view[member[use],rank]=vector
    weights[member[use],rank]=np.maximum(.01,raw["score"][use])
    averaged=(view*weights[...,None]).sum(1)/weights.sum(1).clip(.01)[:,None]
    meta=np.column_stack((np.log1p(repeats),lanes,diversity)).astype(np.float32)
    order=np.argsort(member,kind="stable")
    pointer=np.r_[0,np.cumsum(repeats)]
    uncertainty=np.sqrt(np.bincount(member,weights=np.sum((raw["xyz_mm"]-xyz[member])**2,axis=1),
                                     minlength=n)/np.maximum(repeats,1))
    h=emit(dest,vertex_index=np.arange(n),xyz=xyz,raw_order=order.astype(np.int32),raw_ptr=pointer,
          raw_frame=raw["frame"],raw_lane=raw["lane"],raw_pixel=np.column_stack((raw["pixel_row"],raw["pixel_col"])),
          frame_ids=pose["frame"],frame_lane=pose["lane"],pose_origin=pose["origin"],pose_basis=pose["basis"],
          segment=segments,view=view.astype(np.float16),view_mask=mask,mean=averaged,meta=meta,
          repeats=repeats,lanes=lanes,direction_diversity=diversity,correspondence_rms_mm=uncertainty)
    receipt(dest.with_suffix(".json"),{"arrays":h,"scene":sid,"fold":fold,"phase":phase,"frames":len(images),
        "raw_hits":len(member),"vertices":n,"supported":int(mask.any(1).sum()),"multiple_lanes":int((lanes>1).sum()),
        "distinct_segments":int(segments.max()),"maximum_pixel_registration_error_mm":float(error.max(initial=0)),
        "max_raw_to_vertex_rms_mm":float(uncertainty.max(initial=0)),"cloud":str(cloud),
        "cloud_seal":file_sha256(cloud/"actor.json"),"A2_checkpoint":route["checkpoint"],
        "A2_dependencies":plan["model_a"][model_stage]["dependencies"],"encoder_available":net_features,
        "images_sha256":plan["cases"][sid]["files"]["images.npy"],"seconds":perf_counter()-t})
    print(phase,fold,sid,n,len(member),round(perf_counter()-t,2),flush=True)


def load(out,phase,fold,sid):
    dest=out/"observation"/phase/fold/f"{sid}.npz"
    r=sealed(dest.with_suffix(".json"))
    check(dest,r["arrays"])
    return npz(dest),r


def main():
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("phase",choices=("fit","inner","held"))
    p.add_argument("--shard",default=0,type=int)
    p.add_argument("--workers",default=1,type=int)
    p.add_argument("--patch-only",action="store_true")
    a=p.parse_args()
    torch.set_num_threads(1)
    v17,plan=upstream(a.root)
    spec=read_json(PROTOCOL)
    for fold,sid in cases(plan,a.phase)[a.shard::a.workers]:
        scene(a.root,a.out,v17,plan,fold,sid,a.phase,spec,not a.patch_only)


if __name__=="__main__":
    main()
