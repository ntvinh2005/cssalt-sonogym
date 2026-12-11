"""Add corroborated measurements without changing any archived representative."""

from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from run_stage1_confirmation import file_sha256
from .stage1_landmark_v6_data import check, fusion_membership, sealed
from .stage1_landmark_v81_data import receipt
from .stage1_landmark_v92_evaluate import npz
from .stage1_model_a_v2 import raw_cloud
from .stage1_multilane_clouds import fuse, read_cloud, stack, subset, voxel_indices, write_cloud


def append_new_voxels(baseline, fused, proposals, voxel):
    old=voxel_indices(fused["xyz_mm"],voxel)
    new=voxel_indices(proposals["xyz_mm"],voxel)
    _,group=np.unique(np.concatenate((old,new)),axis=0,return_inverse=True)
    extra=subset(proposals,~np.isin(group[len(old):],group[:len(old)]))
    fresh=fuse(extra,voxel)
    raw=stack([baseline,extra])
    output={k:np.concatenate((v,fresh[k])) for k,v in fused.items()}
    for key,value in fused.items():
        np.testing.assert_array_equal(output[key][:len(value)],value)
    fusion_membership(raw,output,voxel)
    return raw,output


def corroborated(cloud,rays,minimum,radius):
    """Require another measured lane and a separate pose for every accepted addition."""
    xyz=cloud["xyz_mm"]
    lanes=cloud["lane"]
    origins=rays["origin"][np.searchsorted(rays["frame"],cloud["frame"])]
    keep=np.zeros(len(xyz),bool)
    for lane in np.unique(lanes):
        query=np.flatnonzero(lanes==lane)
        other=np.flatnonzero(lanes!=lane)
        if not len(other):
            continue
        distance, match=cKDTree(xyz[other]).query(xyz[query],k=min(8,len(other)),distance_upper_bound=radius)
        j=other[np.asarray(match).reshape(len(query),-1).clip(max=len(other)-1)]
        separated=np.linalg.norm(origins[query,None]-origins[j],axis=2)>=minimum
        keep[query]=np.any(np.isfinite(distance).reshape(len(query),-1)&separated,axis=1)
    return subset(cloud,keep)


def additive(out,sid,arm,dataset,cfg):
    destination=out/"reconstruction"/"A4"/sid
    stamp=destination/"actor.json"
    if stamp.with_suffix(".sha256").exists():
        return sealed(stamp)
    base=Path(dataset["cases"][sid]["cloud_archive"])
    source=out/"reconstruction"/arm/sid
    provenance={}
    for path in (base,source):
        card=sealed(path/"actor.json")
        for name,value in card["files"].items():
            if name in ("columns.npz","A_raw.npz","A_fused.npz"):
                check(path/name,value)
        provenance[str(path)]=file_sha256(path/"actor.json")
    original=read_cloud(base/"A_raw.npz")
    existing=read_cloud(base/"A_fused.npz")
    baseline=npz(base/"columns.npz")
    pred=npz(source/"columns.npz")
    rays=npz(out/"supervision"/sid/"rays.npz")
    threshold=max(sealed(source/"actor.json")["threshold"],cfg["additive_min_score"])
    accepted=np.zeros(pred["row"].shape,bool)
    accepted[np.searchsorted(pred["frame"],original["frame"]),original["pixel_col"]]=True
    proposed=raw_cloud(rays,[pred[k] for k in ("row","confidence","none")],threshold,cfg)
    novel=~accepted[np.searchsorted(pred["frame"],proposed["frame"]),proposed["pixel_col"]]
    extra=corroborated(subset(proposed,novel),rays,cfg["min_view_baseline_mm"],cfg["agreement_radius_mm"])
    raw,cloud=append_new_voxels(original,existing,extra,cfg["voxel_mm"])
    destination.mkdir(parents=True,exist_ok=True)
    for k,geometry in (("raw",raw),("fused",cloud)):
        write_cloud(destination/f"A_{k}",geometry)
    columns={**pred,**{k:np.where(accepted,baseline[k],pred[k]) for k in ("row","confidence","none")}}
    np.savez_compressed(destination/"columns.npz",**columns)
    card={"anatomy":sid,"threshold":threshold,"source":arm,"adaptive":"preserving addition",
          "baseline_raw":len(original["xyz_mm"]),"baseline_fused":len(existing["xyz_mm"]),
          "raw":len(raw["xyz_mm"]),"fused":len(cloud["xyz_mm"]),"provenance":provenance,
          "files":{name:file_sha256(destination/name) for name in ("A_raw.npz","A_fused.npz","columns.npz")}}
    receipt(stamp,card)
    return card
