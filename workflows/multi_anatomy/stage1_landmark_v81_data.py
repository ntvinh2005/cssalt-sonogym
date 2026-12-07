"""Build a versioned, evaluator-only reference from qualified measured returns."""

import argparse
from pathlib import Path
from time import perf_counter

import nibabel as nib
import numpy as np
from scipy.spatial import cKDTree

from run_stage1_confirmation import file_sha256, read_json, write_json, write_seal
from .stage1_landmark_model_a import validate_dependencies
from .stage1_landmark_v5_data import (
    BONE_CODES, anatomy_geometry, owner_labels, reject_conflicting_voxels, side_labels, transfer,
)
from .stage1_landmark_v6_data import LUMBAR, V5CFG, check, fusion_membership, sealed, unanimous_owner
from .stage1_landmark_v7_study import PROTOCOL as V7, json_value, predict, prepare
from .stage1_landmark_v72_controls import sides_v7
from .stage1_landmark_v8 import cluster_arms
from .stage1_landmark_v8_audit import partition
from .stage1_landmark_v8_study import CLUSTERING, arrays
from .stage1_learned_surface import predict as reconstruct
from .stage1_multilane_actor import public_frames, ultrasound_cloud
from .stage1_multilane_clouds import read_cloud
from .stage1_multilane_evaluate import evaluate as echo_reference, exterior_faces
from .stage1_landmark_v81_prepare import PROTOCOL

CODES = (25, 26, *LUMBAR)


def ownership(fused, r2, valid, raw_ann, fused_ann, membership, radius):
    offsets = [a["r2_index"] for a in (raw_ann, fused_ann)]
    matches = [np.where((i >= 0) & valid[i.clip(0)]
                        & (a["surface_distance_mm"] <= V5CFG["max_surface_distance_mm"]),
                        r2["level"][i.clip(0)], 0) for i, a in zip(offsets, (raw_ann, fused_ann))]
    candidate = np.where(fused_ann["quality"] != 4, matches[1], 0)
    owner, conflict = unanimous_owner(matches[0], candidate, membership)
    competing = np.zeros(len(owner), bool)
    for code in CODES:
        at = np.flatnonzero(owner == code)
        other = r2["xyz_mm"][valid & (r2["level"] != code)]
        if len(at) and len(other):
            competing[at] = cKDTree(other).query(fused["xyz_mm"][at])[0] <= radius
    owner[competing] = 0
    return owner, conflict, competing, matches


def consensus(old, raw_parts, raw_side, raw_owner, raw, membership, fused_parts, fused_side, owner, cfg):
    """Candidate boundary additions require unanimous multi-view support and a matching representative."""
    n = len(old)
    valid = (raw_owner == owner[membership]) & (raw_owner > 0)
    known = valid & (raw_parts >= 0) & (raw_parts < 3)
    sig = raw_parts.astype(int)*4 + np.where(raw_parts == 2, 2, raw_side)
    lo, hi = np.full(n, 99), np.full(n, -99)
    np.minimum.at(lo, membership[known], sig[known])
    np.maximum.at(hi, membership[known], sig[known])
    good = np.isin(owner, LUMBAR) & (old < 0) & (fused_parts >= 0) & (fused_parts < 3)
    good &= (fused_parts == 2) | (fused_side >= 0)
    target_side = np.where(fused_parts == 2, 2, fused_side)
    good &= (lo == hi) & (hi == fused_parts*4 + target_side)
    at = np.flatnonzero(good)
    order = np.argsort(membership, kind="stable")
    first, last = (np.searchsorted(membership[order], at, side=s) for s in ("left", "right"))
    frame_count, lane_count = np.zeros(n, np.int16), np.zeros(n, np.int16)
    for i, a, b in zip(at, first, last):
        ii = order[a:b]
        ii = ii[known[ii]]
        frame_count[i] = len(np.unique(raw["frame"][ii]))
        lane_count[i] = len(np.unique(raw["lane"][ii]))
    supported = good & (frame_count >= cfg["minimum_promotion_frames"]) & (lane_count >= cfg["minimum_promotion_lanes"])
    return supported, frame_count, lane_count


def emit(path, **arrays_):
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **arrays_)
    return file_sha256(path)


def receipt(path, row):
    write_json(path,json_value(row))
    write_seal(path)


def expand_historical(data, source, v5, v51, v6, v8, sessions):
    cfg = read_json(PROTOCOL)
    source_v5, source_v51, source_v6, source_v8 = (
        sealed(p) for p in (v5/"inventory.json",v51/"dataset.json",v6/"dataset.json",v8/"predictions.json"))
    allowed = set(cfg["historical"]["training"]+cfg["historical"]["calibration"])
    for case in sessions:
        start = perf_counter()
        s = source_v6["sessions"][case]
        if s["anatomy"] not in allowed:
            raise ValueError(f"Historical expansion restricted to development: {case}")
        cloud_root = source/"actor"/case
        check(cloud_root/"A_fused.npz",s["cloud_sha256"])
        check(cloud_root/"A_raw.npz",sealed(cloud_root/"actor.json")["files"]["A_raw.npz"])
        files = (v5/"labels"/f"{case}.npz",v51/"labels"/f"{case}.npz",v6/"labels"/f"{case}.npz",v8/"actor"/f"{case}.npz")
        for path,key in zip(files,(source_v5["sessions"][case]["labels_sha256"],
                                  source_v51["sessions"][case]["labels_sha256"],s["labels_sha256"],
                                  source_v8["sessions"][case]["npz"])):
            check(path,key)
        raw,fused = (read_cloud(cloud_root/f"A_{k}.npz") for k in ("raw","fused"))
        mapping = fusion_membership(raw,fused,V5CFG["voxel_mm"])
        loaded = []
        for path in files:
            with np.load(path,allow_pickle=False) as z:
                loaded.append(dict(z))
        baseline, revised, old, actor = loaded
        np.testing.assert_array_equal(mapping,old["raw_to_fused"])
        np.testing.assert_array_equal(fused["xyz_mm"],actor["xyz_mm"])
        np.testing.assert_array_equal(old["measured_index"],actor["vertex_index"])
        fused_candidate = np.where((baseline["fused_quality"] == 3) & ~old["near_other_owner"],
                                   baseline["fused_automatic_proposal"],-1)
        raw_part = np.where(np.isin(baseline["raw_quality"],[5,6]),baseline["raw_label"],-1)
        supported, frames, lanes = consensus(old["semantic"],raw_part,baseline["raw_side"],old["raw_owner"],
                                              raw,mapping,fused_candidate,baseline["fused_side"],old["owner_level"],cfg)
        supported &= ~old["conflict"] & ~old["near_other_owner"]
        # Keep candidates provisional until the independent source review is recorded.
        part = old["semantic"].copy()
        side = old["side"].copy()
        quality = baseline["fused_quality"].copy()
        why = np.select([old["owner_level"]==26,old["conflict"],old["near_other_owner"],
                         old["r2_index"]<0,old["surface_distance_mm"]>V5CFG["max_surface_distance_mm"],
                         old["owner_level"]==0,part>=0,supported,quality==3],
                        [1,2,3,4,5,6,0,7,8], default=9).astype(np.uint8)
        dst = data/"privileged/references"/f"{case}.npz"
        emit(dst,**{k:v for k,v in old.items() if k not in ("semantic","side")},
             historical_semantic=part,historical_side=side,semantic=part,side=side,
             native_reviewed_other=revised["fused_revised"]==4,
             proposed_part=np.where(supported,fused_candidate,-1), proposed_side=np.where(supported,baseline["fused_side"],-1),
             support_frames=frames,support_lanes=lanes,quality=quality,unresolved_reason=why)
        result = {"anatomy":s["anatomy"],"role":s["role"],"actor":str(cloud_root),"v8_actor":str(files[3].with_suffix(".json")),
                  "references_sha256":file_sha256(dst),"historical_labels_sha256":s["labels_sha256"],
                  "measured_vertices":len(part),"reasons":np.bincount(why,minlength=10).tolist(),
                  "proposed_additions":int(supported.sum()),"seconds":perf_counter()-start}
        receipt(dst.with_suffix(".json"),result)
        print(case,result["proposed_additions"],result["reasons"],round(result["seconds"],2),flush=True)


def reconstruct_case(data, source, original, v51, case, *, allowed_cases=None):
    cfg = read_json(PROTOCOL)
    inventory = sealed(data/"anatomy_inventory.json")["anatomies"]
    historical_roles = cfg["new_training"] + cfg["historical_validation"]
    if case not in (historical_roles if allowed_cases is None else allowed_cases) or case not in inventory:
        raise ValueError("Anatomy is outside the authorized acquisition partitions")
    capture = data/"acquisitions"/f"{case}_raster"
    public = capture/"public"
    frozen = source/"model_a/F7"
    validate_dependencies(cfg["historical"]["training"],sealed(frozen/"frozen.json"),case)
    original_cfg = sealed(original/"protocol.json")
    n = sum("lane_id" in m for m,_,_ in public_frames(public))
    if n < 6:
        raise ValueError(f"{case}: insufficient synchronized raster")
    dst = data/"actor"/case
    start = perf_counter()
    reconstruct(public,frozen,dst,{**original_cfg,"frame_counts":{case:n}},
                protocol_path=source/"model_a_data/protocol.json",case=case,arm="A")
    reconstruction = perf_counter()-start
    start = perf_counter()
    fused = read_cloud(dst/"A_fused.npz")
    record={"xyz":fused["xyz_mm"]}
    v7=read_json(V7)
    v8=read_json(CLUSTERING)
    models={}
    probs={}
    for model in ("R2-61","E1-61"):
        folder=v51/"models"/model
        info=sealed(folder/"frozen.json")
        if case in [k for values in info["roles"].values() for k in values]:
            raise ValueError(f"{case}: semantic checkpoint was exposed")
        check(folder/"checkpoint.pt",info["checkpoint_sha256"])
        probs[model] = predict(v51,model,record["xyz"],models)
    p = probs["R2-61"]
    x,origin,raw,anchor = prepare(record,p,v7)
    line, sides = sides_v7(raw,anchor,v7)
    c0 = partition(raw,sides)
    c1 = cluster_arms(x,p,c0,line,v8,v7)["C1"]
    payload={"xyz_mm":record["xyz"],"vertex_index":np.arange(len(x)),"semantic":p.argmax(1),"probability":p,
             "probability_e1":probs["E1-61"]}
    for name, c in (("C0",c0),("C1",c1)):
        payload[name+"__membership"],payload[name+"__side"]=arrays(c,len(x))
    receipt(dst/"clusters.json",{"arms":{name:[{**q,"vertices":np.asarray(q["vertices"]).tolist()} for q in c]
                               for name,c in (("C0",c0),("C1",c1))},
                               "origin_mm":origin.tolist(),"cloud_sha256":file_sha256(dst/"A_fused.npz")})
    emit(dst/"clusters.npz",**payload)
    receipt(dst/"timing.json",{"native_to_actor_transform_input":False,"valid_raster_frames":n,
                               "reconstruction_seconds":reconstruction,"frozen_semantics_and_clustering_seconds":perf_counter()-start,
                               "actor_sha256":file_sha256(dst/"actor.json"),"clusters_sha256":file_sha256(dst/"clusters.npz")})


def new_reference(data, case, verify=False, *, allowed_roles=("new_training", "historical_validation"),
                  destination=None, reuse_echo=False):
    start = perf_counter()
    r = sealed(data/"anatomy_inventory.json")["anatomies"][case]
    if r["role"] not in allowed_roles:
        raise ValueError(f"Invalid annotation partition: {case}")
    capture = data/"acquisitions"/f"{case}_raster"
    raster = read_json(data/"raster.json")
    audit = sealed(data/"prepared/boundary_audit.json")[case]
    work = data/"privileged"/"echo"/case
    r3 = data/"actor"/case/"ultrasound_only"
    if not verify and not reuse_echo:
        ultrasound_cloud(capture/"public",r3,raster)
        echo_reference(capture,r3,work,audit,raster)
    echo_seconds = perf_counter()-start
    start = perf_counter()
    metrics = read_json(work/"metrics.json")
    raw,fused = (read_cloud(data/"actor"/case/f"A_{k}.npz") for k in ("raw","fused"))
    r2 = read_cloud(work/"R2_raw.npz")
    r1 = read_cloud(work/"R1_raw.npz")
    sim = nib.load(r["processed_labels"])
    vol = np.asarray(sim.dataobj,dtype=np.uint8)
    seg_path = data/"privileged/ct_semantic"/f"{case}.nii.gz"
    seg = nib.load(seg_path)
    if not np.allclose(seg.affine,r["crop"]["crop_affine"],atol=1e-4,rtol=0):
        raise ValueError(f"{case}: native subregion crop affine mismatch")
    proposal, valid, boundary, owner = owner_labels(r2,sim,vol,seg,metrics,capture,V5CFG)
    valid &= np.isin(r2["level"],CODES)
    faces,_,_ = exterior_faces(vol,np.isin(vol,BONE_CODES))
    rot,offset = (np.asarray(metrics[k]) for k in ("native_to_base_rotation","native_to_base_translation_mm"))
    tree = cKDTree(faces@rot.T + offset)
    raw_ann,fused_ann = (transfer(c,r2,proposal,valid,boundary,owner,tree,V5CFG) for c in (raw,fused))
    reject_conflicting_voxels(raw,fused,raw_ann,fused_ann,V5CFG["voxel_mm"])
    _,mid = anatomy_geometry(vol,sim.affine)
    for a in (raw_ann,fused_ann):
        side_labels(a,sim.affine,mid,V5CFG["boundary_side_deadband_mm"])
    mapping = fusion_membership(raw,fused,V5CFG["voxel_mm"])
    owned, conflict, competing, matches = ownership(fused,r2,valid,raw_ann,fused_ann,mapping,1.5)
    semantic = np.where((owned>0) & (fused_ann["label"]>=0) & (fused_ann["label"]<4),fused_ann["label"],-1)
    side = np.where(semantic>=0,fused_ann["side"],-1)
    instance = np.where(np.isin(owned,LUMBAR),owned-27,np.where(owned==25,-2,np.where(owned==26,-3,-1)))
    why = np.select([owned==26,conflict,competing,fused_ann["r2_index"]<0,
                     fused_ann["surface_distance_mm"]>V5CFG["max_surface_distance_mm"],owned==0,
                     semantic>=0,fused_ann["quality"]==3],[1,2,3,4,5,6,0,8],default=9).astype(np.uint8)
    dst = destination if destination is not None else data/"privileged/references"/f"{case}.npz"
    fields=dict(measured_index=np.arange(len(owned)),owner_level=owned,instance=instance,semantic=semantic,side=side,
         historical_semantic=np.full(len(owned),-1,np.int8),historical_side=np.full(len(owned),-1,np.int8),
         raw_to_fused=mapping,raw_owner=matches[0],conflict=conflict,near_other_owner=competing,unresolved_reason=why,
         **{k:fused_ann[k] for k in ("r2_index","owner_ijk","surface_distance_mm","quality")})
    if verify:
        source=sealed(dst.with_suffix(".json"))
        check(dst,source["references_sha256"])
        check(seg_path,source["subregion_sha256"])
        if "echo_r2_sha256" in source:
            check(work/"R2_raw.npz",source["echo_r2_sha256"])
        with np.load(dst,allow_pickle=False) as archived:
            if set(archived.files)!=set(fields):
                raise ValueError(f"{case}: replayed reference schema changed")
            for key,value in fields.items():
                np.testing.assert_array_equal(value,archived[key],err_msg=f"{case}: {key}")
        return
    emit(dst,**fields)
    rec={"anatomy":case,"role":r["role"],"actor":str(data/"actor"/case),"v8_actor":str(data/"actor"/case/"clusters.json"),
         "references_sha256":file_sha256(dst),"measured_vertices":len(owned),"reasons":np.bincount(why,minlength=10).tolist(),
         "semantic_source":"frozen Spine Subregions V1 simulator-supported transfer, pending blinded sample review",
         "subregion_sha256":file_sha256(seg_path),"echo_r2_sha256":file_sha256(work/"R2_raw.npz"),
         "processed_owner_counts":{str(k):int(np.sum(vol==k)) for k in CODES},
         "first_visible_rays":{str(k):int(np.sum(r1["level"]==k)) for k in CODES},
         "echo_rays":{str(k):int(np.sum(r2["level"]==k)) for k in CODES},
         "registration":metrics["registration_checks"],"echo_seconds":echo_seconds,"transfer_seconds":perf_counter()-start}
    receipt(dst.with_suffix(".json"),rec)
    print(case,rec,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="stage",required=True)
    old=sub.add_parser("history")
    for name in ("data","source","v5","v51","v6","v8"):
        old.add_argument(name,type=Path)
    old.add_argument("cases",nargs="+")
    new=sub.add_parser("reconstruct")
    for name in ("data","source","original","v51"):
        new.add_argument(name,type=Path)
    new.add_argument("case")
    ref=sub.add_parser("reference")
    ref.add_argument("data",type=Path)
    ref.add_argument("case")
    a=p.parse_args()
    if a.stage=="history":
        expand_historical(a.data,a.source,a.v5,a.v51,a.v6,a.v8,a.cases)
    elif a.stage=="reconstruct":
        reconstruct_case(a.data,a.source,a.original,a.v51,a.case)
    else:
        new_reference(a.data,a.case)
