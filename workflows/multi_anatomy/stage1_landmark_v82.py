"""Reconcile and export prediction-blinded evidence for measured anatomical patches."""

import argparse
from collections import Counter
from pathlib import Path
from time import perf_counter

import nibabel as nib
import numpy as np
from scipy.spatial import cKDTree

from run_stage1_confirmation import file_sha256, read_json
from .stage1_landmark_v5_data import BONE_CODES, anatomy_geometry, owner_labels, ray_indices, sample_semantic, side_labels
from .stage1_landmark_v5_evaluate import clusters
from .stage1_landmark_v6_data import LUMBAR, V5CFG, check, fusion_membership, sealed
from .stage1_landmark_v81_data import emit, receipt
from .stage1_multilane_clouds import read_cloud
from .stage1_multilane_evaluate import exterior_faces

PROTOCOL = Path("experiments/multi_anatomy/stage1_model_b_v8_2/protocol.json")
PARTS = ("TP", "SAP", "SP")
REASONS = (
    "complete historical part", "verified sacrum", "unresolved S1", "fusion conflict",
    "competing vertebral owner", "missing qualified same-ray correspondence",
    "exterior surface or distance mismatch", "other unresolved ownership",
    "observed non-target anatomy", "no native subregion", "laterality unresolved",
    "conflicting raw part or side", "no corroborating qualified raw return",
    "historical multi-view candidate", "fewer-view candidate", "other unsupported",
)
FEASIBLE = {
    "laterality unresolved": "Needs corroborated side at the source, beyond the current deadband.",
    "historical multi-view candidate": "Independent region review.",
    "fewer-view candidate": "Independent source review of the available rays and measured geometry.",
    "no native subregion": "No supported target name at the source. Needs source delineation or new evidence.",
    "observed non-target anatomy": "Keep outside the target vocabulary.",
}


def paths(base, sid):
    data = base/"dataset"
    row = sealed(base/"release/dataset.json")["sessions"][sid]
    if sid not in sum((read_json(PROTOCOL)[k] for k in ("fitting","calibration")),[]):
        raise ValueError(f"Outside annotation partition: {sid}")
    v5 = base.parent/"stage1-model-b-v5-20261204"
    if row["role"] in ("training","calibration"):
        inventory = sealed(v5/"inventory.json")
        assets = {Path(p).name:check(Path(p),h) for p,h in inventory["anatomies"][sid]["assets"].items()}
        files = {Path(p).name:Path(p) for p in inventory["anatomies"][sid]["assets"]}
        source = base.parent/"stage1-3d-landmark-detection-20261204"
        echo = base.parent/"stage1-scaled-bone-surface-20261204"/"matched/clouds"/sid/"evaluator"
        old = v5/"labels"/f"{sid}.npz"
        check(old,inventory["sessions"][sid]["labels_sha256"])
        ct,sim,seg = files["ct.nii.gz"],files["combined_label_map.nii.gz"],source/"ct_semantic"/f"{sid}.nii.gz"
        if not all(p.name in assets for p in (ct,sim,seg,echo/"R2_raw.npz",echo/"metrics.json")):
            raise ValueError("Missing historical source hash")
    elif row["role"]=="new_training":
        inv = sealed(data/"anatomy_inventory.json")["anatomies"][sid]
        ct,sim,seg = Path(inv["crop"]["native_ct"]),Path(inv["processed_labels"]),data/"privileged/ct_semantic"/f"{sid}.nii.gz"
        check(ct,inv["crop"]["native_ct_sha256"]); check(sim,inv["processed_labels_sha256"])
        evidence = sealed(data/"privileged/references"/f"{sid}.json")
        check(seg,evidence["subregion_sha256"])
        echo, old = data/"privileged/echo"/sid,None
    else:
        raise ValueError(f"Unexpected annotation role: {row['role']}")
    public=Path(row["public_acquisition"])
    check(public/"frames.jsonl",row["acquisition_receipt"]["public_frames_sha256"])
    check(public/"ultrasound.npz",row["acquisition_receipt"]["public_ultrasound_sha256"])
    return row,ct,sim,seg,public,echo,old


def raw_agreement(mapping, n, admissible, signatures, representative, frames, lanes):
    lo=np.full(n,99);hi=np.full(n,-99)
    np.minimum.at(lo,mapping[admissible],signatures[admissible])
    np.maximum.at(hi,mapping[admissible],signatures[admissible])
    compatible=admissible & (signatures==representative[mapping])
    counts=[]
    for source in (frames,lanes):
        distinct=np.unique(np.column_stack((mapping[compatible],source[compatible])),axis=0)
        counts.append(np.bincount(distinct[:,0],minlength=n))
    return (lo!=hi)&(hi!=-99), (hi!=-99)&(hi!=representative), *counts


def split_patches(xyz, eligible, part, level, side, cfg):
    for c,k,s in sorted(set(zip(part[eligible],level[eligible],side[eligible]))):
        at=np.flatnonzero(eligible&(part==c)&(level==k)&(side==s))
        radius,span=cfg["measured_connectivity_mm"],cfg["max_review_patch_span_mm"]
        for component in clusters(xyz,at,radius,1):
            if np.ptp(xyz[component],axis=0).max()<=span:
                yield int(c),int(k),int(s),component
                continue
            cell=np.floor((xyz[component]-xyz[component].min(0))/span).astype(int)
            _,membership=np.unique(cell,axis=0,return_inverse=True)
            for q in range(membership.max()+1):
                for piece in clusters(xyz,component[membership==q],radius,1):
                    yield int(c),int(k),int(s),piece


def audit_case(base,out,sid):
    cfg=read_json(PROTOCOL)
    start=perf_counter()
    row,ct,sim,seg,public,echo,old=paths(base,sid)
    src=Path(row["expanded_reference"])
    check(src,row["expanded_reference_sha256"])
    with np.load(src,allow_pickle=False) as f:
        archived=dict(f)
    actor=Path(row["actor"])
    check(actor/"A_fused.npz",row["cloud_sha256"])
    check(actor/"A_raw.npz",sealed(actor/"actor.json")["files"]["A_raw.npz"])
    raw,fused=(read_cloud(actor/f"A_{kind}.npz") for kind in ("raw","fused"))
    mapping=fusion_membership(raw,fused,V5CFG["voxel_mm"])
    np.testing.assert_array_equal(mapping,archived["raw_to_fused"])
    xyz=fused["xyz_mm"]; n=len(xyz)
    np.testing.assert_array_equal(np.arange(n),archived["measured_index"])
    r2=read_cloud(echo/"R2_raw.npz")
    m=read_json(echo/"metrics.json")
    si,se=nib.load(sim),nib.load(seg)
    vol=np.asarray(si.dataobj,dtype=np.uint8)
    proposal, valid, near, vox=owner_labels(r2,si,vol,se,m,public.parent,V5CFG)
    valid &= np.isin(r2["level"],(25,26,*LUMBAR))
    native=sample_semantic(vox,si.affine,np.asarray(se.dataobj,dtype=np.uint8),np.linalg.inv(se.affine))
    _,mids=anatomy_geometry(vol,si.affine)
    ray_side={"level":r2["level"],"owner_ijk":vox,"label":proposal}
    side_labels(ray_side,si.affine,mids,V5CFG["boundary_side_deadband_mm"])
    rawix,ix=[ray_indices(cloud,r2,V5CFG["max_same_ray_depth_rows"],V5CFG["max_same_ray_distance_mm"])
              for cloud in (raw,fused)]
    p,q=rawix.clip(0),ix.clip(0)
    if old:
        with np.load(old,allow_pickle=False) as z:
            np.testing.assert_array_equal(rawix,z["raw_r2_index"])
            np.testing.assert_array_equal(ix,z["fused_r2_index"])
            rawdist=z["raw_surface_distance_mm"]
            source_conflict=z["fused_quality"]==4
            old_clear=np.isin(z["raw_quality"],[5,6])
    else:
        faces,_,_=exterior_faces(vol,np.isin(vol,BONE_CODES))
        rot=np.asarray(m["native_to_base_rotation"])
        pos=np.asarray(m["native_to_base_translation_mm"])
        rawdist=cKDTree(faces@rot.T+pos).query(raw["xyz_mm"])[0]
        source_conflict=archived["quality"]==4
        old_clear=~near[p]
    np.testing.assert_array_equal(ix,archived["r2_index"])
    owner=archived["owner_level"]; part=archived["semantic"]; side=archived["side"]
    source_part=np.where(ix>=0,proposal[q],-1)
    source_side=np.where(ix>=0,ray_side["side"][q],-1)
    raw_valid=(rawix>=0)&valid[p]&(rawdist<=V5CFG["max_surface_distance_mm"])&(r2["level"][p]==owner[mapping])
    raw_sig=proposal[p].astype(int)*4+ray_side["side"][p]
    sig=source_part.astype(int)*4+source_side
    raw_conflict,other,frames,lanes=raw_agreement(mapping,n,raw_valid&(proposal[p]>=0),raw_sig,sig,raw["frame"],raw["lane"])
    _,_,hist_frames,hist_lanes=raw_agreement(mapping,n,raw_valid&old_clear&(proposal[p]>=0)&(proposal[p]<3),
                                            raw_sig,sig,raw["frame"],raw["lane"])
    complete=np.isin(owner,LUMBAR)&np.isin(part,[0,1,2])&((part==2)|np.isin(side,[0,1]))
    verified=np.isin(owner,LUMBAR)&(ix>=0)&valid[q]&(owner==r2["level"][q])&(
        archived["surface_distance_mm"]<=V5CFG["max_surface_distance_mm"])
    permitted=verified&~complete&~archived["conflict"]&~archived["near_other_owner"]&~source_conflict
    permitted&=(part<0)|(part==source_part)
    restored=cfg["restored_candidate_support"]
    original=cfg["historical_candidate_support"]
    candidate=permitted&(source_part>=0)&(source_part<3)&(source_side>=0)&~raw_conflict&~other
    candidate&=(frames>=restored["min_qualified_raw_frames"])&(lanes>=restored["min_qualified_raw_lanes"])
    hist_anchor=(hist_frames>=original["min_qualified_raw_frames"])&(hist_lanes>=original["min_qualified_raw_lanes"])&near[q]
    tier=np.where(candidate,np.where(hist_anchor,2,1),0)
    reasons=np.select(
        [complete,owner==25,owner==26,archived["conflict"]|source_conflict,archived["near_other_owner"],ix<0,
         ~valid[q]|(archived["surface_distance_mm"]>V5CFG["max_surface_distance_mm"]),~verified,
         source_part==4,native[q]==0,(source_part>=0)&(source_part<3)&(source_side<0),
         raw_conflict|other,frames==0,tier==2,tier==1],
        np.arange(15),default=15).astype(np.uint8)
    candidates=[]
    for c,k,s, at in split_patches(xyz,candidate,source_part,owner,source_side,cfg):
        competitor=np.flatnonzero(verified&(owner!=k)&(source_part==c)&(source_side==s))
        nearest=float(cKDTree(xyz[competitor]).query(xyz[at])[0].min()) if len(competitor) else None
        label=f"{sid}-{len(candidates):03d}"
        candidates.append(dict(id=label,part=c,owner=k,side=s,vertices=np.sort(at),
                               adjacent_owner_distance_mm=nearest,near_native_boundary=int(near[q[at]].sum()),
                               historical_support=int((tier[at]==2).sum()),review_only=False))
    rng=np.random.default_rng(6812+int(sid[1:]))
    for c in range(3):
        at=np.flatnonzero(complete&(part==c)&(archived["annotation_status"]==1)&verified)
        if len(at):
            seed=int(rng.choice(at))
            supported=at[(owner[at]==owner[seed])&(side[at]==side[seed])]
            supported=supported[np.linalg.norm(xyz[supported]-xyz[seed],axis=1)<=4]
            candidates.append(dict(id=f"{sid}-qc-{PARTS[c]}",part=c,owner=int(owner[seed]),side=int(side[seed]),
                                   vertices=supported,review_only=True))
    dest=out/"privileged/evidence"/f"{sid}.npz"
    emit(dest,reason=reasons,tier=tier,raw_index=rawix,matched_raw=raw_valid,raw_sig=raw_sig,raw_boundary=near[p],
         r2_index=ix,native=native[q],part=source_part,side=source_side,owner=owner,frame_count=frames,lane_count=lanes,
         historical_frame_count=hist_frames,historical_lane_count=hist_lanes,source_voxel=vox[q],
         boundary=near[q],raw_to_fused=mapping,vertex_index=np.arange(n))
    why={}
    for i,name in enumerate(REASONS):
        a=reasons==i
        identities=set(zip(owner[a&verified],source_part[a&verified],source_side[a&verified]))
        why[name]={"vertices":int(a.sum()),"verified_lumbar_vertices":int((a&np.isin(owner,LUMBAR)).sum()),
                   "candidate_target_identities":sum(p in (0,1,2) and s>=0 for _,p,s in identities),
                   "possible_recovery":FEASIBLE.get(name,"Existing correspondence or target evidence must first be established.")}
    report={"session":sid,"role":row["role"],"points":n,"complete":int(complete.sum()),
            "owned_incomplete":int((np.isin(owner,LUMBAR)&~complete).sum()),"reasons":why,
            "verified_laterality_gap":int((np.isin(owner,LUMBAR)&np.isin(part,[0,1])&~np.isin(side,[0,1])).sum()),
            "candidate_points":int(candidate.sum()),
            "historical_view_threshold_only_failed":int((candidate&near[q]&~hist_anchor&(hist_frames>0)&(hist_lanes>0)).sum()),
            "fewer_views_with_only_boundary_flagged_raw_support":int((candidate&~hist_anchor&(hist_frames==0)).sum()),
            "tier_counts":np.bincount(tier,minlength=3),"by_part":{PARTS[c]:int((candidate&(source_part==c)).sum()) for c in range(3)},
            "patches":candidates,"evidence_sha256":file_sha256(dest),"cloud_sha256":row["cloud_sha256"],
            "r2_sha256":file_sha256(echo/"R2_raw.npz"),"ct_sha256":file_sha256(ct),"subregion_sha256":file_sha256(seg),
            "elapsed_seconds":perf_counter()-start}
    receipt(dest.with_suffix(".json"),report)
    print(sid,n,report["candidate_points"],len(candidates),report["by_part"],round(report["elapsed_seconds"],2),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("base",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("sessions",nargs="+")
    a=p.parse_args()
    for sid in a.sessions:
        audit_case(a.base,a.out,sid)
