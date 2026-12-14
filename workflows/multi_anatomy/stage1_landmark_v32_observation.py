"""Measured plane diversity and equal-support anatomical transition diagnostics."""

from collections import Counter
from itertools import combinations
from pathlib import Path

import numpy as np

from .stage1_landmark_v6_data import check,sealed
from .stage1_landmark_v19_evaluate import write_csv
from .stage1_landmark_v31_data import load
from .stage1_landmark_v31_diagnostics import uniform_shift
from .stage1_landmark_v81_data import receipt


def angles(normals):
    if not len(normals):
        return []
    return np.rad2deg(np.arccos(np.clip(abs(normals@normals.T),0,1)))


def shift_pairs(trace,joint,track,sid):
    """Use matched measured support and keep natural recorder IDs."""
    result=[]
    maps={r["identity"]:r for r in trace["inventory"]}
    for i,j in combinations(sorted(maps),2):
        z,w=maps[i],maps[j]
        if not uniform_shift(z["completed"],w["completed"]):
            continue
        delta=joint[i]-joint[j]
        h,k=track.get(str(i)),track.get(str(j))
        if not delta or h is None or k is None:
            continue
        s2=(z["score"]-w["score"]) if z.get("score") is not None and w.get("score") is not None else None
        result.append({"case":sid,"i":i,"j":j,"joint_difference_i_minus_j":delta,
                       "sequence_i_minus_j":h-k,"S2_i_minus_j":s2,
                       "sequence_preference_sign":int(np.sign(delta*(h-k))),
                       "S2_preference_sign":int(np.sign(delta*s2)) if s2 is not None else None})
    return result


def stress(paths):
    """Perturb one discrete shift, landmark association, or observed gap at a time."""
    rows=[]
    for k,p in enumerate(paths):
        ids,level=np.asarray(p["nodes"]).T
        for s in (-1,1):
            eligible=(level+s>=1)&(level+s<=5)
            if eligible.sum()<2:
                continue
            # Evaluate shifts only on the identical observed-node subset.
            rows.append({"path":k,"type":"absolute one-level shift","shift":s,
                         "common_nodes":ids[eligible],"seed_retained":bool(eligible[0]),
                         "observed_agreement":1.,"counterfactual_agreement":float(np.mean(level[eligible]==level[eligible]+s))})
        if len(level)>2:
            # Leave the seed visible and remove one interior observation for the missing-gap control.
            keep=np.r_[True,False,np.ones(len(level)-2,bool)]
            rows.append({"path":k,"type":"missing intermediate observation","shift":0,"common_nodes":ids[keep],
                         "seed_retained":True,"observed_agreement":1.,"counterfactual_agreement":1.})
    return rows


def observations(root,out,v17,plan,fold,sid,cfg):
    old=out.parent/"sonogym-v31"
    obs,stamp=load(old,"held",fold,sid)
    normal=np.asarray(obs["pose_basis"][:,:,1])
    normal=normal/np.linalg.norm(normal,axis=1)[:,None]
    a=angles(normal)
    reg=sealed(old/"controls"/f"{sid}.json")["controls"]["Selected"]
    trace=sealed(Path(reg["pool_trace"]))
    v30=sealed(out.parent/"sonogym-v30"/"evaluator"/"Selected"/fold/f"{sid}.json")
    utility={r["id"]:r["joint"] for r in v30["candidate"]["maps"]}
    pairs=shift_pairs(trace,utility,reg["candidate_evidence"],sid)
    axis=np.rad2deg(np.arccos(np.clip(abs(normal[:,0]),0,1)))
    lateral=np.rad2deg(np.arccos(np.clip(abs(normal[:,1]),0,1)))
    receipt(out/"observation"/fold/f"{sid}.json",{
         "case":sid,"cohort":plan["cases"][sid]["cohort"],"frames":len(normal),"lanes":len(np.unique(obs["frame_lane"])),
         "multilane_vertices":int((obs["lanes"]>=2).sum()),
         "plane_span_deg":float(a.max()),"plane_angle_p90_deg":float(np.quantile(a,.9)),
         "substantial_plane_change_fraction":float(np.mean(a>=cfg["pilot_pose_angle_deg"])),
         "axial_normal_frames_30deg":int((axis<=30).sum()),"lateral_normal_frames_30deg":int((lateral<=30).sum()),
         "landmark_status":reg["landmark_status"],"landmark_ambiguous":reg["landmark_ambiguous"],
         "possible_segments":len(reg["sequence_coverage"]),
         "sacrum_segments":sum(any(v>=3 for v in r["sacrum_frame_count"].values()) for r in reg["sequence_coverage"]),
         "reversals":sum(r["reversals"] for r in reg["sequence_coverage"]),"paths":len(reg["paths"]),
         "natural_pairs":pairs,"stress":stress(reg["paths"]),"pose_receipt":stamp["arrays"],
         "wrong_gap_joint_available":sum(bool(r.get("joint_available")) for r in
                               trace["landmark"].get("wrong_gap_proxy_association",[]))})


def aggregate(out,cases):
    data=[sealed(out/"observation"/f/f"{s}.json") for f,s in cases]
    old=out.parent/"sonogym-v31"/"results"/"sequence_pairs.csv"
    import csv
    with old.open(newline="") as f:
        earlier={(r["sid"],int(r["candidate_a"]),int(r["candidate_b"])):r for r in csv.DictReader(f)}
    pairs=[r for case in data for r in case["natural_pairs"]]
    for r in pairs:
        before=earlier[r["case"],r["i"],r["j"]]
        for field,old_field in (("sequence_preference_sign","sequence_preference"),("S2_preference_sign","S2_preference")):
            if r[field] is not None and r[field]!=float(before[old_field]):
                raise ValueError("Archived sequence sign differs from verified actor convention")
    assert len(pairs)==len(earlier)
    write_csv(out/"observation"/"pose.csv",[{k:v for k,v in r.items() if k not in ("natural_pairs","stress")} for r in data])
    write_csv(out/"observation"/"natural_pairs.csv",pairs)
    # A wrong first gap can preserve every relative difference by moving the
    # absolute witness. Keep it a synthetic sensitivity check, not fitting data.
    synthetic=[]
    for x in data:
        archive=sealed(out.parent/"sonogym-v31"/"controls"/f'{x["case"]}.json')
        for k,path in enumerate(archive["controls"]["Selected"]["paths"]):
            cluster=np.array(path["nodes"])
            if len(cluster)>=3:
                common=cluster[1:]
                shifts=common[:,1]+1
                synthetic.append({"case":x["case"],"path":k,"stress":"wrong gap / adjacent seed",
                                  "shared_observed_nodes":len(common),"relative_differences_equal":bool(
                                  np.array_equal(np.diff(common[:,1]),np.diff(shifts))),
                                  "anchor_conditioned_labels_shifted":int((common[:,1]!=shifts).sum())})
    write_csv(out/"observation"/"wrong_gap.csv",synthetic)
    receipt(out/"observation"/"decision.json",{"sequence":dict(Counter(r["sequence_preference_sign"] for r in pairs)),
        "S2":dict(Counter(r["S2_preference_sign"] for r in pairs)),
        "natural_pair_count":len(pairs),"independent_anatomies":len(set(r["case"] for r in pairs)),
        "wrong_gap_joint_available":sum(x["wrong_gap_joint_available"] for x in data),
        "synthetic_checks":sum(len(r["stress"]) for r in data),"wrong_seed_stress_paths":len(synthetic),
        "synthetic_independent_evidence":False,"advance":False,
        "sign_definition":"sign((utility[i]-utility[j])*(score[i]-score[j])); positive favors higher fixed joint accuracy"})
