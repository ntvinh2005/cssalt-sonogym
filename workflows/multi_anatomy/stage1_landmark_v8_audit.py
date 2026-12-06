"""Reproduce historical observations and audit geometry before defining the repair."""

import argparse
from collections import Counter
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from scipy.stats import rankdata

from run_stage1_confirmation import file_sha256, read_json
from .stage1_landmark_v6_data import check, read_samples, sealed
from .stage1_landmark_v6_train import freeze
from .stage1_landmark_v61_study import raw_sources
from .stage1_landmark_v7_study import json_value, outputs
from .stage1_landmark_v71_study import relative_arrays
from .stage1_landmark_v72 import classify_regions, make_sequences
from .stage1_landmark_v72_controls import sides_v7
from .stage1_landmark_v72_study import cfgs, fit_arm, load_case
from .stage1_landmark_v8_evaluation import PARTS, evaluate, oracle, references
from .stage1_landmark_v8_geometry import local_surface, pair_geometry, provenance_features, provenance_sets

PROTOCOL = Path("experiments/multi_anatomy/stage1_model_b_v8/evaluation.json")


def partition(raw, sides):
    return [{"vertices":q["vertices"],"part":q["part"],"side":s[0],
             "sources":[i],"events":[],"alternatives":[]} for i,(q,s) in enumerate(zip(raw,sides)) if q["part"]<3]


def from_sequences(regions, sequences, observation_key):
    clusters=[]
    for row in sequences.values():
        for z in row:
            members=z[observation_key]
            q=regions[members[0]]
            clusters.append({"vertices":np.sort(np.concatenate([regions[i]["vertices"] for i in members])),
                             "part":q["part"],"side":q["side"],
                             "sources":sorted({regions[i].get("source_region",i) for i in members}),
                             "events":[],"alternatives":[]})
    return clusters


def actor_case(session, record, old, base, history, frozen, fit, verify=False):
    cfg,v71,v7=cfgs()
    x,origin,p,raw,anchors=load_case(old,frozen,session,record,v71,v7)
    line,sides=sides_v7(raw,anchors["historic"],v7)
    raw_clusters=partition(raw,sides)
    note=base/"actor"/f"{session}.json"
    check(note,history["sessions"][session]["json"])
    q=sealed(note)["arms"]["Q0"]
    pre=make_sequences(x,raw,sides,classify_regions(x,raw,anchors[cfg["principal_anchor"]],fit["spacing"],cfg),fit,v71,v7)
    q0=from_sequences(q["regions"],{name:z["observations"] for name,z in q["sequences"].items()},"regions")
    consolid=from_sequences([{**r,"side":side[0]} for r,side in zip(raw,sides)],pre,"members")
    if verify:
        actual=fit_arm(x,p,raw,anchors,fit,cfg,v71,v7,"P3")
        expected=base/"actor"/f"{session}.npz"
        check(expected,history["sessions"][session]["npz"])
        array=outputs(len(x),actual)
        array["relative"]=relative_arrays(array,actual)
        with np.load(expected,allow_pickle=False) as z:
            np.testing.assert_array_equal(record["xyz"],z["xyz_mm"])
            for k,v in array.items():
                np.testing.assert_array_equal(v,z["Q0__"+k],err_msg=f"{session} {k}")
        for k,row in actual["sequences"].items():
            assert [z["regions"] for z in row["observations"]]==[z["regions"] for z in q["sequences"][k]["observations"]]
    return x,origin,p["R2-61"],line,{"C0":raw_clusters,"V7-consolidated":consolid,"Q0-observations":q0}


def dominant(truth,at):
    c=Counter(truth[at][truth[at]>=0].tolist())
    best=c.most_common(1)
    return best[0][0] if best and best[0][1]>=3 and best[0][1]>=.85*sum(c.values()) else None


def feature_audit(x, surfaces, clusters, truth, raw):
    membership = [c["vertices"] for c in clusters]
    visits = provenance_sets(raw,membership,len(x))
    owner = [dominant(truth,c["vertices"]) for c in clusters]
    center = [np.median(x[c["vertices"]],axis=0) for c in clusters]
    rows, boundaries=[],[]
    for i,j in combinations(range(len(clusters)),2):
        a,b=clusters[i],clusters[j]
        if a["part"] != b["part"] or owner[i] is None or owner[j] is None:
            continue
        d=abs(center[i]-center[j])
        # Measure nearby hard negatives and retain disconnected positives at the same distance scale.
        if d[0]>50 or d[1]>22 or d[2]>25:
            continue
        feature=pair_geometry(x,a["vertices"],b["vertices"],surfaces)
        rows.append({"part":PARTS[a["part"]],"sources":[a["sources"],b["sources"]],
                     "known_actor_side":a["side"]==b["side"] and a["side"]>=0,
                     "same":owner[i]==owner[j],"features":{**feature,**provenance_features(visits[i],visits[j])}})
    for i,c in enumerate(clusters):
        if c["part"] == 0 or len(c["vertices"])<12:
            continue
        at=c["vertices"]; edges=cKDTree(x[at]).query_pairs(4.,output_type="ndarray")
        a,b=at[edges[:,0]],at[edges[:,1]]
        good=(truth[a]>=0)&(truth[b]>=0)
        a,b=a[good],b[good]
        if not len(a):
            continue
        same=truth[a]==truth[b]
        a_norm,b_norm=surfaces[0]["normal"][a],surfaces[0]["normal"][b]
        v=surfaces[0]["reliable"][a]&surfaces[0]["reliable"][b]
        normal=abs(np.sum(a_norm*b_norm,axis=1))
        distances=np.linalg.norm(x[a]-x[b],axis=1)
        density=np.minimum(surfaces[0]["density"][a],surfaces[0]["density"][b])
        delta=np.abs(surfaces[0]["curvature"][a]-surfaces[0]["curvature"][b])
        for name,mask in (("same",same),("cross",~same)):
            boundaries.append({"part":PARTS[c["part"]],"source":i,"kind":name,"edges":int(mask.sum()),
                               "distance_mm":distances[mask].tolist(),"normal":normal[mask&v].tolist(),
                               "curvature":delta[mask&v].tolist(),"min_neighbor_count":density[mask].tolist()})
    return rows,boundaries


def distributions(sessions):
    out={}
    for part in PARTS:
        pairs=[q for r in sessions.values() for q in r["fragment_pairs"] if q["part"]==part]
        out[part]={}
        for feature in ("minimum_mm","robust_mm","longitudinal_mm","lateral_mm","depth_mm","centroid_mm","shape_difference",
                        "normal_0","normal_1","orthogonal_0","orthogonal_1","curvature_0","curvature_1",
                        "planarity_0","planarity_1","shared_frame_fraction","lane_jaccard","closest_frame_gap"):
            a,b=([q["features"][feature] for q in pairs if q["same"]==flag and q["features"][feature] is not None]
                 for flag in (True,False))
            u=(rankdata(a+b)[:len(a)].sum()-len(a)*(len(a)+1)/2)/(len(a)*len(b)) if a and b else None
            out[part][feature]={"same":len(a),"different":len(b),
                                "same_quantiles":np.percentile(a,[10,25,50,75,90]) if a else [],
                                "different_quantiles":np.percentile(b,[10,25,50,75,90]) if b else [],
                                "auc_higher_means_same":u}
    return out


def run(source, v6, old, base, out):
    cfg=read_json(PROTOCOL)
    fit=sealed(base/"calibration.json")["fit"]
    prior=sealed(base/"predictions.json")
    frozen=sealed(old/"predictions.json")
    assert sealed(base/"evaluation.json")["predictions_sha256"]==file_sha256(base/"predictions.json")
    _,clouds=read_samples(source,v6,{"training","calibration","evaluation"},False)
    assert set(clouds)==set(cfg["fitting"]+cfg["calibration"]+cfg["retrospective"])
    for sid,r in clouds.items():
        actor_case(sid,r,old,base,prior,frozen,fit,verify=True)
        print("reproduced",sid,len(r["xyz"]),flush=True)
    _,records=read_samples(source,v6,{"training","calibration"},True)
    rows={}
    for sid,r in records.items():
        x,_,p,_,arms=actor_case(sid,r,old,base,prior,frozen,fit)
        raw=raw_sources(source,sid,r)
        truth,refs,unknown=references(r,raw,cfg)
        semantic=p.argmax(1)
        c0=arms["C0"]
        arms.update({"Oracle-Split":oracle(c0,truth,cfg,split=True),
                     "Oracle-Merge":oracle(c0,truth,cfg,merge=True)})
        pairs,boundaries=feature_audit(x,local_surface(x,semantic),c0,truth,raw)
        rows[sid]={"role":r["row"]["role"],"reference_unknown":unknown,"fragment_pairs":pairs,
                   "boundary_edges":boundaries,"scores":{k:evaluate(c,truth,refs,semantic,cfg) for k,c in arms.items()}}
        print("audited",sid,len(refs),len(pairs),flush=True)
    # Class-specific geometry is chosen from fitting evidence. Keep calibration summaries separate.
    freeze(out/"baseline_clustering.json",json_value({"sessions":rows,"fitting_separability":distributions(
           {k:v for k,v in rows.items() if k in cfg["fitting"]}),"calibration_separability":distributions(
           {k:v for k,v in rows.items() if k in cfg["calibration"]}),
           "evaluation_protocol_sha256":file_sha256(PROTOCOL),
           "source_manifest_sha256":file_sha256(v6/"dataset.json"),
           "baseline_predictions_sha256":file_sha256(base/"predictions.json"),
           "reproduced_vertices":{k:len(r["xyz"]) for k,r in clouds.items()}}))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("source","v6","old","base","out"):
        p.add_argument(name,type=Path)
    args=p.parse_args()
    run(args.source,args.v6,args.old,args.base,args.out)
