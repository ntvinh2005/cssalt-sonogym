"""Audit nested fitting eligibility and export completed-map utility records."""

from pathlib import Path

import numpy as np

from run_stage1_confirmation import read_json
from .stage1_landmark_v6_data import check,sealed
from .stage1_landmark_v19_evaluate import write_csv
from .stage1_landmark_v26 import model_card
from .stage1_landmark_v29_evaluate import reference
from .stage1_landmark_v29_metrics import compare_fixed,fields
from .stage1_landmark_v31_evaluate import fixed_index
from .stage1_landmark_v164_actor import point_labels,point_signature
from .stage1_landmark_v81_data import receipt
from .stage1_landmark_v92_evaluate import npz


def compare_candidate(pred, xyz_index, side, truth, candidate, reference_baseline):
    level=point_labels(pred["membership"],{int(i):j for i,j in candidate["completed"].items()})
    if candidate["point_sha256"]!=point_signature(pred["vertex_index"],level):
        raise ValueError("Nested candidate failed fingerprint verification")
    _,_,_,q,lum,correct=compare_fixed(xyz_index,fields(pred["semantic"],level,side),truth)
    a=xyz_index>=0
    measured=level[np.maximum(xyz_index,0)]>0
    incumbent=pred["level"][np.maximum(xyz_index,0)]>0
    gained=correct&~reference_baseline
    damaged=reference_baseline&~correct
    return {"fixed_full_net":int(gained.sum()-damaged.sum()),
            "fixed_lumbar_net":int((gained&lum).sum()-(damaged&lum).sum()),
            "removed_assigned":int((a&incumbent&~measured).sum()),
            "newly_assigned":int((a&measured&~incumbent).sum()),
            "added_measured_support":0,"removed_measured_support":0,"fixed_full_gain":int(gained.sum()),
            "fixed_full_damage":int(damaged.sum()),
            "fixed_lumbar_gain":int((gained&lum).sum()),
            "fixed_lumbar_damage":int((damaged&lum).sum()),
            "measured_support":int(a.sum()),"unsupported":int((~a).sum()),
            "predicted_support":int((a&(level[np.maximum(xyz_index,0)]>0)).sum())}


def nested(root,out,v17,plan,cfg):
    v31=out.parent/"sonogym-v31"
    lineage=sealed(out.parent/"sonogym-v26"/"lineage.json")
    records=[];status=[];success=[]
    for fold,split in plan["splits"].items():
        if fold=="final":
            continue
        m=model_card(lineage,fold,"E3")
        direct=set(m["direct"])
        inherited=set(m["inherited"])
        geometry=set(plan["model_a"][fold]["dependencies"])
        for sid in split["outer_fit"]:
            role="inner" if sid in split["inner"] else "fit"
            route=v31/"actors"/"inner"/fold/sid/"B0-12.json"
            flags={"A2":sid in geometry,"B_E3":sid in direct|inherited,
                   "assembly_or_prior_not_nested":True,"exact_E0_S1_nested":False}
            status.append({"fold":fold,"case":sid,"role":role,"A2_checkpoint":plan["model_a"][fold]["checkpoint"],
                "B_checkpoint":m["sha256"],"A2_seen_self":flags["A2"],"B_seen_self":flags["B_E3"],
                "other_outer_A2_routes_observe_held":sum(bool(set(v["dependencies"])&set(split["held"]))
                   for f,v in plan["model_a"].items() if f!=fold),"archive_available":route.exists(),
                "eligible":False,"blocker":"frozen A2 exposed; no verified nested graph/anchor and E0-S1 control"})
            if not route.exists():
                continue
            stamp=sealed(route)
            arrays=route.with_suffix(".npz")
            check(arrays,stamp["arrays"])
            side=npz(arrays)["S1"]
            src=Path(stamp["actor_source"])
            check(src/"actor.json",stamp["actor_sha256"])
            card=sealed(src/"actor.json")
            check(src/"prediction.npz",card["sha256"])
            p=npz(src/"prediction.npz")
            truth,pin=reference(v17,sid)
            ix=fixed_index(p["xyz_mm"],truth)
            base=compare_fixed(ix,fields(p["semantic"],p["level"],side),truth)[-1]
            for z in card["inventory"]:
                stats=compare_candidate(p,ix,side,truth,z,base)
                measured=z.get("evidence",{})
                records.append({"case":sid,"fold":fold,"candidate":z["identity"],"rank":z["rank"],
                         "actor_evidence_json":str(measured),"point_hash":z["point_sha256"],
                         "actor_hash":stamp["actor_sha256"],"reference_hash":pin,
                         "baseline":"inner E3 emitted","training_eligible":False,**stats})
    dest=out/"nested";dest.mkdir(exist_ok=True)
    write_csv(dest/"eligibility.csv",status)
    write_csv(dest/"development_pairs.csv",records)
    receipt(dest/"selector_gate.json",{"eligible":False,"benchmark_fit_records":len(status),
            "inner_development_rows":len(records),"clean_nested_anatomies":len(success),
            "minimum_fit":cfg["nested_selector_min_fit_anatomies"],
            "minimum_validation":cfg["nested_selector_min_validation_anatomies"],
            "decision":"Preserve the exact E0-S1 map. No joint-utility or gain/damage selector fit."})
