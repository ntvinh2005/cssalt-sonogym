"""Report qualified sweep hypotheses, split provenance and frozen-pool limits."""

from itertools import combinations
from pathlib import Path

import numpy as np

from run_stage1_confirmation import read_json
from .stage1_landmark_v6_data import check, sealed
from .stage1_landmark_v19_evaluate import write_csv
from .stage1_landmark_v26 import model_card
from .stage1_landmark_v31_data import cases
from .stage1_landmark_v81_data import receipt
from .stage1_landmark_v92_evaluate import npz
from .stage1_landmark_v30 import PROTOCOL as V30
from .stage1_landmark_v30_graph import qualified_nodes


def uniform_shift(a,b):
    return a.keys()==b.keys() and len(a)>=3 and len({a[i]-b[i] for i in a})==1 and a!=b


def sequence(out,rows):
    sweep, pairs = [], []
    for r in rows:
        s = r["details"]["controls"]
        row = {"sid":r["sid"],"cohort":r["cohort"],"status":s["landmark_status"],
               "ambiguous":s["landmark_ambiguous"],"qualified_paths":len(s["paths"]),
               "segments":len(s["sequence_coverage"]),"wrong_gap_proxies":s["wrong_gap_proxy_count"],
               "sacrum_segments":sum(any(n>=3 for n in v["sacrum_frame_count"].values()) for v in s["sequence_coverage"])}
        row.update(comparable_pairs=0,owned_path_nodes=0,correct_path_nodes=0,
                   qualified_start_nodes=0,true_L5_start_nodes=0,wrong_gap_joint_available=0)
        trace = sealed(Path(s["pool_trace"]))
        row["wrong_gap_joint_available"] = sum(bool(z["joint_available"]) for z in
                                               trace["landmark"].get("wrong_gap_proxy_association",[]))
        if s["paths"]:
            path = out.parent/"sonogym-v30"/"evaluator"/"Selected"/r["fold"]/f'{r["sid"]}.json'
            e = sealed(path)
            check(path.with_suffix(".npz"),e["arrays"])
            reference = npz(path.with_suffix(".npz"))
            g = Path(trace["graph_source"])/"actor.json"
            check(g,trace["graph_sha256"])
            card = sealed(g)
            # Side is irrelevant to reference level qualification.
            ownership,_ = qualified_nodes(card,reference["native_part"],reference["native_owner"],
                                           np.full(len(reference["native_part"]),-1),read_json(V30)["graph"])
            for hypothesis in s["paths"]:
                root = hypothesis["nodes"][0][0]
                row["qualified_start_nodes"] += root in ownership
                row["true_L5_start_nodes"] += ownership.get(root)==5
                for node,level in hypothesis["nodes"]:
                    row["owned_path_nodes"] += node in ownership
                    row["correct_path_nodes"] += ownership.get(node)==level
            utility = {x["id"]:x["joint"] for x in e["candidate"]["maps"]}
            evidence = {int(i):v for i,v in s["candidate_evidence"].items() if v is not None}
            maps = {a["identity"]:a for a in trace["inventory"] if a["identity"] in evidence}
            for i,j in combinations(maps,2):
                a,b = (maps[k] for k in (i,j))
                diff = utility[i]-utility[j]
                if not diff or not uniform_shift(a["completed"],b["completed"]):
                    continue
                sd,ud = a["score"], b["score"]
                row["comparable_pairs"] += 1
                pairs.append({"sid":r["sid"],"candidate_a":i,"candidate_b":j,"joint_delta":diff,
                              "S2_preference":float(np.sign(diff*(sd-ud))) if sd is not None and ud is not None else None,
                              "sequence_preference":float(np.sign(diff*(evidence[i]-evidence[j])))})
        sweep.append(row)
    return sweep,pairs


def diagnostics(out,plan,rows,inner,flat,cohort,preserve,cfg):
    res=out/"results"
    lineage=sealed(out.parent/"sonogym-v26"/"lineage.json")
    obs=[]
    for phase in ("fit","inner","held"):
        for fold,s in cases(plan,phase):
            file=out/"observation"/phase/fold/f"{s}.json"
            r=sealed(file)
            obs.append({k:r[k] for k in ("scene","fold","phase","frames","raw_hits","vertices","supported",
                      "multiple_lanes","distinct_segments","maximum_pixel_registration_error_mm","encoder_available",
                      "A2_checkpoint","images_sha256","arrays")})
    write_csv(res/"observation.csv",obs)
    selected=sealed(out/"selection.json")
    checkpoint_rows=[]
    training=[]
    for f in plan["splits"]:
        for arm in ("E3","E4","JLong"):
            ck=model_card(lineage,f,arm)
            checkpoint_rows.append({"fold":f,"checkpoint":arm,"sha256":ck["sha256"],
                                    "source":ck.get("checkpoint",ck.get("path"))})
        fold_training=out/"training"/f
        for tr in sorted(fold_training.glob("*/training.json")):
            v=sealed(tr)
            training.append({"fold":f,"arm":tr.parent.name,"receipt":v})
            for m in sorted(tr.parent.glob("pass-*.json")):
                stamp=sealed(m)
                checkpoint_rows.append({"fold":f,"checkpoint":tr.parent.name+"-"+m.stem,
                                        "sha256":stamp["checkpoint"],"source":str(m.with_suffix(".pt"))})
    receipt(res/"training.json",{"training":training})
    write_csv(res/"checkpoint.csv",checkpoint_rows)
    write_csv(res/"lineage.csv",[{"fold":k,"fit":" ".join(v["fit"]),"inner":" ".join(v["inner"]),
                                "held":" ".join(v["held"]),"A2":plan["model_a"][k]["checkpoint"],
                                "A2_dependencies":" ".join(plan["model_a"][k]["dependencies"])} for k,v in plan["splits"].items()])
    sequence_rows,matched=sequence(out,rows)
    write_csv(res/"sequence.csv",sequence_rows)
    write_csv(res/"sequence_pairs.csv",matched)
    semantic=[]
    for r in rows:
        for name,d in r["details"].items():
            if "semantics" not in d:
                continue
            conf=np.asarray(d["semantics"]["confusion"])
            for part in d["semantics"]["parts"]:
                k=part["part"]
                tp=conf[k,k]
                fp=conf[:,k].sum()-tp
                fn=conf[k].sum()-tp
                semantic.append({"sid":r["sid"],"cohort":r["cohort"],"configuration":name,**part,
                                 "precision":tp/max(1,tp+fp),"recall":tp/max(1,tp+fn),
                                 "F1":2*tp/max(1,2*tp+fp+fn),"IoU":tp/max(1,tp+fp+fn),
                                 **{f"predicted_{i}":conf[k,i] for i in range(4)}})
    write_csv(res/"semantic.csv",semantic)
    refinement=[]
    for r in inner:
        for arm,detail in r["details"].items():
            trial=detail.get("refinement")
            if trial is None:
                continue
            totals={f"delta_{k}":trial["instance"][k]-detail["instance"][k]
                    for k in ("matched_50","matched_75","fragmented","clusters","tiny")}
            refinement.append({"fold":r["fold"],"sid":r["sid"],"arm":arm,"proposals":len(trial["actions"]),
                               "delta_fixed_cluster":trial["fixed_cluster"]-r["views"][arm]["fixed_cluster"],**totals})
    write_csv(res/"partition.csv",refinement)
    pooled={r["configuration"]:r for r in cohort if r["cohort"]=="all"}
    chosen=f'{selected["representation"]}-{selected["pass"]}'
    bounds=[]
    for r in flat:
        if r["configuration"] in (chosen,"B0-12","E0+S1","V30JLong+S1","V30Primary+S1"):
            n=r["lumbar_den"]
            m={"sid":r["sid"],"configuration":r["configuration"],"strict_target":9*n//10+1}
            for a,b,k in (("domain","matched","missing_geometry"),("matched","part","part_gap"),
                          ("part","perfect_level","side_after_part"),("perfect_level","fixed_cluster","partition_gap"),
                          ("fixed_cluster","candidate","generation_gap"),("candidate","lumbar","ranking_acceptance_gap")):
                p=n if a=="domain" else r[a]
                q=r[b]
                m[k]=p-q if p is not None and q is not None else None
            m["target_feasible_at_perfect_level"]=r["perfect_level"]>=m["strict_target"]
            bounds.append(m)
    write_csv(res/"ceilings.csv",bounds)
    comparisons = {}
    for baseline in ("B0-12","E0","E0+S1","Official-original"):
        picked=[r for r in preserve if r["cohort"]=="all" and r["configuration"]==chosen and r["baseline"]==baseline]
        comparisons[baseline]={r["scope"]:r for r in picked}
    feasibility=[]
    for name in ("B0-12",chosen):
        for old in comparisons:
            for scope in ("full","lumbar"):
                d=[r["details"][name]["pointwise_candidate_union"][old][scope] for r in rows]
                kept=sum(v["preserved"] for v in d)
                lost=sum(v["damaged"] for v in d)
                ceiling=kept/max(1,kept+lost)
                feasibility.append({"configuration":name,"baseline":old,"scope":scope,
                    "can_never_preserve":lost,"baseline_on_shared_support":kept+lost,
                    "pointwise_preservation_upper_bound":ceiling,"rules_out_99pct":ceiling<cfg["promotion"]["preservation"]})
    write_csv(res/"preservation_upper_bound.csv",feasibility)
    lock={"actual_reaches_target":pooled[chosen]["lumbar"]>=cfg["target_joint"],
          "any_actor_reaches_target":any(x["lumbar"]>=cfg["target_joint"] for x in pooled.values()),
          "inner_checkpoint_gate":selected["eligible"],
          "observation_admission":sealed(out/"observation_gate.json")["selected"],
          "relative_admission":sealed(out/"relation_gate.json")["supported"],
          "sequence_admission":False,"instance_refinement_admission":False,
          "preservation":comparisons,"promotion":False}
    receipt(res/"advancement.json",lock)
