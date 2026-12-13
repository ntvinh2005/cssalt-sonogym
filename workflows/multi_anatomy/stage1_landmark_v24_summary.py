"""Aggregate V24 representation audits and release the predefined decoder experiments."""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from run_stage1_confirmation import file_sha256,read_json
from .stage1_landmark_v6_data import sealed
from .stage1_landmark_v19_evaluate import boot,write_csv
from .stage1_landmark_v24 import PROTOCOL,REPS,lock
from .stage1_landmark_v81_data import receipt

COHORTS = ("D28","calibration","retrospective","all44")


def scopes(rows):
    return {k:[r for r in rows if r["cohort"]==k or k=="all44"] for k in COHORTS}


def reduction(rows,keys):
    return {k:sum(q[k] for q in rows) for k in keys}


def mean(x):
    return float(np.mean(x)) if len(x) else None


def median(x):
    return float(np.median(x)) if len(x) else None


def flatten_fixed(fixed):
    return {f"{key}_{k}" if isinstance(values,dict) else key:v
            for key,values in fixed.items() for k,v in (values.items() if isinstance(values,dict) else [("",values)])}


def quality_summary(rows):
    table = reduction(rows,("reference","matched_50","matched_75","fragmented","merged","excess_fragments",
        "clusters","tiny","singletons","unassigned_measured_lumbar_route","duplicate_excess_substantial",
        "covered_points","reference_points"))
    geom = [v for q in rows for v in q["geometry"]]
    return {**table,"mean_cluster_purity":mean([v for q in rows for v in q["purities"]]),
            "median_center_error_mm": median([g["center_mm"] for g in geom]),
            "median_extent_error_mm": [median([g["extent_error_mm"][i] for g in geom]) for i in range(3)],
            "median_coverage_matched":median([g["coverage"] for g in geom])}


def baseline_summary(cases,cfg):
    outcomes = []
    for scope,rows in scopes(cases).items():
        for rep in REPS:
            values = [q["reps"][rep] for q in rows]
            records = [v["native"] for v in values]
            totals = reduction(records,("oracle","qualified","unclustered","mixed","spatial_opportunity","basin_opportunity"))
            actual = sum(v["archived"]["actual"] for v in values)
            candidate = sum(v["archived"]["O2"] for v in values)
            route = Counter()
            for r in records:
                route.update(r["attributes"]["unclustered"]["routes"])
            if sum(route.values())!=totals["unclustered"]:
                raise ValueError(f"Unclustered reasons do not reconcile {scope}/{rep}")
            oc = [r["oracle"]/r["qualified"] for r in records]
            out = {"cohort":scope,"representation":rep,"anatomies":len(values),
                **totals,"pc_accuracy":totals["oracle"]/totals["qualified"],
                "pc_macro":mean(oc),"pc_median":median(oc),"pc_worst":min(oc),
                "actual_native":actual,"actor_candidate_oracle":candidate,
                **reduction([v["oracles"] for v in values],values[0]["oracles"].keys()),
                **reduction([flatten_fixed(v["fixed"]) for v in values],flatten_fixed(values[0]["fixed"]).keys()),
                **quality_summary([v["quality"] for v in values]),
                **{f"route_{k}":v for k,v in route.items()}}
            outcomes.append(out)
    return outcomes


def semantics_summary(cases):
    values = []
    for scope,c in scopes(cases).items():
        for rep in REPS:
            group = [r["reps"][rep]["semantic"] for r in c]
            confusion = np.asarray([v["confusion"] for v in group]).sum(0)
            for k,p in enumerate(("TP","SAP","SP","Sacrum")):
                part = [v["parts"][k] for v in group]
                totals = reduction(part,("tp","fp","fn","qualified","confidence_sum","entropy_sum"))
                t,f,n = (totals[key] for key in ("tp","fp","fn"))
                values.append({"cohort":scope,"representation":rep,"part":p,**totals,"confusion":confusion[k].tolist(),
                    "precision":t/max(1,t+f),"recall":t/max(1,t+n),"f1":2*t/max(1,2*t+f+n),"iou":t/max(1,t+f+n),
                    **{f"macro_{m}":mean([row[m] for row in part if row["qualified"]]) for m in ("precision","recall","f1","iou")}})
    return values


def embed_summary(cases,cfg):
    rows = []
    paired = []
    for scope,c in scopes(cases).items():
        for rep in REPS:
            group = [r["reps"][rep]["embedding"] for r in c]
            knn = reduction([v["knn"] for v in group],group[0]["knn"].keys())
            for k in group[0]["pairs"]:
                q = [x["pairs"][k] for x in group]
                rows.append({"cohort":scope,"representation":rep,"pair_type":k,
                    "pairs":sum(x["pairs"] for x in q),"anatomies":sum(x["pairs"]>0 for x in q),
                    **{f"median_anatomy_{key}":median([v[key][1] for v in q if v[key]]) for key in ("embedding","xyz_mm","joint")},
                    **{f"macro_auc_{key}":mean([v["AUC"][key] for v in q if v.get("AUC",{}).get(key) is not None])
                       for key in ("embedding","xyz","joint")},
                    **{f"knn_{key}":v for key,v in knn.items()}})
        for category in ("same_part_adjacent","nearby_hard"):
            for signal in ("embedding","xyz","joint"):
                a = [(r["reps"]["R2"]["embedding"]["pairs"][category]["AUC"][signal],
                      r["reps"]["R1"]["embedding"]["pairs"][category]["AUC"][signal]) for r in c]
                usable = [(r-s,1) for r,s in a if r is not None and s is not None]
                paired.append({"cohort":scope,"pairs":category,"signal":signal,"anatomies":len(usable),
                               "R2_minus_R1":mean([v for v,_ in usable]),"paired_ci":boot(usable,cfg)})
    return rows,paired


def audit(out,cfg):
    rows = [sealed(p) for p in sorted((out/"evaluator").glob("s*.json"))]
    if len(rows)!=44:
        raise ValueError("Incomplete 44-scene evaluator inventory")
    by_scope = scopes(rows)
    expected = {"D28":{"R0":(33282,33796),"R1":(34693,35401),"R2":(33955,35401)},
                "retrospective":{"R0":(13428,14083),"R1":(14169,14797),"R2":(13898,14797)}}
    totals = baseline_summary(rows,cfg)
    for r in totals:
        ref = expected.get(r["cohort"],{}).get(r["representation"])
        if ref is not None and (r["oracle"],r["qualified"])!=ref:
            raise ValueError(f"V18 oracle did not reproduce: {r['cohort']}/{r['representation']}")
    stage = {}
    for arm,key in (("G1","spatial_opportunity"),("G2","basin_opportunity"),("G3","recoverable_correct_diagnostic")):
        values = [r["reps"]["R2"]["native"].get(key,r["reps"]["R2"].get(key,0)) for r in by_scope["D28"]]
        gain = sum(values)
        anatomy = sum(v>0 for v in values)
        stage[arm] = {"opportunity":gain,"anatomies":anatomy,"eligible":gain>=cfg["audit_gate_minimum_d28_gain"]
                      and anatomy>=cfg["audit_gate_minimum_anatomies"]}
    arms = [a for a,n in stage.items() if n["eligible"]]
    if all(a in arms for a in ("G1","G3")):
        arms.append("G4")
    # The gate only activates predefined branches. Its scalar opportunity cannot enter inference.
    receipt(out/"decoder_gate.json",{"arms":arms,"checks":stage,"protocol_lock_sha256":file_sha256(out/"protocol_lock.json")})
    anatomy = []
    clusters = []
    routes = []
    for r in rows:
        for rep,v in r["reps"].items():
            n = v["native"]
            anatomy.append({"sid":r["sid"],"cohort":r["cohort"],"representation":rep,"route":v["route"],
                **{k:z for k,z in n.items() if k not in ("attributes","clusters")},
                **v["oracles"],**flatten_fixed(v["fixed"]),
                **{f"instance_{k}":z for k,z in v["quality"].items() if k not in ("purities","geometry")},
                "actual":v["archived"]["actual"],"candidate":v["archived"]["O2"]})
            clusters.extend({"sid":r["sid"],"cohort":r["cohort"],"representation":rep,**q} for q in n["clusters"])
            routes.extend({"sid":r["sid"],"cohort":r["cohort"],"representation":rep,"partition":kind,**q}
                          for kind,q in n["attributes"].items())
    transitions = [{"sid":r["sid"],"cohort":r["cohort"],**r["shared"]} for r in rows]
    transitions_total = {k:reduction([r["shared"] for r in rr],("both","R1_only","R2_only","neither")) for k,rr in by_scope.items()}
    for k,t in transitions_total.items():
        r1,r2 = (next(v for v in totals if v["cohort"]==k and v["representation"]==p) for p in ("R1","R2"))
        if t["both"]+t["R1_only"]!=r1["oracle"] or t["both"]+t["R2_only"]!=r2["oracle"]:
            raise ValueError("Matched point transitions do not reconcile")
        t["R2_minus_R1_ci"] = boot([(r["reps"]["R2"]["native"]["oracle"]-r["reps"]["R1"]["native"]["oracle"],
                                    r["reps"]["R2"]["native"]["qualified"]) for r in by_scope[k]],cfg)
    embedding,paired = embed_summary(rows,cfg)
    folder = out/"results"
    folder.mkdir(exist_ok=True)
    for name,data in (("audit_cohort",totals),("per_anatomy",anatomy),("clusters",clusters),("routing",routes),
                      ("semantic",semantics_summary(rows)),("embedding",embedding),("embedding_paired",paired),
                      ("transitions",transitions)):
        write_csv(folder/f"{name}.csv",data)
    receipt(folder/"audit.json",{"cohorts":totals,"transitions":transitions_total,"gate":stage,
             "audit_seconds":sum(r["seconds"] for r in rows),"paired_embedding":paired})
    print("V24 exact ceilings and decoder gate",stage,arms,flush=True)


def decoder_summary(out,cfg):
    gate = sealed(out/"decoder_gate.json")
    folder = out/"results"
    if not gate["arms"]:
        receipt(folder/"decoder.json",{"ran":[],"decision":"No measured opportunity passed the decoder gate."})
        return
    rows = [sealed(p) for p in sorted((out/"decoder"/"evaluator").glob("s*.json"))]
    if len(rows)!=44:
        raise ValueError("Incomplete bounded decoder evaluation")
    groups = scopes(rows)
    output = []
    for scope,cases in groups.items():
        for arm in ("G0",*gate["arms"]):
            values = [r["scores"][arm] for r in cases]
            stats = reduction(values,("oracle","unclustered","mixed"))
            fixed = [flatten_fixed(r["fixed"]) for r in values]
            qualities = [r["quality"] for r in values]
            gains = [(r["scores"][arm]["oracle"]-r["scores"]["G0"]["oracle"],r["native"]) for r in cases]
            output.append({"cohort":scope,"arm":arm,"native_den":sum(r["native"] for r in cases),
                **stats,"oracle_delta":sum(x for x,_ in gains),"improved_anatomies":sum(x>0 for x,_ in gains),
                "worsened_anatomies":sum(x<0 for x,_ in gains),"paired_delta_ci":boot(gains,cfg),
                **quality_summary(qualities),**reduction(fixed,fixed[0].keys())})
    checks = {}
    for arm in gate["arms"]:
        d28,base = (next(q for q in output if q["cohort"]=="D28" and q["arm"]==a) for a in (arm,"G0"))
        verdict = {"native_gain":d28["oracle_delta"]>=cfg["promotion_minimum_gain"],
            "multiple_anatomies":d28["improved_anatomies"]>=cfg["promotion_minimum_improved_anatomies"],
            "positive_paired_ci":d28["paired_delta_ci"][0]>0}
        for c in COHORTS[:-1]:
            a,b = (next(q for q in output if q["cohort"]==c and q["arm"]==label) for label in (arm,"G0"))
            verdict[c] = {"oracle_preserved":a["oracle"]>=b["oracle"],
                "strict_recovery":a["matched_50"]>=b["matched_50"]*(1-cfg["maximum_strict_recovery_loss"]),
                "fragmentation":a["fragmented"]<=b["fragmented"]*(1+cfg["maximum_fragmentation_increase_fraction"]),
                "cluster_count":a["clusters"]<=b["clusters"]*(1+cfg["maximum_cluster_growth_fraction"]),
                "tiny_and_singleton":a["tiny"]<=b["tiny"]+cfg["maximum_tiny_cluster_increase"]
                                    and a["singletons"]<=b["singletons"],
                "fixed_identity_potential": a["fixed_optimal_level_full"]>=b["fixed_optimal_level_full"]
                                           and a["fixed_optimal_level_lumbar"]>=b["fixed_optimal_level_lumbar"]}
        checks[arm] = {"passed":all(v if isinstance(v,bool) else all(v.values()) for v in verdict.values()),"checks":verdict}
    detail = [{"sid":r["sid"],"cohort":r["cohort"],"arm":arm,"native_den":r["native"],
               **{k:v for k,v in q.items() if k not in ("quality","fixed")},
               **{k:v for k,v in q["quality"].items() if k not in ("purities","geometry")},
               **flatten_fixed(q["fixed"])} for r in rows for arm,q in r["scores"].items()]
    write_csv(folder/"decoder_cohort.csv",output)
    write_csv(folder/"decoder_anatomy.csv",detail)
    receipt(folder/"decoder.json",{"rows":output,"checks":checks,"ran":gate["arms"]})
    print("Bounded decoder gate",checks,flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("action",choices=("audit","decoder"))
    p.add_argument("--workers",type=int,default=1)
    p.add_argument("--shard",type=int,default=0)
    a = p.parse_args()
    lock(a.out)
    (audit if a.action=="audit" else decoder_summary)(a.out,read_json(PROTOCOL))
