"""Assemble V30 fixed-domain, side, graph and semantic tables."""

from collections import Counter
from math import ceil

import numpy as np

from run_stage1_confirmation import file_sha256
from .stage1_landmark_v6_data import sealed
from .stage1_landmark_v19_evaluate import boot, write_csv
from .stage1_landmark_v26 import phase_cases
from .stage1_landmark_v30 import ARMS
from .stage1_landmark_v81_data import receipt

METRICS=("matched","part","side","level","lumbar","full","lumbar_den","full_den","native","native_den",
         "side_assigned","part_side","perfect_part","perfect_side","perfect_level","perfect_part_side",
         "perfect_part_level","perfect_side_level","restored","restored_wrong","restored_reversed")
COMPARATORS=("arm_local","E0","official","S0")


def pooled(rows,arm,cfg):
    data=[r["views"][arm] for r in rows]
    new=[x["lumbar"]/x["lumbar_den"] for x in data]
    val={k:sum(x[k] for x in data) for k in METRICS}
    val.update(cases=len(new),joint=val["lumbar"]/val["lumbar_den"],macro=float(np.mean(new)),worst=min(new),
               median=float(np.median(new)),tail=float(np.mean(sorted(new)[:ceil(len(new)/4)])),
               below20=sum(5*x["lumbar"]<x["lumbar_den"] for x in data))
    val.update({f"above{p}":sum(100*x["lumbar"]>p*x["lumbar_den"] for x in data) for p in (70,75,80,85,90)})
    for b in COMPARATORS:
        for scope in ("full","lumbar"):
            items=[x[f"vs_{b}"][scope] for x in data]
            amounts={k:sum(y[k] for y in items) for k in ("gained","damaged","preserved")}
            for k,v in amounts.items():
                val[f"{b}_{scope}_{k}"]=v
            val[f"{b}_{scope}_preservation"]=amounts["preserved"]/max(1,amounts["preserved"]+amounts["damaged"])
    for base in ("original","S0"):
        old=[r["views"][base] for r in rows]
        delta=[x["lumbar"]-y["lumbar"] for x,y in zip(data,old,strict=True)]
        val[f"delta_{base}_lumbar"]=sum(delta)
        val[f"ci_{base}_lumbar"]=boot([(d,x["lumbar_den"]) for d,x in zip(delta,data,strict=True)],cfg)
        val[f"{base}_new_catastrophes"]=[r["sid"] for r,x,y in zip(rows,data,old,strict=True)
                                        if 5*x["lumbar"]<x["lumbar_den"]<=5*y["lumbar"]]
        val[f"{base}_strong_losses"]=[r["sid"] for r,x,y in zip(rows,data,old,strict=True)
                      if y["lumbar"]>=cfg["promotion"]["strong_case_threshold"]*x["lumbar_den"] and
                      y["lumbar"]-x["lumbar"]>cfg["promotion"]["maximum_strong_case_loss"]*x["lumbar_den"]]
        val[f"{base}_improved"]=sum(d>0 for d in delta)
    for comparator in ("E0","official"):
        if not all(f"{comparator}_all_lumbar" in x for x in data):
            continue
        val[f"{comparator}_new_catastrophes"]=[r["sid"] for r,x in zip(rows,data,strict=True)
            if 5*x["lumbar"]<x["lumbar_den"]<=5*x[f"{comparator}_all_lumbar"]]
        val[f"{comparator}_strong_losses"]=[r["sid"] for r,x in zip(rows,data,strict=True)
            if x[f"{comparator}_all_lumbar"]>=cfg["promotion"]["strong_case_threshold"]*x["lumbar_den"] and
            x[f"{comparator}_all_lumbar"]-x["lumbar"]>cfg["promotion"]["maximum_strong_case_loss"]*x["lumbar_den"]]
    val["side_errors"]=dict(sum((Counter(x["side_errors"]) for x in data),Counter()))
    return val


def candidate_scores(rows,key):
    counts=[(r["candidate"][key]["joint"] if isinstance(r["candidate"][key],dict) else r["candidate"][key],
             r["views"]["S1"]["lumbar_den"]) for r in rows]
    return {"joint":sum(k for k,_ in counts),"fixed_den":sum(n for _,n in counts),
            "worst":min(k/n for k,n in counts),"macro":float(np.mean([k/n for k,n in counts])),
            **{f"above{t}":sum(100*k>t*n for k,n in counts) for t in (80,85,90)}}


def semantic_rows(rows,model,cohort,scope):
    arr=np.sum([r[scope]["confusion"] for r in rows],axis=0)
    bins=[]
    for k in range(10):
        g=[r[scope]["reliability"][k] for r in rows]
        bins.append({s:sum(y[s] for y in g) for s in ("count","correct","confidence_sum")})
    ece=sum(abs(v["correct"]-v["confidence_sum"]) for v in bins)/max(1,sum(v["count"] for v in bins))
    parts=[]
    for part in range(4):
        r=[x[scope]["parts"][part] for x in rows]
        pooled_={k:sum(x[k] for x in r) for k in r[0] if k!="part"}
        tp=arr[part,part]
        precision=tp/max(1,arr[:,part].sum())
        recall=tp/max(1,arr[part,:].sum())
        parts.append({"model":model,"cohort":cohort,"scope":scope,"part":part,**pooled_,
                      "precision":float(precision),"recall":float(recall),
                      "f1":float(2*tp/max(1,arr[:,part].sum()+arr[part,:].sum())),
                      "confusion":arr[part].tolist(),"ECE_equal_width":ece})
    return parts,[{"model":model,"cohort":cohort,"scope":scope,"bin":i,**b} for i,b in enumerate(bins)]


def summarize(out,plan,cfg):
    cases=list(phase_cases(plan,"held"))
    data={m:[sealed(out/"evaluator"/m/f/f"{s}.json") for f,s in cases] for m in cfg["models"]}
    row=data["Selected"]
    assert sum(x["views"]["S0"]["lumbar"] for x in row)==22375
    assert sum(x["views"]["S0"]["vs_arm_local"]["lumbar"]["gained"] for x in row)==3341
    assert sum(x["views"]["S0"]["vs_arm_local"]["lumbar"]["damaged"] for x in row)==242
    assert sum(x["views"]["original"]["perfect_side"] for x in data["E0"])==23867
    assert sum(x["views"]["original"]["lumbar"] for x in data["E0"])==19679
    axes={}; table=[]; per_anatomy=[]; side=[]; graph=[]; graph_agg=[]; candidate=[]; candidate_summary=[]; oracles=[]
    counts=[]; reliability=[]; quality=[]; boot_graph=[]
    for model,rows in data.items():
        for r in rows:
            identifier={k:r[k] for k in ("model","sid","fold","cohort")}
            for arm,v in r["views"].items():
                vals={k:v[k] for k in METRICS}
                per_anatomy.append({**identifier,"arm":arm,**vals,
                   **{f"{k}_{d}_{c}":n for k in COMPARATORS for d,t in v[f"vs_{k}"].items() for c,n in t.items()}})
            side.extend({**identifier,**x} for x in r["damage"])
            graph.extend({**identifier,"arm":k,**x} for k,x in r["graph"].items())
            candidate.extend({**identifier,**x} for x in r["candidate"]["maps"])
            for part in r["semantic"]["parts"]:
                quality.append({**identifier,**part})
            if r["oracle"]:
                for name in ("observed","relative_only","anchor_only","both"):
                    z=r["oracle"][name]
                    oracles.append({**identifier,"arm":name,"available":z is not None,
                         "witness":r["oracle"]["witness"],"witness_status":r["oracle"]["witness_status"],
                         "anchor_only_reason":r["oracle"]["anchor_only_reason"],
                         "qualified_nodes":r["oracle"]["qualified_nodes"],"qualified_native":r["oracle"]["qualified_native"],
                         "fixed_den":r["views"]["S1"]["lumbar_den"],"native_den":r["views"]["S1"]["native_den"],
                         **(z or {})})
        for cohort in (*cfg["cohorts"],"all"):
            rs=[r for r in rows if cohort=="all" or r["cohort"]==cohort]
            for arm in ARMS:
                met=pooled(rs,arm,cfg)
                axes[model,cohort,arm]=met
                table.append({"model":model,"cohort":cohort,"arm":arm,**met})
            for type_ in ("emitted","S2","P2_eligible","unrestricted","fixed_cluster_id","perfect_level"):
                candidate_summary.append({"model":model,"cohort":cohort,"arm":type_,**candidate_scores(rs,type_)})
            for scope in ("semantic","fixed_semantic"):
                p,b=semantic_rows(rs,model,cohort,scope)
                counts.extend(p); reliability.extend(b)
            if model=="Selected":
                for arm in ("G0","G1","G2","G3"):
                    flat=[r["graph"][arm] for r in rs]
                    graph_agg.append({"cohort":cohort,"arm":arm,**{k:sum(x[k] for x in flat) for k in flat[0]}})
                    changes=[]
                    for r in rs:
                        a,b=r["graph"][arm],r["graph"]["G0"]
                        if b["original_pair_count"]:
                            changes.append(((a["original_pair_signed_correct"]-b["original_pair_signed_correct"])
                                           /b["original_pair_count"],1))
                    boot_graph.append({"cohort":cohort,"arm":arm,"matched_pair_ci":boot(changes,cfg)})
    p=cfg["promotion"]
    decisions=[]
    for model in cfg["models"]:
        all_rows=data[model]
        for arm in ("S0","S1","S2"):
            m=axes[model,"all",arm]
            old=axes[model,"all","original"]
            history=[axes[model,c,arm] for c in cfg["cohorts"][1:]]
            safeguards={"minimum_joint":m["lumbar"]>=p["minimum_lumbar_bins"],
                "paired_gain":m["ci_original_lumbar"][0]>0 and m["delta_original_lumbar"]>=p["minimum_pooled_gain"],
                "multiple_beneficiaries":m["original_improved"]>=p["minimum_improved_anatomies"],
                "tail":m["tail"]>old["tail"],
                "arm_local_both_scopes":min(axes[model,c,arm][f"arm_local_{s}_preservation"]
                     for c in (*cfg["cohorts"],"all") for s in ("full","lumbar"))>=p["minimum_preservation"],
                "E0_both_scopes":min(axes[model,c,arm][f"E0_{s}_preservation"]
                     for c in (*cfg["cohorts"],"all") for s in ("full","lumbar"))>=p["minimum_preservation"],
                "official_both_scopes":min(axes[model,c,arm][f"official_{s}_preservation"]
                     for c in (*cfg["cohorts"],"all") for s in ("full","lumbar"))>=p["minimum_preservation"],
                "no_new_catastrophes":not any(m.get(f"{b}_new_catastrophes") for b in ("original","E0","official")),
                "no_strong_case_damage":not any(m.get(f"{b}_strong_losses") for b in ("original","E0","official")),
                "history":all(a["delta_original_lumbar"]>=-p["maximum_historical_loss"] for a in history),
                "sacrum_and_anchor":all(r["views"][arm]["unchanged_anchor"] and r["views"][arm]["unchanged_part"] for r in all_rows)}
            decisions.append({"model":model,"arm":arm,"checks":safeguards,"promotion":all(safeguards.values())})
    oracle_cohort=[]
    for cohort in (*cfg["cohorts"],"all"):
        for arm in ("observed","relative_only","anchor_only","both"):
            items=[v for v in oracles if (cohort=="all" or v["cohort"]==cohort) and v["arm"]==arm]
            valid=[v for v in items if v["available"]]
            matched=[v for v in oracles if v["arm"]=="observed" and v["sid"] in {r["sid"] for r in valid}]
            oracle_cohort.append({"cohort":cohort,"arm":arm,"eligible_cases":len(valid),"total_cases":len(items),
              **{k:sum(v[k] for v in valid) for k in ("joint","native","fixed_den","native_den","qualified_native","assigned")},
              "observed_same_joint":sum(r["joint"] for r in matched),
              "above90":sum(v["joint"]*10>v["fixed_den"]*9 for v in valid)})
    outdir=out/"results"
    outdir.mkdir(exist_ok=True)
    for file,t in (("per_anatomy",per_anatomy),("per_cohort",table),("side_damage",side),("graph",graph),
                    ("graph_cohort",graph_agg),("candidate_maps",candidate),("candidate_capacity",candidate_summary),
                    ("component_oracles",oracles),("component_oracle_cohort",oracle_cohort),
                    ("semantic",counts),("semantic_case",quality),("semantic_reliability",reliability)):
        write_csv(outdir/f"{file}.csv",t)
    fit=sealed(out/"fitting_gate.json")
    gen = list((out/"generated_eval").glob("*/*.json"))
    if fit["selected_graph"]:
        if len(gen)!=44:
            raise ValueError("Qualified graph generation results missing")
        write_csv(outdir/"generated.csv",[sealed(p) for p in sorted(gen)])
    receipt(outdir/"summary.json",{"table":table,"promotion":decisions,"candidate":candidate_summary,
        "oracles":oracle_cohort,"graph_bootstrap":boot_graph,"fitting_gate":file_sha256(out/"fitting_gate.json"),
        "gen":fit["selected_graph"],"v29_damage":dict(Counter(a["reason"] for a in side if a["model"]=="Selected"))})
    print("Reports assembled",len(per_anatomy),len(side),len(candidate),flush=True)
