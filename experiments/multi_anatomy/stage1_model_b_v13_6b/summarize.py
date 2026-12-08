"""Generate scientific tables from sealed V13.6-B evaluation receipts."""

import argparse
import csv
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from workflows.multi_anatomy.stage1_landmark_v6_data import sealed
from workflows.multi_anatomy.stage1_landmark_v134b_rules import FEATURES
from workflows.multi_anatomy.stage1_landmark_v136_run import choice
from workflows.multi_anatomy.stage1_landmark_v136b_run import CASES_DEV, CASES_HIST, policies, settings


def table(names,rows):
    return "\n".join(["| "+" | ".join(names)+" |","| "+" | ".join(["---"]*len(names))+" |",
                      *("| "+" | ".join(map(str,x))+" |" for x in rows)])


def rate(n,d):
    return f"{n:,}/{d:,} ({n/d:.1%})" if d else "—"


def line(name,value):
    s=value["summary"]
    d=s["domains"]["target_semantic"]
    st=s["structures"]
    q=s["engineering"]["rates"]
    oracle=s["oracle_conditioned"]
    p=s["reliability"]
    return (name,rate(d["correct"],d["qualified"]),rate(d["correct"],d["assigned"]),rate(d["assigned"],d["qualified"]),
            rate(oracle["correct_in_oracle"],oracle["oracle_correct"]),
            f'{st["numbered_50"]}/{st["qualified"]} · {st["numbered_75"]}/{st["qualified"]}',
            f'{q["l5_start_accuracy"]["numerator"]}/{q["l5_start_accuracy"]["denominator"]}',
            f'{q["global_shift_rate"]["numerator"]}/{q["global_shift_rate"]["denominator"]}',
            f'{d["overall_accuracy_anatomy_macro"]:.1%}',f'{p["min"]:.1%} / {p["median"]:.1%}',
            f'{p["below_20"]} / {p["below_50"]} / {p["below_80"]} / {p["complete_abstention"]}',
            f'{s["exact_observed_chain"]}/{s["anatomies"]}',value["changes"].get("previously_correct_damaged",0),
            value["changes"].get("corrected",0),value["guard"],s["engineering"]["pass"])


def intervals(rows):
    return [
        (name, *(
            " to ".join(f"{point * 100:+.1f}" for point in row["paired_vs_E0"][metric]["micro_95_interval"])
            for metric in ("target_overall","target_assigned_only","strict","coverage_75")
        ))
        for name,row in rows.items() if name.startswith("E") and row["paired_vs_E0"]
    ]


def rank_rows(cases,arm):
    entries=[v[arm] for v in cases.values()]
    out=[]
    for method in ("E0","E1","E2","E3","E4","E5"):
        key="old" if method=="E0" else "expanded"
        rows=[r["audit"]["ranking"][method] for r in entries]
        available=sum(x["pools"][key]["raw_best"] for x in entries)
        propagated=sum(x["pools"][key]["propagated_best"] for x in entries)
        best=sum(x["oracle"]["oracle_correct"] for x in entries)
        counts=lambda what:sum(r["pairs"].get(what,0) for r in rows)
        corrects=sum(x["scores"][method]["domains"]["target_semantic"]["correct"] for x in entries)
        gt=counts("same_correct")
        out.append((method,available,propagated,best,sum(r["raw_correct"] for r in rows),
                    sum(r["raw_regret"] for r in rows),sum(r["after_confidence"] for r in rows),corrects,
                    propagated-corrects,rate(gt,counts("predicted_same")),rate(gt,counts("known_same"))))
    return out


def source_rows(cases,arm):
    entries=[v[arm] for v in cases.values()]
    groups=defaultdict(list)
    for e in entries:
        for x in e["audit"]["features"]:
            groups[x["kind"]].append(x)
    result=[]
    feature_compare=[]
    for key,rows in sorted(groups.items()):
        raw=[r["frozen_score"] for r in rows]
        utilities=[r["utility"] for r in rows]
        result.append((key,len(rows),*(f"{v:.3f}" for v in np.quantile(raw,[.1,.5,.9])),
                       *(f"{v:.3f}" for v in np.quantile(utilities,[.1,.5,.9])),
                       sum(bool(r["shift"]) for r in rows),sum(r["pairs"].get("adjacent_join_error",0) for r in rows),
                       sum(r["frozen_score"]>=np.quantile(raw,.75) and r["utility"]<.5 for r in rows)))
        matrix=np.array([r["features_recomputed"] for r in rows])
        previous=np.array([r["features_archived"] for r in rows])
        for j,name in enumerate(FEATURES):
            v=np.quantile(matrix[:,j],[.10,.50,.90])
            feature_compare.append((key,name," / ".join(f"{x:.3f}" for x in v),
                                    int(np.count_nonzero(abs(previous[:,j]-matrix[:,j])>1e-9))))
    selected=[]
    for name in ("E1","E2","E3","E4"):
        counts=Counter()
        low=Counter()
        for v in entries:
            h=v["audit"]["ranking"][name]["top"]
            source=h["source"] if h else "empty"
            if source not in ("old","global","empty"):
                source="global" if source=="global assignment" else "old"
            counts[source]+=1
            q=v["scores"][name]["domains"]["target_semantic"]["qualified"]
            low[source]+=bool(h and h["correct"]<.5*q)
        selected.append((name,counts["old"],counts["global"],counts["empty"],low["old"],low["global"]))
    return result,feature_compare,selected


def frontier(cases,arm):
    result=[]
    for name in ("E3","E4"):
        for i,p in enumerate(policies(settings())):
            values=[x[arm]["frontier"][name][i] for x in cases.values()]
            a,b,c,d,e,_=np.asarray(values).T
            result.append((name,str(p),rate(sum(a),sum(c)),rate(sum(a),sum(b)),int(sum(d)),
                           f"{sum(d)/sum(e):.2%}",int(sum(a<.2*c)),int(sum(b==0))))
    return result


def diagnostic(cases,ids,arm):
    rows=[]
    for sid in ids:
        data=cases[sid][arm]
        raw=data["pools"]["expanded"]["raw_best"]
        full=data["oracle"]["oracle_correct"]
        for name in ("E0","E1","E2","E3","E4","E5"):
            r=data["audit"]["ranking"][name]
            d=data["scores"][name]["domains"]["target_semantic"]
            subset=[item for item in r["ranked_clean_l3"] if item["complete_l3"] or len(item["clean_l3"])>=3]
            ranks=", ".join(str(i["rank"]) for i in subset)
            damage=data["preservation"].get(name,{}).get("previously_correct_damaged",0)
            rows.append((sid,name,r["raw_correct"],d["correct"],d["qualified"],raw,full,r["best_candidate_rank"],
                         ranks or "—",r["raw_regret"],damage))
    return rows


def pairs_audit(out,arm):
    counts=defaultdict(Counter)
    for i in range(4):
        for j in range(3):
            v=sealed(out/f"fold-{i}"/arm/f"inner/{j}/records.json")
            for record in v["fitting"].values():
                for name,stats in record["audit"].items():
                    counts["measured",name].update(stats)
                for synth in record["synthetic"].values():
                    for name,stats in synth["audit"].items():
                        counts["synthetic",name].update(stats)
    return [(kind,name,counts[kind,name]["ordinary"],counts[kind,name]["hard"],
             counts[kind,name]["shift_pairs"],counts[kind,name]["adjacent_pairs"],
             counts[kind,name]["frozen_misordered_pairs"]) for kind,name in sorted(counts)]


def reporting(out,tables,companion):
    development=sealed(out/"development.json")
    archive=sealed(out/"historical.json")["cohorts"]
    groups=[("measured D28",development["cases"],development["summaries"])]
    groups.extend((r,item["cases"],item["summary"]) for r,item in archive.items())
    data=["## 4. Numerical tables",""]
    note=["# Model B V13.6-B per-anatomy numbering","",
          "All methods in each comparison use the same original measured membership. Historical JH uses the fixed diagnostic fold-head ensemble.",""]
    csv_rows=[]
    override_rows=[]
    header=("Arm","Correct / all","Correct / assigned","Coverage","Exact Oracle intersection","Strict · 75%",
            "L5","Shifts","Macro","Worst / median","Below 20 / 50 / 80% / blank","Exact chain","Correct damage",
            "Formerly wrong corrected","Preservation passed","Engineering passed")
    for cohort,cases,summaries in groups:
        for arm in ("R2","JH"):
            data.extend([f"### {cohort} {arm}","",table(header,[line(k,v) for k,v in summaries[arm].items()]),"",
                         table(("Arm","Raw pool","Propagated pool","Perfect","Raw proposed correct","Raw regret",
                                "After confidence","Emitted","Gap to propagated","Same-level precision","Same-level recall"),
                                rank_rows(cases,arm)),"",
                         table(("Arm","Overall 95%","Assigned-only 95%","Strict 95%","75%-coverage 95%"),
                               intervals(summaries[arm])),""])
            data.extend(["Paired differences against E0 in percentage points, resampled at the anatomy level.",""])
            state=Counter()
            for item in cases.values():
                x=item[arm]
                state[x["actions"][x["override_head"]]["action"]]+=1
                old=x["scores"]["E0"]["domains"]["target_semantic"]["correct"]
                new=x["scores"]["E5"]["domains"]["target_semantic"]["correct"]
                state["improved"]+=new>old
                state["regressed"]+=new<old
                state["any_damage"]+=x["preservation"]["E5"]["previously_correct_damaged"]>0
            override_rows.append((cohort,arm,*(state[k] for k in ("retained","old","global","improved","regressed","any_damage"))))
            sim=[]
            for sid,values in sorted(cases.items()):
                x=values[arm]
                good={k:v["domains"]["target_semantic"]["correct"] for k,v in x["scores"].items()}
                q=x["scores"]["E0"]["domains"]["target_semantic"]["qualified"]
                sim.append((sid,q,*(good[x] for x in ("E0","E1","E2","E3","E4","E5")),
                           x["pools"]["expanded"]["raw_best"],x["oracle"]["oracle_correct"],
                           x["preservation"]["E3"]["previously_correct_damaged"],
                           x["preservation"]["E5"]["previously_correct_damaged"]))
                for k,v in x["scores"].items():
                    t=v["domains"]["target_semantic"]
                    csv_rows.append((cohort,arm,sid,k,q,t["correct"],t["assigned"],v["numbered_50"],v["numbered_75"],
                                     v["eligible_instances"],x["pools"]["expanded"]["raw_best"],
                                     v["oracle_conditioned"]["correct_in_oracle"],v["oracle_conditioned"]["oracle_correct"],
                                     x["preservation"].get(k,{}).get("previously_correct_damaged",0),
                                     x["preservation"].get(k,{}).get("corrected",0)))
            note.extend([f"## {cohort} {arm}","",table(("Anatomy","Qualified","E0","E1","E2","E3","E4","E5",
                        "Expanded raw Oracle","Perfect Oracle","E3 damage","E5 damage"),sim),""])
    data.extend(["### E5 override actions","",
                 table(("Cohort","Representation","Retained E0","Different old","Global","Improved",
                        "Regressed","Any previously correct label damaged"),override_rows),""])
    for arm in ("R2","JH"):
        d,f,t=source_rows(development["cases"],arm)
        data.extend([f"### Measured D28 {arm} distribution and preservation","",
                     table(("Source","Candidates","Frozen score p10","p50","p90","Utility p10","p50","p90",
                            "Dominant shifted","Adjacent-owner false joins","Top score quartile with utility below 0.5"),d),"",
                     table(("Source","Feature","Recomputed p10 / p50 / p90","Changed vectors"),f),"",
                     table(("Arm","Old top","Global top","Empty","Old top below 50%","Global top below 50%"),t),"",
                     table(("Training input","Generator pair","Ordinary","Hard","Start-shift","Adjacent mixing",
                            "Frozen misorder"),pairs_audit(out,arm)),"",
                     table(("Head","Override","Correct","Assigned","Damage","Damage rate","Below 20%","Blank"),
                           frontier(development["cases"],arm)),""])
    for arm in ("R2","JH"):
        exp=[]
        original=out.parent/"stage1-model-b-v13-5a-20261208"
        for fold in range(4):
            frozen=choice(original/f"fold-{fold}",arm)[1]
            refit=sealed(out/f"fold-{fold}"/arm/"heads.json")
            for kind,h in (("frozen",frozen),*refit["heads"].items()):
                exp.append((fold,kind,h["penalty"],h["synthetic_fraction"],f'{h["margin_unit"]:.5g}',
                            ", ".join(f"{c:+.4f}" for c in h["coefficients"])))
        data.extend([f"### {arm} coefficients and independent margin scales","",
                     "Coefficient order is "+", ".join(FEATURES)+".","",
                     table(("Fold","Ranker","Penalty","Synthetic weight","Margin unit","Coefficients"),exp),""])
    detail=[]
    for sid in ("s1372","s1233"):
        a=archive["retrospective"]["cases"][sid]["R2"]
        if "caudal" in a:
            for method in ("E0","E1","E2","E3","E4","E5"):
                x=a["caudal"][method]
                detail.append((sid,method,*(f'{x[str(l)]["preserved"]}/{x[str(l)]["formerly_correct"]}'
                                           for l in (4,5)),*(x[str(l)]["correct"] for l in (4,5))))
    data.extend(["### Exact preservation of the R2 caudal segment","",
                 table(("Case","Method","L4 correct preserved","L5 correct preserved","L4 correct","L5 correct"),detail),""])
    data.extend(["### Diagnostic ranking on R2","",
                 table(("Anatomy","Arm","Raw proposed","Emitted","Qualified","Expanded raw Oracle","Perfect Oracle",
                        "Best available rank","Clean L3 ranks with at least three clusters","Raw regret","Damage"),
                   diagnostic(development["cases"],CASES_DEV,"R2")+diagnostic(archive["retrospective"]["cases"],CASES_HIST,"R2")),""])
    tables.write_text("\n".join(data))
    companion.write_text("\n".join(note))
    with (out/"metrics_per_anatomy.csv").open("w",newline="") as f:
        writer=csv.writer(f)
        writer.writerow(("cohort","representation","anatomy","method","qualified","correct","assigned","strict",
                         "75","instances","expanded_raw_oracle","actor_correct_in_oracle","oracle_correct",
                         "previously_correct_damaged","previously_incorrect_corrected"))
        writer.writerows(csv_rows)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for name in ("out","tables","companion"):
        p.add_argument(name,type=Path)
    a=p.parse_args()
    reporting(a.out,a.tables,a.companion)
