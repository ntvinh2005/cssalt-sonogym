"""Produce readable measured tables and stage-by-stage search diagnostics."""

import argparse
import csv
from pathlib import Path

import numpy as np

from workflows.multi_anatomy.stage1_landmark_v6_data import sealed
from workflows.multi_anatomy.stage1_landmark_v136_run import DEVELOPMENT_CASES, HISTORICAL_CASES


def table(columns,rows):
    return "\n".join(["| "+" | ".join(columns)+" |","| "+" | ".join(["---"]*len(columns))+" |",
                      *("| "+" | ".join(map(str,row))+" |" for row in rows)])


def frac(n,d):
    return f"{n:,}/{d:,} ({n/d:.1%})" if d else "—"


def totals_rows(values):
    output=[]
    for method,row in values.items():
        s=row["summary"]; d=s["domains"]["target_semantic"]; st=s["structures"]
        counts=s["engineering"]["rates"]; o=s["oracle_conditioned"]; rel=s["reliability"]
        output.append((method,frac(d["correct"],d["qualified"]),frac(d["correct"],d["assigned"]),
                       frac(o["correct_in_oracle"],o["oracle_correct"]),
                       f'{st["numbered_50"]}/{st["qualified"]} · {st["numbered_75"]}/{st["qualified"]}',
                       f'{counts["l5_start_accuracy"]["numerator"]}/{counts["l5_start_accuracy"]["denominator"]}',
                       f'{counts["global_shift_rate"]["numerator"]}/{counts["global_shift_rate"]["denominator"]}',
                       f'{d["overall_accuracy_anatomy_macro"]:.1%}',
                       f'{rel["min"]:.1%} / {rel["median"]:.1%}',
                       f'{rel["below_20"]} / {rel["below_50"]} / {rel["below_80"]} / {rel["complete_abstention"]}'))
    return output


def stages(cases,arm):
    x=[c[arm] for c in cases.values()]
    return [(name,sum(d["pools"][p]["count"] for d in x),sum(d["pools"][p]["raw_best"] for d in x),
             sum(d["pools"][p]["propagated_best"] for d in x),
             sum(d["rank"][name]["raw_correct"] for d in x),sum(d["rank"][name]["raw_regret"] for d in x),
             sum(d["rank"][name]["after_confidence"] for d in x),
             sum(d["rank"][name]["propagation_delta"] for d in x),
             sum(d["scores"][name]["domains"]["target_semantic"]["correct"] for d in x))
            for name,p in (("G0","old"),("G1","global"),("G2","expanded"),("G3","expanded"),("G4","expanded"))
            if name in x[0]["rank"]]


def associations(cases,arm):
    a=[r[arm] for r in cases.values()]
    kinds=("old_absolute","global_absolute","expanded_absolute")
    sizes={k:sum(v["clean_max"]>=2 for x in a for v in x["feasibility"][k]["group_support"].values())
           for k in kinds}
    sizes["relative_global"]=sum(v["clean_max"]>=2 for x in a
                                 for v in x["feasibility"]["generated_relative"].values())
    metrics=[]
    for k in ("G0","G1","G2","G3","G4"):
        if k not in a[0]["rank"]:
            continue
        pairs=[q["rank"][k]["pairs"] for q in a]
        value=lambda m:sum(p.get(m,0) for p in pairs)
        missing=recovered=0
        for r in a:
            before=r["scores"]["G0"]
            missed=set(before["supported_levels"])-set(before["correct_levels"])
            missing+=len(missed)
            recovered+=len(missed & set(r["scores"][k]["correct_levels"]))
        metrics.append((k,frac(value("same_correct"),value("predicted_same")),
                        frac(value("same_correct"),value("known_same")),value("adjacent_join_error"),
                        frac(value("ordered_correct"),value("different_assigned")),f"{recovered}/{missing}"))
    return sizes,metrics


def few_cases(cases,which,trace):
    rows=[]
    for sid in which:
        x=cases[sid]["R2"]; f=x["feasibility"]
        t=x["scores"]["G0"]["domains"]["target_semantic"]
        raw=f["generated_relative"]["3"]
        allowed=f["global_absolute"]["group_support"]["3"]
        offered=f["global_absolute"]["exact_level_support"]["3"]
        r=trace[sid]["traces"].get("3",{}).get("local",{})
        rows.append((sid,t["qualified"],f["full_reference_feasible"],f["anchor_valid"],
                     f'{f["old_absolute"]["group_support"]["3"]["clean_max"]}/{raw["qualified"]}',
                     f'{raw["clean_max"]}/{raw["qualified"]}',f'{allowed["clean_max"]}/{raw["qualified"]}',
                     offered,x["pools"]["old"]["raw_best"],x["pools"]["expanded"]["raw_best"],
                     f["best_if_absolute_gate_ignored"],t["correct"],
                     x["scores"]["G2"]["domains"]["target_semantic"]["correct"],
                     x["scores"]["G3"]["domains"]["target_semantic"]["correct"],r.get("reason","—")))
    return rows


def run(out,body,companion):
    dev=sealed(out/"development.json")
    hist=sealed(out/"historical.json")["cohorts"]
    gate=sealed(out/"retrain_gate.json")
    trace=sealed(out/"old_track_feasibility.json")
    sheets=[("D28 out of fold R2",dev["cases"],"R2",dev["summary"]["R2"]),
            ("D28 out of fold JH",dev["cases"],"JH",dev["summary"]["JH"]),
            *((role,block["cases"],"R2",block["summary"]) for role,block in hist.items())]
    sections=["## 4. Measured numerical tables","",f"Development selection **{dev['selection']}**. "
              f"Conditional G4 authorized **{gate['authorized']}**.",""]
    header=("Arm","Correct / all","Correct / assigned","Exact Oracle intersection","Strict · 75%",
            "L5","Shifts","Anatomy-macro","Worst / median","Below 20 / 50 / 80% / blank")
    stage_header=("Arm","Hypotheses","Raw pool maximum","Propagated pool maximum","Raw selected",
                  "Raw regret","After confidence","Propagation delta","Emitted correct")
    csv_rows=[]
    for label,case,arm,summary in sheets:
        sizes,assoc=associations(case,arm)
        duration=[v[arm]["solver"]["runtime_seconds"] for v in case.values()]
        retention=[v[arm]["solver"]["returned"] for v in case.values()]
        diversity=[v[arm]["solver"]["pairwise_hamming_median"] for v in case.values()]
        sections.extend([f"### {label}","",table(header,totals_rows(summary)),"",
            table(stage_header,stages(case,arm)),"",
            f"Median / maximum deterministic beam runtime {np.median(duration):.2f} / {max(duration):.2f} s. "
            f"Relative partitions per case {min(retention)}–{max(retention)}. Median pairwise assignment disagreement "
            f"{np.median(diversity):.1f} clusters. Clean positions with ≥2 qualified clusters "
            f"old {sizes['old_absolute']}, global relative {sizes['relative_global']}, global admitted {sizes['global_absolute']}, "
            f"expanded {sizes['expanded_absolute']} of {5*len(case)} possible positions.","",
            table(("Arm","Same-level precision","Same-level recall","Adjacent-owner false joins",
                   "Correct ordering","Previously missed supported levels recovered"),assoc),""])
        for sid,value in sorted(case.items()):
            for name,row in value[arm]["scores"].items():
                t=row["domains"]["target_semantic"]
                csv_rows.append((label,sid,arm,name,t["qualified"],t["correct"],t["assigned"],
                                 row["numbered_50"],row["numbered_75"],row["eligible_instances"]))
    columns=("Anatomy","Qualified","Full reference feasible","Measured anchor","Old clean L3","Global relative L3",
             "Global absolute L3","Full L3 correct-level candidates","Old raw oracle","Expanded raw oracle",
             "Best rejected start","G0 correct","G2 correct","G3 correct","Old L3 offset audit")
    sections.extend(["### Diagnostic cases","",table(columns,few_cases(dev["cases"],DEVELOPMENT_CASES,trace)+
                 few_cases(hist["retrospective"]["cases"],HISTORICAL_CASES,trace)),"",
                 "Clean group counts exclude groups with known cross-owner contamination. The old targeted offset "
                 "audit checks the required tracks under archived constraints without beam pruning. Statistics from "
                 "raw hypotheses and propagation are reported in separate columns.",""])
    body.write_text("\n".join(sections))
    notes=["# Model B V13.6 per-anatomy numbering","",
           "R2 is the primary representation. Each line compares candidate pool availability and frozen-head emission "
           "on identical measured support.",""]
    for label,cases,arm,_ in sheets:
        if arm!="R2":
            continue
        rows=[]
        for sid,value in sorted(cases.items()):
            x=value[arm]
            d=x["scores"]["G0"]["domains"]["target_semantic"]
            rows.append((sid,d["qualified"],d["correct"],x["scores"]["G1"]["domains"]["target_semantic"]["correct"],
                         x["scores"]["G2"]["domains"]["target_semantic"]["correct"],
                         x["scores"]["G3"]["domains"]["target_semantic"]["correct"],
                         x["pools"]["old"]["raw_best"],x["pools"]["expanded"]["raw_best"],
                         x["oracle_mask"]["oracle_correct"],
                         x["preservation"]["G0"]["G2"]["previously_correct_damaged"]))
        notes.extend([f"## {label}","",table(("Anatomy","Qualified","G0","G1","G2","G3","Old raw oracle",
                     "Expanded raw oracle","Perfect oracle","G2 correct-label damage"),rows),""])
    companion.write_text("\n".join(notes))
    with (out/"metrics_per_anatomy.csv").open("w",newline="") as file:
        writer=csv.writer(file)
        writer.writerow(("cohort","anatomy","representation","arm","qualified","correct","assigned","strict","75","instances"))
        writer.writerows(csv_rows)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for field in ("out","body","companion"):
        p.add_argument(field,type=Path)
    a=p.parse_args()
    run(a.out,a.body,a.companion)
