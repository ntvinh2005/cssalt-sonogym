"""Create readable tables directly from sealed V13.5-A evaluator receipts."""

import argparse
import csv
from collections import Counter
from pathlib import Path

import numpy as np

from workflows.multi_anatomy.stage1_landmark_v6_data import sealed


def percent(n,d):
    return f"{n/d:.1%}" if d else "—"


def fraction(n,d):
    return f"{n:,}/{d:,} ({percent(n,d)})"


def tablo(headers, rows):
    return "\n".join(["| "+" | ".join(headers)+" |",
                      "| "+" | ".join("---" for _ in headers)+" |",
                      *["| "+" | ".join(map(str,row))+" |" for row in rows]])


def row_summary(arm,method,summary):
    target=summary["domains"]["target_semantic"]
    oracle=summary["oracle_conditioned"]
    struct=summary["structures"]
    rate=summary["engineering"]["rates"]
    reliability=summary["reliability"]
    return (arm,method,fraction(target["correct"],target["qualified"]),fraction(target["correct"],target["assigned"]),
            fraction(oracle["correct_in_oracle"],oracle["oracle_correct"]),
            f'{struct["numbered_50"]}/{struct["qualified"]} · {struct["numbered_75"]}/{struct["qualified"]}',
            f'{rate["l5_start_accuracy"]["numerator"]}/{rate["l5_start_accuracy"]["denominator"]}',
            f'{rate["global_shift_rate"]["numerator"]}/{rate["global_shift_rate"]["denominator"]}',
            f'{reliability["below_20"]} / {reliability["complete_abstention"]}')


def generation(cases):
    rows=[]
    for arm in ("JH","R2"):
        domains=cases[next(iter(cases))][arm]["domain_analysis"]
        for d in sorted(domains,key=int):
            current=[cases[sid][arm]["domain_analysis"][d] for sid in sorted(cases)]
            clean=sum(sum(record["clean_groups_at_least_two"]>0 for record in r["clean_groups"].values()) for r in current)
            source="S0" if d=="0" else f"S1-K{d}"
            for method in current[0]["ranking"]:
                entries=[r["ranking"][method] for r in current]
                stats=lambda k:sum(r[k] or 0 for r in entries)
                depths=[r["scale"] for r in entries if r["scale"] and r["scale"]["raw_gap"] is not None]
                native=np.median([r["raw_gap"] for r in depths]) if depths else None
                sigmoid=np.median([r["sigmoid_gap"] for r in depths]) if depths else None
                discrimination={}
                for k in ("same","adjacent"):
                    samples=[r["relation_discrimination"][k] for r in current]
                    discrimination[k]=fraction(sum(x[0] for x in samples),sum(x[1] for x in samples))
                prior_sum=sum(x["perfect"] for x in current)
                pool=sum(x["pool_best"] for x in current)
                rows.append((arm,source,method,clean,f'{prior_sum:,}',f'{pool:,}',f'{stats("raw_correct"):,}',
                             f'{stats("regret"):,}',f'{stats("no_propagation"):,}' if depths else "—",
                             f'{stats("emitted"):,}' if depths else "—",
                             f'{native:.3g} / {sigmoid:.3g}' if depths else "—",
                             discrimination["same"]+" · "+discrimination["adjacent"]))
    return rows


def stress_rows(cases):
    rows=[]
    for arm in ("JH","R2"):
        per_arm=[x[arm] for x in cases.values()]
        for kind in per_arm[0]:
            per_tag=[x[kind]["scores"] for x in per_arm]
            for name in per_tag[0]:
                result=[x[name] for x in per_tag]
                n=lambda key:sum(r[key] for r in result)
                c,q,a=n("correct"),n("qualified"),n("assigned")
                shifted=sum(bool(row["assigned"] and row["dominant_shift"] not in (0,None)
                              and max(row["offset_counts"].values())>=.65*row["assigned"]) for row in result)
                rows.append((arm,kind,name,fraction(c,q),fraction(a,q),
                             f'{n("correct_l5")}/{n("eligible_l5")}',shifted,n("complete_abstention"),
                             f'{n("relative_pairs_correct")}/{n("relative_pairs_total")}',
                             f'{100*(c-n("parent_correct_on_retained"))/q:+.1f} pp'))
    return rows


def report(out,report_path,companion_path):
    source=sealed(out/"archive.json")
    dev=sealed(out/"development.json")
    locked=sealed(out/"locked/configuration.json")
    hist=sealed(out/"historical.json")
    stress=sealed(out/"synthetic_stress.json")["cases"]
    verified=sealed(out/"baseline_verified.json")
    pick=locked["selection"]
    arm,method=pick["arm"],pick["method"]
    headings=("Input","Rule","Correct / qualified","Correct / assigned","Correct within Oracle",
              "Strict · 75%","L5","Shifts","Below 20% / blank")
    results=[]
    for representation,methods in dev["methods"].items():
        results.extend(row_summary(representation,name,row["summary"]) for name,row in methods.items()
                       if not name.endswith(" best") or name==method+" best")
    after=[]
    for cohort, block in hist.items():
        after.append(row_summary(f"{cohort} {arm}",method,block["selected_summary"]))
        for name,row in source["historical"][cohort].items():
            before,rule=name.split("/")
            after.append(row_summary(f"{cohort} {before}",rule,row))
    old_rank=[c["JH"]["rank_scale"] for c in verified["development"].values()]
    scale_text=", ".join(f'{k.replace("_"," ")} {np.median([s[k] for s in old_rank if k in s]):.5g}'
                       for k in ("deterministic_gap","sigmoid_gap","raw_gap","top_logit","max_coefficient"))
    manifest=[]
    for i in range(4):
        for rep in ("JH","R2"):
            t=sealed(out/f"fold-{i}"/rep/"outer"/"train.json")
            accepted=Counter(v["kind"] for v in t["variants"])
            manifest.append((i,rep,len(t["parent_fit"]),len(t["variants"]),t["rejected_by_plausibility"],
                             ", ".join(f"{k} {n}" for k,n in sorted(accepted.items()))))
    lines=["## Measured results", "",f"The frozen historical replay uses **{arm}/{method}**. "
           f"The development preservation guard was {'met' if pick['preservation_guard_met'] else 'not met'}. "
           "R2/H0 remains the reference.", "", "### Original outer-fold validation", "",
           tablo(headings,results),"","### Archive replay and selected historical comparison","",
           f"Exact frozen arrays and Candidate-Pool Oracle counts were reproduced in all {sum(map(len,verified.values()))} anatomies. "
           f"The original JH ranker diagnostics across outer validation were {scale_text}.","",
           tablo(headings,after),"","### Generation, ranking, confidence and propagation","",
           tablo(("Input","Priors","Ranker","Clean positions","Perfect","Pool","Raw top","Ranking regret",
                  "Without propagation","Emitted","Median linear / sigmoid gap","Same · adjacent held pair discrimination"),
                 generation(dev["cases"])),"","### Augmentation inventory","",
           tablo(("Fold","Input","Fitting parents","Accepted K50","Rejected K50","Categories"),manifest),
           "","### Separate held-parent synthetic stress tests","",
           "Changes use each unperturbed parent's predictions evaluated on the retained synthetic support. "
           "The shift column counts dominant nonzero offsets of at least 65% among assigned points. "
           "The stress L5 diagnostic measures assigned first-position support from retained L5 clusters.","",
           tablo(("Input","Perturbation","Rule","Correct / retained","Assigned / retained","L5","Shift",
                  "Blank","Relative pairs","Change vs parent"),stress_rows(stress)),""]
    report_path.write_text("\n".join(lines))
    sections=[f"# Model B V13.5-A per-anatomy results for {arm}","",
              "Measured qualification and Oracle denominators are fixed within each representation. "
              "Historical results carry development exposure.",""]
    metrics=[]
    for name,batch in [("D28 out of fold",dev["cases"]),*((k,v["cases"]) for k,v in hist.items())]:
        rows=[]
        for sid,representations in sorted(batch.items()):
            for rep,r in representations.items():
                for rule,v in r["scores"].items():
                    t=v["domains"]["target_semantic"]
                    o=v["oracle_conditioned"]
                    row=[name,sid,rep,rule,t["correct"],t["assigned"],t["qualified"],o["correct_in_oracle"],
                         o["oracle_correct"],v["numbered_50"],v["numbered_75"],v["eligible_instances"]]
                    metrics.append(row)
            picked=representations[arm]
            scores=picked["scores"]
            selected=scores[method]
            targets=selected["domains"]["target_semantic"]
            oracle=selected["oracle_conditioned"]
            baseline=scores["H0"]["domains"]["target_semantic"]["correct"]
            manual=scores["T4"]["domains"]["target_semantic"]["correct"]
            raw=max(d["pool_best"] for d in picked["domain_analysis"].values())
            rows.append((sid, targets["qualified"], baseline, manual, targets["correct"], targets["assigned"],
                         fraction(oracle["correct_in_oracle"],oracle["oracle_correct"]),
                         f'{selected["numbered_50"]}/{selected["numbered_75"]}/{selected["eligible_instances"]}',raw))
        sections.extend([f"## {name}","",
                         tablo(("Anatomy","Qualified","H0 correct","T4 correct",f"{method} correct",
                                f"{method} assigned","Oracle-conditioned","Strict / 75% / eligible",
                                "Best raw candidate"),rows),""])
    companion_path.write_text("\n".join(sections))
    with (out/"metrics_per_anatomy.csv").open("w",newline="") as stream:
        writer=csv.writer(stream)
        writer.writerow(("cohort","anatomy","input","rule","correct","assigned","qualified","correct_in_oracle",
                         "oracle_correct","strict","high_coverage","eligible"))
        writer.writerows(metrics)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    for key in ("out","report","companion"):
        cli.add_argument(key,type=Path)
    a=cli.parse_args()
    report(a.out,a.report,a.companion)
