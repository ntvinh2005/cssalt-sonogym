"""Aggregate repeats within held-out persons and compare matched participant folds."""

import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path

import numpy as np


SEED = 41867
NBOOT = 10000
MARGIN = .02
THRESHOLDS = (.03,.06,.1,.2,.3,.45,.6,.75,.9)


def save(path, rows):
    if not rows:
        return
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def evaluate(count):
    predictions,hits,localized,references = count
    precision = hits/max(predictions,1)
    recall = localized/max(references,1)
    f1=2*precision*recall/max(precision+recall,1e-10)
    return np.array((precision, recall, f1))


def optics(records):
    """Pool scans within protocol and subject before averaging independent subset repeats."""
    table=defaultdict(lambda:defaultdict(list))
    fit_data=defaultdict(list)
    for record in records:
        if not record["outer"]:
            continue
        key=(record["schedule"],record["architecture"],record["arm"],record["size"])
        fit_data[key].append(record)
        at=record["threshold_index"]
        totals=defaultdict(lambda: np.zeros(4,dtype=int))
        for s in record["outer"]:
            totals[s["protocol"]] += np.asarray(s["counts"][at])
        for protocol,count in totals.items():
            table[key+(protocol,)][record["fold"]].append(evaluate(count))
    return ({k:{u:np.mean(a,axis=0) for u,a in items.items()} for k,items in table.items()},fit_data)


def interval(diff):
    delta=np.asarray(diff)
    rng=np.random.default_rng(SEED)
    draws=rng.integers(len(delta),size=(NBOOT,len(delta)))
    return np.quantile(delta[draws].mean(1),[.025,.975])



def historical(v40):
    """Use already measured V40 controls with the same outer participant folds."""
    index=defaultdict(lambda:defaultdict(lambda:np.zeros(4,dtype=int)))
    source=v40/"controls/per_scan_private.csv"
    sources=[(source,"V4_A","frozen_v4_a")]
    for fitted,name in (("scratch","v40_scratch"),("finetune","v40_finetune")):
        sources.extend((path,fitted,name) for path in (v40/"fits"/fitted).glob("*/per_scan_private.csv"))
    for path,method,new_name in sources:
        if not path.exists():
            continue
        with path.open() as f:
            for r in csv.DictReader(f):
                if r["method"]==method and r["operating"]=="True":
                    values=[int(r[k]) for k in ("prediction_points","pred_hits_1mm","ref_hits_1mm","reference_points")]
                    key=("historical","wide",new_name,7,r["protocol"])
                    index[key][int(r["fold"])]+=values
    return {key:{fold:evaluate(value) for fold,value in cases.items()} for key,cases in index.items()}


def metrics(table):
    summary, private, comparisons, differences = [], [], [], []
    for (schedule, arch, arm, size, protocol), inner in sorted(table.items()):
        if len(inner)<1:
            continue
        p,r,f1=np.mean(list(inner.values()),axis=0)
        values=sorted(row[2] for row in inner.values())
        low,high=interval(values)
        summary.append(dict(schedule=schedule,architecture=arch,arm=arm,fit_subjects=size,
                            labeled_people_including_validation=0 if arm=="frozen_v4_a" else size+1,
                            protocol=protocol,subjects=len(inner),
                            precision_macro=p,recall_macro=r,f1_macro=f1,f1_ci_low=low,f1_ci_high=high,median_f1=float(np.median(values)),
                            lower_quartile=float(np.quantile(values,.25)),worst_f1=values[0]))
        for person,(prec,rec,score) in inner.items():
            private.append(dict(schedule=schedule,architecture=arch,arm=arm,fit_subjects=size,protocol=protocol,
                                fold=person,precision=prec,recall=rec,f1=score))
        controls=[("common","wide","scratch",size,"same-size real-only wide matched schedule"),
                  ("common","wide","scratch",7,"seven-subject real-only wide matched schedule"),
                  ("common","wide",arm,7,"full-dose same-arm common schedule"),
                  ("common","wide",arm,size,"same-arm same-dose common schedule"),
                  ("historical","wide","frozen_v4_a",7,"frozen V4 A"),
                  ("historical","wide","v40_scratch",7,"V40 scratch"),
                  ("historical","wide","v40_finetune",7,"V40 full fine-tune")]
        if schedule != "common":
            controls.insert(0,(schedule,"wide","scratch",size,"same-size real-only wide same schedule"))
        used=set()
        for sched,architecture,method,other, label in controls:
            ctl=sched,architecture,method,other,protocol
            if ctl in used or ctl==(schedule,arch,arm,size,protocol):
                continue
            used.add(ctl)
            base=table.get(ctl,{})
            same=sorted(inner.keys() & base.keys())
            if not same:
                continue
            deltas=np.array([inner[k][2]-base[k][2] for k in same])
            for i,val in zip(same,deltas,strict=True):
                differences.append(dict(schedule=schedule,architecture=arch,arm=arm,fit_subjects=size,
                                        protocol=protocol,fold=i,control=label,f1_delta=val))
            lo,hi=interval(deltas)
            leave_one=[(deltas.sum()-v)/(len(same)-1) for v in deltas] if len(same)>1 else [None]
            comparisons.append(dict(schedule=schedule,architecture=arch,arm=arm,fit_subjects=size,
                                    protocol=protocol,control=label,subjects=len(same),difference=float(deltas.mean()),
                                    lower=lo,upper=hi,worst_leave_one=min(leave_one),best_leave_one=max(leave_one),
                                    exploratory_2pp_NI=bool(lo > -MARGIN),
                                    improved=int((deltas>0).sum()),worsened=int((deltas<0).sum())))
    return summary,comparisons,private,differences


def provenance(fit, scan_manifest):
    subjects=defaultdict(int)
    for s in scan_manifest["scans"]:
        subjects[s["subject"]] += s["frames"]
    output=[]
    for (schedule,arch,arm,n),rows in sorted(fit.items()):
        key=dict(schedule=schedule,architecture=arch,arm=arm,fit_subjects=n)
        epochs=[r["selected_epoch"] for r in rows]
        frames=[sum(subjects[s] for s in set(r["split"]["train"]+[r["split"]["validation"]])) for r in rows]
        output.append(dict(**key,fits=len(rows),held_folds=len({r["fold"] for r in rows}),
                           distinct_label_people_including_validator=n+1,mean_assigned_annotation_frames=np.mean(frames),
                           mean_qualified_fit_frames=np.mean([r["labeled_fit_frames"] for r in rows]),
                           mean_qualified_validation_frames=np.mean([r["labeled_validation_frames"] for r in rows]),
                           parameters=rows[0]["parameters"],total_real_exposures=sum(r["real_exposures"] for r in rows),
                           total_sim_exposures=sum(r["simulation_exposures"] for r in rows),
                           optimizer_updates=sum(r["updates"] for r in rows),median_selected_epoch=float(np.median(epochs)),
                           fit_seconds=sum(r["fit_seconds"] for r in rows),outer_seconds=sum(r["outer_seconds"] for r in rows)))
    return output


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("efficiency",type=Path)
    p.add_argument("architectures",type=Path)
    p.add_argument("qualified_manifest",type=Path)
    p.add_argument("publication",type=Path)
    args=p.parse_args()
    cards=[]
    for root in (args.efficiency,args.architectures):
        cards.extend(json.loads(x.read_text()) for x in sorted(root.glob("fits/*/*/*/complete.json")))
    table,runs=optics(cards)
    path=args.architectures/"nested_architecture_private.json"
    if path.exists():
        choices=json.loads(path.read_text())
        chosen={(r["fold"],r["architecture"]) for r in choices}
        selector,_=optics([dict(r,architecture="nested_architecture_selection") for r in cards
                           if (r["fold"],r["architecture"]) in chosen and r["architecture"]!="wide"])
        table.update(selector)
    table.update(historical(args.qualified_manifest.parents[1]))
    summary,pairs,private,differences=metrics(table)
    args.publication.mkdir(parents=True,exist_ok=True)
    save(args.efficiency/"subject_measures_private.csv",private)
    save(args.efficiency/"paired_subjects_private.csv",differences)
    save(args.publication/"operating.csv",[r for r in summary if r["subjects"]>=3])
    save(args.publication/"paired.csv",[r for r in pairs if r["subjects"]>=3])
    save(args.publication/"fit_budget.csv",provenance(runs,json.loads(args.qualified_manifest.read_text())))
    fields=("arm","architecture","fold","repeat","size","schedule","checkpoint_sha256","init_sha256","cache_sha256","job")
    save(args.publication/"weights_manifest.csv",[{k:r[k] for k in fields} for r in cards])
    print(f"Summarized {len(cards)} fits (including training-side architecture screens) and {len(private)} fold/model/protocol rows")


if __name__=="__main__":
    main()
