"""Aggregate held-subject physical outcomes without exporting participant IDs."""
import argparse
from collections import defaultdict
import csv
from pathlib import Path
import json

import numpy as np


def rows(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def csv_write(path,content):
    with path.open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(content[0]))
        writer.writeheader()
        writer.writerows(content)


def cmp(selected,curves,baseline):
    result=[]
    rng=np.random.default_rng(414190)
    groups=sorted({key[:2] for key in selected})
    for support,protocol in groups:
        if (support,protocol,baseline) not in selected:
            continue
        original=selected[support,protocol,baseline]
        for (a,b,method),table in sorted(selected.items()):
            if (a,b)!=(support,protocol):
                continue
            keys=sorted(set(table)&set(original))
            if not keys:
                continue
            new=np.array([table[k] for k in keys])
            old=np.array([original[k] for k in keys])
            delta=new[:,2]-old[:,2]
            boot=rng.choice(delta,(10_000,len(keys))).mean(1)
            lows,highs=np.quantile(boot,[.025,.975])
            matched_p=[]
            matched_r=[]
            for k, base in zip(keys,old,strict=True):
                stats=curves[support,protocol,method,k]
                p=[c[0] for c in stats if c[1]>=base[1] and c[1]>0]
                r=[c[1] for c in stats if c[0]>=base[0] and c[0]>0]
                if p:
                    matched_p.append((base[0],max(p)))
                if r:
                    matched_r.append((base[1],max(r)))
            loo=(delta.sum()-delta)/(len(delta)-1) if len(delta)>1 else delta
            result.append(dict(support=support,protocol=protocol,method=method,subjects=len(keys),
                               precision=float(new[:,0].mean()),recall=float(new[:,1].mean()),f1=float(new[:,2].mean()),
                               baseline_f1=float(old[:,2].mean()),delta_f1=float(delta.mean()),
                               ci95_low=float(lows),ci95_high=float(highs),median=float(np.median(new[:,2])),
                               lower_quartile=float(np.quantile(new[:,2],.25)),worst=float(new[:,2].min()),
                               improved=int((delta>0).sum()),deteriorated=int((delta<0).sum()),
                               remove_one_delta_min=float(loo.min()),remove_one_delta_max=float(loo.max()),
                               reaches_baseline_recall=len(matched_p),
                               precision_at_baseline_recall=float(np.asarray(matched_p)[:,1].mean()) if matched_p else None,
                               paired_precision_delta=float(np.diff(matched_p).mean()) if matched_p else None,
                               reaches_baseline_precision=len(matched_r),
                               recall_at_baseline_precision=float(np.asarray(matched_r)[:,1].mean()) if matched_r else None,
                               paired_recall_delta=float(np.diff(matched_r).mean()) if matched_r else None))
    return result


def temporal(run):
    total=defaultdict(lambda:np.zeros(4,dtype=int))
    operating={}
    receipts=defaultdict(list)
    for file in sorted(run.glob("fits/*/fold_*/complete.json")):
        stamp=json.loads(file.read_text())
        method=stamp["variant"]
        receipts[method].append({k:stamp[k] for k in ("checkpoint_sha256","initialization_sha256","parameters",
                                                      "optimizer_steps","frame_exposures","selected_epoch","elapsed_s")})
        for row in rows(file.parent/"held_private.csv"):
            for protocol in (row["protocol"],"all"):
                key=(row["subgroup"],protocol,method,row["subject"],float(row["threshold"]))
                total[key]+=np.array([int(row[k]) for k in ("prediction","pred_hits","ref_hits","reference")])
                if row["operating"]=="True":
                    operating[key[:-1]]=key[-1]
    selected=defaultdict(dict)
    curves=defaultdict(list)
    for (support,protocol,method,person,threshold),(n,hit,hr,ref) in total.items():
        p=hit/max(n,1)
        r=hr/max(ref,1)
        score=(p,r,2*p*r/max(p+r,1e-15))
        key=(support,protocol,method,person)
        curves[key].append(score)
        if threshold == operating[key]:
            selected[key[:3]][person]=score
    return cmp(selected,curves,"center"),receipts


def verifier(run):
    selected=defaultdict(dict)
    curves=defaultdict(list)
    receipts=defaultdict(list)
    source_receipts=[]
    for file in sorted(run.glob("fits/fold_*/complete.json")):
        record=json.loads(file.read_text())
        source_receipts.extend([record["detector_receipt"]]+[a["source"] for a in record["oof_train_lineage"]])
        for sub in sorted(file.parent.glob("*/complete.json")):
            info=json.loads(sub.read_text())
            receipts[info["kind"]].append(info)
        for row in rows(file.parent/"held_private.csv"):
            key=("all",row["protocol"],row["mode"],row["subject"])
            score=tuple(float(row[k]) for k in ("precision","recall","f1"))
            curves[key].append(score)
            if row["operating"]=="True":
                selected[key[:3]][key[3]]=score
    unique={r["checkpoint_sha256"]:r for r in source_receipts}
    out={**receipts,"nested_source_detectors":{k:{"train_subjects":len(v["config"]["personnel"]),
                                                 "optimizer_updates":v["optimizer_updates"],
                                                 "elapsed_s":v["elapsed_s"]} for k,v in unique.items()}}
    return cmp(selected,curves,"operational"),out


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("track",choices=("temporal","verifier"))
    p.add_argument("--run",type=Path,required=True)
    p.add_argument("--public",type=Path,required=True)
    args=p.parse_args()
    result,receipts=(temporal if args.track=="temporal" else verifier)(args.run)
    if not result:
        raise ValueError("No evaluated paired folds")
    args.public.mkdir(exist_ok=True,parents=True)
    csv_write(args.public/"results.csv",result)
    (args.public/"training_receipts.json").write_text(json.dumps(receipts,indent=2)+"\n")
