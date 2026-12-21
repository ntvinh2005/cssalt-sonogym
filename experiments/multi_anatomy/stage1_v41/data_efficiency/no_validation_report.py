"""Audit and aggregate the paired one-participant no-validation sensitivity."""

import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path

import numpy as np

from aggregate import evaluate, interval
from verify_plan import load
from hashlib import sha256


def save_csv(path, records):
    with path.open("w",newline="") as stream:
        w=csv.DictWriter(stream,fieldnames=records[0])
        w.writeheader()
        w.writerows(records)


def collect(card):
    checks=defaultdict(lambda:np.zeros(4,dtype=np.int64))
    for record in card["outer"]:
        checks[record["protocol"]]+=np.asarray(record["counts"][card["threshold_index"]],dtype=np.int64)
    return {k:evaluate(c) for k,c in checks.items()}


def summarize(args):
    plan=load(args.output/"plan_private.json")
    assert plan["epoch"]==8 and plan["fixed_threshold"]==.45 and plan["validation_annotation"] is False
    assert sha256((args.primary/"plan_common_private.json").read_bytes()).hexdigest()==plan["reference_plan_sha256"]
    assert len(plan["memberships"])==18
    dataset=load(args.manifest)
    scans=dataset["scans"]
    outcomes=defaultdict(dict)
    receipts=[]
    for condition in plan["memberships"]:
        i,name=condition["fold"],condition["arm"]
        suffix=f"fold{i:02d}_n1_r0_{name}"
        fit=args.output/"fits/common/wide"/suffix
        fixed=load(fit/"complete.json")
        validation=load(args.primary/"fits/common/wide"/suffix/"complete.json")
        assert fixed["split"]==condition["split"]==validation["split"]
        assert fixed["threshold"]==.45 and fixed["selected_epoch"]==8
        assert fixed["labeled_validation_frames"]==0 and fixed["validation_f1"] is None
        assert fixed["uses_validation_annotation"] is False
        assert fixed["real_exposures"]==validation["real_exposures"]==6144 and fixed["updates"]==validation["updates"]==384
        assert fixed["init_sha256"]==validation["init_sha256"] and fixed["seed"]==validation["seed"]
        assert fixed["cache_sha256"]==validation["cache_sha256"]==plan["cache_sha256"]
        val_subject=condition["split"]["validation"]
        expected={s["scan"] for s in scans if s["subject"]==condition["split"]["test"]}
        assert expected=={s["scan"] for s in fixed["outer"]}
        assert all("validation_f1" not in h for h in load(fit/"history.json"))
        assert sha256((fit/"best.pt").read_bytes()).hexdigest()==fixed["checkpoint_sha256"]
        label_count=sum(s["frames"] for s in scans if s["subject"] in condition["split"]["train"])
        validation_extra=sum(s["frames"] for s in scans if s["subject"]==val_subject)
        receipts.append({"arm":name,"fold":i,"fixed_epoch":8,"fixed_threshold":.45,"optimizer_updates":384,
                         "real_exposures":6144,"weight_sha256":fixed["checkpoint_sha256"],"job":fixed["job"]})
        for mode,card,cost in (("fixed_final",fixed,label_count),
                               ("inner_validation",validation,label_count+validation_extra)):
            for protocol,val in collect(card).items():
                outcomes[mode,name,protocol][i]=dict(score=val,assigned_annotated_frames=cost)
    summary=[]
    pair=[]
    private=[]
    for (mode,arm,protocol),rows in sorted(outcomes.items()):
        p,r,f1=np.mean([x["score"] for x in rows.values()],axis=0)
        summary.append(dict(policy=mode,arm=arm,protocol=protocol,fit_participants=1,
                            validation_participants=int(mode=="inner_validation"),held_participants=len(rows),
                            mean_fitting_and_validation_frames=np.mean([x["assigned_annotated_frames"] for x in rows.values()]),
                            precision_1mm=p,recall_1mm=r,f1_1mm=f1))
        for (which,ref) in (("fixed_final","scratch"),("inner_validation",arm)):
            if (which,ref)==(mode,arm) or (mode=="inner_validation" and which=="fixed_final"):
                continue
            baseline=outcomes[which,ref,protocol]
            both=sorted(set(baseline)&set(rows))
            delta=[rows[i]["score"][2]-baseline[i]["score"][2] for i in both]
            lo,hi=interval(delta)
            fields=dict(policy=mode,arm=arm,protocol=protocol,control_policy=which,control_arm=ref)
            pair.append(dict(**fields,held_participants=len(both),f1_delta=np.mean(delta),ci_low=lo,ci_high=hi))
            private.extend(dict(**fields,fold=i,f1_delta=d) for i,d in zip(both,delta,strict=True))
    args.public.mkdir(parents=True,exist_ok=True)
    save_csv(args.public/"operating.csv",summary)
    save_csv(args.public/"paired.csv",pair)
    save_csv(args.public/"checkpoint_ledger.csv",receipts)
    save_csv(args.output/"paired_folds_private.csv",private)
    print(f"Verified {len(receipts)} fixed-epoch fits/checkpoint hashes and subject-matched controls")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("primary","output","manifest","public"):
        p.add_argument(name,type=Path)
    summarize(p.parse_args())
