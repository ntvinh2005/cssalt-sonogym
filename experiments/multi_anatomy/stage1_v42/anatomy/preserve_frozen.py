"""Compare regenerated actors against the exact historical V34 correct-bin masks."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

from experiments.multi_anatomy.stage1_v39.structure.archives import arrays,digest,index_for,score,sealed,verified_arrays
from experiments.multi_anatomy.stage1_v40.sacrum_transition.train import csv_out,json_out
from .train import Bank,score_actor


def evaluate(args):
    p=json.loads(args.protocol.read_text())
    if digest(args.folds)!=p["manifests"]["anatomy_outer_v40"]:
        raise ValueError("Historical fixed preservation roster changed")
    if digest(args.baselines)!=p["manifests"]["historical_v34_actors"]:
        raise ValueError("Historical V34 actor archive differs from prospective lock")
    old=sealed(args.baselines)["maps"]
    folds=json.loads(args.folds.read_text())
    report=[]
    for f in folds:
        bank=Bank(args.lineage/f"fold-{f['fold']}"/"outer",f,f["fit"],"outer",
                  f["validation"]+f["test"],True,args.lineage)
        for case in f["test"]:
            actor=bank.record(case)
            path=args.maps/f"fold-{f['fold']}"/f"{case}.npz"
            receipt=json.loads(path.with_suffix(".json").read_text())
            if receipt["actor_sha256"]!=actor.sha or receipt["candidate_hash"]!=digest(path):
                raise ValueError("Some compared prediction lineage changed")
            previous,_=verified_arrays(Path(old[case]).with_suffix(".npz"))
            ref,_=verified_arrays(args.reference/f"{case}.npz","reference_sha256")
            old_index=index_for(previous["xyz_mm"],ref)
            np.testing.assert_array_equal(old_index,ref["E0_fixed_index"])
            old_seen,_,old_correct=score(previous,previous["levels"][0],old_index,ref)
            idx=index_for(actor.actor["xyz"],ref)
            predictions=arrays(path)
            for name in sorted(set(predictions)&{"base","risk","risk_retention_only_diagnostic","attachment","pointnet"}):
                seen,_,correct=score_actor(actor.actor,predictions[name],idx,ref)
                for region,domain in (("full",np.ones(len(ref["part"]),bool)),("lumbar",ref["part"]<3)):
                    old_in=old_correct&domain
                    current=correct&domain
                    shared=old_seen&seen&domain
                    row=dict(case=case,region=region,name=name,bins=int(domain.sum()),
                             measured=int((seen&domain).sum()),common_support=int(shared.sum()),
                             joint=int(current.sum()),prior=int(old_in.sum()),
                             gained=int((current&~old_in).sum()),damaged=int((~current&old_in).sum()),
                             retained=int((current&old_in).sum()),damage_off_support=int((old_in&~seen).sum()),
                             damage_on_shared_support=int((old_in&shared&~current).sum()))
                    assert row["gained"]-row["damaged"]==row["joint"]-row["prior"]
                    report.append(row)
    collections=defaultdict(list)
    for row in report:
        collections[row["name"],row["region"]].append(row)
    aggregate={}
    for (name,region),rows in collections.items():
        assert len(rows)==44
        fields=tuple(k for k in rows[0] if k not in ("case","name","region"))
        stats={k:sum(row[k] for row in rows) for k in fields}
        denom,prior=(28138,23272) if region=="lumbar" else (82788,75975)
        assert stats["bins"]==denom and stats["prior"]==prior
        delta=np.array([(r["joint"]-r["prior"])/r["bins"] for r in rows])
        draws=np.random.default_rng(420841).integers(0,len(rows),size=(10000,len(rows)))
        lo,hi=np.quantile(delta[draws].mean(1),[.025,.975])
        aggregate.setdefault(name,{})[region]=dict(**stats,retention=stats["retained"]/prior,
           macro_delta=float(delta.mean()),ci=[float(lo),float(hi)],per_case_regressions=int((delta<0).sum()),
           worst_case_regression=float(delta.min()),meets_99=100*stats["damaged"]<=prior)
    args.output.mkdir(parents=True,exist_ok=True)
    csv_out(args.output/"vs_v34_private.csv",report)
    json_out(args.output/"vs_v34.json",dict(ground_truth_usage="scoring only",model_fit=False,arms=aggregate))
    print({k:(z["lumbar"]["joint"],z["lumbar"]["gained"],z["lumbar"]["damaged"])
           for k,z in aggregate.items()},flush=True)


def main():
    a=argparse.ArgumentParser(description=__doc__)
    for key in ("lineage","maps","reference","output","folds","baselines","protocol"):
        a.add_argument("--"+key,type=Path,required=True)
    evaluate(a.parse_args())


if __name__=="__main__":
    main()
