"""Aggregate already sealed V34 evidence into small report tables."""

import argparse
from collections import Counter
import csv
import json
from pathlib import Path
from shutil import copyfile

import numpy as np

from .stage1_landmark_v6_data import sealed
from .stage1_landmark_v19_evaluate import write_csv
from .stage1_landmark_v81_data import receipt
from .stage1_landmark_v92_evaluate import npz


SUFFIXES = {
    "repair/per_anatomy.csv": "PER_ANATOMY",
    "repair/per_cohort.csv": "PER_COHORT",
    "observations/acquisition.csv": "ACQUISITION",
    "observations/achieved_poses.csv": "PROBE_POSES",
    "observations/event_coverage.csv": "EVENT_COVERAGE",
    "c3/validation.csv": "MODEL_C3_VALIDATION",
    "side/side_pilot.csv": "SIDE_PILOT",
    "nested/ablation.csv": "NESTED_ABLATION",
    "nested/evaluation-held.csv": "NESTED_ACTUAL",
    "targeted/supervision/targeted_supervision.csv": "TARGETED_SUPERVISION",
    "integration/pilot_joint.csv": "MODEL_C_INTEGRATION",
}


def read_csv(path):
    with path.open() as file:
        return list(csv.DictReader(file))


def paired_views(observations):
    rows=[]
    for path in sorted(observations.glob("*/transverse/receipt.json")):
        case=path.parents[1].name
        banks=[path.parents[1]/n for n in ("longitudinal","transverse")]
        data=[npz(a/"observations.npz") for a in banks]
        labels=[npz(a/"supervision.npz") for a in banks]
        matched=set(data[0]["pair"]) & set(data[1]["pair"])
        for arm,scan,target in zip(("longitudinal","transverse"),data,labels,strict=True):
            indices=np.isin(scan["pair"],list(matched))
            event=target["event"][indices]
            levels=target["ordinal"][indices]
            rows.append(dict(case=case,view=arm,matched=len(matched),
                        sacrum=int(np.sum(event==0)),gap=int(np.sum(event==1)),bone=int(np.sum(event==2)),
                        unknown=int(np.sum(event<0)),qualified_gap_events=len(np.unique(levels[event==1]))))
    return rows


def oracle_receipt(observations):
    rows=[]
    for path in sorted(observations.glob("*/*/receipt.json")):
        case,arm=path.parts[-3:-1]
        card=sealed(path)
        native=npz(path.with_name("supervision.npz"))
        oracle=card["oracle"]
        for name,result in oracle["oracle"].items():
            expected=set(native["ordinal"][native["event"]==1].tolist())
            tracks=[set(native["ordinal"][np.asarray(x["frames"],int)].tolist()) & expected for x in result["tracks"]]
            duplicate=sum(max(sum(q in given for given in tracks)-1,0) for q in expected)
            rows.append(dict(case=case,role=card["summary"]["role"],arm=arm,oracle=name,
                             qualified_gaps=result["observed"],assigned_gaps=result["assigned"],
                             correct_gaps=result["correct"],complete_eligible=oracle["eligible_complete"],
                             complete_success=result["exact_sequence"],partial_success=result["partial_exact"],
                             duplicate_tracks=duplicate if result["tracks"] else None,
                             merged_tracks=sum(len(x)>1 for x in tracks) if result["tracks"] else None,
                             interruptions=sum(t["reason"]=="coverage_gap" for t in result["tracks"])))
    return rows


def benchmark_preservation(out):
    values=sealed(out/"repair/actual_preservation.json")
    result = []
    counts = {s["case"]:int(s["denominator"]) for s in read_csv(out/"repair/per_anatomy.csv")}
    actual = {s["case"]:int(s["actual"]) for s in read_csv(out/"repair/per_anatomy.csv")}
    for baseline in ("E0-S1","E0-original","Official-original"):
        for scope in ("full","lumbar"):
            a=[r[baseline][scope] for r in values.values()]
            total={i:sum(r[i] for r in a) for i in ("prior_shared","lost_shared","lost_off_support","new","lost")}
            catastrophe=sum(actual[s]*5<counts[s]<=v[baseline]["old_lumbar"]*5 for s,v in values.items())
            total["preservation"]=(total["prior_shared"]-total["lost_shared"])/total["prior_shared"]
            result.append(dict(comparator=baseline,domain=scope,**total,
                               newly_catastrophic=catastrophe,anchor_protected=sum(r[baseline]["anchor_ok"] for r in values.values())))
    return result


def paired_interval(out):
    records=read_csv(out/"repair/per_anatomy.csv")
    g=np.array([int(r["actual"])-int(r["baseline"]) for r in records])
    n=np.array([int(r["denominator"]) for r in records])
    rng=np.random.default_rng(3401)
    indices=rng.integers(0,len(g),(10000,len(g)))
    return dict(replicates=len(indices),seed=3401,improved_anatomies=int(np.sum(g>0)),
                declined_anatomies=int(np.sum(g<0)), pooled_delta=float(g.sum()/n.sum()),
                pooled_delta_95_percentile=np.quantile(g[indices].sum(1)/n[indices].sum(1),[.025,.975]),
                macro_delta=float(np.mean(g/n)),
                macro_delta_95_percentile=np.quantile(np.mean((g/n)[indices],axis=1),[.025,.975]))


def model_c(out):
    path=out/"c3/validation.csv"
    if not path.exists():
        return []
    rows=read_csv(path)
    groups=sorted({(r["arm"],r["control"],r["case"].endswith("-same-plane")) for r in rows})
    result=[]
    for arm,control,is_control in groups:
        selected=[r for r in rows if (r["arm"],r["control"],r["case"].endswith("-same-plane"))==(arm,control,is_control)]
        conf=np.sum([np.asarray(json.loads(r["confusion"])) for r in selected],axis=0)
        acc=np.diag(conf)/np.maximum(conf.sum(1),1)
        prec=np.diag(conf)/np.maximum(conf.sum(0),1)
        f1=2*acc*prec/np.maximum(acc+prec,1e-7)
        take={"arm":arm,"control":control,"route":"virtual longitudinal" if is_control else "executed transverse",
              "anatomies":len(selected),"confusion":conf.tolist(),"balanced_accuracy":float(acc.mean()),
              "precision":prec.tolist(),"recall":acc.tolist(),"f1":f1.tolist(),
              "exact_complete":sum(r["complete_exact"]=="True" for r in selected),
              "eligible_complete":sum(r["complete_eligible"]=="True" for r in selected),
              "attempted":len(selected),"partial_exact":sum(r["partial_exact"]=="True" for r in selected)}
        take.update({k:sum(int(r[k]) for r in selected) for k in ("frame_correct","frame_qualified","gap_true",
                        "gap_true_positive","gap_predictions","gap_count_correct","gap_count_assigned","model_abstentions")})
        result.append(take)
    return result


def constraints(out):
    slots=sealed(out/"repair/preservation_oracle.json")
    rows=[]
    for req,res in slots.items():
        kind=Counter()
        for pick in res.get("witness",[]):
            if pick["mode"]!="Repair":
                continue
            f,=(out/"repair/actors").glob(f"*/{pick['case']}/Repair.json")
            records=sealed(f)["records"]
            chosen=next(x for x in records if x["id"]==pick["id"])
            link=chosen.get("same_reconstruction")
            route="emitted" if link is None else "same" if link else "cross"
            kind[route]+=1
        rows.append(dict(comparator=req, status=res["status"], maximum_correct=res["correct"],
                         dual_bound=res.get("dual_bound"), repair_choices=sum(kind.values()),
                         **{k:kind[k] for k in ("same","cross","emitted")}))
    return rows


def run(out,destination):
    destination.mkdir(parents=True,exist_ok=True)
    for src,dst in SUFFIXES.items():
        path=out/src
        if path.exists():
            copyfile(path,destination/f"PHASE1_MODEL_B_V34_{dst}.csv")
    compiled={"MODEL_C3":model_c(out),"PRESERVATION":benchmark_preservation(out),
              "CONSTRAINED_ORACLE":constraints(out),"COUNTING_ORACLES":oracle_receipt(out/"observations"),
              "PAIRED_OBSERVATIONS":paired_views(out/"observations")}
    for key,table in compiled.items():
        if table:
            write_csv(destination/f"PHASE1_MODEL_B_V34_{key}.csv",table)
    receipt(destination/"PHASE1_MODEL_B_V34_PAIRED_ANATOMY_BOOTSTRAP.json",paired_interval(out))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out",type=Path)
    parser.add_argument("files",type=Path)
    args=parser.parse_args()
    run(args.out,args.files)


if __name__=="__main__":
    main()
