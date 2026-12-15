"""Export V35 metrics from sealed measurements without changing selection."""

import argparse
import ast
from collections import defaultdict
import csv
import json
from pathlib import Path
from shutil import copy2

import numpy as np

from .stage1_landmark_v6_data import check, sealed
from .stage1_landmark_v19_evaluate import write_csv
from .stage1_landmark_v92_evaluate import npz
from .stage1_model_c_v35_capture import PROTOCOL
from .stage1_model_c_v35_train import training_pairs

PREFIX = "PHASE1_MODEL_C_V35_"
METRICS = (
    "ordinals_correct", "ordinals_assigned", "qualified_gap_frames", "true_gap_frames",
    "false_gap_frames", "unadjudicated_gap_frames", "gap_tracks", "duplicates", "merged",
    "spurious", "unadjudicated_tracks", "missed", "assoc_tp", "assoc_fp", "assoc_fn",
    "assoc_tn", "hard_same", "hard_recovered", "adjacent_pairs", "adjacent_correct",
    "relation_pairs", "relation_correct",
)
SOURCES = {
    "V34_TRACK_AUDIT": "audit_surfaces/v34_track_audit.csv",
    "V34_FAILURE_LEDGER": "audit_surfaces/failure_ledger.csv",
    "OBSERVED_EVENT_ORACLES": "audit_surfaces/oracles.csv",
    "INSTANCE_ASSOCIATION_ORACLES": "audit_surfaces/O4_instances.csv",
    "CLASSIFICATION_PER_ANATOMY": "results/classification.csv",
    "COUNTING_PER_ANATOMY": "results/counting.csv",
    "DIRECTION_REPEATS_AND_GAPS": "results/robustness.csv",
    "MAP_ACCURACY_PER_ANATOMY": "results/map_accuracy.csv",
    "C1_REFERENCE": "results/C1.csv",
}


def read_csv(path):
    if not path.is_file():
        return []
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def summarise(rows, fields):
    return {k:sum(int(r.get(k) or 0) for r in rows) for k in fields}


def grouped(rows, fields):
    by_group = defaultdict(list)
    for r in rows:
        by_group[tuple(r[k] for k in fields)].append(r)
    for key, related in sorted(by_group.items()):
        yield dict(zip(fields,key,strict=True)),related


def ratio(a,b):
    return round(float(a/b),6) if b else None


def classification(rows):
    for ids, cases in grouped(rows,("role","domain","method")):
        cm=sum((np.asarray(ast.literal_eval(r["confusion"])) for r in cases),np.zeros((3,3),dtype=int))
        result={**ids,"anatomies":len(cases),"qualified":int(cm.sum()),"correct":int(np.trace(cm)),
                "accuracy":ratio(np.trace(cm),cm.sum()),"abstained_all_frames":sum(int(r["abstained"]) for r in cases)}
        recalls=[]
        for i,label in enumerate(("sacrum","gap","bone")):
            tp=cm[i,i]
            precision=ratio(tp,cm[:,i].sum())
            recall=ratio(tp,cm[i,:].sum())
            if recall is not None:
                recalls.append(recall)
            result.update({label+"_tp":tp,label+"_predicted":int(cm[:,i].sum()),label+"_qualified":int(cm[i,:].sum()),
                           label+"_precision":precision,label+"_recall":recall,
                           label+"_f1":ratio(2*tp,cm[i,:].sum()+cm[:,i].sum())})
        yield dict(**result,balanced_accuracy=ratio(sum(recalls),len(recalls)),confusion=cm.tolist())


def pooled_counts(rows):
    for ids, cases in grouped(rows,("role","domain","method","support")):
        values=summarise(cases,METRICS)
        flags={key:sum(r.get(key)=="True" for r in cases) for key in ("eligible_complete","exact","partial_exact")}
        adj=values["adjacent_correct"]
        tp,fp,fn,tn=[values[f"assoc_{k}"] for k in ("tp","fp","fn","tn")]
        yield dict(**ids,attempted=len(cases),measured=sum(r["status"]=="measured" for r in cases),**flags,**values,
                   association_precision=ratio(tp,tp+fp),association_recall=ratio(tp,tp+fn),
                   association_specificity=ratio(tn,tn+fp),adjacent_separation=ratio(adj,values["adjacent_pairs"]),
                   gap_precision_on_adjudicated=ratio(values["true_gap_frames"],values["true_gap_frames"]+values["false_gap_frames"]),
                   gap_recall=ratio(values["true_gap_frames"],values["qualified_gap_frames"]),
                   relationship_accuracy=ratio(values["relation_correct"],values["relation_pairs"]),
                   correct_ordinal_fraction=ratio(values["ordinals_correct"],values["qualified_gap_frames"]))


def fixed_maps(rows):
    keys=("lumbar","full","denominator","full_den","level","changed_vertices",
          "lumbar_gained","lumbar_damaged","lumbar_preserved","full_gained","full_damaged","full_preserved")
    for ids,cases in grouped(rows,("role","domain","method")):
        z=summarise(cases,keys)
        per_case=np.asarray([int(c["lumbar"])/int(c["denominator"]) for c in cases])
        lower=np.sort(per_case)[:max(1,int(np.ceil(len(per_case)/4)))]
        yield dict(**ids,anatomies=len(cases),**z,lumbar_accuracy=ratio(z["lumbar"],z["denominator"]),
                   full_accuracy=ratio(z["full"],z["full_den"]),macro=float(np.mean(per_case)),
                   lowest=float(np.min(per_case)),lowest_quartile=float(np.mean(lower)),
                   strictly_above_90=int(np.sum(per_case>.9)),new_catastrophes=sum(r["new_catastrophe"]=="True" for r in cases),
                   lumbar_preservation=ratio(z["lumbar_preserved"],z["lumbar_damaged"]+z["lumbar_preserved"]),
                   full_preservation=ratio(z["full_preserved"],z["full_damaged"]+z["full_preserved"]))


def measures(out, n, cfg):
    role,case,arm=n["role"],n["case"],n["arm"]
    if not n["valid"]:
        return dict(**n,pose_min=None,pose_median=None,pose_max=None), [], {}
    path=out/"dataset"/case/arm
    public=path/"observations.npz"
    private=path/"supervision.npz"
    check(public,sealed(public.with_suffix(".json"))["arrays"])
    check(private,sealed(private.with_suffix(".json"))["arrays"])
    obs=npz(public)
    ref=npz(private)
    angles=obs["tilt_deg"]
    event=ref["event"]
    identity=ref["ordinal"]
    x=obs["position"]
    counts=dict(**n,pose_min=float(angles.min()),pose_median=float(np.median(angles)),pose_max=float(angles.max()),
                first_interface_with_image=int((ref["visible_columns"]>=8).sum()),
                chart_crossings=int(ref["chart_crossing"].any(axis=1).sum()))
    events=[]
    for kind in (0,1,2):
        for k in np.unique(identity[event==kind]):
            i=(event==kind)&(identity==k)
            locations=x[i]
            basis=obs["rotation"][i]
            displacement=np.linalg.norm(locations[:,None]-locations[None,:],axis=-1)
            cosine=np.clip(((basis[:,None]*basis[None,:]).sum(axis=(2,3))-1)/2,-1,1)
            rotations=np.degrees(np.arccos(cosine))
            events.append(dict(role=role,case=case,arm=arm,event_class=("SACRUM","GAP","BONE")[kind],reference_group=int(k),
                               images=len(locations),pass_count=len(np.unique(obs["lane"][i])),
                               diameter_mm=float(displacement.max()),orientation_span_deg=float(rotations.max()),
                               supports_distinct_neighborhoods=bool(displacement.max()>=4 or rotations.max()>=6)))
    bins=training_pairs(event,identity,x,cfg["candidate_radius_mm"])
    pairs=[(c,h,k,len(v)) for (c,h,k),v in bins.items()]
    inventory=dict(case=case,role=role,arm=arm,
                   same_gap_pairs=sum(n for c,h,k,n in pairs if c==0),
                   hard_same_gap_pairs=sum(n for c,h,k,n in pairs if c==0 and h),
                   negative_pairs=sum(n for c,h,k,n in pairs if c!=0),
                   adjacent_verified_pairs=sum(n for c,h,k,n in pairs if c in (1,2)),
                   relationship_pairs=sum(n for c,h,k,n in pairs if c>=0),
                   unique_physical_pairs=len({k for c,h,k,n in pairs}),
                   unique_same_gap_events=len({k for c,h,k,n in pairs if c==0}),
                   unique_adjacent_pairs=len({k for c,h,k,n in pairs if c in (1,2)}))
    return counts,events,inventory


def raw_association(out,cfg,records):
    for row in records:
        if not row["valid"] or row["role"]=="fit":
            continue
        case,role,arm=(row[k] for k in ("case","role","arm"))
        data=out/"dataset"/case/arm
        true=npz(data/"supervision.npz")
        xyz=npz(data/"observations.npz")["position"]
        bins=training_pairs(true["event"],true["ordinal"],xyz,cfg["candidate_radius_mm"])
        for name in ("Geometry","C4-Image","C4-Association","C4-Relative"):
            path=out/"models"/name/"predictions"/case/arm/"native.npz"
            if not path.exists():
                continue
            check(path,sealed(path.with_suffix(".json"))["arrays"])
            predictor=npz(path)["association"]
            for scope in ("all","beyond_8mm","adjacent_negative"):
                values=dict(tp=0,fn=0,tn=0,fp=0)
                physical=set()
                for (kind,hard,physical_pair),obs in bins.items():
                    first,second,_=obs.T
                    qualified=np.ones(len(obs),bool)
                    if scope=="beyond_8mm":
                        qualified=np.linalg.norm(xyz[first]-xyz[second],axis=1)>8
                    if scope=="adjacent_negative":
                        qualified=np.abs(true["ordinal"][first]-true["ordinal"][second])==1
                    first,second=first[qualified],second[qualified]
                    if not len(first):
                        continue
                    physical.add(physical_pair)
                    linked=int(np.sum(predictor[first,second]>=cfg["association_probability"]))
                    yes,no=("tp","fn") if kind==0 else ("fp","tn")
                    values[yes]+=linked
                    values[no]+=len(first)-linked
                yield dict(case=case,role=role,domain=arm,method=name,scope=scope,
                           physical_pairs=len(physical),**values,
                           precision=ratio(values["tp"],values["tp"]+values["fp"]),
                           recall=ratio(values["tp"],values["tp"]+values["fn"]),
                           specificity=ratio(values["tn"],values["tn"]+values["fp"]))


def matched_landmark_reference(out):
    for row in read_csv(out/"results/C1.csv"):
        case,arm=row["case"],row["domain"]
        actual=out/"results/actor"/case/arm/"map.npz"
        source=out/"dataset"/case/arm/"supervision.npz"
        check(actual,sealed(actual.with_suffix(".json"))["arrays"])
        check(source,sealed(source.with_suffix(".json"))["arrays"])
        actor,truth=npz(actual),npz(source)
        judged=truth["event"]>=0
        target=(truth["event"]==1)&(truth["ordinal"]==1)
        c4=(actor["events"]==1)&(actor["ordinal"]==1)
        yield dict(**row,C4_counted_true=int((c4&target).sum()),
                   C4_counted_false=int((c4&judged&~target).sum()),adjudicated_frames=int(judged.sum()))


def run(out,dest):
    cfg=json.loads(PROTOCOL.read_text())
    dest.mkdir(parents=True,exist_ok=True)
    for name,src in SOURCES.items():
        if (out/src).is_file():
            copy2(out/src,dest/f"{PREFIX}{name}.csv")
    rows, events, pairs=[],[],[]
    for entry in sealed(out/"dataset/dataset.json")["records"]:
        row,examples,inventory=measures(out,entry,cfg)
        rows.append(row)
        events.extend(examples)
        if inventory:
            pairs.append(inventory)
    for name,report in (
        ("ACQUISITION",rows),("EVENTS",events),("PAIR_INVENTORY",pairs),
        ("MATCHED_LANDMARK_REFERENCE",list(matched_landmark_reference(out))),
        ("RAW_ASSOCIATION",list(raw_association(out,cfg,rows))),
        ("CLASSIFICATION_SUMMARY",list(classification(read_csv(out/"results/classification.csv")))),
        ("COUNTING_SUMMARY",list(pooled_counts(read_csv(out/"results/counting.csv")))),
        ("MAP_ACCURACY_SUMMARY",list(fixed_maps(read_csv(out/"results/map_accuracy.csv")))),
    ):
        write_csv(dest/f"{PREFIX}{name}.csv",report)
    checkpoints=[]
    for r in sorted((out/"models").glob("*/fit.json")):
        card=sealed(r)
        check(r.with_name("checkpoint.pt"),card["checkpoint"])
        predictions=[sealed(p)["duration_s"] for p in r.parent.glob("predictions/*/*/*.json")]
        checkpoints.append({k:card[k] for k in ("arm","checkpoint","updates","unique_classification_centers",
                           "classification_draws","ordered_pair_draws","unique_physical_event_pairs",
                           "gradient_samples","seconds","job")}|{"prediction_cases":len(predictions),
                           "median_prediction_seconds":float(np.median(predictions)) if predictions else None})
    write_csv(dest/f"{PREFIX}CHECKPOINTS.csv",checkpoints)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("out",type=Path)
    p.add_argument("destination",type=Path)
    args=p.parse_args()
    run(args.out,args.destination)
