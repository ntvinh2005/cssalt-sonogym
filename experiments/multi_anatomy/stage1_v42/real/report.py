"""Release aggregate real protocol results after identity-verified rescoring."""

import argparse
from collections import Counter, defaultdict
import csv
import itertools
import json
from pathlib import Path

import numpy as np

PROTOCOLS = ("robot_perpendicular","handheld","robot_other")
METRICS = ("precision","recall","f1")


def scores(values):
    pred,hits,found,ref=np.asarray(values,dtype=float)
    p,r=hits/max(1.,pred),found/max(1.,ref)
    return np.array([p,r,2*p*r/max(1e-15,p+r)])


def dose_1536(v41, folds):
    """Read V41's frozen BCDU dose, testing by held identity rather than index."""
    root=v41/"artifacts/stage1-v41/external_segmentation/fits/van_assche_unet"
    reference={card["split"]["test"]:card for card in folds}
    all_rows=[]
    for path in root.glob("*/fit.json"):
        meta=json.loads(path.read_text())
        role=meta["fold"]
        old=reference[role["test"]]
        split=old["split"]
        if (role["validation"]!=split["validation"] or set(role["train"])!=set(split["train"]) or
            meta["exposures"]!=1536):
            raise ValueError("V41 BCDU roles or exposure counts disagree")
        store=json.loads(json.dumps(old))
        store["arm"]="v41_bcdu_1536"
        old_scans={(x["scan"],x["protocol"],x["frames"]) for x in old["outer"]}
        data=[]
        with (path.parent/"held.csv").open(newline="") as stream:
            for row in csv.DictReader(stream):
                keys=("prediction_points","pred_hits_1mm","ref_hits_1mm","reference_points")
                counts=[int(row[k]) for k in keys]
                data.append(dict(scan=row["scan"],protocol=row["protocol"],frames=int(row["frames"]),counts=[counts]))
        if set((x["scan"],x["protocol"],x["frames"]) for x in data)!=old_scans:
            raise ValueError("V41 BCDU held observation provenance differs")
        store.update(outer=data,threshold_index=0,threshold=meta["threshold"],real_exposures=1536)
        all_rows.append(store)
    if len(all_rows)!=9:
        raise ValueError("V41 BCDU roster incomplete")
    return all_rows


def frozen_audit(scored, v41):
    siblings=v41.parent
    frozen=siblings/"cssalt-sonogym-v40/artifacts/stage1-v40/model_a_adaptation/controls/per_scan_private.csv"
    candidates=siblings/"cssalt-sonogym-v39/artifacts/stage1-v39/model_a/probabilities"
    with frozen.open(newline="") as stream:
        old={r["scan"]:r for r in csv.DictReader(stream) if r["method"]=="V4_A" and r["operating"]=="True"}
    results=dict(bundle_count=len(old),original_cached_archives=0,changed_prediction_counts=0,
                 same_scan_protocol_eligible_frames_reference_points=True,
                 fresh_minus_archived_counts={p:Counter() for p in PROTOCOLS})
    observed={}
    for r in scored:
        if r["arm"]=="frozen_v4_a":
            for x in r["outer"]:
                observed[x["scan"]]=x["protocol"],x["frames"],x["counts"][r["threshold_index"]]
    if set(old)!=set(observed) or len(old)!=17:
        raise ValueError("Frozen comparison scope differs")
    keys=("prediction_points","pred_hits_1mm","ref_hits_1mm","reference_points")
    for scan,(protocol,frames,counts) in observed.items():
        earlier=old[scan]
        if earlier["protocol"]!=protocol or int(earlier["frames"])!=frames:
            raise ValueError("Frozen eligible frame count differs")
        deltas={k:n-int(earlier[k]) for k,n in zip(keys,counts,strict=True)}
        if deltas["reference_points"] != 0:
            raise ValueError("Frozen qualified reference count differs")
        results["changed_prediction_counts"]+=int(any(deltas.values()))
        results["original_cached_archives"]+=int((candidates/scan/"A.candidates.npz").is_file())
        results["fresh_minus_archived_counts"][protocol].update(deltas)
    return results


def table(records):
    result=defaultdict(lambda:defaultdict(list))
    for record in records:
        if record.get("mismatches"):
            continue
        held=record["split"]["test"]
        grouped=defaultdict(lambda:np.zeros(4,dtype=np.int64))
        index=record["threshold_index"]
        for row in record["outer"]:
            grouped[row["protocol"]]+=np.asarray(row["counts"][index],dtype=np.int64)
        for protocol,counts in grouped.items():
            result[record["arm"],protocol][held].append((record["seed"],scores(counts)))
    average={}
    for key,people in result.items():
        average[key]={}
        for person, items in people.items():
            seeds=[seed for seed,_ in items]
            if len(seeds)!=len(set(seeds)):
                raise ValueError("Duplicate held person and seed")
            average[key][person]={seed:point for seed,point in items}
    return average


def finite_sign_flip(delta):
    if len(delta) > 20:
        raise ValueError("Exact sign flip needs the planned small cohort")
    null=np.array(list(itertools.product((-1.,1.),repeat=len(delta)))) @ delta
    return float(np.mean(np.abs(null)+1e-12>=abs(delta.sum())))


def paired(a,b, same_seeds, rng):
    if set(a)!=set(b):
        raise ValueError("Comparator omits a protocol participant")
    points=[]
    for person in sorted(a):
        if same_seeds:
            if set(a[person])!=set(b[person]):
                raise ValueError("Matched repeated runs require the same seeds")
            p=np.stack([a[person][k]-b[person][k] for k in sorted(a[person])]).mean(0)
        else:
            p=np.stack(list(a[person].values())).mean(0)-np.stack(list(b[person].values())).mean(0)
        points.append((person,p))
    delta=np.stack([v for _,v in points])
    picks=rng.integers(len(delta),size=(10000,len(delta)))
    lower,upper=np.quantile(delta[picks].mean(axis=1),[.025,.975],axis=0)
    loo=(delta.sum(axis=0)-delta)/(max(1,len(delta)-1))
    return (dict(people=len(points),
                 **{m:float(delta[:,i].mean()) for i,m in enumerate(METRICS)},
                 f1_lo=float(lower[2]),f1_hi=float(upper[2]),
                 precision_lo=float(lower[0]),precision_hi=float(upper[0]),
                 recall_lo=float(lower[1]),recall_hi=float(upper[1]),
                 worst_person_f1_change=float(delta[:,2].min()),
                 f1_loo_low=float(loo[:,2].min()),f1_loo_high=float(loo[:,2].max()),
                 improved=int((delta[:,2]>0).sum()),deteriorated=int((delta[:,2]<0).sum()),
                 p_signflip=finite_sign_flip(delta[:,2])),points)


def csv_out(path, values):
    if not values:
        raise ValueError(f"No values for {path}")
    with path.open("w",newline="") as stream:
        w=csv.DictWriter(stream,fieldnames=list(values[0]),lineterminator="\n")
        w.writeheader()
        w.writerows(values)


def report(scored,v41,out,private):
    controls=[r for r in scored if r["arm"].startswith("v41_scratch")]
    archived_replay=[r for r in scored if r["arm"]=="v41_replay"]
    if len(controls)!=18 or len(archived_replay)!=9:
        raise ValueError("Archive control fit roster incomplete")
    audit=dict(fits=126, archive_controls=len(controls),
               exact_archive_control_folds=sum(not r["mismatches"] for r in controls),
               exact_archive_replay_folds=sum(not r["mismatches"] for r in archived_replay), mismatched=Counter())
    for r in controls+archived_replay:
        if r["mismatches"]:
            audit["mismatched"][r["arm"]]+=1
    blocked = set(audit["mismatched"])
    all_data=[r for r in scored if r["arm"] not in blocked]+dose_1536(v41,[c for c in scored if c["arm"]=="frozen_v4_a"])
    stats=table(all_data)
    operating=[]
    for (arm,key), values in sorted(stats.items()):
        means=np.stack([np.stack(list(v.values())).mean(0) for v in values.values()])
        if len(means) != dict(zip(PROTOCOLS,(7,6,4),strict=True))[key]:
            raise ValueError(f"Unqualified complete-arm macro score: {arm}/{key}")
        selection=[r["threshold"] for r in all_data if r["arm"]==arm]
        operating.append(dict(arm=arm,protocol=key,people=len(means),seeds=len(next(iter(values.values()))),
                              **{m:float(means[:,i].mean()) for i,m in enumerate(METRICS)},
                              minimum_f1=float(means[:,2].min()),min_threshold=min(selection),max_threshold=max(selection)))
    keyed={(r["arm"],r["protocol"]):r["f1"] for r in operating}
    for (key,expected) in (("v41_scratch_0003",(67.33,67.22)),("v41_scratch_001",(70.25,66.22))):
        if key not in blocked and tuple(round(100*keyed[key,prot],2) for prot in PROTOCOLS[:2])!=expected:
            raise ValueError("Archive operating reference differs from the public V41 release")
    contrasts=[
        ("dual_role","single_balanced",True),("dual_role","v41_scratch_0003",False),
        ("dual_role","v41_scratch_001",False),("replay_kl","replay",True),
        ("replay_kl","v41_scratch_0003",False),("replay_kl","v41_scratch_001",False),
        ("replay_kl","v41_replay",False),("replay","v41_replay",False),
        ("bcdu","v41_bcdu_1536",False),("bcdu","v41_scratch_0003",False),("bcdu","v41_scratch_001",False),
    ]
    rng=np.random.default_rng(42153)
    metrics,details=[],[]
    for candidate,control,matched in contrasts:
        if control in blocked:
            continue
        for protocol in PROTOCOLS:
            header=dict(candidate=candidate,control=control,protocol=protocol)
            result,people=paired(stats[candidate,protocol],stats[control,protocol],matched,rng)
            metrics.append({**header,**result})
            details.extend({**header,"person":person,**dict(zip(METRICS,d,strict=True))} for person,d in people)
    for candidate,control in (("dual_equal","single_balanced"),("dual_equal","dual_role")):
        for protocol in PROTOCOLS:
            control_seed={person:{41017:d[41017]} for person,d in stats[control,protocol].items()}
            result,people=paired(stats[candidate,protocol],control_seed,True,rng)
            header=dict(candidate=candidate,control=control+"_seed41017",protocol=protocol)
            metrics.append({**header,**result})
            details.extend({**header,"person":person,**dict(zip(METRICS,d,strict=True))} for person,d in people)
    scopes=Counter((r["arm"],key) for r in scored for key in r.get("missing_calibration_protocols",()))
    audit["absent_calibration_protocol_counts"]={f"{arm}/{p}":n for (arm,p),n in sorted(scopes.items())}
    audit["archive_record"]={f"{r['arm']}/{r['fold']:02d}":r["checkpoint_sha256"] for r in controls+archived_replay}
    audit["primary_real_seed_average"]=list((41017,42017,43017))
    audit["frozen_control_reconciliation"]=frozen_audit(scored,v41)
    out.mkdir(parents=True,exist_ok=True)
    ledger=[]
    for r in scored:
        if "updates" not in r:
            continue
        totals=Counter()
        for _,p,n in r["exposures_by_subject_protocol"]:
            totals[p]+=n
        if totals != {p:384*n for p,n in zip(PROTOCOLS,(6,6,4),strict=True)}:
            raise ValueError("Real exposure totals differ from prespecified batching")
        ledger.append(dict(arm=r["arm"],fold=r["fold"],seed=r["seed"],real=r["real_exposures"],
                           simulation=r["simulation_exposures"],teacher=r["teacher_forward_examples"],
                           real_perpendicular=totals["robot_perpendicular"],real_handheld=totals["handheld"],
                           real_other_robot=totals["robot_other"],updates=r["updates"],
                           selected_epoch=r["selected_epoch"],threshold=r["threshold"],
                           fit_seconds=r["fit_seconds"],outer_seconds=r["outer_seconds"],
                           checkpoint_sha256=r["checkpoint_sha256"],manifest_sha256=r["manifest_sha256"],
                           scheduler_job=r["scheduler_job"]))
    csv_out(out/"training_ledger.csv",ledger)
    csv_out(out/"operating.csv",operating)
    csv_out(out/"paired.csv",metrics)
    csv_out(private/"paired_people_private.csv",details)
    (out/"audit.json").write_text(json.dumps(audit,sort_keys=True,indent=2)+"\n")
    print(json.dumps({"primary": [r for r in metrics if r["candidate"]=="dual_role" and r["control"]=="single_balanced"],
                      "operating":operating,"audit":audit},indent=2))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("private","v41","public"):
        p.add_argument("--"+name,type=Path,required=True)
    args=p.parse_args()
    report(json.loads((args.private/"scored_private.json").read_text()),args.v41,args.public,args.private)
