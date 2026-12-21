"""Export approved aggregate real comparisons and paired simulated fixed-domain evidence."""

import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
import shutil

import numpy as np

TOLS = (0.5, 1, 2, 3, 5)
PROTOCOLS = ("robot_perpendicular","handheld","robot_other")
BASELINES = ("V4_A","scratch","finetune","dense")
SCOPE = "all_available"
SEED = 41001


def csv_read(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def csv_write(path, records):
    if not records:
        return
    path.parent.mkdir(parents=True,exist_ok=True)
    fields = dict.fromkeys(k for row in records for k in row)
    with path.open("w",newline="") as f:
        w = csv.DictWriter(f,fieldnames=fields)
        w.writeheader()
        w.writerows(records)


def interval(pairs,rng):
    delta = np.asarray(pairs,dtype=float)
    permutations=rng.integers(0,len(delta),size=(10000,len(delta)))
    mean = delta[permutations].mean(axis=1)
    leave_one = (delta.sum()-delta)/(len(delta)-1) if len(delta)>1 else np.array([delta[0]])
    return dict(delta=float(delta.mean()),ci_low=float(np.quantile(mean,.025)),ci_high=float(np.quantile(mean,.975)),
                improved=int((delta>0).sum()),deteriorated=int((delta<0).sum()),
                smallest_loo_delta=float(leave_one.min()),largest_loo_delta=float(leave_one.max()))


def weighted_subject(scans):
    def score_mm(t):
        h = sum(int(r[f"pred_hits_{t:g}mm"]) for r in scans)
        l = sum(int(r[f"ref_hits_{t:g}mm"]) for r in scans)
        p = sum(int(r["prediction_points"]) for r in scans)
        q = sum(int(r["reference_points"]) for r in scans)
        precision, recall = (h/p if p else 0.), l/q
        return dict(precision=precision,recall=recall,f1=2*precision*recall/(precision+recall)
                    if precision+recall else 0.)
    return {t:score_mm(t) for t in TOLS}


def external(args):
    archive = args.v40 / "model_a_adaptation"
    source = args.artifacts / "external_segmentation"
    fit_root = source if args.dose is None else source / f"dose_{args.dose}"
    old = csv_read(archive/"per_subject_private.csv")
    baseline = defaultdict(dict)
    for r in old:
        if r["scope"]==SCOPE and r["method"] in BASELINES:
            baseline[r["method"],r["protocol"]][r["subject"]] = float(r["f1_1mm"])
    cases=defaultdict(list)
    fit_log=[]
    for f in sorted(fit_root.glob("fits/*/*/fit.json")):
        r=json.loads(f.read_text())
        mode=r["phase"]
        fold=r["fold"]["fold"]
        rows = csv_read(f.with_name("held.csv"))
        for row in rows:
            cases[mode,row["protocol"],row["subject"]].append(row)
        fit_log.append(dict(method=mode,fold=fold,checkpoint_sha256=r["checkpoint_sha256"],architecture=r["architecture"],
                            initialization_sha256=r["initialization_sha256"],parameters=r["parameters"],seed=r["seed"],
                            elapsed_seconds=r["seconds"],optimizer_updates=r["optimizer_updates"],exposures=r["exposures"],
                            selected_epoch=r.get("selected_epoch"),threshold=r["threshold"],job=r["scheduler_job"],
                            fitting_people=len(r["fold"]["train"])))
    rng=np.random.default_rng(SEED)
    operating,pair_rows,private=[],[],[]
    for mode,protocol in sorted({k[:2] for k in cases}):
        roster={k[-1]:v for k,v in cases.items() if k[:2]==(mode,protocol)}
        subjects={s:weighted_subject(scans) for s,scans in roster.items()}
        scans=[r for group in roster.values() for r in group]
        values=np.array([q[1]["f1"] for q in subjects.values()])
        limits=[]
        for t in TOLS:
            flat={k+f"_{t:g}mm":float(np.mean([v[t][k] for v in subjects.values()])) for k in ("precision","recall","f1")}
            limits.append(flat)
        row=dict(method=mode,protocol=protocol,participants=len(roster),scans=len(scans),
                 frames=sum(int(s["frames"]) for s in scans),
                 subject_median_f1=float(np.median(values)),lower_quartile_f1=float(np.quantile(values,.25)),
                 worst_f1=float(values.min()),weakest_quartile_mean=float(np.sort(values)[:max(1,int(np.ceil(len(values)/4)))].mean()),
                 pooled_f1_1mm=weighted_subject(scans)[1]["f1"],
                 median_scan_frame_latency_s=float(np.median([float(s["seconds_per_frame"]) for s in scans])))
        for l in limits:
            row.update(l)
        operating.append(row)
        control={old_name:baseline[old_name,protocol] for old_name in BASELINES}
        for k,ls in cases.items():
            if k[1]==protocol and k[0]!=mode:
                control.setdefault(k[0],{})[k[2]]=weighted_subject(ls)[1]["f1"]
        for control_name,population in sorted(control.items()):
            ids=sorted(set(roster)&set(population))
            if not ids:
                continue
            deltas=[subjects[i][1]["f1"]-population[i] for i in ids]
            pair_rows.append(dict(method=mode,protocol=protocol,comparator=control_name,n=len(ids),**interval(deltas,rng)))
            private.extend(dict(method=mode,protocol=protocol,comparator=control_name,subject=i,delta=d)
                           for i,d in zip(ids,deltas,strict=True))
    output = args.public / "external_segmentation/evidence"
    if args.dose is not None:
        output /= f"dose_{args.dose}"
    csv_write(output/"aggregate_operating.csv",operating)
    csv_write(output/"paired_bootstrap.csv",pair_rows)
    csv_write(output/"checkpoint_ledger.csv",fit_log)
    csv_write(fit_root/"paired_subject_deltas_private.csv",private)
    meta = source / "weight-provenance.json"
    if meta.exists() and args.dose is None:
        output.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(meta,output/meta.name)
    meta = source / "sonogym_pretraining.json"
    if meta.exists() and args.dose is None:
        shutil.copyfile(meta,output/meta.name)


def copy_sim(args):
    mapping = {
        "pointnet/anchor_coordinate_revision": ("pointnet_baselines/evidence/pointnet",("summary.json","per_anatomy.csv","instances.csv")),
        "pointnet/hierarchical": ("pointnet_baselines/evidence/hierarchical",("summary.json","per_anatomy.csv","instances.csv")),
        "local_correction": ("local_correction/evidence",("summary.json","per_anatomy.csv","preservation.csv","historical_overlap.json")),
        "integration": ("integration/evidence",("p2_summary.json","p2_per_anatomy.csv","surface_per_anatomy.csv")),
    }
    for artifact,(target,names) in mapping.items():
        destination=args.public/target
        destination.mkdir(parents=True,exist_ok=True)
        for name in names:
            source=args.artifacts/artifact/name
            if source.is_file():
                shutil.copyfile(source,destination/name)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("artifacts","public","v40"):
        parser.add_argument("--"+name,type=Path,required=True)
    parser.add_argument("phase",choices=("external","simulation","all"))
    parser.add_argument("--dose",type=int,choices=(1,4))
    args=parser.parse_args()
    if args.phase in ("external","all"):
        external(args)
    if args.phase in ("simulation","all"):
        copy_sim(args)


if __name__=="__main__":
    main()
