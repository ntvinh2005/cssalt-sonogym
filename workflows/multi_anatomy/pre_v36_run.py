"""Run the bounded CPU-only, frozen Pre-V36 feasibility audit."""

import argparse
from collections import defaultdict
import csv
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import platform
import resource
import time

import numpy as np

from run_stage1_confirmation import file_sha256
from .stage1_landmark_v81_data import receipt

PROTOCOL=Path("experiments/multi_anatomy/pre_v36/protocol.json")


def csv_output(path, rows):
    if not rows:
        raise ValueError(f"Empty audit table {path}")
    with path.open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for row in rows for k in row)),lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def plot(out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    with (out/"FROZEN_CALIBRATION.csv").open() as f:
        rows=list(csv.DictReader(f))
    fields=defaultdict(lambda:np.zeros(3))
    for r in rows:
        if r["role"]=="validation" and r["domain"]=="direct" and r["model"]=="C4-Relative":
            fields[r["calibration"],r["kind"],r["label"],float(r["cut"])]+=(
                float(r["count"]),float(r["true"]),float(r["probability_sum"] or r.get("positives") or 0))
    fig, ax=plt.subplots(1,3,figsize=(12,3.7),constrained_layout=True)
    for model in ("original","prior","temperature"):
        for j,label in enumerate(("Sacrum","Gap","Bone")):
            v=[x for k,x in sorted(fields.items()) if k[:3]==(model,"precision_recall",str(j))]
            xy=[(a[1]/a[2],a[1]/a[0]) for a in v if a[0] and a[2]]
            ax[j].plot(*zip(*xy),marker=".",label=model)
            ax[j].set(xlim=(0,1),ylim=(0,1),title=label,xlabel="Recall",ylabel="Precision")
    ax[-1].legend()
    fig.savefig(out/"validation_precision_recall.png",dpi=150)
    plt.close(fig)
    fig, ax=plt.subplots(figsize=(5,4),constrained_layout=True)
    ax.plot([0,1],[0,1],color=".65",linestyle="--")
    for model in ("original","prior","temperature"):
        v=[x for k,x in sorted(fields.items()) if k[:3]==(model,"reliability","1")]
        xy=[(r[2]/r[0],r[1]/r[0]) for r in v if r[0]]
        ax.plot(*zip(*xy),marker="o",label=model)
    ax.set(xlabel="Mean frozen GAP probability",ylabel="Observed GAP fraction",xlim=(0,1),ylim=(0,1))
    ax.legend()
    fig.savefig(out/"validation_gap_reliability.png",dpi=150)
    plt.close(fig)
    with (out/"PHYSICAL_OPERATING_POINTS.csv").open() as f:
        rows=list(csv.DictReader(f))
    data=defaultdict(lambda:[0,0,0])
    for r in rows:
        if r["role"]=="validation" and r["domain"]=="direct" and "/" in r["method"]:
            for j,k in enumerate(("spurious","retained_physical","observed_physical")):
                data[r["method"]][j]+=int(r[k])
    fig, ax=plt.subplots(figsize=(5.6,4),constrained_layout=True)
    for key,vals in data.items():
        marker="x" if key.endswith("published") else "."
        ax.scatter(vals[0],vals[1]/max(vals[2],1),marker=marker,color="#397caa")
    ax.set(xlabel="Spurious tracks across validation anatomies",ylabel="Fraction of physical gaps retained",ylim=(0,1))
    fig.savefig(out/"validation_track_tradeoff.png",dpi=150)
    plt.close(fig)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("root","work","out"):
        parser.add_argument(name,type=Path)
    parser.add_argument("section",choices=("A","B","both"))
    parser.add_argument("--revision",required=True)
    a=parser.parse_args()
    cfg=json.loads(PROTOCOL.read_text())
    a.out.mkdir(parents=True,exist_ok=True)
    sections=("A","B") if a.section=="both" else (a.section,)
    for key in sections:
        start=time.monotonic()
        wall_start=datetime.now(timezone.utc).isoformat()
        before=resource.getrusage(resource.RUSAGE_SELF)
        if key=="A":
            from .pre_v36_candidates import audit
            prior=json.loads(Path("experiments/multi_anatomy/stage1_model_b_v32/protocol.json").read_text())
            audit(a.root,a.work,a.out,cfg,prior)
        else:
            from .pre_v36_frozen import run
            from .stage1_model_c_v35_capture import PROTOCOL as C4
            run(a.root,a.work,a.out,cfg,json.loads(C4.read_text()))
            plot(a.out)
        after=resource.getrusage(resource.RUSAGE_SELF)
        receipt(a.out/f"{key}_execution.json",dict(revision=a.revision,protocol=file_sha256(PROTOCOL),
              invoked=wall_start,elapsed=time.monotonic()-start,user_cpu=after.ru_utime-before.ru_utime,
              system_cpu=after.ru_stime-before.ru_stime,max_rss_kib=after.ru_maxrss,
              job=os.getenv("SLURM_JOB_ID"),allocated_cpus=os.getenv("SLURM_CPUS_PER_TASK"),
              python=platform.python_version(),numpy=np.__version__))
        print(f"Completed {key}",flush=True)


if __name__=="__main__":
    main()
