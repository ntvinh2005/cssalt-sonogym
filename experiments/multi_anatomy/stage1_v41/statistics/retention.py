"""Compare surface retention by resampling anatomies, not repeated model predictions."""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from evidence import csv_read, csv_write, interval


def aggregate(rows):
    metric_names = ("precision_1mm", "recall_1mm", "f1_1mm")
    table = defaultdict(lambda: defaultdict(list))
    for r in rows:
        none_fpr = int(r["detections_on_none"]) / max(1, int(r["expected_none"]))
        table[r["method"], r["threshold_policy"]][r["anatomy"]].append(
            np.array([*[float(r[m]) for m in metric_names], none_fpr]))
    old = {case:np.mean(v,axis=0) for case,v in table["V4_A","fixed_045"].items()}
    rng = np.random.default_rng(41514)
    result = []
    for (method, policy), grouped in sorted(table.items()):
        n = 1 if method == "V4_A" else 9
        if set(grouped) != set(old) or any(len(x) != n for x in grouped.values()):
            raise ValueError("Matched simulator anatomy/fold membership changed")
        means = {case:np.mean(v,axis=0) for case,v in grouped.items()}
        p,r,f1,none = np.mean(list(means.values()),axis=0)
        result.append(dict(method=method,operating_policy=policy,n_anatomies=len(means),
                           real_outer_folds=0 if n==1 else n,precision_1mm=p,recall_1mm=r,f1_1mm=f1,
                           qualified_none_false_positive_rate=none,
                           **interval([v[2]-old[k][2] for k,v in means.items()],rng)))
    return result


def plot(rows,path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fixed = [r for r in rows if r["operating_policy"] == "fixed_045"]
    names = {"V4_A":"Frozen V4 A","categorical_architecture":"Residual categorical",
             "finetune":"Real fine-tune","five_frame":"Native-five","replay":"Fine-tune with replay"}
    fig,ax = plt.subplots(figsize=(8.2,3.4),layout="constrained")
    bars = ax.barh([names[r["method"]] for r in fixed], [100*r["f1_1mm"] for r in fixed],color="#28768a")
    ax.bar_label(bars,fmt="%.1f%%",padding=2)
    ax.set(xlim=(0,106),xlabel="Simulation surface F1 at 1 mm (%)",
           title="Identical anatomies and matched real outer folds")
    ax.grid(axis="x",alpha=.2)
    fig.savefig(path,dpi=150)
    plt.close(fig)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("surface_csv",type=Path)
    p.add_argument("output_directory",type=Path)
    a=p.parse_args()
    a.output_directory.mkdir(parents=True,exist_ok=True)
    rows=aggregate(csv_read(a.surface_csv))
    csv_write(a.output_directory/"surface_paired.csv",rows)
    plot(rows,a.output_directory/"surface_retention.png")


if __name__=="__main__":
    main()
