"""Plot held subject macro F1 and paired uncertainty for completed experiments."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

NAMES={"native3":"Symmetric 3","native5":"Symmetric 5","native9":"Symmetric 9",
       "pose5":"Pose-aware 5","causal5":"Causal 5","repeat5":"Repeated center",
       "shuffle5":"Shuffled 5","historical":"Prior verifier",
       "small":"10 mm CNN","multiscale":"Multiscale","listwise":"Listwise + NONE"}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--evidence",type=Path,required=True)
    p.add_argument("--baseline",required=True)
    args=p.parse_args()
    with (args.evidence/"results.csv").open(newline="") as f:
        table=[r for r in csv.DictReader(f) if r["support"]=="all" and r["protocol"] in
               ("robot_perpendicular","handheld")]
    order=[name for name in NAMES if any(x["method"]==name for x in table)]
    fig,axes=plt.subplots(1,2,figsize=(10,3.8),sharex=True,layout="constrained")
    for ax,protocol in zip(axes,("robot_perpendicular","handheld"),strict=True):
        group={r["method"]:r for r in table if r["protocol"]==protocol}
        xs=np.arange(len(order))
        for j,name in enumerate(order):
            if name not in group:
                continue
            row=group[name]
            value,lo,hi=[100*float(row[k]) for k in ("delta_f1","ci95_low","ci95_high")]
            ax.errorbar(value,j,xerr=np.array([[max(value-lo,0)],[max(hi-value,0)]]),
                        marker="o",color="#126854",capsize=3)
        ax.axvline(0,color="#87919a",lw=.8)
        ax.set(yticks=xs,yticklabels=[NAMES[m] for m in order],xlabel="F1 change at 1 mm (percentage points)",
               title=protocol.replace("_"," ").title())
        if args.baseline in group:
            record=group[args.baseline]
            ax.set_title(f"{protocol.replace('_',' ').title()}\n"
                         f"Control {100*float(record['f1']):.1f}%, n={record['subjects']}",fontsize=11)
    fig.savefig(args.evidence/"held_effects.png",dpi=180)
    plt.close(fig)


if __name__=="__main__":
    main()
