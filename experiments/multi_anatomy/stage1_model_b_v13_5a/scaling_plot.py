"""Plot paired D28 scaling results and the frozen preservation frontier."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt

from workflows.multi_anatomy.stage1_landmark_v6_data import sealed

LINES = [
    (1, "Augmented priors", "#196a8b", "o"),
    (3, "Synthetic observations", "#247253", "s"),
    (4, "Controlled hypotheses", "#b65b38", "^"),
    (5, "Both training sources", "#7956a6", "D"),
    (6, "Both sources and priors", "#303842", "v"),
]


def render(out):
    metrics=sealed(out/"development.json")["methods"]["JH"]

    def correct(name):
        d=metrics[name]["summary"]["domains"]["target_semantic"]
        return 100*d["correct"]/d["qualified"]

    f,axes=plt.subplots(1,2,figsize=(10.6,4.35),layout="constrained")
    for idx,label,color,marker in LINES:
        names=["S0" if idx==1 else "S2",f"S{idx}-K10",f"S{idx}-K50"]
        axes[0].plot([0,10,50],[correct(x) for x in names],
                    marker=marker,color=color,lw=1.6,label=label)
    axes[0].set(xlabel="Synthetic budget per fitting anatomy",ylabel="Correct on measured D28 (%)",
                xticks=[0,10,50], title="JH budget comparison")
    axes[0].legend(fontsize=8)
    t1=metrics["T1"]["summary"]["domains"]["target_semantic"]["correct"]
    for name,method in metrics.items():
        if not name.startswith("S") or name.endswith(" best"):
            continue
        amount=100*method["damage_vs_T1"]/t1
        axes[1].scatter(amount,correct(name),color="#196a8b" if method["preservation_guard"] else "#b65b38",s=26)
        if name in ("S0","S2","S1-K50","S5-K50","S6-K50"):
            axes[1].annotate(name,(amount,correct(name)),xytext=(4,4),textcoords="offset points",fontsize=8)
    axes[1].axvline(1.,color="#666666",linestyle=":",linewidth=1)
    axes[1].set(xlabel="Previously correct T1 points damaged (%)",ylabel="Correct on measured D28 (%)",
                title="JH preservation and accuracy")
    for ax in axes:
        ax.grid(alpha=.2)
    f.savefig(out/"scaling_and_preservation.png",dpi=180)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("out",type=Path)
    render(p.parse_args().out)
