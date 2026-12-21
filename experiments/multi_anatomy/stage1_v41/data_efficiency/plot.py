"""Render audited participant-macro learning curves and real label cost."""

import argparse
from pathlib import Path
import csv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("metrics", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    rows = list(csv.DictReader(args.metrics.open()))
    arms = {"scratch": ("Real only", "#137d82"), "pretrained": ("Simulation initialized", "#1c4d96"),
            "replay100": ("Initialized + replay", "#a46220")}
    panels = {"robot_perpendicular": "Robot perpendicular", "handheld": "Handheld"}
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharex=True, sharey=True)
    for axis, (protocol, label) in zip(axes, panels.items(), strict=True):
        for arm, (name, color) in arms.items():
            selected = sorted((r for r in rows if r["schedule"]=="common" and r["architecture"]=="wide"
                               and r["protocol"]==protocol and r["arm"]==arm),
                              key=lambda r:int(r["fit_subjects"]))
            if not selected:
                continue
            x = np.array([int(r["labeled_people_including_validation"]) for r in selected])
            y, low, high = [np.array([float(r[field])*100 for r in selected])
                            for field in ("f1_macro","f1_ci_low","f1_ci_high")]
            axis.errorbar(x,y,yerr=[y-low,high-y],fmt="o-",capsize=3,color=color,label=name)
        axis.set(title=label, xlabel="Labeled participants including inner validator", xticks=[2,3,5,8])
        axis.grid(axis="y", alpha=.25)
    axes[0].set_ylabel("Held-subject macro F1 at 1 mm (%)")
    axes[1].legend(frameon=False,fontsize=9)
    fig.tight_layout()
    fig.savefig(args.output,dpi=160)
    plt.close(fig)


if __name__=="__main__":
    main()
