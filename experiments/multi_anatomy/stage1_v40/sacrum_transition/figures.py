"""Summarize the measured Sacrum learning curves and frozen diagnostic cases."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def make(root, out):
    out.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 6.5))
    for mode, c in zip(("boundary", "transition"), ("#15607d", "#9d4d25"), strict=True):
        folder = sorted((root / mode).glob("*/fit.json"))[0].parent
        fit = json.loads((folder / "fit.json").read_text())
        with (folder / "curves.csv").open() as stream:
            rows = list(csv.DictReader(stream))
        epoch = [int(r["epoch"]) for r in rows]
        for ax, field, title in zip(axes[0], ("train_loss", "val_event_penalty_mm"),
                                    ("Training loss", "Validation event penalty (mm)"), strict=True):
            ax.plot(epoch,[float(r[field]) for r in rows],label=mode,color=c)
            ax.axvline(fit["selected_epoch"], color=c, ls=":", alpha=.65)
            ax.set(xlabel="Epoch",title=title)
            ax.legend(frameon=False)
    for ax, case in zip(axes[1], ("s0014", "s1405"), strict=True):
        target = np.load(root / "supervision" / f"{case}.npz")["landmarks"]
        for mode, c in zip(("boundary", "transition"), ("#15607d", "#9d4d25"), strict=True):
            sample, = (root / mode).glob(f"*/{case}_inference.npz")
            with np.load(sample, allow_pickle=False) as z:
                ax.plot(z["world_x_mm"],np.where(z["valid"],z["probabilities"][1],np.nan),
                        color=c,label=mode)
        if np.isfinite(target[0]):
            ax.axvline(target[0],color="#414746",ls="--",label="Qualified reference edge")
            ax.set_xlim(target[0]-36,target[0]+36)
        ax.set(xlabel="Registered longitudinal coordinate (mm)",ylabel="Edge probability",title=case)
        ax.legend(frameon=False,fontsize=8)
    fig.tight_layout()
    fig.savefig(out/"sacrum_learning_and_edges.png",dpi=180,facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    result = p.parse_args()
    make(result.root, result.out)
