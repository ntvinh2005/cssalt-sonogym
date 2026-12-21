"""Render aggregate learning curves and private simulated failure examples."""
import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from .train import match

COLORS = ("#2673a0", "#bd6133", "#267c65")


def curves(root, output, arms):
    fig, axes = plt.subplots(2, len(arms), figsize=(3.7*len(arms), 5.), squeeze=False)
    for j, arm in enumerate(arms):
        for csv_path in sorted((root / arm).glob("fold-*_curve.csv")):
            with csv_path.open() as stream:
                rows = list(csv.DictReader(stream))
            epoch = [int(x["epoch"]) for x in rows]
            axes[0, j].plot(epoch, [float(x["train_loss"]) for x in rows], color=COLORS[0], alpha=.48)
            axes[1, j].plot(epoch, [float(x["validation_center_f1"]) for x in rows], color=COLORS[0], alpha=.48)
            axes[1, j].plot(epoch, [float(x["validation_boundary_f1"]) for x in rows], color=COLORS[1], alpha=.48)
        axes[0, j].set_title(arm.upper())
        axes[1, j].set_ylim(.35, 1)
        axes[1, j].set_xlabel("Epoch")
    axes[0, 0].set_ylabel("Weighted masked loss")
    axes[1, 0].set_ylabel("Inner validation F1")
    fig.suptitle("V40 global longitudinal heads across five folds", fontsize=13)
    fig.text(.5, .014, "Blue center or training loss. Orange boundary. Each trace is one fitting fold.", ha="center", fontsize=8)
    fig.tight_layout(rect=(0,.035,1,.95))
    fig.savefig(output, dpi=170, facecolor="white")
    plt.close(fig)


def example(root, output, arm, case):
    base = root / "cache"
    with np.load(base / "actor" / f"{case}.npz") as actor, \
            np.load(base / "supervision" / f"{case}.npz") as truth, \
            np.load(root / arm / "held" / f"{case}.npz") as prediction:
        axis = prediction["longitudinal_axis_mm"]
        fig, axes = plt.subplots(3, 1, sharex=True, figsize=(9, 7), gridspec_kw={"height_ratios":[1,1,.78]})
        for i, (ax, modality) in enumerate(zip(axes[:2], ("coronal", "sagittal"), strict=True)):
            image = actor[modality][0].astype(np.float32)
            y0 = actor["lower"][i+1]
            ax.imshow(image.T, origin="lower", cmap="gray", aspect="auto", vmin=0, vmax=1,
                      extent=[axis[0], axis[-1], y0, y0 + (image.shape[1]-1)*float(actor["spacing"])])
            ax.set_ylabel("Transverse (mm)" if i==0 else "Depth (mm)")
            ax.set_title(f"{modality.capitalize()} measured intensity")
        ax = axes[2]
        for i, (key, name, color) in enumerate(zip(("centers_mm", "boundary_mm"), ("Centers", "Boundary"), COLORS, strict=False)):
            ax.plot(axis, prediction["heatmap"][i], c=color, alpha=.9, label=name)
            for x in prediction[key]:
                ax.axvline(x, c=color, linewidth=.8, alpha=.65)
            for x in truth[key]:
                if np.isfinite(x):
                    ax.axvline(x, c=color, linestyle="--", linewidth=1, alpha=.6)
        ax.plot(axis, prediction["foreground_probability"], c=COLORS[2], alpha=.85, label="Foreground")
        ax.set_ylim(0.,1.)
        ax.set_ylabel("Probability")
        ax.set_xlabel("World longitudinal position (mm)")
        ax.legend(ncol=3, frameon=False)
        mm, emitted, qualified = match(prediction["centers_mm"], truth["centers_mm"], 8.)
        fig.suptitle(f"{arm.upper()} held simulation {case} · {len(mm)} matched / {emitted} detected / {qualified} qualified\n"
                     "Solid vertical lines are predictions. Dashed lines are evaluator reference proxies.")
        fig.tight_layout(rect=(0,0,1,.90))
        fig.savefig(output, dpi=170, facecolor="white")
        plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--arms", nargs="+", default=["c2", "c3"])
    args = ap.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    curves(args.root, args.output / "learning_curves.png", args.arms)
    for arm in args.arms:
        scores = []
        for path in sorted((args.root / arm / "held").glob("*.npz")):
            with np.load(path) as pred, np.load(args.root / "cache/supervision" / path.name) as truth:
                mm, emitted, qualified = match(pred["centers_mm"], truth["centers_mm"], 8.)
            scores.append((2*len(mm)/max(1,emitted+qualified), path.stem))
        for label, (_, case) in (("best", max(scores)), ("worst", min(scores))):
            example(args.root, args.output / f"{arm}_{label}_held_simulation.png", arm, case)


if __name__ == "__main__":
    main()
