"""Plot aggregate verifier curves and private illustrative surface comparisons."""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial import cKDTree

from fit_verifier import choose

COLORS = {"confidence": "#808080", "scalar": "#89518e", "image": "#1a9580",
          "fusion": "#d26827", "operational": "#23466b"}


def rows(p):
    with p.open(newline="") as f:
        return list(csv.DictReader(f))


def curves(run, evidence, target):
    surface = rows(evidence/"surface_curve_aggregate.csv")
    controls = rows(evidence/"surface_aggregate.csv")
    figure, axes = plt.subplots(2, 2, figsize=(10, 7), constrained_layout=True)
    for ax, protocol, title in zip(axes[0], ("robot_perpendicular", "handheld"),
                                   ("Robot perpendicular", "Handheld"), strict=True):
        for method, color in COLORS.items():
            subset = [x for x in surface if x["protocol"] == protocol and x["mode"] == method]
            if method != "operational" and subset:
                x = np.array([float(x["recall"]) for x in subset])
                y = np.array([float(x["precision"]) for x in subset])
                keep = x > 0
                ax.plot(x[keep], y[keep], color=color, label=method)
            current = [x for x in controls if x["protocol"] == protocol and x["mode"] == method]
            if current:
                ax.scatter(float(current[0]["recall"]), float(current[0]["precision"]), color=color,
                           label="frozen operating point" if method == "operational" else None)
        ax.set(title=title, xlabel="Recall at 1 mm", ylabel="Precision at 1 mm")
    axes[0, 0].legend(fontsize=8)
    for method in ("scalar", "image", "fusion"):
        samples = defaultdict(list)
        for path in run.glob(f"fold_*/{method}/curve.csv"):
            for row in rows(path):
                samples[int(row["epoch"])].append((float(row["train_BCE"]), float(row["validation_AP"])))
        if samples:
            epochs = sorted(samples)
            values = np.array([np.mean(samples[e], axis=0) for e in epochs])
            counts = np.array([len(samples[e]) for e in epochs])
            keep = counts >= 3
            for i in (0, 1):
                axes[1, i].plot(np.array(epochs)[keep], values[keep, i], label=method, color=COLORS[method])
    axes[1, 0].set(xlabel="Epoch", ylabel="Training BCE")
    axes[1, 1].set(xlabel="Epoch", ylabel="Validation candidate AP")
    axes[1, 0].legend(fontsize=8)
    figure.savefig(target/"verifier_aggregate.png", dpi=155)
    plt.close(figure)


def compare_frames(cache, run, target):
    metrics = rows(run/"subject_metrics_private.csv")
    manifest = json.loads((cache/"manifest.json").read_text())
    metadata = {row["scan"]: row for row in manifest["scans"]}
    extremes = defaultdict(list)
    for path in sorted(run.glob("fold_*/predictions_private/*.npz")):
        scan = path.stem
        cohort = metadata[scan]
        protocol = ("handheld" if cohort["modality"] == "handheld" else
                    "robot_perpendicular" if cohort["protocol"].casefold() == "perpendicular" else "robot_other")
        threshold = next(float(r["threshold"]) for r in metrics if r["subject"] == cohort["subject"]
                         and r["protocol"] == protocol and r["mode"] == "fusion")
        with np.load(path) as pred, np.load(cache/scan/"observations.npz") as raw:
            origin, scale = raw["origin"], float(raw["scale"])
            refs, offsets = raw["reference"], raw["offsets"]
            keys = pred["frame"]
            frame_scores = []
            annotated = np.flatnonzero(np.diff(offsets))
            sampling = np.unique(np.linspace(0, len(annotated)-1, min(len(annotated), 8), dtype=int))
            for frame in annotated[sampling]:
                a, b = offsets[frame:frame+2]
                use = np.flatnonzero(keys == frame)
                row, col, rank = (pred[k][use] for k in ("row","col","rank"))
                scores = pred["fusion"][use]
                candidates = np.column_stack((row, col))*scale+origin
                choice = choose(dict(frame=np.zeros(len(row)), col=col), scores)
                base = candidates[rank == 0]
                modified = candidates[choice[scores[choice] >= threshold]]
                ref = refs[a:b]
                fa, fb = (point_f1(p, ref) for p in (base, modified))
                frame_scores.append((fb-fa, frame, base, modified, ref))
            if frame_scores:
                ordered = sorted(frame_scores, key=lambda p: p[0])
                images = raw["images"]
                for label, candidate in (("low", ordered[0]), ("high", ordered[-1])):
                    delta, frame, base, modified, ref = candidate
                    extremes[protocol, label].append((delta, images[frame].copy(), origin, scale, base, modified, ref))
    for (protocol, label), candidates in extremes.items():
        if protocol not in ("robot_perpendicular", "handheld"):
            continue
        delta, image, origin, scale, base, modified, ref = sorted(candidates, key=lambda p: p[0])[0 if label == "low" else -1]
        figure, axes = plt.subplots(1, 2, figsize=(7, 4), constrained_layout=True)
        for ax, points, title in zip(axes, (base, modified), ("Frozen", "Learned fusion"), strict=True):
            ax.imshow(image, cmap="gray", vmin=0, vmax=1)
            reference_pixels = (ref-origin)/scale
            candidate_pixels = (points-origin)/scale
            ax.scatter(reference_pixels[::6,1], reference_pixels[::6,0], c="#00ffff", s=.5)
            ax.scatter(candidate_pixels[:,1], candidate_pixels[:,0], c="#ff8040", s=3)
            ax.set_xlim(25, 125)
            ax.set_ylim(155, -1)
            ax.set_title(title)
        figure.suptitle(f"{protocol.replace('_',' ')} {label} example, Δ F1 {delta:+.2f}")
        figure.savefig(target/f"{protocol}_{label}_private.png", dpi=155)
        plt.close(figure)


def point_f1(points, reference):
    if not len(points):
        return 0.
    p = (cKDTree(reference).query(points)[0] <= 1).mean()
    r = (cKDTree(points).query(reference)[0] <= 1).mean()
    return float(2*p*r/(p+r)) if p+r else 0.


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("cache", "run", "evidence", "output"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--private", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    curves(args.run, args.evidence, args.output)
    if args.private:
        compare_frames(args.cache, args.run, args.output)
