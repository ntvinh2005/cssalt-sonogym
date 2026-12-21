"""Render private held-out panels and cohort-aggregate training trajectories."""

import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def render_case(fit, result, cache, record, destination):
    case = cache / result["scan"]
    images = np.load(case / "images.npy", mmap_mode="r")
    with np.load(case / "reference.npz") as source:
        ids, offsets, point, valid = (source[k] for k in ("frames", "offsets", "points", "valid"))
    with np.load(fit / f"{result['scan']}.predictions.npz") as pred:
        i = len(pred["frame"]) // 2
        idx = int(np.searchsorted(ids, pred["frame"][i]))
        row, conf, none = (pred[k][i] for k in ("row", "confidence", "none"))
        threshold = float(pred["threshold"])
    eligible = valid[np.maximum(row, 0), np.arange(len(row))] & (conf >= threshold) & (conf > none)
    ref = point[offsets[idx]:offsets[idx + 1]]
    # Labels are already in the native crop-origin physical frame. Calculate
    # model lattice lateral origin from the valid image aperture and known calibration.
    half = 389 * record["spacing_native_yx_mm"][1] / 2
    origin_x = half - 75 * .5
    frame = np.asarray(images[idx])
    area = [origin_x - .25, origin_x + 149 * .5 + .25, 199 * .5 + .25, -.25]
    fig, ax = plt.subplots(1, 2, figsize=(8, 4))
    for axis in ax:
        axis.imshow(frame, cmap="gray", extent=area)
        axis.set(xlabel="Lateral position (mm)", ylabel="Depth (mm)", ylim=(73, 0))
    ax[0].scatter(ref[:, 1], ref[:, 0], s=.7, c="#61c4e0")
    ax[0].set_title("Annotated surface")
    cols = np.flatnonzero(eligible)
    ax[1].scatter(cols * .5 + origin_x, row[cols] * .5, s=3, c="#e7a838")
    ax[1].set_title("Held-out adapted prediction")
    fig.tight_layout()
    fig.savefig(destination, dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--public-figure", type=Path)
    parser.add_argument("--method", action="append")
    args = parser.parse_args()
    histories = defaultdict(list)
    examples = defaultdict(list)
    cache = args.root / "cache"
    manifest = json.loads((cache / "manifest.json").read_text())
    scan_records = {r["scan"]: r for r in manifest["scans"]}
    for path in sorted((args.root / "fits").glob("*/*/complete.json")):
        fit = path.parent
        method = fit.parent.name
        if args.method and method not in args.method:
            continue
        with (fit / "history.csv").open() as f:
            histories[fit.parent.name].append(list(csv.DictReader(f)))
        with (fit / "per_scan_private.csv").open() as f:
            records = [r for r in csv.DictReader(f) if r["operating"] == "True"]
        for record in records:
            examples[method, record["protocol"]].append((float(record["f1_1mm"]), fit, record))
    for (method, protocol), group in sorted(examples.items()):
        ordered = sorted(group, key=lambda x: (x[0], str(x[1])))
        for name, (_, fit, record) in zip(("minimum", "maximum"), (ordered[0], ordered[-1]), strict=True):
            panel = args.root / "examples_private"
            panel.mkdir(exist_ok=True)
            render_case(fit, record, cache, scan_records[record["scan"]], panel / f"{method}_{protocol}_{name}.png")
    if args.public_figure:
        eligible = {arm: curves for arm, curves in histories.items() if len(curves) >= 3}
        if not eligible:
            return
        fig, axes = plt.subplots(1, 2, figsize=(9, 3.7))
        for arm, curves in eligible.items():
            common = min(len(curve) for curve in curves)
            for axis, field in zip(axes, ("loss", "validation_f1"), strict=True):
                values = np.array([[float(row[field]) for row in curve[:common]] for curve in curves])
                axis.plot(np.arange(common) + 1, values.mean(0), label=f"{arm} ({len(curves)} folds)")
        axes[0].set(xlabel="Epoch", ylabel="Mean training objective")
        axes[1].set(xlabel="Epoch", ylabel="Mean inner validation F1 at 1 mm")
        axes[1].legend(frameon=False)
        fig.tight_layout()
        fig.savefig(args.public_figure, dpi=140)
        plt.close(fig)


if __name__ == "__main__":
    main()
