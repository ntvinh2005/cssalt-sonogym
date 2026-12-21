"""Plot V39 reconstruction preservation from archived measured and evaluator layers."""

import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np


def examples(scores):
    candidates = [row for row in scores if row["arm"] == "E4" and row["domain"] == "lumbar"]
    key = lambda row: (int(row["gain"]) - int(row["damage"]), row["anatomy"])
    ordered = sorted(candidates, key=key)
    return [("largest decline", ordered[0]["anatomy"]),
            ("median change", ordered[(len(ordered) - 1) // 2]["anatomy"]),
            ("largest increase", ordered[-1]["anatomy"])]


def load(path, key):
    with np.load(path, allow_pickle=False) as archive:
        return archive[key]


def plot(archive, output, scores):
    figure, axes = plt.subplots(3, 3, figsize=(11, 10), layout="constrained")
    for row, (description, anatomy) in enumerate(examples(scores)):
        archived = archive / "pipeline"
        original = load(archived / "E0" / anatomy / "prediction.npz", "xyz_mm")
        additive = load(archived / "E4" / anatomy / "prediction.npz", "xyz_mm")[len(original):]
        evaluation = archive / "evaluation" / f"{anatomy}.npz"
        with np.load(evaluation, allow_pickle=False) as reference:
            lumbar = reference["part"] < 3
            xyz = reference["xyz"][lumbar]
            before = reference["E0_fixed_correct"][lumbar]
            after = reference["E4_fixed_correct"][lumbar]
        coordinates = np.median(original, axis=0)
        panels = ((0, 1), (1, 2), (0, 2))
        for axis, (horizontal, vertical) in zip(axes[row], panels, strict=True):
            def draw(points, **style):
                projected = (points - coordinates)[:, [horizontal, vertical]]
                axis.scatter(*projected.T, rasterized=True, **style)

            draw(original, s=0.8, color="#7897ab", alpha=0.25, label="Original measured vertices")
            draw(additive, s=2.0, color="#322650", alpha=0.75, label="Added measured vertices")
            draw(xyz[before & after], s=4.0, color="#59826b", label="Preserved reference bins")
            draw(xyz[before & ~after], s=5.0, color="#b53f40", label="Damaged reference bins")
            draw(xyz[~before & after], s=5.0, color="#fdab44", label="Recovered reference bins")
            axis.set_aspect("equal")
            axis.set_xlabel(f'{("x", "y", "z")[horizontal]} (mm)')
            axis.set_ylabel(f'{("x", "y", "z")[vertical]} (mm)')
        axes[row, 1].set_title(f"{anatomy} · {description} · {int(after.sum())-int(before.sum()):+d} lumbar bins")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="outside upper center", ncol=3)
    figure.savefig(output, dpi=180)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with (args.output / "per_anatomy.csv").open(newline="") as stream:
        plot(args.archive, args.output / "reconstruction_change.png", list(csv.DictReader(stream)))
