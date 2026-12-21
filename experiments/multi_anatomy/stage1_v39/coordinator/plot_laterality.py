"""Plot an archived simulated measured patch and its fixed-evaluator changes."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from .laterality import fixed
from workflows.multi_anatomy.stage1_landmark_v29_evaluate import reference
from workflows.multi_anatomy.stage1_landmark_v29_metrics import compare_fixed, fields
from workflows.multi_anatomy.stage1_landmark_v34_repair import read_map
from workflows.multi_anatomy.stage1_landmark_v6_data import check, sealed

COLORS = ("#126b8d", "#a75823", "#7e8791")
SIDE_LABELS = ("Left", "Right", "Midline or unresolved")


def plot(v34, v17, local, case, output):
    actor = sealed(local / "actor_seal.json")[case]
    path = local / "actors" / f"{case}.npz"
    check(path, actor["sha256"])
    base, card = read_map(v34 / "actors" / actor["fold"] / case / "Repair.npz")
    if card["sha256"] != actor["v34"]:
        raise ValueError("The measured map differs from the actor stamp")
    ref, _ = reference(v17, case)
    xyz = base["xyz_mm"]
    idx = fixed(xyz, ref)
    fields_input = (base["part"], base["levels"][0])
    with np.load(path) as z:
        before, after = z["base"], z["bilateral_replace"]
        _, _, _, _, lumbar, was_correct = compare_fixed(idx, fields(*fields_input, before), ref)
        seen, _, _, _, _, now_correct = compare_fixed(idx, fields(*fields_input, after), ref)
    affected = before != after
    if not affected.any():
        raise ValueError("Choose an outcome with a nonempty measured change")
    center = xyz[affected, :2].mean(axis=0)
    xy_range = np.array((45, 38))
    relevant = (np.abs(xyz[:, :2] - center) < xy_range).all(axis=1)
    ref_visible = (np.abs(ref["xyz"][:, :2] - center) < xy_range).all(axis=1) & lumbar
    fig, axes = plt.subplots(1, 3, figsize=(12.0, 4.05), sharex=True, sharey=True)
    for ax, title, side in zip(axes[:2], ("Frozen V34 side", "Lane-supported side"), (before, after), strict=True):
        for code, name, color in zip(range(3), SIDE_LABELS, COLORS, strict=True):
            take = relevant & ((side == code) if code < 2 else ~np.isin(side, (0, 1)))
            ax.scatter(xyz[take, 1], -xyz[take, 0], c=color, s=4, linewidths=0, alpha=.54, label=name)
        ax.scatter(xyz[affected, 1], -xyz[affected, 0], s=11, facecolors="none", edgecolors="#22272e",
                   linewidths=.45, label="Side changed")
        ax.set_title(title)
    axes[0].legend(loc="lower right", fontsize=7, markerscale=1.5, frameon=False)
    ax = axes[2]
    surface = ref["xyz"]
    selections = (
        (now_correct & was_correct, "Preserved correct", "#8a949e"),
        (now_correct & ~was_correct, "Newly correct", "#128156"),
        (~now_correct & was_correct, "Damaged", "#b62c27"),
        (~now_correct & ~was_correct & seen, "Still incorrect", "#c4c7ca"),
    )
    for mask, label, color in selections:
        points = surface[ref_visible & mask]
        ax.scatter(points[:, 1], -points[:, 0], c=color, s=13 if "Newly" in label else 6,
                   linewidths=0, label=label)
    ax.set_title("Fixed lumbar evaluator bins")
    ax.legend(loc="lower right", fontsize=7, markerscale=1.5, frameon=False)
    for ax in axes:
        ax.set_aspect("equal")
        ax.set_xlim(center[1] - xy_range[1], center[1] + xy_range[1])
        ax.set_ylim(-center[0] - xy_range[0], -center[0] + xy_range[0])
        ax.set_xlabel("Transverse coordinate (mm)")
    axes[0].set_ylabel("Cranial coordinate (mm)")
    fig.suptitle(f"V39 laterality replay on simulated anatomy {case}", fontsize=13)
    fig.tight_layout()
    fig.savefig(output, dpi=180, facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("v34", "v17", "local", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--case", required=True)
    args = parser.parse_args()
    plot(args.v34, args.v17, args.local, args.case, args.output)


if __name__ == "__main__":
    main()
