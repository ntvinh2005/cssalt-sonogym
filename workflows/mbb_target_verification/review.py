"""Render all selected neighborhoods with raw ultrasound and frozen predictions."""

import argparse
from pathlib import Path
from time import perf_counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from workflows.mbb_direct_sonographic.prepare import read_json, write_json
from workflows.mbb_target_training.evaluate import ARMS
from workflows.mbb_target_training.review import COLORS, geometry, operating_curves, read_arrays

LABELS = {
    "TARGET_VISIBLE": "Directly supported",
    "TARGET_PARTIALLY_VISIBLE": "Partially supported",
    "TARGET_OUT_OF_PLANE": "Target outside plane",
    "TARGET_OUT_OF_FOV": "Target outside field of view",
    "TARGET_OCCLUDED": "Bone-occluded",
    "VISIBILITY_UNCERTAIN": "Uncertain echo evidence",
}
PAIR_TITLES = {"supervised_negative": "Supervised negative", "occluded": "Bone-occluded", "uncertain": "Uncertain"}


def bmode(ax, image):
    low, high = np.percentile(image, (5., 99.5))
    ax.imshow(image, cmap="gray", vmin=low, vmax=max(high, low + 1e-6), interpolation="nearest")
    ax.set(xticks=[], yticks=[])
    for spine in ax.spines.values():
        spine.set_visible(False)


def scale(ax):
    ax.plot([7, 27], [188, 188], color="white", linewidth=2)
    ax.text(7, 183, "10 mm", color="white", fontsize=7)


def overlays(ax, mask, color, size=8):
    r, c = np.nonzero(mask)
    ax.scatter(c, r, s=size, c=color, linewidths=0)


def delta_figure(categories, output):
    fig, panels = plt.subplots(1, 3, figsize=(13.8, 4.5), layout="constrained")
    for category, ax in zip(PAIR_TITLES, panels):
        pairs = categories[category]
        xi = np.arange(len(pairs))
        for i, arm in enumerate(ARMS):
            scores = [p["measurements"][arm]["delta"] for p in pairs]
            ax.scatter(xi + (i - 1.5) * .12, scores, c=COLORS[arm], s=36, label=arm)
        ax.axhline(0, color="#111111", linewidth=.75)
        ax.set(xticks=xi, xticklabels=[str(p["neighborhood"]) for p in pairs], ylim=(-1.05, 1.05),
               xlabel="Executed-pose neighborhood", title=f"{PAIR_TITLES[category]} · {len(pairs)} pairs")
    panels[0].set_ylabel("Confidence on supported image minus comparison")
    panels[-1].legend(fontsize=8)
    fig.savefig(output / "all_matched_neighborhoods.png", dpi=200)
    plt.close(fig)


def pair_panel(kind, pair, rows, raw, masks, predictions, output):
    fig, panels = plt.subplots(2, 4, figsize=(13.5, 8.0), layout="constrained")
    m1 = pair["measurements"]["M1"]
    fig.suptitle(
        f"Neighborhood {pair['neighborhood']} · {PAIR_TITLES[kind]} comparison · "
        f"{pair['translation_mm']:.3f} mm / {pair['rotation_deg']:.3f}°\n"
        f"M1 {m1['acceptance'].replace('_', ' ')} · M1 Δ {m1['delta']:+.3f} · "
        f"B0 Δ {pair['measurements']['B0']['delta']:+.3f}", fontsize=13,
    )
    for axes, key in zip(panels, ("positive_id", "comparison_id")):
        i = rows["M1"][pair[key]]
        m, baseline = predictions["M1"][i], predictions["B0"][i]
        for ax in axes:
            bmode(ax, raw[i])
        xyz = " ".join(f"{1000 * x:.1f}" for x in m["actor_base_to_ee_position_m"])
        attitude = " ".join(f"{x:.3f}" for x in m["actor_base_to_ee_quaternion_wxyz"])
        axes[0].set_title(f"Raw B-mode · {m['sweep']} #{m['frame_sequence']:02d}", fontsize=10)
        axes[0].set_xlabel(f"Robot-base xyz mm [{xyz}]\nQuaternion wxyz [{attitude}]", fontsize=8)
        scale(axes[0])
        overlays(axes[1], masks["geometry"][i], "#68a9dd", 8)
        overlays(axes[1], masks["echo"][i], "#62f4ae", 10)
        overlays(axes[1], masks["uncertainty"][i] & ~masks["geometry"][i], "#f5c878", 4)
        axes[1].set_title(f"Frozen offline labels\n{LABELS[m['visibility']]}", fontsize=10)
        r, c = baseline["row_col"]
        axes[2].scatter(c, r, c="#4ce2ff", marker="+" if baseline["accept"] else "x", s=95)
        axes[2].set_title(f"B0 pose projection · {baseline['confidence']:.3f}\n"
                          + ("Accepted" if baseline["accept"] else "Rejected"), fontsize=10)
        heat = masks["heatmaps"][i]
        axes[3].imshow(np.ma.masked_where(heat < .12, heat), cmap="magma", vmin=0, vmax=1, alpha=.73)
        r, c = m["row_col"]
        axes[3].scatter(c, r, c="#4ce2ff", marker="+" if m["accept"] else "x", s=95)
        axes[3].set_title(f"M1 frozen heatmap · {m['confidence']:.3f}\n"
                          + ("Accepted" if m["accept"] else "Rejected"), fontsize=10)
    output.mkdir(exist_ok=True)
    fig.savefig(output / f"{kind}_{pair['neighborhood']:03d}.png", dpi=190)
    plt.close(fig)


def run(evaluation, reference, output):
    start = perf_counter()
    output.mkdir(parents=True, exist_ok=True)
    cohort = evaluation / "prospective"
    predictions = {arm: read_json(cohort / f"{arm}_original.json")["frames"] for arm in ARMS}
    indices = {arm: {r["acquisition_id"]: i for i, r in enumerate(v)} for arm, v in predictions.items()}
    data = read_arrays(cohort / "review_data.npz")
    arrays = {"geometry": [], "echo": [], "uncertainty": []}
    masks = ["target_geometry_mask", "target_visibility_mask", "target_uncertainty_mask"]
    assets = {}
    for folder in sorted((evaluation / "labels").iterdir()):
        combined = read_arrays(folder / "labels.npz")
        for r in read_json(folder / "manifest.json")["frames"]:
            assets[r["acquisition_id"]] = {name: combined[name][r["label_archive_index"]] for name in masks}
    for r in predictions["M1"]:
        for key, name in zip(arrays, masks):
            arrays[key].append(assets[r["acquisition_id"]][name])
    arrays["heatmaps"] = read_arrays(cohort / "M1_original.npz")["heatmaps"]
    categories = read_json(evaluation / "pairs.json")["prospective"]["pairs"]
    delta_figure(categories, output)
    for kind, pairs in categories.items():
        for pair in pairs:
            pair_panel(kind, pair, indices, data["images"], arrays, predictions, output / "matched_pairs")
    operating_curves(cohort, output, "M1")
    geometry(cohort, output, reference)
    write_json(output / "matched_figure_receipt.json", {
        "n_matched_pair_panels": sum(len(pairs) for pairs in categories.values()),
        "colors": {"evaluator_projection": "blue", "evaluator_supported_echo": "green",
                   "evaluator_uncertainty": "amber", "prediction_center": "cyan"},
        "elapsed_seconds": perf_counter() - start,
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("evaluation", "reference", "output"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    run(**vars(parser.parse_args()))

