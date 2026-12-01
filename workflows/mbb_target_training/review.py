"""Render training curves, evaluation errors and paired ultrasound perturbations."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

from workflows.mbb_direct_sonographic.prepare import read_json, write_json
from .data import CATEGORIES, near, pose_arrays
from .metrics import average_precision
from .models import normalize
from .evaluate import ARMS

COLORS = {"B0": "#455a6e", "B1": "#a069c5", "M1": "#db683a", "M2": "#128882"}


def read_arrays(path):
    with np.load(path, allow_pickle=False) as archive:
        return {k: archive[k] for k in archive.files}


def training(models, out):
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.7), layout="constrained")
    for arm in ("B1", "M1", "M2"):
        events = read_json(models / f"{arm}_history.json")
        chosen = read_json(models / f"{arm}_validation.json")["epoch"]
        for ax, key, title in zip(axes, ("loss", "ap", "fraction_positive_within_5mm"),
                                  ("Training objective", "Validation PR-AUC", "Validation recall within 5 mm")):
            ax.plot([p["epoch"] for p in events], [p[key] for p in events], color=COLORS[arm], label=arm)
            ax.scatter(chosen, events[chosen - 1][key], s=19, c=COLORS[arm])
            ax.set(xlabel="Epoch", title=title)
    axes[0].legend(loc="upper right")
    fig.savefig(out / "training_curves.png", dpi=190)
    plt.close(fig)


def operating_curves(folder, out, selected):
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2), layout="constrained")
    for arm in ARMS:
        path = folder / f"{arm}_original.json"
        rows = read_json(path)["curve"]
        axes[0].plot([v["recall"] for v in rows], [v["precision"] for v in rows], label=arm, color=COLORS[arm])
        usable = [v for v in rows if v["median_2d_accepted_positive_mm"] is not None]
        axes[1].plot(
            [(v["tp"] + v["fp"]) / (v["positive_count"] + v["negative_count"]) for v in usable],
            [v["median_2d_accepted_positive_mm"] for v in usable], label=arm, color=COLORS[arm],
        )
    for treatment, color in zip(("original", "blank", "shuffle", "local_mask"),
                                (COLORS[selected], "#999999", "#8882c8", "#cc9c48")):
        rows = read_json(folder / f"{selected}_{treatment}.json")["curve"]
        axes[2].plot([v["recall"] for v in rows], [v["precision"] for v in rows],
                     label=treatment.replace("_", " "), color=color)
    axes[0].set(xlabel="Recall", ylabel="Precision", title="Detection of supported echoes", xlim=(0, 1), ylim=(0, 1.03))
    axes[1].set(xlabel="Coverage among supervised images", ylabel="Median 2D error (mm)",
                title="Error on accepted positives")
    axes[2].set(xlabel="Recall", ylabel="Precision", title=f"{selected} image controls", xlim=(0, 1), ylim=(0, 1.03))
    for ax in axes:
        ax.legend(fontsize=8)
    fig.suptitle(folder.name.capitalize() + " evaluation")
    fig.savefig(out / f"{folder.name}_curves.png", dpi=190)
    plt.close(fig)


def examples(folder, out, selected):
    data = read_arrays(folder / "review_data.npz")
    original = {arm: read_json(folder / f"{arm}_original.json")["frames"] for arm in ARMS}
    predictions = {arm: read_arrays(folder / f"{arm}_original.npz") for arm in ("M1", "M2")}
    perturb = {k: read_arrays(folder / f"{selected}_{k}.npz") for k in ("shuffle", "local_mask", "blank")}
    raw = normalize(data["images"]).numpy()[:, 0]
    rows = original[selected]
    picks = []
    conditions = [
        (data["kind"] == 2, "Direct echo"),
        (data["kind"] == 3, "Partial echo"),
        (np.array([r["accept"] for r in rows]) & (data["kind"] <= 1), "False positive"),
        (~np.array([r["accept"] for r in rows]) & np.isin(data["kind"], [2, 3]), "False negative"),
        ((data["kind"] <= 1) & (np.isin(data["semantic"], [1, 2]).sum((1, 2)) >= 3), "Difficult negative"),
        (data["kind"] == 4, "Occluded"),
        (data["kind"] == 5, "Uncertain"),
    ]
    for mask, label in conditions:
        candidates = [int(i) for i in np.flatnonzero(mask) if i not in {p[0] for p in picks}]
        if candidates:
            picks.append((candidates[0], label))
    if not picks:
        return
    fig, panels = plt.subplots(len(picks), 7, figsize=(15.2, 2.4 * len(picks)), layout="constrained", squeeze=False)
    for (i, category), axes in zip(picks, panels):
        for ax in axes:
            ax.imshow(raw[i], cmap="gray", vmin=0, vmax=1, interpolation="nearest")
            ax.axis("off")
        row, col = np.nonzero(data["echo"][i])
        axes[0].scatter(col, row, color="#48eda5", s=7)
        axes[0].set_title(f"{category} · frame {rows[i]['frame_sequence']}\nB-mode + sealed echo label", fontsize=8)
        axes[0].plot([5, 15], [190, 190], color="white")
        axes[0].text(5, 185, "5 mm", color="white", fontsize=6)
        for arm in ("B0", "B1"):
            point = original[arm][i]
            r, c = point["row_col"]
            axes[1].scatter(c, r, color=COLORS[arm], marker="+" if point["accept"] else "x", s=26)
        axes[1].set_title("B0 gray / B1 purple\n" + " | ".join(f"{original[a][i]['confidence']:.2f}" for a in ("B0", "B1")), fontsize=8)
        for ax, arm in zip(axes[2:4], ("M1", "M2")):
            point = original[arm][i]
            heat = predictions[arm]["heatmaps"][i].astype(float)
            pixels = np.ma.masked_where(heat < .10, heat)
            ax.imshow(pixels, cmap="magma", vmin=0, vmax=1, alpha=.6, interpolation="nearest")
            r, c = point["row_col"]
            ax.scatter(c, r, color="cyan", marker="+" if point["accept"] else "x", s=26)
            state = "accept" if point["accept"] else "abstain"
            error = point["supported_error_2d_mm"]
            ax.set_title(f"{arm} · {state} · {point['confidence']:.2f}\n"
                         + (f"2D error {error:.1f} mm" if error is not None else "candidate"), fontsize=8)
        segment = predictions["M2"]["segmentation"][i]
        for semantic, color in enumerate(("#35c4ee", "#dd7cff", "#97afbc"), 1):
            rr, cc = np.nonzero(segment == semantic)
            axes[4].scatter(cc, rr, c=color, s=2, alpha=.65)
        axes[4].set_title("M2 segmented interfaces", fontsize=8)
        for ax, key in zip(axes[5:], ("shuffle", "blank")):
            if key == "blank":
                ax.images[0].set_data(np.zeros_like(raw[i]))
            else:
                pairing = read_json(folder / "perturbation.json")["mapping"]
                ax.images[0].set_data(raw[pairing[i]])
            r, c = perturb[key]["rc"][i]
            ax.scatter(c, r, color="#fe9a53", marker="+", s=24)
            ax.set_title(f"{selected} {key}\nconfidence {perturb[key]['score'][i]:.2f}", fontsize=8)
    fig.savefig(out / f"{folder.name}_frame_examples.png", dpi=170)
    plt.close(fig)


def geometry(folder, out, reference):
    with np.load(reference, allow_pickle=False) as arrays:
        core = arrays["annotation_core"]
        uncertain = arrays["annotation_uncertainty_region"]
    center = np.mean(core, axis=0)
    fig = plt.figure(figsize=(13.5, 4.1), layout="constrained")
    for j, arm in enumerate(ARMS, 1):
        ax = fig.add_subplot(1, 4, j, projection="3d")
        ax.scatter(*uncertain[::3].T, s=1, c="#aeb0b2", alpha=.25, label="offline uncertainty")
        ax.scatter(*core[::6].T, s=3, c="#4ba68d", alpha=.75, label="offline core")
        rows = read_json(folder / f"{arm}_original.json")["frames"]
        relevant = [r for r in rows if r["accept"] and r["visibility"] in CATEGORIES[2:4]]
        if relevant:
            points = np.asarray([r["position_ras_mm"] for r in relevant])
            ax.scatter(*points.T, c=COLORS[arm], marker="x", s=17, label="accepted positives")
            spread = max(10, float(np.max(np.abs(points - center))) * 1.05)
        else:
            spread = 10
        ax.set(xlim=(center[0]-spread, center[0]+spread), ylim=(center[1]-spread, center[1]+spread),
               zlim=(center[2]-spread, center[2]+spread), xlabel="R mm", ylabel="A mm", zlabel="S mm",
               title=f"{arm} · {len(relevant)} accepted positives")
        ax.tick_params(labelsize=6)
    fig.suptitle("Projected accepted regions and the evaluator-only cortical reference")
    fig.savefig(out / f"{folder.name}_projection.png", dpi=195)
    plt.close(fig)


def grouped_uncertainty(folder, out, selected):
    rows = read_json(folder / f"{selected}_original.json")["frames"]
    poses = pose_arrays(rows)
    graph = near(poses, poses, 5., 10.)
    group_count, labels = connected_components(csr_matrix(graph), directed=False)
    category = read_arrays(folder / "review_data.npz")["kind"]
    blocks = [np.flatnonzero((labels == k) & (category <= 3)) for k in range(group_count)]
    blocks = [block for block in blocks if len(block)]
    report = {"method": "paired bootstrap over connected 5 mm / 10 degree achieved-pose groups",
              "nonempty_groups": len(blocks), "same_anatomy_and_sweep": True}
    if len(blocks) >= 8:
        scores = {arm: read_arrays(folder / f"{arm}_original.npz")["score"] for arm in ARMS}
        rng = np.random.default_rng(395202)
        gaps = {key: [] for key in ("B0", "B1")}
        for draws in rng.integers(len(blocks), size=(500, len(blocks))):
            selected_rows = np.concatenate([blocks[i] for i in draws])
            target = np.isin(category[selected_rows], [2, 3])
            if not target.any() or target.all():
                continue
            ap = average_precision(scores[selected][selected_rows], target)
            for arm in gaps:
                gaps[arm].append(ap - average_precision(scores[arm][selected_rows], target))
        report.update({arm: {"ap_difference_95_interval": np.quantile(values, [.025,.975]).tolist(),
                             "resamples": len(values)} for arm, values in gaps.items() if values})
    write_json(out / f"{folder.name}_grouped_uncertainty.json", report)


def run(opts):
    opts.output.mkdir(parents=True, exist_ok=False)
    summary = read_json(opts.evaluation / "results.json")
    chosen = read_json(opts.models / "frozen.json")["selected_image_model"]
    training(opts.models, opts.output)
    for name in summary["cohorts"]:
        folder = opts.evaluation / name
        operating_curves(folder, opts.output, chosen)
        examples(folder, opts.output, chosen)
        geometry(folder, opts.output, opts.reference)
        grouped_uncertainty(folder, opts.output, chosen)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("models", "evaluation", "reference", "output"):
        cli.add_argument(f"--{name}", type=Path, required=True)
    run(cli.parse_args())
