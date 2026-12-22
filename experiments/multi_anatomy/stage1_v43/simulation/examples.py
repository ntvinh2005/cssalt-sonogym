"""Summarize held pre-context CNN effects and render illustrative simulation cases."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

from experiments.multi_anatomy.stage1_v39.structure.archives import arrays, verified
from experiments.multi_anatomy.stage1_v42.lineage.reconstruct import write

from .score import NO_SURFACE, Bank, arm_path, paired, surface_target


def f1(counts, mode):
    p = counts[f"{mode}_accepted_within_1mm"] / max(1, counts[f"{mode}_qualified_accepted"])
    r = counts[f"{mode}_references_within_1mm"] / max(1, counts["references"])
    return 2 * p * r / max(1e-12, p + r)


def feedback(path):
    records = json.loads(path.read_text())
    groups = defaultdict(dict)
    for row in records:
        if row["arm"] in ("F", "G"):
            groups[(row["case"], row["fold"])][row["seed"], row["arm"]] = row["counts"]
    outcomes = {}
    for mode in ("legacy", "context"):
        case_values = []
        matches = 0
        for group in groups.values():
            pair_values = []
            for seed, arm in group:
                if arm != "F" or (seed, "G") not in group:
                    continue
                a, b = group[seed, arm], group[seed, "G"]
                for key in ("references", "positive_frames", "known_none_rays"):
                    if a[key] != b[key]:
                        raise ValueError("F/G receiver frame and label scope differ")
                pair_values.append([f1(a, mode), f1(b, mode)])
            if pair_values:
                case_values.append(np.mean(pair_values, axis=0))
                matches += len(pair_values)
        if case_values:
            a, b = np.asarray(case_values).T
            outcomes[mode] = dict(F_macro=float(a.mean()), G_macro=float(b.mean()),
                                  anatomy_seed_pairs=matches, **paired(a - b))
    return outcomes


def choose_example(prediction, target, success):
    """A local within-ray illustration of a measured gain or loss at 1 mm."""
    legacy = prediction[..., 0].astype(np.int16)
    context = prediction[..., 1].astype(np.int16)
    rank = prediction[..., 2]
    known = (target >= 0) & (target < 200)
    legacy_hit = known & (legacy != NO_SURFACE) & (abs(legacy - target) <= 2)
    context_hit = known & (context != NO_SURFACE) & (abs(context - target) <= 2)
    if success:
        matched = context_hit & ~legacy_hit & (rank > 1)
    else:
        matched = legacy_hit & ~context_hit
    choices = np.argwhere(matched)
    return tuple(map(int, choices[0])) if len(choices) else None


def examples(args):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    bank = Bank(args.historical, args.folds, args.data)
    picked = {}
    for fold in sorted(bank.folds):
        for case in bank.roster(fold, "test"):
            path = arm_path(args.predictions, 43043, fold, "F") / "actors" / f"{case}.npz"
            if not path.is_file() or not path.with_suffix(".json").is_file():
                continue
            meta = json.loads(path.with_suffix(".json").read_text())
            verified(path, meta["actor_sha256"])
            actor = arrays(path)
            target = surface_target(bank, case, actor)
            surface = actor["surface"]
            for kind in (True, False):
                if kind not in picked:
                    selected = choose_example(surface, target, kind)
                    if selected is not None:
                        frame, col = selected
                        picked[kind] = (bank.actor(case, frame)["image"][0], target[frame], surface[frame], col)
            if len(picked) == 2:
                break
        if len(picked) == 2:
            break

    if not picked:
        return {"illustrated": []}
    fig, axes = plt.subplots(1, len(picked), figsize=(3.9 * len(picked), 4.6), squeeze=False)
    details = {}
    for axis, kind in zip(axes.ravel(), sorted(picked, reverse=True), strict=True):
        image, truth, rays, col = picked[kind]
        label = "Lower-ranked return recovered" if kind else "Previously correct return lost"
        axis.imshow(image, cmap="gray", origin="upper", extent=(-37.5, 37.5, 100, 0))
        reference = np.flatnonzero((truth >= 0) & (truth < 200))
        axis.scatter((reference - 75) * .5, truth[reference] * .5, s=5, color="#67e8a8",
                     linewidths=0, alpha=.7, label="Qualified surface")
        z = (col - 75) * .5
        style = [("o", "#f2a94f", "Wide top-1"), ("x", "#88c9ff", "Context output")]
        for j, (marker, color, name) in enumerate(style):
            if rays[col, j] != NO_SURFACE:
                axis.scatter(z, rays[col, j] * .5, s=55, marker=marker, color=color, label=name)
        axis.axvline(z, linewidth=.8, color="white", alpha=.6)
        axis.set_title(label, loc="left", fontsize=10)
        axis.set_xlabel("Lateral position (mm)")
        axis.set_ylabel("Depth (mm)")
        axis.legend(loc="upper right", fontsize=7, frameon=True)
        details[label] = dict(reference_depth_mm=float(truth[col] * .5),
                              wide_depth_mm=float(rays[col, 0] * .5) if rays[col, 0] != NO_SURFACE else None,
                              context_depth_mm=float(rays[col, 1] * .5) if rays[col, 1] != NO_SURFACE else None,
                              context_rank=int(rays[col, 2]) if rays[col, 2] != NO_SURFACE else None)
    fig.tight_layout()
    fig.savefig(args.output / "illustrative_held_sim.png", dpi=180)
    plt.close(fig)
    return {"illustrated": details, "scope": "F first seed, first observed eligible illustration of each kind"}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("report", "output"):
        p.add_argument(f"--{name}", type=Path, required=True)
    for name in ("historical", "folds", "data", "predictions"):
        p.add_argument(f"--{name}", type=Path)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    result = feedback(args.report / "surface_private.json")
    write(args.output / "cnn_feedback.json", result)
    if any(getattr(args, name) is not None for name in ("historical", "folds", "data", "predictions")):
        if any(getattr(args, name) is None for name in ("historical", "folds", "data", "predictions")):
            p.error("illustrations require historical observations, folds, data and sealed predictions")
        write(args.output / "illustrated_examples.json", examples(args))


if __name__ == "__main__":
    main()
