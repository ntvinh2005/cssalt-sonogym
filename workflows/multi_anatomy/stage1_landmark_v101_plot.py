"""Plot sealed V10.1 anatomy-level scores and supervision growth."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from .stage1_landmark_v6_data import sealed
from .stage1_landmark_v8_evaluation import PARTS

COLORS = ("#61788c", "#2d7375", "#987141", "#5681ac", "#8f5487", "#ad573f")


def score_plots(out, results):
    arms = results[0][1]["arms"]
    panels = len(results)
    figure, axes = plt.subplots(panels, 2, figsize=(13, 4.4 * panels), layout="constrained", squeeze=False)
    for row, ((cohort, payload), (point, aggregate)) in enumerate(zip(results, axes)):
        by_anatomy = payload["metrics"]["per_anatomy"]
        point.set_title(f"{cohort} strict recovery by anatomy")
        x = np.arange(len(by_anatomy))
        offset = np.linspace(-.24, .24, len(arms))
        for j, (arm, color) in enumerate(zip(arms, COLORS)):
            proportions = []
            for a in by_anatomy.values():
                counts = a["scores"][arm]
                n = sum(p["reference"] for p in counts.values())
                proportions.append(sum(p["matched_50"] for p in counts.values()) / n if n else np.nan)
            point.scatter(x + offset[j], proportions, color=color, label=arm, s=19, alpha=.85)
        point.set_xticks(x, list(by_anatomy), rotation=45, ha="right")
        point.set_ylabel("Strict recovery")
        point.set_ylim(0, 1.06)
        if row == 0:
            point.legend(ncol=min(len(arms), 6), fontsize=8, loc="lower left")
        aggregate.set_title(f"{cohort} anatomy-macro and 95% bootstrap intervals")
        aggregate.set_xticks(np.arange(len(arms)), arms)
        for motion, measure, marker, label in ((-.1, "strict", "o", "85% purity / 50% coverage"),
                                               (.1, "coverage_75", "s", "85% purity / 75% coverage")):
            for i, arm in enumerate(arms):
                score = payload["metrics"]["summary"]["overall"][arm][measure]
                if score["macro"] is None:
                    continue
                x_value = i + motion
                low, high = score["macro_interval_95"]
                aggregate.vlines(x_value, low, high, color=COLORS[i], alpha=.72)
                aggregate.scatter(x_value, score["macro"], color=COLORS[i], marker=marker, s=27)
            aggregate.scatter([], [], marker=marker, color="#4d5363", label=label)
        aggregate.legend(fontsize=8, loc="lower left")
        aggregate.set_ylim(0, 1.06)
        for ax in (point, aggregate):
            ax.set_axisbelow(True)
            ax.grid(alpha=.2, axis="y")
    figure.savefig(out / "anatomy_recovery.png", dpi=175)
    plt.close(figure)


def training_plots(out, training, supervision):
    figure, axes = plt.subplots(1, 3, figsize=(13, 4.3), layout="constrained")
    arms = sorted(training["experiments"], key=lambda item: int(item[1:]))
    subsets = sorted(supervision, key=lambda item: int(item[1:]))
    for color, arm in zip(COLORS[3:], arms):
        group = training["experiments"][arm]
        for seed, row in group["seeds"].items():
            primary = int(seed) == training["principal_seed"]
            axes[0].plot(row["loss"], color=color, alpha=1 if primary else .25,
                         linewidth=1.3, label=arm if primary else None)
    axes[0].set(xlabel="L-BFGS-B iteration", ylabel="Balanced penalized objective", title="Affinity training")
    axes[0].legend(fontsize=8)
    for color, part in zip(COLORS, PARTS):
        for axis, key in ((axes[1], "hard_positive_identities"), (axes[2], "independent_local_full_boundaries")):
            counts = [supervision[name]["by_part"][part]["counts"][key] for name in subsets]
            axis.plot(subsets, counts, "o-", color=color, label=part)
            axis.legend(fontsize=8)
    axes[1].set(title="Identities supplying hard positives", ylabel="Distinct anatomical identities")
    axes[2].set(title="Local complete-reference contacts", ylabel="Distinct identity pairs")
    for axis in axes:
        axis.grid(alpha=.2)
    figure.savefig(out / "learning_and_supervision.png", dpi=175)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("benchmark", type=Path)
    args = parser.parse_args()
    root = args.benchmark
    training_plots(root, sealed(root / "training.json"), sealed(root / "hard_supervision.json"))
    scores = [("New calibration", sealed(root / "calibration.json"))]
    held = root / "evaluation.json"
    if held.is_file():
        scores.append(("New held-out", sealed(held)))
    score_plots(root, scores)


if __name__ == "__main__":
    main()
