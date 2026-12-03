"""Create review figures and verify videos against the physical capture records."""

import argparse
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial.distance import pdist

from workflows.mbb_direct_sonographic.prepare import read_json, write_json
from workflows.mbb_direct_target_learning.label_pilot import POSITIVE
from .acquisition_recovery import previous_attempts
from .expansion_plan import DEVELOPMENT, VALIDATION
from .zero_shot_review import CYAN, GREEN, ORANGE, anatomy, array, bmode, fov_depth, video


def examples(case, rows, out):
    groups = defaultdict(list)
    for row in rows:
        groups[row["visibility"]].append(row)
        if row["difficult_supervised_negative"]:
            groups["DIFFICULT_NEGATIVE"].append(row)
    representative = [group[len(group) // 2] for key, group in groups.items() if key != "DIFFICULT_NEGATIVE"]
    representative += groups["DIFFICULT_NEGATIVE"][:2]
    if representative:
        fig, axes = plt.subplots(len(representative), 2, squeeze=False,
                                 figsize=(7.5, 3.1 * len(representative)), layout="constrained")
        for pair, row in zip(axes, representative, strict=True):
            image = np.load(row["public_bmode_path"], allow_pickle=False)
            for ax in pair:
                bmode(ax, image)
            pair[0].set_title(f"{row['seed']} · frame {row['frame_sequence']}\n{row['visibility']}", fontsize=8)
            for name, color in (("target_geometry_mask", CYAN), ("first_visible_L4_mask", ORANGE),
                                ("target_visibility_mask", GREEN)):
                y, x = np.where(array(row["label_archive"], name)[row["label_archive_index"]])
                pair[1].scatter(x, y, s=3.5, color=color)
            pair[1].set_title("Offline CT projection (cyan) · L4 interface (orange)\nQualified target echo (green)", fontsize=8)
        fig.savefig(out / f"{case}-examples.png", dpi=145)
        plt.close(fig)

    positives = [r for r in rows if r["visibility"] in POSITIVE]
    for page in range(0, len(positives), 48):
        chosen = positives[page:page + 48]
        cols = min(8, len(chosen))
        fig, axs = plt.subplots(int(np.ceil(len(chosen) / cols)), cols, squeeze=False,
                                figsize=(max(5.3, 2.1 * cols), max(3.1, 2.45 * np.ceil(len(chosen) / cols))),
                                layout="constrained")
        for ax, row in zip(axs.flat, chosen):
            bmode(ax, np.load(row["public_bmode_path"], allow_pickle=False))
            y, x = np.where(array(row["label_archive"], "target_visibility_mask")[row["label_archive_index"]])
            ax.scatter(x, y, s=5, color=GREEN)
            ax.set_title(f"{row['seed'] % 1000}:{row['frame_sequence']} · "
                         + ("direct" if row["visibility"] == "TARGET_VISIBLE" else "partial"), fontsize=8)
        for ax in list(axs.flat)[len(chosen):]:
            ax.set_axis_off()
        fig.suptitle(f"{case} · supported target echoes · {page + 1}–{page + len(chosen)} of {len(positives)}", fontsize=12)
        fig.savefig(out / f"{case}-positive-{page // 48 + 1}.png", dpi=145)
        plt.close(fig)


def trajectory(case, motions, out):
    fig, axes = plt.subplots(1, 2, figsize=(11, 5), layout="constrained")
    colors = {"valid_frame": "#2a8e76", "invalid_frame": "#777777",
              "tracking_timeout": "#e68a12", "safety_stop": "#bb3434",
              "attempt_without_recorded_outcome": "#aa5db9"}
    episodes = defaultdict(list)
    for r in motions:
        if r["achieved"] is not None:
            episodes[r["episode"]].append(r["achieved"][:2])
    for i, points in enumerate(episodes.values()):
        axes[0].plot(*(1.5 * np.asarray(points)).T, color=".7", lw=.7,
                     label="achieved waypoint order" if i == 0 else None)
    for rank, r in enumerate(motions):
        color = colors.get(r["status"], "#879294")
        target = np.asarray(r["command"])
        axes[0].scatter(*(target[:2] * 1.5), marker="x", s=13, color=color, alpha=.5)
        axes[1].scatter(rank, np.rad2deg(target[2]), marker="x", s=13, color=color)
        if r["achieved"] is not None:
            actual = np.asarray(r["achieved"])
            axes[0].plot(*(1.5 * np.array([target[:2], actual[:2]])).T, color=color, alpha=.6)
            axes[0].scatter(*(actual[:2] * 1.5), color=color, s=8)
            axes[1].plot([rank, rank], np.rad2deg([target[2], actual[2]]), color=color)
            axes[1].scatter(rank, np.rad2deg(actual[2]), color=color, s=8)
    for state, color in colors.items():
        axes[0].scatter([], [], s=12, color=color, label=state.replace("_", " "))
    axes[0].set(xlabel="Reduced x (mm)", ylabel="Reduced z (mm)", aspect="equal")
    axes[1].set(xlabel="Acquisition attempt", ylabel="Yaw (degrees)")
    axes[0].legend(fontsize=7)
    fig.suptitle(f"{case} · commanded (×) and achieved (•) waypoints")
    fig.savefig(out / f"{case}-motion.png", dpi=145)
    plt.close(fig)


def render(args):
    args.output.mkdir(parents=True, exist_ok=True)
    results = {}
    for case in DEVELOPMENT + VALIDATION:
        primary = args.study / ("development" if case in DEVELOPMENT else "validation") / case
        if not (primary / "plan.json").is_file():
            continue
        continuation = args.study / "continuation" / case
        roots = [r for r in (primary, continuation) if (r / "labeled_frames.json").is_file()]
        frames, seen, motions = [], set(), []
        lower, upper = np.asarray(read_json(primary / "protocol.json")["workspace"])
        for root in roots:
            for row in read_json(root / "labeled_frames.json"):
                if row["frame_sha256"] not in seen:
                    frames.append(row)
                    seen.add(row["frame_sha256"])
            attempts, _ = previous_attempts(root, lower, upper)
            motions.extend(attempts)
        with np.load(primary / "reference.npz", allow_pickle=False) as ref:
            core, envelope = ref["annotation_core"], ref["annotation_uncertainty_region"]
        survey = read_json((continuation if (continuation / "survey.json").is_file() else primary) / "survey.json")
        anatomy(case, args.packages / case, core, envelope, survey, frames, args.output, model=False)
        if motions:
            trajectory(case, motions, args.output)
        examples(case, frames, args.output)
        supported_depth = []
        for row in frames:
            if row["visibility"] in POSITIVE:
                mask = array(row["label_archive"], "target_visibility_mask")[row["label_archive_index"]]
                supported_depth.append(float(.5 * np.median(np.nonzero(mask)[0])))
        package = read_json(args.packages / case / "manifest.json")
        centers = package["bone_centers_ras_mm"]
        points = np.asarray([centers[level][1:] for level in ("L5", "L4", "L3") if level in centers])
        angle = None
        if len(points) == 3:
            a, b = np.diff(points, axis=0)
            angle = float(np.rad2deg(np.arccos(np.clip(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)), -1, 1))))
        results[case] = {"depth_geometry": fov_depth(core, survey), "supported_frame_target_depth_mm": supported_depth,
                         "core_extent_mm": float(pdist(core).max()) if len(core) > 1 else 0.,
                         "provisional_core_points": len(core), "uncertainty_region_points": len(envelope),
                         "adjacent_L3_L4_L5_sagittal_CT_center_angle_deg": angle,
                         "actual_video": video(case, frames, args.output, model=False)}
    write_json(args.output / "visual_receipt.json", results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("study", "packages", "output"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    render(parser.parse_args())
