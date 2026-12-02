"""Render achieved motion, frozen M1 errors, and acquired depth evidence."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
import yaml

from two_stage_navigation.sonoanatomy_labels import first_bone_surface
from two_stage_navigation.ultrasound_plane_geometry import sample_label_image
from workflows.mbb_direct_sonographic.prepare import read_json, write_json
from workflows.mbb_direct_target_learning.label_pilot import POSITIVE
from workflows.mbb_target_guided.survey import CONVERSION
from .acquisition_recovery import previous_attempts
from .zero_shot_review import CYAN, GREEN, ORANGE, PURPLE, array, bmode, figures_for_examples, get_frame, video


def motion(case, previous, study, out):
    low, high = np.asarray(read_json(previous / case / "protocol.json")["workspace"])
    historical, _ = previous_attempts(previous / case, low, high)
    stem = "s0058-depth" if case == "s0058" else case
    fresh, _ = previous_attempts(study / stem, low, high)
    write_json(out / f"{case}-motion.json", {"original": historical, "new": fresh})
    fig, axes = plt.subplots(2, 2, figsize=(12, 9), layout="constrained")
    for cohort, items, (xy, yaw) in zip(("Previous", "Continuation"), (historical, fresh), axes, strict=True):
        xy.add_patch(plt.Rectangle(low[:2] * 1.5, *((high-low)[:2] * 1.5), fill=False, color=".5"))
        episodes = {}
        for row in items:
            if row["status"] == "valid_frame":
                episodes.setdefault(row["episode"], []).append(row["achieved"][:2])
        for index, positions in enumerate(episodes.values()):
            xy.plot(*(1.5 * np.asarray(positions)).T, color=".55", alpha=.32, lw=.65,
                    label="recorded waypoint order" if index == 0 else None)
        for status, label, color in (("valid_frame", "valid", GREEN), ("tracking_timeout", "timeout", ORANGE),
                                     ("safety_stop", "guard", "#ba3434"), ("invalid_frame", "invalid frame", ".5")):
            points = [(i, r) for i, r in enumerate(items) if r["status"] == status]
            if not points:
                continue
            plan = np.asarray([r["command"] for _, r in points])
            xy.scatter(*(1.5 * plan[:, :2]).T, edgecolors=color, facecolors="none", s=24, label=label)
            yaw.scatter([i for i, _ in points], np.rad2deg(plan[:, 2]), facecolors="none", edgecolors=color, s=18)
            for i, row in points:
                if row["achieved"] is None:
                    continue
                target, actual = np.asarray(row["command"]), np.asarray(row["achieved"])
                xy.plot(*(1.5 * np.vstack([target[:2], actual[:2]])).T, color=color, alpha=.5)
                xy.scatter(*(1.5 * actual[:2]), color=color, s=7)
                yaw.plot([i, i], np.rad2deg([target[2], actual[2]]), color=color)
                yaw.scatter(i, np.rad2deg(actual[2]), color=color, s=6)
        xy.set(title=f"{cohort} | requested and achieved", xlabel="Reduced x (mm)", ylabel="Reduced z (mm)",
               aspect="equal")
        yaw.set(title=f"{cohort} | commanded and achieved yaw", xlabel="Attempt index within cohort", ylabel="Yaw (degrees)")
        if items:
            xy.legend(fontsize=8)
    fig.suptitle(f"{case} | open circle: command, filled point: achieved where recorded")
    fig.savefig(out / f"{case}-motion.png", dpi=165)
    plt.close(fig)


def l4_errors(rows, audit, package, out):
    diagnoses = {(d["session_id"], d["frame_sequence"]) for d in audit if d["wrong_level_near_L4"]}
    history = [r for r in rows if r["seed"] == 2026123312 and r["frame_sequence"] == 4]
    new = [r for r in rows if r["cohort_role"].startswith("new") and
           (r["dataset_session_id"], r["frame_sequence"]) in diagnoses]
    positive = sorted((r for r in new if r["visibility"] in POSITIVE),
                      key=lambda r: -r["distance_3d_core_mm"])[:1]
    negative = sorted((r for r in new if r["visibility"] not in POSITIVE),
                      key=lambda r: -r["confidence"])[:1]
    chosen = [*history, *positive, *negative]
    if not chosen:
        return
    vol = np.asarray(nib.load(package / "combined_label_map.nii.gz").dataobj)
    bone = [int(k) for k, v in yaml.safe_load(CONVERSION.read_text()).items() if v == 13]
    fig, axes = plt.subplots(len(chosen), 3, squeeze=False, figsize=(9, 3.4*len(chosen)), layout="constrained")
    for row, (raw_ax, model_ax, offline_ax) in zip(chosen, axes, strict=True):
        image, heat, visible, projection = get_frame(row)
        for ax in raw_ax, model_ax, offline_ax:
            bmode(ax, image)
        with np.load(row["native_frame_path"], allow_pickle=False) as file:
            raw = sample_label_image(volume=vol, coordinates_index=file["human_img_coords"], width=150, depth=200)
        first = first_bone_surface(raw, bone)
        for mask, color in ((first & (raw == 28), ORANGE), (first & (raw == 27), PURPLE),
                            (projection, CYAN), (visible, GREEN)):
            r, c = np.where(mask)
            offline_ax.scatter(c, r, c=color, s=6)
        model_ax.imshow(np.ma.masked_less(heat, .15), cmap="magma", vmin=0, vmax=1, alpha=.68)
        model_ax.scatter(row["row_col"][1], row["row_col"][0], c=PURPLE, marker="+")
        raw_ax.set_title(f"{row['dataset_session_id']} / {row['frame_sequence']}\n{row['visibility']}", fontsize=8)
        model_ax.set_title(f"M1 {row['confidence']:.3f}\n{row['distance_3d_core_mm']:.2f} mm to L5 core", fontsize=8)
        offline_ax.set_title("Offline first interfaces and target\nL4 orange · L5 violet · target echo green", fontsize=8)
    fig.savefig(out / "s1365-L4-confusion.png", dpi=165)
    plt.close(fig)


def depth_figures(geometry, rows, out):
    fig, ax = plt.subplots(figsize=(8, 3), layout="constrained")
    ax.axvspan(0, 99.75, color=CYAN, alpha=.22, label="standard usable depth")
    ax.axvspan(99.75, 139.75, color=ORANGE, alpha=.20, label="extra native depth")
    depth = geometry["baseline_nominal_depth_mm"]
    ax.plot([depth["minimum_depth_mm"], depth["maximum_depth_mm"]], [1, 1], "o-", color="#5b2c76")
    ax.scatter(depth["median_depth_mm"], 1, color="#5b2c76")
    ax.set(xlabel="Distance from the first sampled row (mm)", yticks=[1], yticklabels=["nominal in-plane core"],
           xlim=(0, 145), title=f"s0058 | range across {depth['depth_samples']:,} nominal core samples")
    ax.legend(loc="lower left")
    fig.savefig(out / "s0058-depth-envelope.png", dpi=165)
    plt.close(fig)
    if not rows:
        return
    selected = {}
    for row in sorted(rows, key=lambda r: -r["image_supported_core_columns"]):
        selected.setdefault(row["visibility"], row)
    fig, axes = plt.subplots(len(selected), 2, squeeze=False, figsize=(7, 3.9*len(selected)), layout="constrained")
    for row, (raw, offline) in zip(selected.values(), axes, strict=True):
        image = np.load(row["public_bmode_path"], allow_pickle=False)
        for ax in (raw, offline):
            bmode(ax, image)
            ax.axhline(199.5, lw=.7, color="white", ls="--")
        for key, color in (("proximal_occluder_mask", ORANGE), ("target_geometry_mask", CYAN),
                           ("target_visibility_mask", GREEN)):
            rr, cc = np.where(array(row["label_archive"], key)[row["label_archive_index"]])
            offline.scatter(cc, rr, color=color, s=7)
        raw.set_title(f"{row['dataset_session_id']} / {row['frame_sequence']}", fontsize=8)
        offline.set_title(row["visibility"], fontsize=8)
    fig.suptitle("Native 140 mm B-mode · dashed: standard FOV edge\n"
                 "orange: proximal bone · cyan: core · green: qualifying echo", fontsize=11)
    fig.savefig(out / "s0058-alternative-depth.png", dpi=155)
    plt.close(fig)


def side_by_side(cohorts, depth, out):
    fig, axes = plt.subplots(1, 4, figsize=(12, 4), layout="constrained")
    entries = [(case, rows) for case, rows in cohorts.items()] + [("s0058 · 140 mm", depth)]
    for (title, rows), ax in zip(entries, axes, strict=True):
        if rows:
            selected = max(rows, key=lambda r: (r["visibility"] in POSITIVE,
                                                r["image_supported_core_columns"], r["geometric_core_columns"]))
            bmode(ax, np.load(selected["public_bmode_path"], allow_pickle=False))
            title += f"\n{selected['visibility']}"
        else:
            ax.axis("off")
            title += "\nNo valid captures"
        ax.set_title(title, fontsize=8)
    fig.suptitle("Simulator acquisitions | equal 10 mm scale bars")
    fig.savefig(out / "acquisition-comparison.png", dpi=170)
    plt.close(fig)


def main(args):
    results = args.study / "results"
    out = results / "figures"
    out.mkdir(exist_ok=True)
    report = read_json(results / "recovery_results.json")
    cohorts, verification = {}, {}
    for case in ("s1082", "s1365", "s0058"):
        rows = read_json(results / case / "scored_frames.json")
        fresh = [r for r in rows if r["cohort_role"].startswith("new")]
        cohorts[case] = fresh or rows
        motion(case, args.previous, args.study, out)
        figures_for_examples(case, fresh or rows, out)
        verification[case] = video(case, fresh, out)
        if case == "s1365":
            l4_errors(rows, report["cases"][case]["detected_first_interface_audit"], args.packages / case, out)
    depth_folder = args.study / "s0058-depth"
    rows = []
    if (depth_folder / "depth_geometry.json").is_file():
        if (depth_folder / "depth_dataset.json").is_file():
            rows = read_json(depth_folder / "depth_dataset.json")["frames"]
        depth_figures(read_json(depth_folder / "depth_geometry.json"), rows, out)
        verification["s0058-depth"] = video("s0058-depth", rows, out, model=False)
    side_by_side(cohorts, rows, out)
    write_json(results / "visual_verification.json", verification)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("previous", "study", "packages"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    main(parser.parse_args())
