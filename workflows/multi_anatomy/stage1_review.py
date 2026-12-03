"""Render actual sweep replays and evaluator-marked Phase 1 comparisons."""

import argparse
from collections import defaultdict
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np

from run_stage1_confirmation import read_json, validate_seal, write_json
from .stage1_actor import FULL
from .stage1_handoff import query_robot_base
from .stage1_labels import ACOUSTIC
from two_stage_navigation.sonoanatomy_labels import first_bone_surface
import yaml


def collect(model_root):
    records = read_json(model_root / "session_evaluation.json")
    registry = read_json(model_root / "dataset_registry.json")
    frames = defaultdict(list)
    for row in registry:
        if row["patient"] != "s0010":
            frames[row["session"]].append(row)
    return records, frames


def choices(records):
    cases = defaultdict(list)
    for item in records:
        if item["arm"] == "P1-Frozen":
            cases[item["patient"]].append(item)
    requested = ["s1082", "s1365", "s0058", "s0629", "s1371"]
    return [sorted(cases[patient], key=lambda s: (not s["motion_complete"], s["session"]))[0]
            for patient in requested if patient in cases]


def replay(path, rows, images):
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 15.0, (448, 480))
    if not writer.isOpened():
        raise RuntimeError("OpenCV could not open the Phase 1 replay")
    for row, image in zip(rows, images):
        limits = np.quantile(image, [.01, .995])
        intensity = np.clip((image - limits[0]) / max(limits[1] - limits[0], 1e-8) * 255.0, 0, 255)
        panel = cv2.cvtColor(cv2.resize(intensity.astype(np.uint8), (300, 400)), cv2.COLOR_GRAY2BGR)
        frame = np.zeros((480, 448, 3), dtype=np.uint8)
        frame[4:404, 74:374] = panel
        text = [
            f"{row['patient']} {row['session']} - assisted simulation capture",
            f"Frame {row['frame']:03d} | {row['phase']} | Home z {row['relative_position_home_mm'][1]:.2f} mm",
            "Acquired B-mode replay at 15 fps",
        ]
        for i, line in enumerate(text):
            cv2.putText(frame, line, (9, 422 + 19 * i), cv2.FONT_HERSHEY_SIMPLEX, .43, (225, 225, 225), 1, cv2.LINE_AA)
        writer.write(frame)
    writer.release()
    reader = cv2.VideoCapture(str(path))
    count = 0
    while reader.read()[0]:
        count += 1
    reader.release()
    if count != len(rows):
        raise ValueError(f"verified MP4 frame count mismatch: {path}")
    return {"decoded_frames": count, "replay_fps": 15.0}


def plot_sweeps(dst, root, chosen, frames):
    fig, axes = plt.subplots(len(chosen), 2, figsize=(14, 3.0 * len(chosen)), squeeze=False)
    receipt = {}
    for k, item in enumerate(chosen):
        name, case = item["session"], item["patient"]
        rows = frames[name]
        with np.load(rows[0]["ultrasound_archive"], allow_pickle=False) as data:
            images = data["ultrasound"]
        landmarks = item["lower"]["landmarks"]
        reference = {r["level"]: r["reference_mm_evaluator_only"] for r in landmarks}
        z = np.array([r["relative_position_home_mm"][1] for r in rows])
        positions = np.linspace(3, len(rows) - 1, 5, dtype=int)
        panel = np.concatenate(images[positions], axis=1)
        axes[k, 0].imshow(panel, cmap="gray", vmin=np.quantile(panel, .01), vmax=np.quantile(panel, .995))
        axes[k, 0].set_xticks(np.arange(5) * 150 + 75, [f"{z[i]:.0f} mm" for i in positions])
        axes[k, 0].set_yticks([])
        axes[k, 0].set_title(f"{case} {name} | {len(rows)} actual frames | " +
                             ("complete" if item["motion_complete"] else "motion stopped"))
        path = root / "predictions/P1-Frozen" / f"{name}.json"
        validate_seal(path)
        data = read_json(path)
        scores = np.asarray(data["result"]["frame_scores"])
        colors = plt.get_cmap("tab10")
        for i, level in enumerate(FULL):
            axes[k, 1].scatter(z, scores[:, i], label=level, s=4, alpha=.5, color=colors(i))
        for level, value in reference.items():
            if value is not None:
                axes[k, 1].axvline(value, ls="--", lw=1, color=colors(FULL.index(level)))
        axes[k, 1].axhline(.3, color="k", ls=":", lw=.8)
        axes[k, 1].set(ylabel="Frozen per-frame evidence", xlabel="Executed longitudinal mm",
                       ylim=(-.02, 1), title="Dashed vertical lines: evaluator reference")
        if k == 0:
            axes[k, 1].legend(ncol=4, loc="upper left", fontsize=7)
        if case in {"s1365", "s0629"} or (k == 0 and len(chosen) == 1):
            clip = dst / f"{name}_acquired_bmode.mp4"
            receipt[clip.name] = replay(clip, rows, images)
    fig.tight_layout()
    fig.savefig(dst / "longitudinal_bmode_and_evidence.png", dpi=190)
    plt.close(fig)
    return receipt


def plot_comparison(dst, records):
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), squeeze=False)
    fig2, plot = plt.subplots(figsize=(12, 5))
    patients = sorted({item["patient"] for item in records})
    cohorts = ("P1-Frozen", "P1-Multi")
    for idx, arm in enumerate(cohorts):
        group = [r for r in records if r["partition"] == "validation" and r["arm"] == arm]
        ax = axes[0, idx]
        ax.set_title(arm + " | validation")
        if group:
            counts = np.sum([r["patch_confusion_rows_actual"] for r in group], axis=0)
            ax.imshow(np.log1p(counts), cmap="Blues")
            for y, x in np.ndindex(counts.shape):
                ax.text(x, y, str(counts[y, x]), ha="center", va="center", fontsize=7,
                        color="white" if counts[y, x] > np.max(counts) / 3 else "black")
            ax.set_xticks(range(8), [*FULL, "abstain"], rotation=45)
            ax.set_yticks(range(7), FULL)
            ax.set_xlabel("Predicted patch class")
            ax.set_ylabel("Offline echo-supported patch class")
        else:
            ax.text(.5, .5, "No validation data for this arm", ha="center")
        for j, case in enumerate(patients):
            group = [r for r in records if r["patient"] == case
                     and (arm == r["arm"] or (idx == 1 and r["arm"] == f"P1-Multi-LOO-{case}"))]
            errors = [lm["signed_longitudinal_error_mm"] for r in group for lm in r["lower"]["landmarks"]
                      if lm["level"] in ("L4", "L5") and lm["signed_longitudinal_error_mm"] is not None]
            if errors:
                rng = np.random.default_rng(j + idx * 200)
                plot.scatter(j + (idx - .5) * .38 + rng.uniform(-.08, .08, len(errors)), errors,
                             s=17, alpha=.75, color=f"C{idx}", label=arm if j == 0 else None)
            else:
                plot.text(j + (idx - .5) * .38, -11.0, "NA", fontsize=6, ha="center", color=f"C{idx}")
    fig.tight_layout()
    fig.savefig(dst / "validation_patch_level_confusion.png", dpi=190)
    plt.close(fig)
    plot.axhline(0., color="k", lw=1)
    plot.axhline(10., color="k", lw=.5, ls="--")
    plot.axhline(-10., color="k", lw=.5, ls="--")
    plot.set(xticks=range(len(patients)), xticklabels=patients,
             ylabel="Signed longitudinal error (mm)", title="L4 and L5 emitted predictions | development multi results leave anatomy out")
    fig2.tight_layout()
    fig2.savefig(dst / "per_patient_longitudinal_error.png", dpi=190)
    plt.close(fig2)


def plot_handoff(dst, root, records):
    ranked = sorted(records, key=lambda r: (not r["lower"]["supported_success"],
                    not r["handoff_diagnostic"]["registered"], r["arm"] == "P1-Frozen", r["session"]))
    if not ranked:
        return {}
    md = ranked[0]
    data = read_json(root / "predictions" / md["arm"] / f"{md['session']}.json")
    hand = data["handoff"]
    write_json(dst / "representative_phase1_handoff.json", hand)
    fig, ax = plt.subplots(figsize=(10, 3.4))
    for i, level in enumerate(FULL):
        plt_range = md["reference_bounds_mm_evaluator_only"].get(level)
        if plt_range is not None:
            ax.plot(plt_range, [i, i], c="#858585", lw=6, alpha=.44)
        for landmark in hand["landmarks"]:
            if landmark["level"] == level:
                ax.plot(landmark["local_evidence_interval_mm"], [i, i], c="#0869a8", lw=4)
                ax.plot([landmark["longitudinal_mm"]], [i], "o", color="#0869a8")
        estimates = data["result"]["full" if hand["map_completeness"] == "FULL_SEVEN" else "lower"]["predictions"]
        for item in estimates:
            if item["anatomy"] == level and item["actor_coordinate_mm"] is None:
                scores = [(event["score"], event["coordinate_mm"]) for event in item["events"]]
                if scores:
                    ax.plot([max(scores)[1]], [i], "x", c="#ab3826")
    band = hand["lower_lumbar_boundary"]
    if band is not None:
        ax.axvspan(*band["ambiguous_transition_mm"], alpha=.18, color="#e49420")
    ax.set(yticks=np.arange(7), yticklabels=FULL, xlabel="Executed Home-relative longitudinal mm",
           title=f"{md['patient']} {md['arm']} | {hand['map_completeness']} | grey: offline vertebral extents")
    fig.tight_layout()
    fig.savefig(dst / "phase1_handoff_and_offline_spatial_reference.png", dpi=190)
    plt.close(fig)
    point = hand["robot_base_axis"]
    return {"selected_session": md["session"], "selected_arm": md["arm"],
            "example_query_at_home": query_robot_base(hand, point["home_probe_origin_mm"]) if point else None}


def plot_level_examples(dst, root, records, frames):
    examples = {}
    for item in sorted(records, key=lambda r: (r["partition"] != "validation", r["arm"] == "P1-Frozen", r["session"])):
        name, arm = item["session"], item["arm"]
        actor = read_json(root / "predictions" / arm / f"{name}.json")["result"]
        for row, score in zip(frames[name], actor["frame_scores"]):
            supported = [level for level in FULL if row["patch_counts"].get(level)]
            if len(supported) != 1 or supported[0] not in ("L4", "L5"):
                continue
            selected = FULL[int(np.argmax(score))]
            status = "Abstained" if max(score) < .30 else "Correct level" if selected == supported[0] else "Incorrect level"
            examples.setdefault(status, (row, score, supported[0], selected, arm))
        if len(examples) == 3:
            break
    if not examples:
        return
    raw_bone_ids = {int(k) for k, v in yaml.safe_load(ACOUSTIC.read_text()).items() if int(v) == 13}
    fig, axes = plt.subplots(1, len(examples), figsize=(4.3 * len(examples), 5), squeeze=False)
    for ax, (status, (row, score, truth, selected, arm)) in zip(axes[0], examples.items()):
        with np.load(row["ultrasound_archive"], allow_pickle=False) as source:
            panel = source["ultrasound"][row["frame"]]
        with np.load(row["label_archive"], allow_pickle=False) as source:
            labels = source["raw_labels"][row["frame"]]
        visible = first_bone_surface(labels, raw_bone_ids)
        ax.imshow(panel, cmap="gray", vmax=np.quantile(panel, .99))
        for number, color in ((28, "#65c1e0"), (27, "#e99624")):
            depth, lateral = np.nonzero(visible & (labels == number))
            ax.scatter(lateral, depth, color=color, s=3)
        ax.set(title=f"{status} | {row['patient']} {arm}\nOffline echo: {truth} | leading score: {selected} ({max(score):.2f})",
               xlabel="Cyan L4 and orange L5: offline first bone")
        ax.set_xticks([])
        ax.set_yticks([])
    fig.tight_layout()
    fig.savefig(dst / "recognition_outcomes_with_offline_interfaces.png", dpi=190)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("analysis", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    records, frames = collect(args.analysis)
    args.output.mkdir(parents=True, exist_ok=True)
    chosen = choices(records)
    clips = plot_sweeps(args.output, args.analysis, chosen, frames) if chosen else {}
    plot_comparison(args.output, records)
    handoff = plot_handoff(args.output, args.analysis, records)
    plot_level_examples(args.output, args.analysis, records, frames)
    write_json(args.output / "visualization_receipt.json",
               {"sessions": [r["session"] for r in chosen], "videos": clips, "handoff": handoff})


if __name__ == "__main__":
    main()
