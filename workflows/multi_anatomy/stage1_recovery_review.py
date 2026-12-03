"""Summarize synchronization, evidence maps, and motion from real captures."""

import argparse
import ast
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from run_stage1_confirmation import read_json, read_jsonl, write_json
from .stage1_actor import FULL, LOWER
from .stage1_handoff import query_robot_base
from .stage1_pose_audit import stats
from .stage1_review import replay


def write_figure(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=175)
    plt.close(fig)


def archive_observability(previous, output):
    records = defaultdict(list)
    for r in read_json(previous / "analysis/dataset_registry.json"):
        if r["partition"] in ("development", "validation"):
            records[r["session"]].append(r)
    result = []
    for name, rows in records.items():
        table = {}
        for phase in ("OUTBOUND_CAUDAL", "RETURN_CRANIAL"):
            selected = [r for r in rows if r["phase"] == phase]
            table[phase] = {
                "geometric_plane_intersections": dict(Counter(x for r in selected for x in r["geometric_levels"])),
                "first_visible_bone_frames": dict(Counter(x for r in selected for x in r["first_bone_levels"])),
                "echo_qualified_distinct_frames": dict(Counter(x for r in selected for x in set(r["patch_counts"]) & set(LOWER))),
            }
        result.append({"session": name, "patient": rows[0]["patient"], "valid_images": len(rows),
                       "motion_complete": rows[0]["motion_complete"], "per_direction": table})
    write_json(output / "archived_observability.json", result)


def motion_audit(attempts, output):
    reasons = Counter()
    failures = []
    for row in attempts:
        reason, _, detail = (row.get("error") or "").partition(": {")
        if row["status"] == "PASSED":
            continue
        reasons[reason or row["status"]] += 1
        terminal = {}
        if detail:
            try:
                terminal = ast.literal_eval("{" + detail)
            except (ValueError, SyntaxError):
                pass
        failures.append({"patient": row["case"], "session": row["session"], "error": reason,
                         "accepted_frames": row.get("accepted_frames", 0), "terminal": terminal})
    stalls = [r["terminal"] for r in failures if "did not converge" in r["error"]]
    record = {
        "attempts": len(attempts), "completed": sum(r["status"] == "PASSED" for r in attempts),
        "failure_reasons": dict(reasons), "failures": failures,
        "terminal_stall_position": stats([x["waypoint_position_error_mm"] for x in stalls if "waypoint_position_error_mm" in x]),
        "terminal_stall_orientation_above_5_deg": sum(x.get("waypoint_orientation_error_deg", 0) > 5 for x in stalls),
        "terminal_stall_no_contact": sum(x.get("native_no_collide", False) for x in stalls),
        "terminal_stall_clamped": sum(x.get("command_clamped", False) for x in stalls),
    }
    write_json(output / "archived_motion_audit.json", record)
    return failures


def native_pose_comparison(manifest, destination):
    results = []
    for record in manifest:
        registration = record["registration"]
        if registration is None:
            continue
        private = read_jsonl(Path(record["source"]) / "privileged/annotations.jsonl")
        points = np.asarray([r["human_to_ee_position_m"] for r in private]) * 1000
        rotation = np.asarray([r["human_to_ee_rotation_columns"] for r in private])
        contact = points + 130 * rotation[:, :, 2]
        reference = contact[:, 2] - contact[0, 2]
        estimate = np.asarray([r["home_relative_longitudinal_mm"] for r in record["frames"]])
        denominator = reference @ reference
        if denominator <= 0:
            continue
        scale = float((reference @ estimate) / denominator)
        after_fit_rms = float(np.sqrt(np.mean((estimate - scale * reference) ** 2)))
        without_fit_rms = float(np.sqrt(np.mean((estimate - reference) ** 2)))
        eligible = bool(np.ptp(estimate) >= 30 and .8 <= scale <= 1.2 and after_fit_rms <= 3)
        results.append({"patient": record["patient"], "session": record["session"],
                        "actor_geometry_valid": registration["query_geometry_valid"],
                        "evaluator_native_longitudinal_scale": scale,
                        "evaluator_native_residual_rms_mm_after_scale_fit": after_fit_rms,
                        "evaluator_native_residual_rms_mm_without_scale_fit": without_fit_rms,
                        "retrospective_native_consistency_gate": eligible,
                        "timestamp_max_abs_residual_s_at_120_hz": max(
                            abs(f["time_s"] - f["identity"][2] / 120) for f in record["frames"]),
                        "fresh_calibration_max_error_mm": max(
                            (r["public_plane_lattice_error_mm"] for r in private if "public_plane_lattice_error_mm" in r),
                            default=None)})
    write_json(destination, results)


def frame_confusion(previous, campaign, destination):
    class_frames = defaultdict(list)
    for row in read_json(previous / "analysis/dataset_registry.json"):
        if row["partition"] in ("development", "validation"):
            class_frames[row["session"]].append(row)
    result = []
    for session, rows in class_frames.items():
        for arm in ("C0", "C0_MULTI", "C1", "C2", "C3_IDENTITY", "C3_PRESENCE_AND_IDENTITY"):
            subtree = "oracle" if arm.startswith("C3") else "predictions"
            path = campaign / "replay" / subtree / arm / (session + ".json")
            if not path.is_file():
                continue
            scores = read_json(path)["result"]["frame_scores"]
            result_counts = Counter()
            for row, score in zip(rows, scores):
                support = set(row["patch_counts"]) & set(FULL)
                if len(support) != 1:
                    continue
                assigned = FULL[int(np.argmax(score))] if max(score) >= .30 else "ABSTAIN"
                result_counts[f"{next(iter(support))} -> {assigned}"] += 1
            result.append({"session": session, "patient": rows[0]["patient"],
                           "partition": rows[0]["partition"], "arm": arm, "confusion": dict(result_counts)})
    write_json(destination, result)


def plot_sync(manifest, launch, destination):
    public = launch["frames"]
    private = read_jsonl(Path(launch["source"]) / "privileged/annotations.jsonl")
    position = np.asarray([r["human_to_ee_position_m"] for r in private])
    rotation = np.asarray([r["human_to_ee_rotation_columns"] for r in private])
    actual = (position + .130 * rotation[:, :, 2]) * 1000
    old = np.asarray([r["realized_pose_index"] for r in private])[:, :2] * 1.5
    sequence = np.array([r["identity"][1] for r in public])
    times = np.array([r["time_s"] for r in public])
    valid = np.diff(sequence) == 1
    fig, ax = plt.subplots(2, 2, figsize=(11, 6.5))
    ax[0, 0].plot(sequence, np.linalg.norm(actual[:, [0, 2]] - old, axis=1), label="Same B-mode frame")
    ax[0, 0].scatter(sequence[1:][valid], np.linalg.norm(actual[:-1, [0, 2]]-old[1:], axis=1)[valid],
                     s=6, label="Previous producer step")
    ax[0, 0].set(xlabel="Producer sequence", ylabel="Pose disagreement (mm)",
                 title="Offline timing audit | " + launch["session"])
    ax[0, 0].legend(frameon=False)
    ax[0, 1].step(times[1:], np.diff(sequence), where="post")
    ax[0, 1].set(xlabel="Simulator time (s)", ylabel="Producer increment", title="Gaps remain gaps")
    ax[1, 0].plot(times, [f["home_relative_longitudinal_mm"] for f in public], label="Synchronized robot-base contact")
    ax[1, 0].plot(times, old[:, 1] - old[0, 1], label="Legacy patient-axis odometry", alpha=.65)
    ax[1, 0].set(xlabel="Simulator time (s)", ylabel="Longitudinal displacement (mm)")
    ax[1, 0].legend(frameon=False)
    spans = [r["registration"]["longitudinal_sampling_span_mm"] for r in manifest if r["registration"]]
    rms = [r["registration"]["horizontal_transverse_rms_mm"] for r in manifest if r["registration"]]
    ax[1, 1].scatter(spans, rms, s=18)
    ax[1, 1].axvline(30, color="black", ls=":")
    ax[1, 1].axhline(3, color="black", ls=":")
    ax[1, 1].set(xlabel="Observed span (mm)", ylabel="Horizontal transverse RMS (mm)", title="Registration geometry")
    write_figure(fig, destination)


def plot_maps(data, root, destination):
    chosen = ["p1_05_0_wide", "p1_02_1_wide"]
    arms = ("C0", "C1", "C2", "C3_PRESENCE_AND_IDENTITY")
    rows = {(r["session"], r["arm"]): r for r in data}
    fig, axes = plt.subplots(len(chosen), len(arms), figsize=(15, 6), sharey=True)
    for i, session in enumerate(chosen):
        for j, arm in enumerate(arms):
            ax = axes[i, j]
            directory = "oracle" if arm.startswith("C3") else "predictions"
            actor = read_json(root / directory / arm / (session + ".json"))["result"]["lower"]
            item = rows[session, arm]
            for level_idx, prediction in enumerate(actor["predictions"]):
                ref = item["reference_bounds_mm_evaluator_only"].get(prediction["anatomy"])
                if ref:
                    ax.plot(ref, [level_idx, level_idx], color="#aaa", lw=6, alpha=.55)
                for event in prediction["events"]:
                    coord = event["coordinate_mm"]
                    ax.scatter(coord, level_idx, s=15 + 40 * event["score"], marker="|",
                               c="#888" if not event["accepted"] else "#2473a6")
                if prediction["actor_coordinate_mm"] is not None:
                    ax.scatter(prediction["actor_coordinate_mm"], level_idx, marker="o", s=25, c="#bd461d")
            outcome = ("supported" if item["lower"]["supported_success"] else
                       item["lower"]["actor_status"].lower() if item["lower"]["actor_status"] == "ABSTAIN" else "unsupported")
            ax.set_title(f"{session}\n{arm} | {outcome}", fontsize=9)
            ax.set_yticks(range(3), LOWER)
            ax.set_xlabel("Longitudinal mm")
    fig.suptitle("Peaks before ordering (ticks), selected landmarks (circles), reference bounds (offline, gray)")
    write_figure(fig, destination)


def plot_coverage(data, failures, destination):
    ordered = sorted([r for r in data if r["arm"] == "C1"], key=lambda x: (x["partition"], x["patient"], x["session"]))
    coverage = [[min(r["supported_frames_by_direction"][level].values()) for level in LOWER] for r in ordered]
    fig, ax = plt.subplots(1, 3, figsize=(15, 7), gridspec_kw={"width_ratios": [2.4, 1.3, 1.3]})
    plane = ax[0].imshow(np.log1p(coverage), aspect="auto", cmap="Blues")
    ax[0].set(yticks=range(len(ordered)), yticklabels=[r["session"] for r in ordered],
              xticks=range(3), xticklabels=LOWER, title="Qualified frames in the weaker direction")
    ax[0].tick_params(axis="y", labelsize=6)
    fig.colorbar(plane, ax=ax[0], shrink=.6, label="log(1 + frame count)")
    examples = [r for r in failures if r["patient"] == "s1336" and "waypoint_target" in r["terminal"]][:2]
    for index, item in enumerate(examples, start=1):
        value = item["terminal"]
        keys = ["waypoint_target", "after_command", "after_realized_pose"]
        x = range(len(keys))
        ax[index].bar(x, [value[k][1] * 1.5 for k in keys], color=["#526e98", "#888", "#bb674c"])
        ax[index].set_xticks(x, ["Waypoint", "Command", "Legacy achieved"], rotation=26, fontsize=8)
        ax[index].set(ylabel="Longitudinal workspace coordinate (mm)", title=item["session"] + "\nTerminal convergence failure")
    write_figure(fig, destination)


def plot_overlap(results, destination):
    rows = [r for r in results if r["arm"] == "C2" and r["partition"] == "validation"]
    fig, ax = plt.subplots(figsize=(10, 4))
    for i, r in enumerate(rows):
        for level, color, offset in (("L5", "#196e9a", -.14), ("L4", "#bd461d", .14)):
            bounds = r["reference_bounds_mm_evaluator_only"][level]
            ax.plot(bounds, [i + offset]*2, color=color, lw=4, alpha=.7, label=level if i == 0 else None)
    ax.set(yticks=range(len(rows)), yticklabels=[r["session"] for r in rows], xlabel="Longitudinal mm",
           title="Retrospective validation | overlapping projected vertebral bounding boxes")
    ax.legend(frameon=False)
    write_figure(fig, destination)


def overlap_queries(sources, destination):
    receipts = []
    for source in sources:
        path = source / "session_evaluation.json"
        if not path.is_file():
            continue
        for row in read_json(path):
            if row["arm"] != "C2" or not row["map_registered"]:
                continue
            reference = row["reference_bounds_mm_evaluator_only"]
            l4, l5 = reference.get("L4"), reference.get("L5")
            if l4 is None or l5 is None:
                continue
            lower, upper = max(l4[0], l5[0]), min(l4[1], l5[1])
            if lower > upper:
                continue
            handoff = read_json(source / "predictions/C2" / (row["session"] + ".json"))["handoff"]
            axis = handoff["robot_base_axis"]
            point = np.asarray(axis["home_probe_origin_mm"]) + (lower + upper) / 2 * np.asarray(axis["increasing_cranial_axis"])
            receipts.append({"session": row["session"], "patient": row["patient"],
                             "overlap_interval_mm_evaluator_only": [lower, upper],
                             "robot_base_test_point_mm": point.tolist(),
                             "actor_longitudinal_query": query_robot_base(handoff, point),
                             "scope": "Test point chosen offline from overlapping projected bounds. No point-level anatomy asserted."})
    write_json(destination, receipts)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("previous", type=Path)
    p.add_argument("campaign", type=Path)
    a = p.parse_args()
    destination = a.campaign / "review"
    destination.mkdir(exist_ok=True)
    root = a.campaign / "replay"
    manifest = read_json(root / "corrected_replay_manifest.json")
    results = read_json(root / "session_evaluation.json")
    failures = motion_audit(read_json(root / "attempts.json"), destination)
    archive_observability(a.previous, destination)
    native_pose_comparison(manifest, destination / "archived_native_pose_comparison.json")
    frame_confusion(a.previous, a.campaign, destination / "archived_frame_identity_confusion.json")
    plot_sync(manifest, next(r for r in manifest if r["session"] == "p1_05_0_wide"), destination / "synchronization.png")
    plot_maps(results, root, destination / "maps.png")
    plot_coverage(results, failures, destination / "observability_and_failures.png")
    plot_overlap(results, destination / "longitudinal_overlap.png")
    overlap_queries([root, a.campaign / "fresh-replay"], destination / "overlap_queries.json")
    source = a.campaign / "fresh-replay/corrected_replay_manifest.json"
    entries = read_json(source) if source.is_file() else []
    if entries:
        native_pose_comparison(entries, destination / "fresh_native_pose_comparison.json")
    clip = next((r for r in entries if r["matched_spatial_replay"]), None)
    if clip is None:
        clip = next(r for r in manifest if r["session"] == "p1_05_0_wide")
    coordinates = [f["home_relative_longitudinal_mm"] for f in clip["frames"]]
    rows = [{"patient": clip["patient"], "session": clip["session"], "frame": i, "phase": row["phase"],
             "relative_position_home_mm": [0, z]} for i, (row, z) in enumerate(zip(clip["frames"], coordinates))]
    with np.load(Path(clip["source"]) / "public/ultrasound.npz", allow_pickle=False) as data:
        receipt = replay(destination / (clip["session"] + "_bmode.mp4"), rows, data["ultrasound"], coordinate_label="synchronized z")
    write_json(destination / "video_receipt.json", {**receipt, "session": clip["session"], "fresh": bool(entries and clip in entries)})


if __name__ == "__main__":
    main()
