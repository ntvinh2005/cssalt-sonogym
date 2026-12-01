"""Summarize the two sealed feasibility runs and explain longitudinal-context abstentions."""

import argparse
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from two_stage_navigation.sonoanatomy_labels import image_cortical_support
from workflows.mbb_direct_sonographic.localize import TP, contiguous_runs, observed_profiles, profile_evidence
from workflows.mbb_direct_sonographic.prepare import read_json, write_json
from workflows.mbb_direct_target_learning.label_pilot import POSITIVE
from .live import BASE
from .robot_review import verify_actor


def context_audit(session, rows, summary):
    rules = read_json(BASE / "mbb_direct_sonographic_v2.json")
    with np.load(session / "public/unet_masks.npz", allow_pickle=False) as archive:
        masks = archive["L5"]
    with np.load(session / "public/ultrasound.npz", allow_pickle=False) as archive:
        images = archive["ultrasound"]
    lower = summary["stage1_region"]["ambiguous_z"][0]
    audited = []
    for i, row in enumerate(rows):
        if row["local"] or not row["image_valid"] or row["phase"] != "longitudinal":
            continue
        tp = masks[i] == 1
        qualified = np.argwhere(tp & image_cortical_support(images[i]))
        level = row["requested_relative_pose_index"][1] < lower
        longest = 0
        if level and len(qualified) >= rules["anchor_span_px"]:
            annotations = {TP: (qualified, np.ones(len(qualified)))}
            for pixels, supported, _ in observed_profiles(images[i], rules):
                labels, _ = profile_evidence(pixels, supported, annotations, rules)
                longest = max(longest, max((len(r) for r in contiguous_runs(labels[TP], 1)), default=0))
        context = bool(level and longest >= rules["anchor_span_px"])
        if context != row["longitudinal_context"]:
            raise ValueError("longitudinal-context diagnostic disagrees with sealed actor")
        audited.append({"frame": i, "l5_stage1_command_band": bool(level), "tp_mask_pixels": int(tp.sum()),
                        "tp_echo_pixels": len(qualified), "max_supported_tp_run_columns": longest,
                        "context_passed": context})
    return {
        "valid_longitudinal_frames": len(audited),
        "l5_stage1_command_band_frames": sum(r["l5_stage1_command_band"] for r in audited),
        "l5_command_frames_at_least_three_tp_echo_pixels": sum(
            r["l5_stage1_command_band"] and r["tp_echo_pixels"] >= 3 for r in audited),
        "required_contiguous_columns": rules["anchor_span_px"],
        "largest_supported_run_columns": max((r["max_supported_tp_run_columns"] for r in audited), default=0),
        "passing_longitudinal_context": sum(r["context_passed"] for r in audited),
        "frames": audited,
    }


def session(root, number):
    capture = root / f"robot-{number}/session"
    actor, _ = verify_actor(capture)
    where = root / f"review-{number}"
    result, rows = [read_json(where / name) for name in ("session_results.json", "frame_results.json")]
    context = context_audit(capture, rows, result)
    local = result["local_view_comparisons"]
    compared = [r for r in local if r["distinct"] and r["new_hash_in_session"] and r["bidirectional_p95_mm"] is not None]
    matching = [r for r in compared if r["local_visibility"] in POSITIVE and r["bidirectional_p95_mm"] <= 2]
    useful = [r for r in matching if r["source_visibility"] in POSITIVE]
    return {
        "result": result["feasibility_verdict"], "seed": result["seed"], "valid": result["valid_images"],
        "detections": result["model_detections"], "supported": result["offline_supported_detections"],
        "confirmed_false": result["offline_false_positive_candidates"],
        "detection_visibility": result["detection_status_by_label"],
        "within_reference_core": result["supported_detections_core_bands"],
        "local_dispatched": result["local_attempts_dispatched"], "local_valid": result["local_valid_images"],
        "local_novel_by_hash": sum(r["novel_hash_vs_audited_sources"] for r in local),
        "local_distinct_and_fresh": sum(r["distinct"] and r["new_hash_in_session"] for r in local),
        "local_offline_visibility": dict(Counter(r["local_visibility"] for r in local)),
        "local_sources": actor["local_attempts"], "local_online_statuses": dict(Counter(
            r["online_association"] for r in local)), "context_audit": context,
        "fresh_distinct_local_candidates_with_region_disagreement": compared,
        "local_supported_and_within_2mm_pairs": matching,
        "locally_agreeing_pairs_with_both_echo_labels_supported": useful,
        "max_pairwise_diagnostic_p95_mm": max(
            (p["bidirectional_p95_mm"] for p in result["diagnostic_distinct_pairs"]), default=None),
        "accepted": result["accepted"], "verified_views": result["verified_independent_views"],
        "independent_anatomical_verification": result["independent_anatomical_verification"],
        "final_region": result["final"], "action_steps": result["action_steps"],
        "first_model_candidate": next(({
            k: row[k] for k in ("frame_sequence", "visibility", "confidence", "candidate_extent_mm", "core_center_distance_mm",
                               "center_to_qualified_echo_mm")} for row in rows if row["direct_candidate"] and not row["local"]), None),
    }, rows


def run(root, jobs):
    values = [session(root, job) for job in jobs]
    captures = [{r["frame_sha256"] for r in rows if r["image_valid"]} for _, rows in values]
    cross = len(captures[0] & captures[1]) if len(captures) == 2 else None
    write_json(root / "FEASIBILITY_COMPARISON.json", {
        "session_results": {job: j[0] for job, j in zip(jobs, values)},
        "cross_session_exact_image_overlap": cross,
        "original_readiness": "NOT_READY",
    })
    fig, axes = plt.subplots(1, len(values), figsize=(7 * len(values), 4.6), layout="constrained", squeeze=False)
    for ax, (result, _), job in zip(axes.flat, values, jobs):
        rows = result["fresh_distinct_local_candidates_with_region_disagreement"]
        for i, r in enumerate(rows):
            supported = r["source_visibility"] in POSITIVE and r["local_visibility"] in POSITIVE
            color = ("#268573" if supported else "#b96046")
            ax.scatter(i, r["bidirectional_p95_mm"], c=color, s=62)
        ax.axhline(2, color="#505050", linestyle="--", label="2 mm engineering threshold")
        ax.set_xticks(list(range(len(rows))), [f"{r['source_frame']} → {r['local_frame']}" for r in rows], rotation=25)
        ax.set(ylabel="Bidirectional region P95 (mm)", xlabel="Discovery → local frame", title=f"{job} · distinct local detections")
        ax.legend(fontsize=8)
    fig.suptitle("Local region disagreement. Green indicates supported echoes in both frames.")
    fig.savefig(root / "local_pose_agreement.png", dpi=190)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("jobs", nargs="+")
    args = p.parse_args()
    run(args.root, args.jobs)

