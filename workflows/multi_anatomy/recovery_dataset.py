"""Use the sealed standard-depth predictions and build a cumulative development inventory."""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from workflows.mbb_direct_sonographic.prepare import digest, read_json, verify, write_json
from workflows.mbb_direct_target_learning.label_pilot import NEGATIVE, POSITIVE
from workflows.mbb_target_guided.evaluate import capture_records, csv_table, readiness, views
from workflows.mbb_target_guided.survey import ECHO
from .zero_shot_audit import inspect_detection
from .zero_shot_evaluate import evaluate_episode, group_scores, macro, summarize
from .zero_shot_prepare import CASES, SPLIT, SPLIT_SHA


WRONG_LEVEL_MM = 1.0
WRONG_LEVEL_MIN_CORE_ERROR_MM = 5.0


def episode_records(study, case):
    for folder in sorted((study / case).glob("episode-*")):
        capture = folder / "capture"
        if not (capture / "capture_summary.json").is_file():
            continue
        schedule = folder / "primary_manifest.json"
        yield folder, capture_records(capture, read_json(schedule), digest(schedule))


def motion_failures(episodes):
    return sum(v in {"tracking_timeout", "safety_stop"} for e in episodes.values()
               for v in e.get("attempt_dispositions", {}).values())


def near_poses(rows, config):
    distinct = views(rows, config)
    left, right = np.nonzero(np.triu(~distinct, 1))
    cross = [(int(i), int(j)) for i, j in zip(left, right, strict=True)
             if rows[i]["dataset_session_id"] != rows[j]["dataset_session_id"]]
    return {"eligible_frames": len(rows), "close_pairs": len(left),
            "cross_session_close_pairs": len(cross),
            "cross_session_pair_ids": [[rows[i]["dataset_acquisition_id"], rows[j]["dataset_acquisition_id"]]
                                       for i, j in cross]}


def measure(rows, echo, protocol):
    measured, checks, count, diversity, result = readiness(rows, echo, protocol)
    return {"images": len(rows), "visibility": dict(Counter(r["visibility"] for r in rows)),
            "hard_supervised_negative_images": sum(r["difficult_supervised_negative"] for r in rows),
            "target_positive_with_prominent_L4": sum(r["visibility"] in POSITIVE
                                                     and r["first_visible_L4_columns"] >= 20 for r in rows),
            "frames_with_reported_L5_interface_columns": sum("first_visible_L5_columns" in r for r in rows),
            "frames_with_prominent_L4_and_L5_interfaces": sum(r["first_visible_L4_columns"] >= 20
                                                              and r.get("first_visible_L5_columns", 0) >= 3
                                                              for r in rows),
            "gate": {"measures": measured, "checks": checks, "count": count,
                     "diversity": diversity, "status": result},
            "threshold_only": summarize(rows), "with_size_filter": summarize(rows, True),
            "stratified": group_scores(rows)}


def score(args):
    verify(SPLIT, SPLIT_SHA)
    history = args.previous / "final/dataset_manifest.json"
    old = read_json(history)["frames"]
    old_results = read_json(args.previous / "final/zero_shot_results.json")["cases"]
    smoke = args.previous / "final/historical_smoke_replay.json"
    seen = {r["frame_sha256"] for r in read_json(smoke)["frames"]}
    if len(old) != 114 or len({r["frame_sha256"] for r in old}) != len(old):
        raise ValueError("Unexpected verified historical dataset")
    if any(r["partition"] != "development" or r["anatomy"] not in CASES for r in old):
        raise ValueError("Historical dataset exceeds the frozen pilot scope")
    seen.update(r["frame_sha256"] for r in old)
    args.results.mkdir(parents=True, exist_ok=True)
    echo = read_json(ECHO)
    cases, all_old, all_new, duplicates = {}, [], [], []
    for case in CASES:
        source = args.previous / case
        protocol = read_json(source / "protocol.json")
        original = [{**r, "cohort_role": "original standard-depth development acquisition"}
                    for r in old if r["anatomy"] == case]
        before = measure(original, echo, protocol)
        original_failures = motion_failures(old_results[case]["episodes"])
        if case == "s1082":
            # The zero-valid continuation has no scoring episode in the historical report.
            _, _, _, ledger = capture_records(source / "continuation/capture",
                                               read_json(source / "continuation/primary_manifest.json"),
                                               digest(source / "continuation/primary_manifest.json"))
            original_failures += sum(v in {"tracking_timeout", "safety_stop"} for v in ledger.values())
        if (args.study / case / "reference.npz").is_file() and not (args.study / case / "protocol.json").exists():
            (args.study / case / "protocol.json").symlink_to(source / "protocol.json")
        fresh, attempts = [], {}
        for folder, (summary, frames, _, dispositions) in episode_records(args.study, case):
            attempts[folder.name] = {"capture": summary, "attempt_dispositions": dispositions}
            if any(f["image_valid"] for f in frames):
                item, rows = evaluate_episode(args, case, folder, seen)
                attempts[folder.name]["prediction_seal_sha256"] = item["prediction_seal_sha256"]
                for row in rows:
                    row["cohort_role"] = "new standard-depth development acquisition"
                    row["available_for_future_training"] = False
                    if row["duplicate_image_hash"]:
                        duplicates.append(row)
                    else:
                        fresh.append(row)
        after = [*original, *fresh]
        new = measure(fresh, echo, protocol) if fresh else {"images": 0, "status": "NO_NEW_VALID_STANDARD_DEPTH_CAPTURE"}
        cumulative = measure(after, echo, protocol)
        detected = inspect_detection(args.packages, case, after)
        for item in detected:
            item["wrong_level_near_L4"] = (
                item["nearest_first_interface_label"] == 28
                and item["nearest_first_interface_distance_in_image_mm"] <= WRONG_LEVEL_MM
                and item["distance_to_provisional_core_mm"] > WRONG_LEVEL_MIN_CORE_ERROR_MM)
        original_ids = {r["dataset_session_id"] for r in original}
        wrong_before = sum(x["wrong_level_near_L4"] and x["session_id"] in original_ids for x in detected)
        wrong_after = sum(x["wrong_level_near_L4"] for x in detected)
        cases[case] = {"before": before, "new_only": new, "after": cumulative, "attempts": attempts,
                       "motion_failures_before": original_failures, "motion_failures_new": motion_failures(attempts),
                       "wrong_level_before": wrong_before, "wrong_level_after": wrong_after,
                       "detected_first_interface_audit": detected, "near_duplicate_pose_audit": near_poses(after, echo)}
        destination = args.results / case
        destination.mkdir(exist_ok=True)
        write_json(destination / "scored_frames.json", after)
        csv_table(destination / "scored_frames.csv", after)
        all_old.extend(original)
        all_new.extend(fresh)
    rows = [*all_old, *all_new]
    for row in rows:
        category = row["visibility"]
        row["target_supervision_role"] = ("supported_positive" if category in POSITIVE else
                                          "supervised_negative" if category in NEGATIVE else "excluded")
    if {r["frame_sha256"] for r in all_old} != {r["frame_sha256"] for r in old}:
        raise ValueError("Historical 114-frame cohort changed")
    write_json(args.results / "dataset_manifest.json", {"dataset_format_version": 2, "frames": rows,
               "source": "TotalSegmentator v2.0.1 small (Zenodo 10047263)",
               "old_dataset_manifest": str(history), "old_manifest_sha256": digest(history),
               "archived_smoke_manifest": str(smoke), "archived_smoke_manifest_sha256": digest(smoke),
               "patient_split_sha256": SPLIT_SHA, "fitting_executed": False, "excluded_duplicate_records": duplicates,
               "scope": "standard 200×150 B-mode, 0.5 mm pixels, development patients only"})
    cumulative = {case: result["after"] for case, result in cases.items()}
    write_json(args.results / "recovery_results.json", {
        "cases": cases, "unique_standard_depth": len(rows), "new_unique_standard_depth": len(all_new),
        "duplicate_new_records": len(duplicates),
        "pooled_new_only": {"threshold_only": summarize(all_new), "with_size_filter": summarize(all_new, True)},
        "pooled_cumulative": {"threshold_only": summarize(rows), "with_size_filter": summarize(rows, True)},
        "macro_cumulative": {"threshold_only": macro(cumulative, "threshold_only"),
                             "with_size_filter": macro(cumulative, "with_size_filter")},
        "wrong_level_rule": {"nearest_first_interface_label": 28, "max_nearest_interface_mm": WRONG_LEVEL_MM,
                             "min_distance_to_target_core_mm_exclusive": WRONG_LEVEL_MIN_CORE_ERROR_MM},
        "supervised_hard_negatives": sum(r["difficult_supervised_negative"] for r in rows)})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("previous", "study", "packages", "review", "results"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    score(parser.parse_args())
