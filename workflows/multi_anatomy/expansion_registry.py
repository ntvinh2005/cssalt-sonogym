"""Inventory sealed acquisition data and prepare patient-disjoint scaling manifests."""

import argparse
from collections import Counter, defaultdict
from math import lcm
from pathlib import Path

import numpy as np

from two_stage_navigation.contracts import ultrasound_sha256
from workflows.mbb_direct_sonographic.prepare import digest, read_json, verify, write_json
from workflows.mbb_direct_target_learning.label_pilot import NEGATIVE, POSITIVE
from workflows.mbb_target_guided.evaluate import csv_table, readiness
from workflows.mbb_target_guided.survey import ECHO, HISTORICAL
from workflows.mbb_target_training.data import label_record, near, pose_arrays
from .expansion_plan import DEVELOPMENT, VALIDATION
from .zero_shot_prepare import HISTORICAL_CAPTURE, SPLIT, SPLIT_SHA

HISTORICAL_POOL_SHA = "952a20fa1baaeb35bf4641f10eb07b6faeeec5b6cc8a1fa7c953a5240a14ef03"
RECOVERY_SHA = "f93f2b281c6723806c2760a284b31537b7e5910413fe3e0b067c477b3b8fe74d"
TRAINING_SPLIT_SHA = "3d7f48fa1af91b9c5b3b5d133d7dda5c6ca44b4952ed449ae1eee381c8ab7cf7"
PILOT_PROTOCOL_SHA = "98884977992affd1d746f98f073067755369394ebf257700f7aab78f9113120a"
DEPTH_INVENTORY_SHA = "1defa0e021a5d655def5aae58377938291b9092352188b7186b177ccfdf0b236"


def enrich_legacy(row, source, manifest, role, dataset, case):
    index = row["label_archive_index"]
    ledger = manifest["frames"][index]
    if any(row.get(key) != ledger[key] for key in
           ("frame_sha256", "visibility", "actor_base_to_ee_position_m", "actor_base_to_ee_rotation_columns")):
        raise ValueError(f"Legacy source ledger and frame disagree at {source}:{index}")
    image_path = None
    if "capture_path" in manifest:
        capture = (source.parent / manifest["capture_path"]).resolve()
        candidate = capture / "public" / f"bmode_{ledger['frame_sequence']:03d}.npy"
        if candidate.is_file():
            image_path = str(candidate)
    configuration = read_json(HISTORICAL)
    return {**ledger, **row, "anatomy": case, "partition": "development",
            "dataset": dataset, "historical_role": role, "dataset_session_id":
                ledger.get("dataset_session_id", f"{case}-{row['seed']}"),
            "source_manifest": str(source.with_name("manifest.json")),
            "public_bmode_path": image_path, "label_archive": str(source),
            "label_archive_sha256": manifest["labels_sha256"],
            "source_ct_sha256": configuration["ct_sha256"],
            "processed_segmentation_sha256": configuration["label_map_sha256"],
            "acquisition_configuration": "standard_depth_200x150_at_0.5mm",
            "acquisition_configuration_sha256": manifest.get("protocol_sha256", manifest.get("schedule_sha256")),
            "label_conversion_sha256": manifest.get("label_conversion_sha256", manifest.get("conversion_sha256")),
            "reference_npz_sha256": manifest["reference_sha256"],
            "native_ct_provenance": "s0010 aligned CT and simulator label map",
            "simulator_conversion": manifest.get("conversion_sha256", manifest.get("label_conversion_sha256")),
            "acquisition_configuration_sha256": manifest.get("protocol_sha256", manifest.get("schedule_sha256")),
            "acquisition_configuration": "standard_depth_200x150_at_0.5mm",
            "eligible_for_future_fit": role == "historical_fit" and row["visibility"] in (POSITIVE | NEGATIVE)}


def archived_frames(args):
    path = args.historical / "training_pool/manifest.json"
    verify(path, HISTORICAL_POOL_SHA)
    verify(args.historical.parent / "mbb-direct-target-learning-050148/reference/reference.npz",
           read_json(HISTORICAL_CAPTURE)["reference_sha256"])
    verify(args.training / "split/split.json", TRAINING_SPLIT_SHA)
    original_split = read_json(args.training / "split/split.json")
    if original_split["source_pool_sha256"] != HISTORICAL_POOL_SHA:
        raise ValueError("s0010 fit did not freeze the expected source pool")
    roles = {row["frame_sha256"]: f"historical_{role}" if role != "train" else "historical_fit"
             for role, rows in original_split["partitions"].items() for row in rows}
    pool = read_json(path)
    manifests = {}
    for key, receipt in pool["sources"].items():
        source = Path(receipt["labels_file"])
        manifest = read_json(source.with_name("manifest.json"))
        if manifest["labels_sha256"] != receipt["labels_sha256"]:
            raise ValueError("Archived label checksums disagree")
        manifests[key] = (source, manifest)
    history = [enrich_legacy(row, *manifests[row["source"]], roles[row["frame_sha256"]], "standard", "s0010")
               for row in pool["frames"]]
    if len(history) != 603 or len(roles) != 603 or sum(r["visibility"] in POSITIVE for r in history) != 139:
        raise ValueError("The historical s0010 pool differs from its frozen support count")
    holdout = [[args.training / "evaluation_verified/prospective_labels/manifest.json"],
               sorted((args.matched / "evaluation/labels").glob("pass*/manifest.json"))]
    for sources, total in zip(holdout, (39, 96), strict=True):
        before = len(history)
        for path in sources:
            manifest = read_json(path)
            for i, row in enumerate(manifest["frames"]):
                history.append(enrich_legacy({**row, "label_archive_index": i}, path.with_name("labels.npz"), manifest,
                                             "historical_prospective_evaluation", "historical_evaluation", "s0010"))
        if len(history) - before != total:
            raise ValueError("An archived prospective cohort is missing or differs from its verified size")
    verify(args.recovery / "results/dataset_manifest.json", RECOVERY_SHA)
    recovery = read_json(args.recovery / "results/dataset_manifest.json")["frames"]
    if len(recovery) != 343 or [sum(r["visibility"] in labels for r in recovery) for labels in (POSITIVE, NEGATIVE)] != [96, 143]:
        raise ValueError("Recovery cohort differs from its frozen 343-frame audit")
    identities = {(r["anatomy"], r["reference_npz_sha256"]) for r in recovery}
    for case, expected in identities:
        old_reference = args.recovery.parent / "multi-anatomy-zero-shot-180745" / case / "reference.npz"
        verify(old_reference, expected)
    verify(args.fit / "models/frozen_protocol.json", PILOT_PROTOCOL_SHA)
    fine_tune = read_json(args.fit / "models/frozen_protocol.json")["plans"]
    pooled_fit = set(fine_tune["pooled_development"]["fit"]["frames"])
    role_history = defaultdict(list)
    for arm, parts in fine_tune.items():
        for role, info in parts.items():
            for sha in info["frames"]:
                role_history[sha].append(f"{arm}:{role}")
    for row in recovery:
        recovery_capture = row["cohort_role"] == "new standard-depth development acquisition"
        frame_roles = role_history[row["frame_sha256"]]
        protocol = Path(row["capture_directory"]).parent / "protocol.json"
        used_for_evaluation = any(role.endswith(":evaluation") for role in frame_roles)
        row.update(dataset="standard", historical_role=row["cohort_role"],
                   training_pilot_roles=frame_roles,
                   reused_training_pilot_fit_and_evaluation=row["frame_sha256"] in pooled_fit and used_for_evaluation,
                   source_manifest=str(args.recovery / "results/dataset_manifest.json"),
                   source_manifest_sha256=RECOVERY_SHA,
                   acquisition_configuration="standard_depth_200x150_at_0.5mm",
                   acquisition_configuration_sha256=digest(protocol),
                   eligible_for_future_fit=recovery_capture and row["frame_sha256"] in pooled_fit
                   and not used_for_evaluation and row["visibility"] in (POSITIVE | NEGATIVE))
    verify(args.recovery / "s0058-depth/depth_dataset.json", DEPTH_INVENTORY_SHA)
    depth = read_json(args.recovery / "s0058-depth/depth_dataset.json")["frames"]
    if len(depth) != 24:
        raise ValueError("The alternative-depth diagnostic scope changed")
    source = next(row for row in recovery if row["anatomy"] == "s0058")
    for row in depth:
        row.update(dataset="alternative_depth_diagnostic", historical_role="alternative_depth_diagnostic",
                   source_manifest=str(args.recovery / "s0058-depth/depth_dataset.json"),
                   source_ct_sha256=source["source_ct_sha256"],
                   reference_npz_sha256=source["reference_npz_sha256"],
                   acquisition_configuration="alternative_depth_280x150_at_0.5mm",
                   acquisition_configuration_sha256=digest(Path(row["capture_directory"]).parent / "protocol.json"),
                   eligible_for_future_fit=False)
    return history + recovery + depth


def verify_arrays(rows):
    archives = defaultdict(list)
    for row in rows:
        archives[row["label_archive"]].append(row)
    maximum_projection = 0.
    for name, group in archives.items():
        path = Path(name)
        verify(path, group[0]["label_archive_sha256"])
        with np.load(path, allow_pickle=False) as payload:
            arrays = {k: payload[k] for k in payload.files}
        for row in group:
            index = row["label_archive_index"]
            if (row["label_archive_sha256"] != group[0]["label_archive_sha256"]
                    or ultrasound_sha256(arrays["ultrasound"][index]) != row["frame_sha256"]):
                raise ValueError(f"Frame and sealed label archive differ: {name}:{index}")
            raw = row.get("public_bmode_path")
            if raw and ultrasound_sha256(np.load(raw, allow_pickle=False)) != row["frame_sha256"]:
                raise ValueError(f"Public B-mode differs from the label archive: {raw}")
            if row["dataset"] != "alternative_depth_diagnostic":
                label_record(row, arrays, index, require_semantic=False)
                if "raw_simulator_labels" in arrays and "first_bone_mask" in arrays:
                    interface = arrays["first_bone_mask"][index] & (arrays["raw_simulator_labels"][index] == 28)
                    row["first_visible_L4_columns"] = int(interface.any(axis=0).sum())
                    row.setdefault("difficult_supervised_negative", row["visibility"] in NEGATIVE and
                                   row["first_visible_L4_columns"] >= 20)
                upper = row.get("max_base_calibration_error_mm")
                if upper is not None:
                    maximum_projection = max(maximum_projection, upper)
            elif (arrays["ultrasound"][index].shape != (280, 150) or
                  arrays["target_heatmap"][index].any() or row["visibility"] in POSITIVE):
                raise ValueError("Unexpected alternative-depth geometry or supervision")
    return {"verified_label_archives": len(archives), "verified_frame_rows": len(rows),
            "largest_recorded_native_to_public_residual_mm_for_standard": maximum_projection}


def scaling(rows, locked_validation):
    fit = defaultdict(lambda: ([], []))
    for row in rows:
        if row["eligible_for_future_fit"]:
            fit[row["anatomy"]][row["visibility"] in NEGATIVE].append(row)
    order = ["s0010", "s1082", "s1365", *DEVELOPMENT]
    usable = [case for case in order if min(map(len, fit[case])) >= 5]
    sizes = sorted({n for n in (1, 2, 4, len(usable)) if 1 <= n <= len(usable)})
    balanced_limits = [n * min(len(group) for case in usable[:n] for group in fit[case]) for n in sizes]
    multiple = lcm(*sizes)
    class_total = (min(balanced_limits) // multiple) * multiple if balanced_limits else 0

    def pick(cases, per_class):
        ids = []
        for case in cases:
            for group in fit[case]:
                ordered = sorted(group, key=lambda r: (r.get("pose_group", -1), r["frame_sha256"]))
                first = list({r.get("pose_group", r["frame_sha256"]): r for r in reversed(ordered)}.values())
                known = {r["frame_sha256"] for r in first}
                choices = sorted(first, key=lambda r: r["frame_sha256"]) + [
                    r for r in ordered if r["frame_sha256"] not in known]
                ids.extend(row["frame_sha256"] for row in choices[:per_class])
        return ids

    arms = {}
    for n in sizes:
        subjects = usable[:n]
        arms[str(n)] = {"subjects": subjects,
                        "S1_frame_sha256": pick(subjects, class_total // n),
                        "S2_frame_sha256": sorted(r["frame_sha256"] for case in subjects for group in fit[case] for r in group)}
    return {"status": "CANDIDATE_MANIFESTS_ONLY" if not locked_validation else "VALIDATION_FRAMES_DECLARED",
            "minimum_eligible_per_patient_per_class": 5,
            "S1": "Equal positive and negative quota per patient. Prioritize distinct achieved pose groups.",
            "S2": "All eligible frames; future sampling balances patient weights.",
            "S1_frames_per_arm": 2 * class_total,
            "validation_frozen_frame_sha256": locked_validation, "training_executed": False,
            "counts_by_patient_positive_negative": {case: [len(g) for g in fit[case]] for case in order},
            "arms": arms, "four_training_anatomies_supported": 4 in sizes}


def run(args):
    if args.output.exists():
        raise FileExistsError(f"Use a new registry destination: {args.output}")
    verify(SPLIT, SPLIT_SHA)
    split = read_json(SPLIT)
    historical = archived_frames(args)
    for branch, cases in (("development", DEVELOPMENT), ("continuation", DEVELOPMENT), ("validation", VALIDATION)):
        for case in cases:
            root = args.study / branch / case
            if (root / "labeled_frames.json").is_file():
                historical.extend({**r, "dataset": "standard"} for r in read_json(root / "labeled_frames.json"))
    reserved = set(read_json(HISTORICAL_CAPTURE)["reserved_seeds"])
    seen, duplicates = {}, []
    for row in historical:
        subject = row["anatomy"]
        allowed_partition = "development" if subject in {*split["development"], "s0010"} else "validation"
        if (subject not in {*split["development"], "s0010", *split["validation"]}
                or row["partition"] != allowed_partition or row["seed"] in reserved
                or (allowed_partition == "validation" and row["eligible_for_future_fit"])):
            raise ValueError("Excluded patient, seed, or train/validation role")
        sha = row["frame_sha256"]
        if sha in seen:
            former = seen[sha]
            if (row["anatomy"], row["partition"], row["visibility"]) != (
                    former["anatomy"], former["partition"], former["visibility"]):
                raise ValueError("Exact duplicate conflicts with patient assignment or visibility")
            if row["historical_role"] == "historical_prospective_evaluation":
                former["eligible_for_future_fit"] = False
            duplicates.append({"image_sha256": sha, "retained_role": former["historical_role"],
                               "duplicate_role": row["historical_role"], "duplicate_archive": row["label_archive"],
                               "duplicate_index": row["label_archive_index"]})
            continue
        row["image_path"] = row.get("public_bmode_path") or f"{row['label_archive']}::ultrasound[{row['label_archive_index']}]"
        for field, key in (("target_heatmap_path", "target_heatmap"), ("supervision_mask_path", "valid_target_supervision_mask"),
                           ("uncertainty_mask_path", "target_uncertainty_mask")):
            row[field] = f"{row['label_archive']}::{key}[{row['label_archive_index']}]"
        seen[sha] = row
    rows = list(seen.values())
    verification = verify_arrays(rows)
    standard = [r for r in rows if r["dataset"] == "standard"]
    summaries = {}
    echo, protocol = read_json(ECHO), read_json(HISTORICAL_CAPTURE)
    for subject in [*split["development"], "s0010", *split["validation"], *split["reserved_test"]]:
        group = [r for r in standard if r["anatomy"] == subject]
        for row in group:
            row["eligible_for_gate"] = True
        measured, _, _, _, status = readiness(group, echo, protocol)
        close = np.triu(near(pose_arrays(group), pose_arrays(group), 2, 1), 1) if group else np.zeros((0, 0), bool)
        cross = [(i, j) for i, j in zip(*np.nonzero(close), strict=True)
                 if group[i]["dataset_session_id"] != group[j]["dataset_session_id"]]
        summaries[subject] = {"partition": "validation" if subject in split["validation"] else
                              "reserved_test" if subject in split["reserved_test"] else "development",
                              "valid_images": len(group), "visibility": dict(Counter(r["visibility"] for r in group)),
                              "hard_negative_count": sum(r.get("difficult_supervised_negative", False) for r in group),
                              "supervised_negatives_with_L4_interface": sum(
                                  r["visibility"] in NEGATIVE and r.get("first_visible_L4_columns", 0) >= 20 for r in group),
                              "hard_negative_status_available": sum("difficult_supervised_negative" in r for r in group),
                              "acquisition_sessions": len({r["dataset_session_id"] for r in group}),
                              "diversity": measured, "readiness": status, "near_pose_pairs_2mm_1deg": int(close.sum()),
                              "near_pose_cross_session_groups_2mm_1deg": [
                                  [group[i]["frame_sha256"], group[j]["frame_sha256"]] for i, j in cross]}
    args.output.mkdir(parents=True, exist_ok=False)
    metadata = {"version": 1, "frozen_split_sha256": SPLIT_SHA, "per_subject": summaries,
                "exact_duplicates": duplicates, "counts_by_dataset": dict(Counter(r["dataset"] for r in rows)),
                "standard_visibility_counts": dict(Counter(r["visibility"] for r in standard)),
                "standard_partition_counts": dict(Counter(r["partition"] for r in standard)),
                "integrity": verification, "fit_uses_validation": False,
                "reserved_test_subjects_or_seeds_included": False, "model_training_executed": False}
    write_json(args.output / "dataset_registry.json", {**metadata, "frames": rows})
    write_json(args.output / "dataset_audit.json", metadata)
    csv_table(args.output / "dataset_registry.csv", rows)
    csv_table(args.output / "hard_negative_inventory.csv", [
        r for r in standard if r.get("difficult_supervised_negative")])
    csv_table(args.output / "competing_interface_inventory.csv", [
        r for r in standard if r.get("first_visible_L4_columns", 0) >= 20])
    write_json(args.output / "scaling_manifests.json", scaling(
        standard, [r["frame_sha256"] for r in standard if r["partition"] == "validation"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("study", "historical", "recovery", "training", "fit", "matched", "output"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    run(parser.parse_args())
