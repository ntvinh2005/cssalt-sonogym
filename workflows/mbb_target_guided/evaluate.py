"""Label actual captures offline and compare predicted and measured observability."""

import argparse
from collections import Counter
import csv
import json
from pathlib import Path
from time import perf_counter

import nibabel as nib
import numpy as np
from scipy.spatial import cKDTree
import yaml

from two_stage_navigation.acquisition_integrity import validate_actor_6dof_record
from two_stage_navigation.contracts import ultrasound_sha256
from two_stage_navigation.sonoanatomy_labels import right_level_masks
from two_stage_navigation.ultrasound_plane_geometry import sample_label_image
from workflows.mbb_direct_sonographic.prepare import digest, read_json, verify, write_json
from workflows.mbb_direct_target_learning.label_pilot import POSITIVE, label_frame
from workflows.mbb_observed_surface.localize import assign_views, distinct_poses

from .survey import CONVERSION, family, frozen_inputs, orientation_group

DIRECT = "TARGET_VISIBLE"
PARTIAL = "TARGET_PARTIALLY_VISIBLE"


def ledger(path):
    return [json.loads(row) for row in path.read_text().splitlines()] if path.is_file() else []


def views(frames, echo):
    ordered = [{**f, "frame_sequence": i} for i, f in enumerate(frames)]
    return distinct_poses(ordered, echo) if ordered else np.zeros((0, 0), bool)


def assign_groups(rows, ids, echo, orientation_threshold):
    distinct = views(rows, echo)
    pose = assign_views(ids, distinct)
    normals = []
    groups = {}
    for i, representative in zip(ids, pose):
        normal = np.asarray(rows[i]["actor_base_to_ee_rotation_columns"])[:, 1]
        groups[i] = [int(representative), orientation_group(normal, normals, orientation_threshold)]
    return groups


def capture_records(capture, schedule, schedule_sha):
    summary = read_json(capture / "capture_summary.json")
    if (summary["schedule_sha256"] != schedule_sha or summary["seed"] != schedule["seed"]
            or summary["anatomy"] != schedule["anatomy"] or summary["cohort"] != schedule["cohort"]
            or summary["protocol_sha256"] != schedule["configuration_sha256"]):
        raise ValueError("capture does not correspond to the sealed schedule")
    waypoints = schedule["waypoints"]
    events = ledger(capture / "attempts.jsonl")
    starts, dispositions = set(), {}
    for event in events:
        i = event["waypoint_index"]
        if not 0 <= i < len(waypoints) or any(event[k] != v for k, v in waypoints[i].items()):
            raise ValueError("acquisition event disagrees with planned candidate")
        if event["status"] == "attempt_started":
            if i in starts:
                raise ValueError("an acquisition was attempted more than once")
            starts.add(i)
        else:
            if i not in starts or i in dispositions:
                raise ValueError("unexpected acquisition outcome")
            dispositions[i] = event
    frames = ledger(capture / "public/frames.jsonl")
    poses = ledger(capture / "privileged/full_pose_replay.jsonl")
    if (summary["attempted"] != len(starts) or summary["recorded_frames"] != len(frames)
            or summary["eligible_frames"] != sum(f["image_valid"] for f in frames) or len(frames) != len(poses)):
        raise ValueError("physical acquisition summary and synchronized ledgers disagree")
    producer = -1
    unique_acquisitions = set()
    for i, (frame, pose) in enumerate(zip(frames, poses)):
        event = dispositions[frame["waypoint_index"]]
        expected = "valid_frame" if frame["image_valid"] else "invalid_frame"
        if (event["status"] != expected or event["frame_sequence"] != i
                or frame["frame_sequence"] != i or frame["seed"] != schedule["seed"]
                or any(frame[k] != pose[k] for k in ("session_id", "frame_sequence", "producer_sequence",
                                                   "acquisition_id", "frame_sha256"))
                or any(event[k] != frame[k] for k in ("candidate_id", "command", "purpose", "family"))):
            raise ValueError("image payload or pose does not match its acquisition event")
        if frame["image_valid"]:
            if (not all(frame[k] for k in ("contact_ok", "producer_advanced", "transition_valid"))
                    or frame["producer_sequence"] <= producer or frame["acquisition_id"] in unique_acquisitions):
                raise ValueError("capture provenance or freshness failure")
            validate_actor_6dof_record(frame)
            unique_acquisitions.add(frame["acquisition_id"])
        producer = max(producer, frame["producer_sequence"])
    status = {i: (dispositions[i]["status"] if i in dispositions else
                  "attempt_without_recorded_outcome" if i in starts else "not_attempted") for i in range(len(waypoints))}
    return summary, frames, poses, status


def result_reason(row):
    if row["visibility"] in POSITIVE:
        return "qualifying_target_echo"
    if not row["in_plane_core_samples"]:
        return "outside_executed_plane"
    if not row["geometric_core_columns"]:
        return "outside_executed_field_of_view"
    if row["visibility"] == "TARGET_OCCLUDED":
        return "all_projected_rays_proximally_occluded"
    if row["first_visible_core_candidate_columns"] < 3:
        return "insufficient_executed_first_hit_correspondence"
    return "insufficient_qualified_B_mode_echoes"


def readiness(rows, echo, config):
    orient = config["ranking"]["orientation_min_separation_deg"]
    unique = [i for i, f in enumerate(rows) if f["eligible_for_gate"]]
    positive = [i for i in unique if rows[i]["visibility"] in POSITIVE]
    direct = [i for i in positive if rows[i]["visibility"] == DIRECT]
    all_groups = assign_groups(rows, unique, echo, orient)
    positive_groups = assign_groups(rows, positive, echo, orient)
    direct_groups = assign_groups(rows, direct, echo, orient)
    for index, (pose, plane) in all_groups.items():
        rows[index].update(pose_group=pose, orientation_neighborhood=plane)
    for index, (pose, plane) in positive_groups.items():
        rows[index].update(positive_pose_group=pose, positive_orientation_neighborhood=plane)
    for index, (pose, _) in direct_groups.items():
        rows[index]["direct_pose_group"] = pose
    measures = {
        "positive_images": len(positive),
        "positive_pose_groups": len({v[0] for v in positive_groups.values()}),
        "orientation_neighborhoods": len({v[1] for v in positive_groups.values()}),
        "direct_images": len(direct),
        "direct_pose_groups": len({v[0] for v in direct_groups.values()}),
        "partial_images": len(positive) - len(direct),
    }
    checks = {name: measures[name] >= minimum for name, minimum in
              ((key.removeprefix("min_"), v) for key, v in config["gate"].items())}
    count = checks["positive_images"]
    diversity = all(value for key, value in checks.items() if key != "positive_images")
    status = ("TARGETED_DATASET_PILOT_PASS" if count and diversity else
              "POSITIVE_COUNT_PASS_DIVERSITY_FAIL" if count else "TARGETED_DATASET_OBSERVABILITY_INSUFFICIENT")
    if not rows:
        status = "NO_VALID_CAPTURE"
    return measures, checks, count, diversity, status


def archived_summary(archive, echo, config):
    sources = read_json(archive / "pilot_inventory.json")["recordings"]
    all_hashes = {hash_value for row in sources.values() for hash_value in row["full_image_hashes"]}
    rows = [{**r, "eligible_for_gate": True}
            for r in read_json(archive / "pilot/manifest.json")["frames"]]
    measured, checks, count, diversity, _ = readiness(rows, echo, config)
    return all_hashes, {
        **measured, "valid_images": len(rows),
        "in_plane_images": sum(r["in_plane_core_samples"] > 0 for r in rows),
        "in_fov_images": sum(r["geometric_core_columns"] > 0 for r in rows),
        "visibility_counts": dict(Counter(r["visibility"] for r in rows)),
        "count_gate": count, "diversity_gate": diversity, "gate_checks": checks,
        "unique_archived_hashes_checked_for_novelty": len(all_hashes),
    }


def csv_table(path, rows):
    if not rows:
        return
    fields = sorted({name for row in rows for name in row})
    with path.open("x", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def run(opts):
    started = perf_counter()
    config, historical, echo = frozen_inputs(opts.protocol, opts.reference)
    verify(opts.labels, historical["label_map_sha256"])
    survey_sha, schedule_sha = digest(opts.survey), digest(opts.schedule)
    schedule = read_json(opts.schedule)
    if (schedule["survey_sha256"] != survey_sha or schedule["configuration_sha256"] != digest(opts.protocol)
            or schedule["anatomy"] != config["anatomy"] or schedule["seed"] in config["reserved_seeds"]
            or schedule["seed"] != config[schedule["cohort"]]["seed"]):
        raise ValueError("schedule does not match its sealed inputs")
    summary, frames, poses, dispositions = capture_records(opts.capture, schedule, schedule_sha)
    candidates = {r["candidate_id"]: r for r in read_json(opts.survey)}
    previous_hashes, archived = archived_summary(opts.archived, echo, config)
    primary = read_json(opts.primary / "manifest.json")["frames"] if opts.primary else []
    primary_hashes = {r["frame_sha256"] for r in primary}
    nii, semantics = nib.load(opts.labels), nib.load(opts.semantics)
    if nii.shape != semantics.shape or not np.allclose(nii.affine, semantics.affine):
        raise ValueError("semantic reference uses a different voxel lattice")
    volume = np.asarray(nii.dataobj)
    masks = right_level_masks(np.asarray(semantics.dataobj), volume, nii.affine, "L5")
    bone = {int(src) for src, acoustic in yaml.safe_load(CONVERSION.read_text()).items() if acoustic == 13}
    with np.load(opts.reference / "reference.npz", allow_pickle=False) as data:
        core, uncertainty = (data[k] for k in ("annotation_core", "annotation_uncertainty_region"))
    context = core, uncertainty, cKDTree(core), bone, masks, echo, historical["pilot"]
    rows, assets, seen = [], [], set()
    dataset_session = f"{config['anatomy']}-{schedule['cohort']}-{schedule['seed']}-{opts.capture.parent.name}"
    for frame, pose in zip(frames, poses):
        i = frame["frame_sequence"]
        image = np.load(opts.capture / f"public/bmode_{i:03d}.npy", allow_pickle=False)
        if ultrasound_sha256(image) != frame["frame_sha256"]:
            raise ValueError(f"B-mode checksum mismatch at recorded frame {i}")
        if not frame["image_valid"]:
            continue
        with np.load(opts.capture / f"privileged/native_{i:03d}.npz", allow_pickle=False) as data:
            native = data["human_img_coords"]
        raw = sample_label_image(volume=volume, coordinates_index=native, width=image.shape[1], depth=image.shape[0])
        row, arrays = label_frame(image, raw, native, nii.affine, volume, frame, pose, context)
        grid = native.reshape(image.shape[1], image.shape[0], 3).transpose(1, 0, 2)
        row["executed_plane_corners_ras_mm"] = nib.affines.apply_affine(
            nii.affine, grid[[0, 0, -1, -1], [0, -1, -1, 0]]).tolist()
        distinct_from_primary = all(views([r, row], echo)[0, 1] for r in primary)
        hash_value = row["frame_sha256"]
        fresh = hash_value not in seen and hash_value not in previous_hashes and hash_value not in primary_hashes
        seen.add(hash_value)
        candidate = candidates[row["candidate_id"]]
        image_width_axis = np.asarray(pose["human_to_ee_rotation_columns"])[:, 0]
        measured_angle = np.arctan2(image_width_axis[2], image_width_axis[0]) % np.pi
        measured_angle = np.pi - measured_angle if measured_angle < np.deg2rad(20) else measured_angle
        row.update({
            "anatomy": config["anatomy"], "dataset_session_id": dataset_session,
            "dataset_acquisition_id": f"{dataset_session}:{frame['acquisition_id']}",
            "executed_plane_family": family(measured_angle), "speckle_seed": None,
            "speckle_provenance": "native conv renderer with simulator session seed; separate seed not captured",
            "predicted_in_plane": candidate["core_samples_in_plane"] > 0,
            "predicted_in_fov": candidate["core_columns"] > 0,
            "predicted_first_hit_columns": candidate["potential_first_hit_columns"],
            "predicted_proximal_bone_columns": candidate["proximal_bone_columns"],
            "geometry_echo_disposition": result_reason(row),
            "duplicate_of_archive": hash_value in previous_hashes,
            "duplicate_of_primary": hash_value in primary_hashes,
            "novel_exact_image": fresh, "pose_distinct_from_primary": distinct_from_primary,
            "eligible_for_gate": fresh and distinct_from_primary,
            "label_archive_index": len(rows),
        })
        rows.append(row)
        assets.append(arrays)
    measured, checks, count, diversity, status = readiness(rows, echo, config)
    summary_counts = dict(Counter(r["visibility"] for r in rows))
    eligible_rows = [r for r in rows if r["eligible_for_gate"]]
    n = len(rows)
    plane_count = sum(r["in_plane_core_samples"] > 0 for r in rows)
    raw_positive = sum(r["visibility"] in POSITIVE for r in rows)
    predicted_favorables = [r for r in rows if r["predicted_first_hit_columns"] >= 3]
    run_summary = {
        "cohort": schedule["cohort"], "capture": summary, "status": status, "archived_comparator": archived,
        "attempt_dispositions": dict(Counter(dispositions.values())),
        "valid_images": n, "eligible_unique_images": len(eligible_rows),
        "reported_positive_images_before_novelty_audit": raw_positive,
        "in_plane_images": plane_count, "in_fov_images": sum(r["geometric_core_columns"] > 0 for r in rows),
        "actual_potentially_unoccluded_images": sum(r["first_visible_core_candidate_columns"] > 0 for r in rows),
        "actual_at_least_three_first_hit_images": sum(r["first_visible_core_candidate_columns"] >= 3 for r in rows),
        "raw_positive_fraction": raw_positive / n if n else None,
        "positive_fraction_per_valid_image": measured["positive_images"] / n if n else None,
        "conditional_positive_fraction_per_in_plane": measured["positive_images"] / plane_count if plane_count else None,
        **measured, "count_gate": count, "diversity_gate": diversity, "gate_checks": checks,
        "visibility_counts": summary_counts,
        "eligible_visibility_counts": dict(Counter(r["visibility"] for r in eligible_rows)),
        "positive_by_family": dict(Counter(r["executed_plane_family"] for r in eligible_rows if r["visibility"] in POSITIVE)),
        "geometry_to_echo_for_predicted_favorable": dict(Counter(r["geometry_echo_disposition"] for r in predicted_favorables)),
        "by_purpose_visibility": {kind: dict(Counter(r["visibility"] for r in rows if r["purpose"] == kind))
                                  for kind in sorted({r["purpose"] for r in rows})},
        "largest_calibration_discrepancy_mm": max((r["max_base_calibration_error_mm"] for r in rows), default=None),
        "evaluation_seconds": perf_counter() - started,
    }
    opts.output.mkdir(parents=True, exist_ok=False)
    arrays_sha = None
    if assets:
        array_path = opts.output / "labels.npz"
        np.savez_compressed(array_path, **{k: np.stack([a[k] for a in assets]) for k in assets[0]})
        arrays_sha = digest(array_path)
    write_json(opts.output / "results.json", run_summary)
    write_json(opts.output / "manifest.json", {
        "frames": rows, "labels_sha256": arrays_sha, "schedule_sha256": schedule_sha, "survey_sha256": survey_sha,
        "reference_sha256": config["reference_sha256"], "capture_summary_sha256": digest(opts.capture / "capture_summary.json"),
        "capture_path": str(opts.capture), "cohort": schedule["cohort"], "pixel_spacing_mm": echo["pixel_mm"],
        "dataset_session_id": dataset_session,
        "captured_pixel_order": "depth row, lateral column in B-mode",
        "target_coordinates": "target_projection_robot_base_mm; patient-specific evaluator data",
        "npz_array_names": sorted(assets[0]) if assets else [],
        "semantics_sha256": digest(opts.semantics), "conversion_sha256": digest(CONVERSION),
        "reserved_seeds": config["reserved_seeds"],
        "partition_guidance": "Keep every near-duplicate pose group and acquisition sweep intact. s0010 is within-subject only.",
    })
    csv_table(opts.output / "frames.csv", rows)
    by_waypoint = {r["waypoint_index"]: r for r in rows}
    csv_table(opts.output / "attempts.csv", [
        {**slot, "waypoint_index": i, "status": dispositions[i],
         "planned_first_hit_columns": candidates[slot["candidate_id"]]["potential_first_hit_columns"],
         "executed_visibility": by_waypoint.get(i, {}).get("visibility"),
         "executed_first_hit_columns": by_waypoint.get(i, {}).get("first_visible_core_candidate_columns"),
         "frame_hash": by_waypoint.get(i, {}).get("frame_sha256")}
        for i, slot in enumerate(schedule["waypoints"])
    ])
    print(json.dumps(run_summary, indent=2), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("protocol", "archived", "reference", "labels", "semantics", "schedule", "survey", "capture", "output"):
        cli.add_argument(f"--{key}", type=Path, required=True)
    cli.add_argument("--primary", type=Path)
    run(cli.parse_args())
