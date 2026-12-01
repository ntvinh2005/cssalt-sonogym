"""Project the sealed L5 bony reference into synchronized development frames offline."""

import argparse
from collections import Counter
import csv
import json
from pathlib import Path
from time import perf_counter

import nibabel as nib
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
import yaml

from two_stage_navigation.contracts import ultrasound_sha256
from two_stage_navigation.simple_landmark_mapping import project_image
from two_stage_navigation.sonoanatomy_labels import first_bone_surface, right_level_masks, visible_interface_labels
from two_stage_navigation.ultrasound_plane_geometry import sample_label_image
from workflows.mbb_adaptive_cortical.tracker import echo_fields
from workflows.mbb_direct_sonographic.prepare import digest, read_json, verify, write_json

POSITIVE = {"TARGET_VISIBLE", "TARGET_PARTIALLY_VISIBLE"}
NEGATIVE = {"TARGET_OUT_OF_PLANE", "TARGET_OUT_OF_FOV"}
CALIBRATION_TOLERANCE_MM = .0015
ECHO_SAME_RAY_RADIUS_PX = 2
REGISTRATION_ORIGIN_M = .133


def fitted_plane(grid, affine, volume_shape, pixel_mm):
    """Fit an affine col/row lattice only from native coordinates unaffected by clipping."""
    shape = grid.shape[:2]
    row, col = np.indices(shape)
    design = np.stack([np.ones(shape), col, row], axis=-1)
    interior = ((grid > 0) & (grid < np.asarray(volume_shape) - 1)).all(axis=-1)
    anchors = interior & (row % 8 == 0) & (col % 8 == 0)
    data = nib.affines.apply_affine(affine, grid)
    fit, _, rank, _ = np.linalg.lstsq(design[anchors], data[anchors], rcond=None)
    if rank != 3:
        raise ValueError("native image does not contain enough unclipped samples")
    reconstructed = design @ fit
    error = np.linalg.norm(reconstructed[interior] - data[interior], axis=-1).max()
    if error > CALIBRATION_TOLERANCE_MM or not np.allclose(
        fit[1:] @ fit[1:].T, np.eye(2) * pixel_mm**2, atol=1e-5,
    ):
        raise ValueError("native image is not a calibrated orthogonal lattice")
    return fit, reconstructed, interior, float(error)


def project_surface(points, fit, shape, tolerance_mm, pixel_mm):
    """Return in-plane, in-FOV continuous point coordinates and a pixel footprint."""
    displacement = points - fit[0]
    normal = np.cross(fit[1], fit[2])
    normal /= np.linalg.norm(normal)
    section = np.abs(displacement @ normal) <= tolerance_mm
    rc = (displacement[section] @ fit[:0:-1].T) / pixel_mm**2
    inside = ((rc >= -.5) & (rc < np.asarray(shape) - .5)).all(axis=-1)
    footprint = np.zeros(shape, dtype=bool)
    pixels = np.floor(rc[inside] + .5).astype(int)
    footprint[tuple(pixels.T)] = True
    return footprint, int(section.sum()), int(inside.sum())


def target_evidence(image, raw, geometry, physical_grid, core_tree, first, echo_rules, pilot):
    """Match evidence to the proximal interface on the same displayed acoustic ray."""
    first_row = np.where(first.any(axis=0), first.argmax(axis=0), len(raw))
    target_columns = geometry.any(axis=0)
    nearest_target_row = np.where(target_columns, geometry.argmax(axis=0), len(raw))
    depth, _, _, _, qualified = echo_fields(image, echo_rules)
    signal = np.zeros_like(first)
    signal[depth] = qualified
    pixel_mm = echo_rules["pixel_mm"]
    match_mm = pilot["core_sampling_tolerance_mm"]
    hits = np.zeros_like(first)
    observed = np.zeros_like(first)
    occluders = np.zeros_like(first)
    for c in np.flatnonzero(target_columns):
        r = first_row[c]
        if r == len(raw):
            continue
        distance = core_tree.query(physical_grid[r, c])[0]
        if raw[r, c] == 27 and distance <= match_mm:
            hits[r, c] = True
            candidates = depth[qualified[:, c] & (np.abs(depth - r) <= ECHO_SAME_RAY_RADIUS_PX)]
            if len(candidates):
                on_core = core_tree.query(physical_grid[candidates, c])[0] <= match_mm
                candidates = candidates[on_core]
                if len(candidates):
                    observed[candidates[np.argmin(np.abs(candidates - r))], c] = True
        if not hits[r, c] and (nearest_target_row[c] - r) * pixel_mm > match_mm:
            occluders[r, c] = True
    return hits, observed, occluders, signal


def visibility(plane_count, geometric, observed, occluders, rules):
    total = int(geometric.any(axis=0).sum())
    supported = int(observed.any(axis=0).sum())
    if not plane_count:
        return "TARGET_OUT_OF_PLANE"
    if not total:
        return "TARGET_OUT_OF_FOV"
    if supported >= rules["min_visible_columns"]:
        if supported / total >= rules["min_visible_core_fraction"]:
            return "TARGET_VISIBLE"
        return "TARGET_PARTIALLY_VISIBLE"
    if occluders.any(axis=0).sum() == total:
        return "TARGET_OCCLUDED"
    return "VISIBILITY_UNCERTAIN"


def label_frame(image, raw, native, affine, volume, study, pose, context):
    core, envelope, core_tree, bone, masks, echo_rules, rules = context
    pixel_mm = echo_rules["pixel_mm"]
    if not np.allclose([pose["label_resolution_m"], pose["image_resolution_m"], pose["image_origin_height_m"]],
                      [.0015, pixel_mm / 1000, REGISTRATION_ORIGIN_M]):
        raise ValueError("native calibration did not match the archived image geometry")
    grid = native.reshape(image.shape[1], image.shape[0], 3).transpose(1, 0, 2)
    expected_raw = sample_label_image(volume=volume, coordinates_index=native,
                                      width=image.shape[1], depth=image.shape[0])
    np.testing.assert_array_equal(raw, expected_raw)
    fit, ras_grid, interior, lattice_mm = fitted_plane(grid, affine, volume.shape, pixel_mm)
    actor_r = np.asarray(study["actor_base_to_ee_rotation_columns"])
    native_r = np.asarray(pose["human_to_ee_rotation_columns"])
    rotation = actor_r @ native_r.T
    origin = 1000 * (np.asarray(study["actor_base_to_ee_position_m"]) - rotation @ pose["human_to_ee_position_m"])
    base_grid = project_image(study, image.shape, pixel_mm)
    sampled = grid[interior] * pose["label_resolution_m"] * 1000 @ rotation.T + origin
    parity_mm = np.linalg.norm(base_grid[interior] - sampled, axis=-1).max()
    if parity_mm > CALIBRATION_TOLERANCE_MM:
        raise ValueError(f"robot and native plane disagree by {parity_mm:.6f} mm")
    geometry, plane_count, fov_count = project_surface(
        core, fit, image.shape, rules["central_plane_tolerance_mm"], pixel_mm,
    )
    uncertainty, _, _ = project_surface(envelope, fit, image.shape, rules["central_plane_tolerance_mm"], pixel_mm)
    geometry &= interior
    uncertainty &= interior
    first = first_bone_surface(raw, bone)
    hits, observed, occluders, signal = target_evidence(image, raw, geometry, ras_grid, core_tree, first, echo_rules, rules)
    category = visibility(plane_count, geometry, observed, occluders, rules)
    # The semantic labels come from the existing provisional interface evaluator.
    auxiliary = visible_interface_labels(image=image, raw_labels=raw, coordinate_map_index=native,
                                         masks=masks, bone_source_ids=bone).labels
    valid = np.zeros_like(first)
    heatmap = np.zeros_like(image, dtype=np.float32)
    if category in NEGATIVE:
        valid = interior & ~uncertainty
    if category in POSITIVE:
        valid = interior & (~(uncertainty | geometry) | observed)
        heatmap[observed] = np.exp(-.5 * (core_tree.query(ras_grid[observed])[0] / rules["central_plane_tolerance_mm"])**2)
    projections = geometry | observed
    coordinates = np.full((*image.shape, 3), np.nan, dtype=np.float32)
    coordinates[projections] = base_grid[projections]
    record = {
        **study, "producer_sequence": pose["producer_sequence"], "acquisition_id": pose["acquisition_id"],
        "visibility": category, "minimum_absolute_plane_distance_mm": float(
            np.min(np.abs((core - fit[0]) @ (np.cross(fit[1], fit[2]) / pixel_mm**2)))),
        "in_plane_core_samples": plane_count, "in_fov_core_samples": fov_count,
        "geometric_core_columns": int(geometry.any(axis=0).sum()),
        "first_visible_core_candidate_columns": int(hits.any(axis=0).sum()),
        "image_supported_core_columns": int(observed.any(axis=0).sum()),
        "proximal_occluder_columns": int(occluders.any(axis=0).sum()),
        "max_native_lattice_error_mm": lattice_mm, "max_base_calibration_error_mm": float(parity_mm),
        "tp_interface_pixels": int((auxiliary == 1).sum()), "sap_interface_pixels": int((auxiliary == 2).sum()),
        "other_bone_interface_pixels": int((auxiliary == 3).sum()),
        "target_valid_pixels": int(valid.sum()),
    }
    return record, {"ultrasound": image, "anatomical_labels": auxiliary, "raw_simulator_labels": raw,
                    "target_geometry_mask": geometry, "target_uncertainty_mask": uncertainty,
                    "target_visibility_mask": observed, "target_heatmap": heatmap,
                    "valid_target_supervision_mask": valid, "potential_first_visible_core_mask": hits,
                    "proximal_occluder_mask": occluders, "first_bone_mask": first,
                    "qualifying_echo_mask": signal, "target_projection_robot_base_mm": coordinates}


def pose_cell(record, rules):
    position = 1000 * np.asarray(record["actor_base_to_ee_position_m"])
    angle = Rotation.from_matrix(record["actor_base_to_ee_rotation_columns"]).as_rotvec(degrees=True)
    return tuple(np.floor(np.r_[position / rules["pose_cell_mm"], angle / rules["pose_cell_deg"]]).astype(int))


def run(opts):
    begin = perf_counter()
    config = read_json(opts.protocol)
    pilot = read_json(opts.inventory)
    verify(opts.protocol, pilot["config_sha256"])
    reference = read_json(opts.reference / "reference.json")
    if reference["status"] != "PROVISIONAL_BONE_REFERENCE_ESTABLISHED":
        raise ValueError("pilot requires a frozen bone-surface reference")
    verify(opts.protocol, reference["configuration_sha256"])
    verify(opts.reference / "reference.npz", reference["reference_sha256"])
    verify(opts.labels, config["label_map_sha256"])
    rules = config["pilot"]
    echo_rules = read_json(opts.echo_rules)
    bone = {int(source) for source, acoustic in yaml.safe_load(opts.conversion.read_text()).items() if acoustic == 13}
    image = nib.load(opts.labels)
    volume = np.asarray(image.dataobj)
    semantics = nib.load(opts.semantics)
    if image.shape != semantics.shape or not np.allclose(image.affine, semantics.affine):
        raise ValueError("semantic reference uses a different voxel lattice")
    masks = right_level_masks(np.asarray(semantics.dataobj), volume, image.affine, "L5")
    with np.load(opts.reference / "reference.npz", allow_pickle=False) as data:
        core, envelope = (data[k] for k in ("annotation_core", "annotation_uncertainty_region"))
    context = core, envelope, cKDTree(core), bone, masks, echo_rules, rules
    rows, frames, geometry_digests = [], [], {}
    for session, spec in pilot["recordings"].items():
        root = Path(spec["raw_underlying_capture"])
        public = read_json(Path(spec["staged_pose"]))
        with np.load(spec["staged_bmode"], allow_pickle=False) as data:
            bmode = data["ultrasound"]
        capture = root / "privileged"
        paths = [capture / name for name in ("full_pose_replay.jsonl", "raw_labels.npz", "pixel_to_volume_coordinates.npz")]
        geometry_digests[session] = {p.name: digest(p) for p in paths}
        poses = [json.loads(line) for line in paths[0].read_text().splitlines()]
        with np.load(paths[1], allow_pickle=False) as data:
            labels = data["raw_labels"]
        with np.load(paths[2], allow_pickle=False) as data:
            native = data["human_img_coords"]
        if not (len(poses) == len(labels) == len(native) >= len(bmode) == len(public)):
            raise ValueError("capture arrays and synchronized pose ledger differ")
        for study in (r for r in pilot["frames"] if r["session"] == session):
            if int(session.split("-")[0]) in config["reserved_seeds"]:
                raise ValueError("reserved seed entered the pilot")
            i = study["frame_sequence"]
            if (ultrasound_sha256(bmode[i]) != study["frame_sha256"]
                    or any(study[key] != public[i][key] for key in (
                        "frame_sha256", "frame_sequence", "actor_base_to_ee_position_m",
                        "actor_base_to_ee_rotation_columns",
                    ))
                    or any(poses[i][k] != public[i][k] for k in ("frame_sha256", "frame_sequence", "acquisition_id"))):
                raise ValueError(f"frame and geometry are out of sync: {session}, {i}")
            row, frame = label_frame(bmode[i], labels[i], native[i], image.affine, volume, study, poses[i], context)
            rows.append(row)
            frames.append(frame)
    if len({r["frame_sha256"] for r in rows}) != len(rows) or len(rows) != pilot["unique_image_count"]:
        raise ValueError("pilot differs from the previously frozen selection")
    positive = [r for r in rows if r["visibility"] in POSITIVE]
    groups = {r["development_group"] for r in positive}
    cells = {pose_cell(r, rules) for r in positive}
    checks = {"distinct_positive_frames": len(positive) >= rules["minimum_positive_frames"],
              "supported_recording_groups": len(groups) >= rules["minimum_supported_recordings"],
              "supported_pose_cells": len(cells) >= rules["minimum_positive_pose_cells"]}
    opts.output.mkdir(parents=True, exist_ok=False)
    path = opts.output / "labels.npz"
    np.savez_compressed(path, **{name: np.stack([f[name] for f in frames]) for name in frames[0]})
    write_json(opts.output / "manifest.json", {
        "frames": rows, "labels_sha256": digest(path), "pilot_inventory_sha256": digest(opts.inventory),
        "reference_sha256": reference["reference_sha256"], "semantics_sha256": digest(opts.semantics),
        "protocol_sha256": digest(opts.protocol), "echo_rules_sha256": digest(opts.echo_rules),
        "label_conversion_sha256": digest(opts.conversion), "native_capture_sha256": geometry_digests,
        "coordinate_system": "robot base, millimeters (projection arrays); aligned-anatomy RAS+ mm (reference)",
        "pixel_spacing_mm": echo_rules["pixel_mm"], "image_origin_height_m": REGISTRATION_ORIGIN_M,
        "same_ray_peak_tolerance_px": ECHO_SAME_RAY_RADIUS_PX,
    })
    with (opts.output / "frames.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    metrics = {
        "status": "PASS" if all(checks.values()) else "INSUFFICIENT_VISIBLE_TARGET_SUPERVISION",
        "frame_count": len(rows), "visibility_counts": dict(Counter(r["visibility"] for r in rows)),
        "supported_positive_frames": len(positive), "supported_positive_groups": sorted(groups),
        "supported_positive_pose_cells": len(cells), "gate_checks": checks,
        "by_recording": {session: dict(Counter(r["visibility"] for r in rows if r["session"] == session))
                         for session in pilot["recordings"]},
        "frames_with_plane_intersection": sum(r["in_plane_core_samples"] > 0 for r in rows),
        "frames_with_in_fov_core": sum(r["geometric_core_columns"] > 0 for r in rows),
        "frames_with_first_visible_core_candidates": sum(r["first_visible_core_candidate_columns"] > 0 for r in rows),
        "frames_with_any_supported_core_echo": sum(r["image_supported_core_columns"] > 0 for r in rows),
        "core_projection_columns": sum(r["geometric_core_columns"] for r in rows),
        "core_columns_with_close_l5_first_hit": sum(r["first_visible_core_candidate_columns"] for r in rows),
        "core_columns_with_same_ray_echo": sum(r["image_supported_core_columns"] for r in rows),
        "core_columns_with_proximal_bone": sum(r["proximal_occluder_columns"] for r in rows),
        "max_native_lattice_error_mm": max(r["max_native_lattice_error_mm"] for r in rows),
        "max_base_calibration_error_mm": max(r["max_base_calibration_error_mm"] for r in rows),
        "elapsed_seconds": perf_counter() - begin,
    }
    write_json(opts.output / "results.json", metrics)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("protocol", "inventory", "reference", "labels", "semantics", "conversion", "echo-rules", "output"):
        cli.add_argument(f"--{name}", type=Path, required=True)
    run(cli.parse_args())
