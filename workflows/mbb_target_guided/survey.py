"""Rank offline simulator commands by target-plane geometry and proximal bone."""

import argparse
import csv
from collections import Counter
from itertools import product
from pathlib import Path
from time import perf_counter

import nibabel as nib
import numpy as np
from scipy.spatial import cKDTree
import torch
import yaml

from two_stage_navigation.sonoanatomy_labels import first_bone_surface, right_level_masks
from two_stage_navigation.ultrasound_plane_geometry import plane_from_reduced_pose
from workflows.mbb_direct_sonographic.prepare import digest, read_json, verify, write_json
from workflows.mbb_direct_target_learning.label_pilot import project_surface

SHAPE = (200, 150)
LABEL_M = .0015
PIXEL_MM = .5
PROBE_M = .130
ORIGIN_M = .133
BASE = Path("experiments/unity_two_stage_transfer")
HISTORICAL = BASE / "mbb_direct_target_learning_v1.json"
ECHO = BASE / "mbb_direct_sonographic_v2.json"
LABELER = Path("workflows/mbb_direct_target_learning/label_pilot.py")
CONVERSION = Path("source/spinal_surgery/spinal_surgery/lab/sensors/cfgs/label_conversion.yaml")


def frozen_inputs(protocol, reference_path):
    config = read_json(protocol)
    for file, key in ((HISTORICAL, "historical_protocol"), (ECHO, "echo_rules"), (LABELER, "labeler"),
                      (Path("config/guidance_baseline.yaml"), "guidance"),
                      (reference_path / "reference.json", "reference_receipt"),
                      (reference_path / "reference.npz", "reference")):
        verify(file, config[f"{key}_sha256"])
    ref = read_json(reference_path / "reference.json")
    if ref["reference_sha256"] != config["reference_sha256"]:
        raise ValueError("reference receipt and protocol differ")
    return config, read_json(HISTORICAL), read_json(ECHO)


def command_pool(config):
    step_values = lambda extent: np.arange(extent[0], extent[1] + 1.e-8, extent[2])
    poses = [tuple(p) for g in config["grids"]
             for p in product(step_values(g["x"]), step_values(g["z"]), g["yaw_rad"])]
    poses = list(dict.fromkeys([*poses, *map(tuple, config["historical_anchor_controls"])]))
    if len(poses) > config["max_geometric_poses"]:
        raise ValueError("geometric survey exceeds its frozen budget")
    return poses


def plane_evidence(grid, geometry, raw, first, core, match_mm):
    target_columns = geometry.any(axis=0)
    first_row = np.where(first.any(axis=0), first.argmax(axis=0), len(raw))
    near_target_row = np.where(target_columns, geometry.argmax(axis=0), len(raw))
    active_columns = np.flatnonzero(target_columns & (first_row < len(raw)))
    r = first_row[active_columns]
    close = core.query(grid[r, active_columns])[0] <= match_mm
    hit = close & (raw[r, active_columns] == 27)
    block = (~hit) & ((near_target_row[active_columns] - r) * PIXEL_MM > match_mm)
    return int(hit.sum()), int(block.sum()), raw[r[block], active_columns[block]].tolist()


def orientation_group(normal, representatives, separation_deg):
    for group, previous in enumerate(representatives):
        angle = np.rad2deg(np.arccos(np.clip(abs(np.dot(normal, previous)), 0, 1)))
        if angle < separation_deg:
            return group
    representatives.append(np.asarray(normal))
    return len(representatives) - 1


def family(angle_rad):
    if abs(angle_rad - np.pi / 2) <= np.deg2rad(15):
        return "longitudinal"
    return "near_transverse" if abs(angle_rad - np.pi) <= np.deg2rad(20) else "oblique"


def evaluate_pose(i, pose, volume, affine, surf, tree, bone, masks, config, prior, *, shape=SHAPE):
    ix, iz = map(int, pose[:2])
    normal = surf[1][ix, iz].astype(float)
    static_ok = (np.all(np.isfinite(normal)) and np.linalg.norm(normal) > 0
                 and np.isfinite(surf[0][ix, iz]) and surf[0][ix, iz] > 0
                 and np.all(pose >= np.asarray(config["workspace"][0]))
                 and np.all(pose <= np.asarray(config["workspace"][1])))
    entry = {"candidate_id": i, "command": list(pose), "family": family(pose[2]), "static_feasible": bool(static_ok)}
    if not static_ok:
        return entry
    plane = plane_from_reduced_pose(realized_pose_index=np.asarray(pose), surface_y_index=surf[0],
                                    surface_normals=surf[1], width=shape[1], depth=shape[0],
                                    image_resolution_m=PIXEL_MM / 1000, label_resolution_m=LABEL_M,
                                    probe_height_m=PROBE_M, image_origin_height_m=ORIGIN_M)
    grid = plane.coordinates_index
    ras = nib.affines.apply_affine(affine, grid)
    fit = np.array([ras[0, 0], ras[0, 1] - ras[0, 0], ras[1, 0] - ras[0, 0]])
    geometry, in_plane, in_fov = project_surface(
        tree.data, fit, shape, prior["central_plane_tolerance_mm"], PIXEL_MM,
    )
    interior = ((grid > 0) & (grid < np.array(volume.shape) - 1)).all(axis=-1)
    geometry &= interior
    ix, iy, iz = np.trunc(np.clip(grid, 0, np.array(volume.shape) - 1)).astype(np.int64).transpose(2, 0, 1)
    raw = volume[ix, iy, iz]
    first = first_bone_surface(raw, bone) & interior
    hit, blocked, owners = plane_evidence(ras, geometry, raw, first, tree, prior["core_sampling_tolerance_mm"])
    columns = int(geometry.any(axis=0).sum())
    weights = config["ranking"]
    score = (weights["section_weight"] * in_fov / len(tree.data)
             + weights["first_hit_fraction_weight"] * hit / max(columns, 1)
             + weights["first_hit_columns_weight"] * min(hit / weights["column_normalization"], 1)
             - weights["occluded_fraction_weight"] * blocked / max(columns, 1))
    normal = plane.rotation_columns[:, 2]
    sign = 1 if normal[1] >= 0 else -1
    ee = 1000 * (plane.origin_index * LABEL_M - normal * sign * ORIGIN_M)
    subtype = {}
    if masks is not None:
        subtype = {"predicted_tp_first_hit": int(np.count_nonzero(masks["tp"][ix, iy, iz] & first)),
                   "predicted_sap_first_hit": int(np.count_nonzero(masks["sap"][ix, iy, iz] & first))}
    return {**entry, **subtype, "core_samples_in_plane": in_plane, "core_samples_in_fov": in_fov, "core_columns": columns,
            "potential_first_hit_columns": hit, "proximal_bone_columns": blocked, "occluder_label_counts": dict(Counter(owners)),
            "predicted_l4_first_hit": int(np.count_nonzero((raw == 28) & first)),
            "nominal_ee_index_frame_mm": ee.tolist(), "nominal_rotation": plane.rotation_columns.tolist(),
            "plane_corners_ras_mm": ras[[0, 0, -1, -1], [0, -1, -1, 0]].tolist(), "score": float(score)}


def separated(candidate, chosen, ranking):
    if not chosen:
        return True
    pos = np.asarray(candidate["nominal_ee_index_frame_mm"])
    rotation = np.asarray(candidate["nominal_rotation"])
    distances = np.linalg.norm(np.asarray([p["nominal_ee_index_frame_mm"] for p in chosen]) - pos, axis=1)
    trace = np.einsum("ijk,jk->i", np.asarray([p["nominal_rotation"] for p in chosen]), rotation)
    angle = np.rad2deg(np.arccos(np.clip((trace - 1) / 2, -1, 1)))
    # Also require a change in the commanded reduced pose large enough for the controller.
    command_delta = np.asarray([p["command"] for p in chosen]) - candidate["command"]
    command_distinct = ((1.5 * np.linalg.norm(command_delta[:, :2], axis=1) > 2)
                        | (np.abs(np.rad2deg(command_delta[:, 2])) > 2))
    return bool(np.all(command_distinct & ((distances >= ranking["planned_pose_translation_mm"])
                                          | (angle >= ranking["planned_pose_rotation_deg"]))))


def balanced(ranked, budget, chosen, rank_config, purpose):
    groups = []
    count = Counter()
    annotated = [(p, orientation_group(np.array(p["nominal_rotation"])[:, 1], groups,
                                      rank_config["orientation_min_separation_deg"])) for p in ranked]
    result = []
    while annotated and len(result) < budget:
        index = min(range(len(annotated)), key=lambda i: (count[annotated[i][1]], i))
        pose, group = annotated.pop(index)
        if separated(pose, [*chosen, *result], rank_config):
            result.append({**pose, "purpose": purpose})
            count[group] += 1
    return result


def control_kind(row):
    if row["core_columns"]:
        if row["proximal_bone_columns"] == row["core_columns"]:
            return "geometric_occlusion"
        return "in_plane_near_miss"
    tp, sap = row.get("predicted_tp_first_hit", 0), row.get("predicted_sap_first_hit", 0)
    if tp >= 3 and sap == 0:
        return "tp_without_sap"
    if sap >= 3 and tp == 0:
        return "sap_without_tp"
    if row["predicted_l4_first_hit"] >= 20:
        return "competing_l4"
    return "out_of_plane_nearby"


def route(poses, initial=(144, 128, 1.57)):
    ordered = []
    while poses:
        nearest = min(poses, key=lambda p: (np.linalg.norm(np.multiply(
            np.subtract(p["command"], initial), [1.5, 1.5, 25.])), p["candidate_id"]))
        ordered.append(nearest)
        poses.remove(nearest)
        initial = nearest["command"]
    return ordered


def select(rows, config, cohort, excluded=()):
    budgets = config[cohort]
    ranking = config["ranking"]
    feasible = [p for p in rows if p["static_feasible"]]
    positive = sorted((p for p in feasible if p["potential_first_hit_columns"] >= 3),
                      key=lambda p: (-p["score"], p["candidate_id"]))
    targets = balanced(positive, budgets["target_budget"], excluded, ranking, "geometry_target")
    grouped = {}
    for p in feasible:
        if p["potential_first_hit_columns"] < 3:
            grouped.setdefault(control_kind(p), []).append(p)
    reference = np.array([p["command"] for p in targets]) if targets else np.array([[144, 123, 1.57]])
    controls = []
    per_kind = budgets["control_budget"] // len(grouped) if grouped else 0
    for kind, subset in sorted(grouped.items()):
        ranked = sorted(subset, key=lambda p: (np.linalg.norm((reference - p["command"]) * [1.5, 1.5, 25], axis=1).min(),
                                                -p["core_columns"], p["candidate_id"]))
        controls += balanced(ranked, per_kind, [*excluded, *targets, *controls], ranking, kind)
    if len(controls) < budgets["control_budget"]:
        remainder = sorted((p for subset in grouped.values() for p in subset),
                           key=lambda p: (-p["core_columns"], p["candidate_id"]))
        extra = balanced(remainder, budgets["control_budget"] - len(controls),
                         [*excluded, *targets, *controls], ranking, "nearby_control")
        controls.extend({**p, "purpose": control_kind(p)} for p in extra)
    return route([*targets, *controls])


def write_schedule(out, cohort, chosen, config, protocol, survey):
    meta = {"scope": "privileged offline geometry design, not actor inference", "cohort": cohort,
            "seed": config[cohort]["seed"], "anatomy": config["anatomy"],
            "configuration_sha256": digest(protocol), "survey_sha256": digest(survey),
            "waypoints": [{k: p[k] for k in ("candidate_id", "purpose", "command", "family")} for p in chosen]}
    schedule = out / f"{cohort}_manifest.json"
    write_json(schedule, meta)
    schedule.with_suffix(".sha256").write_text(f"{digest(schedule)}  {schedule.name}\n")
    return meta


def run(opts):
    started = perf_counter()
    config, historical, _ = frozen_inputs(opts.protocol, opts.reference)
    verify(opts.labels, historical["label_map_sha256"])
    for path, key in ((opts.surface_y, "surface_y"), (opts.surface_normal, "surface_normal")):
        verify(path, config[f"{key}_sha256"])
    surface = tuple(torch.load(path, map_location="cpu", weights_only=True).numpy()
                    for path in (opts.surface_y, opts.surface_normal))
    nii, semantics = nib.load(opts.labels), nib.load(opts.semantics)
    if nii.shape != semantics.shape or not np.allclose(nii.affine, semantics.affine):
        raise ValueError("segmentation grids differ")
    volume = np.asarray(nii.dataobj)
    masks = right_level_masks(np.asarray(semantics.dataobj), volume, nii.affine, "L5")
    bone = {int(src) for src, acoustic in yaml.safe_load(CONVERSION.read_text()).items() if acoustic == 13}
    with np.load(opts.reference / "reference.npz", allow_pickle=False) as data:
        tree = cKDTree(data["annotation_core"])
    rows = [evaluate_pose(i, p, volume, nii.affine, surface, tree, bone, masks, config, historical["pilot"])
            for i, p in enumerate(command_pool(config))]
    opts.output.mkdir(parents=True, exist_ok=False)
    survey = opts.output / "poses.json"
    write_json(survey, rows)
    fields = sorted({field for row in rows for field in row})
    with (opts.output / "poses.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    primary = select(rows, config, "primary")
    if not primary:
        raise ValueError("geometric survey yielded no statically feasible acquisition commands")
    manifest = write_schedule(opts.output, "primary", primary, config, opts.protocol, survey)
    summary = {"evaluated": len(rows), "static_feasible": sum(p["static_feasible"] for p in rows),
               "intersecting": sum(p.get("core_samples_in_plane", 0) > 0 for p in rows),
               "in_fov": sum(p.get("core_columns", 0) > 0 for p in rows),
               "potentially_unoccluded": sum(p.get("potential_first_hit_columns", 0) > 0 for p in rows),
               "three_or_more_first_hit_columns": sum(p.get("potential_first_hit_columns", 0) >= 3 for p in rows),
               "primary_by_purpose": dict(Counter(p["purpose"] for p in manifest["waypoints"])),
               "primary_by_family": dict(Counter(p["family"] for p in manifest["waypoints"])),
               "semantics_sha256": digest(opts.semantics), "conversion_sha256": digest(CONVERSION),
               "elapsed_seconds": perf_counter() - started}
    write_json(opts.output / "summary.json", summary)
    print(summary, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("protocol", "reference", "labels", "semantics", "surface-y", "surface-normal", "output"):
        parser.add_argument(f"--{key}", required=True, type=Path)
    run(parser.parse_args())
