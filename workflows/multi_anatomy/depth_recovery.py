"""Plan and label a separate native 140 mm depth diagnostic on s0058."""

import argparse
from collections import Counter
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy.spatial import cKDTree
import torch
import yaml

from workflows.mbb_direct_sonographic.prepare import digest, read_json, verify, write_json
from workflows.mbb_target_guided.evaluate import capture_records, csv_table, readiness
from workflows.mbb_target_guided.survey import (
    CONVERSION, ECHO, HISTORICAL, balanced, evaluate_pose, route, write_schedule,
)
from .zero_shot_evaluate import input_context, label_one
from .zero_shot_review import fov_depth

CASE = "s0058"
SHAPE = (280, 150)
PIXEL_MM = .5
SEED = 2026123431


def summarize_geometry(rows):
    return {"surveyed": len(rows), "static_feasible": sum(r["static_feasible"] for r in rows),
            "in_plane": sum(r.get("core_samples_in_plane", 0) > 0 for r in rows),
            "in_fov": sum(r.get("core_samples_in_fov", 0) > 0 for r in rows),
            "three_first_hit_columns": sum(r.get("potential_first_hit_columns", 0) >= 3 for r in rows)}


def prepare(args):
    source = args.previous / CASE
    out = args.study / f"{CASE}-depth"
    config = read_json(source / "protocol.json")
    baseline_schedule = read_json(source / "primary_manifest.json")
    verify(source / "protocol.json", baseline_schedule["configuration_sha256"])
    verify(source / "guidance.yaml", config["guidance_sha256"])
    verify(source / "survey.json", baseline_schedule["survey_sha256"])
    verify(source / "reference.npz", config["reference_sha256"])
    if SEED in config["reserved_seeds"]:
        raise ValueError("Depth diagnostic seed is reserved")
    old = read_json(source / "survey.json")
    package = args.packages / CASE
    asset = read_json(package / "manifest.json")
    names = ("combined_label_map.nii.gz", "body_lowest_y_array.pt", "body_surface_normal_array.pt")
    for name in names:
        verify(package / name, asset["outputs"][name])
    nii = nib.load(package / names[0])
    volume = np.asarray(nii.dataobj, dtype=np.uint8)
    surfaces = [torch.load(package / name, map_location="cpu", weights_only=True).numpy() for name in names[1:]]
    with np.load(source / "reference.npz", allow_pickle=False) as files:
        core = files["annotation_core"]
    tree = cKDTree(core)
    bone = [int(k) for k, v in yaml.safe_load(CONVERSION.read_text()).items() if v == 13]
    rules = read_json(HISTORICAL)["pilot"]
    rows = [evaluate_pose(p["candidate_id"], tuple(p["command"]), volume, nii.affine, surfaces,
                          tree, bone, None, config, rules, shape=SHAPE) for p in old]
    min_margin = [3, 3, np.deg2rad(4)]
    low, high = np.asarray(config["workspace"])
    candidates = [r for r in rows if r["static_feasible"] and r["core_samples_in_fov"] > 0
                  and (np.minimum(r["command"] - low, high - r["command"]) >= min_margin).all()]
    ordered = sorted(candidates, key=lambda r: (-r["potential_first_hit_columns"], -r["score"], r["candidate_id"]))
    favored = [r for r in ordered if r["potential_first_hit_columns"] >= 3]
    chosen = balanced(favored, 18, [], config["ranking"], "geometry_target")
    controls = [r for r in ordered if r["potential_first_hit_columns"] < 3]
    chosen += balanced(controls, 24 - len(chosen), chosen, config["ranking"], "deep_in_plane_competitor")
    if len(chosen) < 24:
        chosen += balanced(favored, 24 - len(chosen), chosen, config["ranking"], "geometry_target")
    guidance = yaml.safe_load((source / "guidance.yaml").read_text())
    guidance["sim"]["image_depth_samples"] = SHAPE[0]
    initial = guidance["sim"]["patient_xz_init_range"][0]
    out.mkdir(parents=True, exist_ok=False)
    survey = out / "survey.json"
    write_json(survey, rows)
    # The common first 200 rows must represent the same physical image lattice.
    errors = []
    for normal, deep in zip(old, rows, strict=True):
        if not deep["static_feasible"]:
            continue
        a, b = (np.array(p["plane_corners_ras_mm"]) for p in (normal, deep))
        common = b.copy()
        common[2:] = b[[1, 0]] + (b[2:] - b[[1, 0]]) * (199 / 279)
        errors.append(float(np.linalg.norm(a - common, axis=1).max()))
    if max(errors) > 1e-8:
        raise ValueError("Depth preview changed the calibration of the common native samples")
    planned = []
    chosen.sort(key=lambda r: r["command"][2])
    groups = (chosen,) if len(chosen) <= 12 else (chosen[:len(chosen)//2], chosen[len(chosen)//2:])
    for idx, group in enumerate(groups):
        if not group:
            continue
        episode = out / f"episode-{idx+1:02d}"
        episode.mkdir()
        (episode / "survey.json").symlink_to(Path("..") / survey.name)
        (episode / "guidance.yaml").write_text(yaml.safe_dump(guidance, sort_keys=False))
        capture = {**config["capture"], "image_shape": list(SHAPE)}
        frozen = {**config, "guidance_sha256": digest(episode / "guidance.yaml"), "capture": capture,
                  "primary": {"seed": SEED + idx, "target_budget": len(group), "control_budget": 0}}
        write_json(episode / "protocol.json", frozen)
        schedule = write_schedule(episode, "primary", route(list(group), initial), frozen,
                                  episode / "protocol.json", survey)
        planned.append({"episode": episode.name, "seed": schedule["seed"], "waypoints": len(schedule["waypoints"])})
    write_json(out / "depth_geometry.json", {"baseline": summarize_geometry(old), "diagnostic": summarize_geometry(rows),
               "baseline_nominal_depth_mm": fov_depth(core, old), "image_shape": list(SHAPE),
               "usable_depth_mm": [-.25, 139.75], "pixel_spacing_mm": PIXEL_MM,
               "image_origin_height_mm": 133, "common_grid_maximum_error_mm": max(errors),
               "same_patient_and_reference_sha256": config["reference_sha256"],
               "diagnostic_static_interior_in_fov": len(candidates), "episodes": planned})


def score(args):
    root = args.study / f"{CASE}-depth"
    nii, volume, context, ref = input_context(args, CASE)
    geometry = read_json(root / "depth_geometry.json")
    if geometry["same_patient_and_reference_sha256"] != digest(args.previous / CASE / "reference.npz"):
        raise ValueError("Depth reference differs from standard reference")
    rows, attempts = [], {}
    for folder in sorted(root.glob("episode-*")):
        schedule_path = folder / "primary_manifest.json"
        schedule_sha = (folder / "primary_manifest.sha256").read_text().split()[0]
        verify(schedule_path, schedule_sha)
        capture = folder / "capture"
        if not (capture / "capture_summary.json").exists():
            continue
        summary, frames, poses, outcomes = capture_records(capture, read_json(schedule_path), schedule_sha)
        attempts[folder.name] = {"capture": summary, "dispositions": outcomes}
        labels, records = [], []
        for frame, pose in zip(frames, poses, strict=True):
            if not frame["image_valid"]:
                continue
            evidence, fields, _ = label_one(capture, frame, pose, nii, volume, context)
            if fields["ultrasound"].shape != SHAPE:
                raise ValueError("Depth diagnostic received a non-native frame size")
            i = frame["frame_sequence"]
            labels.append(fields)
            records.append({**frame, **evidence, "anatomy": CASE, "partition": "development",
                            "cohort_role": "native 140 mm depth diagnostic", "available_for_future_training": False,
                            "dataset_session_id": f"{CASE}-{frame['seed']}", "capture_directory": str(capture),
                            "public_bmode_path": str(capture / "public" / f"bmode_{i:03d}.npy"),
                            "native_frame_path": str(capture / "privileged" / f"native_{i:03d}.npz"),
                            "reviewed_reference_sha256": ref["reviewed_sha256"], "label_archive_index": len(labels)-1,
                            "image_shape": list(SHAPE), "pixel_spacing_mm": PIXEL_MM,
                            "supported_echo_columns_below_standard_depth": int(fields["target_visibility_mask"][200:].any(axis=0).sum())})
        if labels:
            target = folder / "labels.npz"
            np.savez_compressed(target, **{k: np.stack([v[k] for v in labels]) for k in labels[0]})
            for row in records:
                row.update(label_archive=str(target), label_archive_sha256=digest(target))
            rows.extend(records)
    by_hash = {}
    for row in rows:
        by_hash.setdefault(row["frame_sha256"], row)
    unique = list(by_hash.values())
    for row in unique:
        row["eligible_for_gate"] = True
    measured, checks, count, diversity, status = readiness(
        unique, read_json(ECHO), read_json(args.previous / CASE / "protocol.json"))
    write_json(root / "depth_dataset.json", {"frames": unique, "valid_records": len(rows),
               "visibility": dict(Counter(r["visibility"] for r in unique)), "attempts": attempts,
               "gate": {"measures": measured, "checks": checks, "count": count,
                        "diversity": diversity, "status": status},
               "frozen_M1_run": False})
    if unique:
        csv_table(root / "depth_dataset.csv", unique)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "score"))
    for name in ("previous", "study", "packages", "review"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    (prepare if args.command == "prepare" else score)(args)
