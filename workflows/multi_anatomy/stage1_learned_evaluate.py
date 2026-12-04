"""Evaluate sealed R4 outputs on the same reconstructed surfaces as R3."""

import argparse
from pathlib import Path

import nibabel as nib
import numpy as np
import yaml

from run_stage1_confirmation import file_sha256, read_json, validate_seal, write_json
from .stage1_learned_labels import BASELINE, PROTOCOL
from .stage1_learned_surface import classify, curve, performance, ratio
from .stage1_multilane_actor import public_frames
from .stage1_multilane_clouds import fuse, image_points, read_cloud, stack, subset
from .stage1_multilane_evaluate import LEVELS, SOURCE_MAP, coverage, describe, exterior_faces, face_distances


def matched_geometry(cloud, refs, radius):
    xyz = cloud["xyz_mm"]
    return {
        "coverage_geometric": coverage(xyz, refs["R1"]["xyz_mm"], radius),
        "coverage_echo_supported": coverage(xyz, refs["R2"]["xyz_mm"], radius),
        "coverage_whole_ct_S1_L5_L4": coverage(xyz, refs["CT"]["xyz_mm"], radius),
        "per_level": {level: {kind: coverage(xyz, refs[arm]["xyz_mm"][refs[arm]["level"] == code], radius)
                              for kind, arm in [("full_reference", "CT"), ("geometric", "R1"), ("echo_supported", "R2")]}
                      for level, code in LEVELS.items()},
    }


def depth_and_confidence(target, row, confidence, none, threshold, cfg):
    positive, negative, accepted, err = classify(target, row, confidence, none, threshold, cfg)
    edges = [0, 20, 40, 60, 80, 100]
    summary = []
    for lo, hi in zip(edges, edges[1:]):
        t_mm, p_mm = target*cfg["spacing_mm"], row*cfg["spacing_mm"]
        actual = positive & (t_mm >= lo) & (t_mm < hi)
        predicted = accepted & (p_mm >= lo) & (p_mm < hi)
        tp = accepted & positive & (err <= cfg["matching_mm"])
        summary.append({"depth_mm": [lo, hi], "positive": int(actual.sum()),
                        "matched_positive": int((tp & actual).sum()), "accepted": int(predicted.sum()),
                        "false_detections_negative": int((predicted & negative).sum()),
                        "false_detections_wrong_depth": int((predicted & positive & ~tp).sum()),
                        "accepted_ignored": int((predicted & ~positive & ~negative).sum())})
    hist = {}
    for state, mask in {"positive": positive, "negative": negative, "ignore": ~(positive | negative)}.items():
        hist[state] = {name: np.histogram(score[mask], bins=np.linspace(0, 1, 21))[0].tolist()
                       for name, score in {"depth_mass": confidence, "none": none}.items()}
    return summary, hist


def geometry_distance(cloud, rotation, translation, xyz_native, dims):
    return face_distances((cloud["xyz_mm"]-translation) @ rotation, xyz_native, dims)


def evaluate_case(source, study, fold, case, cfg, *, data_dir=None, model=None,
                  frozen_training_data=None, arm="R4", diagnostics=True):
    data_dir, output = data_dir or study / "data", study / "evaluation" / case
    actor = study / "actor" / case
    model = model or study / "folds" / fold
    baseline = read_json(BASELINE)
    radius = baseline["coverage_radius_mm"]
    outlier = baseline["outlier_distance_mm"]
    output.mkdir(parents=True, exist_ok=True)
    truth_hash = validate_seal(data_dir / "dataset.json")
    manifest = read_json(data_dir / "dataset.json")
    entry = manifest["cases"][case]
    validate_seal(model / "frozen.json")
    validate_seal(actor / "actor.json")
    model_receipt, actor_receipt = read_json(model / "frozen.json"), read_json(actor / "actor.json")
    anatomy = cfg.get("session_anatomies", {}).get(case, case)
    if frozen_training_data is not None:
        truth_hash = validate_seal(frozen_training_data / "dataset.json")
    if ((frozen_training_data is None and model_receipt["held_out"] != anatomy)
            or anatomy in model_receipt["training_side"]
            or actor_receipt["model_seal_sha256"] != file_sha256(model / "frozen.json")
            or actor_receipt["held_out"] != case or model_receipt["dataset_manifest_sha256"] != truth_hash
            or file_sha256(model / "checkpoint.pt") != model_receipt["checkpoint_sha256"]
            or file_sha256(data_dir / f"{case}.npz") != entry["dataset_sha256"]):
        raise ValueError("actor, fold or archived supervision provenance differs")
    for name, digest in actor_receipt["files"].items():
        if file_sha256(actor / name) != digest:
            raise ValueError(f"actor artifact changed: {name}")
    for name in ("frames", "ultrasound"):
        field = f"public_{name}_sha256"
        if actor_receipt[field] != entry["source_actor"][field]:
            raise ValueError("R3 and R4 input archives differ")
    with (np.load(data_dir / f"{case}.npz", allow_pickle=False) as data,
          np.load(actor / "columns.npz", allow_pickle=False) as pred):
        if not (np.array_equal(data["frame"], pred["frame"]) and
                np.array_equal(data["image_sha256"], pred["image_sha256"])):
            raise ValueError("R4 prediction frame identities differ")
        target, frames, lanes = data["target"], data["frame"], data["lane"]
        rows, mass, none = pred["row"], pred["confidence"], pred["none"]
    original = source / "clouds" / case
    raw3 = read_cloud(original / "actor/R3_raw.npz")
    raw4 = read_cloud(actor / f"{arm}_raw.npz")
    r3_rows = np.full(target.shape, -1, dtype=np.int16)
    r3_rows[np.searchsorted(frames, raw3["frame"]), raw3["pixel_col"]] = raw3["pixel_row"]
    r3_accept = (r3_rows >= 0).astype(float)
    threshold = model_receipt["threshold"]
    r4_flags = (mass >= threshold) & (mass > none)
    if (not np.array_equal(raw4["frame"], np.repeat(frames, r4_flags.sum(1))) or
            not np.array_equal(raw4["pixel_col"], np.nonzero(r4_flags)[1]) or
            not np.array_equal(raw4["pixel_row"], rows[r4_flags]) or
            not np.array_equal(raw4["lane"], np.repeat(lanes, r4_flags.sum(1)))):
        raise ValueError("projected R4 point provenance differs from accepted columns")
    original_metrics_file = original / "evaluator/metrics.json"
    if file_sha256(original_metrics_file) != entry["evaluator_metrics_sha256"]:
        raise ValueError("baseline evaluator changed")
    original_metrics = read_json(original_metrics_file)
    for name, digest in entry["oracle_files_sha256"].items():
        if file_sha256(original / "evaluator" / name) != digest:
            raise ValueError("reference denominator changed")
    for name in ("R3_raw.npz", "R3_fused.npz"):
        if file_sha256(original / "actor" / name) != entry["source_actor"]["files"][name]:
            raise ValueError("baseline cloud changed")
    refs = {arm: read_cloud(original / "evaluator" / name) for arm, name in
            {"R1": "R1_fused.npz", "R2": "R2_fused.npz", "CT": "ct_reference_surface.npz"}.items()}
    audit_file = source / "prepared/boundary_audit.json"
    if validate_seal(audit_file) != manifest["boundary_audit_sha256"] or file_sha256(SOURCE_MAP) != manifest["label_conversion_sha256"]:
        raise ValueError("native reference configuration changed")
    native = Path(read_json(audit_file)[case]["native_label"])
    if file_sha256(native) != entry["reference_sha256"]:
        raise ValueError("native reference changed")
    volume = np.asarray(nib.load(native).dataobj, dtype=np.uint8)
    bone = [int(k) for k, v in yaml.safe_load(SOURCE_MAP.read_text()).items() if int(v) == 13]
    xyz_native, dims, native_levels = exterior_faces(volume, np.isin(volume, bone))
    rotation = np.asarray(original_metrics["native_to_base_rotation"])
    translation = np.asarray(original_metrics["native_to_base_translation_mm"])
    ct_points, ct_levels = [], []
    for code in LEVELS.values():
        faces = xyz_native[native_levels == code]
        voxel = np.unique(np.floor(faces/cfg["voxel_mm"]).astype(int), axis=0, return_index=True)[1]
        ct_points.append(faces[voxel] @ rotation.T + translation)
        ct_levels.append(np.full(len(voxel), code))
    if (not np.allclose(refs["CT"]["xyz_mm"], np.concatenate(ct_points), atol=.0001, rtol=0)
            or not np.array_equal(refs["CT"]["level"], np.concatenate(ct_levels))):
        raise ValueError("archived whole-CT reference differs from native surface sampling")
    geometry = {}
    for name, raw in [("R3", raw3), (arm, raw4)]:
        directory = original / "actor" if name == "R3" else actor
        fused = read_cloud(directory / f"{name}_fused.npz")
        for label, points in [("raw", raw), ("fused", fused)]:
            d = geometry_distance(points, rotation, translation, xyz_native, dims)
            np.save(output / f"{name}_{label}_surface_error_mm.npy", d)
            geometry[f"{name}_{label}"] = {**describe(d, outlier), **matched_geometry(points, refs, radius)}
            if name == "R3" and label == "fused":
                previous = original_metrics["arms"]["R3"]
                if (not np.isclose(geometry[f"{name}_{label}"]["median_mm"], previous["error"]["median_mm"], atol=1e-8, rtol=0)
                        or geometry[f"{name}_{label}"]["coverage_echo_supported"] != previous["coverage_echo_supported"]):
                    raise ValueError("historical R3 geometry metrics did not reproduce")
            if name == arm:
                high = points["score"] >= .90
                geometry[f"{name}_{label}"]["high_confidence"] = {
                    "score_at_least": .90, "points": int(high.sum()), "outliers": int((high & (d > outlier)).sum())}
            shallow = points["pixel_row"]*cfg["spacing_mm"] < 30
            geometry[f"{name}_{label}"]["shallow_outliers"] = {
                "cutoff_depth_mm": 30, "count": int((shallow & (d > outlier)).sum()),
                "total_shallow": int(shallow.sum()), "total_points": len(d),
                "per_raster_column": ratio((shallow & (d > outlier)).sum(), target.size)}
    sweep = []
    if diagnostics:
        # Reproject threshold sweeps from every predicted public pixel with its original snapshot.
        public = source / "acquisitions" / f"{case}_raster" / "public"
        dense = stack([image_points(snap, rows[i], np.arange(target.shape[1]), mass[i], meta)
                       for i, (meta, _, snap) in enumerate(item for item in public_frames(public) if "lane_id" in item[0])])
        for t in sorted(set([0., .10, .20, .30, .40, .50, .60, .75, .90, threshold])):
            keep = ((mass >= t) & (mass > none)).ravel()
            cloud = fuse(subset(dense, keep), cfg["voxel_mm"])
            d = geometry_distance(cloud, rotation, translation, xyz_native, dims)
            sweep.append({"threshold": t, "coverage_echo_supported": coverage(cloud["xyz_mm"], refs["R2"]["xyz_mm"], radius),
                          "number_fused": len(d), "outlier_fraction": ratio((d > outlier).sum(), len(d))})
    depth, confidence = depth_and_confidence(target, rows, mass, none, threshold, cfg)
    r3_depth, _ = depth_and_confidence(target, r3_rows, r3_accept, 1-r3_accept, .5, cfg)
    positive, negative, accepted, errors = classify(target, rows, mass, none, threshold, cfg)
    high_error = accepted & (mass >= .90) & (negative | (positive & (errors > cfg["matching_mm"])))
    results = {
        "case": case, "anatomy": anatomy, "fold": fold, "matched_frames": len(frames), "labelled_columns": int(target.size),
        "calibration_threshold": threshold, "checkpoint_sha256": model_receipt["checkpoint_sha256"],
        "actor_seal_sha256": file_sha256(actor / "actor.json"),
        "coverage_radius_mm": radius, "outlier_distance_mm": outlier,
        "whole_ct_reference_sha256": file_sha256(original / "evaluator/ct_reference_surface.npz"),
        "column_metrics": {"R3": performance(target, r3_rows, r3_accept, 1-r3_accept, .5, cfg),
                           arm: performance(target, rows, mass, none, threshold, cfg)},
        f"R3_{arm}_geometry": geometry,
        f"{arm}_held_out_pr_curve_descriptive_only": curve(target, rows, mass, none, np.linspace(0, 1, 101), cfg) if diagnostics else [],
        "high_confidence_incorrect_supervised_columns": int(high_error.sum()),
        f"{arm}_held_out_geometry_tradeoff_descriptive_only": sweep, "confidence_histogram": confidence,
        "depth_strata": {"R3": r3_depth, arm: depth},
        "acquisition": {k: original_metrics["archived_capture"].get(k) for k in
                        ("completed_lanes", "planned_lanes", "raster_failures", "valid_raster_samples", "lanes_with_observations")},
    }
    write_json(output / "metrics.json", results)
    print(case, results["column_metrics"][arm], flush=True)


if __name__ == "__main__":
    ps = argparse.ArgumentParser(description=__doc__)
    ps.add_argument("source", type=Path)
    ps.add_argument("study", type=Path)
    ps.add_argument("--fold", choices=["F1", "F2", "F3"])
    a = ps.parse_args()
    cfg = read_json(PROTOCOL)
    for fold, case in cfg["folds"].items():
        if (not a.fold or a.fold == fold) and (a.study / "actor" / case / "actor.sha256").is_file():
            evaluate_case(a.source, a.study, fold, case, cfg)
