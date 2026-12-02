"""Audit checkpoint ancestry, numerical parity and first-interface localization errors."""

import argparse
from collections import Counter
import csv
from pathlib import Path

import nibabel as nib
import numpy as np
import yaml

from two_stage_navigation.sonoanatomy_labels import first_bone_surface
from two_stage_navigation.ultrasound_plane_geometry import sample_label_image
from workflows.mbb_direct_sonographic.prepare import digest, read_json, verify, write_json
from workflows.mbb_target_guided.survey import CONVERSION
from .zero_shot_prepare import CASES


def prior_sources(args, frames):
    new = {f["frame_sha256"] for f in frames}
    split = args.training / "split/split.json"
    m1 = read_json(split)["partitions"]["train"]
    with args.parent_manifest.open() as source:
        parent = list(csv.DictReader(source))
    t4 = read_json(args.t4_manifest)
    check = {
        "M1_fitting": (split, m1, {r["anatomy"] for r in m1}, ("frame_sha256",)),
        "T4_pretraining": (args.t4_manifest, t4, {r["anatomy"] for r in t4},
                           ("image_sha256", "training_image_sha256")),
        "parent_L5_segmentation": (args.parent_manifest, parent,
                                   {"s0010"} if all("s0010" in r["source_root"] for r in parent) else set(),
                                   ("frame_sha256",)),
    }
    report = {}
    for name, (path, rows, subjects, fields) in check.items():
        hashes = {r[field] for r in rows for field in fields if r.get(field)}
        report[name] = {"manifest": str(path), "sha256": digest(path), "rows": len(rows),
                        "rows_with_any_image_hash": sum(any(r.get(k) for k in fields) for r in rows),
                        "documented_subjects": sorted(subjects), "exact_new_frame_hash_overlap": len(hashes & new),
                        "documented_subject_overlap": sorted(subjects & set(CASES))}
    return report


def compare_historical(args):
    folder = args.study / "historical_parity"
    old = args.training / "evaluation_verified/prospective"
    receipt = read_json(folder / "prediction_seal.json")
    previous = read_json(old / "prediction_seal.json")
    verify(old / "M1_original.npz", previous["predictions"]["M1_original.npz"])
    verify(folder / "M1.npz", receipt["prediction_sha256"])
    if previous["frame_sha256"] != receipt["frame_sha256"]:
        raise ValueError("Historical replay frame identities differ")
    with np.load(old / "M1_original.npz", allow_pickle=False) as reference, np.load(
        folder / "M1.npz", allow_pickle=False
    ) as replay:
        delta = {f"{key}_maximum_abs_difference": float(np.max(np.abs(
            reference[key].astype(float) - replay[key].astype(float)))) for key in ("score", "rc", "extent_mm", "heatmaps")}
    return {"frames": len(receipt["frame_sha256"]), **delta}


def inspect_detection(folder, case, rows):
    bone = [int(k) for k, v in yaml.safe_load(CONVERSION.read_text()).items() if v == 13]
    volume = np.asarray(nib.load(folder / case / "combined_label_map.nii.gz").dataobj, dtype=np.uint8)
    results = []
    for row in rows:
        if not row["model_detected"]:
            continue
        with np.load(row["native_frame_path"], allow_pickle=False) as record:
            native = record["human_img_coords"]
        raw = sample_label_image(volume=volume, coordinates_index=native, width=150, depth=200)
        first = first_bone_surface(raw, bone)
        r, c = row["row_col"]
        col = int(round(c))
        exact = np.where(first[:, col])[0]
        steps = first.argmax(axis=0)
        limits = first.any(axis=0)
        nearest = np.flatnonzero(limits)
        if len(nearest):
            at = int(nearest[np.argmin(np.hypot(r-steps[nearest], c-nearest))])
            value = int(raw[steps[at], at])
            distance = float(.5*np.hypot(r-steps[at], c-at))
        else:
            value, distance = None, None
        results.append({
            "session_id": row["dataset_session_id"], "frame_sequence": row["frame_sequence"],
            "visibility": row["visibility"], "confidence": row["confidence"],
            "distance_to_provisional_core_mm": row["distance_3d_core_mm"],
            "nearest_first_interface_label": value, "nearest_first_interface_distance_in_image_mm": distance,
            "same_column_first_interface_label": int(raw[exact[0], col]) if len(exact) else None,
            "same_column_first_interface_absolute_depth_difference_mm": float(.5*abs(r-exact[0])) if len(exact) else None,
        })
    return results


def calibration_summary(rows):
    return {
        "frames": len(rows),
        "max_native_lattice_error_mm": max(row["max_native_lattice_error_mm"] for row in rows),
        "max_base_calibration_error_mm": max(row["max_base_calibration_error_mm"] for row in rows),
        "max_achieved_tracking_error_mm": max(row["tracking_error_mm"] for row in rows),
        "max_achieved_tracking_error_deg": max(row["tracking_error_deg"] for row in rows),
    } if rows else {"frames": 0}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("study", "results", "packages", "training", "t4-manifest", "parent-manifest"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    args = parser.parse_args()
    frames = read_json(args.results / "dataset_manifest.json")["frames"]
    cases = {case: [r for r in frames if r["anatomy"] == case] for case in CASES}
    report = {
        "pretraining_identity": prior_sources(args, frames),
        "alias_limit": "Exact checks and documented historical IDs cannot exclude unresolved cross-release aliases.",
        "historical_s0010_numerical_parity": compare_historical(args) if
        (args.study / "historical_parity/prediction_seal.json").exists() else None,
        "actual_pose_calibration": {case: calibration_summary(rows) for case, rows in cases.items()},
        "detected_frame_interface_diagnostics": {
            case: inspect_detection(args.packages, case, rows) for case, rows in cases.items()},
        "new_seeds": dict(Counter(r["seed"] for r in frames)),
    }
    write_json(args.results / "integrity_and_error_audit.json", report)


if __name__ == "__main__":
    main()
