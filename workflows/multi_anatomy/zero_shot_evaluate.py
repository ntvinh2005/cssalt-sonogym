"""Join sealed image-only predictions to the offline target evidence and score each anatomy."""

import argparse
from collections import Counter
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy.spatial import cKDTree
import yaml

from two_stage_navigation.contracts import ultrasound_sha256
from workflows.mbb_direct_sonographic.prepare import digest, read_json, verify, write_json
from workflows.mbb_target_guided.evaluate import capture_records, csv_table, ledger, readiness, result_reason
from workflows.mbb_target_guided.survey import CONVERSION, ECHO, HISTORICAL, family
from workflows.mbb_target_training.data import CATEGORIES
from workflows.mbb_target_training.metrics import average_precision, operating_point
from workflows.mbb_target_verification.live import M1_SHA, RULES_SHA, THRESHOLD

from .zero_shot_labels import label
from .zero_shot_prepare import CASES, HISTORICAL_CAPTURE, read_reference


def safe_stats(values):
    values = np.asarray(values)
    return {"n": len(values), "median": float(np.median(values)) if len(values) else None,
            "p90": float(np.percentile(values, 90)) if len(values) else None}


def summarize(rows, size_filter=False):
    score = np.asarray([r["confidence"] for r in rows], dtype=float)
    category = np.asarray([CATEGORIES.index(r["visibility"]) for r in rows], dtype=int)
    positive = np.isin(category, [2, 3])
    supervised = category <= 3
    distances = np.asarray([r["distance_3d_core_mm"] for r in rows], dtype=float)
    distance2 = np.asarray([r["distance_2d_visible_mm"] for r in rows], dtype=float)
    envelope = np.asarray([r["distance_3d_envelope_mm"] for r in rows], dtype=float)
    extent = np.asarray([r["candidate_extent_mm"] for r in rows])
    operating_score = np.where([r["direct_candidate"] for r in rows], score, -1) if size_filter else score
    accepted = operating_score >= THRESHOLD
    if not rows:
        return None
    result = operating_point(operating_score, category, distances, THRESHOLD)
    if not result["tp"] + result["fp"]:
        result["precision"] = None
    if result["positive_count"] == 0:
        result["f1"] = None
    result.update(
        ap=average_precision(score[supervised], positive[supervised]), frames=len(rows),
        accepted_occluded=int((accepted & (category == 4)).sum()),
        accepted_uncertain=int((accepted & (category == 5)).sum()),
        error_2d_mm=safe_stats(distance2[accepted & positive]),
        error_3d_core_mm=safe_stats(distances[accepted & positive]),
        error_3d_envelope_mm=safe_stats(envelope[accepted & positive]),
        accepted_positive_candidate_extent_mm=safe_stats(extent[accepted & positive]),
    )
    return result


def input_context(args, case, reference=None):
    package = args.packages / case
    label_file = package / "combined_label_map.nii.gz"
    asset = read_json(package / "manifest.json")
    verify(label_file, asset["outputs"]["combined_label_map.nii.gz"])
    bone = [int(k) for k, v in yaml.safe_load(CONVERSION.read_text()).items() if v == 13]
    verify(ECHO, RULES_SHA)
    old = read_json(HISTORICAL_CAPTURE)
    verify(HISTORICAL, old["historical_protocol_sha256"])
    core, uncertainty, reference_record = read_reference(args.review, case)
    if reference is not None:
        verify(reference, read_json(reference.with_name("protocol.json"))["reference_sha256"])
        with np.load(reference, allow_pickle=False) as saved:
            np.testing.assert_array_equal(saved["annotation_core"], core)
            np.testing.assert_array_equal(saved["annotation_uncertainty_region"], uncertainty)
    nii = nib.load(label_file)
    context = core, uncertainty, cKDTree(core), bone, read_json(ECHO), read_json(HISTORICAL)["pilot"]
    return nii, np.asarray(nii.dataobj, dtype=np.uint8), context, reference_record


def label_one(capture, frame, pose, nii, volume, context):
    i = frame["frame_sequence"]
    image = np.load(capture / "public" / f"bmode_{i:03d}.npy", allow_pickle=False)
    if ultrasound_sha256(image) != frame["frame_sha256"]:
        raise ValueError(f"B-mode differs from ledger at frame {i}")
    with np.load(capture / "privileged" / f"native_{i:03d}.npz", allow_pickle=False) as data:
        native = data["human_img_coords"]
    return label(image, native, nii.affine, volume, frame, pose, context)


def smoke_case(args, case):
    folder = args.smoke / case
    capture = folder / "capture"
    smoke = read_json(folder / "smoke_validation.json")
    if not smoke["pass"] or smoke["case_id"] != case:
        raise ValueError(f"Unexpected smoke receipt: {case}")
    nii, volume, context, _ = input_context(args, case)
    output = []
    for f, p in zip(ledger(capture / "public/frames.jsonl"), ledger(capture / "privileged/full_pose_replay.jsonl"),
                    strict=True):
        for key in ("producer_sequence", "acquisition_id", "frame_sequence", "frame_sha256"):
            if f[key] != p[key]:
                raise ValueError("Smoke frame and pose identity mismatch")
        if f["image_valid"]:
            values, _, _ = label_one(capture, f, p, nii, volume, context)
            output.append({"anatomy": case, "frame_sha256": f["frame_sha256"], "frame_sequence": f["frame_sequence"],
                           **values})
    return output


def group_scores(rows):
    names = {f"category_{r['visibility']}" for r in rows}
    names |= {f"orientation_{r['orientation_neighborhood']}" for r in rows}
    names |= {f"plane_family_{r['executed_plane_family']}" for r in rows}
    depths = [r["posterior_tissue_path_proxy_mm"] for r in rows if r["posterior_tissue_path_proxy_mm"] is not None]
    median = float(np.median(depths)) if depths else None
    names |= {"difficult_supervised_negative", "tissue_path_at_or_below_case_median", "tissue_path_above_case_median"}
    subsets = {}
    for key in sorted(names):
        def matches(r):
            d = r["posterior_tissue_path_proxy_mm"]
            return key in {f"category_{r['visibility']}", f"orientation_{r['orientation_neighborhood']}",
                           f"plane_family_{r['executed_plane_family']}"} or (
                key == "difficult_supervised_negative" and r["difficult_supervised_negative"]
            ) or (d is not None and ((key == "tissue_path_at_or_below_case_median" and d <= median)
                                    or (key == "tissue_path_above_case_median" and d > median)))
        subset = [r for r in rows if matches(r)]
        if subset:
            subsets[key] = {"threshold_only": summarize(subset), "with_size_filter": summarize(subset, True)}
    return {"case_median_tissue_path_proxy_mm": median, "subsets": subsets}


def evaluate_episode(args, case, root, seen):
    base = args.study / case
    capture = root / "capture"
    prediction = root / "inference"
    seal = read_json(prediction / "prediction_seal.json")
    if seal["checkpoint_sha256"] != M1_SHA or seal["threshold"] != THRESHOLD:
        raise ValueError("Expected frozen, sealed M1 predictions")
    verify(prediction / "M1.npz", seal["prediction_sha256"])
    verify(prediction / "candidates.json", seal["candidate_sha256"])
    candidates = read_json(prediction / "candidates.json")
    output = root / "evaluation"
    if (output / "results.json").exists():
        prior = read_json(output / "results.json")
        verify(prediction / "prediction_seal.json", prior["prediction_seal_sha256"])
        rows = read_json(output / "frames.json")
        if [r["frame_sha256"] for r in rows] != seal["frame_sha256"]:
            raise ValueError("Cached replay and prediction identities differ")
        if rows:
            verify(output / "labels.npz", rows[0]["label_archive_sha256"])
        for row in rows:
            value = row["frame_sha256"]
            row["duplicate_image_hash"] = value in seen
            row["eligible_for_gate"] = value not in seen
            seen.add(value)
        return prior, rows
    schedule = read_json(root / "primary_manifest.json")
    protocol = read_json(root / "protocol.json")
    verify(root / "protocol.json", schedule["configuration_sha256"])
    verify(root / "survey.json", schedule["survey_sha256"])
    profiles = {r["candidate_id"]: r for r in read_json(root / "survey.json")}
    summary, frames, poses, attempts = capture_records(capture, schedule, digest(root / "primary_manifest.json"))
    eligible = [(f, p) for f, p in zip(frames, poses, strict=True) if f["image_valid"]]
    if [f["frame_sha256"] for f, _ in eligible] != seal["frame_sha256"]:
        raise ValueError("Sealed predictions and captured image ledger disagree")
    nii, volume, context, reference = input_context(args, case, base / "reference.npz")
    _, envelope, tree, _, _, _ = context
    provenance = read_json(base / "reference_and_geometry.json")
    envelope_tree = cKDTree(envelope)
    rows, assets = [], []
    for i, ((f, p), pred) in enumerate(zip(eligible, candidates, strict=True)):
        if any(f[k] != pred[k] for k in ("acquisition_id", "frame_sha256", "frame_sequence")):
            raise ValueError("Prediction identity mismatch")
        evidence, data, (rot, offset) = label_one(capture, f, p, nii, volume, context)
        ras = nib.affines.apply_affine(nii.affine, ((np.asarray(pred["center_robot_base_mm"]) - offset) @ rot) / 1.5)
        supported = np.argwhere(data["target_visibility_mask"])
        distance2 = float(.5 * np.linalg.norm(supported - np.asarray(pred["row_col"]), axis=1).min()) if len(supported) else None
        width = np.asarray(p["human_to_ee_rotation_columns"])[:, 0]
        angle = np.arctan2(width[2], width[0]) % np.pi
        if angle < np.deg2rad(20):
            angle = np.pi - angle
        duplicate = f["frame_sha256"] in seen
        seen.add(f["frame_sha256"])
        control = f["purpose"]
        difficult = evidence["visibility"] in CATEGORIES[:2] and (
            control in {"competing_l4", "in_plane_near_miss", "geometric_occlusion"}
            or evidence["first_visible_L4_columns"] >= 20)
        row = {**f, **evidence, **{k: pred[k] for k in (
            "confidence", "row_col", "center_robot_base_mm", "candidate_extent_mm", "model_detected", "direct_candidate",
        )}, "anatomy": case, "partition": "development", "eligible_for_gate": not duplicate,
            "duplicate_image_hash": duplicate, "label_archive_index": i, "executed_plane_family": family(angle),
            "geometry_echo_disposition": result_reason(evidence),
            "planned_first_hit_columns": profiles[f["candidate_id"]]["potential_first_hit_columns"],
            "distance_2d_visible_mm": distance2, "distance_3d_core_mm": float(tree.query(ras)[0]),
            "distance_3d_envelope_mm": float(envelope_tree.query(ras)[0]),
            "candidate_center_ct_RAS_mm": ras.tolist(), "difficult_supervised_negative": difficult,
            "native_frame_path": str(capture / "privileged" / f"native_{f['frame_sequence']:03d}.npz"),
            "reviewed_reference_sha256": reference["reviewed_sha256"],
            "reference_npz_sha256": protocol["reference_sha256"],
            "processed_segmentation_sha256": provenance["processed_labels_sha256"],
            "patient_package_manifest_sha256": digest(args.packages / case / "manifest.json"),
            "source_ct_sha256": provenance["native_CT_sha256"],
            "dataset_session_id": f"{case}-{f['seed']}",
            "dataset_acquisition_id": f"{case}-{f['seed']}:{f['acquisition_id']}",
            "public_bmode_path": str(capture / "public" / f"bmode_{f['frame_sequence']:03d}.npy"),
            "inference_archive": str(prediction / "M1.npz"),
            "inference_archive_index": i,
            "capture_directory": str(capture)}
        rows.append(row)
        assets.append(data)
    output = root / "evaluation"
    output.mkdir(exist_ok=False)
    if assets:
        np.savez_compressed(output / "labels.npz", **{
            k: np.stack([a[k] for a in assets]) for k in assets[0]
        })
        sha = digest(output / "labels.npz")
        for row in rows:
            row["label_archive"] = str(output / "labels.npz")
            row["label_archive_sha256"] = sha
            row["heatmap_array_key"] = "target_heatmap"
            row["valid_mask_array_key"] = "valid_target_supervision_mask"
            row["uncertainty_array_key"] = "target_uncertainty_mask"
    result = {
        "capture": summary, "attempt_dispositions": attempts, "reference": reference,
        "prediction_seal_sha256": digest(prediction / "prediction_seal.json"),
    }
    write_json(output / "frames.json", rows)
    csv_table(output / "frames.csv", rows)
    write_json(output / "results.json", result)
    return result, rows


def evaluate_case(args, case, seen):
    base = args.study / case
    episodes, all_rows = {}, []
    roots = (("primary", base), ("continuation", base / "continuation"),
             ("conservative", base / "conservative"))
    for mode, root in roots:
        if (root / "inference/prediction_seal.json").exists():
            try:
                item, rows = evaluate_episode(args, case, root, seen)
                episodes[mode] = item
                all_rows.extend(rows)
            except (AssertionError, ValueError, OSError, RuntimeError) as exc:
                import traceback
                episodes[mode] = {"status": "SCORING_FAILED", "reason": str(exc),
                                  "traceback": traceback.format_exc()}
        elif (root / "capture/capture_summary.json").exists():
            episodes[mode] = {"status": "NO_SEALED_PREDICTIONS",
                              "capture": read_json(root / "capture/capture_summary.json")}
    if not all_rows:
        return {"status": "NO_SCORED_FRESH_FRAMES", "episodes": episodes}, []
    protocol = read_json(base / "protocol.json")
    measures, checks, count, diversity, status = readiness(all_rows, read_json(ECHO), protocol)
    unique = [r for r in all_rows if r["eligible_for_gate"]]
    result = {
        "episodes": episodes, "unique_valid_frames": len(unique),
        "duplicate_frames": len(all_rows) - len(unique),
        "categories": dict(Counter(r["visibility"] for r in unique)),
        "funnel": {"survey": read_json(base / "survey_summary.json"),
                   "attempted": sum(e.get("capture", {}).get("attempted", 0) for e in episodes.values()),
                   "executed_with_valid_B_mode": len(all_rows),
                   "actual_in_plane": sum(bool(r["in_plane_core_samples"]) for r in unique),
                   "actual_in_fov": sum(bool(r["geometric_core_columns"]) for r in unique),
                   "actual_at_least_three_first_hits": sum(r["first_visible_core_candidate_columns"] >= 3 for r in unique)},
        "dataset_gate": {"measures": measures, "checks": checks, "count": count,
                         "diversity": diversity, "status": status},
        "threshold_only": summarize(unique), "with_size_filter": summarize(unique, True),
        "stratified": group_scores(unique),
    }
    destination = args.results / case
    destination.mkdir(exist_ok=True)
    write_json(destination / "scored_frames.json", all_rows)
    csv_table(destination / "scored_frames.csv", all_rows)
    write_json(destination / "case_results.json", result)
    return result, all_rows


def macro(cases, mode):
    entries = [v[mode] for v in cases.values() if v.get(mode)]
    rates = ("ap", "precision", "recall", "f1", "fpr", "abstention",
             "fraction_positive_within_2mm", "fraction_positive_within_5mm")
    result = {}
    for key in rates:
        values = [r[key] for r in entries if r[key] is not None]
        result[key] = {"mean": float(np.mean(values)) if values else None, "contributing_patients": len(values)}
    values = [r["error_3d_core_mm"]["median"] for r in entries if r["error_3d_core_mm"]["n"]]
    result["mean_of_patient_median_3d_core_mm"] = {"mean": float(np.mean(values)) if values else None,
                                                  "contributing_patients": len(values)}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("study", "packages", "smoke", "review"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--results", type=Path)
    args = parser.parse_args()
    args.results = args.results or args.study
    args.results.mkdir(exist_ok=True)
    smoke = [row for case in CASES for row in smoke_case(args, case)]
    counts = Counter(r["visibility"] for r in smoke)
    if counts != {"TARGET_OUT_OF_PLANE": 37, "TARGET_OUT_OF_FOV": 1}:
        raise ValueError(f"Unexpected historical smoke replay: {counts}")
    write_json(args.results / "historical_smoke_replay.json", {"counts": dict(counts), "frames": smoke})
    seen = {r["frame_sha256"] for r in smoke}
    cases, dataset = {}, []
    for case in CASES:
        try:
            cases[case], rows = evaluate_case(args, case, seen)
            dataset.extend(rows)
        except (AssertionError, ValueError, OSError, RuntimeError) as exc:
            import traceback
            cases[case] = {"status": "SCORING_FAILED", "reason": str(exc), "traceback": traceback.format_exc()}
        print(case, cases[case].get("categories", cases[case].get("status")), flush=True)
    unique = [r for r in dataset if r["eligible_for_gate"]]
    for row in dataset:
        row["available_for_future_training"] = False
        row["cohort_role"] = "cross-anatomy development zero-shot"
    write_json(args.results / "dataset_manifest.json", {
        "scope": "development zero-shot evidence with AI-reviewed provisional regions",
        "dataset_format_version": 1, "fitting_executed": False,
        "source": "TotalSegmentator v2.0.1 small (Zenodo 10047263)", "frames": dataset})
    write_json(args.results / "zero_shot_results.json", {
        "cases": cases, "total_valid_frame_records": len(dataset), "total_unique_valid_frames": len(unique),
        "categories": dict(Counter(r["visibility"] for r in unique)),
        "pooled_threshold_only": summarize(unique), "pooled_with_size_filter": summarize(unique, True),
        "macro_threshold_only": macro(cases, "threshold_only"), "macro_with_size_filter": macro(cases, "with_size_filter"),
    })


if __name__ == "__main__":
    main()
