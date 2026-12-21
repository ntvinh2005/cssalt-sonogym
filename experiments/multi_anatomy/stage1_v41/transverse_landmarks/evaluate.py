"""Score local and global landmark predictions on held anatomies and fixed E0 support."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d, maximum_filter
from scipy.optimize import linear_sum_assignment
from scipy.signal import find_peaks
from scipy.spatial import cKDTree

from experiments.multi_anatomy.stage1_v39.structure.archives import arrays, score, verified, verified_arrays
from experiments.multi_anatomy.stage1_v40.global_vertebra.cache import write
from experiments.multi_anatomy.stage1_v40.global_vertebra.evaluate import bootstrap, group_positions, measured_numbering, write_csv
from experiments.multi_anatomy.stage1_v41.volumetric_instances.evaluate import actor_metadata, fit_prior, metric_row
from workflows.multi_anatomy.v36_surface import V17
from .observations import ROLE_NAMES, SPACING_MM, actor_views, targets

LANDMARK_THRESH = .45
CORONAL_THRESH = .40
LOCAL_THRESH = .40
JOINT_THRESH = .38
LOCAL_MATCH_MM = 4.5
CENTER_MATCH_MM = 8.
SEPARATION_MM = 18.


def local_candidates(layer, plane):
    proposals = []
    for cls in range(len(ROLE_NAMES)):
        field = layer[cls].astype(np.float32)
        maxima = (field == maximum_filter(field, size=7)) & (field >= LANDMARK_THRESH)
        found = np.argwhere(maxima)
        strength = field[maxima]
        admitted = []
        for idx in np.argsort(-strength, kind="stable"):
            point = found[idx]
            if all(np.linalg.norm(point - other) >= 4 for other in admitted):
                admitted.append(point)
                proposals.append((int(plane), cls, int(point[0]), int(point[1]), float(strength[idx])))
                if len(admitted) == 4:
                    break
    return np.array(proposals, dtype=np.float32).reshape(-1, 5)


def information(actor, maps):
    selected = [local_candidates(layer, plane) for plane, layer in zip(maps["planes"], maps["transverse"], strict=True)]
    points = np.concatenate(selected) if len(selected) else np.empty((0, 5), np.float32)
    qualified_geometry = np.isin(actor["part"], range(3))
    x_axis = np.arange(maps["coronal"].shape[0])
    local_evidence = np.zeros((3, len(x_axis)), dtype=np.float32)
    if qualified_geometry.any() and len(points):
        xyz = actor["origin_mm"] + SPACING_MM * points[:, [0, 2, 3]]
        distance, _ = cKDTree(actor["xyz"][qualified_geometry]).query(xyz, k=1)
        q = points[distance <= LOCAL_MATCH_MM]
        np.maximum.at(local_evidence, (q[:, 1].astype(int), q[:, 0].astype(int)), q[:, 4])
    interp = np.stack([np.interp(x_axis, maps["planes"], cls[maps["planes"]], left=0, right=0)
                       for cls in local_evidence])
    local = gaussian_filter1d(.65*interp[2] + .35*np.maximum(interp[0], interp[1]), 1.5)
    coronal = gaussian_filter1d(maps["coronal"].astype(np.float32).max(axis=1), 1.5)
    joint = .7*coronal + .3*local
    peaks = {}
    for name, line, cutoff in (("coronal", coronal, CORONAL_THRESH), ("transverse", local, LOCAL_THRESH),
                               ("joint", joint, JOINT_THRESH)):
        indexes, _ = find_peaks(line, height=cutoff, distance=int(SEPARATION_MM/SPACING_MM), prominence=.07)
        peaks[name] = actor["origin_mm"][0] + SPACING_MM*indexes
    return points, peaks


def map_points(actor, centers, prior):
    group = group_positions(actor["xyz"], actor["part"], centers, [], .68 * prior["spacing"], prior["part_offset"])
    anchor = float(actor["anchor_xyz_world"][0]) if bool(actor["anchor_valid"]) else np.nan
    numbering = measured_numbering(centers, anchor, float(actor["anchor_uncertainty_mm"]), prior)
    levels = np.r_[numbering, 0][group]
    return group, levels


def matches(a, b, threshold, axis=False):
    a = np.asarray(a)
    b = np.asarray(b)
    if not a.shape[0] or not b.shape[0]:
        return np.empty(0)
    cost = np.abs(a[:, None]-b[None]) if axis else np.linalg.norm(a[:, None] - b[None], axis=2)
    i, j = linear_sum_assignment(np.where(cost <= threshold, cost, 1e4))
    pairs = cost[i, j]
    if not axis:
        pairs = pairs * SPACING_MM
        threshold *= SPACING_MM
    return pairs[pairs <= threshold]


def local_score(predicted, target, planes):
    result = {name: {"predicted_in_qualified_support": 0, "unknown_support_predictions": 0,
                     "reference": 0, "matched": 0, "matched_error_mm": []} for name in ROLE_NAMES}
    for i, plane in enumerate(planes):
        ref = target["landmark_points"][i]
        candidate = predicted[predicted[:, 0] == plane]
        for role, name in enumerate(ROLE_NAMES):
            pred = candidate[candidate[:, 1] == role][:, 2:4].astype(int)
            truth = ref[ref[:, 0] == role][:, 1:]
            supported = target["transverse_mask"][i, 0, pred[:, 0], pred[:, 1]]
            errors = matches(pred[supported], truth, LOCAL_MATCH_MM/SPACING_MM)
            group = result[name]
            group["predicted_in_qualified_support"] += int(supported.sum())
            group["unknown_support_predictions"] += int((~supported).sum())
            group["reference"] += len(truth)
            group["matched"] += len(errors)
            group["matched_error_mm"].extend(errors.tolist())
    return result


def aggregate_detection(rows):
    result = {}
    for arm in sorted({r["arm"] for r in rows}):
        for role in sorted({r["role"] for r in rows if r["arm"] == arm}):
            cut = [r for r in rows if r["arm"] == arm and r["role"] == role]
            totals = {key: sum(row[key] for row in cut) for key in (
                "predicted_in_qualified_support", "unknown_support_predictions", "reference", "matched")}
            errors = [x for row in cut for x in row["matched_error_mm"]]
            totals["precision"] = totals["matched"] / max(1, totals["predicted_in_qualified_support"])
            totals["recall"] = totals["matched"] / max(1, totals["reference"])
            totals["median_error_mm"] = float(np.median(errors)) if errors else None
            totals["p95_error_mm"] = float(np.quantile(errors, .95)) if errors else None
            result.setdefault(arm, {})[role] = totals
    return result


def run(cache, fit_path, legacy, historical, output):
    if (output / "summary.json").exists():
        raise FileExistsError("Choose a new output folder to rescore a B5 variant")
    output.mkdir(parents=True, exist_ok=True)
    (output / "maps").mkdir(exist_ok=True)
    manifest = json.loads((cache / "actor_manifest.json").read_text())["cases"]
    labels = json.loads((cache / "supervision_manifest.json").read_text())["cases"]
    folds = json.loads((cache / "folds.json").read_text())
    legacy_rows = []
    all_results, detection = [], []
    for fold in folds:
        fit0, fit1 = (fit_path / f"consistency-{weight:.2f}" for weight in (0., .10))
        train0, train1 = (json.loads((root/f"fold-{fold['fold']}"/"receipt.json").read_text()) for root in (fit0, fit1))
        if train0["fold"] != fold or train1["fold"] != fold:
            raise ValueError("B5 held membership differs from the canonical folds")
        previous = json.loads((legacy / f"fold-{fold['fold']}_receipt.json").read_text())
        if previous["fold"] != fold:
            raise ValueError("V40 C2R coronal comparison fold mismatch")
        old_lock = {row["case"]: row["sha256"] for row in previous["held"]}
        prior = fit_prior(cache, fold["fit"])
        for case in fold["test"]:
            case_path = cache / "actor" / f"{case}.npz"
            verified(case_path, manifest[case]["actor_sha256"])
            actor = actor_metadata(case_path)
            zero, consistent = (root / "held" / f"{case}.npz" for root in (fit0, fit1))
            for receipt, path in ((train0, zero), (train1, consistent)):
                verified(path, receipt["held"][case])
            maps0, maps1 = arrays(zero), arrays(consistent)
            points0, peaks0 = information(actor, maps0)
            points1, peaks1 = information(actor, maps1)
            legacy_path = legacy / "held" / f"{case}.npz"
            verified(legacy_path, old_lock[case])
            old = arrays(legacy_path)["centers_mm"]
            centers = {
                "B5.0_V40_C2R_coronal": old,
                "B5.1_new_coronal": peaks0["coronal"],
                "B5.2_transverse_SHN": peaks0["transverse"],
                "B5.3_joint": peaks0["joint"],
                "B5.4_consistency_joint": peaks1["joint"],
            }
            estimates = {arm: map_points(actor, center, prior) for arm, center in centers.items()}
            saved = {}
            for arm, (group, level) in estimates.items():
                saved[arm + "_anonymous"] = group
                saved[arm + "_absolute"] = level
                saved[arm + "_centers_mm"] = centers[arm]
            np.savez_compressed(output / "maps" / f"{case}.npz", **saved,
                                landmarks_SHN=points0, landmarks_consistency=points1)
            # Qualification and fixed-domain references are evaluator-only.
            reference, _ = verified_arrays(historical / V17 / "evaluation" / f"{case}.npz", "reference_sha256")
            path = cache / "supervision" / f"{case}.npz"
            verified(path, labels[case]["supervision_sha256"])
            label = arrays(path)
            index = label["fixed_index"]
            np.testing.assert_array_equal(index, reference["E0_fixed_index"])
            np.testing.assert_array_equal(actor["vertex"], reference["E0_vertex_index"])
            _, _, baseline = score(actor, actor["incumbent_levels"], index, reference)
            _, coronal, transverse, plane = actor_views(case_path, manifest[case]["actor_sha256"])
            truth = targets(actor, label, coronal, transverse, plane)
            np.testing.assert_array_equal(plane, maps0["planes"])
            np.testing.assert_array_equal(plane, maps1["planes"])
            truth_x = actor["origin_mm"][0] + truth["centers"][:, 0]*SPACING_MM
            for arm, (group, level) in estimates.items():
                all_results.append(metric_row(case, fold["fold"], manifest[case]["cohort"], arm, actor,
                                               group, level, reference, index, baseline, 0.))
                errors = matches(centers[arm], truth_x, CENTER_MATCH_MM, axis=True)
                detection.append({"case": case, "arm": arm, "role": "anonymous_center",
                                  "predicted_in_qualified_support": len(centers[arm]), "reference": len(truth_x),
                                  "unknown_support_predictions": 0, "matched": len(errors), "matched_error_mm": errors.tolist()})
            for arm, points in (("B5.2_transverse_SHN", points0), ("B5.4_consistency_joint", points1)):
                for role, counts in local_score(points, truth, plane).items():
                    detection.append({"case": case, "arm": arm, "role": role, **counts})
            print("B5", fold["fold"], case, [row["lumbar_joint"] for row in all_results[-5:]], flush=True)
    structural = {}
    for arm in sorted({row["arm"] for row in all_results}):
        rows = [row for row in all_results if row["arm"] == arm]
        result = bootstrap(rows)
        assert len(rows) == 44 and result["denominator"] == 28138
        for key in ("full_joint", "full_den", "iou_50", "iou_75", "native_joint", "native_den",
                    "instance_reference", "instance_predicted", "matched_lumbar_abstained", "split", "merge",
                    "v34_lumbar", "damaged_full", "v34_full", "measured_fixed_seen_lumbar"):
            result[key] = sum(row[key] for row in rows)
        result["preserved_lumbar"] = 1. - result["damaged"]/result["v34_lumbar"]
        result["preserved_full"] = 1. - result["damaged_full"]/result["v34_full"]
        structural[arm] = result
    write_csv(output / "fixed_per_anatomy.csv", all_results)
    write(output / "detections_per_anatomy.json", detection)
    summary = {"structural": structural, "detections": aggregate_detection(detection)}
    write(output / "summary.json", summary)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("cache", "fit", "legacy", "historical", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    opts = parser.parse_args()
    run(opts.cache, opts.fit, opts.legacy, opts.historical, opts.out)
