"""Reproduce archived operating points and diagnose spatial localization failures."""

import csv
from collections import Counter
from pathlib import Path

import nibabel as nib
import numpy as np
import yaml
from scipy import ndimage
from scipy.spatial import cKDTree

from two_stage_navigation.sonoanatomy_labels import first_bone_surface
from two_stage_navigation.ultrasound_plane_geometry import sample_label_image
from workflows.mbb_direct_sonographic.prepare import digest, read_json, verify, write_json
from workflows.mbb_target_guided.survey import CONVERSION
from workflows.mbb_target_training.data import near, pose_arrays
from workflows.mbb_target_training.metrics import average_precision, operating_point
from workflows.mbb_target_verification.live import M1_SHA, THRESHOLD
from .failure_data import (ARMS, arguments, input_protocol, load_records, npz, physical_point,
                           reference_paths, references)

KS = (1, 3, 5, 10)
MAX_PEAKS = 40
NMS_MM = 2.
INTERFACE_MM = 1.
INTERFACE_TIE_MM = .25
EXTENT_MM = 6.
K_NAMES = ("out_of_plane", "out_of_fov", "direct", "partial", "occluded", "uncertain")


def cache_predictions(args, arm, rows, selected):
    arrays = ("rc", "score", "extent_mm", "heatmaps")
    if arm != "M1":
        folder = args.scaling / "models" / arm
        receipt = read_json(folder / "prediction_seal.json")
        path = folder / "evaluation_predictions.npz"
        verify(path, receipt["prediction_sha256"])
        archived = read_json(folder / "evaluation_frames.json")
        if (receipt["frame_sha256"] != [r["frame_sha256"] for r in rows]
                or receipt["frame_sha256"] != [r["frame_sha256"] for r in archived]
                or receipt["checkpoint_sha256"] != selected["checkpoint_sha256"]
                or receipt["threshold"] != selected["threshold"]):
            raise ValueError(f"Prediction seal mismatch {arm}")
        return npz(path, arrays), archived
    cache, grouped = {}, []
    for row in rows:
        path = Path(row["inference_archive"])
        if path not in cache:
            receipt = read_json(path.with_name("prediction_seal.json"))
            verify(path, receipt["prediction_sha256"])
            if receipt["checkpoint_sha256"] != M1_SHA or receipt["threshold"] != THRESHOLD:
                raise ValueError("Historical M1 prediction provenance mismatch")
            cache[path] = (receipt["frame_sha256"], npz(path, arrays))
        hashes, pred = cache[path]
        i = row["inference_archive_index"]
        if hashes[i] != row["frame_sha256"]:
            raise ValueError("Cached original M1 frame index mismatch")
        grouped.append({k: pred[k][i] for k in arrays})
    return {k: np.stack([p[k] for p in grouped]) for k in arrays}, rows


def peaks(image, top_rc, top_score, top_extent):
    """Retain the full-precision archived component and extract distinct secondary maxima."""
    image = image.astype(np.float32)
    tied = np.argwhere(image == image.max())
    first = tuple(tied[np.argmin(np.linalg.norm(tied - top_rc, axis=1))])
    primary, _ = ndimage.label(image >= .6 * image[first])
    excluded = primary == primary[first]
    mask = (image > 0) & (image == ndimage.maximum_filter(image, size=3, mode="nearest"))
    # Pick a single stable representative of each connected plateau.
    plateaus, _ = ndimage.label(mask, structure=np.ones((3, 3), dtype=bool))
    coordinates = np.argwhere(mask)
    order = np.lexsort((coordinates[:, 1], coordinates[:, 0], -image[mask]))
    maxima = [np.array(first)]
    seen = {int(plateaus[first])}
    for rc in coordinates[order]:
        p = tuple(rc)
        plateau = int(plateaus[p])
        if plateau in seen or excluded[p]:
            continue
        seen.add(plateau)
        if np.min(np.linalg.norm(np.asarray(maxima) - rc, axis=1)) >= NMS_MM / .5:
            maxima.append(rc)
            if len(maxima) >= MAX_PEAKS:
                break
    result = [(np.asarray(top_rc), float(top_score), float(top_extent))]
    if len(maxima) == 1:
        return result
    markers = np.zeros(image.shape, np.int32)
    markers[tuple(np.asarray(maxima).T)] = np.arange(1, len(maxima) + 1)
    # Partition secondary components at the ridges between peaks. Preserve the archived primary.
    surface = np.rint(np.clip(1. - image, 0., 1.) * 65535).astype(np.uint16)
    basins = ndimage.watershed_ift(surface, markers)
    for j, rc in enumerate(maxima[1:], 2):
        p = tuple(rc)
        points_mask = (basins == j) & (image >= .6 * image[p]) & ~excluded
        points_mask[p] = True
        component, _ = ndimage.label(points_mask)
        pixels = np.argwhere(component == component[p])
        center = np.average(pixels, axis=0, weights=np.maximum(image[tuple(pixels.T)], 1e-8))
        if min(np.linalg.norm(center - item[0]) for item in result) < NMS_MM / .5:
            continue
        extent = .5 * np.linalg.norm(np.ptp(pixels, axis=0) + 1)
        result.append((center, float(image[p]), float(extent)))
    return result


def first_interfaces(args, rows, records):
    conversion = yaml.safe_load(CONVERSION.read_text())
    bone = {int(k) for k, v in conversion.items() if v == 13}
    classes = read_json(Path("workflows/multi_anatomy/labels_v201.json"))["classes"]
    if not {27, 28} <= bone or [classes[str(i)] for i in (27, 28)] != ["vertebrae_L5", "vertebrae_L4"]:
        raise ValueError("Vertebral ID conventions changed")
    volumes = {}
    interfaces = []
    for r in rows:
        case = r["anatomy"]
        if case not in volumes:
            path = args.packages / case / "combined_label_map.nii.gz"
            verify(path, r["processed_segmentation_sha256"])
            volumes[case] = np.asarray(nib.load(path).dataobj, dtype=np.uint8)
        native = npz(r["native_frame_path"], ("human_img_coords",))["human_img_coords"]
        raw = sample_label_image(volume=volumes[case], coordinates_index=native, width=150, depth=200)
        first = first_bone_surface(raw, bone)
        points = np.argwhere(first)
        values = raw[first]
        record = records[r["frame_sha256"]]
        record["l4"] = first & (raw == 28)
        interfaces.append({int(v): cKDTree(points[values == v]) for v in np.unique(values)})
    return interfaces, classes


def classify(rc, interface, classes):
    ranked = sorted((float(.5 * tree.query(rc)[0]), level) for level, tree in interface.items())
    if not ranked or ranked[0][0] > INTERFACE_MM:
        return "non_bone_or_unmatched", None
    distance, level = ranked[0]
    if len(ranked) > 1 and ranked[1][0] <= INTERFACE_MM and ranked[1][0] - distance <= INTERFACE_TIE_MM:
        return "anatomically_uncertain", distance
    if level in (27, 28):
        return ("L5" if level == 27 else "L4"), distance
    return ("other_vertebral_level" if classes.get(str(level), "").startswith("vertebrae_") else "other_bone",
            distance)


def score_peaks(candidates, row, record, geometry, interfaces, classes):
    eligible = np.argwhere(record["echo"])
    echoes = cKDTree(eligible) if len(eligible) else None
    scored = []
    for rc, score, extent in candidates:
        point = physical_point(row, record, rc)
        origin, column, depth = record["grid_frame"]
        base = origin + rc[0] * (depth - origin) + rc[1] * (column - origin)
        core = float(geometry["annotation_core"].query(point)[0])
        echo = float(.5 * echoes.query(rc)[0]) if echoes is not None else None
        level, first = classify(rc, interfaces, classes)
        scored.append({"row_col": rc.tolist(), "confidence": score, "extent_mm": extent,
                       "RAS_mm": point.tolist(), "robot_base_mm": base.tolist(),
                       "core_mm": core, "echo_mm": echo,
                       "first_interface": level, "first_interface_mm": first})
    return scored


def threshold_summary(pred, kind, error, threshold):
    score = pred["score"]
    extent_score = np.where(pred["extent_mm"] <= EXTENT_MM, score, -1.0)
    y = np.isin(kind, [2, 3])
    ap = average_precision(score[kind <= 3], y[kind <= 3])
    return {"ap": ap, "threshold_only": operating_point(score, kind, error, threshold),
            "extent_filtered": operating_point(extent_score, kind, error, threshold)}


def sweep(pred, kind, error):
    s = np.where(pred["extent_mm"] <= EXTENT_MM, pred["score"], -1.)
    cut = np.r_[1.000001, np.unique(s[s >= 0])[::-1], 0.]
    points = [operating_point(s, kind, error, t) for t in cut]
    supervised = kind <= 3
    raw = [operating_point(pred["score"][supervised], kind[supervised], error[supervised], t)
           for t in np.r_[1.000001, np.unique(pred["score"][supervised])[::-1]]]
    rates = {"0%": 0, "5%": .05, "10%": .1, "20%": .2, "M1_frozen": 6 / 143}
    return {"extent_filtered_curve": points, "raw_pr_curve": raw,
            "matched_fpr": {name: [p for p in points if p["fpr"] <= cap + 1e-12][-1]
                            for name, cap in rates.items()}}


def candidate_summary(rows, kind, candidates, cutoff):
    summaries = {}
    for mode in ("unrestricted", "operating_constraints"):
        for oracle in ("none", "remove_L4", "visible_L5_only"):
            key = mode + "/" + oracle
            allow = lambda p: (oracle == "none" or (oracle == "remove_L4" and p["first_interface"] != "L4")
                               or (oracle == "visible_L5_only" and p["first_interface"] == "L5"))
            groups = [[p for p in c if allow(p) and (mode == "unrestricted" or
                       (p["confidence"] >= cutoff and p["extent_mm"] <= EXTENT_MM))] for c in candidates]
            out = {}
            for group, ids in (("pooled", np.arange(len(rows))), *(
                    (case, np.flatnonzero([row["anatomy"] == case for row in rows]))
                    for case in ("s1082", "s1365", "s0058"))):
                pos = [i for i in ids if kind[i] in (2, 3)]
                neg = [i for i in ids if kind[i] <= 1]
                fp = [groups[i][0] for i in neg if groups[i]]
                out[group] = {"positive_count": len(pos), "negative_count": len(neg),
                              "operating_negative_accepts": len(fp) if mode == "operating_constraints" else None,
                              "operating_negative_accepts_L5": sum(p["first_interface"] == "L5" for p in fp)
                              if mode == "operating_constraints" else None,
                              "k": {str(k): {
                                  "within_2mm": sum(any(p["core_mm"] <= 2 for p in groups[i][:k]) for i in pos),
                                  "within_5mm": sum(any(p["core_mm"] <= 5 for p in groups[i][:k]) for i in pos),
                                  "within_2mm_and_echo_within_2mm": sum(any(
                                      p["core_mm"] <= 2 and p["echo_mm"] is not None and p["echo_mm"] <= 2
                                      for p in groups[i][:k]) for i in pos),
                              } for k in KS}}
            summaries[key] = out
    return summaries


def taxonomy(predictions, kind, cutoff):
    p = predictions[0]
    within = p["core_mm"] <= 2
    confident, extent = p["confidence"] >= cutoff, p["extent_mm"] <= EXTENT_MM
    echo = p["echo_mm"] is not None and p["echo_mm"] <= 2
    ranks = [i for i, c in enumerate(predictions, 1) if c["core_mm"] <= 2]
    rank = ranks[0] if ranks else None
    if kind not in (2, 3):
        return "negative" if kind <= 1 else "diagnostic", rank, confident, extent, echo
    if within:
        names = {(True, True): "correct_accepted", (False, True): "confidence_only",
                 (True, False): "extent_only", (False, False): "confidence_and_extent"}
        name = names[confident, extent]
    elif rank is not None and rank <= 10:
        name = "correct_lower_rank_in_top10"
    elif p["first_interface"] in ("L4", "other_vertebral_level"):
        name = "wrong_level"
    elif p["first_interface"] == "L5":
        name = "wrong_L5_subregion"
    elif p["first_interface"] == "anatomically_uncertain":
        name = "ambiguous_interface"
    else:
        name = "no_plausible_target_top10"
    return name, rank, confident, extent, echo


def exposure(args, rows, calibration, fit):
    def overlap(left, right):
        pairs, broad = 0, 0
        for case in sorted({r["anatomy"] for r in left} & {r["anatomy"] for r in right}):
            a, b = (pose_arrays([r for r in x if r["anatomy"] == case]) for x in (left, right))
            pairs += int(near(a, b, 2, 1).sum())
            broad += int(near(a, b, 5, 10).sum())
        return {"exact_hashes": len({r["frame_sha256"] for r in left} & {r["frame_sha256"] for r in right}),
                "patient_matched_pose_pairs_2mm_1deg": pairs, "patient_matched_pose_pairs_5mm_10deg": broad}
    history = args.project / "artifacts/multi-anatomy-zero-shot-180745/final/integrity_and_error_audit.json"
    audit = read_json(history)["pretraining_identity"]
    for key in ("T4_pretraining", "parent_L5_segmentation"):
        item = audit[key]
        path = Path(item["manifest"])
        verify(path, item["sha256"])
        if path.suffix == ".json":
            predictions = read_json(path)
        else:
            with path.open() as f:
                predictions = list(csv.DictReader(f))
        hashes = {r[k] for r in predictions for k in ("image_sha256", "training_image_sha256", "frame_sha256")
                  if r.get(k)}
        item["exact_assessment_hashes"] = len(hashes & {r["frame_sha256"] for r in rows})
        item["documented_assessment_subjects"] = sorted(set(item["documented_subjects"]) & {r["anatomy"] for r in rows})
    return {"assessment_frames": len(rows), "by_checkpoint": {
        arm: {"fit_vs_assessment": overlap(fitting, rows), "calibration_vs_assessment": overlap(calibration, rows),
              "fit_vs_calibration": overlap(fitting, calibration)}
        for arm, fitting in fit.items()}, "ancestry": audit,
        "earlier_fit_or_calibration_development_frames": sum(any(
            k.endswith((":fit", ":calibration")) for k in r.get("training_pilot_roles", [])) for r in rows),
        "earlier_fit_or_calibration_supervised_frames": sum(
            any(k.endswith((":fit", ":calibration")) for k in r.get("training_pilot_roles", []))
            and r["visibility"] not in ("TARGET_OCCLUDED", "VISIBILITY_UNCERTAIN") for r in rows),
        "limitation": "All assessment images are previously inspected development data. No unresolved patient aliases can be excluded."}


def evaluation_supervision(kind, rows, records, maps, candidates, cutoff, correct):
    """Audit which visible L4 pixels enter the historical target objective."""
    counts = {}
    for i, row in enumerate(rows):
        record = records[row["frame_sha256"]]
        signal = maps[i].astype(float)
        bg = record["valid"] & (record["heat"] == 0)
        l4 = record["l4"]
        flat = np.flatnonzero(bg.ravel())
        ranked = flat[np.argsort(-signal.ravel()[flat], kind="stable")]
        selected = np.zeros(bg.size, dtype=bool)
        selected[ranked[:24]] = True
        selected = selected.reshape(bg.shape)
        # Cache scores are 16 bit. Report when quantization permits another pixel at the cutoff.
        at_rank = signal.ravel()[ranked[23]] if len(ranked) > 24 else None
        tie = at_rank is not None and signal.ravel()[ranked[24]] == at_rank
        high = signal >= cutoff
        pos = record["valid"] & (record["heat"] > 0)
        top = candidates[i][0]
        for group in ("pooled", row["anatomy"], row["anatomy"] + "/" + K_NAMES[kind[i]]):
            item = counts.setdefault(group, Counter())
            item.update({"frames": 1, "pixel_count": int(bg.size), "valid_positive_pixels": int(pos.sum()),
                         "valid_background_pixels": int(bg.sum()), "excluded_pixels": int((~record["valid"]).sum()),
                         "l4_pixels": int(l4.sum()), "l4_valid_background": int((l4 & bg).sum()),
                         "l4_excluded": int((l4 & ~record["valid"]).sum()),
                         "l4_uncertainty_excluded": int((l4 & ~record["valid"] & record["uncertainty"]).sum()),
                         "l4_selected_top24": int((l4 & selected).sum()),
                         "l4_above_model_cutoff": int((l4 & high).sum()),
                         "l4_above_model_cutoff_valid_background": int((l4 & high & bg).sum()),
                         "l4_above_model_cutoff_hard_selected": int((l4 & high & selected).sum()),
                         "hard24_score_boundary_ties": int(tie),
                         "l4_wrong_top1": int(top["first_interface"] == "L4"),
                         "l4_wrong_accepted_top1": int(top["first_interface"] == "L4"
                                                       and top["confidence"] >= cutoff
                                                       and top["extent_mm"] <= EXTENT_MM)})
            if kind[i] in (2, 3):
                item["supported_positive_frames"] += 1
                item["positive_frames_with_visible_L4_and_L5"] += int(l4.any() and correct[i])
    return {k: dict(v) for k, v in counts.items()}


def write_csv(path, rows):
    with path.open("w") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def paired_pose_bootstrap(rows, taxonomy):
    cases = {}
    keys = ("M1", "S2_3")
    by_model = {arm: {r["image_sha256"]: r for r in taxonomy
                      if r["arm"] == arm and r["kind"] in (2, 3)} for arm in keys}
    for case in ("s1082", "s1365"):
        groups = {}
        for row in rows:
            sha = row["frame_sha256"]
            if row["anatomy"] != case or sha not in by_model["M1"]:
                continue
            measures = [by_model[arm][sha] for arm in keys]
            gains = [int(v["accepted"] and v["core_mm"] <= 2) for v in measures]
            groups.setdefault(row["pose_group"], []).append(gains[1] - gains[0])
        group_sums = np.array([sum(g) for g in groups.values()])
        group_ns = np.array([len(g) for g in groups.values()])
        draws = np.random.default_rng(395201).integers(0, len(groups), size=(2000, len(groups)))
        rates = group_sums[draws].sum(axis=1) / group_ns[draws].sum(axis=1)
        cases[case] = {"n_images": int(group_ns.sum()), "n_pose_groups": len(groups),
                       "S2_minus_M1_coverage_delta": float(group_sums.sum() / group_ns.sum()),
                       "descriptive_percentile_95pct": np.quantile(rates, [.025, .975]).tolist()}
    return cases


def main():
    args = arguments(__doc__)
    args.output.mkdir(parents=True, exist_ok=True)
    fit, calibration, rows, checkpoints = input_protocol(args)
    write_json(args.output / "exposure_audit.json", exposure(args, rows, calibration, fit))
    records = load_records(rows)
    trees = references(args, rows)
    geometry = {}
    for case in trees:
        path = reference_paths(args, case)
        points = npz(path, ("annotation_core", "annotation_uncertainty_region"))
        r = next(row for row in rows if row["anatomy"] == case)
        package = args.packages / case / "manifest.json"
        verify(package, r["patient_package_manifest_sha256"])
        asset = read_json(package)
        geometry[case] = {"reference_npz_sha256": digest(path),
                          "native_ct_sha256": r["source_ct_sha256"],
                          "core_RAS_box_extent_mm": np.ptp(points["annotation_core"], axis=0).tolist(),
                          "core_points": len(points["annotation_core"]),
                          "uncertainty_points": len(points["annotation_uncertainty_region"]),
                          "acoustic_fallback": asset["acoustic_fallback"],
                          "programmed_acoustic_conversion": asset["conversion"]["acoustic_mapping_sha256"]}
    write_json(args.output / "geometry_and_acoustics.json", geometry)
    kind = np.array([records[r["frame_sha256"]]["kind"] for r in rows])
    if (np.isin(kind, [2, 3]).sum(), (kind <= 1).sum()) != (96, 143):
        raise ValueError("Development assessment labels differ")
    levels, classes = first_interfaces(args, rows, records)
    previous = read_json(args.scaling / "models/results.json")
    summaries, topk, confusion, detailed, rows_csv, examples = {}, {}, {}, {}, [], {}
    model_maps = {}
    best_s1 = max((arm for arm in ARMS if arm.startswith("S1")),
                  key=lambda arm: (checkpoints[arm]["selection_score"], arm))
    supervision = {}
    for arm in ARMS:
        pred, archived = cache_predictions(args, arm, rows, checkpoints[arm])
        cutoff = checkpoints[arm]["threshold"]
        errors = np.array([trees[r["anatomy"]]["annotation_core"].query(
            physical_point(r, records[r["frame_sha256"]], pred["rc"][i]))[0] for i, r in enumerate(rows)])
        archived_errors = np.array([r["distance_3d_core_mm"] for r in archived])
        projection_delta = float(np.max(np.abs(errors - archived_errors)))
        # Original M1 archived a direct registration, while secondary candidates use the saved plane basis.
        if projection_delta > .0001:
            raise ValueError(f"Archived geometry and stored centers disagree for {arm}: {projection_delta} mm")
        errors = np.array([trees[r["anatomy"]]["annotation_core"].query(r["candidate_center_ct_RAS_mm"])[0]
                           for r in archived])
        if not np.allclose(errors, archived_errors, atol=1e-8, rtol=0):
            raise ValueError(f"Archived RAS centers do not reproduce original distances for {arm}")
        expected = previous["frozen_M1" if arm == "M1" else arm]["pooled"]["all"]
        current = threshold_summary(pred, kind, errors, cutoff)
        for actual, stored in (("extent_filtered", "with_size_filter"), ("threshold_only", "threshold_only")):
            for metric in ("tp", "fp", "fn", "positive_count", "negative_count", "fraction_positive_within_2mm",
                           "fraction_positive_within_5mm"):
                if current[actual][metric] != expected[stored][metric]:
                    raise ValueError(f"Reproduction failure: {arm}/{actual}/{metric}")
        if abs(current["ap"] - expected["with_size_filter"]["ap"]) > 1e-12:
            raise ValueError(f"Reproduction failure: {arm} AP")
        subsets = {case: np.array([r["anatomy"] == case for r in rows]) for case in ("s1082", "s1365", "s0058")}
        subsets.update({name: kind == i for i, name in enumerate(K_NAMES)})
        subsets["hard_negatives"] = np.array([r["difficult_supervised_negative"] for r in rows]) & (kind <= 1)
        subsets["exclude_earlier_fit_calibration"] = np.array([not any(
            k.endswith((":fit", ":calibration")) for k in r.get("training_pilot_roles", [])) for r in rows])
        measures = {name: {label: threshold_summary({k: v[mask] for k, v in pred.items() if k != "heatmaps"},
                                                   kind[mask], errors[mask], t)
                           for label, t in (("archived", cutoff), ("M1_frozen", THRESHOLD))}
                    for name, mask in subsets.items() if mask.any()}
        summaries[arm] = {"archive_parity": True, "archive_projection_max_abs_delta_mm": projection_delta,
                          "archived": current,
                          "M1_frozen": threshold_summary(pred, kind, errors, THRESHOLD),
                          "subsets": measures, **sweep(pred, kind, errors)}
        print(arm, "reproduced", current["extent_filtered"]["tp"], current["extent_filtered"]["fp"], flush=True)
        candidates = []
        for i, r in enumerate(rows):
            p = peaks(pred["heatmaps"][i], pred["rc"][i], pred["score"][i], pred["extent_mm"][i])
            candidates.append(score_peaks(p, r, records[r["frame_sha256"]], trees[r["anatomy"]], levels[i], classes))
        detailed[arm] = candidates
        if arm in ("M1", best_s1, "S2_3"):
            model_maps[arm] = pred["heatmaps"]
        supervision[arm] = evaluation_supervision(kind, rows, records, pred["heatmaps"], candidates, cutoff,
                                                  [27 in x for x in levels])
        echo_error = np.array([p[0]["echo_mm"] for p in candidates], dtype=float)
        summaries[arm]["same_metric_as_fit_2d"] = {name: threshold_summary(pred, kind, echo_error, t)
                                                 for name, t in (("archived", cutoff), ("M1_frozen", THRESHOLD))}
        for name, mask in subsets.items():
            if mask.any():
                pp = {k: v[mask] for k, v in pred.items() if k != "heatmaps"}
                measures[name]["same_metric_as_fit_2d"] = threshold_summary(pp, kind[mask], echo_error[mask], cutoff)
        topk[arm] = candidate_summary(rows, kind, candidates, cutoff)
        audit = {"all": Counter(), "accepted": Counter()}
        for i, (r, pp) in enumerate(zip(rows, candidates)):
            p = pp[0]
            name, rank, confident, extent, echo = taxonomy(pp, kind[i], cutoff)
            level = p["first_interface"]
            if level == "L5":
                level = "correct_L5_target" if p["core_mm"] <= 2 and echo else "L5_wrong_or_unsupported_subregion"
            for group in ("all", K_NAMES[kind[i]], r["anatomy"] + "/" + K_NAMES[kind[i]]):
                audit["all"][(group, level)] += 1
                if confident and extent:
                    audit["accepted"][(group, level)] += 1
            correct = pp[rank - 1] if rank is not None else None
            record = records[r["frame_sha256"]]
            echo_pixels = np.argwhere(record["echo"])
            echo_scores = pred["heatmaps"][i][record["echo"]]
            incorrect_scores = [candidate["confidence"] for candidate in pp if candidate["core_mm"] > 2]
            rows_csv.append({
                "arm": arm, "subject": r["anatomy"], "session": r["dataset_session_id"], "frame": r["frame_sequence"],
                "image_sha256": r["frame_sha256"], "visibility": r["visibility"], "kind": int(kind[i]),
                "pose_group": r["pose_group"], "plane_family": r.get("executed_plane_family"),
                "orientation_neighborhood": r.get("orientation_neighborhood"), "taxonomy": name,
                "confidence": p["confidence"], "cutoff": cutoff, "passes_confidence": confident,
                "passes_extent": extent, "accepted": confident and extent, "core_mm": p["core_mm"],
                "extent_mm": p["extent_mm"], "echo_mm": p["echo_mm"], "echo_within_2mm": echo,
                "first_interface": level, "first_interface_mm": p["first_interface_mm"],
                "first_correct_rank": rank, "first_correct_confidence": correct["confidence"] if correct else None,
                "first_correct_minus_best_incorrect_score": (correct["confidence"] - max(incorrect_scores)
                                                              if correct and incorrect_scores else None),
                "candidate_count": len(pp), "hard_negative": bool(r["difficult_supervised_negative"]),
                "competing_L4_visible": bool(record["l4"].any()),
                "echo_pixels": len(echo_pixels),
                "target_depth_mm": float(.5 * np.median(echo_pixels[:, 0])) if len(echo_pixels) else None,
                "posterior_tissue_path_proxy_mm": r.get("posterior_tissue_path_proxy_mm"),
                "max_score_on_qualified_echo": float(echo_scores.max()) if len(echo_scores) else None,
                "prior_development_roles": "|".join(r.get("training_pilot_roles", [])),
            })
        confusion[arm] = {mode: [{"group": g, "category": c, "n": n} for (g, c), n in sorted(data.items())]
                          for mode, data in audit.items()}
    write_csv(args.output / "per_frame_failure_analysis.csv", rows_csv)
    write_json(args.output / "pose_group_sensitivity.json", paired_pose_bootstrap(rows, rows_csv))
    write_json(args.output / "threshold_sweep.json", summaries)
    write_json(args.output / "topk_localization.json", {"best_S1": best_s1,
               "selection": "Maximum archived calibration selection score", "NMS_mm": NMS_MM,
               "region_extent_mm": EXTENT_MM, "max_peak_markers": MAX_PEAKS,
               "ranking": "Frozen full-precision top-1, then 16-bit cached heatmap local maxima with 2 mm NMS, watershed basins and 60% local components.",
               "arms": topk})
    write_json(args.output / "anatomical_confusion.json", {"matching_mm": INTERFACE_MM,
               "ambiguity_tie_mm": INTERFACE_TIE_MM, "arms": confusion})
    write_json(args.output / "evaluation_supervision.json", {
        "scope": "Post-fit diagnostic over sealed float16 heatmaps. BCE background rank equals score rank; tied ranks use row-major order.",
        "arms": supervision,
    })
    write_json(args.output / "ranked_candidates.json", {"frame_sha256": [r["frame_sha256"] for r in rows],
                                                         "arms": detailed})
    from .failure_figures import review
    review(args.output, rows, records, rows_csv, summaries, topk, confusion, detailed, model_maps, best_s1)


if __name__ == "__main__":
    main()
