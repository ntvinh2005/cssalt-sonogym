"""Score sealed Stage 1 landmark maps against synchronized offline references."""

from collections import Counter
import numpy as np

from .stage1_actor import FULL, LOWER


def patch_confusion(actual, primary, anatomy, score_threshold):
    predictions = anatomy.argmax(axis=1)
    predicted_score = np.minimum(primary, anatomy[np.arange(len(predictions)), predictions])
    predictions = np.where(predicted_score >= score_threshold, predictions, len(FULL))
    eligible = actual >= 0
    matrix = np.zeros((len(FULL), len(FULL) + 1), dtype=int)
    np.add.at(matrix, (actual[eligible], predictions[eligible]), 1)
    return matrix.tolist()


def support_identity(sweep, pred, sealed_score, label, threshold, radius):
    index = FULL.index(pred["anatomy"])
    raw_z = pred["selected_event_coordinate_mm"]
    if raw_z is None:
        return None, {}
    primary, anatomy = sealed_score
    accepted = np.minimum(primary, anatomy[:, index]) >= threshold
    labels = [set() for _ in FULL]
    for j in np.flatnonzero(accepted & (label["labels"] >= 0)):
        c = sweep["candidates"][j]
        if abs(c.coordinate_mm - raw_z) <= radius:
            labels[label["labels"][j]].add(c.frame_sequence)
    hits = {FULL[i]: len(frames) for i, frames in enumerate(labels) if frames}
    highest = max(hits.values(), default=0)
    strongest = [name for name, n in hits.items() if n == highest]
    return (strongest[0] if highest >= 2 and len(strongest) == 1 else None), hits


def session_result(sweep, arm, actor, sealed_scores, label, protocol, bundle, handoff):
    refs, bounds = (label[key] for key in ("references", "reference_bounds_mm"))
    rows = sweep["rows"]
    observable = {
        level: {
            direction: sum(bool(counts.get(level)) and row["phase"] == phase
                           for counts, row in zip(label["per_frame"], rows))
            for direction, phase in (("forward", "OUTBOUND_CAUDAL"), ("reverse", "RETURN_CRANIAL"))
        } for level in FULL
    }
    thresholds = protocol["evaluation"]["distance_thresholds_mm"]
    fs = np.asarray(actor["frame_scores"])
    directional_recognition = {}
    for phase in ("OUTBOUND_CAUDAL", "RETURN_CRANIAL"):
        counts = Counter()
        for row, labels, scores in zip(rows, label["per_frame"], fs):
            if row["phase"] != phase:
                continue
            support = sorted(set(labels) & set(FULL))
            if len(support) > 1:
                counts["competing_levels"] += 1
            if len(support) == 1:
                counts["single_supported_level_frames"] += 1
                name = FULL[int(np.argmax(scores))]
                status = ("abstention" if max(scores) < bundle["acceptance_threshold"] else
                          "correct" if name == support[0] else "wrong_level")
                counts[status] += 1
                counts[f"{support[0]}_{status}"] += 1
        directional_recognition[phase] = dict(counts)
    result = {
        "patient": sweep["case"], "partition": sweep["partition"], "session": sweep["session"], "arm": arm,
        "valid_frames": len(rows), "motion_complete": sweep["motion_complete"], "bidirectionally_observable": [
            level for level in FULL if min(observable[level].values()) >= 2],
        "supported_frames_by_direction": observable,
        "single_level_frame_recognition_by_direction": directional_recognition,
        "executed_home_probe_robot_base_m": rows[0].get("actor_base_to_ee_position_m"),
        "requested_scan_angle_rad": sweep["declared"]["angle_rad"],
        "requested_lateral_index": sweep["declared"]["patient_x_index"],
        "reference_bounds_mm_evaluator_only": bounds,
        "median_relative_z_step_mm": float(np.median(np.abs(np.diff(
            [row["relative_position_home_mm"][1] for row in rows])))),
        "ambiguous_patch_count": int(np.count_nonzero(label["primary"] < 0)),
        "patch_confusion_rows_actual": patch_confusion(label["labels"], *sealed_scores, bundle["acceptance_threshold"]),
        "candidate_score_quantiles": {
            level: np.quantile(np.asarray(actor["frame_scores"])[1:, index], [.1, .5, .9, 1.0]).tolist()
            for index, level in enumerate(FULL)
        },
    }
    for mode, levels in (("full", FULL), ("lower", LOWER)):
        active = actor[mode]
        items = []
        for pred in active["predictions"]:
            level = pred["anatomy"]
            ref = refs.get(level)
            z = pred["actor_coordinate_mm"]
            direction_support = observable[level]
            ready = min(direction_support.values()) >= 2
            signed = z - ref if z is not None and ref is not None else None
            interval = pred["actor_uncertainty_interval_mm"]
            observed, support = support_identity(sweep, pred, sealed_scores, label, bundle["acceptance_threshold"],
                                                  bundle["spatial_map"]["direction_support_radius_mm"])
            geo = {str(t): signed is not None and abs(signed) <= t for t in thresholds}
            supported = {k: v and observed == level and ready for k, v in geo.items()}
            failures = []
            if ref is None:
                failures.append("MISSING_ANATOMICAL_REFERENCE")
            elif not ready:
                failures.append("INSUFFICIENT_VISIBLE_DIRECTIONAL_COVERAGE")
            if z is None:
                failures.extend(sorted({reason for event in pred["events"] for reason in event["rejection_reasons"]}))
                if not failures and pred["accepted_event_count"] > 0:
                    failures.append("ORDERED_PATH_UNRESOLVED")
                if not failures:
                    failures.append("NO_SUPPORTED_EVENT")
            else:
                if observed is None:
                    failures.append("ANATOMICAL_IDENTITY_UNRESOLVED")
                elif observed != level:
                    failures.append("WRONG_LEVEL")
                if signed is not None and abs(signed) > 10:
                    failures.append("LONGITUDINAL_ERROR_OVER_10_MM")
            items.append({
                "level": level, "reference_mm_evaluator_only": ref, "prediction_mm": z,
                "signed_longitudinal_error_mm": signed, "supported_identity_evaluator_only": observed,
                "supporting_labeled_frames_evaluator_only": support, "both_directions_visible": ready,
                "geometric_within_mm": geo, "supported_within_mm": supported,
                "interval_contains_reference": bool(interval[0] <= ref <= interval[1])
                if interval is not None and ref is not None else None, "failures": failures,
            })
        eligible = all(level in refs for level in levels)
        ok = active["map_actor_status"] == "SUCCESS" and eligible and (mode != "full" or sweep["motion_complete"])
        result[mode] = {
            "actor_status": active["map_actor_status"], "reference_eligible": eligible,
            "geometric_success": ok and all(item["geometric_within_mm"]["10"] for item in items),
            "supported_success": ok and all(item["supported_within_mm"]["10"] for item in items),
            "landmarks": items,
        }
    l4, l5 = bounds.get("L4"), bounds.get("L5")
    boundary = handoff["lower_lumbar_boundary"]
    both = sum(set(levels) >= {"L4", "L5"} for levels in label["first_bone_visible_levels"])
    both_supported = sum("L4" in catalog and "L5" in catalog for catalog in label["per_frame"])
    midpoint = (refs["L4"] + refs["L5"]) / 2.0 if l4 is not None and l5 is not None else None
    interval = boundary["ambiguous_transition_mm"] if boundary is not None else None
    result["handoff_diagnostic"] = {
        "registered": bool(handoff["robot_base_axis"] and handoff["robot_base_axis"]["query_geometry_valid"]),
        "reference_l4_l5_separation_mm": refs["L4"] - refs["L5"] if midpoint is not None else None,
        "estimated_l4_l5_separation_mm": boundary["separation_mm"] if boundary else None,
        "visible_both_levels_first_bone_frames": both,
        "echo_supported_both_levels_frames": both_supported,
        "reference_l4_l5_overlap_mm": max(0.0, min(l4[1], l5[1]) - max(l4[0], l5[0])) if midpoint is not None else None,
        "ambiguous_band_width_mm": interval[1] - interval[0] if interval else None,
        "ambiguous_band_covers_reference_midpoint": interval[0] <= midpoint <= interval[1]
        if interval and midpoint is not None else None,
        "boundary_shift_preserves_centroid_separation": {
            str(mm): refs["L5"] < interval[0] - mm and refs["L4"] > interval[1] + mm
            for mm in (2, 5, 10)
        } if interval and midpoint is not None else {},
    }
    return result


def aggregate(results, *, mode):
    levels = FULL if mode == "full" else LOWER
    rows = [row for r in results for row in r[mode]["landmarks"]]
    errors = [abs(row["signed_longitudinal_error_mm"]) for row in rows
              if row["signed_longitudinal_error_mm"] is not None]
    intervals = [row["interval_contains_reference"] for row in rows if row["interval_contains_reference"] is not None]
    by_level = {}
    for level in levels:
        part = [row for row in rows if row["level"] == level]
        n = sum(row["reference_mm_evaluator_only"] is not None for row in part)
        emitted = sum(row["prediction_mm"] is not None for row in part)
        positive = sum(row["supported_within_mm"]["10"] for row in part)
        spatial = [abs(row["signed_longitudinal_error_mm"]) for row in part if row["signed_longitudinal_error_mm"] is not None]
        by_level[level] = {
            "expected_events": n, "emitted_events": emitted, "supported_correct": positive,
            "geometric_correct": sum(row["geometric_within_mm"]["10"] for row in part),
            "geometric_correct_by_distance_mm": {str(t): sum(row["geometric_within_mm"][str(t)] for row in part)
                                                for t in (2, 5, 10)},
            "supported_correct_by_distance_mm": {str(t): sum(row["supported_within_mm"][str(t)] for row in part)
                                                for t in (2, 5, 10)},
            "precision_supported": positive / emitted if emitted else None,
            "recall_supported": positive / n if n else None,
            "median_absolute_error_mm": float(np.median(spatial)) if spatial else None,
            "p90_absolute_error_mm": float(np.quantile(spatial, .9)) if spatial else None,
            "max_absolute_error_mm": max(spatial) if spatial else None,
        }
    both = sum(r[mode]["reference_eligible"] for r in results)
    expected = sum(v["expected_events"] for v in by_level.values())
    emitted = sum(v["emitted_events"] for v in by_level.values())
    correct = sum(v["supported_correct"] for v in by_level.values())
    return {
        "session_count": len(results), "reference_eligible_maps": both,
        "geometric_successes": sum(r[mode]["geometric_success"] for r in results),
        "supported_successes": sum(r[mode]["supported_success"] for r in results),
        "map_abstentions": sum(r[mode]["actor_status"] != "SUCCESS" for r in results),
        "expected_events": expected, "emitted_events": emitted, "supported_correct_events": correct,
        "event_precision": correct / emitted if emitted else None,
        "event_recall": correct / expected if expected else None,
        "wrong_level_events": sum("WRONG_LEVEL" in row["failures"] for row in rows),
        "indeterminate_emitted_events": sum(row["prediction_mm"] is not None
                                             and row["supported_identity_evaluator_only"] is None for row in rows),
        "l4_to_l5": sum(row["level"] == "L4" and row["supported_identity_evaluator_only"] == "L5" for row in rows),
        "l5_to_l4": sum(row["level"] == "L5" and row["supported_identity_evaluator_only"] == "L4" for row in rows),
        "geometric_correct_by_distance_mm": {
            str(t): sum(row["geometric_within_mm"][str(t)] for row in rows) for t in (2, 5, 10)},
        "supported_correct_by_distance_mm": {
            str(t): sum(row["supported_within_mm"][str(t)] for row in rows) for t in (2, 5, 10)},
        "signed_error_median_mm": float(np.median([row["signed_longitudinal_error_mm"] for row in rows
                                                 if row["signed_longitudinal_error_mm"] is not None])) if errors else None,
        "absolute_errors_assessable": len(errors), "median_absolute_error_mm": float(np.median(errors)) if errors else None,
        "p90_absolute_error_mm": float(np.quantile(errors, .9)) if errors else None,
        "max_absolute_error_mm": max(errors) if errors else None,
        "interval_coverage": {"hits": sum(intervals), "assessable_emissions": len(intervals)},
        "landmark_failure_counts": dict(Counter(f for row in rows for f in row["failures"])),
        "levels": by_level,
    }
