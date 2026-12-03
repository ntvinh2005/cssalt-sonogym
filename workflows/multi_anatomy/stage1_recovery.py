"""Replay frozen Phase 1 scores with synchronized robot-base geometry."""

import argparse
from collections import Counter, defaultdict
from dataclasses import replace
from itertools import product
from pathlib import Path

import joblib
import numpy as np

from run_stage1_confirmation import file_sha256, read_json, read_jsonl, validate_seal, write_json, write_seal
from .stage1_actor import FULL, LOWER, maps, score_candidates
from .stage1_evaluate import session_result, support_identity
from .stage1_handoff import make_handoff
from .stage1_labels import label_session
from .stage1_prepare import require_hash, study
from .stage1_study import acquired, group_report
from .stage1_synchronization import SnapshotSequence, longitudinal_registration

APPROVED = {"s1365", "s1082", "s1336"}
ARM_ORDER = ("C0", "C0_MULTI", "C1", "C2", "C3_IDENTITY", "C3_PRESENCE_AND_IDENTITY")


def public_projection(sweep):
    rows, images = sweep["rows"], sweep["images"]
    if rows[0]["phase"] != "HOME_BASELINE":
        raise ValueError("no synchronized Home")
    sequence = SnapshotSequence(sweep["session"])
    frames = []
    receipts = []
    for row, image in zip(rows, images):
        try:
            frame = sequence.accept(row, image)
            if "snapshot_identity" in row and (list(frame.identity) != row["snapshot_identity"]
                    or not np.allclose(frame.image_origin_mm, row["calibrated_image_origin_robot_base_mm"],
                                       rtol=0, atol=1e-7)):
                raise ValueError("stored calibrated plane or identity mismatch")
            frames.append(frame)
            receipts.append({"identity": frame.identity, "image_sha256": frame.frame_hash,
                             "image_origin_robot_base_mm": frame.image_origin_mm,
                             "contact_robot_base_mm": frame.contact_mm,
                             "robot_base_ee_mm": frame.position_mm,
                             "image_basis_robot_base": frame.rotation,
                             "time_s": row["simulation_time_s"], "phase": row["phase"]})
        except (KeyError, TypeError, ValueError) as error:
            receipts.append({"image_sha256": row["frame_sha256"], "unavailable": str(error)})
    if len(frames) != len(rows):
        return None, None, receipts
    axis = longitudinal_registration(frames, [r["phase"] for r in rows])
    if axis is None:
        return None, None, receipts
    origin = np.array(axis["home_probe_origin_mm"])
    direction = np.array(axis["increasing_cranial_axis"])
    coordinates = np.asarray([(f.contact_mm - origin) @ direction for f in frames])
    by_frame = defaultdict(list)
    for i, c in enumerate(sweep["candidates"]):
        by_frame[c.frame_sequence].append((i, c))
    corrected = list(sweep["candidates"])
    for frame_id, indexed in by_frame.items():
        cols = [c.column for _, c in indexed]
        depths = [c.interface_row for _, c in indexed]
        points = frames[frame_id].interface_points_mm(cols, depths)
        for (i, c), z in zip(indexed, (points - origin) @ direction):
            corrected[i] = replace(c, coordinate_mm=float(z))
    for record, z in zip(receipts, coordinates):
        record["home_relative_longitudinal_mm"] = z
    corrected_rows = [dict(row, relative_position_home_mm=[0.0, float(z)]) for row, z in zip(rows, coordinates)]
    return dict(sweep, candidates=corrected, rows=corrected_rows), axis, receipts


def evaluator_geometry(sweep, axis, labels):
    protected = read_jsonl(sweep["source"] / "privileged/annotations.jsonl")
    base_to_ee = np.array([r["actor_base_to_ee_rotation_columns"] for r in sweep["rows"]])
    human_to_ee = np.array([r["human_to_ee_rotation_columns"] for r in protected])
    transforms = base_to_ee @ human_to_ee.transpose(0, 2, 1)
    positions = np.array([r["actor_base_to_ee_position_m"] for r in sweep["rows"]]) * 1000.0
    private_positions = np.array([r["human_to_ee_position_m"] for r in protected]) * 1000.0
    translations = positions - (transforms @ private_positions[..., None])[..., 0]
    rotation, translation = transforms[0], translations[0]
    rotation_drift = float(np.max(np.linalg.norm(transforms - rotation, axis=(1, 2))))
    translation_drift = float(np.max(np.linalg.norm(translations - translation, axis=1)))
    # Float32 native transforms are approximately fixed for a stationary patient.
    if translation_drift > .01 or rotation_drift > 1e-5:
        raise ValueError(f"patient/robot reference consistency failed in {sweep['session']}")
    unit = np.asarray(axis["increasing_cranial_axis"])
    home = np.asarray(axis["home_probe_origin_mm"])
    refs, bounds = {}, {}
    for level in labels["references"]:
        record = sweep["audit"]["classes"][level]
        box = np.asarray(list(product(*zip(*record["index_bounds"]))))
        centroid = np.asarray(record["centroid_index"])
        refs[level] = float((rotation @ (centroid * 1.5) + translation - home) @ unit)
        extent = (box * 1.5 @ rotation.T + translation - home) @ unit
        bounds[level] = [float(extent.min()), float(extent.max())]
    return dict(labels, references=refs, reference_bounds_mm=bounds), {
        "axis_angle_to_native_cranial_deg": float(np.rad2deg(np.arccos(np.clip(unit @ rotation[:, 2], -1, 1)))),
        "patient_robot_translation_drift_mm": translation_drift, "patient_robot_rotation_drift_frobenius": rotation_drift,
        "fresh_plane_error_max_mm": max((r["public_plane_lattice_error_mm"] for r in protected
                                        if "public_plane_lattice_error_mm" in r), default=None),
    }


def cached_scores(previous, arm, sweep):
    target = previous / "analysis" / "predictions" / arm / (sweep["session"] + ".json")
    validate_seal(target)
    receipt = read_json(target)
    score_path = target.with_suffix(".npz")
    require_hash(score_path, receipt["probability_archive_sha256"])
    if receipt["frame_hashes"] != [r["frame_sha256"] for r in sweep["rows"]]:
        raise ValueError("cached score frame identities differ")
    with np.load(score_path, allow_pickle=False) as score:
        if (not np.array_equal(score["frame_sequence"], [c.frame_sequence for c in sweep["candidates"]])
                or not np.allclose(score["coordinate_mm"], [c.coordinate_mm for c in sweep["candidates"]],
                                   rtol=0, atol=1e-10)):
            raise ValueError("cached score patch order differs")
        pair = score["primary"], score["anatomy"]
    return pair, receipt, file_sha256(target)


def seal_result(output, arm, sweep, pair, bundle, axis, scores_source):
    result = maps(sweep["candidates"], *pair, bundle, sweep["rows"])
    oracle = arm.startswith("C3")
    handoff = make_handoff(sweep["case"], sweep["session"], arm, result, sweep["rows"],
                           "EVALUATOR_ONLY_ORACLE" if oracle else "ANATOMY_ASSISTED_CAPTURE",
                           registration=axis)
    path = output / ("oracle" if oracle else "predictions") / arm / (sweep["session"] + ".json")
    path.parent.mkdir(parents=True, exist_ok=True)
    write_json(path, {"result": result, "handoff": handoff, "scores_source": scores_source,
                      "frame_hashes": [r["frame_sha256"] for r in sweep["rows"]]})
    write_seal(path)
    return read_json(path), validate_seal(path)


def level_decomposition(sweep, item, sealed, pair, label, bundle):
    seen = Counter()
    levels = {}
    for pred in sealed["result"]["lower"]["predictions"]:
        level = pred["anatomy"]
        reference = label["references"].get(level)
        offsets = bundle["coordinate_offsets_mm"][level]
        directional = item["supported_frames_by_direction"][level]
        valid = min(directional.values()) >= 2
        accepted = [p for p in pred["events"] if p["accepted"]]
        echo_events, near_before, near_after = 0, 0, 0
        for event in accepted:
            trial = dict(pred, selected_event_coordinate_mm=event["coordinate_mm"])
            identity, _ = support_identity(sweep, trial, pair, label, bundle["acceptance_threshold"],
                                           bundle["spatial_map"]["direction_support_radius_mm"])
            if identity == level:
                echo_events += 1
                near_before += reference is not None and abs(reference - event["coordinate_mm"]) <= 10
                near_after += reference is not None and abs(reference - event["coordinate_mm"] - offsets) <= 10
        for event in pred["events"]:
            seen.update(event["rejection_reasons"])
        levels[level] = {"bidirectional_echo": valid, "accepted_peaks": len(accepted),
                         "accepted_echo_identity_peaks": echo_events, "near_10_mm_before_offset": near_before,
                         "near_10_mm_with_frozen_offset": near_after,
                         "best_preorder_peaks": sorted(pred["events"], key=lambda x: -x["score"])[:4]}
    return {"levels": levels, "peak_rejections": dict(seen),
            "all_levels_have_supported_peak_with_offset": all(v["bidirectional_echo"] and v["near_10_mm_with_frozen_offset"]
                                                              for v in levels.values()),
            "full_ordered_output": sealed["result"]["lower"]["map_actor_status"]}


def run(args):
    protocol, split = study()
    require_hash(args.bundle, protocol["frozen_bundle_sha256"])
    bundle = joblib.load(args.bundle)
    args.output.mkdir(exist_ok=False, parents=True)
    review = read_json(args.previous / "review-final" / "integrity_receipt.json")["checkpoints_sha256"]
    subset = dict(split, development=[c for c in split["development"] if not args.fresh or c in APPROVED],
                  validation=[] if args.fresh else split["validation"])
    sweeps, attempts = acquired(args, subset, bundle)
    write_json(args.output / "attempts.json", attempts)
    model = None
    previous_arm = None
    results, manifest, unavailable, observability = [], [], [], []
    for sweep in sweeps:
        patient, partition, session = sweep["case"], sweep["partition"], sweep["session"]
        corrected, axis, receipts = public_projection(sweep)
        manifest.append({"patient": patient, "partition": partition, "session": session, "source": str(sweep["source"]),
                         "registration": axis, "matched_spatial_replay": corrected is not None, "frames": receipts})
        if corrected is None or not sweep["candidates"]:
            unavailable.append(session)
            continue
        multi_arm = "P1-Multi" if partition == "validation" else f"P1-Multi-LOO-{patient}"
        if multi_arm != previous_arm:
            model_path = args.previous / "analysis/models" / multi_arm / "stage1_group_a_multi.joblib"
            require_hash(model_path, review[multi_arm])
            training = model_path.with_name("training_manifest.json")
            validate_seal(training)
            if patient in read_json(training)["fitting_patients"]:
                raise ValueError("multi-anatomy evaluation patient was fitted")
            model = joblib.load(model_path)
            previous_arm = multi_arm
        if args.fresh:
            scores0, scores2 = score_candidates(sweep["candidates"], bundle), score_candidates(sweep["candidates"], model)
            source0, source2 = protocol["frozen_bundle_sha256"], review[multi_arm]
            archive_arms = []
        else:
            scores0, hist0, source0 = cached_scores(args.previous, "P1-Frozen", sweep)
            scores2, hist2, source2 = cached_scores(args.previous, multi_arm, sweep)
            archive_arms = [("C0", sweep, scores0, bundle, None, source0), ("C0_MULTI", sweep, scores2, model, None, source2)]
        arms = [*archive_arms, ("C1", corrected, scores0, bundle, axis, source0),
                ("C2", corrected, scores2, model, axis, source2)]
        sealed = {name: seal_result(args.output, name, inputs, pair, config, reg, src)
                  for name, inputs, pair, config, reg, src in arms}
        if not args.fresh:
            for name, reference in (("C0", hist0), ("C0_MULTI", hist2)):
                current = sealed[name][0]["result"]
                if current != reference["result"]:
                    raise ValueError(f"historical spatial replay differs in {session}/{name}")
        # All actor predictions are sealed before any anatomy is read for this session.
        legacy_labels = label_session(sweep, bundle, protocol["labeling"])
        labels, geometry = evaluator_geometry(corrected, axis, legacy_labels)
        observability.append({
            "patient": patient, "session": session, "reference_levels": list(labels["references"]),
            "motion_complete": sweep["motion_complete"], "valid_images": len(sweep["rows"]),
            "per_direction": {
                phase: {
                    "geometric_plane_intersections": dict(Counter(level for phase_row, levels in zip(sweep["rows"], labels["geometric_levels"])
                                                                   if phase_row["phase"] == phase for level in levels)),
                    "first_visible_bone_frames": dict(Counter(level for phase_row, levels in zip(sweep["rows"], labels["first_bone_visible_levels"])
                                                             if phase_row["phase"] == phase for level in levels)),
                    "echo_qualified_distinct_frames": dict(Counter(level for phase_row, counts in zip(sweep["rows"], labels["per_frame"])
                                                                   if phase_row["phase"] == phase for level in FULL if counts.get(level))),
                }
                for phase in ("OUTBOUND_CAUDAL", "RETURN_CRANIAL")
            },
        })
        identity = legacy_labels["labels"]
        oracle_anatomy = (identity[:, None] == np.arange(len(FULL))).astype(float)
        for name, pair in (("C3_IDENTITY", (scores0[0], oracle_anatomy)),
                           ("C3_PRESENCE_AND_IDENTITY", ((identity >= 0).astype(float), oracle_anatomy))):
            arms.append((name, corrected, pair, bundle, axis, "EVALUATOR_ONLY_ECHO_LABELS"))
            sealed[name] = seal_result(args.output, name, corrected, pair, bundle, axis, "EVALUATOR_ONLY_ECHO_LABELS")
        for name, inputs, pair, config, reg, _ in arms:
            actor, digest = sealed[name]
            scored = session_result(inputs, name, actor["result"], pair, legacy_labels if reg is None else labels,
                                    protocol, config, actor["handoff"])
            scored["prediction_sha256"] = digest
            scored["after_projection"] = geometry if reg is not None else None
            scored["map_registered"] = (scored["handoff_diagnostic"]["registered"]
                                        and actor["handoff"]["map_status"] == "SUCCESS")
            scored["decomposition"] = level_decomposition(inputs, scored, actor, pair,
                                                         legacy_labels if reg is None else labels, config)
            results.append(scored)
        print(f"{session} {len(receipts)} matched frames, {axis['longitudinal_sampling_span_mm']:.1f} mm span", flush=True)

    write_json(args.output / "corrected_replay_manifest.json", manifest)
    write_json(args.output / "session_evaluation.json", results)
    write_json(args.output / "observability.json", observability)
    write_json(args.output / "summary.json", {
        "original_or_fresh_frames": sum(len(s["rows"]) for s in sweeps),
        "snapshots_available": sum(sum("unavailable" not in f for f in row["frames"]) for row in manifest),
        "spatial_replay_frames": sum(len(row["frames"]) for row in manifest if row["matched_spatial_replay"]),
        "unavailable_sessions": unavailable, "fresh": args.fresh, "matched_sessions": len(sweeps) - len(unavailable),
        "per_cohort": {scope: {arm: summarize([r for r in results if r["arm"] == arm
                                             and (scope == "all" or r["partition"] == scope)])
                               for arm in ARM_ORDER} for scope in ("development", "validation", "all")},
        "per_patient": {p: {arm: summarize([r for r in results if r["arm"] == arm and r["patient"] == p])
                            for arm in ARM_ORDER} for p in sorted({r["patient"] for r in results})}})
    if not results:
        raise SystemExit("no usable corrected sweeps")


def summarize(group):
    directional = Counter()
    for row in group:
        for phase in row["single_level_frame_recognition_by_direction"].values():
            directional.update(phase)
    lower = len([r for r in group if all(level in r["bidirectionally_observable"] for level in LOWER)])
    return {**group_report(group), "map_registrations": sum(r["map_registered"] for r in group),
            "completed_sweeps": sum(r["motion_complete"] for r in group),
            "single_level_frame_results": dict(directional), "bidirectional_lower_sessions": lower,
            "all_supported_preorder_peak_sessions": sum(r["decomposition"]["all_levels_have_supported_peak_with_offset"]
                                                       for r in group)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("previous", "prepared", "acquired", "bundle", "output"):
        parser.add_argument("--" + field, type=Path, required=True)
    parser.add_argument("--fresh", action="store_true")
    run(parser.parse_args())
