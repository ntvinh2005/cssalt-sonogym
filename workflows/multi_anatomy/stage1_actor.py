"""Run the original Group A models and ordered inference on public sweeps."""

from dataclasses import asdict

import numpy as np
import yaml

from run_stage1_confirmation import validate_public_session, validate_seal
from run_stage1_group_a_confirmation import positive_probability
from train_stage1 import dataclass_kwargs
from two_stage_navigation.stage1_map import SpatialMapConfig, select_ordered_event_path
from two_stage_navigation.stage1_pipeline import extract_actor_patch_candidates, reconstruct_landmark

FULL = ("sacrum", "S1", "L5", "L4", "L3", "L2", "L1")
LOWER = ("S1", "L5", "L4")


def public_sweep(session_dir, protocol_file, session_id, bundle):
    validate_seal(protocol_file)
    protocol = yaml.safe_load(protocol_file.read_text())
    session = next(item for item in protocol["sessions"] if item["session_id"] == session_id)
    scan = protocol["geometry"]["longitudinal_scan"]
    rows, images = validate_public_session(
        session_dir, session, set(protocol["information_boundaries"]["actor_forbidden"]),
        waypoints_per_direction=(int(scan["expected_frames_per_complete_session"]) - 1) // 2,
        allow_failed_prefix=protocol["protocol_id"] == "sonogym-stage1-multi-anatomy-capture-v1",
    )
    candidates = []
    for i, (row, image) in enumerate(zip(rows, images)):
        if row["phase"] == "HOME_BASELINE":
            continue
        candidates.extend(extract_actor_patch_candidates(
            image, probe_longitudinal_home_mm=float(row["relative_position_home_mm"][1]),
            relative_angle_rad=float(row["relative_angle_home_rad"]),
            declared_home_angle_rad=float(session["angle_rad"]),
            frame_sequence=i, direction="FORWARD" if row["phase"] == "OUTBOUND_CAUDAL" else "REVERSE",
            patch_spec=bundle["patch_spec"], tracker_config=bundle["tracker_config"],
            column_stride_pixels=int(bundle["column_stride_pixels"]),
            pixel_resolution_mm=float(bundle["pixel_resolution_mm"]),
        ))
    return session, rows, images, candidates


def score_candidates(candidates, bundle):
    if not candidates:
        return np.empty(0), np.empty((0, len(FULL)))
    if tuple(bundle["class_order"]) != FULL:
        raise ValueError("unexpected Group A anatomy order")
    features = np.stack([item.feature for item in candidates]).astype(np.float32)
    primary = positive_probability(bundle["primary_model"], features)
    anatomy_model = bundle["anatomy_model"]
    anatomy = np.zeros((len(candidates), len(FULL)), dtype=np.float64)
    anatomy[:, np.asarray(anatomy_model.classes_, dtype=int)] = anatomy_model.predict_proba(features)
    return primary, anatomy


def maps(candidates, primary, anatomy, bundle, rows):
    spatial = bundle["spatial_map"]
    config = SpatialMapConfig(**dataclass_kwargs(SpatialMapConfig, {
        **spatial, "acceptance_score": float(bundle["acceptance_threshold"])}))
    ordered = bundle["ordered_map"]
    evidence = np.minimum(primary[:, None], anatomy)
    coordinates = np.array([item.coordinate_mm for item in candidates])
    candidate_frames = np.array([item.frame_sequence for item in candidates], dtype=int)
    frame_scores = np.zeros((len(rows), len(FULL)))
    np.maximum.at(frame_scores, candidate_frames, evidence)
    sets = [
        reconstruct_landmark(
            candidates, primary, anatomy[:, index], map_config=config, coordinate_offset_mm=0.0,
            minimum_top_score_margin=float(spatial["minimum_top_event_score_margin"]),
        )[1] for index in range(len(FULL))
    ]

    def ordered_map(names):
        indices = [FULL.index(name) for name in names]
        full = names == FULL
        separation = float(ordered["minimum_adjacent_separation_mm"])
        path = select_ordered_event_path(
            [sets[index] for index in indices], separation,
            first_event_must_be_minimum_coordinate=full and bool(ordered["first_event_must_be_minimum_coordinate"]),
            last_event_must_be_maximum_coordinate=full and bool(ordered["last_event_must_be_maximum_coordinate"]),
            expected_adjacent_separations_mm=tuple(
                float(bundle["expected_adjacent_separations_mm"][index]) for index in indices[:-1]),
            separation_penalty_per_mm=float(ordered["separation_penalty_per_mm"]),
        )
        selected = []
        events = path.events if path else [None] * len(names)
        for name, index, event in zip(names, indices, events):
            offset = float(bundle["coordinate_offsets_mm"][name])
            output = {
                "anatomy": name,
                "actor_status": "SUCCESS" if event else "ABSTAIN",
                "actor_coordinate_mm": float(event.coordinate_mm + offset) if event else None,
                "actor_uncertainty_interval_mm": [value + offset for value in event.support_interval_mm] if event else None,
                "selected_event_coordinate_mm": float(event.coordinate_mm) if event else None,
                "selected_event_score": float(event.score) if event else None,
                "actor_reason": None if event else "NO_COMPLETE_ORDERED_PATH",
                "accepted_event_count": sum(item.accepted for item in sets[index]),
                "events": [asdict(item) for item in sets[index]],
                "supporting_frames": [],
            }
            if event:
                # The frozen map counts all nearby frames for directional support. Report
                # their identities and score-qualified frames separately.
                nearby = np.abs(coordinates - event.coordinate_mm) <= config.direction_support_radius_mm
                match = candidate_frames[nearby]
                informative = np.unique(candidate_frames[nearby & (evidence[:, index] >= config.acceptance_score)])
                output.update(
                    supporting_frames=[rows[i]["frame_sha256"] for i in np.unique(match)],
                    threshold_qualified_supporting_frames=[rows[i]["frame_sha256"] for i in informative],
                    forward_support=event.forward_count, reverse_support=event.reverse_count,
                )
            selected.append(output)
        coords = [item["actor_coordinate_mm"] for item in selected]
        order_valid = bool(path and all(b - a >= separation for a, b in zip(coords, coords[1:])))
        return {
            "map_actor_status": "SUCCESS" if order_valid else "ABSTAIN",
            "map_actor_reason": None if order_valid else "INCOMPLETE_OR_MISORDERED_MAP",
            "ordered_path_score_margin": path.score_margin if path else None,
            "ordered_path_log_score": path.log_score if path else None,
            "predictions": selected,
        }

    return {"full": ordered_map(FULL), "lower": ordered_map(LOWER),
            "frame_scores": frame_scores.tolist(), "candidate_count": len(candidates)}
