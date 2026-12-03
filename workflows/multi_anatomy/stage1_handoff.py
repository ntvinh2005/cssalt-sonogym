"""Export the actor's longitudinal evidence map and query its L4/L5 boundary."""

import numpy as np


def public_axis(rows):
    """Register the Home-relative coordinate against measured robot-base motion."""
    if not rows or any("actor_base_to_ee_position_m" not in row for row in rows):
        return None
    pos = np.asarray([row["actor_base_to_ee_position_m"] for row in rows], dtype=float) * 1000.0
    z = np.asarray([row["relative_position_home_mm"][1] for row in rows], dtype=float)
    if not (np.isfinite(pos).all() and np.isfinite(z).all()) or np.ptp(z) < 30.0:
        return None
    delta = pos - pos[0]
    tangent = (z @ delta) / (z @ z)
    length = np.linalg.norm(tangent)
    if length <= 1e-8:
        return None
    axis = tangent / length
    residual = delta @ axis - z
    rms = float(np.sqrt(np.mean(residual ** 2)))
    return {
        "frame": "ROBOT_BASE", "units": "mm", "home_probe_origin_mm": pos[0].tolist(),
        "increasing_cranial_axis": axis.tolist(), "along_axis_rms_error_mm": rms,
        "along_axis_max_error_mm": float(np.max(np.abs(residual))),
        "longitudinal_sampling_span_mm": float(np.ptp(z)), "fitted_scale": float(length),
        "query_geometry_valid": bool(.8 <= length <= 1.2 and rms <= 3.0),
    }


def make_handoff(case, session, arm, actor_result, rows, acquisition_scope, *, registration=None):
    full, partial = (actor_result[name] for name in ("full", "lower"))
    selected = full if full["map_actor_status"] == "SUCCESS" else partial
    by_name = {item["anatomy"]: item for item in selected["predictions"]}
    axis = public_axis(rows) if registration is None else registration
    result = {
        "schema": "sonogym-phase1-handoff-v1", "patient": case, "session": session, "arm": arm,
        "acquisition_scope": acquisition_scope, "coordinate_frame": "EXECUTED_HOME_RELATIVE_LONGITUDINAL",
        "units": "mm", "map_status": selected["map_actor_status"],
        "map_completeness": ("FULL_SEVEN" if selected is full else "LOWER_WITH_S1_ANCHOR")
        if selected["map_actor_status"] == "SUCCESS" else "ABSTAIN",
        "robot_base_axis": axis, "anchor": None, "landmarks": [],
        "lower_lumbar_boundary": None, "abstention_reason": selected["map_actor_reason"],
    }
    if selected["map_actor_status"] != "SUCCESS":
        return result
    geometry = None
    if axis is not None and axis["query_geometry_valid"]:
        geometry = (np.asarray(axis["home_probe_origin_mm"]), np.asarray(axis["increasing_cranial_axis"]))
    for level, row in by_name.items():
        z = row["actor_coordinate_mm"]
        result["landmarks"].append({
            "level": level, "longitudinal_mm": z,
            "local_evidence_interval_mm": row["actor_uncertainty_interval_mm"],
            "observed_vs_inferred": "OBSERVATION_SUPPORTED_ESTIMATE",
            "evidence_score": row["selected_event_score"],
            "source_observations_sha256": row["supporting_frames"],
            "threshold_qualified_observations_sha256": row["threshold_qualified_supporting_frames"],
            "inferred_axis_point_robot_base_mm": (geometry[0] + z * geometry[1]).tolist() if geometry else None,
        })
    result["anchor"] = "sacrum" if selected is full else "S1"
    lo, hi = by_name["L5"], by_name["L4"]
    interval = (np.array(lo["actor_uncertainty_interval_mm"]) + np.array(hi["actor_uncertainty_interval_mm"])) / 2.0
    # Add discretization and measured projection residual, with no calibrated probability interpretation.
    padding = .75 + (axis["along_axis_rms_error_mm"] if geometry else 0.)
    boundary = (interval + np.array([-padding, padding])).tolist()
    domain = [lo["actor_uncertainty_interval_mm"][0] - padding,
              hi["actor_uncertainty_interval_mm"][1] + padding]
    result["lower_lumbar_boundary"] = {
        "observed_vs_inferred": "INFERRED_FROM_L4_L5_LANDMARK_INTERVALS",
        "ambiguous_transition_mm": boundary,
        "longitudinal_interpretation_domain_mm": domain,
        "separation_mm": hi["actor_coordinate_mm"] - lo["actor_coordinate_mm"],
        "calibrated_probability": None,
    }
    return result


def query_robot_base(handoff, point_mm):
    """Return a longitudinal relation for a robot-base point, with explicit abstention."""
    axis, band = handoff["robot_base_axis"], handoff["lower_lumbar_boundary"]
    point = np.asarray(point_mm, dtype=float)
    if point.shape != (3,) or not np.isfinite(point).all():
        raise ValueError("a finite robot-base point in millimetres is required")
    if band is None or axis is None or not axis["query_geometry_valid"]:
        return {"status": "ABSTAIN", "reason": "NO_REGISTERED_LEVEL_MAP"}
    z = float((point - axis["home_probe_origin_mm"]) @ np.asarray(axis["increasing_cranial_axis"]))
    left, right = band["longitudinal_interpretation_domain_mm"]
    low, high = band["ambiguous_transition_mm"]
    if not left <= z <= right:
        return {"status": "ABSTAIN", "reason": "OUTSIDE_INFERRED_LONGITUDINAL_DOMAIN", "coordinate_mm": z}
    return {"status": "LONGITUDINAL_RELATION_ONLY", "coordinate_mm": z,
            "plausible_level_side_of_boundary": ["L5"] if z < low else ["L4"] if z > high else ["L5", "L4"]}
