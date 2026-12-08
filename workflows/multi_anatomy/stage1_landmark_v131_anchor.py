"""Fitting-only sacral edge calibration and actor-only support hypotheses."""

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np

from .stage1_landmark_v5_evaluate import clusters


@dataclass(frozen=True)
class ShapeConfig:
    probability: float = 0.65
    radius_mm: float = 4.0
    minimum_vertices: int = 40
    bin_mm: float = 5.0
    window_mm: float = 10.0
    minimum_width_mm: float = 15.0
    minimum_profile_points: int = 12
    minimum_continuous_bins: int = 3
    minimum_width_fraction: float = 0.65
    minimum_density_fraction: float = 0.50


SHAPE = ShapeConfig()


def _edge(record, name):
    value = record.get(f"{name}_edge", record.get(f"{name}_edge_mm", record.get(name)))
    if isinstance(value, Mapping):
        value = value.get("s") if value.get("valid", True) else None
    if value is None or not np.isfinite(value):
        return None
    return float(value)


def _usable_pairs(records):
    for record in records:
        predicted = _edge(record, "predicted") if record.get("valid", True) else None
        reference = _edge(record, "reference")
        if predicted is not None and reference is not None:
            yield record, predicted, reference


def _rate(count, total):
    return count / total if total else None


def anchor_metrics(records):
    """Use all qualified reference edges for the within-tolerance denominators."""
    records = list(records)
    pairs = list(_usable_pairs(records))
    signed = np.array([predicted-reference for _, predicted, reference in pairs])
    absolute = np.abs(signed)
    reference_count = sum(_edge(record, "reference") is not None for record in records)
    valid_count = sum(record.get("valid", True) and _edge(record, "predicted") is not None
                      for record in records)
    intervals = []
    for record, _, reference in pairs:
        anchor = record.get("predicted")
        interval = record.get("interval", anchor.get("interval") if isinstance(anchor, Mapping) else None)
        if interval is not None and np.isfinite(interval).all():
            lower, upper = interval
            intervals.append((lower <= reference <= upper, upper-lower))
    within5 = int((absolute <= 5).sum())
    within10 = int((absolute <= 10).sum())
    covered = sum(hit for hit, _ in intervals)
    return {
        "scenes": len(records), "reference_edges": reference_count,
        "valid_anchors": valid_count, "comparable_anchors": len(signed),
        "anchor_coverage": _rate(valid_count, len(records)),
        "qualified_anchor_coverage": _rate(len(signed), reference_count),
        "median_signed_error_mm": float(np.median(signed)) if len(signed) else None,
        "mean_signed_error_mm": float(np.mean(signed)) if len(signed) else None,
        "median_absolute_error_mm": float(np.median(absolute)) if len(signed) else None,
        "p90_absolute_error_mm": float(np.quantile(absolute, .9)) if len(signed) else None,
        "within_5_mm": within5, "within_10_mm": within10,
        "within_5_mm_rate": _rate(within5, reference_count),
        "within_10_mm_rate": _rate(within10, reference_count),
        "interval_count": len(intervals), "interval_covered": int(covered),
        "interval_coverage": _rate(covered, len(intervals)),
        "median_interval_width_mm": float(np.median([width for _, width in intervals])) if intervals else None,
    }


def bias_stats(records):
    """Estimate predicted minus reference bias, excluding every held anatomy together."""
    records = list(records)
    pairs = list(_usable_pairs(records))
    residual = np.array([predicted-reference for _, predicted, reference in pairs])
    signed_bias = float(np.median(residual)) if len(pairs) else None
    scale = float(1.4826*np.median(np.abs(residual-signed_bias))) if len(pairs) else None
    groups = [record.get("anatomy", record.get("scene", str(i)))
              for i, (record, _, _) in enumerate(pairs)]
    held_rows = []
    for group, (record, predicted, reference), error in zip(groups, pairs, residual):
        other = np.asarray([key != group for key in groups])
        if other.any():
            held_bias = float(np.median(residual[other]))
            held_rows.append({"anatomy": group, "source": record.get("source"),
                              "predicted_edge": predicted, "reference_edge": reference,
                              "raw_error_mm": float(error), "training_bias_mm": held_bias,
                              "corrected_edge": predicted-held_bias,
                              "corrected_error_mm": float(error-held_bias)})
    return {"bias_mm": signed_bias, "robust_scale_mm": scale, "n": len(pairs),
            "anatomies": len(set(groups)), "original": anchor_metrics(records),
            "leave_one_anatomy_out": held_rows,
            "loo_original": anchor_metrics(held_rows),
            "loo_corrected": anchor_metrics(
                {**row, "predicted_edge": row["corrected_edge"]} for row in held_rows)}


def _lane_edges(x, near, visits):
    if visits is None or not {"map", "lane"} <= visits.keys():
        return []
    mapping, lanes = visits["map"], visits["lane"]
    nearby = np.zeros(len(x), bool)
    nearby[near] = True
    supported = (mapping >= 0) & (mapping < len(x)) & (lanes >= 0)
    mapping, lanes = mapping[supported], lanes[supported]
    selected = nearby[mapping]
    mapping, lanes = mapping[selected], lanes[selected]
    result = []
    for lane in np.unique(lanes):
        by_lane = np.unique(mapping[lanes == lane])
        if len(by_lane) >= 4:
            result.append(float(np.quantile(x[by_lane, 0], .95)))
    return result


def _continuous(mask):
    eligible = np.flatnonzero(mask)
    return np.split(eligible, np.flatnonzero(np.diff(eligible) > 1)+1)


def _profile(x, probability, ids):
    """Build longitudinal profiles on overlapping windows of measured support."""
    ids = ids[np.argsort(x[ids, 0], kind="stable")]
    s = x[ids, 0]
    cfg = SHAPE
    grid = np.arange(np.floor(s[0]/cfg.bin_mm), np.ceil(s[-1]/cfg.bin_mm)+1)*cfg.bin_mm
    starts = np.searchsorted(s, grid-cfg.window_mm/2)
    ends = np.searchsorted(s, grid+cfg.window_mm/2, side="right")
    counts = ends-starts
    width = np.zeros(len(grid))
    lateral = np.zeros(len(grid))
    posterior = np.zeros(len(grid))
    confidence = np.zeros(len(grid))
    symmetry = np.zeros(len(grid))
    for index in np.flatnonzero(counts >= cfg.minimum_profile_points):
        at = ids[starts[index]:ends[index]]
        left, middle, right = np.quantile(x[at, 1], [.1, .5, .9])
        width[index] = right-left
        lateral[index] = middle
        posterior[index] = np.median(x[at, 2])
        confidence[index] = np.median(probability[at, 3])
        symmetry[index] = 2*min(middle-left, right-middle)/max(width[index], 1)
    return ids, grid, counts, width, lateral, posterior, confidence, symmetry


def _shape_candidates(x, probability, visits):
    cfg = SHAPE
    selected = np.flatnonzero((probability[:, 3] >= cfg.probability)
                              & (probability.argmax(axis=1) == 3))
    components = clusters(x, selected, cfg.radius_mm, cfg.minimum_vertices)
    found = []
    for component in components:
        ids, grid, counts, width, lateral, posterior, confidence, symmetry = _profile(x, probability, component)
        s = x[ids, 0]
        initially_broad = (width >= cfg.minimum_width_mm) & (counts >= cfg.minimum_profile_points)
        for run in _continuous(initially_broad):
            if len(run) < cfg.minimum_continuous_bins:
                continue
            seed = run[:cfg.minimum_continuous_bins]
            caudal_width = float(np.median(width[seed]))
            caudal_density = float(np.median(counts[seed]))
            midline = float(np.median(lateral[seed]))
            posterior_center = float(np.median(posterior[seed]))
            posterior_scale = float(np.quantile(np.abs(x[ids[s <= grid[seed[-1]]+cfg.bin_mm/2], 2]
                                                           - posterior_center), .8))
            shape = ((width[run] >= max(cfg.minimum_width_mm, cfg.minimum_width_fraction*caudal_width))
                     & (counts[run] >= max(cfg.minimum_profile_points, cfg.minimum_density_fraction*caudal_density))
                     & (np.abs(lateral[run]-midline) <= max(5., .28*caudal_width))
                     & (np.abs(posterior[run]-posterior_center) <= max(6., 2.*posterior_scale)))
            # Two neighboring changes indicate a transition rather than a single thin slice.
            stops = np.flatnonzero(~shape[:-1] & ~shape[1:])
            stop = int(stops[0]) if len(stops) else len(run)
            if stop < cfg.minimum_continuous_bins:
                continue
            supported = run[:stop]
            core = ids[(s >= grid[run[0]]-cfg.bin_mm/2)
                       & (s <= grid[supported[-1]]+cfg.bin_mm/2)]
            if len(core) < cfg.minimum_vertices:
                continue
            edge = float(np.quantile(x[core, 0], .95))
            near = core[x[core, 0] >= edge-cfg.window_mm]
            y, z = map(float, np.median(x[near, 1:], axis=0))
            lane_edges = _lane_edges(x, near, visits)
            lane_spread = float(np.ptp(lane_edges)) if len(lane_edges) >= 2 else 0.
            half = max(cfg.bin_mm/2, lane_spread/2)
            # Score local width, bilateral balance, probability and lane support.
            # Component length and total point count are not ranking features.
            score = (.34*min(1., caudal_width/30.) + .25*float(np.median(confidence[seed]))
                     + .22*float(np.median(symmetry[seed])) + .09*min(1., len(lane_edges)/3.)
                     + .10*float(shape.mean()))
            found.append({"valid": True, "s": edge, "interval": [edge-half, edge+half],
                          "vertices": np.sort(core), "lateral": midline,
                          "reason": "cranial edge of caudally supported sacral shape",
                          "anchor_xyz": [edge, y, z], "uncertainty_mm": half,
                          "excluded": ids[s > grid[supported[-1]]+cfg.bin_mm/2].tolist(),
                          "source": "shape", "reliability": score,
                          "evidence": {"caudal_start_mm": float(grid[run[0]]),
                                       "caudal_width_mm": caudal_width,
                                       "caudal_profile_points": caudal_density,
                                       "continuous_bins": len(supported),
                                       "first_shape_break_mm": float(grid[run[stop]]) if len(stops) else None,
                                       "tracked_lane_edges_mm": lane_edges,
                                       "profile": np.column_stack((grid, counts, width, lateral,
                                                                   posterior, confidence, symmetry)).tolist()}})
    if not found:
        return []
    caudal = min(item["evidence"]["caudal_start_mm"] for item in found)
    for item in found:
        start = item["evidence"]["caudal_start_mm"]
        item["cost"] = float(0.90*(1-item["reliability"])+min(.9, .018*(start-caudal)))
    found.sort(key=lambda item: (item["cost"], item["evidence"]["caudal_start_mm"], item["s"]))
    best = found[0]
    alternatives = [item for item in found[1:] if abs(item["s"]-best["s"]) >= cfg.bin_mm]
    return [best, *alternatives[:1]]


def anchors(x, probability, visits, old_anchor, correction, policy):
    """Construct hypotheses using only frozen actor evidence and fitting-derived statistics."""
    if policy not in {"S0", "S1", "S2", "shape"}:
        raise ValueError(f"Unknown sacral anchor policy {policy!r}")
    bias = correction.get("bias_mm") if isinstance(correction, Mapping) else correction
    scale = correction.get("robust_scale_mm") if isinstance(correction, Mapping) else None
    baseline = {**old_anchor, "source": "S0", "cost": 0., "gap_mean_adjustment": 0.,
                "evidence": {"original_edge_mm": old_anchor.get("s")}}
    if policy == "S0":
        return [baseline]
    calibrated = {**baseline, "source": policy if policy != "shape" else "S1",
                  "evidence": {**baseline["evidence"], "fitting_bias_mm": bias,
                               "fitting_residual_scale_mm": scale}}
    if old_anchor.get("valid") and bias is not None and np.isfinite(bias):
        bias = float(bias)
        if policy == "S2":
            calibrated["gap_mean_adjustment"] = -bias
        else:
            calibrated["s"] -= bias
            if calibrated.get("interval") is not None:
                calibrated["interval"] = [v-bias for v in calibrated["interval"]]
            if calibrated.get("anchor_xyz") is not None:
                calibrated["anchor_xyz"] = [calibrated["s"], *calibrated["anchor_xyz"][1:]]
        if scale is not None:
            calibrated["uncertainty_mm"] = float(scale)
    if policy != "shape":
        return [calibrated]
    candidates = _shape_candidates(x, probability, visits)
    if not candidates:
        return [calibrated]
    if calibrated.get("valid") and all(abs(calibrated["s"]-item["s"]) >= SHAPE.bin_mm
                                       for item in candidates):
        calibrated["cost"] = min(1.5, candidates[0]["cost"]+.35)
        candidates.append(calibrated)
    return candidates


def support_audit(x, result, reference_anchor, reference, prior):
    """Measure observed support disagreement offline without using it as an actor feature."""
    anchor = result["anchor"]
    observed = np.asarray(anchor.get("vertices", []), int)
    qualified = np.asarray(reference_anchor.get("vertices", []), int)
    sacrum = np.asarray(reference["sacrum"], bool)
    lumbar = np.asarray(reference["lumbar"], bool)
    chosen = result.get("positions", [])
    reference_edge = reference_anchor.get("s") if reference_anchor["valid"] else None
    predicted_edge = anchor.get("s")
    error = predicted_edge-reference_edge if predicted_edge is not None and reference_edge is not None else None
    cranial = observed[x[observed, 0] > reference_edge] if reference_edge is not None else np.empty(0, int)
    gap = float(chosen[0]["center"]-predicted_edge) if len(chosen) and predicted_edge is not None else None
    relative_members = {member for position in chosen for member in position["members"]}
    rejected = [row["id"] for row in result.get("clusters", []) if row.get("relative") is None]
    return {
        "anchor_valid": bool(anchor["valid"]), "anchor_reason": anchor.get("reason"),
        "predicted_edge": predicted_edge, "reference_edge": reference_edge,
        "signed_error_mm": error, "absolute_error_mm": abs(error) if error is not None else None,
        "predicted_support": len(observed), "qualified_reference_support": len(qualified),
        "qualified_sacral_points_in_support": int(sacrum[observed].sum()),
        "qualified_lumbar_points_in_support": int(lumbar[observed].sum()),
        "unresolved_points_in_support": int((~(sacrum | lumbar)[observed]).sum()),
        "predicted_anchor_vertices_cranial_to_reference_edge": len(cranial),
        "qualified_lumbar_vertices_in_cranial_extension": int(lumbar[cranial].sum()),
        "reference_support_overlap": int(np.intersect1d(observed, qualified).size),
        "primary_chain": result.get("primary"), "observed_start_gap_mm": gap,
        "expected_l5_gap_mm": prior["gap"],
        "supported_positions": list(chosen),
        "primary_or_fused_chain_members": len(relative_members),
        "rejected_clusters": rejected,
        "hypotheses": result.get("hypotheses", []), "selected_start": result.get("first_level"),
        "numbering_reason": result.get("reason"),
    }
