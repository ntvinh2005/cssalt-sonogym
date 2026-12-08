"""Evaluate frozen memberships and numbering without changing either."""

from collections import Counter
from itertools import combinations
from math import isfinite

import numpy as np

from run_stage1_confirmation import read_json
from .stage1_landmark_v8_evaluation import matching
from .stage1_landmark_v13_evaluate import V8, maps, overlaps, point_counts, score
from .stage1_landmark_v13_rules import PARTS


def reference_domains(ref):
    return {
        "owner": ref["lumbar"],
        "target_semantic": ref["lumbar"] & np.isin(ref["part"], range(3)),
        "complete_identity": ref["truth"] >= 0,
    }


def membership_matches(ref, baseline, coverage):
    """Reconstruct the original V8 matching without any level constraint."""
    refs = ref["references"]
    clusters = baseline["clusters"]
    return matching(
        overlaps(baseline, refs),
        np.array([c["qualified"] for c in clusters]),
        np.array([len(r["vertices"]) for r in refs]),
        np.equal.outer([c["part"] for c in clusters], [r["part"] for r in refs]),
        np.array([r["eligible"] for r in refs], dtype=bool),
        read_json(V8),
        coverage,
    )


def ceiling(actor, ref, baseline):
    """Evaluate the best possible level labels with one label per frozen cluster."""
    membership = actor["membership"]
    present = membership >= 0
    correct_part = actor["semantic"] == ref["part"]
    domains = {}
    for name, mask in reference_domains(ref).items():
        members = mask & present
        # Different metrics may choose different levels for the same cluster.
        pairs = Counter(zip(membership[members], ref["owner"][members]))
        pairs_with_part = Counter(zip(membership[members & correct_part], ref["owner"][members & correct_part]))
        maxima = {}
        for counts, key in ((pairs, "max_correct"), (pairs_with_part, "max_part_level_correct")):
            best = {}
            for (instance, _), count in counts.items():
                best[instance] = max(best.get(instance, 0), count)
            maxima[key] = sum(best.values())
        domains[name] = {
            "qualified": int(mask.sum()),
            "covered": int(members.sum()),
            "covered_correct_part": int((members & correct_part).sum()),
            **maxima,
        }
    # Any one-to-one match admits assigning its paired cluster the required level.
    domains["structures"] = {
        "eligible": sum(r["eligible"] for r in ref["references"]),
        "numbered_50": len(membership_matches(ref, baseline, .50)),
        "numbered_75": len(membership_matches(ref, baseline, .75)),
    }
    return domains


def anchor_metrics(anchor, reference_anchor=None):
    """Use the signed cranial coordinate and the same qualified edge proxy as V13."""
    edge = anchor.get("s")
    reference_edge = reference_anchor.get("s") if reference_anchor else None
    valid = bool(anchor["valid"])
    reference_valid = bool(reference_anchor and reference_anchor["valid"])
    scorable = valid and reference_valid and edge is not None and reference_edge is not None
    scorable = scorable and isfinite(edge) and isfinite(reference_edge)
    error = float(edge - reference_edge) if scorable else None
    interval = anchor.get("interval")
    finite_interval = interval is not None and len(interval) == 2 and all(isfinite(u) for u in interval)
    return {
        "valid": valid,
        "reference_valid": reference_valid,
        "scorable": bool(scorable),
        "predicted_edge_mm": None if edge is None or not isfinite(edge) else float(edge),
        "reference_edge_mm": None if reference_edge is None or not isfinite(reference_edge) else float(reference_edge),
        "signed_error_mm": error,
        "absolute_error_mm": None if error is None else abs(error),
        "within_5_mm": None if error is None else abs(error) <= 5,
        "within_10_mm": None if error is None else abs(error) <= 10,
        "interval_width_mm": float(max(interval) - min(interval)) if finite_interval else None,
        "interval_contains_reference": (
            bool(min(interval) <= reference_edge <= max(interval)) if scorable and finite_interval else None
        ),
    }


def _systematic_shift(counts, summary):
    if len(summary["correct_levels"]) == len(summary["supported_levels"]):
        return 0
    return next((error for error, count in counts["signed_errors"].items()
                 if error and count >= .65 * counts["assigned"]), 0)


def _assignment_counts(guessed, expected):
    errors = [p - t for p, t in zip(guessed, expected, strict=True) if p]
    return {
        "recovered": len(expected),
        "assigned": len(errors),
        "correct": sum(e == 0 for e in errors),
        "unknown": len(expected) - len(errors),
        "off_by_one": sum(abs(e) == 1 for e in errors),
        "off_by_more": sum(abs(e) > 1 for e in errors),
        "signed_errors": dict(Counter(errors)),
    }


def _matched_levels(ref, baseline, coverage):
    return {
        baseline["clusters"][i]["instance_id"]: int(ref["references"][j]["identity"][1])
        for j, i in membership_matches(ref, baseline, coverage).items()
    }


def _relative_pairs(rows):
    counts = dict(same_correct=0, same_total=0, different_ordered=0, different_total=0, duplicate_level=0)
    for (slot_a, owner_a), (slot_b, owner_b) in combinations(rows, 2):
        if owner_a == owner_b:
            counts["same_total"] += 1
            counts["same_correct"] += int(slot_a == slot_b)
        else:
            counts["different_total"] += 1
            counts["different_ordered"] += int((owner_a - owner_b) * (slot_a - slot_b) < 0)
            counts["duplicate_level"] += int(slot_a == slot_b)
    return counts


def _sequence_metrics(result, baseline, match, summary):
    part = {c["instance_id"]: c["part"] for c in baseline["clusters"]}
    labels = {c["id"]: c for c in result["clusters"]}
    independent = {}
    family_levels = {}
    for p, name in enumerate(PARTS):
        chain = result.get("chains", {}).get(name, {})
        observed = chain.get("positions", [])
        matched = [(g["slot"], match[i]) for g in observed for i in g["members"] if i in match]
        absolute = [i for i in match if part[i] == p]
        independent[name] = {
            "positions": len(observed),
            "strict_matches_on_chain": len(matched),
            "relative_pairs": _relative_pairs(matched),
            "final_labeling": _assignment_counts([labels[i]["level"] for i in absolute], [match[i] for i in absolute]),
        }
        family_levels[name] = {match[i] for i in absolute if labels[i]["level"] == match[i]}
    cross_counts = Counter()
    for group in result.get("positions", []):
        for a, b in combinations(group["members"], 2):
            if a in match and b in match and {part[a], part[b]} == {0, 1}:
                cross_counts["total"] += 1
                cross_counts["correct"] += int(match[a] == match[b])
    relative_slots = {c["relative"] for c in labels.values() if c["relative"] is not None}
    represented_owners = {match[i] for i in match if labels[i]["relative"] is not None}
    first_resolved = {match[i] for i in match if labels[i]["relative"] == 1}
    first_observed = max(summary["supported_levels"], default=None)
    return {
        "families": independent,
        "relative_slots": len(relative_slots),
        "known_owners_on_relative_chain": sorted(represented_owners),
        "known_missing_supported_positions": sorted(set(summary["supported_levels"]) - represented_owners),
        "resolved_first_reference_candidates": sorted(first_resolved),
        "first_supported_reference_level": first_observed,
        "first_supported_level_correct": (
            first_observed is not None
            and result.get("first_level") == first_observed
            and first_resolved == {first_observed}
        ),
        "TP_SAP_correspondences": {
            "scorable": cross_counts["total"],
            "correct": cross_counts["correct"],
            "incorrect": cross_counts["total"] - cross_counts["correct"],
            "TP_numbered_levels": sorted(family_levels["TP"]),
            "SAP_numbered_levels": sorted(family_levels["SAP"]),
            "both_numbered_levels": sorted(family_levels["TP"] & family_levels["SAP"]),
        },
        "associated_clusters": sum(c["relative"] is not None for c in labels.values()),
        "cluster_count": len(labels),
    }


def measure(actor, result, ref, baseline, reference_anchor=None):
    """Keep V13 counts intact and add explicit denominator and conditional comparisons."""
    summary = score(actor, result, ref, baseline)
    absolute, _, _, _ = maps(actor, result)
    domains = {
        name: {
            **point_counts(ref["owner"], absolute, mask),
            "part_level_correct": int(
                (mask & (absolute == ref["owner"]) & (absolute > 0) & (actor["semantic"] == ref["part"])).sum()
            ),
        }
        for name, mask in reference_domains(ref).items()
    }
    domains["complete_identity"]["part_instance_level_correct"] = summary["part_instance_level_points"]
    domains["structures"] = {key: summary[key] for key in ("eligible_instances", "numbered_50", "numbered_75")}
    domain_shifts = {name: _systematic_shift(counts, summary) for name, counts in domains.items()
                     if name != "structures"}
    if domain_shifts["owner"] != summary["systematic_shift"]:
        raise ValueError("Owner shift calculation differs from the archived V13 definition")
    levels = {c["id"]: c["level"] for c in result["clusters"]}
    matches = {name: _matched_levels(ref, baseline, threshold)
               for name, threshold in (("strict", .50), ("coverage_75", .75))}
    conditional = {
        name: _assignment_counts([levels[i] for i in paired], list(paired.values()))
        for name, paired in matches.items()
    }
    if domains["complete_identity"]["part_level_correct"] != summary["part_level_points"]:
        raise ValueError("Complete-identity point counts disagree with the archived score")
    if any(r["correct"] > r["assigned"] or r["assigned"] + r["unknown"] != r["qualified"]
           for name, r in domains.items() if name != "structures"):
        raise ValueError("Numbering point-count denominators are inconsistent")
    return {
        **summary,
        "domains": domains,
        "domain_systematic_shifts": domain_shifts,
        "conditional": conditional,
        "anchor": anchor_metrics(result["anchor"], reference_anchor),
        "ceiling": ceiling(actor, ref, baseline),
        "sequence": _sequence_metrics(result, baseline, matches["strict"], summary),
    }


def audit_v13(x, actor, result, ref, baseline, reference_anchor):
    """Record evidence behind the archived V13 result on fitting or calibration cases."""
    numbering = measure(actor, result, ref, baseline, reference_anchor)
    anchor = result["anchor"]
    support = np.asarray(anchor.get("vertices", []), dtype=int)
    semantic_sacrum = actor["semantic"] == 3
    sacrum = ref["sacrum"]
    lumbar = ref["lumbar"]
    ref_edge = numbering["anchor"]["reference_edge_mm"]
    qualified_l5_centers = {}
    for p, name in enumerate(PARTS):
        centers = [float(np.median(x[r["vertices"], 0])) for r in ref["references"]
                   if r["eligible"] and r["part"] == p and r["identity"].startswith("L5_")]
        if centers:
            qualified_l5_centers[name] = float(np.median(centers))
    l5_centroid = float(np.median(list(qualified_l5_centers.values()))) if qualified_l5_centers else None

    positions = result["positions"]
    represented = {i for group in positions for i in group["members"]}
    matches = _matched_levels(ref, baseline, .50)
    by_position = [
        {
            "slot": group["slot"],
            "measured_center_mm": group["center"] if "center" in group else None,
            "strict_reference_levels": dict(Counter(matches[i] for i in group["members"] if i in matches)),
            "members_without_strict_reference_match": [i for i in group["members"] if i not in matches],
        }
        for group in positions
    ]
    reference_rows = baseline["references"]
    slot_span = positions[-1]["slot"] if positions else None
    observed_starts = {matches[i] for i in positions[0]["members"] if i in matches} if positions else set()
    eligible_starts = [h["first_level"] for h in result["hypotheses"] if h["first_level"] is not None]
    refs_per_cluster = {c["instance_id"]: c for c in baseline["clusters"]}
    rows = []
    for item in result["clusters"]:
        i = item["id"]
        member = actor["membership"] == i
        longitudinal = x[member, 0]
        counts = refs_per_cluster[i]
        rows.append({
            "instance_id": i,
            "part": PARTS[item["part"]],
            "strict_reference_level": matches.get(i),
            "qualified_identity_overlap": counts["identities"],
            "qualified_merge": counts["merged"],
            "longitudinal_p05_to_p95_mm": float(np.diff(np.quantile(longitudinal, [.05, .95]))[0]),
            "sequence_support": i in represented,
            "numbering": item,
        })
    return {
        "anchor": {
            **numbering["anchor"],
            "reason": anchor.get("reason"),
            "support_profile": anchor.get("profiles", []),
            "support_interval_mm": anchor.get("support_interval_mm"),
            "semantic_sacrum_vertices": int(semantic_sacrum.sum()),
            "qualified_sacrum_vertices": int(sacrum.sum()),
            "qualified_sacrum_with_sacrum_prediction": int((sacrum & semantic_sacrum).sum()),
            "qualified_lumbar_with_sacrum_prediction": int((lumbar & semantic_sacrum).sum()),
            "selected_vertices": int(support.size),
            "selected_component_vertices": anchor.get("component_vertices"),
            "selected_edge_percentile": 95 if "component_vertices" in anchor else None,
            "selected_qualified_sacrum_extent_mm": (
                [float(np.min(x[support[sacrum[support]], 0])), float(np.max(x[support[sacrum[support]], 0]))]
                if np.any(sacrum[support]) else None
            ),
            "selected_qualified_sacrum": int(sacrum[support].sum()),
            "selected_qualified_lumbar": int(lumbar[support].sum()),
            "predicted_sacrum_reference_support_outside_selected": (
                int((sacrum & semantic_sacrum).sum()) - int((sacrum & semantic_sacrum)[support].sum())
            ),
            "selected_cranial_to_reference_edge": (
                None if ref_edge is None else int((x[support, 0] > ref_edge).sum())
            ),
        },
        "starting_level": {
            "reason": result["reason"],
            "chosen": result["first_level"],
            "candidate_hypotheses": result["hypotheses"],
            "first_position_reference_levels": sorted(observed_starts),
            "eligible_start_hypotheses": eligible_starts,
            "relative_slot_span": slot_span,
            "first_supported_reference_level": numbering["sequence"]["first_supported_reference_level"],
            "first_position_center_to_actor_edge_mm": (
                float(positions[0]["center"] - anchor["s"])
                if positions and "center" in positions[0] and anchor.get("s") is not None else None
            ),
            "qualified_l5_family_centers_mm": qualified_l5_centers,
            "qualified_l5_to_actor_edge_mm": (
                l5_centroid - anchor["s"] if l5_centroid is not None and anchor.get("s") is not None else None
            ),
            "qualified_l5_to_reference_edge_mm": (
                l5_centroid - ref_edge if l5_centroid is not None and ref_edge is not None else None
            ),
        },
        "primary_chain": result["primary"],
        "independent_chains": result["chains"],
        "emitted_positions": positions,
        "cross_chain_pairs": result["cross_chain_pairs"],
        "reference_by_position": by_position,
        "qualified_reference_support": {
            "matched_instances": len(matches),
            "sparse_instance_identities": [r["identity"] for r in reference_rows if not r["eligible"]],
            "strict_reference_failures": {
                r["identity"]: r["strict_outcome"] for r in reference_rows
                if r["eligible"] and r["matched_cluster"] is None
            },
            "unobserved_levels": numbering["unobserved_levels"],
            "qualified_lumbar_points": int(lumbar.sum()),
            "complete_identity_points": int((ref["truth"] >= 0).sum()),
        },
        "clusters": rows,
        "numbering": numbering,
    }


def _ratio(numerator, denominator):
    return float(numerator / denominator) if denominator else None


def _counts(rows, names):
    return {name: sum(r[name] for r in rows) for name in names}


def _summarize_ratios(rows, ratios):
    totals = _counts(rows, sorted({key for pair in ratios.values() for key in pair}))
    for name, (num, denom) in ratios.items():
        available = [r[num] / r[denom] for r in rows if r[denom]]
        totals[name] = _ratio(totals[num], totals[denom])
        totals[f"{name}_anatomy_macro"] = float(np.mean(available)) if available else None
        totals[f"{name}_anatomies"] = len(available)
    return totals


def aggregate(rows):
    """Aggregate one model and rule across anatomies with explicit denominator checks."""
    rows = list(rows)
    if not rows:
        raise ValueError("No anatomy-level results to aggregate")
    point_ratios = {
        "overall_accuracy": ("correct", "qualified"),
        "assigned_accuracy": ("correct", "assigned"),
        "assignment_coverage": ("assigned", "qualified"),
        "part_level_accuracy": ("part_level_correct", "qualified"),
        "abstention_rate": ("unknown", "qualified"),
        "off_by_one_rate": ("off_by_one", "assigned"),
        "off_by_more_rate": ("off_by_more", "assigned"),
    }
    domains = {
        name: _summarize_ratios([r["domains"][name] for r in rows], point_ratios)
        for name in ("owner", "target_semantic", "complete_identity")
    }
    domains["complete_identity"].update(_summarize_ratios(
        [r["domains"]["complete_identity"] for r in rows],
        {"part_instance_level_accuracy": ("part_instance_level_correct", "qualified")},
    ))
    structural_ratios = {
        "numbered_50_recall": ("numbered_50", "qualified"),
        "numbered_75_recall": ("numbered_75", "qualified"),
    }
    structural = _summarize_ratios(
        [dict(r, qualified=r["eligible_instances"]) for r in rows], structural_ratios
    )
    parts = {
        p: _summarize_ratios([r["parts"][p] for r in rows], structural_ratios) for p in PARTS
    }
    for key in ("qualified", "numbered_50", "numbered_75"):
        if sum(row[key] for row in parts.values()) != structural[key]:
            raise ValueError(f"Part and overall denominators disagree for {key}")

    owner = domains["owner"]
    levels = {
        str(i): _counts([r["levels"][str(i)] for r in rows],
                        ("qualified", "assigned", "correct", "unknown", "off_by_one", "off_by_more"))
        for i in range(1, 6)
    }
    for key in ("qualified", "assigned", "correct", "unknown", "off_by_one", "off_by_more"):
        if sum(row[key] for row in levels.values()) != owner[key]:
            raise ValueError(f"Level and owner denominators disagree for {key}")

    errors = [r["anchor"]["signed_error_mm"] for r in rows if r["anchor"]["scorable"]]
    intervals = [r["anchor"]["interval_contains_reference"] for r in rows
                 if r["anchor"]["interval_contains_reference"] is not None]
    absolute_error = np.abs(errors)
    anchor = {
        "valid": sum(r["anchor"]["valid"] for r in rows),
        "coverage": sum(r["anchor"]["valid"] for r in rows) / len(rows),
        "scored": len(errors),
        "signed_bias_mm": float(np.median(errors)) if errors else None,
        "median_absolute_error_mm": float(np.median(absolute_error)) if errors else None,
        "p90_absolute_error_mm": float(np.quantile(absolute_error, .90)) if errors else None,
        "within_5_mm": sum(r["anchor"]["within_5_mm"] is True for r in rows),
        "within_10_mm": sum(r["anchor"]["within_10_mm"] is True for r in rows),
        "interval_scored": len(intervals),
        "interval_contains_reference": sum(intervals),
        "L5_eligible": sum(r["five_observed"] for r in rows),
        "L5_start_correct": sum(r["L5_first_correct"] for r in rows),
    }
    anchor["L5_start_accuracy"] = _ratio(anchor["L5_start_correct"], anchor["L5_eligible"])
    order = {
        key: sum(r["order"].get(key, 0) for r in rows)
        for key in ("different_total", "different_ordered", "same_total", "same_correct", "duplicate_level")
    }
    order["relative_accuracy"] = _ratio(order["different_ordered"], order["different_total"])
    order["same_level_accuracy"] = _ratio(order["same_correct"], order["same_total"])
    return {
        "anatomies": len(rows),
        "anatomies_with_assignments": sum(r["owner"]["assigned"] > 0 for r in rows),
        "exact_observed_chain": sum(r["exact_observed_chain"] for r in rows),
        "systematic_shift_anatomies": sum(bool(r["systematic_shift"]) for r in rows),
        "domains": domains,
        "structures": structural,
        "parts": parts,
        "levels": levels,
        "anchor": anchor,
        "order": order,
        "conditional": {
            name: _summarize_ratios([r["conditional"][name] for r in rows], {
                "overall_accuracy": ("correct", "recovered"),
                "assigned_accuracy": ("correct", "assigned"),
                "assignment_coverage": ("assigned", "recovered"),
            })
            for name in ("strict", "coverage_75")
        },
        "ceiling": {
            name: _summarize_ratios([r["ceiling"][name] for r in rows], {
                "membership_coverage": ("covered", "qualified"),
                "level_accuracy_ceiling": ("max_correct", "qualified"),
                "part_level_accuracy_ceiling": ("max_part_level_correct", "qualified"),
            })
            for name in ("owner", "target_semantic", "complete_identity")
        },
    }


def paired_interval(candidate, baseline, numerator, denominator, *, draws=10000, seed=61):
    """Resample matched anatomies, with both anatomy-macro and structure-micro intervals."""
    if set(candidate) != set(baseline):
        raise ValueError("Bootstrap comparisons need the same anatomy sets")
    available = [key for key in sorted(candidate)
                 if candidate[key][denominator] and baseline[key][denominator]]
    if not available:
        return {"anatomies": 0, "anatomy_macro_difference": None, "anatomy_macro_95_interval": None,
                "micro_difference": None, "micro_95_interval": None}
    a, b = (
        np.asarray([[rows[key][numerator], rows[key][denominator]] for key in available], dtype=float)
        for rows in (candidate, baseline)
    )
    delta = a[:, 0] / a[:, 1] - b[:, 0] / b[:, 1]
    at = np.random.default_rng(seed).integers(0, len(available), (draws, len(available)))
    macro_draws = delta[at].mean(axis=1)
    a_micro, b_micro = a[at].sum(axis=1), b[at].sum(axis=1)
    micro_draws = a_micro[:, 0] / a_micro[:, 1] - b_micro[:, 0] / b_micro[:, 1]
    return {
        "anatomies": len(available),
        "anatomy_macro_difference": float(delta.mean()),
        "anatomy_macro_95_interval": np.quantile(macro_draws, [.025, .975]).tolist(),
        "micro_difference": float(a[:, 0].sum() / a[:, 1].sum() - b[:, 0].sum() / b[:, 1].sum()),
        "micro_95_interval": np.quantile(micro_draws, [.025, .975]).tolist(),
    }
