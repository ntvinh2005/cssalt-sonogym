"""Conservatively veto R2 target routing using a separate Other score."""

import numpy as np

from .stage1_landmark_v92_evaluate import PARTS, foreground


def gate(r2_probability, original_semantic, other_score, other_threshold, eligibility_threshold,
         report_other=False):
    """A veto changes eligibility while preserving every retained actor value."""
    original = np.asarray(r2_probability)
    semantic = np.asarray(original_semantic)
    score = np.asarray(other_score)
    if (original.ndim != 2 or original.shape[1] != 4 or semantic.shape != (len(original),)
            or score.shape != semantic.shape or not np.isfinite(score).all()
            or np.any((score < 0) | (score > 1)) or not 0 <= other_threshold <= 1):
        raise ValueError("Expected aligned R2 outputs and binary probability scores")
    if not np.array_equal(original.argmax(axis=1), semantic):
        raise ValueError("Original semantic classes must agree with frozen R2 probabilities")
    previous = foreground(original, eligibility_threshold)
    veto = previous & (score >= other_threshold)
    probabilities = original.copy()
    probabilities[veto] = [0, 0, 0, 1]
    labels = semantic.astype(np.int8, copy=True)
    labels[veto] = 4 if report_other else -1
    display = labels.copy()
    display[(semantic < 3) & ~previous] = -1
    return {"semantic": labels, "display_semantic": display, "decoder_probability": probabilities,
            "rejection": labels < 0, "removed": veto}


def guard_candidate(summary, arm, cfg):
    failures = []
    worst_loss = 0.
    strongest_reduction = []
    for cohort in cfg["selection_cohorts"]:
        baseline = summary["cohorts"][cohort]["G0"]
        current = summary["cohorts"][cohort][arm]
        retained = summary["retention"][cohort][arm]
        reduction = retained["overall"]["qualified_other_reduction"]
        strongest_reduction.append(reduction)
        if reduction + 1e-12 < cfg["minimum_other_relative_reduction"]:
            failures.append(f"{cohort}:other_reduction")
        for part in PARTS:
            loss = retained["per_class"][part]["routing_recall_loss"]
            worst_loss = max(worst_loss, loss)
            if loss > cfg["hard_max_target_routing_loss"] + 1e-12:
                failures.append(f"{cohort}:{part}_routing")
            for key in ("merged", "duplicate_pure_predictions"):
                if current[part][key] > baseline[part][key]:
                    failures.append(f"{cohort}:{part}_{key}")
        for k in ("matched_50", "matched_75"):
            if sum(current[p][k] for p in PARTS) < sum(baseline[p][k] for p in PARTS):
                failures.append(f"{cohort}:{k}")
        if current["SP"]["fragmented"] > baseline["SP"]["fragmented"]:
            failures.append(f"{cohort}:SP_fragmented")
        if (baseline["SAP"]["largest_cluster_reference_coverage"]
                - current["SAP"]["largest_cluster_reference_coverage"] > cfg["maximum_sap_coverage_loss"] + 1e-12):
            failures.append(f"{cohort}:SAP_coverage")
    preservation_failures = [s for s in failures if not s.endswith(":other_reduction")]
    return {"pass": not failures, "failures": failures, "preservation_failures": preservation_failures,
            "worst_routing_recall_loss": worst_loss, "minimum_other_reduction": min(strongest_reduction),
            "rank": [int(not failures), int(not preservation_failures), -len(preservation_failures),
                     int(worst_loss <= cfg["preferred_max_target_routing_loss"] + 1e-12),
                     min(strongest_reduction), -worst_loss]}
