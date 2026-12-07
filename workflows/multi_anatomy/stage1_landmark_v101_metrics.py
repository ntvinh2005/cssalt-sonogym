"""Summarize the fixed structure metrics with anatomy-level resampling."""

from collections import Counter, defaultdict
from itertools import combinations

import numpy as np

from .stage1_landmark_v8_evaluation import PARTS

HEADLINE = {
    "strict": ("matched_50", "reference"),
    "coverage_75": ("matched_75", "reference"),
}
COVERAGE = {
    **HEADLINE,
    "largest_cluster_coverage": ("best_cluster_points", "reference_points"),
}
BURDEN = ("fragmented", "merged", "duplicate_pure_predictions")
CHALLENGES = ("adjacent", "disconnected", "neighboring_levels")


def anatomies(sessions, arms):
    """Pool repeated sessions of an anatomy before any resampling."""
    rows = defaultdict(list)
    for sid, session in sorted(sessions.items()):
        rows[session["anatomy"]].append((sid, session))
    result = {}
    for name, visits in sorted(rows.items()):
        results = {}
        for arm in arms:
            parts = {}
            for part in PARTS:
                values = [visit["scores"][arm] for _, visit in visits]
                source = [value["groups"][part] for value in values]
                pooled = Counter()
                for item in source:
                    pooled.update({k: v for k, v in item.items() if k != "qualified_purities"})
                purity = [p for item in source for p in item["qualified_purities"]]
                challenges = {}
                for key in CHALLENGES:
                    entries = [value["challenges"][part][key] for value in values]
                    challenges[key] = {k: sum(e[k] for e in entries) for k in ("correct", "scored", "eligible")}
                parts[part] = {**pooled, "purity_sum": sum(purity), "purity_clusters": len(purity),
                               "challenge": challenges}
            results[arm] = parts
        result[name] = {"sessions": [sid for sid, _ in visits], "scores": results}
    return result


def numerator_denominator(rows, arm, part, numerator, denominator):
    p = PARTS if part == "overall" else (part,)
    return np.array([[sum(r["scores"][arm][q][k] for q in p) for k in (numerator, denominator)]
                     for r in rows], dtype=float)


def interval(values):
    return [float(x) for x in np.quantile(values, (.025, .975))]


def estimate(pairs, *, draws, seed):
    """A class without qualified references has an explicitly unavailable interval."""
    pairs = np.asarray(pairs, dtype=float)
    p = pairs[pairs[:, 1] > 0]
    if not len(p):
        return {"anatomies": 0, "matched": 0, "eligible": 0, "micro": None, "macro": None,
                "median": None, "standard_deviation": None, "range": None,
                "micro_interval_95": None, "macro_interval_95": None}
    rates = p[:, 0] / p[:, 1]
    counts = p.sum(axis=0)
    samples = np.random.default_rng(seed).integers(len(p), size=(draws, len(p)))
    trial = p[samples].sum(axis=1)
    return {"anatomies": len(p), "matched": int(counts[0]), "eligible": int(counts[1]),
            "micro": float(counts[0] / counts[1]), "macro": float(rates.mean()),
            "median": float(np.median(rates)),
            "standard_deviation": float(np.std(rates, ddof=1)) if len(p) > 1 else None,
            "range": [float(rates.min()), float(rates.max())],
            "micro_interval_95": interval(trial[:, 0] / trial[:, 1]),
            "macro_interval_95": interval(rates[samples].mean(axis=1))}


def paired(a, b, *, draws, seed):
    """Compare on a shared anatomy denominator and resample paired observations."""
    if not np.array_equal(a[:, 1], b[:, 1]):
        raise ValueError("Comparisons must preserve identical reference denominators")
    present = a[:, 1] > 0
    denominator = a[present, 1]
    difference = b[present, 0] - a[present, 0]
    if not len(denominator):
        return {"anatomies": 0, "macro_difference": None, "macro_interval_95": None,
                "micro_difference": None, "micro_interval_95": None}
    delta = difference / denominator
    trials = np.random.default_rng(seed).integers(len(delta), size=(draws, len(delta)))
    return {"anatomies": len(delta), "macro_difference": float(delta.mean()),
            "macro_interval_95": interval(delta[trials].mean(axis=1)),
            "micro_difference": float(difference.sum() / denominator.sum()),
            "micro_interval_95": interval(difference[trials].sum(axis=1) / denominator[trials].sum(axis=1)),
            "per_anatomy_improved_tied_worse": [int(np.sum(delta > 0)), int(np.sum(delta == 0)),
                                               int(np.sum(delta < 0))]}


def cohort_metrics(sessions, arms, cfg):
    per_anatomy = anatomies(sessions, arms)
    ordered = list(per_anatomy.values())
    boot = {"draws": cfg["bootstrap_draws"], "seed": cfg["bootstrap_seed"]}
    if not ordered:
        raise ValueError("A benchmark cohort must contain at least one anatomy")
    # All class availability and reference denominators must be independent of the actor.
    summaries, comparisons = {}, {}
    for part in ("overall", *PARTS):
        summaries[part] = {arm: {} for arm in arms}
        comparisons[part] = {}
        for metric, (num, den) in COVERAGE.items():
            arrays = {arm: numerator_denominator(ordered, arm, part, num, den) for arm in arms}
            for arm, data in arrays.items():
                summaries[part][arm][metric] = estimate(data, **boot)
            if metric in HEADLINE:
                comparisons[part][metric] = {f"{b}-{a}": paired(arrays[a], arrays[b], **boot)
                                              for a, b in combinations(arms, 2)}
        parts = PARTS if part == "overall" else (part,)
        for arm in arms:
            pooled = Counter()
            challenges = {name: Counter() for name in CHALLENGES}
            for anatomy in ordered:
                for p in parts:
                    source = anatomy["scores"][arm][p]
                    pooled.update({key: value for key, value in source.items() if key != "challenge"})
                    for name in CHALLENGES:
                        challenges[name].update(source["challenge"][name])
            n = pooled["purity_clusters"]
            summaries[part][arm].update(counts=dict(pooled),
                                       mean_qualified_purity=pooled["purity_sum"] / n if n else None,
                                       challenge=challenges)
    return {"anatomies": len(per_anatomy), "per_anatomy": per_anatomy,
            "summary": summaries, "paired": comparisons}


def calibration_selection(sessions, arms, cfg):
    """Keep the decision fixed even when useful structure counts are small."""
    rows = anatomies(sessions, arms)
    ordered = list(rows.values())
    if not ordered or "B0" not in arms:
        raise ValueError("Calibration requires independent anatomies and frozen G0")

    def macro(arm, part, keys):
        p = numerator_denominator(ordered, arm, part, *keys)
        good = p[:, 1] > 0
        return float(np.mean(p[good, 0] / p[good, 1])) if good.any() else None

    base_recovery = {part: {key: macro("B0", part, columns) for key, columns in COVERAGE.items()}
                     for part in ("overall", *PARTS)}
    candidates = {}
    for arm in arms:
        failures = []
        scores = {part: {key: macro(arm, part, columns) for key, columns in COVERAGE.items()}
                  for part in base_recovery}
        for part in base_recovery:
            for key in HEADLINE:
                base, current = base_recovery[part][key], scores[part][key]
                if base is None or current is None:
                    failures.append(f"{part}:{key}:insufficient_reference")
                elif current + 1e-12 < base:
                    failures.append(f"{part}:{key}:lower")
        for part in PARTS:
            key = "largest_cluster_coverage"
            base, current = base_recovery[part][key], scores[part][key]
            if base is not None and current is not None and current + cfg["maximum_class_coverage_loss"] < base:
                failures.append(f"{part}:{key}:lower")
        difference = {k: float(np.mean([sum(r["scores"][arm][p][k] - r["scores"]["B0"][p][k]
                                          for p in ("SAP", "SP")) for r in ordered])) for k in BURDEN}
        failures.extend(k for k in BURDEN if difference[k] > 0)
        sp_excess = [r["scores"][arm]["SP"]["merged"] - r["scores"]["B0"]["SP"]["merged"] for r in ordered]
        recovery = scores["overall"]
        rank = [recovery[key] if recovery[key] is not None else -1 for key in HEADLINE]
        candidates[arm] = {"guards_pass": not failures, "failures": failures,
                           "macro": scores, "mean_SAP_SP_burden_change": difference,
                           "SP_merge_increases": sum(x > 0 for x in sp_excess),
                           "SP_merge_change_by_anatomy": dict(zip(rows, sp_excess)),
                           "rank": [*rank, -float(np.mean(sp_excess)), -sum(difference.values())]}
    passing = [arm for arm in arms if candidates[arm]["guards_pass"]]
    selected = max(passing, key=lambda arm: candidates[arm]["rank"]) if passing else "B0"
    return {"selected": selected, "calibration_anatomies": list(rows), "candidates": candidates}
