"""Offline audits for vertebral consensus on frozen measured memberships."""

from collections import Counter

import numpy as np

from .stage1_landmark_v13_evaluate import maps, point_counts
from .stage1_landmark_v131_evaluate import (
    aggregate as aggregate_v131,
    measure as measure_v131,
    paired_interval,
    reference_domains,
)

OUTCOMES = ("unassigned", "incorrect", "correct")
REASONS = (
    "assigned", "no_frozen_cluster_membership", "no_absolute_start",
    "rejected_sequence", "rejected_propagation", "mixed_level", "ambiguous_boundary",
    "competing_shift", "insufficient_evidence", "outside_scope",
)
REASON_ID = {reason: i for i, reason in enumerate(REASONS)}
MAX_SHIFT_SHARE = .65


def _primary_reason(item, result):
    reason = item.get("reason_code")
    if reason in REASON_ID and reason not in REASONS[:2]:
        return reason
    if reason:
        raise ValueError(f"Unknown unassigned reason: {reason}")

    # Archived methods only carry a prose audit. Do not infer mixed-level support
    # from the generic historical reason "insufficient or mixed association".
    if item["relative"] is None:
        return "rejected_sequence"
    trace = f"{item.get('reason', '')} {result.get('reason', '')}".lower()
    if "competing" in trace:
        return "competing_shift"
    if result.get("first_level") is None:
        return "no_absolute_start"
    return "insufficient_evidence"


def unassigned_reason_map(actor, result):
    """Return one actor-derived reason code for every original measured vertex."""
    membership = actor["membership"]
    output = np.full(len(membership), REASON_ID["no_frozen_cluster_membership"], dtype=np.uint8)
    remaining = set(np.unique(membership[membership >= 0]).tolist())
    for item in result["clusters"]:
        instance = item["id"]
        if instance not in remaining:
            raise ValueError(f"Numbering did not preserve one record per frozen cluster: {instance}")
        remaining.remove(instance)
        reason = "assigned" if item["level"] is not None else _primary_reason(item, result)
        output[membership == instance] = REASON_ID[reason]
    if remaining:
        raise ValueError("Numbering omitted frozen clusters from the reason audit")
    return output


def compare(actor, before, after, ref, baseline=None):
    """Account for every qualified target point in a paired labeling comparison."""
    target = reference_domains(ref)["target_semantic"]
    old, new = (maps(actor, result)[0] for result in (before, after))
    expected = ref["owner"][target]
    old_outcome, new_outcome = (
        (guess[target] > 0).astype(np.uint8) + (guess[target] == expected)
        for guess in (old, new)
    )
    bins = np.bincount(old_outcome * 3 + new_outcome, minlength=9).reshape(3, 3)
    rescued = target & (old == 0) & (new == ref["owner"])
    output = {
        "qualified": int(target.sum()),
        "counts": {
            source: {destination: int(bins[i, j]) for j, destination in enumerate(OUTCOMES)}
            for i, source in enumerate(OUTCOMES)
        },
        "previously_unassigned_numbered": int(bins[0, 1:].sum()),
        "rescued": int(bins[0, 2]),
        "new_wrong": int(bins[0, 1]),
        "corrected": int(bins[1, 2]),
        "previously_correct_preserved": int(bins[2, 2]),
        "previously_correct_damaged": int(bins[2, :2].sum()),
        "previously_numbered_now_unassigned": int(bins[1:, 0].sum()),
        "net_reduction_unassigned": int(bins[0, 1:].sum() - bins[1:, 0].sum()),
    }
    if baseline is not None:
        fragmented = np.zeros(len(target), dtype=bool)
        for row, identity in zip(baseline["references"], ref["references"], strict=True):
            if row["eligible"] and len(row["fragments"]) > 1:
                fragmented[identity["vertices"]] = True
        output["rescued_on_fragmented_references"] = int((rescued & fragmented).sum())
    return output


def _qualified_owners(actor, ref, target):
    """Give each cluster at most one evaluator owner, using target points only."""
    owners = {}
    membership = actor["membership"]
    for cluster in np.unique(membership[target & (membership >= 0)]):
        levels = ref["owner"][target & (membership == cluster)]
        counts = np.bincount(levels, minlength=6)
        owner = counts.argmax()
        if len(levels) >= 3 and counts[owner] >= .85 * len(levels):
            owners[int(cluster)] = int(owner)
    return owners


def _observed_positions(result, owners):
    positions = []
    for position in result.get("positions", []):
        known = sorted({owners[c] for c in position["members"] if c in owners})
        positions.append({"slot": position["slot"], "qualified_owners": known,
                          "owner": known[0] if len(known) == 1 else None})
    return positions


def _latent_positions(result, observed, eligible):
    """Audit internal gaps using two adjacent qualified observed positions."""
    evidence = sorted((p["slot"], p["owner"]) for p in observed if p["owner"] is not None)
    findings = []
    for item in result.get("latent_positions", []):
        slot, guess = item["slot"], item.get("level")
        caudal = max(((s, level) for s, level in evidence if s < slot), default=None)
        cranial = min(((s, level) for s, level in evidence if s > slot), default=None)
        expected = None
        outcome = "unscorable"
        if caudal and cranial:
            left = caudal[1] - (slot - caudal[0])
            right = cranial[1] + (cranial[0] - slot)
            if left != right or left not in range(1, 6):
                outcome = "inconsistent_relative_gap"
            else:
                expected = int(left)
                if guess is not None and guess != expected:
                    outcome = "incorrect_absolute_level"
                elif expected in eligible:
                    outcome = "supported_gap"
                else:
                    outcome = "no_eligible_reference"
        findings.append({"slot": slot, "claimed_level": guess, "expected_level": expected,
                         "outcome": outcome, "caudal_evidence": caudal, "cranial_evidence": cranial})
    return findings


def _duplicate_audit(result, owners):
    # An archived duplicate flag lacks an explicit source/destination pair. Retain
    # the count, but leave its correctness unscorable unless a link was recorded.
    pairs = result.get("duplicates")
    if pairs is None:
        pairs = [{"id": row["id"], "kept": None} for row in result["clusters"] if row["duplicate"]]
    findings = []
    for candidate in pairs:
        dropped = owners.get(candidate["id"])
        kept = owners.get(candidate["kept"])
        status = "unscorable" if dropped is None or kept is None else ("correct" if dropped == kept else "incorrect")
        findings.append({**candidate, "dropped_owner": dropped, "kept_owner": kept, "outcome": status})
    return findings


def _consensus_audit(actor, result, ref, target, supported):
    owners = _qualified_owners(actor, ref, target)
    observed = _observed_positions(result, owners)
    relative_owners = Counter(p["owner"] for p in observed if p["owner"] is not None)
    tracks = {}
    for name, track in result.get("tracks", {}).items():
        track_positions = _observed_positions(track, owners)
        tracks[name] = sorted({p["owner"] for p in track_positions if p["owner"] is not None})
    gaps = _latent_positions(result, observed, set(supported))
    duplicates = _duplicate_audit(result, owners)
    return {
        "observed_positions": observed,
        "known_relative_levels": sorted(relative_owners),
        "inconsistent_observed_positions": sum(len(p["qualified_owners"]) > 1 for p in observed),
        "repeated_qualified_owner_positions": sum(n - 1 for n in relative_owners.values()),
        "track_reference_support": tracks,
        "latent_positions": gaps,
        "latent_outcomes": dict(Counter(f["outcome"] for f in gaps)),
        "duplicates": duplicates,
        "duplicate_outcomes": dict(Counter(f["outcome"] for f in duplicates)),
    }


def _target_shift(absolute, expected, target):
    assigned = target & (absolute > 0)
    support = expected[assigned]
    n_levels = len(np.unique(support))
    offsets = absolute[assigned] - support
    for error, n in Counter(offsets).most_common():
        if not error or n < MAX_SHIFT_SHARE * len(support):
            continue
        if len(np.unique(support[offsets == error])) >= 2:
            return {"informative": True, "shift": int(error), "assigned_levels": n_levels}
    return {"informative": n_levels >= 2, "shift": 0, "assigned_levels": n_levels}


def measure(actor, result, ref, baseline, reference_anchor=None):
    row = measure_v131(actor, result, ref, baseline, reference_anchor)
    absolute = maps(actor, result)[0]
    target = reference_domains(ref)["target_semantic"]
    reason = unassigned_reason_map(actor, result)
    reason_counts = np.bincount(reason[target], minlength=len(REASONS))
    domain = row["domains"]["target_semantic"]
    domain["incorrect"] = domain["assigned"] - domain["correct"]
    if reason_counts[0] != domain["assigned"] or reason_counts[1:].sum() != domain["unknown"]:
        raise ValueError("Primary unassigned reasons do not account for the target denominator")
    return {
        **row,
        "target_levels": {
            str(level): point_counts(ref["owner"], absolute, target & (ref["owner"] == level))
            for level in range(1, 6)
        },
        "unassigned_target": {key: int(reason_counts[i]) for i, key in enumerate(REASONS) if i},
        "target_shift": _target_shift(absolute, ref["owner"], target),
        "consensus": _consensus_audit(actor, result, ref, target, row["supported_levels"]),
    }


def consensus_delta(current, baseline, single_tracks=()):
    """Measure level recoveries and damage without attributing latent hypotheses as observed."""
    old = set(baseline["correct_levels"])
    new = set(current["correct_levels"])
    old_relative = set(baseline["consensus"]["known_relative_levels"])
    new_relative = set(current["consensus"]["known_relative_levels"])
    track_union = set().union(*(x["correct_levels"] for x in single_tracks))
    return {
        "new_correct_levels": sorted(new - old),
        "preserved_correct_levels": sorted(new & old),
        "lost_correct_levels": sorted(old - new),
        "new_correct_relative_positions": sorted(new_relative - old_relative),
        "lost_correct_relative_positions": sorted(old_relative - new_relative),
        "single_track_union": sorted(track_union),
        "beyond_single_track_union": sorted(new - track_union) if single_tracks else None,
        "missed_from_single_track_union": sorted(track_union - new) if single_tracks else None,
        "net_reduction_repeated_owner_positions": (
            baseline["consensus"]["repeated_qualified_owner_positions"]
            - current["consensus"]["repeated_qualified_owner_positions"]
        ),
    }


def _ratio(numerator, denominator):
    return numerator / denominator if denominator else None


def engineering(rows):
    """Apply the preregistered point, L5 and global-shift engineering gates."""
    rows = list(rows.values()) if isinstance(rows, dict) else list(rows)
    target = [r["domains"]["target_semantic"] for r in rows]
    assigned, correct, qualified = (sum(r[k] for r in target) for k in ("assigned", "correct", "qualified"))
    l5_correct = sum(r["L5_first_correct"] for r in rows if r["five_observed"])
    l5_eligible = sum(r["five_observed"] for r in rows)
    informative = sum(r["target_shift"]["informative"] for r in rows)
    shifted = sum(bool(r["target_shift"]["shift"]) for r in rows)
    comparisons = {
        "all_target_accuracy": (correct, qualified, .80),
        "assigned_target_accuracy": (correct, assigned, .90),
        "l5_start_accuracy": (l5_correct, l5_eligible, .80),
        "global_shift_rate": (shifted, informative, .10),
    }
    rates = {}
    for key, (numerator, denominator, threshold) in comparisons.items():
        rate = _ratio(numerator, denominator)
        passed = rate is not None and (rate <= threshold if key == "global_shift_rate" else rate >= threshold)
        rates[key] = {"numerator": numerator, "denominator": denominator, "rate": rate,
                      "threshold": threshold, "pass": passed}
    return {"rates": rates, "pass": all(r["pass"] for r in rates.values())}


def aggregate(rows):
    rows = list(rows.values()) if isinstance(rows, dict) else list(rows)
    summary = aggregate_v131(rows)
    summary["engineering"] = engineering(rows)
    summary["target_levels"] = {
        str(level): {k: sum(r["target_levels"][str(level)][k] for r in rows)
                     for k in ("qualified", "assigned", "correct", "unknown", "off_by_one", "off_by_more")}
        for level in range(1, 6)
    }
    summary["unassigned_target"] = {k: sum(r["unassigned_target"][k] for r in rows) for k in REASONS[1:]}
    summary["domains"]["target_semantic"]["incorrect"] = sum(
        r["domains"]["target_semantic"]["incorrect"] for r in rows
    )
    summary["consensus"] = {}
    for category in ("latent_outcomes", "duplicate_outcomes"):
        counts = Counter()
        for row in rows:
            counts.update(row["consensus"][category])
        summary["consensus"][category] = dict(counts)
    return summary


def paired_targets(candidate, baseline, *, draws=10000, seed=6132):
    """Report paired anatomy bootstrap for point, structure and association changes."""
    definitions = {
        "target_overall": ("domains", "target_semantic", "correct", "qualified"),
        "target_assigned_only": ("domains", "target_semantic", "correct", "assigned"),
        "target_coverage": ("domains", "target_semantic", "assigned", "qualified"),
        "strict": ("numbered_50", "eligible_instances"),
        "coverage_75": ("numbered_75", "eligible_instances"),
        "relative_order": ("order", "different_ordered", "different_total"),
        "same_vertebra": ("order", "same_correct", "same_total"),
    }
    output = {}
    for metric, (*path, numerator, denominator) in definitions.items():
        selected = []
        for items in (candidate, baseline):
            cohort = {}
            for key, entry in items.items():
                for name in path:
                    entry = entry[name]
                cohort[key] = {k: entry.get(k, 0) for k in (numerator, denominator)}
            selected.append(cohort)
        output[metric] = paired_interval(*selected, numerator, denominator, draws=draws, seed=seed)
    return output
