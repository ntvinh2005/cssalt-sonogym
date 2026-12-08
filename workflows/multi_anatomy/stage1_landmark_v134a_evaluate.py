"""Evaluator-only exact-index diagnostics for frozen clusters and whole-case hypotheses."""

from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from .stage1_landmark_v13_evaluate import maps
from .stage1_landmark_v131_evaluate import paired_interval, reference_domains
from .stage1_landmark_v132_evaluate import aggregate, compare, measure
from .stage1_landmark_v132_evaluate import paired_targets as paired_targets_v132
from .stage1_landmark_v133_evaluate import audit_groups, summary as summary_v133


@dataclass(frozen=True)
class PerfectMask:
    indices: np.ndarray
    membership: np.ndarray
    target: np.ndarray
    levels: np.ndarray
    mask: np.ndarray


def perfect_mask(actor, ref):
    """Fix one majority level per original cluster, breaking ties toward L1."""
    indices = np.array(actor["vertex_index"], copy=True)
    membership = np.array(actor["membership"], copy=True)
    target = reference_domains(ref)["target_semantic"]
    owner = np.asarray(ref["owner"])
    if (indices.ndim != 1 or indices.dtype.kind not in "iu"
            or np.unique(indices).size != indices.size):
        raise ValueError("Original measured vertex indices must be unique integers")
    if any(x.shape != indices.shape for x in (membership, target, owner)):
        raise ValueError("Membership, reference and measured vertex arrays must align")
    if not np.isin(owner[target], range(1, 6)).all():
        raise ValueError("A qualified target point has no lumbar level")

    levels = np.zeros(indices.size, dtype=np.int8)
    for cluster in np.unique(membership[target & (membership >= 0)]):
        members = membership == cluster
        counts = np.bincount(owner[target & members].astype(np.intp), minlength=6)
        levels[members] = np.argmax(counts)
    correct = target & (levels == owner)
    for array in (indices, membership, target, levels, correct):
        array.setflags(write=False)
    return PerfectMask(indices, membership, target, levels, correct)


def export_mask(path, oracle):
    """Atomically publish an evaluator-only mask with exact original index values."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", delete=False) as stream:
        temporary = Path(stream.name)
        np.savez_compressed(
            stream, vertex_index=oracle.indices, target_qualified=oracle.target,
            oracle_level=oracle.levels, oracle_correct_mask=oracle.mask,
            oracle_correct_vertex_index=oracle.indices[oracle.mask],
        )
    temporary.replace(path)
    fingerprint = sha256(path.read_bytes()).hexdigest()
    return {"path": str(path), "sha256": fingerprint, "vertices": int(oracle.indices.size),
            "qualified": int(oracle.target.sum()), "oracle_correct": int(oracle.mask.sum())}


def _ratio(numerator, denominator):
    return numerator / denominator if denominator else None


def conditioned(absolute, ref, oracle):
    """Count exact actor agreement on vertices that the frozen Oracle got right."""
    absolute = np.asarray(absolute)
    owner = np.asarray(ref["owner"])
    if absolute.shape != oracle.indices.shape or owner.shape != oracle.indices.shape:
        raise ValueError("Numbering and reference arrays must align with the sealed mask")
    actor_correct = oracle.target & (absolute == owner)
    in_oracle = oracle.mask & actor_correct
    unassigned = int((oracle.mask & (absolute == 0)).sum())
    qualified = int(oracle.target.sum())
    denominator = int(oracle.mask.sum())
    correct = int(in_oracle.sum())
    return {
        "qualified": qualified,
        "oracle_correct": denominator,
        "correct_in_oracle": correct,
        "outside_oracle_correct": int((actor_correct & ~oracle.mask).sum()),
        "oracle_missed": denominator - correct,
        "recoverable_but_incorrectly_numbered": denominator - correct - unassigned,
        "recoverable_but_unassigned": unassigned,
        "oracle_conditioned_accuracy": _ratio(correct, denominator),
        "ceiling": _ratio(denominator, qualified),
        "representation_limited_below_80": bool(qualified and denominator / qualified < .80),
    }


def score(actor, result, ref, base, reference, oracle, context=None):
    """Preserve the archived scoring domains and add the exact Oracle intersection."""
    if not np.array_equal(actor["vertex_index"], oracle.indices):
        raise ValueError("Measured vertex order differs from the sealed Oracle mask")
    if not np.array_equal(actor["membership"], oracle.membership):
        raise ValueError("Frozen membership differs from the sealed Oracle mask")
    value = measure(actor, result, ref, base, reference)
    absolute = maps(actor, result)[0]
    domain = conditioned(absolute, ref, oracle)
    target = value["domains"]["target_semantic"]
    ceiling = value["ceiling"]["target_semantic"]
    if (target["qualified"] != domain["qualified"]
            or target["correct"] != domain["correct_in_oracle"] + domain["outside_oracle_correct"]
            or ceiling["max_correct"] != domain["oracle_correct"]):
        raise ValueError("Exact-index and archived target domains disagree")
    strict = value["conditional"]["strict"]
    high = value["conditional"]["coverage_75"]
    value["oracle_conditioned"] = {
        **domain,
        "target_points_contained_in_clusters": ceiling["covered"],
        "target_cluster_coverage": _ratio(ceiling["covered"], domain["qualified"]),
        "recoverable_strict_structures": strict["recovered"],
        "recovered_strict_correctly_numbered": strict["correct"],
        "recoverable_75_structures": high["recovered"],
        "recovered_75_correctly_numbered": high["correct"],
    }
    if context is not None:
        value["association_3d"] = audit_groups(result, context)
    return value


def whole_case_oracle(actor, candidates, ref, oracle):
    """Select one complete candidate per anatomy by correct target count, breaking ties by input order."""
    if not np.array_equal(actor["vertex_index"], oracle.indices):
        raise ValueError("Candidate actor indices differ from the sealed Oracle mask")
    membership = np.asarray(actor["membership"])
    if not np.array_equal(membership, oracle.membership):
        raise ValueError("Candidate frozen membership differs from the sealed Oracle mask")
    cluster_ids, inverse = np.unique(membership, return_inverse=True)
    cluster_indices = {int(k): i for i, k in enumerate(cluster_ids) if k >= 0}
    best, best_absolute, records, seen = None, None, [], {}
    for i, candidate in enumerate(candidates):
        identity = candidate.get("id", candidate.get("source", i))
        levels = np.zeros(cluster_ids.size, dtype=np.int8)
        for key, level in candidate["labels"].items():
            if int(key) not in cluster_indices or level not in (None, 0, 1, 2, 3, 4, 5):
                raise ValueError(f"Invalid candidate label {key}: {level}")
            levels[cluster_indices[int(key)]] = level or 0
        signature = levels.tobytes()
        record = {"id": identity, "source": candidate.get("source"), "candidate_index": i}
        if signature in seen:
            records.append({**record, "equivalent_candidate_index": seen[signature]})
            continue
        seen[signature] = i
        absolute = levels[inverse]
        counts = conditioned(absolute, ref, oracle)
        correct = counts["correct_in_oracle"] + counts["outside_oracle_correct"]
        scored = {**record, **counts, "target_correct": correct,
                  "target_assigned": int((oracle.target & (absolute > 0)).sum())}
        records.append(scored)
        if best is None or correct > best["target_correct"]:
            best = {**scored, "labels": {cluster: int(levels[index]) or None
                                         for cluster, index in cluster_indices.items()}}
            best_absolute = absolute
    return {"best": best, "absolute": best_absolute, "candidates": records,
            "unique_candidates": len(seen), "tie_break": "first input candidate"}


def summary(rows):
    """Extend the previous anatomy-level summary with the independent Oracle domain."""
    rows = list(rows.values()) if isinstance(rows, dict) else list(rows)
    targets = [row["domains"]["target_semantic"] for row in rows]
    if all("association_3d" in row and target["qualified"]
           for row, target in zip(rows, targets, strict=True)):
        value = summary_v133(rows)
    else:
        value = aggregate(rows)
        rates = [target["correct"] / target["qualified"] for target in targets if target["qualified"]]
        value["reliability"] = {
            "min": min(rates) if rates else None,
            "median": float(np.median(rates)) if rates else None,
            **{f"below_{bound}": sum(rate < bound / 100 for rate in rates) for bound in (20, 50, 80)},
            "assigned_below_50": sum(bool(target["assigned"] and target["correct"] / target["assigned"] < .50)
                                     for target in targets),
        }
        value["first_level_correct"] = sum(row["first_identity_correct"] for row in rows)
    value["reliability"]["complete_abstention"] = sum(
        bool(target["qualified"] and not target["assigned"]) for target in targets
    )
    domains = [row["oracle_conditioned"] for row in rows]
    counts = {key: sum(domain[key] for domain in domains) for key in (
        "qualified", "oracle_correct", "correct_in_oracle", "outside_oracle_correct", "oracle_missed",
        "recoverable_but_incorrectly_numbered", "recoverable_but_unassigned",
        "target_points_contained_in_clusters", "recoverable_strict_structures",
        "recovered_strict_correctly_numbered", "recoverable_75_structures", "recovered_75_correctly_numbered",
    )}
    rates = [domain["oracle_conditioned_accuracy"] for domain in domains if domain["oracle_correct"]]
    value["oracle_conditioned"] = {
        **counts,
        "oracle_conditioned_accuracy": _ratio(counts["correct_in_oracle"], counts["oracle_correct"]),
        "oracle_conditioned_anatomy_macro": float(np.mean(rates)) if rates else None,
        "ceiling": _ratio(counts["oracle_correct"], counts["qualified"]),
        "target_cluster_coverage": _ratio(counts["target_points_contained_in_clusters"], counts["qualified"]),
        "representation_limited_below_80": sum(domain["representation_limited_below_80"] for domain in domains),
    }
    return value


def paired_targets(candidate, baseline, *, draws=10000, seed=6134):
    value = paired_targets_v132(candidate, baseline, draws=draws, seed=seed)
    value["oracle_conditioned"] = paired_interval(
        *({k: row["oracle_conditioned"] for k, row in rows.items()} for rows in (candidate, baseline)),
        "correct_in_oracle", "oracle_correct", draws=draws, seed=seed,
    )
    return value


def preservation(actor, before, after, ref, baseline=None, *, before_score=None, after_score=None):
    value = compare(actor, before, after, ref, baseline)
    counts = value["counts"]
    value["newly_introduced_errors"] = value["new_wrong"] + counts["correct"]["incorrect"]
    value["complete_abstention"] = bool(
        value["qualified"] and sum(row["unassigned"] for row in counts.values()) == value["qualified"]
    )
    if before_score is not None and after_score is not None:
        value["numbered_50_delta"] = after_score["numbered_50"] - before_score["numbered_50"]
        value["numbered_75_delta"] = after_score["numbered_75"] - before_score["numbered_75"]
    return value
