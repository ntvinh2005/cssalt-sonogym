"""Replay V8 matching and evaluate sealed anonymous part instances."""

import argparse
from collections import Counter
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist

from run_stage1_confirmation import file_sha256, read_json

from .stage1_landmark_v5_evaluate import clusters
from .stage1_landmark_v6_data import check, sealed
from .stage1_landmark_v7_study import json_value
from .stage1_landmark_v8_audit import PROTOCOL
from .stage1_landmark_v8_evaluation import PARTS, evaluate, references
from .stage1_landmark_v81_data import receipt
from .stage1_multilane_clouds import read_cloud

COHORTS = {
    "fitting": {"s0010", "s0878", "s0461", "s1361", "s0058", "s1391", "s0014", "s0015"},
    "calibration": {"s1365"},
    "historical_validation": {"s0629", "s1371"},
    "retrospective": {"s1336", "s1082", "s1082_recovery"},
}
EXPECTED_STRICT = {
    "fitting": (108, 118, 145),
    "calibration": (12, 13, 16),
    "historical_validation": (28, 29, 44),
    "retrospective": (34, 36, 43),
}
CHALLENGES = {
    "adjacent": "Closest qualified points of eligible distinct same-part identities within 8 mm, one comparison per identity pair.",
    "neighboring_levels": "Closest qualified points of eligible same-part, same-side identities on consecutive reference vertebrae. Include every measured separation.",
    "disconnected": "Dominant predicted instance for the two largest qualified 4 mm components of each eligible identity with multiple components. A scored component needs at least half of its points in a predicted instance.",
}


def load_reference(release, case):
    if not any(case in members for members in COHORTS.values()):
        raise ValueError(f"Session outside the authorized V9 evaluation: {case}")
    row = sealed(Path(release) / "dataset.json")["sessions"][case]
    kind = "expanded_reference" if "expanded_reference" in row else "historical_reference"
    path = Path(row[kind])
    check(path, row[kind + "_sha256"])
    with np.load(path, allow_pickle=False) as z:
        record = {key: z[key] for key in ("instance", "owner_level", "semantic", "side", "raw_to_fused", "measured_index")}
    actor = Path(row["actor"])
    check(actor / "A_fused.npz", row["cloud_sha256"])
    check(actor / "A_raw.npz", sealed(actor / "actor.json")["files"]["A_raw.npz"])
    cloud = read_cloud(actor / "A_fused.npz")
    raw = read_cloud(actor / "A_raw.npz")
    n = len(cloud["xyz_mm"])
    np.testing.assert_array_equal(record["measured_index"], np.arange(n))
    mapping = record["raw_to_fused"]
    if len(mapping) != len(raw["frame"]) or np.any((mapping < 0) | (mapping >= n)):
        raise ValueError(f"Invalid archived raw-to-fused correspondence: {case}")
    provenance = {"map": mapping, "frame": raw["frame"], "lane": raw["lane"]}
    return references({**record, "xyz": cloud["xyz_mm"]}, provenance, read_json(PROTOCOL))


def groups_from_membership(membership, semantic, side=None):
    membership = np.asarray(membership)
    semantic = np.asarray(semantic)
    if membership.shape != semantic.shape or membership.ndim != 1:
        raise ValueError("Membership and semantic arrays must index the same measured vertices")
    if membership.dtype.kind != "i" or np.any(membership < -1):
        raise ValueError("Membership must contain integer IDs or -1")
    if side is not None and side.shape != membership.shape:
        raise ValueError("Side array must index the same measured vertices")
    groups = []
    for group in np.unique(membership[membership >= 0]):
        at = np.flatnonzero(membership == group)
        kinds = np.unique(semantic[at])
        hands = np.unique(side[at]) if side is not None else [-1]
        if len(kinds) != 1 or kinds[0] not in (0, 1, 2) or len(hands) != 1:
            raise ValueError(f"Cluster {group} does not represent one lumbar part")
        groups.append({"part": int(kinds[0]), "side": int(hands[0]), "vertices": at, "instance_id": int(group)})
    return groups


def score_prediction(membership, semantic, truth, refs, cfg=None, *, side=None):
    cfg = read_json(PROTOCOL) if cfg is None else cfg
    groups = groups_from_membership(membership, semantic, side)
    score = evaluate(groups, truth, refs, semantic, cfg)
    for row, group in zip(score["clusters"], groups):
        row["instance_id"] = group["instance_id"]
    for c, part in enumerate(PARTS):
        part_rows = [r for r in score["references"] if r["part"] == c and r["eligible"]]
        stats = score["groups"][part]
        eligible_ids = {r["identity"] for r in part_rows}
        pure_predictions = Counter(
            q["dominant"] for q in score["clusters"]
            if q["part"] == c and q["dominant"] in eligible_ids and not q["unresolved"]
        )
        stats["missed"] = stats["reference"] - stats["matched_50"]
        stats["unassigned_measured"] = int(np.sum((semantic == c) & (membership < 0)))
        stats["duplicate_pure_predictions"] = sum(n - 1 for n in pure_predictions.values())
        for r in part_rows:
            if r["matched_cluster"] is not None:
                reason = "matched"
            elif r["semantic_points"] < .5 * r["reference"]:
                reason = "semantic_support_below_50_percent"
            elif r["assigned_correct_part"] < .5 * r["reference"]:
                reason = "same_part_assignment_below_50_percent"
            elif any(score["clusters"][f["cluster"]]["merged"] for f in r["fragments"]):
                reason = "substantial_merge"
            elif len(r["fragments"]) > 1:
                reason = "substantial_fragmentation"
            else:
                reason = "purity_coverage_or_matching"
            r["strict_outcome"] = reason
    return score


def reference_prototypes(embedding, semantic, refs):
    """Decode with evaluator-only centers containing the qualified reference points."""
    membership = np.full(len(semantic), -1, dtype=np.int32)
    alternate = {}
    for c, part in enumerate(PARTS):
        items = [(i, r) for i, r in enumerate(refs) if r["part"] == c and r["eligible"]]
        if not items:
            alternate[part] = {"correct": 0, "query_points": 0}
            continue
        ids = np.array([i for i, _ in items])
        centers = np.array([embedding[r["vertices"]].mean(0) for _, r in items])
        at = np.flatnonzero(semantic == c)
        membership[at] = ids[cdist(embedding[at], centers).argmin(1)]
        # The alternating-index query points do not contribute to their fitted center.
        fit_centers = np.array([embedding[r["vertices"][::2]].mean(0) for _, r in items])
        tests = [r["vertices"][1::2] for _, r in items]
        queries = np.concatenate(tests)
        target = np.repeat(ids, [len(x) for x in tests])
        pred = ids[cdist(embedding[queries], fit_centers).argmin(1)]
        alternate[part] = {"correct": int(np.sum(pred == target)), "query_points": len(queries)}
    return membership, alternate


def challenge_pairs(xyz, refs):
    """Represent each observed challenge once per reference identity or neighboring identity pair."""
    result = {p: {challenge: [] for challenge in CHALLENGES} for p in PARTS}
    for c, part in enumerate(PARTS):
        items = [r for r in refs if r["part"] == c and r["eligible"]]
        for r in items:
            components = sorted(clusters(xyz, r["vertices"], 4., 1), key=len, reverse=True)
            if len(components) >= 2:
                left, right = components[:2]
                gap = float(cKDTree(xyz[right]).query(xyz[left])[0].min())
                result[part]["disconnected"].append((r["identity"], left, right, gap))
        for a, b in combinations(items, 2):
            g, h = a["vertices"], b["vertices"]
            dist, near = cKDTree(xyz[h]).query(xyz[g])
            j = int(np.argmin(dist))
            example = ((a["identity"], b["identity"]), g[j:j + 1], h[near[j:j + 1]], float(dist[j]))
            if dist[j] <= 8.:
                result[part]["adjacent"].append(example)
            first, second = (r["identity"].split("_", 1)[0] for r in (a, b))
            if (a["side"] == b["side"] and first[1:].isdigit() and second[1:].isdigit()
                    and abs(int(first[1:]) - int(second[1:])) == 1):
                result[part]["neighboring_levels"].append(example)
    return result


def score_challenges(membership, pairs):
    output = {}
    for part, strata in pairs.items():
        output[part] = {}
        for kind, rows in strata.items():
            details = []
            for identity, left, right, gap in rows:
                main = [int(np.bincount(membership[x][membership[x] >= 0]).argmax())
                        if np.any(membership[x] >= 0) else -1 for x in (left, right)]
                size = [int(np.sum(membership[x] == i)) if i >= 0 else 0 for x, i in zip((left, right), main)]
                decisive = all(n >= .5 * len(x) for n, x in zip(size, (left, right)))
                correct = decisive and ((main[0] == main[1]) == (kind == "disconnected"))
                details.append({"identity": identity, "measured": [len(left), len(right)], "majority_support": size,
                                "gap_mm": gap, "scored": decisive, "correct": correct})
            output[part][kind] = {"eligible": len(rows), "scored": sum(x["scored"] for x in details),
                                  "correct": sum(x["correct"] for x in details), "examples": details}
    return output


def summary(sessions, arms, *, check_frozen_baselines=True):
    combined = {}
    for cohort, members in COHORTS.items():
        cases = [s for s in members if s in sessions]
        if not cases:
            continue
        combined[cohort] = {}
        for arm in arms:
            by_part = {}
            for p in PARTS:
                sources = [sessions[s]["scores"][arm]["groups"][p] for s in sorted(cases)]
                metrics = {key: sum(x[key] for x in sources) for key in sources[0] if key != "qualified_purities"}
                purities = [v for x in sources for v in x["qualified_purities"]]
                metrics["mean_qualified_cluster_purity"] = np.mean(purities) if purities else None
                metrics["qualified_clusters_for_purity"] = len(purities)
                for field, numerator, denominator in (
                    ("strict_recall", "matched_50", "reference"),
                    ("recall_at_75_percent_coverage", "matched_75", "reference"),
                    ("semantic_conditional_recall", "conditional_matched", "conditional_reference"),
                    ("assigned_reference_coverage", "covered_points", "reference_points"),
                    ("largest_cluster_reference_coverage", "best_cluster_points", "reference_points"),
                ):
                    metrics[field] = metrics[numerator] / metrics[denominator] if metrics[denominator] else None
                for kind in CHALLENGES:
                    challenge = [sessions[s]["scores"][arm]["challenges"][p][kind] for s in sorted(cases)]
                    metrics[kind] = {key: sum(x[key] for x in challenge) for key in ("eligible", "scored", "correct")}
                by_part[p] = metrics
            combined[cohort][arm] = by_part
        if not check_frozen_baselines:
            continue
        c0, c1, n = EXPECTED_STRICT[cohort]
        for arm, expected in (("C0", c0), ("C1", c1)):
            values = combined[cohort][arm].values()
            observed = (sum(q["matched_50"] for q in values), sum(q["reference"] for q in values))
            if observed != (expected, n):
                raise ValueError(f"Frozen {cohort} {arm} baseline changed: {observed}")
        if cohort == "historical_validation":
            observed = tuple((combined[cohort]["C1"][p]["matched_50"], combined[cohort]["C1"][p]["reference"])
                             for p in PARTS)
            if observed != ((15, 17), (11, 17), (3, 10)):
                raise ValueError(f"Frozen validation C1 part results changed: {observed}")
    return combined


def run(release, out, phase, arms=(), freeze=None):
    if "C0" in arms or "C1" in arms or len(set(arms)) != len(arms):
        raise ValueError("Learned arms must be unique and must not include frozen baselines")
    cfg = read_json(PROTOCOL)
    manifest = sealed(release / "dataset.json")
    selection = None
    if phase == "final":
        selection = sealed(freeze) if freeze else None
        if not selection or selection["selected"] not in arms:
            raise ValueError("Final evaluation requires a sealed selection for one of the supplied arms")
        check(release / "dataset.json", selection["dataset_sha256"])
        if "selection_sha256" in selection:
            check(out / "selection.json", selection["selection_sha256"])
            if sealed(out / "selection.json")["selected"] != selection["selected"]:
                raise ValueError("Final selection differs from the pre-held selection")
        cases = set().union(*COHORTS.values())
        # Verify the entire actor submission before opening any held reference files.
        for arm in arms:
            for s in cases:
                check(out / "predictions" / arm / f"{s}.npz", selection["predictions"][arm][s])
    elif phase == "development":
        cases = COHORTS["fitting"] | COHORTS["calibration"]
    else:
        raise ValueError(f"Unknown evaluation phase {phase}")
    if not cases <= manifest["sessions"].keys():
        raise ValueError("An authorized evaluation session is absent from the dataset")
    results = {}
    for case in sorted(cases):
        row = manifest["sessions"][case]
        frozen = Path(row["frozen_clusters"])
        check(frozen, row["frozen_clusters_sha256"])
        record = read_cloud(frozen)
        xyz, semantic = record["xyz_mm"], record["semantic"]
        np.testing.assert_array_equal(record["vertex_index"], np.arange(len(xyz)))
        np.testing.assert_array_equal(xyz, read_cloud(Path(row["actor"]) / "A_fused.npz")["xyz_mm"])
        truth, refs, unknown = load_reference(release, case)
        pairs = challenge_pairs(xyz, refs)
        payload = {"role": row["role"], "anatomy": row["anatomy"], "reference_unknown": unknown,
                   "scores": {}, "offline_reference_assisted": {}}
        for arm in ("C0", "C1", *arms):
            if arm in ("C0", "C1"):
                p, m, side = semantic, record[arm + "__membership"], record[arm + "__side"]
            else:
                actor = read_cloud(out / "predictions" / arm / f"{case}.npz")
                np.testing.assert_array_equal(actor["xyz_mm"], xyz)
                np.testing.assert_array_equal(actor["vertex_index"], record["vertex_index"])
                p, m, side = actor["semantic"], actor["membership"], None
                embedding = actor["embedding"]
                if embedding.ndim != 2 or embedding.shape[0] != len(xyz) or not np.isfinite(embedding).all():
                    raise ValueError(f"Invalid learned embedding for {arm} {case}")
                if arm == "M1" or arm.startswith("M1-"):
                    np.testing.assert_array_equal(p, semantic)
                    np.testing.assert_array_equal(actor["probability"], record["probability"])
                oracle, held_query = reference_prototypes(embedding, p, refs)
                payload["offline_reference_assisted"][arm] = {
                    "full_label_prototypes": score_prediction(oracle, p, truth, refs, cfg)["groups"],
                    "alternating_point_query": held_query,
                }
            payload["scores"][arm] = score_prediction(m, p, truth, refs, cfg, side=side)
            payload["scores"][arm]["challenges"] = score_challenges(m, pairs)
        results[case] = payload
    combined = summary(results, ("C0", "C1", *arms))
    for cohort, table in combined.items():
        print(cohort, {arm: {p: (v["matched_50"], v["reference"]) for p, v in stats.items()}
                       for arm, stats in table.items()}, flush=True)
    receipt(out / ("evaluation.json" if phase == "final" else "evaluation_development.json"),
            json_value({"phase": phase, "selected": selection["selected"] if selection else None,
                        "dataset_sha256": file_sha256(release / "dataset.json"), "sessions": results, "cohorts": combined,
                        "evaluation_protocol_sha256": file_sha256(PROTOCOL),
                        "actor_freeze_sha256": file_sha256(freeze) if freeze else None,
                        "reference_assisted_is_actor_performance": False,
                        "challenge_definitions": CHALLENGES}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("release", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--phase", choices=("development", "final"), required=True)
    parser.add_argument("--arms", nargs="*", default=[])
    parser.add_argument("--freeze", type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    run(args.release, args.out, args.phase, args.arms, args.freeze)
