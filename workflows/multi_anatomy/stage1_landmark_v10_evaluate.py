"""Score V10 refinement with the existing anatomical reference protocol."""

from collections import Counter

import numpy as np

from .stage1_landmark_v9_evaluate import PARTS, score_challenges, score_prediction
from .stage1_landmark_v9_evaluate import summary as instance_summary

EXPECTED = {
    "fitting": (133, 129, 145),
    "calibration": (15, 14, 16),
    "historical_validation": (35, 31, 44),
    "retrospective": (38, 36, 43),
}


def evaluate(actor, scene, pairs):
    membership = actor["membership"]
    result = score_prediction(membership, actor["semantic"], scene["truth"], scene["references"])
    result["challenges"] = score_challenges(membership, pairs)
    result["unassigned_all_measured"] = int(np.sum(membership < 0))
    return result


def summarize(sessions, arms):
    output = instance_summary(sessions, arms, check_frozen_baselines=False)
    for cohort, values in output.items():
        baseline = values["A0"]
        established = tuple(sum(q[key] for q in baseline.values())
                            for key in ("matched_50", "matched_75", "reference"))
        if established != EXPECTED[cohort]:
            raise ValueError(f"Frozen G0 comparison changed on {cohort}: {established}")
    return output


def count_pairs(groups, node, truth):
    """Count same and different qualified pairs placed inside the proposed groups."""
    same = different = 0
    for group in groups:
        labels = truth[np.isin(node, group) & (truth >= 0)]
        counts = np.unique(labels, return_counts=True)[1].astype(np.int64)
        supported = int(np.sum(counts * (counts - 1) // 2))
        same += supported
        different += len(labels) * (len(labels) - 1) // 2 - supported
    return same, different


def action_quality(operations, graph, scene):
    node, truth = graph["vertex_node"], scene["truth"]
    rows = []
    for action in operations:
        before = count_pairs(action["before"], node, truth)
        after = count_pairs(action["after"], node, truth)
        delta = (after[0] - before[0]) + (before[1] - after[1])
        if action["kind"] == "discover":
            detected = np.isin(node, action["nodes"]) & (truth >= 0)
            labels, counts = np.unique(truth[detected], return_counts=True)
            supported = [
                len(scene["references"][i]["vertices"]) for i in labels
            ]
            success = any(n >= 6 and n >= .85 * counts.sum() and n >= .5 * total
                          and scene["references"][identity]["part"] == graph["node_part"][action["nodes"][0]]
                          for identity, n, total in zip(labels, counts, supported))
            outcome = "improved" if success else "insufficient_or_unrecovered"
        elif delta != 0:
            outcome = "improved" if delta > 0 else "harmed"
        else:
            outcome = "no_net_qualified_change"
        rows.append({"kind": action["kind"], "same_pairs_before_after": [before[0], after[0]],
                     "different_pairs_before_after": [before[1], after[1]], "outcome": outcome})
    return rows


def edge_partition(graph, actor, labels):
    """Measure anatomical edge agreement after partitioning and count unresolved endpoints."""
    vertex_to_node = graph["vertex_node"]
    indices = np.flatnonzero(vertex_to_node >= 0)
    node_membership = np.full(len(graph["node_part"]), -1)
    node_membership[vertex_to_node[indices]] = actor["membership"][indices]
    a, b = graph["edge"].T
    emitted = (node_membership[a] >= 0) & (node_membership[b] >= 0)
    same = node_membership[a] == node_membership[b]
    output = {}
    for code, part in enumerate(PARTS):
        part_mask = graph["node_part"][a] == code
        output[part] = {}
        for name, mode in (("full", labels["source"] == 1), ("hard_full", (labels["source"] == 1) & labels["hard"]),
                           ("ownership", labels["source"] == 2), ("hard_ownership", (labels["source"] == 2) & labels["hard"])):
            at = part_mask & mode
            pos = at & (labels["target"] == 1)
            neg = at & (labels["target"] == 0)
            output[part][name] = {
                "positive": int(pos.sum()), "negative": int(neg.sum()),
                "joined_positive": int(np.sum(pos & emitted & same)),
                "separated_negative": int(np.sum(neg & emitted & ~same)),
                "unresolved_positive": int(np.sum(pos & ~emitted)),
                "unresolved_negative": int(np.sum(neg & ~emitted)),
            }
    return output


def changes(before, after):
    """Track strict reference transitions and identifiable before-partition cluster outcomes."""
    initial = {q["identity"]: q for q in before["references"] if q["eligible"]}
    final = {q["identity"]: q for q in after["references"] if q["eligible"]}
    passed = {key for key, q in initial.items() if q["matched_cluster"] is not None}
    recovered = {key for key, q in final.items() if q["matched_cluster"] is not None}
    repairs = []
    for i, cluster in enumerate(before["clusters"]):
        if cluster["unresolved"] and not cluster["merged"]:
            continue
        overlaps = {key for key, q in initial.items() if any(f["cluster"] == i for f in q["fragments"])}
        new = overlaps & (recovered - passed)
        if new and (cluster["merged"] or not overlaps & passed):
            repairs.append({"g0_cluster": cluster["instance_id"], "new_strict_matches": sorted(new)})
    return {
        "g0_matched_preserved": sorted(passed & recovered),
        "g0_matched_damaged": sorted(passed - recovered),
        "new_strict_recoveries": sorted(recovered - passed),
        "g0_incorrect_clusters_repaired": repairs,
    }


def aggregate_actions(sessions, arms):
    from .stage1_landmark_v9_evaluate import COHORTS

    result = {}
    for cohort, group in COHORTS.items():
        cases = [sessions[sid] for sid in sorted(group & sessions.keys())]
        if not cases:
            continue
        result[cohort] = {}
        for arm in arms:
            transitions = [case["changes"][arm] for case in cases if arm in case["changes"]]
            operations = [action for case in cases for action in case["action_quality"].get(arm, [])]
            counts = Counter((q["kind"], q["outcome"]) for q in operations)
            result[cohort][arm] = {
                "strict_transition_counts": {
                    key: sum(len(q[key]) for q in transitions) for key in transitions[0]
                } if transitions else {},
                "operation_counts": {f"{kind}/{outcome}": n for (kind, outcome), n in sorted(counts.items())},
                "unassigned_measured": sum(case["scores"][arm]["unassigned_all_measured"] for case in cases),
            }
    return result


def select(cohorts, cfg, arms):
    fit, cal = cohorts["fitting"], cohorts["calibration"]
    evidence = {}
    for arm in arms:
        fit_tp, cal_new, cal_old = fit[arm]["TP"], cal[arm], cal["A0"]
        fail = []
        for key in ("matched_50", "matched_75"):
            if fit_tp[key] < fit["A0"]["TP"][key]:
                fail.append(f"fitting:TP:{key}")
            for part in PARTS:
                if cal_new[part][key] < cal_old[part][key]:
                    fail.append(f"calibration:{part}:{key}")
        coverage = {p: cal_new[p]["largest_cluster_reference_coverage"]
                    - cal_old[p]["largest_cluster_reference_coverage"] for p in PARTS}
        for p, value in coverage.items():
            if value < -cfg["maximum_calibration_class_coverage_loss"]:
                fail.append(f"calibration:{p}:coverage")
        burden = {}
        for key in ("fragmented", "merged", "duplicate_pure_predictions"):
            burden[key] = sum(cal_new[p][key] - cal_old[p][key] for p in PARTS)
            if burden[key] > 0:
                fail.append(f"calibration:{key}")
        focus = ("SAP", "SP")
        high_coverage = sum(cal_new[p]["matched_75"] - cal_old[p]["matched_75"] for p in focus)
        strict = sum(cal_new[p]["matched_50"] - cal_old[p]["matched_50"] for p in focus)
        mean_gain = sum(coverage[p] for p in focus) / len(focus)
        if not (strict > 0 or high_coverage > 0 or sum(burden.values()) < 0
                or mean_gain >= cfg["minimum_calibration_sap_sp_coverage_gain"]):
            fail.append("calibration:no_meaningful_gain")
        evidence[arm] = {"failures": fail, "coverage_delta": coverage, "burden_delta": burden,
                         "rank": [int(not fail), -len(fail),
                                  sum(cal_new[p]["matched_50"] for p in PARTS),
                                  sum(cal_new[p]["matched_75"] for p in PARTS),
                                  -sum(burden.values()), mean_gain]}
    diagnostic = max(arms, key=lambda arm: evidence[arm]["rank"])
    selected = diagnostic if not evidence[diagnostic]["failures"] else "A0"
    return {"selected": selected, "diagnostic_arm": diagnostic, "candidates": evidence}
