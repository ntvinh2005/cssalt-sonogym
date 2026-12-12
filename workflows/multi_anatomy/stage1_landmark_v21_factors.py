"""Structured L5–S1 evidence on the exact fixed-pool R2 representation."""

from collections import deque
from types import SimpleNamespace

import numpy as np

from .stage1_landmark_v150_oracle import l5_costs
from .stage1_landmark_v20_factors import selective_cost
from .stage1_transition_v152_evaluate import verify


def lane_balanced(pairs, lanes):
    return np.array([np.median(pairs[lanes == q], axis=0) for q in np.unique(lanes)])


def structured(pairs, extent, endpoint_offset, *, minimum_lanes=0, lanes=None, center=None):
    pairs = np.asarray(pairs, dtype=float).reshape(-1, 2, 3)
    if not len(pairs):
        return None
    local = lane_balanced(pairs, np.asarray(lanes)) if lanes is not None else pairs
    if lanes is not None and len(local) < minimum_lanes:
        return None
    centers = np.median(local, axis=0)
    if center is None:
        center = np.median(local.mean(axis=1), axis=0)
    return {"pairs": pairs, "lanes": lanes, "endpoints": centers, "center": np.asarray(center),
            "local": local, "extent": np.asarray(extent), "fit_endpoint_offset": np.asarray(endpoint_offset)}


def shifted(obs, displacement):
    if obs is None:
        return None
    return {**obs, **{k: obs[k] + displacement for k in ("pairs", "endpoints", "center", "local")}}


def family_costs(labels, nodes, obs, offsets, representation):
    if obs is None:
        return {}, {}
    if representation == "mid":
        return l5_costs({"labels": labels}, nodes, obs["center"], obs["extent"], offsets)
    # Translate frozen midpoint offsets to an L5 endpoint using fitting data only.
    # Use the paired S1 endpoint to check cranial–caudal polarity and separation.
    o = {family: {**profile, "median_mm": np.asarray(profile["median_mm"]) - obs["fit_endpoint_offset"]}
         for family, profile in offsets.items()}
    pairs = obs["pairs"] if representation == "local" else obs["endpoints"][None]
    # Full/reference regions and local observations share the same signed world convention.
    gap = np.linalg.norm(pairs[:, 0] - pairs[:, 1], axis=1)
    valid = (pairs[:, 0, 0] > pairs[:, 1, 0]) & (gap >= 3) & (gap <= 22)
    pairs = pairs[valid]
    if not len(pairs):
        return {}, {}
    details = {}
    for i, level in labels.items():
        if level != 5:
            continue
        r = nodes[i]
        lateral = r["median"][1]
        k = int(np.argmin(abs(pairs[:, 0, 1] - lateral)))
        terms, detail = l5_costs({"labels": {i: 5}}, nodes, pairs[k, 0], obs["extent"], o)
        for family in terms:
            details.setdefault(family, []).extend(detail[family])
    result = {family: float(np.average([rr[1] for rr in rows], weights=[rr[2] for rr in rows]))
              for family, rows in details.items()}
    return result, details


def supported_paths(old, new, edges, anchors, minimum):
    nearby = {i for i, l in new.items() if l == 5 and i in anchors}
    relations = {i: [] for i in new}
    for row in edges:
        i, j = row["nodes"]
        if i not in new or j not in new:
            continue
        p = row["probabilities"]
        index = new[j] - new[i] + 4
        if p[index] >= minimum and index == int(np.argmax(p)):
            relations[i].append(j)
            relations[j].append(i)
    paths = {i: [i] for i in nearby}
    queue = deque(sorted(nearby))
    while queue:
        i = queue.popleft()
        for j in sorted(relations[i]):
            if j not in paths:
                paths[j] = paths[i] + [j]
                queue.append(j)
    changed = {i for i in old.keys() | new.keys() if old.get(i) != new.get(i)}
    return {i: paths.get(i) for i in sorted(changed)}


def legacy(pool, baseline, nodes, offsets, obs, radius, prior, limit, scores):
    items = [{"labels": z, "score": scores[k]} for k,z in pool.items()]
    index = list(pool).index(baseline)
    landmark = (obs["center"], obs["extent"]) if obs is not None else None
    result = verify(SimpleNamespace(by_id=nodes, prior=prior["prior"], priors=prior, cfg={"absolute_anchor_limit":limit}), items, index, offsets, landmark, [radius])
    return {k.split("/")[0]: (list(pool)[v] if v is not None else baseline)
            for k, v in result["choices"].items()}, result


def rescore(profile, quality, landmark, mixing, budget, margin):
    """Replace only the anchor block of the frozen V20 counterfactual score."""
    value = 0.
    for i, row in profile.items():
        original = np.asarray(row["anchor"])
        # A node's L5 fit gives bounded evidence for L5 alone. It supplies no
        # independent evidence for the identities of cranial structures.
        q = np.asarray(row["q"]).copy()
        replacement = np.zeros(5)
        if i in landmark:
            replacement[-1] = 1 - 2*landmark[i] / (1+landmark[i])
        q += budget * mixing * (replacement-original)
        value += quality[i]["N1"] * selective_cost(q, margin)[row["assigned"]]
    return float(value / max(1, len(profile)))


def candidate_evidence(pool, baseline, nodes, offsets, obs, representation, cfg, v20=None, edges=(), *, perturb=True):
    terms = {i: family_costs(z, nodes, obs, offsets, representation) for i,z in pool.items()}
    families = terms[baseline][0]
    if obs is not None and perturb:
        radius = cfg["longitudinal_uncertainty_mm"]
        stress = [{i: family_costs(z, nodes, shifted(obs, [d, 0, 0]), offsets, representation)[0]
                   for i,z in pool.items()} for d in (-radius, radius)]
    else:
        stress = []
    signals = {}
    for i, (scores, details) in terms.items():
        comparable = sorted(scores.keys() & families.keys())
        available = len(comparable) >= cfg["minimum_comparable_families"]
        cost = float(np.mean(list(scores.values()))) if len(scores) >= cfg["minimum_comparable_families"] else None
        def gain(records):
            return float(np.mean([records[baseline][p]-records[i][p] for p in comparable]))
        nominal = gain({baseline: families, i: scores}) if available and i != baseline else 0. if available else None
        robustness = min([nominal, *[gain(records) for records in stress
                         if all(p in records[j] for j in (i,baseline) for p in comparable)]]) if nominal is not None else None
        support = {int(node): val for rs in details.values() for node,val,_ in rs
                   if val <= cfg["landmark_cost_limit"]}
        path = supported_paths(pool[baseline], pool[i], edges, support, cfg["link_minimum_probability"])
        compatible = cost is not None and cost <= cfg["landmark_cost_limit"]
        point_scores = {str(node): val for rs in details.values() for node,val,_ in rs}
        result = {"family": scores, "nodes": details, "common_families": comparable,
                  "cost": cost, "gain": nominal, "robust_gain": robustness, "compatible": compatible,
                  "paths": path, "supported_l5": sorted(support)}
        if v20 is not None:
            profile = v20["assignment_evidence"][str(i)]
            quality = v20["qualities"]
            baseline_energy = v20["scores"][str(i)]["N1"]
            for name, fraction in (("C", 1.), ("joint", cfg["joint_landmark_fraction"])):
                result[name] = (rescore(profile, quality, point_scores, fraction,
                                        cfg["shared_absolute_budget"], .08)
                                if compatible else baseline_energy)
        signals[i] = result
    return signals


def pick(signals, baseline, cfg, order=None, *, guarded=False):
    allowed = []
    for k, row in signals.items():
        if k == baseline:
            continue
        gain = row["robust_gain"] if guarded else row["gain"]
        if gain is None or gain < cfg["minimum_landmark_gain"] or not row["compatible"]:
            continue
        if guarded and any(p is None for p in row["paths"].values()):
            continue
        allowed.append(k)
    if not allowed:
        return baseline
    return min(allowed, key=lambda k: (signals[k][order] if order else -signals[k]["gain"], signals[k]["cost"], k))
