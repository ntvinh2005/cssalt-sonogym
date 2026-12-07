"""Build cross-class candidate edges and calibrate affinity on fitting anatomies."""

from collections import Counter

import numpy as np
from scipy.spatial import cKDTree
from scipy.special import expit

from .stage1_landmark_v10_graph import (
    FEATURE_NAMES as V10_NAMES, _candidate_edges, _neighborhood_geometry, _nodes, _surface_distance,
)
from .stage1_landmark_v10_supervise import _components, _node_targets
from .stage1_landmark_v93_binary import fit_logistic

FEATURES = (*V10_NAMES[:17], "either_TP", "either_SAP", "either_SP", "same_predicted_part",
            "semantic_dot", "semantic_difference", "plausible_common_class",
            "mean_cluster_spatial_residual", "mean_cluster_embedding_residual")


def build_graph(actor, cfg):
    xyz, idx = actor["xyz_mm"], actor["vertex_index"]
    sem, initial, eligible = actor["semantic"], actor["membership"], actor["decoder_eligible"].astype(bool)
    q, embed = actor["probability"], actor["embedding"]
    if not np.array_equal(idx, np.arange(len(xyz))) or np.any((initial >= 0) & ~eligible):
        raise ValueError("Unaligned measured indices or initial memberships")
    if np.any(eligible & ~np.isin(sem, (0, 1, 2))):
        raise ValueError("Protected semantics in the eligible target foreground")
    vertex, selected, first = _nodes(xyz, idx, sem, initial, eligible, cfg["node_mm"])
    n = len(first)
    lookup = vertex[selected]
    size = np.bincount(lookup, minlength=n)
    part, group = sem[first], initial[first]

    def average(values):
        sums = np.zeros((n, values.shape[1]))
        np.add.at(sums, lookup, values[selected])
        return sums / size[:, None]

    center, emb, semantic = average(xyz), average(embed), average(q)
    cross = []
    if n:
        neighborhoods = cKDTree(center).query_ball_point(center, cfg["cross_radius_mm"])
        for u, nearby in enumerate(neighborhoods):
            v = np.asarray(nearby, dtype=int)
            v = v[part[v] != part[u]]
            v = v[np.lexsort((v, np.linalg.norm(center[v] - center[u], axis=1)))]
            for p in range(3):
                cross.extend((min(u, j), max(u, j)) for j in v[part[v] == p][:cfg["cross_neighbors_per_class"]])
    edge = np.unique(np.concatenate((_candidate_edges(center, part, group, cfg),
                                     np.asarray(cross, dtype=int).reshape(-1, 2))), axis=0)
    a, b = edge.T
    distance = _surface_distance(xyz, selected, vertex, size, edge) if len(edge) else np.empty(0)
    delta = np.abs(center[a] - center[b])
    normal, reliability, curvature, density = _neighborhood_geometry(xyz, center, 6)
    agreement = np.minimum(reliability[a], reliability[b])
    cos = np.where(agreement >= .06, np.abs((normal[a] * normal[b]).sum(1)), 0.)
    conf = semantic.max(1)
    both = (group[a] >= 0) & (group[b] >= 0)
    same = both & (group[a] == group[b])
    residual = np.zeros((n, 2))
    for g in np.unique(group[group >= 0]):
        mask = group == g
        for k, feature in enumerate((center, emb)):
            residual[mask, k] = np.linalg.norm(
                feature[mask] - np.average(feature[mask], weights=size[mask], axis=0), axis=1)
    local = distance <= 4
    features = np.column_stack((
        delta, np.linalg.norm(delta, axis=1), distance, cos, agreement,
        (curvature[a] + curvature[b]) / 2, abs(curvature[a] - curvature[b]),
        (density[a] + density[b]) / 2, abs(density[a] - density[b]),
        np.linalg.norm(emb[a] - emb[b], axis=1), np.minimum(conf[a], conf[b]), abs(conf[a] - conf[b]),
        same, both, local, (part[a, None] == np.arange(3)) | (part[b, None] == np.arange(3)),
        part[a] == part[b], (semantic[a] * semantic[b]).sum(1),
        abs(semantic[a] - semantic[b]).sum(1), np.minimum(semantic[a, :3], semantic[b, :3]).max(1),
        (residual[a] + residual[b]) / 2,
    )).astype(np.float32)
    if not np.isfinite(features).all():
        raise ValueError("Invalid graph evidence")
    return dict(xyz_mm=xyz, vertex_index=idx, vertex_node=vertex, node_xyz=center, node_size=size,
                node_part=part, node_g0=group, node_probability=semantic, edge=edge, edge_distance=distance,
                edge_local=local, features=features)


def supervise(graph, ref, owner, expanded):
    """Create evaluator-only evidence from the unchanged qualified references."""
    truth = ref["truth"]
    parts = np.asarray([row["part"] for row in ref["references"]])
    node = graph["vertex_node"]
    part, g0, size = (graph[k] for k in ("node_part", "node_g0", "node_size"))
    instance, level, mixed, mixed_owner, sacrum = _node_targets(node, np.zeros(len(part)), truth, owner,
                                                               np.zeros(len(parts)))
    target_part = np.full(len(part), -1, dtype=int)
    valid = instance >= 0
    target_part[valid] = parts[instance[valid]]
    qualified = (expanded >= 0) & (node >= 0)
    counts = np.zeros((len(part), 5), dtype=int)
    np.add.at(counts, (node[qualified], expanded[qualified]), 1)
    conflict = (np.count_nonzero(counts, axis=1) > 1) | mixed | mixed_owner | sacrum
    node_sem = np.where((counts.max(axis=1) * 4 >= size) & ~conflict, counts.argmax(axis=1), -1)
    instance[conflict] = -1
    level[conflict] = -1
    a, b = graph["edge"].T
    both = (instance[a] >= 0) & (instance[b] >= 0)
    positive = both & (instance[a] == instance[b])
    other = ((node_sem[a] == 4) & (instance[b] >= 0)) | ((node_sem[b] == 4) & (instance[a] >= 0))
    different_owner = (level[a] > 0) & (level[b] > 0) & (level[a] != level[b])
    evidence = np.where(both, 1, np.where(other, 3, np.where(different_owner, 2, 0)))
    target = np.where(evidence > 0, positive, -1).astype(np.int8)
    initial_same = (g0[a] >= 0) & (g0[a] == g0[b])
    cross = part[a] != part[b]
    close = graph["edge_distance"] <= 8
    n_reference = len(parts)
    lo = np.minimum(instance[a], instance[b])
    hi = np.maximum(instance[a], instance[b])
    other_identity = np.maximum(instance[a], instance[b])
    groups = np.where(both, lo * n_reference + hi,
                      n_reference ** 2 + np.minimum(level[a], level[b]) * 6 + np.maximum(level[a], level[b]))
    groups[other] = n_reference ** 2 + 36 + other_identity[other]
    physical = {}
    for i, row in enumerate(ref["references"]):
        at = np.asarray(row["vertices"])
        xyz = graph["xyz_mm"][at]
        _, labels = _components(len(at), cKDTree(xyz).query_pairs(4, output_type="ndarray"))
        for u, component in zip(node[at], labels):
            if u >= 0 and instance[u] == i:
                physical.setdefault(int(u), set()).add(int(component))
    disconnected = np.zeros(len(a), bool)
    for i in np.flatnonzero(positive):
        left, right = physical.get(int(a[i])), physical.get(int(b[i]))
        disconnected[i] = bool(left and right and left.isdisjoint(right))
    hard = (positive & (cross | ~initial_same | disconnected)) | ((target == 0) & (close | initial_same))
    p0, p1 = target_part[a], target_part[b]
    stratum = np.where(both & (p0 == p1), p0, 3)
    for k in range(3):
        stratum[(~both) & (part[a] == k) & (part[b] == k)] = k
    audits = {}
    for name, mask in {
        "same_instance_cross_prediction": positive & cross,
        "SAP_SP_contamination": both & initial_same & (((p0 == 1) & (p1 == 2)) | ((p0 == 2) & (p1 == 1))),
        "SAP_Other_contamination": other & initial_same & (part[a] == 1),
        "nearby_distinct_SAP": both & ~positive & close & (p0 == 1) & (p1 == 1),
        "nearby_distinct_SP": both & ~positive & close & (p0 == 2) & (p1 == 2),
        "disconnected_SAP": disconnected & (p0 == 1),
        "disconnected_SP": disconnected & (p0 == 2),
    }.items():
        audits[name] = {"edges": int(mask.sum()), "identity_groups": len(np.unique(groups[mask]))}
    support = []
    for i, row in enumerate(ref["references"]):
        at = np.asarray(row["vertices"])
        eligible = node[at] >= 0
        support.append({"part": int(parts[i]), "qualified": len(at), "target_eligible": int(eligible.sum()),
                        "correct_routing": int((part[node[at[eligible]]] == parts[i]).sum()),
                        "scorable": row["eligible"]})
    return dict(target=target, evidence=evidence, group=groups, stratum=stratum, hard=hard, node_sem=node_sem,
                audit={"nodes": len(part), "edges": len(a), "local_edges": int(graph["edge_local"].sum()),
                       "cross_predicted_edges": int(cross.sum()), "mixed_nodes": int(conflict.sum()),
                       "qualified_points": int((truth >= 0).sum()), "owner_points": int((owner > 0).sum()),
                       "evidence": dict(Counter(map(int, evidence))), "hard_examples": audits,
                       "representation": support})


def sample(cases, config):
    rng = np.random.default_rng(config["seed"])
    x, y, audit = [], [], {}
    for kind in range(4):
        for label in range(2):
            for hard in (True, False):
                pools = []
                for data in cases:
                    mask = (data["stratum"] == kind) & (data["target"] == label)
                    if hard:
                        mask &= data["hard"]
                    at = np.flatnonzero(mask)
                    if len(at):
                        tiers = data["evidence"][at]
                        probability = np.zeros(len(at))
                        for tier in np.unique(tiers):
                            select = tiers == tier
                            _, inverse, counts = np.unique(data["group"][at[select]], return_counts=True,
                                                           return_inverse=True)
                            probability[select] = 1 / (len(np.unique(tiers)) * len(counts) * counts[inverse])
                        pools.append((data, at, probability))
                if not pools:
                    continue
                n = round(config["draws"] * (config["hard_fraction"] if hard else 1 - config["hard_fraction"]))
                draws = rng.multinomial(n, np.full(len(pools), 1 / len(pools)))
                for (data, at, p), count in zip(pools, draws):
                    take = rng.choice(at, count, replace=True, p=p / p.sum())
                    x.append(data["features"][take])
                    y.extend([label] * count)
                audit[f"{kind}/{label}/{int(hard)}"] = {"draws": n, "anatomies": len(pools)}
    return np.concatenate(x), np.asarray(y), audit


def raw_score(graph, model):
    rows = (graph["features"] - model["mean"]) / model["scale"]
    return rows @ model["coefficient"][:-1] + model["coefficient"][-1]


def fit(cases, cfg):
    x, target, audit = sample(cases, cfg)
    mean, scale = x.mean(0), np.maximum(x.std(0), .001)
    scale[14:16] /= .33
    coefficient, trace = fit_logistic((x - mean) / scale, target, np.full(len(x), 1 / len(x)), penalty=cfg["l2"])
    return {"coefficient": coefficient, "mean": mean, "scale": scale}, {"draws": audit, "loss": trace}


def train(cases, cfg):
    calibration_x, calibration_y, calibration_w = [], [], []
    for fold in (0, 1):
        model, _ = fit(cases[fold::2], cfg)
        test = cases[1 - fold::2]
        for data in test:
            valid = data["target"] >= 0
            if not valid.any():
                continue
            calibration_x.append(raw_score(data, model)[valid])
            calibration_y.append(data["target"][valid])
            calibration_w.append(np.full(valid.sum(), 1 / (valid.sum() * len(cases))))
    x, y, w = map(np.concatenate, (calibration_x, calibration_y, calibration_w))
    calibration, trace = fit_logistic(x[:, None], y, w, penalty=.001, increasing=True)
    model, audit = fit(cases, cfg)
    model["calibration"] = calibration
    model["feature_names"] = np.array(FEATURES)
    audit["anatomy_disjoint_calibration"] = {"edges": len(y), "loss": trace, "coefficients": calibration.tolist(),
        "uncalibrated_brier": float(np.average((expit(x) - y) ** 2, weights=w)),
        "calibrated_brier": float(np.average((expit(x * calibration[0] + calibration[1]) - y) ** 2, weights=w))}
    return model, audit


def predict(graph, model):
    if tuple(model["feature_names"]) != FEATURES:
        raise ValueError("Affinity checkpoint feature mismatch")
    slope, intercept = model["calibration"]
    return expit(raw_score(graph, model) * slope + intercept)
