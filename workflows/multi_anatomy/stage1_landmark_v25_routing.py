"""Actor-only semantic admission using frozen probabilities and embedding seeds."""

import numpy as np
from scipy.spatial import cKDTree

from .stage1_landmark_v24_decoder import scaled_embedding
from .stage1_landmark_v91_decoder import decode


def evidence(probability):
    lumbar = probability[:, :3].sum(axis=1)
    conditional = np.divide(
        probability[:, :3], lumbar[:, None], out=np.zeros_like(probability[:, :3]),
        where=lumbar[:, None] > 0,
    )
    part = conditional.argmax(axis=1)
    at = np.arange(len(part))
    return lumbar, conditional, part, probability[at, part]


def eligible(pred, rule):
    probability = pred["probability"]
    lumbar, conditional, part, support = evidence(probability)
    return (
        (lumbar >= rule["lumbar"])
        & (conditional.max(axis=1) >= rule["part_given_lumbar"])
        & (support >= rule["part"])
        & (probability[:, 3] < 0.60)
    ), part


def confidence_route(pred, g0, factor, *, threshold=None, hierarchy=None):
    probability = pred["probability"]
    route = probability.argmax(axis=1)
    admitted = (route < 3) & (probability.max(axis=1) >= (
        g0["semantic_min_probability"] if threshold is None else threshold
    ))
    region = np.where(route == 3, 1, np.where(admitted, 0, -1)).astype(np.int8)
    if hierarchy is not None:
        usable, part = eligible(pred, hierarchy)
        route[usable] = part[usable]
        admitted |= usable
        region[usable] = 0
        ambiguous = (probability[:, 3] < hierarchy["lumbar"]) & ~admitted
        region[ambiguous] = -1
    trace = {}
    result = decode(
        pred["xyz_mm"], probability, g0, factor, embedding=pred["embedding"],
        trace=trace, admission=(route, admitted) if threshold is not None or hierarchy is not None else None,
    )
    return {**result, "semantic": route, "region": region, "admitted": admitted,
            "routing": trace["routing"], "context": np.zeros(len(route), bool),
            "neighbor_embedding": np.full(len(route), np.nan),
            "neighbor_xyz_mm": np.full(len(route), np.nan)}


def context_recovery(pred, baseline, g0, factor, rule, *, spatial):
    """Attach compatible points in one pass. Only frozen accepted vertices vote."""
    xyz = pred["xyz_mm"]
    probability = pred["probability"]
    n = len(xyz)
    out = {k: v.copy() for k, v in baseline.items()}
    member = baseline["membership"]
    seed = (member >= 0) & baseline.get("reliable_seed", np.ones(n, dtype=bool))
    valid, suggested = eligible(pred, rule)
    sacrum_core = xyz[probability[:, 3] >= rule["sacrum_core_probability"]]
    if len(sacrum_core):
        valid &= cKDTree(sacrum_core).query(xyz)[0] > rule["sacrum_clearance_mm"]

    proposals = []
    for part in range(3):
        known = np.flatnonzero(seed & (baseline["semantic"] == part))
        missing = np.flatnonzero((member < 0) & valid & (suggested == part))
        if len(known) < rule["neighbors"] or not len(missing):
            continue
        embedding = scaled_embedding(pred, g0, factor, part)
        neighbors = cKDTree(embedding[known]).query_ball_point(
            embedding[missing], rule["embedding_radius"]
        )
        for i, close in zip(missing, neighbors, strict=True):
            at = known[close]
            if len(at) < rule["neighbors"] or len(np.unique(member[at])) != 1:
                continue
            geo = np.linalg.norm(xyz[at] - xyz[i], axis=1)
            if spatial:
                at = at[geo <= rule["spatial_radius_mm"]]
                if len(at) < rule["neighbors"]:
                    continue
            dist = np.sort(np.linalg.norm(embedding[at] - embedding[i], axis=1))
            proposals.append((float(dist[rule["neighbors"] - 1]), int(i),
                              int(member[at[0]]), part, float(geo.min())))

    budget = int(n * rule["maximum_scene_fraction"])
    counts = np.bincount(member[member >= 0])
    used = np.zeros_like(counts)
    for dist, i, k, part, geo in sorted(proposals):
        if budget == 0:
            break
        if used[k] >= int(counts[k] * rule["maximum_instance_growth"]):
            continue
        out["membership"][i], out["semantic"][i], out["region"][i] = k, part, 0
        out["context"][i] = out["admitted"][i] = True
        out["routing"][i] = "context recovery"
        out["neighbor_embedding"][i], out["neighbor_xyz_mm"][i] = dist, geo
        budget -= 1
        used[k] += 1
    for j, k in enumerate(out["center_instance_id"]):
        if k >= 0 and used[k]:
            at = out["membership"] == k
            out["center_support"][j] = at.sum()
            out["centers_xyz_mm"][j] = np.average(
                xyz[at], axis=0, weights=probability[at, out["center_part"][j]]
            )
    return out


def sacrum_input(pred, actor):
    """The sacral extractor consumes frozen confidence with conflicting routes masked."""
    probability = pred["probability"].copy()
    probability[(actor["semantic"] != 3) & (probability.argmax(axis=1) == 3)] = 0
    probability[pred["semantic"] == 4] = 0
    return probability
