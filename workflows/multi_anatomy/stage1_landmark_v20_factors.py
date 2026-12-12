"""Counterfactual anatomical evidence within a fixed measured candidate pool."""

from collections import defaultdict

import numpy as np

from .stage1_landmark_v134a_rules import anchor_error
from .stage1_landmark_v19_factors import anchors_for_scene, bounded_residual


LEVELS = np.arange(1, 6)
N_ARMS = ("N0", "N1", "N2", "N3", "N4", "N5")


def support_partition(left, right, nodes):
    common = left.keys() & right.keys()
    unchanged = {i for i in common if left[i] == right[i]}
    portions = {"unchanged": unchanged, "reassigned": common - unchanged,
                "added": right.keys() - left.keys(), "removed": left.keys() - right.keys(),
                "both_unresolved": nodes.keys() - (left.keys() | right.keys())}
    return {k: {"nodes": sorted(ids), "count": len(ids),
                "points": sum(nodes[i]["point_count"] for i in ids)} for k, ids in portions.items()}


def sigmoid_support(residual):
    return 1 - 2 * bounded_residual(residual)


def quality_signals(record, vector, neural_scale, spacing):
    uncertainty = record["center_uncertainty_mm"]
    geom = 1 / (1 + uncertainty / spacing)
    contrast = record["acoustic"]["contrast"]["quantiles_10_50_90"]
    observation = record["observation"]["pose_cells"]
    acoustic = None if contrast is None else float(np.clip(2 * contrast[1], 0, 1))
    view = float(1 - 1 / max(1, observation))
    semantic = record["semantic"]["median_margin"]
    instance = 1 / (1 + record["instance"]["median_distance"])
    neural = 1 / (1 + np.linalg.norm(vector[112:]) / neural_scale)
    return {"geometry": geom, "acoustic": acoustic, "acquisition": view,
            "semantic": semantic, "instance": instance, "neural": neural}


def quality_weights(signals, cfg):
    floor = cfg["uncertainty_floor"]
    names = {
        "N0": ("geometry",),
        "N1": ("geometry", "observation"),
        "N2": ("geometry", "observation", "semantic"),
        "N3": ("geometry", "observation", "semantic", "instance"),
        "N4": ("geometry", "observation", "neural"),
        "N5": ("geometry", "observation", "semantic", "instance", "neural"),
    }
    obs = [signals[k] for k in ("acoustic", "acquisition") if signals[k] is not None]
    values = {**signals, "observation": float(np.mean(obs)) if obs else None}
    return {k: floor + (1 - floor) * float(np.mean([values[q] for q in family if values[q] is not None]))
            for k, family in names.items()}


def selective_cost(profile, margin):
    """Costs for unresolved followed by L1–L5. A missing profile has zero cost."""
    best = float(max(profile))
    runner = np.sort(profile)[-2]
    credit = max(0.0, min(best, best - runner) - margin)
    conflict = np.maximum.reduce([np.zeros(5), -profile-margin, best-profile-margin])
    reward = np.where(profile == best, credit, 0.0)
    return np.r_[credit, conflict - reward]


def selected_margin(profile, level):
    index = level - 1
    value = profile[index]
    other = max(np.delete(profile, index))
    return float(min(value, value - other))


class AssignmentEvidence:
    def __init__(self, nodes, edges, prior, anchors, config):
        self.nodes, self.cfg, self.prior = nodes, config, prior
        self.spacing = prior["prior"]["spacing"]
        self.neighbors = defaultdict(list)
        anchor_ids = anchors_for_scene(anchors, config["anchor_dedup_mm"])
        self.anchor_ids = anchor_ids
        self.anchor_profiles = {}
        self.positions = {i: np.asarray(r["median"]) for i, r in nodes.items()}
        for r in edges:
            i, j = r["nodes"]
            p = np.asarray(r["probabilities"])
            strength = np.clip(np.log(9 * np.maximum(p, config["floor"])) / np.log(9), -1, 1)
            for a, b, vector in ((i, j, strength[::-1]), (j, i, strength)):
                track = nodes[b]["track"] or f"untracked-{b}"
                self.neighbors[a].append((b, track, r["legacy_weight"], vector))
        for i, row in nodes.items():
            scenarios = []
            for k in anchor_ids:
                a = anchors[k]
                offset = (a.get("uncertainty_mm") or 6) * config["anchor_uncertainty_fraction"]
                scenarios.extend([np.array([sigmoid_support(anchor_error(
                    row["s_common"], int(level), {**a, "s": a["s"] + d * offset}, prior["prior"], prior))
                    for level in LEVELS]) for d in (0, -1, 1)])
            self.anchor_profiles[i] = np.array(scenarios).reshape(-1, 3, 5)

    def regions(self, labels):
        region = defaultdict(lambda: defaultdict(list))
        for i, level in labels.items():
            track = self.nodes[i]["track"]
            if track:
                region[level][track].append(i)
        return region

    def node(self, i, labels, groups, *, spatial=False):
        cfg = self.cfg
        row = self.nodes[i]
        by_track = defaultdict(list)
        total_weight = defaultdict(float)
        for j, track, weight, probability in self.neighbors[i]:
            total_weight[track] = max(total_weight[track], weight)
            if j not in labels:
                continue
            q = probability[LEVELS - labels[j] + 4].copy()
            delta = row["s_common"] - self.nodes[j]["s_common"]
            if row["track"] == self.nodes[j]["track"] and row["track"] and abs(delta) >= cfg["order_spacing_fraction"] * self.spacing:
                q = np.maximum(-1, q - cfg["order_cost"] * ((LEVELS-labels[j])*delta > 0))
            by_track[track].append((j, weight, q))
        budget = sum(total_weight.values())
        tracks = {track: np.average([q for _, _, q in records], weights=[w for _, w, _ in records], axis=0)
                  for track, records in by_track.items()}
        contribution = {track: q * total_weight[track] / budget for track, q in tracks.items()}
        relative = sum(contribution.values(), np.zeros(5))
        dominant = max(contribution, key=lambda t: (float(np.ptp(contribution[t])), t), default=None)
        group_score = np.zeros(5)
        group_available = np.zeros(5, dtype=bool)
        for index, level in enumerate(LEVELS):
            peers = groups[int(level)]
            centers = [np.median([self.nodes[j]["s_common"] for j in ids])
                       for track, ids in peers.items() if track != row["track"]]
            if len(centers) < cfg["group_minimum_context_families"]:
                continue
            group_available[index] = True
            residual = (row["s_common"] - np.median(centers)) / (cfg["group_scale_spacing"] * self.spacing)
            group_score[index] = sigmoid_support(residual)
            same = [j for j in peers.get(row["track"], ()) if j != i]
            if spatial and same:
                displacement = (self.positions[i][1:] - np.median([self.positions[j][1:] for j in same], axis=0))
                additional = sigmoid_support(np.linalg.norm(displacement) / (.5 * self.spacing))
                fraction = cfg["group_3d_max_fraction"]
                group_score[index] = (1-fraction)*group_score[index] + fraction*additional
        anchors = self.anchor_profiles[i]
        absolute = anchors[:, 0].mean(0) if len(anchors) else np.zeros(5)
        e, g, a = (cfg[k] for k in ("edge_weight", "group_weight", "anchor_weight"))
        primary = e*relative + g*group_score + a*absolute
        dropped = primary - e*contribution[dominant] if dominant is not None else primary
        anchor_scenarios = [e*relative + g*group_score + a*h for h in anchors.reshape(-1, 5)]
        return {"q": primary, "edge": relative, "group": group_score, "anchor": absolute,
                "group_available": group_available, "anchors": bool(len(anchors)),
                "neighbor_ids": sorted(j for part in by_track.values() for j, _, _ in part),
                "dominant_track": dominant, "scenarios": [primary, dropped, *anchor_scenarios]}

    def score(self, labels, weights, *, spatial=False):
        groups = self.regions(labels)
        profiles = {i: self.node(i, labels, groups, spatial=spatial) for i in self.nodes}
        cost = {i: selective_cost(record["q"], self.cfg["evidence_margin"])
                for i, record in profiles.items()}
        selected = {i: values[labels.get(i, 0)] for i, values in cost.items()}
        n = max(len(self.nodes), 1)
        scores = {arm: sum(selected[i] * weights[i][arm] for i in self.nodes)/n for arm in N_ARMS}
        return scores, profiles, cost

    def matched(self, left, right):
        # Common nodes and incident relations are fixed for both maps. Compare group
        # scores only when both tested assignments have the required other-family support.
        common = left.keys() & right.keys()
        a, b = [{i: m[i] for i in common} for m in (left, right)]
        ga, gb = [self.regions(m) for m in (a, b)]
        changes = {i for i in common if a[i] != b[i]}
        terms = {k: 0.0 for k in ("edge", "group", "anchor")}
        available = dict.fromkeys(terms, 0)
        for i in changes:
            p, q = [self.node(i, m, r) for m, r in ((a, ga), (b, gb))]
            j, k = a[i]-1, b[i]-1
            comparable = {"edge": bool(p["neighbor_ids"]),
                          "group": bool(p["group_available"][j] and q["group_available"][k]),
                          "anchor": p["anchors"] and q["anchors"]}
            for key in terms:
                if comparable[key]:
                    terms[key] += q[key][k] - p[key][j]
                    available[key] += 1
        for k in terms:
            terms[k] = terms[k] / max(1, len(changes)) * self.cfg[f"{k}_weight"]
        return {"advantage": sum(terms.values()) if any(available.values()) else None,
                "factors": terms, "available": available, "common": len(common), "reassigned": len(changes)}
