"""Score actor-only completed maps with the frozen V16 costs and measured factors."""

from collections import defaultdict

import numpy as np

from .stage1_landmark_v134a_rules import anchor_error, label_groups, level_centers
from .stage1_landmark_v160_graph import UNRESOLVED, costs, energy


ARMS = ("F0", "S2", "F1", "F2", "F2-edge", "F3", "F4", "F4-no-node",
        "F4-no-group", "F4-no-anchor", "F4-no-edge", "F5")


def bounded_residual(residual):
    square = np.square(residual)
    return square / (1.0 + square)


def node_reliability(semantic_margin, embedding_dispersion, fragment_dominance):
    """Bound coherence without an absolute-level preference or a single-view penalty."""
    return float(np.mean((np.clip(semantic_margin, 0, 1),
                         1 / (1 + embedding_dispersion), fragment_dominance)))


def group_evidence(labels, nodes, spacing, plan):
    """Leave one observed family out of each robust latent vertebral center."""
    groups = defaultdict(lambda: defaultdict(list))
    for i, level in labels.items():
        row = nodes[i]
        if row["track"]:
            groups[level][row["track"]].append(i)
    detail = {}
    for level, families in sorted(groups.items()):
        positions = {track: float(np.median([nodes[i]["s_common"] for i in members]))
                     for track, members in sorted(families.items())}
        values = np.array(list(positions.values()))
        center = float(np.median(values))
        residuals = {}
        if len(values) >= plan["group_minimum_families"]:
            scale = plan["group_scale_spacing"] * spacing
            for k, track in enumerate(positions):
                residuals[track] = (values[k] - np.median(np.delete(values, k))) / scale
        cost = float(np.mean(bounded_residual(list(residuals.values())))) if residuals else 0.0
        detail[level] = {"members": families, "family_positions_mm": positions,
                         "center_mm": center, "residuals": residuals, "cost": cost}
    sequence = []
    for left, right in zip(detail, list(detail)[1:]):
        # Compare overlapping families, which removes their fixed offsets.
        a, b = (detail[k]["family_positions_mm"] for k in (left, right))
        common = sorted(a.keys() & b.keys())
        if len(common) >= 2:
            observed = float(np.median([a[track] - b[track] for track in common]))
            expected = spacing * (right - left)
            error = (observed - expected) / expected
            sequence.append({"levels": [left, right], "families": common, "observed_mm": observed,
                             "expected_mm": expected, "cost": float(bounded_residual(error))})
    value = (sum(row["cost"] for row in detail.values()) +
             plan["group_sequence_weight"] * sum(row["cost"] for row in sequence)) / 5
    return float(value), detail, sequence


def anchors_for_scene(anchors, dedup_mm):
    # Every map faces the same one-per-region hypotheses. Prefer greater measured support.
    ordered = sorted((k for k, a in enumerate(anchors) if a.get("valid")),
                     key=lambda k: (-anchors[k].get("edge_vertices", 0),
                                    -anchors[k].get("confidence", 0), k))
    kept = []
    for k in ordered:
        if all(np.linalg.norm(np.asarray(anchors[k]["anchor_xyz"]) - anchors[j]["anchor_xyz"]) > dedup_mm
               for j in kept):
            kept.append(k)
    return kept


def anchor_evidence(labels, nodes, anchors, prior, limit, plan):
    """One shared measured boundary per complete assignment and sensitivity scenario."""
    if not labels:
        return {"costs": [1.0] * 3, "hypotheses": [], "chosen": [None] * 3}
    first = max(labels.values())
    center = level_centers(label_groups(labels), nodes)[first]
    hypotheses = []
    for index in anchors_for_scene(anchors, plan["anchor_dedup_mm"]):
        a = anchors[index]
        half_width = (a.get("uncertainty_mm") or 6) * plan["anchor_uncertainty_fraction"]
        errors = [float(anchor_error(center, first, {**a, "s": a["s"] + shift * half_width},
                                     prior["prior"], prior)) for shift in (0, -1, 1)]
        hypotheses.append({"id": index, "s_mm": a["s"], "half_width_mm": half_width,
                           "residuals": errors, "admissible": [abs(e) <= limit for e in errors]})
    chosen, losses = [], []
    for t in range(3):
        best = min((h for h in hypotheses if h["admissible"][t]),
                   key=lambda h: (abs(h["residuals"][t]), h["id"]), default=None)
        chosen.append(best["id"] if best else None)
        losses.append(float(bounded_residual(best["residuals"][t])) if best else 1.0)
    return {"costs": losses, "hypotheses": hypotheses, "chosen": chosen,
            "caudal_level": first, "center_mm": center}


class Factors:
    def __init__(self, nodes, edges, probabilities, prior, anchors, limit, legacy, plan, evidence):
        self.nodes, self.edges, self.p = nodes, [tuple(e) for e in edges], probabilities
        self.prior, self.anchors, self.limit, self.plan = prior, anchors, limit, plan
        self.spacing = prior["prior"]["spacing"]
        self.scale = max(len(nodes), 1)
        self.weights = {}
        self.penalties, self.matrices = costs(nodes, self.edges, probabilities, self.spacing,
                                             legacy, weights=self.weights)
        _, self.order_only = costs(nodes, self.edges, np.ones_like(probabilities) / 9,
                                   self.spacing, legacy)
        self.rich = {i: value * (1 + plan["node_modulation"] * (2 * evidence[i]["reliability"] - 1))
                     for i, value in self.penalties.items()}
        # Optional edge intervention. Center precision is separate from semantic/instance coherence.
        q = {i: 1 / (1 + evidence[i]["center_uncertainty_mm"] / self.spacing) for i in nodes}
        raw = {e: 1 + plan["relationship_modulation"] * (2 * min(q[e[0]], q[e[1]]) - 1)
               for e in self.edges}
        mass = sum(self.weights.values())
        normalizer = sum(self.weights[e] * raw[e] for e in raw) / mass if mass else 1
        self.adjustment = {e: v / normalizer for e, v in raw.items()}

    def score(self, labels, *, detailed=False, group=True, absolute=True):
        if any(i not in self.nodes or not 1 <= level <= 5 for i, level in labels.items()):
            raise ValueError("Unknown node or invalid lumbar level")
        slots = {i: level - 1 for i, level in labels.items()}
        node = {i: (0.0 if i in slots else penalty) / self.scale
                for i, penalty in self.penalties.items()}
        rich = {i: (0.0 if i in slots else penalty) / self.scale
                for i, penalty in self.rich.items()}
        pair, order, adjusted = {}, {}, {}
        for e, matrix in self.matrices.items():
            i, j = e
            index = (slots.get(i, UNRESOLVED), slots.get(j, UNRESOLVED))
            order[e] = self.order_only[e][index] / self.scale
            pair[e] = matrix[index] / self.scale - order[e]
            adjusted[e] = pair[e] * self.adjustment[e]
        n0, n1 = sum(node.values()), sum(rich.values())
        relative, order_cost, reweighted = (sum(x.values()) for x in (pair, order, adjusted))
        g, groups, seq = group_evidence(labels, self.nodes, self.spacing, self.plan) if group else (0.0, {}, [])
        a = (anchor_evidence(labels, self.nodes, self.anchors, self.prior, self.limit, self.plan)
             if absolute else {"costs": [0.0] * 3, "hypotheses": [], "chosen": [None] * 3})
        g *= self.plan["group_weight"]
        a_cost = self.plan["anchor_weight"] * a["costs"][0]
        f1 = n0 + relative + order_cost
        f2 = n1 + relative + order_cost
        total = f2 + g + a_cost
        if not np.isclose(f1 * self.scale, energy(slots, self.penalties, self.matrices), rtol=1e-10):
            raise ValueError("Legacy decomposition changed the V16 energy")
        result = {"F1": f1, "F2": f2, "F2-edge": n1 + reweighted + order_cost, "F3": f2 + g,
                  "F4": total, "F4-no-node": f1 + g + a_cost, "F4-no-group": f2 + a_cost,
                  "F4-no-anchor": f2 + g, "F4-no-edge": n1 + order_cost + g + a_cost,
                  "node": n1, "legacy_node": n0, "edge": relative, "order": order_cost,
                  "group": g, "anchor": a_cost, "anchor_detail": a, "group_detail": groups,
                  "sequence": seq}
        if detailed:
            result["node_costs"] = rich
            result["edge_costs"] = [{"edge": list(e), "cost": pair[e] + order[e],
                                     "offset": labels[e[1]] - labels[e[0]] if all(i in labels for i in e) else None}
                                    for e in self.edges]
        return result


def disagreement(left, right, scorer):
    common = left.keys() & right.keys()
    a, b = (scorer.score(m, detailed=True) for m in (left, right))
    parts = {k: float(b[k] - a[k]) for k in ("node", "edge", "order", "group", "anchor", "F4")}
    return {"delta": parts, "changes": [{"node": i, "before": left.get(i), "after": right.get(i)}
                                        for i in sorted(left.keys() | right.keys()) if left.get(i) != right.get(i)],
            "incident_edges": [{"edge": p["edge"], "before_offset": p["offset"], "after_offset": q["offset"],
                                "delta": float(q["cost"] - p["cost"])}
                               for p, q in zip(a["edge_costs"], b["edge_costs"], strict=True)
                               if p["offset"] != q["offset"]],
            "changed_groups": [g for g in sorted(set(a["group_detail"]) | set(b["group_detail"]))
                               if a["group_detail"].get(g) != b["group_detail"].get(g)],
            "common_support_delta": float(scorer.score({i: right[i] for i in common})["F4"] -
                                          scorer.score({i: left[i] for i in common})["F4"])}
