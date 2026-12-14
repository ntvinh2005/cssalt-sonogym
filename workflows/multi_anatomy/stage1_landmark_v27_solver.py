"""Bounded joint structural decoder with the archived E2 likelihoods."""

import warnings

import numpy as np

from .stage1_landmark_v134a_rules import anchor_error
from .stage1_landmark_v160_graph import costs, optimize
from .stage1_landmark_v163_reproduce import inversion_pairs


def precedence(nodes, spacing, cfg):
    """Confident track order requires a large gap and disjoint longitudinal IQRs."""
    return [(i, j) for i, j in inversion_pairs(nodes, spacing)
            if nodes[j]["s_common"] - nodes[i]["s_common"] >= cfg["hard_order_spacing"] * spacing
            and nodes[j]["quantiles"][1][0] > nodes[i]["quantiles"][3][0]]


def admissible(labels, order):
    return all(i not in labels or j not in labels or labels[i] >= labels[j] for i, j in order)


def absolute_cost(nodes, anchor, hypothesis, prior, priors, cfg):
    mass = sum(max(.1, r["reliability"]) for r in nodes.values())
    result = {}
    weights = {int(i): w for i,w in hypothesis["family_weights"].items()} if hypothesis else {}
    landmark = (cfg["landmark_budget_nats"] * hypothesis["confidence"] / (1 + hypothesis["cost"])
                if hypothesis else 0.)
    for i, r in nodes.items():
        sacrum = np.zeros(5)
        if anchor is not None and anchor["valid"]:
            residual = np.array([anchor_error(r["s_common"], level, anchor, prior, priors)
                                 for level in range(1, 6)])
            budget = cfg["anchor_cost_nats"] - landmark
            sacrum = budget * (max(.1, r["reliability"]) / mass) * np.minimum(1., residual**2/4)
        sacrum[:4] += landmark * weights.get(i, 0.)
        result[i] = sacrum
    return result


def solve(*args, **kwargs):
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Unrecognized options detected", category=RuntimeWarning)
        return optimize(*args, **kwargs)


def generate(nodes, edges, probabilities, anchors, hypotheses, prior, priors,
             plan, removal_penalty, cfg, attempts):
    if not nodes:
        return []
    order = precedence(nodes, prior["spacing"], cfg)
    weights = {}
    penalties, matrices = costs(nodes, edges, probabilities, prior["spacing"], plan, weights=weights)
    # Minimizing the cost over a keep/drop decision is exactly a pointwise cap.
    # The zero-cost unresolved edge entries remain zero.
    caps = {e:removal_penalty * weights[e] * (.5+.5*float(max(p)))
            for e,p in zip(edges,probabilities,strict=True)}
    robust = {e:np.minimum(mat, caps[e]) for e,mat in matrices.items()}
    valid = [a for a, entry in enumerate(anchors) if entry["valid"]]
    scenarios = [(a, None) for a in valid[:2]]
    if hypotheses:
        h = min(hypotheses, key=lambda x: (x["cost"], -x["weight"]))
        scenarios.insert(min(1, len(scenarios)), (h["sacrum"], h))
    scenarios.append((None, None))
    seen = []
    output = []
    for index in range(attempts):
        anchor, landmark = scenarios[index % len(scenarios)]
        unary = absolute_cost(nodes, anchors[anchor] if anchor is not None else None,
                              landmark, prior, priors, cfg)
        slots, audit = solve(penalties, robust, cfg["solve_seconds"], unary=unary,
                             precedence=order, excluded=seen, minimum_assigned=min(2,len(nodes)))
        labels = {i:slot+1 for i,slot in slots.items()}
        if not admissible(labels,order):
            raise ValueError("MILP incumbent violates track precedence")
        excluded_edges = [e for e,p in matrices.items()
                          if e[0] in slots and e[1] in slots and p[slots[e[0]],slots[e[1]]] > caps[e]]
        output.append({"trial":index, "anchor":anchor, "landmark":landmark, "raw":labels,
                       "dropped_edges":excluded_edges, **audit})
        if slots:
            seen.append(slots)
    return output


def structural_ceiling(nodes, counts, order, seconds):
    """Evaluator-only maximum on the actor's exact hard constraint set."""
    penalties = {i:0. for i in nodes}
    # Unresolved has zero utility. A zero-ownership node has zero reward at every level.
    unary = {i:-np.asarray(counts.get(i,np.zeros(6)),dtype=float)[1:6] for i in nodes}
    slots, audit = solve(penalties, {}, seconds, unary=unary, precedence=order,
                         minimum_assigned=min(2,len(nodes)))
    labels = {i:slot+1 for i,slot in slots.items()}
    if not admissible(labels,order):
        raise ValueError("Evaluator optimum violates the actor constraint set")
    dominant = {i:int(n.argmax()) for i,n in counts.items() if i in nodes}
    mandatory_conflicts = [(i,j,dominant[i],dominant[j]) for i,j in order if i in dominant and j in dominant
                           and dominant[i]<dominant[j]]
    return labels, {**audit, "dominant_order_conflicts":mandatory_conflicts}
