"""Fit anonymous ordered groups using measured positions and optional frozen E2."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Position:
    center: float
    start: int
    stop: int
    nodes: tuple
    reward: float


def explicit_e2(card):
    probabilities = card["probabilities"]
    source = probabilities["E2_only"] if "E2_only" in probabilities else probabilities["learned"]
    return {tuple(sorted(edge)): value[4] for edge, value in zip(card["edges"], source, strict=True)}


def group_options(nodes, spacing, e2):
    """Bound candidate diameter while allowing multiple fragments of one family."""
    rows = sorted(nodes, key=lambda node: (node["s_common"], node["id"]))
    candidates = []
    centers = np.asarray([row["s_common"] for row in rows])
    for start in range(len(rows)):
        stop_limit = np.searchsorted(centers, centers[start] + 0.48 * spacing, side="right")
        for stop in range(start + 1, stop_limit + 1):
            group = rows[start:stop]
            weight = np.array([max(0.1, row["reliability"]) for row in group])
            center = float(np.average(centers[start:stop], weights=weight))
            family = {}
            for row in group:
                code = (row["part"], row["side"] if row["part"] < 2 else None)
                family[code] = max(family.get(code, 0.0), row["reliability"])
            family_evidence = sum(family.values())
            residual = float(np.average(np.abs(centers[start:stop] - center), weights=weight))
            relations = []
            for j, left in enumerate(group):
                for right in group[j + 1:]:
                    p = e2.get(tuple(sorted((left["id"], right["id"]))))
                    if p is not None:
                        relations.append(2.0 * p - 1.0)
            relation = np.mean(relations) if relations else 0.0
            # Exact duplicate fragments do not duplicate a part/side vote.
            reward = family_evidence - 0.50 - 2.0 * residual / spacing + 0.50 * relation
            if reward > 0.0:
                candidates.append(Position(center, start, stop, tuple(row["id"] for row in group), reward))
    return candidates


def anonymous_chain(nodes, spacing, e2):
    """Maximum reward path over nonoverlapping groups with missing ordinal positions."""
    options = group_options(nodes, spacing, e2)
    if not options:
        return []
    n = len(options)
    center = np.asarray([option.center for option in options])
    stop = np.asarray([option.stop for option in options])
    value = np.full((n, 5), -np.inf)
    parent = np.full((n, 5, 2), -1, dtype=int)
    for i, option in enumerate(options):
        value[i, 0] = option.reward
        distance = (option.center - center[:i]) / spacing
        disjoint = stop[:i] <= option.start
        for slot in range(1, 5):
            for gap in range(1, slot + 1):
                difference = np.abs(distance - gap)
                compatible = disjoint & (difference <= 0.42)
                previous = np.flatnonzero(compatible & np.isfinite(value[:i, slot - gap]))
                if not len(previous):
                    continue
                scores = value[previous, slot - gap] - 1.5 * difference[previous] - 0.20 * (gap - 1)
                winner = int(scores.argmax())
                reward = float(scores[winner] + option.reward)
                if reward > value[i, slot]:
                    value[i, slot] = reward
                    parent[i, slot] = previous[winner], slot - gap
    i, slot = np.unravel_index(np.argmax(value), value.shape)
    chain = []
    while i >= 0:
        chain.append((int(slot), options[i]))
        i, slot = parent[i, slot]
    return chain[::-1]


def number_chain(chain, anchor, prior, *, anchor_limit, anchor_margin):
    """Emit at most one level per fragment, only from the measured sacrum."""
    from workflows.multi_anatomy.stage1_landmark_v134a_rules import anchor_error

    if not chain or not anchor.get("valid"):
        return {}, "missing_qualified_anchor_or_chain"
    first = chain[0][1]
    options = [
        (abs(anchor_error(first.center, level, anchor, prior["prior"], prior)), level)
        for level in range(chain[-1][0] + 1, 6)
    ]
    options = sorted(option for option in options if option[0] <= anchor_limit)
    if not options:
        return {}, "no_admissible_anchor_translation"
    if len(options) > 1 and options[1][0] - options[0][0] < anchor_margin:
        return {}, "ambiguous_anchor_translation"
    level = options[0][1]
    return {node: level - slot for slot, group in chain for node in group.nodes}, "numbered"
