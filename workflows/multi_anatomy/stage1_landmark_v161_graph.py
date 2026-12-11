"""Compare frozen relation topologies on the existing measured clusters."""

from collections import Counter
from itertools import combinations

import numpy as np

from .stage1_landmark_v160_graph import components, edges, integrate_offsets, oracle_relations, translations
from .stage1_landmark_v153_evaluate import count

ARMS = ("E0", "E1", "E2", "E3")


def topology(rows, spacing, plan, baseline, method):
    if method == "E3":
        return list(combinations(sorted(rows), 2))
    local = edges(rows, spacing, baseline)
    if method == "E0":
        return local
    span = plan["graph_radius_spacing"]
    minimum = plan["minimum_longitudinal_spacing"]
    relative = {}
    local_priority = {}
    for i, r in rows.items():
        measured = [(j, (s["s_common"]-r["s_common"])/spacing)
                    for j, s in rows.items() if i != j]
        nearby = [(j, d) for j, d in measured if abs(d) <= span]
        if nearby:
            j, d = min(nearby, key=lambda v: (rows[v[0]]["part"] == r["part"], abs(v[1]), v[0]))
            key = tuple(sorted((i, j)))
            local_priority[key] = min(local_priority.get(key, float("inf")), abs(d))
        for direction in (-1, 1):
            distant = [(j, abs(d)) for j, d in nearby if d*direction >= minimum]
            if not distant:
                continue
            def preference(v):
                j, distance = v
                same = bool(r["track"] and r["track"] == rows[j]["track"])
                return (int(method == "E2" and not same),
                        distance if method == "E2" and same else abs(distance-1), j)
            j, d = min(distant, key=preference)
            key = tuple(sorted((i, j)))
            relative[key] = min(relative.get(key, (2, float("inf"))), preference((j, d))[:2])

    cap = len(local)
    short = sorted(local_priority, key=lambda k: (local_priority[k], k))
    kept = short[:round(cap*plan["local_quota"])]
    ranked = sorted(relative, key=lambda k: (relative[k], k))
    return sorted(list(dict.fromkeys([*kept, *ranked, *short, *local]))[:cap])


def stats(nodes, graph, ownership, weights, mass):
    relations = oracle_relations(graph, ownership)
    relative = integrate_offsets(relations)
    actor = list(components(nodes, graph))
    assigned = {i for c in relative for i, _ in c}
    degree = Counter(x for edge in graph for x in edge)
    qualified_degree = Counter(x for edge in relations for x in edge)
    distribution = Counter(abs(d) for d in relations.values())
    weighted = [sum(weights[i] for i, _ in c) for c in relative]
    info = {
        "nodes": len(nodes), "edges": len(graph), "qualified_nodes": len(ownership),
        "qualified_edges": len(relations), "same_level": distribution[0],
        "adjacent_level": distribution[1], "distant_level": sum(distribution[d] for d in range(2, 5)),
        "actor_components": len(actor), "actor_largest_nodes": max(map(len, actor), default=0),
        "actor_largest_points": max((sum(mass[i] for i in c) for c in actor), default=0),
        "actor_points": sum(mass.values()), "qualified_components": len(relative),
        "single_level_components": sum(max(v for _, v in c) == 0 for c in relative),
        "isolated_qualified_nodes": len(ownership.keys()-assigned),
        "qualified_largest_nodes": max(map(len, relative), default=0),
        "qualified_largest_points": max(weighted, default=0),
        "qualified_points": sum(weights.values()), "connected_qualified_points": sum(weighted),
        "degree_histogram": dict(Counter(degree[i] for i in nodes)),
        "qualified_degree_histogram": dict(Counter(qualified_degree[i] for i in ownership)),
        "relative_spans": [max(v for _, v in c) for c in relative],
        "component_point_support": weighted,
    }
    return relative, info


def oracle_maps(relative, ownership, n, anchors, baseline, landmark, offsets):
    maps = {k: {} for k in ("ideal", "sacrum", "c1")}
    audit = []
    for component in relative:
        i, slot = component[0]
        start = ownership[i]-slot
        ideal = {j: r+start for j, r in component}
        if any(ownership[j] != level for j, level in ideal.items()):
            raise ValueError("Oracle offset violates qualified ownership")
        _, sacrum = translations(component, n, anchors, baseline)
        options, c1 = translations(component, n, anchors, baseline, landmark, offsets)
        maps["ideal"].update(ideal)
        for option in options:
            for label, pick in (("sacrum", sacrum), ("c1", c1)):
                if option["start"] == pick:
                    maps[label].update(option["labels"])
        audit.append({"relative": component, "ideal_start": start, "sacrum_start": sacrum, "c1_start": c1,
                      "legal_starts": options})
    return maps, audit


def oracle_metrics(maps, counts, qualified, union, perfect):
    report = {}
    for key, value in maps.items():
        correct = count(value, counts)
        assigned = sum(int(np.sum(counts[i])) for i in value)
        report[key] = {"correct": correct, "assigned": assigned, "unassigned": qualified-assigned,
                       "wrong": assigned-correct, "additional_union": max(0, correct-union),
                       "remaining_cluster_gap": perfect-correct}
    return report
