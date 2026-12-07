"""Refine the G0 partition with measured affinity and conservative semantic edits."""

import numpy as np

from .stage1_landmark_v10_partition import initial_partition, log_odds, members, split_proposal


def refine(graph, probability, cfg, *, allow_semantic=False, semantic_evidence=None):
    node = graph["vertex_node"]
    part, original, size, edge, local = (graph[k] for k in
        ("node_part", "node_g0", "node_size", "edge", "edge_local"))
    q = graph["node_probability"] if semantic_evidence is None else semantic_evidence
    if probability.shape != (len(edge),) or not np.isfinite(probability).all():
        raise ValueError("Invalid measured affinity")
    a, b = edge.T
    labels = initial_partition(part, original)
    classes = part.copy()
    initial = labels.copy()
    degree = np.bincount(edge.ravel(), minlength=len(part))
    scale = np.minimum(1., cfg["degree_scale"] / np.sqrt(degree[a] * degree[b]))
    weights = scale * (log_odds(probability) + np.where(labels[a] == labels[b], cfg["edge_edit"], -cfg["edge_edit"]))
    unary = -cfg["semantic_weight"] * np.log(np.clip(q[:, :3], 1e-5, 1))
    unary += (part[:, None] != np.arange(3)) * cfg["semantic_edit"]
    actions = []
    groups = members(labels)
    neighbors = [[] for _ in part]
    for i, (u, v) in enumerate(edge):
        neighbors[u].append((int(v), i))
        neighbors[v].append((int(u), i))
    supported = {g for g, rows in groups.items() if original[min(rows)] >= 0}
    next_id = len(groups)

    def objective():
        return float(unary[np.arange(len(part)), classes].sum() - weights[labels[a] == labels[b]].sum())

    def apply(kind, changed, new, new_class, relevant, gain, evidence):
        nonlocal next_id
        changed = np.asarray(sorted(changed), dtype=int)
        before_groups = {int(labels[k]) for k in changed}
        relevant_ids = sorted(before_groups | {new})
        before = [sorted(groups[g]) for g in relevant_ids if g in groups]
        changes_before = labels[changed].tolist()
        classes_before = classes[changed].tolist()
        old = objective()
        for k in changed:
            groups[int(labels[k])].remove(k)
        if new not in groups:
            groups[new] = set()
            next_id += 1
        groups[new].update(changed.tolist())
        labels[changed] = new
        classes[changed] = new_class
        measured_gain = old - objective()
        if not np.isclose(measured_gain, gain, atol=1e-7) or measured_gain <= 0:
            raise ValueError(f"Invalid objective change for {kind}: {measured_gain} versus {gain}")
        for g in before_groups:
            if not groups[g]:
                del groups[g]
                supported.discard(g)
        supported.add(new)
        key = np.asarray(relevant, dtype=int)
        if len(key):
            # Retain strongest forcing and contradictory edges for inspection.
            key = np.unique(np.r_[key[np.argsort(probability[key])[:3]],
                                  key[np.argsort(-probability[key])[:8]]])
        actions.append({"kind": kind, "nodes": changed.tolist(), "points": int(size[changed].sum()),
            "before": before, "after": [sorted(groups[g]) for g in relevant_ids if g in groups],
            "original_class": classes_before, "final_class": int(new_class),
            "original_assignment": changes_before, "final_assignment": int(new), "gain": measured_gain,
            "edges": [{"nodes": edge[i].tolist(), "affinity": float(probability[i]),
                       "distance_mm": float(graph["edge_distance"][i])} for i in key],
            "evidence": evidence})

    max_ops = cfg["operation_cap"]
    for _ in range(cfg["passes"]):
        start = len(actions)
        for group in sorted(supported):
            if len(actions) >= max_ops:
                break
            at = np.array(sorted(groups[group]))
            internals = np.flatnonzero((labels[a] == group) & (labels[b] == group))
            if len(at) < 2 or not len(internals):
                continue
            # Use the V10 cut to propose boundaries, then confirm measured support on both sides.
            boundary = internals[probability[internals] <= .25]
            if not len(boundary):
                continue
            proposal = split_proposal(at, edge[internals], weights[internals], local[internals],
                                      cfg["split_seeds"], cfg["gain"])
            if proposal is None:
                continue
            left, right, gain = proposal
            if min(size[left].sum(), size[right].sum()) < cfg["minimum_points"]:
                continue
            selected = np.zeros(len(part), bool)
            selected[right] = True
            cut = internals[selected[a[internals]] != selected[b[internals]]]
            apply("split", right, next_id, classes[at[0]], cut, gain, {})

        # Return to the signed objective after each operation so new conflicts can veto a transitive merge.
        links = {}
        for i in np.flatnonzero((labels[a] != labels[b]) & (classes[a] == classes[b])):
            key = tuple(sorted((int(labels[a[i]]), int(labels[b[i]]))))
            links.setdefault(key, []).append(i)
        for (left, right), at in sorted(links.items(), key=lambda pair: (-weights[pair[1]].sum(), pair[0])):
            if len(actions) >= max_ops:
                break
            if left not in groups or right not in groups:
                continue
            # Recompute actual cross edges if either endpoint group gained members.
            left_nodes, right_nodes = groups[left], groups[right]
            at = np.asarray([i for u in left_nodes for v, i in neighbors[u] if v in right_nodes], dtype=int)
            if not len(at) or probability[at].min() <= cfg["veto"]:
                continue
            gain = weights[at].sum()
            if gain <= cfg["gain"] or probability[at].max() < .65:
                continue
            kind = "merge" if left in supported or right in supported else "discover"
            nodes = sorted(left_nodes | right_nodes)
            if kind == "discover" and (size[nodes].sum() < cfg["minimum_points"] or
                                      len(nodes) < cfg["minimum_discovered_nodes"]):
                continue
            apply(kind, right_nodes, left, classes[nodes[0]], at, gain, {})

        for u, incident in enumerate(neighbors):
            if len(actions) >= max_ops:
                break
            current = int(labels[u])
            destinations = {}
            for v, i in incident:
                destinations.setdefault(int(labels[v]), []).append(i)
            if current in supported:
                remaining = groups[current] - {u}
                if remaining and size[sorted(remaining)].sum() < cfg["minimum_points"]:
                    continue
            old_part = int(classes[u])
            old_edges = destinations.get(current, [])
            best = None
            best_gain = 0.
            for dest, at in sorted(destinations.items()):
                if dest == current or dest not in supported:
                    continue
                new_part = int(classes[min(groups[dest])])
                changed_part = new_part != old_part
                if changed_part and not allow_semantic:
                    continue
                p = probability[at]
                if p.min() <= cfg["veto"] or p.max() < .65:
                    continue
                if changed_part:
                    if q[u, new_part] < cfg["alternative_probability"] or np.sum(
                            p >= cfg["semantic_affinity"]) < cfg["semantic_support_nodes"]:
                        continue
                gain = weights[at].sum() - weights[old_edges].sum() + unary[u, old_part] - unary[u, new_part]
                floor = cfg["semantic_gain"] if changed_part else cfg["gain"]
                if gain > max(floor, best_gain):
                    best = dest, new_part, at, changed_part
                    best_gain = gain
            if best is not None:
                dest, new_part, at, changed_part = best
                apply("semantic_reassignment" if changed_part else "reassign", [u], dest, new_part,
                      [*at, *old_edges], best_gain, {"weighted_part_probability": q[u].tolist()})
        if len(actions) == start:
            break

    node_membership = np.full(len(part), -1, dtype=np.int32)
    used = set(map(int, original[original >= 0]))
    candidate = max(used, default=-1) + 1
    initial_groups = members(initial)
    for g in sorted(supported, key=lambda k: min(groups[k])):
        rows = sorted(groups[g])
        if len(np.unique(classes[rows])) != 1:
            raise ValueError("Refinement emitted a mixed predicted class")
        old_id = int(original[rows[0]])
        if old_id >= 0 and groups[g] == initial_groups[int(initial[rows[0]])]:
            node_membership[rows] = old_id
        else:
            node_membership[rows] = candidate
            candidate += 1
    membership = np.full(len(node), -1, dtype=np.int32)
    eligible = node >= 0
    membership[eligible] = node_membership[node[eligible]]
    if np.any((original >= 0) & (node_membership < 0)):
        raise ValueError("Refinement cannot discard assigned observations")
    return membership, classes, actions
