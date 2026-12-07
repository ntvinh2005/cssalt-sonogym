"""Refine a same-class anatomical partition using signed graph costs."""

import heapq

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import breadth_first_order, maximum_flow


def initial_partition(part, g0):
    """Give each G0 cluster one group and each unresolved node its own group."""
    keys = {}
    labels = np.empty(len(part), dtype=np.int32)
    for i, (kind, cluster) in enumerate(zip(part, g0)):
        key = (int(kind), int(cluster)) if cluster >= 0 else (-1, i)
        labels[i] = keys.setdefault(key, len(keys))
    return labels


def log_odds(probability):
    probability = np.clip(probability, 1e-4, 1. - 1e-4)
    return np.log(probability) - np.log1p(-probability)


def record(actions, kind, before, after, gain, nodes=None):
    if nodes is None:
        nodes = set().union(*before)
    actions.append({
        "kind": kind,
        "nodes": sorted(nodes),
        "before": [sorted(group) for group in before],
        "after": [sorted(group) for group in after],
        "gain": float(gain),
    })


def split_proposal(nodes, edge, weight, local, seed_pairs, threshold):
    """Propose a positive-capacity separating cut and check its full signed cost."""
    seeds = np.argsort(weight, kind="stable")[:seed_pairs]
    if not len(seeds) or weight[seeds[0]] >= -threshold:
        return None
    a, b = np.searchsorted(nodes, edge).T
    capacity = np.rint(1e4 * np.maximum(weight, 0.)).astype(np.int64)
    # A neutral local edge breaks a cut tie while leaving the scored objective unchanged.
    capacity[(weight == 0.) & local] = 1
    matrix = csr_matrix((np.tile(capacity, 2), (np.r_[a, b], np.r_[b, a])),
                        shape=(len(nodes), len(nodes)))
    matrix.eliminate_zeros()
    best, best_gain = None, threshold
    for i in seeds:
        if weight[i] >= -threshold:
            break
        source, sink = int(a[i]), int(b[i])
        flow = maximum_flow(matrix, source, sink).flow
        residual = matrix - flow
        residual.eliminate_zeros()
        chosen = np.zeros(len(nodes), dtype=bool)
        chosen[breadth_first_order(residual, source, directed=True, return_predecessors=False)] = True
        gain = -weight[chosen[a] != chosen[b]].sum()
        if gain > best_gain:
            best, best_gain = chosen, gain
    if best is None:
        return None
    return nodes[best].tolist(), nodes[~best].tolist(), best_gain


def split_groups(labels, edge, weight, local, actions, cfg):
    next_id = int(labels.max(initial=-1)) + 1
    threshold = cfg.get("split_gain", .5)
    seed_pairs = cfg.get("split_seed_pairs", 3)
    for _ in range(cfg.get("split_passes", 2)):
        owners = labels[edge[:, 0]]
        interiors = owners == labels[edge[:, 1]]
        candidates = np.unique(owners[interiors & (weight < -threshold)])
        if not len(candidates):
            break
        starting_id = next_id
        for group in candidates:
            nodes = np.flatnonzero(labels == group)
            relevant = interiors & (owners == group)
            proposal = split_proposal(nodes, edge[relevant], weight[relevant], local[relevant],
                                      seed_pairs, threshold)
            if proposal is None:
                continue
            left, right, gain = proposal
            labels[right] = next_id
            next_id += 1
            record(actions, "split", [nodes.tolist()], [left, right], gain)
        if starting_id == next_id:
            break


def members(labels):
    groups = {}
    for i, group in enumerate(labels):
        groups.setdefault(int(group), set()).add(i)
    return groups


def merge_groups(labels, edge, weight, actions, threshold, veto):
    """Agglomerate groups only when their measured cross-edges jointly favor a merge."""
    groups = members(labels)
    connections = {g: {} for g in groups}
    for (i, j), value in zip(labels[edge], weight):
        a, b = int(i), int(j)
        if a != b:
            total, lowest = connections[a].get(b, (0., 0.))
            new = (total + value, min(lowest, value))
            connections[a][b] = connections[b][a] = new
    candidates = []

    def nominate(a, b, evidence):
        total, lowest = evidence
        if total > threshold and lowest > veto:
            heapq.heappush(candidates, (-total, min(a, b), max(a, b)))

    for a, adjacent in connections.items():
        for b, evidence in adjacent.items():
            if a < b:
                nominate(a, b, evidence)
    while candidates:
        negative_gain, a, b = heapq.heappop(candidates)
        evidence = connections.get(a, {}).get(b)
        if evidence is None or evidence[0] != -negative_gain or evidence[1] <= veto:
            continue
        nodes_a, nodes_b = groups[a], groups.pop(b)
        merged = nodes_a | nodes_b
        record(actions, "merge", [nodes_a, nodes_b], [merged], -negative_gain)
        groups[a] = merged
        connections[a].pop(b)
        for neighbor, (total, lowest) in connections.pop(b).items():
            if neighbor == a:
                continue
            previous_total, previous_lowest = connections[a].get(neighbor, (0., 0.))
            evidence = total + previous_total, min(lowest, previous_lowest)
            connections[neighbor].pop(b)
            connections[a][neighbor] = connections[neighbor][a] = evidence
            nominate(a, neighbor, evidence)
    for group, nodes in groups.items():
        labels[sorted(nodes)] = group


def reassign_nodes(labels, edge, weight, actions, threshold, veto, passes):
    """Reevaluate a node against adjacent groups using all its incident evidence."""
    groups = members(labels)
    adjacent = [[] for _ in labels]
    for (u, v), value in zip(edge, weight):
        adjacent[u].append((v, value))
        adjacent[v].append((u, value))
    for _ in range(passes):
        starting_count = len(actions)
        for node, incident in enumerate(adjacent):
            score = {}
            for other, value in incident:
                group = int(labels[other])
                total, lowest = score.get(group, (0., 0.))
                score[group] = total + value, min(lowest, value)
            current = int(labels[node])
            existing_sum = score.get(current, (0., 0.))[0]
            gain, new = threshold, current
            for group in sorted(score):
                total, lowest = score[group]
                if group != current and lowest > veto and total > 0. and total - existing_sum > gain:
                    gain, new = total - existing_sum, group
            if new == current:
                continue
            old_group, new_group = groups[current], groups[new]
            reduced, enlarged = old_group - {node}, new_group | {node}
            record(actions, "reassign", [old_group, new_group], [reduced, enlarged], gain, {node})
            labels[node] = new
            groups[current], groups[new] = reduced, enlarged
        if starting_count == len(actions):
            break


def emit_membership(vertex_node, node_g0, node_size, initial, labels, actions, cfg):
    """Emit supported groups while retaining unresolved nodes in the latent partition."""
    baseline = members(initial)
    final = np.full(len(labels), -1, dtype=np.int32)
    next_id = 0
    for group in sorted(members(labels).values(), key=min):
        nodes = np.array(sorted(group))
        assigned_before = (node_g0[nodes] >= 0).any()
        preserved = assigned_before and group == baseline[int(initial[nodes[0]])]
        supported = node_size[nodes].sum() >= cfg.get("minimum_vertices", 6)
        supported &= assigned_before or len(nodes) >= cfg.get("minimum_discovered_nodes", 2)
        if preserved or supported:
            final[nodes] = next_id
            next_id += 1
            if not assigned_before:
                record(actions, "discover", [{node} for node in sorted(group)], [group], 0.)
    membership = np.full(len(vertex_node), -1, dtype=np.int32)
    available = vertex_node >= 0
    membership[available] = final[vertex_node[available]]
    return membership


def refine(graph, probability, cfg):
    """Return measured vertex memberships and a deterministic approximate partition trace."""
    cfg = cfg.get("partition", cfg)
    vertex_node = np.asarray(graph["vertex_node"], dtype=np.int64)
    part = np.asarray(graph["node_part"], dtype=np.int64)
    node_g0 = np.asarray(graph["node_g0"], dtype=np.int64)
    node_size = np.asarray(graph["node_size"], dtype=np.int64)
    edge = np.asarray(graph["edge"], dtype=np.int64)
    local = np.asarray(graph["edge_local"], dtype=bool)
    probability = np.asarray(probability, dtype=np.float64)
    if probability.shape != (len(edge),) or not np.isfinite(probability).all():
        raise ValueError("Each graph edge requires a finite affinity")
    if np.any((probability < 0.) | (probability > 1.)):
        raise ValueError("Affinity probabilities must fall in [0, 1]")
    if np.any(edge[:, 0] == edge[:, 1]) or np.any(part[edge[:, 0]] != part[edge[:, 1]]):
        raise ValueError("Refinement requires same-class edges between distinct nodes")
    initial = initial_partition(part, node_g0)
    labels = initial.copy()
    actions = []
    weight = log_odds(probability)
    veto = float(log_odds(cfg.get("veto_probability", .1)))
    split_groups(labels, edge, weight, local, actions, cfg)
    merge_groups(labels, edge, weight, actions, cfg.get("merge_gain", .5), veto)
    reassign_nodes(labels, edge, weight, actions, cfg.get("move_gain", .5), veto,
                   cfg.get("move_passes", 2))
    return emit_membership(vertex_node, node_g0, node_size, initial, labels, actions, cfg), actions
