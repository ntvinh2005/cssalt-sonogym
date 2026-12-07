"""Create offline anatomical edge targets and audit graph representation."""

from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from .stage1_landmark_v6_data import check
from .stage1_landmark_v8_evaluation import PARTS
from .stage1_landmark_v10_graph import FEATURE_NAMES


def load_owner(scene):
    """Read the sealed V8.2 reliable lumbar owner mask for offline use."""
    path = Path(scene["reference_path"])
    check(path, scene["reference_sha256"])
    with np.load(path, allow_pickle=False) as ref:
        np.testing.assert_array_equal(ref["measured_index"], scene["vertex_index"])
        native = ref["owner_level"]
        reliable = (ref["instance"] >= 0) & np.isin(native, np.arange(27, 32))
        return np.where(reliable, 32 - native, -1).astype(np.int8)


def _components(size, edges):
    row, col = edges.T
    adjacency = coo_matrix((np.ones(len(row), np.int8), (row, col)), shape=(size, size))
    return connected_components(adjacency, directed=False)


def _node_targets(vertex_node, node_part, truth, owner, instance_parts):
    node_count = len(node_part)
    vertices = np.flatnonzero(vertex_node >= 0)
    order = vertices[np.argsort(vertex_node[vertices], kind="stable")]
    counts = np.bincount(vertex_node[order], minlength=node_count)
    groups = np.split(order, np.cumsum(counts)[:-1]) if node_count else []
    node_instance = np.full(node_count, -1, np.int32)
    node_owner = np.full(node_count, -1, np.int8)
    node_conflict = np.zeros(node_count, bool)
    mixed_identities = np.zeros(node_count, bool)
    mixed_owners = np.zeros(node_count, bool)
    sacrum_overlap = np.zeros(node_count, bool)
    for i, at in enumerate(groups):
        identities = truth[at]
        owners = owner[at]
        qualified = identities >= 0
        known_owner = owners > 0
        ids = np.unique(identities[qualified])
        levels = np.unique(owners[known_owner])
        mixed_identities[i] = len(ids) > 1
        mixed_owners[i] = len(levels) > 1
        sacrum_overlap[i] = np.any(identities == -2)
        node_conflict[i] = mixed_identities[i] or mixed_owners[i] or sacrum_overlap[i]
        if node_conflict[i]:
            continue
        if len(ids) and 4 * qualified.sum() >= len(at) and instance_parts[ids[0]] == node_part[i]:
            node_instance[i] = ids[0]
        if len(levels) and 4 * known_owner.sum() >= len(at):
            node_owner[i] = levels[0]
    return node_instance, node_owner, mixed_identities, mixed_owners, sacrum_overlap


def _instance_connectivity(graph, instances, node_instance, node_groups, target):
    position = graph["xyz_mm"]
    vertex_node = graph["vertex_node"]
    edge = graph["edge"]
    represented = [np.flatnonzero(node_instance == label) for label in range(len(instances))]
    physical = {}
    audit = []
    for label, (row, nodes) in enumerate(zip(instances, represented)):
        at = np.asarray(row["vertices"])
        same_part = vertex_node[at] >= 0
        same_part[same_part] = graph["node_part"][vertex_node[at[same_part]]] == row["part"]
        available = at[same_part]
        raw_components, _ = _components(
            len(at), cKDTree(position[at]).query_pairs(4.0, output_type="ndarray"))
        component_count, component = _components(
            len(available), cKDTree(position[available]).query_pairs(4.0, output_type="ndarray"))
        for node, comp in zip(vertex_node[available], component):
            if node_instance[node] == label:
                physical.setdefault(int(node), set()).add(int(comp))

        node_map = np.full(len(node_instance), -1, np.int32)
        node_map[nodes] = np.arange(len(nodes))
        present = (node_instance[edge[:, 0]] == label) & (target == 1)
        usable = node_map[edge[present]]
        graph_components, labels = _components(len(nodes), usable)
        component_counts = np.bincount(labels, weights=node_groups[nodes], minlength=graph_components)
        audit.append({
            "identity": row["identity"], "part": PARTS[row["part"]], "qualified_vertices": len(at),
            "evaluation_eligible": bool(row["eligible"]), "same_part_eligible_vertices": len(available),
            "usable_pure_node_vertices": int(node_groups[nodes].sum()), "usable_pure_nodes": len(nodes),
            "reference_components_4mm": int(raw_components),
            "same_part_eligible_components_4mm": int(component_count),
            "positive_graph_components": int(graph_components),
            "largest_positive_component_qualified_vertices": int(component_counts.max(initial=0)),
        })
    return physical, audit


def supervise(graph, scene, owner):
    """Return privileged targets independently of the graph construction."""
    np.testing.assert_array_equal(graph["xyz_mm"], scene["xyz"])
    np.testing.assert_array_equal(graph["vertex_index"], scene["vertex_index"])
    truth = np.asarray(scene["truth"])
    owner = np.asarray(owner)
    if owner.shape != truth.shape or not np.isin(owner, [-1, 1, 2, 3, 4, 5]).all():
        raise ValueError("Invalid masked reliable owner array")
    if np.any((truth >= 0) & (owner < 0)):
        raise ValueError("Qualified instance targets require verified lumbar ownership")
    rows = scene["references"]
    instance_parts = np.asarray([row["part"] for row in rows], int)
    instance, owners, mixed, mixed_owners, sacrum = _node_targets(
        graph["vertex_node"], graph["node_part"], truth, owner, instance_parts)
    edge = graph["edge"]
    a, b = edge.T
    both_full = (instance[a] >= 0) & (instance[b] >= 0)
    both_owned = (owners[a] > 0) & (owners[b] > 0)
    owner_only = ~both_full & both_owned & (owners[a] != owners[b])
    full_positive = both_full & (instance[a] == instance[b])
    target = np.where(both_full, full_positive, np.where(owner_only, 0, -1)).astype(np.int8)
    source = np.where(both_full, 1, np.where(owner_only, 2, 0)).astype(np.uint8)

    # Group labels are local to the session. They identify independent examples
    # for balanced training and remain separate from the actor feature matrix.
    # Positive groups are (instance, instance). Negative pairs are unordered.
    n_instances = len(rows)
    ints_a, ints_b = np.minimum(instance[a], instance[b]), np.maximum(instance[a], instance[b])
    lv_a, lv_b = np.minimum(owners[a], owners[b]), np.maximum(owners[a], owners[b])
    group = np.where(both_full, ints_a * n_instances + ints_b,
                     np.where(owner_only, n_instances ** 2 + lv_a * 6 + lv_b, -1)).astype(np.int32)

    vertex_node = graph["vertex_node"]
    at = np.flatnonzero((truth >= 0) & (vertex_node >= 0))
    at = at[instance[vertex_node[at]] == truth[at]]
    node_groups = np.bincount(vertex_node[at], minlength=len(instance))
    physical, represented = _instance_connectivity(graph, rows, instance, node_groups, target)
    disconnected = np.zeros(len(edge), bool)
    for idx in np.flatnonzero(full_positive):
        one, two = physical.get(int(a[idx]), set()), physical.get(int(b[idx]), set())
        disconnected[idx] = bool(one and two and one.isdisjoint(two))
    initial = graph["node_g0"]
    assigned = (initial[a] >= 0) & (initial[b] >= 0)
    same_initial = assigned & (initial[a] == initial[b])
    distance = graph["edge_distance"]
    reasons = {
        "disconnected_positive": disconnected,
        "different_G0_positive": full_positive & assigned & ~same_initial,
        "unassigned_G0_positive": full_positive & ~assigned,
        "distant_positive": full_positive & ((distance >= 12.0) |
                            (graph["features"][:, FEATURE_NAMES.index("embedding_distance")] >= .5)),
        "nearby_negative": (target == 0) & (distance <= 8.0),
        "same_G0_negative": (target == 0) & same_initial,
    }
    hard = np.logical_or.reduce(list(reasons.values()))
    by_part = {}
    for k, name in enumerate(PARTS):
        nodes = graph["node_part"] == k
        edges = nodes[a]
        local = edges & graph["edge_local"]
        stats = {}
        for label, mask in reasons.items():
            count = mask & edges
            stats[label] = {
                "edges": int(count.sum()), "groups": int(len(np.unique(group[count]))),
                "full_instance_edges": int(np.sum(count & (source == 1))),
                "ownership_only_edges": int(np.sum(count & owner_only)),
                "full_identity_groups": int(len(np.unique(group[count & (source == 1)]))),
                "ownership_groups": int(len(np.unique(group[count & owner_only]))),
            }
        negatives = edges & (target == 0)
        different_owner = both_owned & (owners[a] != owners[b])
        group_owner = lv_a * 6 + lv_b
        pos = edges & full_positive
        class_rows = [row for row in represented if row["part"] == name]
        by_part[name] = {
            "nodes": int(nodes.sum()), "edges": int(edges.sum()), "local_edges": int(local.sum()),
            "long_edges": int((edges & ~local).sum()),
            "mixed_identity_nodes": int((nodes & mixed).sum()),
            "mixed_identity_node_fraction": float((nodes & mixed).sum() / max(1, nodes.sum())),
            "mixed_owner_nodes": int((nodes & mixed_owners).sum()),
            "eligible_vertices_exposed_to_mixed_nodes": int(graph["node_size"][nodes & (mixed | mixed_owners)].sum()),
            "sacral_overlap_nodes": int((nodes & sacrum).sum()),
            "complete_positive_edges": int(pos.sum()),
            "complete_negative_edges": int((negatives & both_full).sum()),
            "ownership_negative_edges": int((edges & owner_only).sum()),
            "ownership_negative_edges_within_8_mm": int((edges & owner_only & reasons["nearby_negative"]).sum()),
            "unknown_edges": int((edges & (target < 0)).sum()),
            "hard_positive_edges": int((pos & hard).sum()),
            "hard_negative_edges": int((negatives & hard).sum()),
            "hard_positive_identities": int(len(np.unique(group[pos & hard]))),
            "hard_negative_full_identity_pairs": int(len(np.unique(group[negatives & hard & both_full]))),
            "hard_negative_ownership_pairs": int(len(np.unique(group[negatives & hard & owner_only]))),
            "independent_local_full_boundaries": int(len(np.unique(group[local & negatives & both_full]))),
            "independent_local_owner_boundaries": int(len(np.unique(group_owner[local & negatives & different_owner]))),
            "supervised_positive_identities": int(len(np.unique(instance[a[pos]]))),
            "supervised_negative_identity_pairs": int(len(np.unique(group[negatives & both_full]))),
            "qualified_reference_identities": len(class_rows),
            "identities_without_pure_nodes": sum(r["usable_pure_nodes"] == 0 for r in class_rows),
            "identities_without_complete_positive_paths": sum(r["positive_graph_components"] > 1 for r in class_rows),
            "hard_reasons": stats,
        }
    audit = {
        "measured_vertices": len(truth), "qualified_instance_vertices": int((truth >= 0).sum()),
        "reliable_lumbar_owner_vertices": int((owner > 0).sum()),
        "instance_identities": len(rows), "evaluable_instance_identities": sum(bool(r["eligible"]) for r in rows),
        "by_part": by_part, "representation": represented,
    }
    return {"target": target, "source": source, "hard": hard, "edge_group": group, "audit": audit}
