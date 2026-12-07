"""Construct a sparse graph from measured vertices and frozen model outputs."""

import numpy as np
from scipy.spatial import cKDTree


FEATURE_NAMES = (
    "longitudinal_mm", "lateral_mm", "posterior_mm", "centroid_distance_mm",
    "surface_distance_mm", "normal_cosine", "normal_reliability", "curvature_mean",
    "curvature_difference", "density_log_mean", "density_log_difference", "embedding_distance",
    "confidence_min", "confidence_difference", "same_g0", "both_g0_assigned", "local_edge",
    "part_TP", "part_SAP", "part_SP",
)


def _nodes(xyz, index, part, g0, eligible, width):
    vertex_node = np.full(len(xyz), -1, np.int32)
    selected = np.flatnonzero(eligible)
    if not len(selected):
        return vertex_node, selected, np.empty(0, np.int32)
    voxel = np.floor((xyz[selected] - xyz.min(axis=0)) / width).astype(np.int64)
    keys = np.column_stack((voxel, part[selected], g0[selected]))
    _, first, inverse = np.unique(keys, axis=0, return_index=True, return_inverse=True)
    # Canonical vertex order is independent of the numeric G0 cluster IDs.
    order = np.argsort(index[selected[first]], kind="stable")
    canonical = np.empty(len(order), np.int32)
    canonical[order] = np.arange(len(order))
    vertex_node[selected] = canonical[inverse]
    return vertex_node, selected, selected[first[order]]


def _candidate_edges(node_xyz, node_part, node_g0, cfg):
    local_mm = cfg.get("local_mm", 6.0)
    long_mm = cfg.get("long_mm", (40.0, 42.0, 40.0))
    local_neighbors = cfg.get("local_neighbors", 12)
    long_neighbors = cfg.get("long_neighbors", 16)
    pairs = set()
    for part, radius in enumerate(long_mm):
        index = np.flatnonzero(node_part == part)
        if len(index) < 2:
            continue
        xyz = node_xyz[index]
        tree = cKDTree(xyz)
        for i, neighbors in enumerate(tree.query_ball_point(xyz, radius)):
            neighbors = np.asarray(neighbors, dtype=int)
            neighbors = neighbors[neighbors != i]
            if not len(neighbors):
                continue
            offset = xyz[neighbors] - xyz[i]
            distance = np.linalg.norm(offset, axis=1)
            order = np.lexsort((neighbors, distance))
            neighbors = neighbors[order]
            distance = distance[order]
            forward = offset[order, 0] >= 0
            local = neighbors[distance <= local_mm][:local_neighbors]
            # Stratify longer candidates by distance and cranial/caudal direction
            # to reach plausible fragments beyond the nearest dense patch.
            shell = np.clip((3 * (distance - local_mm) / (radius - local_mm)).astype(int), 0, 2)
            budget = long_neighbors // 8
            long = set()
            for band in range(3):
                for direction in (False, True):
                    long.update(neighbors[(distance > local_mm) & (shell == band)
                                          & (forward == direction)][:budget])
            across = neighbors[(node_g0[index[neighbors]] != node_g0[index[i]]) &
                               (distance > local_mm)]
            for j in across:
                if len(long) >= long_neighbors:
                    break
                long.add(j)
            if len(long) < long_neighbors:
                for j in neighbors[distance > local_mm]:
                    if len(long) >= long_neighbors:
                        break
                    long.add(j)
            a = int(index[i])
            for j in (*local, *long):
                b = int(index[j])
                pairs.add((min(a, b), max(a, b)))
    return np.asarray(sorted(pairs), np.int32).reshape(-1, 2)


def _neighborhood_geometry(xyz, centers, radius):
    tree = cKDTree(xyz)
    density = np.log1p(tree.query_ball_point(centers, radius, return_length=True))
    distance, neighbors = tree.query(centers, k=min(24, len(xyz)), distance_upper_bound=radius)
    if distance.ndim == 1:
        distance, neighbors = distance[:, None], neighbors[:, None]
    normal = np.zeros(centers.shape)
    reliability = np.zeros(len(centers))
    curvature = np.zeros(len(centers))
    for i, (row, dst) in enumerate(zip(neighbors, distance)):
        points = xyz[row[np.isfinite(dst)]]
        if len(points) < 6:
            continue
        centered = points - points.mean(axis=0)
        eigen, axes = np.linalg.eigh(centered.T @ centered / len(points))
        span = eigen.sum()
        if span <= 1e-9:
            continue
        normal[i] = axes[:, 0]
        curvature[i] = max(0.0, eigen[0]) / span
        reliability[i] = max(0.0, (eigen[1] - eigen[0]) / eigen[2]) * min(1.0, len(points) / 12)
    return normal, reliability, curvature, density


def _surface_distance(xyz, selected, vertex_node, node_size, edge):
    # Measure nearest distances on sampled actual surfaces. Keeping up to 12
    # vertices per patch bounds memory even when a voxel has many measurements.
    order = selected[np.argsort(vertex_node[selected], kind="stable")]
    groups = np.split(order, np.cumsum(node_size)[:-1])
    width = min(12, int(node_size.max(initial=1)))
    sample = np.zeros((len(node_size), width, 3))
    valid = np.zeros((len(node_size), width), bool)
    for i, points in enumerate(groups):
        count = min(width, len(points))
        if count:
            sample[i, :count] = xyz[points[np.linspace(0, len(points) - 1, count, dtype=int)]]
            valid[i, :count] = True

    distance = np.empty(len(edge))
    for start in range(0, len(edge), 2048):
        subset = edge[start:start + 2048]
        a, b = subset.T
        delta = sample[a, :, None, :] - sample[b, None, :, :]
        squared = np.sum(delta * delta, axis=3)
        squared[~(valid[a, :, None] & valid[b, None, :])] = np.inf
        nearest = np.concatenate((squared.min(axis=1), squared.min(axis=2)), axis=1)
        at = ((valid[a].sum(axis=1) + valid[b].sum(axis=1) - 1) // 4).astype(int)
        distance[start:start + len(a)] = np.sqrt(np.sort(nearest)[np.arange(len(a)), at])
    return distance


def build_graph(actor, cfg):
    """Use only explicitly listed frozen actor fields and preserve every vertex."""
    xyz = np.asarray(actor["xyz_mm"])
    index = np.asarray(actor["vertex_index"])
    part = np.asarray(actor["semantic"])
    g0 = np.asarray(actor["membership"])
    eligible = np.asarray(actor["decoder_eligible"], bool)
    confidence = np.asarray(actor["decoder_probability"]).max(axis=1)
    embedding = np.asarray(actor["embedding"])
    if xyz.shape != (len(index), 3) or not np.array_equal(index, np.arange(len(xyz))):
        raise ValueError("Malformed measured coordinates or vertex index")
    if any(row.shape != index.shape for row in (part, g0, confidence, eligible)) or embedding.shape[0] != len(index):
        raise ValueError("Frozen predictions are not aligned with the measured cloud")
    if np.any(eligible & ~np.isin(part, [0, 1, 2])) or np.any((g0 >= 0) & ~eligible):
        raise ValueError("G0 target foreground is inconsistent")
    vertex_node, selected, first = _nodes(xyz, index, part, g0, eligible, cfg.get("node_mm", 3.0))
    node_part, node_g0 = part[first], g0[first]
    node_size = np.bincount(vertex_node[selected], minlength=len(first)).astype(np.int32)
    centers = np.zeros((len(first), 3))
    node_embedding = np.zeros((len(first), embedding.shape[1]))
    node_confidence = np.zeros(len(first))
    np.add.at(centers, vertex_node[selected], xyz[selected])
    np.add.at(node_embedding, vertex_node[selected], embedding[selected])
    np.add.at(node_confidence, vertex_node[selected], confidence[selected])
    centers /= node_size[:, None]
    node_embedding /= node_size[:, None]
    node_confidence /= node_size

    edge = _candidate_edges(centers, node_part, node_g0, cfg)
    a, b = edge.T
    distance = _surface_distance(xyz, selected, vertex_node, node_size, edge) if len(edge) else np.empty(0)
    edge_local = distance <= cfg.get("local_surface_mm", 4.0)
    physical_delta = np.abs(centers[a] - centers[b])
    if len(first):
        normal, reliable, curvature, density = _neighborhood_geometry(xyz, centers, cfg.get("normal_mm", 6.0))
    else:
        normal, reliable, curvature, density = centers, node_confidence, node_confidence, node_confidence
    reliability = np.minimum(reliable[a], reliable[b])
    norm_agreement = np.where(reliability >= .06, np.abs(np.sum(normal[a] * normal[b], axis=1)), 0)
    both = (node_g0[a] >= 0) & (node_g0[b] >= 0)
    same = both & (node_g0[a] == node_g0[b])
    edge_features = np.column_stack((
        physical_delta, np.linalg.norm(physical_delta, axis=1), distance, norm_agreement,
        reliability, (curvature[a] + curvature[b]) / 2, np.abs(curvature[a] - curvature[b]),
        (density[a] + density[b]) / 2, np.abs(density[a] - density[b]),
        np.linalg.norm(node_embedding[a] - node_embedding[b], axis=1),
        np.minimum(node_confidence[a], node_confidence[b]),
        np.abs(node_confidence[a] - node_confidence[b]), same, both, edge_local,
        node_part[a, None] == np.arange(3),
    )).astype(np.float32)
    if not np.isfinite(edge_features).all():
        raise ValueError("Expected finite measured graph features")
    return {
        "xyz_mm": xyz, "vertex_index": index, "vertex_node": vertex_node, "node_xyz": centers,
        "node_part": node_part, "node_g0": node_g0, "node_size": node_size, "edge": edge,
        "edge_local": edge_local, "edge_distance": distance, "features": edge_features,
    }
