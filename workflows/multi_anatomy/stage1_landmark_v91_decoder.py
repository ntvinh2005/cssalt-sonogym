"""Discover and refine anatomical part centers from measured observations."""

import numpy as np
from scipy.spatial import cKDTree


def kernel(distance, sigma):
    return np.exp(-0.5 * (distance / sigma) ** 2)


def weighted_bins(xyz, position, probability, step):
    voxel = np.floor((xyz - xyz.min(axis=0)) / step).astype(np.int64)
    _, bin_id = np.unique(voxel, axis=0, return_inverse=True)
    mass = np.bincount(bin_id, weights=probability)
    point_count = np.bincount(bin_id)

    def weighted_mean(values):
        return np.column_stack([
            np.bincount(bin_id, weights=probability * column) / mass for column in values.T
        ])

    return weighted_mean(position), weighted_mean(xyz), mass, point_count, bin_id


def density_modes(bins, mass, cfg):
    tree = cKDTree(bins)
    graph = tree.sparse_distance_matrix(tree, cfg["density_radius"], output_type="coo_matrix")
    sigma = cfg["density_kernel_sigma"]
    density = np.bincount(graph.row, weights=mass[graph.col] * kernel(graph.data, sigma), minlength=len(bins))
    rank = np.lexsort((np.arange(len(bins)), -density))
    inverse = np.argsort(rank)
    best = inverse.copy()
    adjacent = graph.data <= cfg["ascent_radius"]
    np.minimum.at(best, graph.row[adjacent], inverse[graph.col[adjacent]])
    parent = rank[best]
    while not np.array_equal(parent[parent], parent):
        parent = parent[parent]
    return tree, density, parent


def measured_saddle(tree, bins, mass, a, b, cfg):
    midpoint = (bins[a] + bins[b]) / 2
    at = tree.query_ball_point(midpoint, cfg["density_radius"])
    distance = np.linalg.norm(bins[at] - midpoint, axis=1)
    return float(kernel(distance, cfg["density_kernel_sigma"]) @ mass[at])


def assign(position, center, shape, cfg, *, trace=None):
    if not len(center):
        if trace is not None:
            trace["assignment"] = np.full(len(position),"no surviving center",dtype="<U32")
        return np.full(len(position), -1, np.int32)
    distances = np.column_stack([
        np.linalg.norm((position - coordinate) / extent, axis=1)
        for coordinate, extent in zip(center, shape)
    ])
    membership = distances.argmin(axis=1).astype(np.int32)
    closest = distances[np.arange(len(position)), membership]
    in_range = closest <= cfg["assignment_max"]
    separated = np.ones(len(position),bool)
    if len(center) >= 2:
        second = np.partition(distances, 1, axis=1)[:, 1]
        separated = second - closest >= cfg["assignment_margin"]
    if trace is not None:
        trace["assignment"] = np.select((~in_range & ~separated,~in_range,~separated),
            ("distance and margin","distance rejection","margin rejection"),default="admitted").astype("<U32")
        trace["closest"] = closest
    membership[~(in_range & separated)] = -1
    return membership


def update_shape(position, membership, centers, shape, cfg):
    count = np.bincount(membership[membership >= 0], minlength=len(centers))
    keep = count >= cfg["minimum_measured_cluster"]
    centers = centers[keep].copy()
    shape = shape[keep].copy()
    for new, old in enumerate(np.flatnonzero(keep)):
        points = position[membership == old]
        centers[new] = np.median(points, axis=0)
        spread = np.quantile(abs(points - centers[new]), .80, axis=0)
        shape[new] = np.clip(.65 + spread, cfg["shape_min"], cfg["shape_max"])
    return centers, shape, keep


def discover(xyz, position, probability, cfg, *, trace=None):
    bins, physical, mass, count, bin_id = weighted_bins(xyz, position, probability, cfg["measured_pooling_mm"])
    tree, density, parent = density_modes(bins, mass, cfg)
    basin_count = np.bincount(parent, weights=count, minlength=len(bins))
    peaks = np.flatnonzero(basin_count)
    peaks = peaks[np.lexsort((peaks, -density[peaks], -basin_count[peaks]))]
    accepted = []
    reason = []
    for peak in peaks:
        if basin_count[peak] < cfg["minimum_measured_cluster"]:
            reason.append("weak basin")
            continue
        duplicate = any(
            np.linalg.norm(bins[peak] - bins[old]) <= cfg["duplicate_radius"]
            and measured_saddle(tree, bins, mass, peak, old, cfg)
            >= cfg["duplicate_saddle_fraction"] * min(density[peak], density[old])
            for old in accepted
        )
        if duplicate:
            reason.append("supported density saddle")
        else:
            accepted.append(peak)
            reason.append("candidate")
    chosen = np.flatnonzero(np.isin(peaks, accepted))
    center = bins[peaks[chosen]].copy()
    shape = np.ones_like(center)
    # Initialize shape from measured support in the corresponding density basin.
    for i, peak in enumerate(peaks[chosen]):
        values = position[parent[bin_id] == peak]
        spread = np.quantile(abs(values - center[i]), .80, axis=0)
        shape[i] = np.clip(.65 + spread, cfg["shape_min"], cfg["shape_max"])
    for _ in range(cfg["refinement_steps"]):
        membership = assign(position, center, shape, cfg)
        center, shape, keep = update_shape(position, membership, center, shape, cfg)
        chosen = chosen[keep]
    membership = assign(position, center, shape, cfg, trace=trace)
    count_after = np.bincount(membership[membership >= 0], minlength=len(center))
    keep = count_after >= cfg["minimum_measured_cluster"]
    remap = np.full(len(center) + 1, -1, np.int32)
    remap[np.flatnonzero(keep)] = np.arange(keep.sum())
    membership = remap[membership]
    center = center[keep]
    chosen = chosen[keep]
    marker = physical[peaks].copy()
    final_center = bins[peaks].copy()
    final_center[chosen] = center
    for k, i in enumerate(chosen):
        assigned = np.flatnonzero(membership == k)
        marker[i] = xyz[assigned[np.argmin(np.linalg.norm(position[assigned] - center[k], axis=1))]]
    output_id = np.full(len(peaks), -1, np.int32)
    output_id[chosen] = np.arange(len(chosen))
    labels = np.array(reason, dtype="<U28")
    labels[(output_id < 0) & (labels == "candidate")] = "weak final support"
    labels[output_id >= 0] = "accepted"
    if trace is not None:
        peak_lookup = np.full(len(bins),-1,dtype=int)
        peak_lookup[peaks] = np.arange(len(peaks))
        trace["basin_id"] = peak_lookup[parent[bin_id]]
        trace["basin_fate"] = labels[trace["basin_id"]]
        trace["assignment"][membership >= 0] = "accepted"
        failed_size = (membership < 0) & (trace["assignment"] == "admitted")
        trace["assignment"][failed_size] = "final center below minimum"
    return membership, marker, final_center, output_id, basin_count[peaks].astype(np.int32), labels


def decode(xyz, probability, cfg, factor, *, embedding=None, votes=None, trace=None,
           admission=None):
    """Discover centers from frozen inputs and an optional explicit (part, admitted) route.

    An admitted point contributes its original probability for the chosen part.
    The default route keeps the original argmax and confidence threshold.
    """
    xyz = np.asarray(xyz, dtype=np.float64)
    probability = np.asarray(probability)
    if (xyz.ndim != 2 or xyz.shape[1] != 3 or probability.shape != (len(xyz), 4)
            or not np.isfinite(xyz).all() or not np.isfinite(probability).all()):
        raise ValueError("Invalid measured coordinates or semantic probabilities")
    if embedding is not None and votes is not None:
        raise ValueError("Choose one center-discovery representation")
    coordinates = xyz if votes is None else np.asarray(votes, dtype=np.float64)
    if embedding is not None:
        coordinates = np.asarray(embedding, dtype=np.float64) * cfg["m1_units_to_mm"]
    if coordinates.ndim != 2 or coordinates.shape[0] != len(xyz) or coordinates.shape[1] < 3:
        raise ValueError("Center-discovery coordinates must align with measured XYZ")
    if votes is not None and coordinates.shape != xyz.shape:
        raise ValueError("Predicted votes must be measured-coordinate XYZ")
    if not np.isfinite(coordinates).all() or factor <= 0:
        raise ValueError("Center-discovery coordinates and bandwidth must be finite")
    score = probability.max(axis=1)
    semantic = probability.argmax(axis=1)
    admitted = score >= cfg["semantic_min_probability"]
    if admission is not None:
        semantic, admitted = map(np.asarray, admission)
        if (semantic.shape != score.shape or admitted.shape != score.shape
                or admitted.dtype != np.bool_ or not np.issubdtype(semantic.dtype, np.integer)
                or not np.isin(semantic, (-1, 0, 1, 2, 3)).all()
                or not np.isin(semantic[admitted], (0, 1, 2)).all()):
            raise ValueError("Invalid vertex-aligned semantic admission")
        score = probability[np.arange(len(xyz)), np.maximum(semantic, 0)]
    membership = np.full(len(xyz), -1, np.int32)
    output = {k: [] for k in ("centers_xyz_mm", "center_part", "center_instance_id", "center_support", "center_status")}
    next_id = 0
    if trace is not None:
        trace["routing"] = np.select((semantic == 3, semantic < 0, ~admitted),
                                      ("Sacrum route", "uncertain region", "below confidence"), default="pending").astype("<U32")
        trace["basin_id"] = np.full(len(xyz),-1,dtype=np.int32)
        trace["basin_fate"] = np.full(len(xyz),"not routed",dtype="<U28")
    for part in range(3):
        at = np.flatnonzero(admitted & (semantic == part))
        if not len(at):
            continue
        base = np.array(cfg["bandwidth_mm"][part], dtype=float) * factor
        scale = np.r_[base, np.repeat(np.exp(np.log(base).mean()), coordinates.shape[1] - 3)]
        local_trace = {} if trace is not None else None
        m, marker, c, labels, support, reason = discover(xyz[at], coordinates[at] / scale, score[at], cfg,trace=local_trace)
        if trace is not None:
            trace["routing"][at] = local_trace["assignment"]
            trace["basin_id"][at] = local_trace["basin_id"]
            trace["basin_fate"][at] = local_trace["basin_fate"]
        if embedding is None:
            marker = c * scale
        membership[at[m >= 0]] = m[m >= 0] + next_id
        labels[labels >= 0] += next_id
        next_id += int((labels >= 0).sum())
        output["centers_xyz_mm"].extend(marker)
        output["center_part"].extend(np.full(len(labels), part))
        output["center_instance_id"].extend(labels)
        output["center_support"].extend(support)
        output["center_status"].extend(reason)
    result = {"membership": membership}
    result["centers_xyz_mm"] = np.asarray(output["centers_xyz_mm"], np.float32).reshape(-1, 3)
    result["center_status"] = np.asarray(output["center_status"], dtype="<U28")
    for k in ("center_part", "center_instance_id", "center_support"):
        result[k] = np.asarray(output[k], dtype=np.int32)
    result["center_accepted"] = result["center_instance_id"] >= 0
    if votes is not None:
        result["votes_xyz_mm"] = np.asarray(votes, np.float32)
    return result
