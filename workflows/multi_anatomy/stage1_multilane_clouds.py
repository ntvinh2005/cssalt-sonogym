"""Point-cloud operations shared by the actor and the offline evaluator."""

from pathlib import Path

import numpy as np

from workflows.mbb_adaptive_cortical.tracker import echo_fields

FIELDS = {
    "xyz_mm": ("<f4", (3,)), "frame": ("<i4", ()), "lane": ("<i4", ()),
    "pixel_row": ("<u2", ()), "pixel_col": ("<u2", ()), "score": ("<f4", ()),
}


def cortical_peaks(image, rules):
    depth, intensity, proximal, distal, qualified = echo_fields(image, rules)
    score = .5 * np.clip(intensity, 0, 1) + .25 * np.clip(proximal, 0, 1) + .25 * np.clip(distal, 0, 1)
    return depth, score, qualified


def image_points(observation, row, col, score, metadata):
    return {
        "xyz_mm": observation.interface_points_mm(col, row),
        "frame": np.full(len(row), metadata["frame_sequence"]),
        "lane": np.full(len(row), metadata["lane_id"]),
        "pixel_row": row, "pixel_col": col, "score": score,
    }


def stack(rows, extra=()):
    fields = {**FIELDS, **dict(extra)}
    return {k: np.concatenate([r[k] for r in rows]).astype(dtype, copy=False) if rows
            else np.empty((0, *shape), dtype=dtype) for k, (dtype, shape) in fields.items()}


def subset(cloud, keep):
    return {k: v[keep] for k, v in cloud.items()}


def voxel_indices(xyz, voxel_mm):
    return np.floor(np.asarray(xyz, dtype=np.float64) / voxel_mm).astype(np.int32)


def fuse(cloud, voxel_mm):
    """Keep one actually measured position per voxel and record all multiplicities."""
    xyz = cloud["xyz_mm"]
    if not len(xyz):
        return {**cloud, **{name: np.empty(0, dtype="<u4") for name in ("observations", "frames", "lanes")}}
    _, ix, counts = np.unique(voxel_indices(xyz, voxel_mm), axis=0, return_inverse=True, return_counts=True)
    center = np.column_stack([np.bincount(ix, weights=xyz[:, j]) / counts for j in range(3)])
    dist2 = np.sum((xyz - center[ix]) ** 2, axis=1)
    order = np.lexsort((np.arange(len(xyz)), -cloud["score"], dist2, ix))
    representatives = order[np.r_[True, np.diff(ix[order]) != 0]]
    result = subset(cloud, representatives)
    result["observations"] = counts.astype("<u4")
    for key in ("frame", "lane"):
        unique = np.unique(np.column_stack([ix, cloud[key]]), axis=0)
        result[key + "s"] = np.bincount(unique[:, 0], minlength=len(counts)).astype("<u4")
    return result


def write_cloud(path, cloud):
    headers = [("x", "<f4", "float"), ("y", "<f4", "float"), ("z", "<f4", "float")]
    optional = {"frame": ("<i4", "int"), "lane": ("<i4", "int"),
                "pixel_row": ("<u2", "ushort"), "pixel_col": ("<u2", "ushort"), "score": ("<f4", "float"),
                "level": ("u1", "uchar"), "observations": ("<u4", "uint"),
                "frames": ("<u4", "uint"), "lanes": ("<u4", "uint")}
    headers.extend((k, dtype, ply_type) for k, (dtype, ply_type) in optional.items() if k in cloud)
    for k in ("red", "green", "blue"):
        if k in cloud:
            headers.append((k, "u1", "uchar"))
    path = Path(path)
    np.savez_compressed(path.with_suffix(".npz"), **cloud)
    vertices = np.empty(len(cloud["xyz_mm"]), dtype=[(k, dtype) for k, dtype, _ in headers])
    for j, k in enumerate(("x", "y", "z")):
        vertices[k] = cloud["xyz_mm"][:, j]
    for k, _, _ in headers[3:]:
        vertices[k] = cloud[k]
    header = ["ply", "format binary_little_endian 1.0", "comment robot-base millimetres",
              f"element vertex {len(vertices)}"]
    header.extend(f"property {t} {k}" for k, _, t in headers)
    with path.with_suffix(".ply").open("wb") as f:
        f.write(("\n".join([*header, "end_header", ""])).encode("ascii"))
        vertices.tofile(f)


def read_cloud(path):
    with np.load(path, allow_pickle=False) as data:
        return {key: data[key] for key in data.files}
