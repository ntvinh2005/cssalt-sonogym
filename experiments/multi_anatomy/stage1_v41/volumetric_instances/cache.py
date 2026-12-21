"""Build a measured 3D actor volume, then qualify supervision in a separate bank."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from experiments.multi_anatomy.stage1_v39.structure.archives import digest, index_for, sealed, verified_arrays
from experiments.multi_anatomy.stage1_v40.global_vertebra.cache import archive_paths, write
from workflows.multi_anatomy.stage1_landmark_v29_geometry import AXIS
from workflows.multi_anatomy.v36_surface import A3, V17, existing, public_pose

SPACING = 1.5
SHAPE = np.array([256, 128, 128])
CHANNELS = ("mean_intensity", "max_intensity", "log_samples", "lane_fraction",
            "observed", "cortical_confidence", "sacrum_confidence")
PIXEL_STRIDE = 2


def grid_index(xyz, lower, shape=SHAPE, spacing=SPACING):
    grid = np.rint((xyz - lower) / spacing).astype(np.int32)
    return grid, ((grid >= 0) & (grid < shape)).all(axis=-1)


def flatten(grid, shape):
    return (grid[:, 0] * shape[1] + grid[:, 1]) * shape[2] + grid[:, 2]


def compound(images, pose, raw, mapping, part, lower, shape=SHAPE):
    shape = tuple(shape)
    size = int(np.prod(shape))
    sums = np.zeros(size, np.float32)
    samples = np.zeros(size, np.uint32)
    maximum = np.zeros(size, np.float32)
    coverage = np.zeros(size, np.uint16)
    lanes = np.unique(pose["lane"])
    u = (np.arange(0, images.shape[-1], PIXEL_STRIDE) - 75) * .5
    v = np.arange(0, images.shape[-2], PIXEL_STRIDE) * .5
    sampled = retained = 0
    for lane in lanes:
        seen = np.zeros(size, bool)
        frames = np.flatnonzero(pose["lane"] == lane)
        for start in range(0, len(frames), 24):
            index = frames[start:start + 24]
            basis = pose["basis"][index]
            world = (pose["origin"][index, None, None] +
                     u[None, None, :, None] * basis[:, None, None, :, 0] +
                     v[None, :, None, None] * basis[:, None, None, :, 2])
            ijk, valid = grid_index(world, lower, np.asarray(shape))
            value = images[index, 0, ::PIXEL_STRIDE, ::PIXEL_STRIDE]
            if not np.isfinite(value).all():
                raise ValueError("Nonfinite normalized ultrasound")
            flat = flatten(ijk[valid], shape)
            np.add.at(sums, flat, value[valid])
            np.add.at(samples, flat, 1)
            np.maximum.at(maximum, flat, value[valid])
            seen[flat] = True
            sampled += valid.size
            retained += len(flat)
        coverage += seen
    cortical = np.zeros(size, np.float32)
    sacrum = np.zeros(size, np.float32)
    grid, valid = grid_index(raw["xyz_mm"], lower, np.asarray(shape))
    flat = flatten(grid[valid], shape)
    confidence = raw["score"][valid].clip(0., 1.)
    sacral = part[mapping[valid]] == 3
    np.maximum.at(cortical, flat, confidence)
    np.maximum.at(sacrum, flat[sacral], confidence[sacral])
    volume = np.empty((len(CHANNELS), size), dtype=np.float16)
    volume[0] = sums / samples.clip(1)
    volume[1] = maximum
    volume[2] = np.log1p(samples).clip(0, 8) / 8
    volume[3] = coverage / max(1, len(lanes))
    volume[4] = samples > 0
    volume[5] = cortical
    volume[6] = sacrum
    return volume.reshape((len(CHANNELS), *shape)), {
        "sampled_raster_positions": sampled, "retained_raster_positions": retained,
        "observed_voxels": int(np.count_nonzero(samples)), "measured_cortical_voxels": int(np.count_nonzero(cortical)),
        "retained_raw_points": int(valid.sum()), "raw_points": len(valid), "lanes": len(lanes),
    }


def build_actor(historical, shared, out, dataset, case, path):
    info = dataset["cases"][case]
    if case in info["baseline_fit"]:
        raise ValueError("Frozen detector fit membership leaked into its observation")
    pose, sources = public_pose(historical, case, dataset)
    _, _, actor, (raw, xyz, mapping, frames, error, _), provenance = existing(historical, shared, case, pose)
    base, v34 = verified_arrays(path.with_suffix(".npz"))
    np.testing.assert_array_equal(xyz, base["xyz_mm"])
    lower = (np.quantile(xyz, .005, axis=0) + np.quantile(xyz, .995, axis=0)) / 2
    lower -= SPACING * (SHAPE - 1) / 2
    images = np.load(historical / A3 / "supervision" / case / "images.npy", mmap_mode="r")
    assert images.shape == (len(pose["frame"]), 1, 200, 150)
    volume, counts = compound(images, pose, raw, mapping, base["part"], lower)
    index, inside = grid_index(xyz, lower)
    if not inside.all() or counts["raw_points"] != counts["retained_raw_points"]:
        raise ValueError("3D grid truncates measured geometry")
    rec = v34["records"][0].get("anchor") or actor["numbering"]["anchor"]
    legacy = rec.get("anchor_xyz")
    anchor = (np.asarray(legacy) * AXIS if legacy is not None else np.full(3, np.nan))
    raw_points_per_vertex = np.bincount(mapping, minlength=len(xyz))
    raw_to_vertex_order = np.argsort(mapping, kind="stable")
    sparse_confidence = np.zeros(len(xyz), np.float32)
    np.maximum.at(sparse_confidence, mapping, raw["score"])
    first = np.r_[0, np.cumsum(raw_points_per_vertex)]
    independent_lanes = np.array([
        len(np.unique(raw["lane"][raw_to_vertex_order[a:b]])) for a, b in zip(first[:-1], first[1:], strict=True)
    ], np.int16)
    file = out / "actor" / f"{case}.npz"
    np.savez_compressed(file, volume=volume, origin_mm=lower, spacing=SPACING, xyz=xyz,
                        point_voxel=index, inside=inside, part=base["part"], side=base["side"],
                        incumbent_levels=base["levels"][0], vertex=base["vertex"], membership=base["membership"],
                        anchor_valid=bool(rec.get("valid")) and np.isfinite(anchor).all(), anchor_xyz_world=anchor,
                        anchor_uncertainty_mm=float(rec.get("uncertainty_mm") or 6.),
                        vertex_confidence=sparse_confidence, vertex_lanes=independent_lanes,
                        vertex_observations=raw_points_per_vertex.astype(np.int32))
    return {"actor_sha256": digest(file), "cohort": info["cohort"], "frames": len(images),
            "registration_max_mm": error, "source_hashes": {**sources, **provenance},
            "baseline_detector_fit": info["baseline_fit"], "measured_vertices": len(xyz), **counts}


def build_supervision(historical, out, case):
    actor = out / "actor" / f"{case}.npz"
    with np.load(actor, allow_pickle=False) as arrays:
        xyz, vertex = arrays["xyz"], arrays["vertex"]
    ref, card = verified_arrays(historical / V17 / "evaluation" / f"{case}.npz", "reference_sha256")
    fixed = index_for(xyz, ref)
    np.testing.assert_array_equal(fixed, ref["E0_fixed_index"])
    np.testing.assert_array_equal(vertex, ref["E0_vertex_index"])
    native, native_part = ref["E0_reference_level"], ref["E0_reference_part"]
    lumbar = np.isin(native, np.arange(1, 6)) & np.isin(native_part, np.arange(3))
    sacral = native_part == 3
    target = np.where(lumbar, native, np.where(sacral, 0, -1)).astype(np.int8)
    # An observable boundary marks a qualified lumbar return with a nearby return
    # assigned to a different lumbar instance, among points alone.
    qualified = np.flatnonzero(lumbar)
    pairs = qualified[cKDTree(xyz[qualified]).query_pairs(12., output_type="ndarray")]
    different = target[pairs[:, 0]] != target[pairs[:, 1]]
    boundary = np.full(len(xyz), -1, np.int8)
    boundary[pairs.reshape(-1)] = 0
    boundary[pairs[different].reshape(-1)] = 1
    file = out / "supervision" / f"{case}.npz"
    np.savez_compressed(file, target=target, measured_boundary=boundary, fixed_index=fixed,
                        native_owner=native, native_part=native_part, native_side=ref["E0_reference_side"])
    return {"supervision_sha256": digest(file), "reference_sha256": card["reference_sha256"],
            "qualified_lumbar": int(lumbar.sum()), "qualified_sacrum": int(sacral.sum()),
            "unknown": int((target < 0).sum()), "known_boundaries": int((boundary >= 0).sum()),
            "positive_boundaries": int((boundary > 0).sum()),
            "fixed_lumbar": int((ref["part"] < 3).sum()), "fixed_full": len(fixed)}


def run(historical, shared, out, legacy_folds):
    if (out / "actor_manifest.json").exists() or (out / "supervision_manifest.json").exists():
        raise FileExistsError("Choose a new path for an independent volume preparation")
    for name in ("actor", "supervision"):
        (out / name).mkdir(parents=True, exist_ok=True)
    paths = sorted(archive_paths(shared).items())
    split = json.loads(legacy_folds.read_text())
    expected = {case for case, _ in paths}
    test = [case for fold in split for case in fold["test"]]
    assert len(expected) == len(test) == 44 and set(test) == expected and len(split) == 5
    for fold in split:
        members = fold["fit"] + fold["validation"] + fold["test"]
        assert len(members) == 44 and set(members) == expected
    dataset = sealed(historical / A3 / "dataset.json")
    actors = {}
    for case, path in paths:
        actors[case] = build_actor(historical, shared, out, dataset, case, path)
        print("registered", case, actors[case]["frames"], actors[case]["observed_voxels"], flush=True)
    (out / "folds.json").write_bytes(legacy_folds.read_bytes())
    write(out / "actor_manifest.json", {"actor_channels": CHANNELS, "array_axes": "CXYZ", "spacing_mm": SPACING,
          "shape_xyz": SHAPE.tolist(), "pixel_stride": PIXEL_STRIDE, "folds_sha256": digest(legacy_folds), "cases": actors})
    # Complete and seal all actor data before opening the reference archive.
    labels = {case: build_supervision(historical, out, case) for case, _ in paths}
    assert sum(row["fixed_lumbar"] for row in labels.values()) == 28138
    assert sum(row["fixed_full"] for row in labels.values()) == 82788
    write(out / "supervision_manifest.json", {"actor_manifest_sha256": digest(out / "actor_manifest.json"),
          "cases": labels})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("historical", "shared", "out", "legacy-folds"):
        parser.add_argument("--" + name, type=Path, required=True)
    options = parser.parse_args()
    run(options.historical, options.shared, options.out, options.legacy_folds)
