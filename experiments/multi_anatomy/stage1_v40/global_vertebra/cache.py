"""Compound sealed measured raster views and create a separate supervised bank."""
import argparse
from itertools import count
import json
from pathlib import Path

import numpy as np

from experiments.multi_anatomy.stage1_v39.structure.archives import digest, index_for, sealed, verified_arrays
from workflows.multi_anatomy.v36_surface import A3, V17, existing, public_pose

SPACING = 1.5
SHAPE = np.array([256, 128, 128])
CHANNELS = ("mean", "max", "slab0", "slab1", "slab2", "slab3", "log_samples",
            "lane_coverage", "observed", "bone_confidence", "sacrum_confidence")
PIXEL_STRIDE = 2
SEED = 40031


def archive_paths(shared):
    archive = shared / "sonogym-v34/repair/actor_seal.json"
    return {case: Path(path) for case, path in sealed(archive)["maps"].items()}


def folds(actors):
    rng = np.random.default_rng(SEED)
    buckets = [[] for _ in range(5)]
    cycle = count()
    for name in sorted({row["cohort"] for row in actors.values()}):
        cases = sorted(case for case, row in actors.items() if row["cohort"] == name)
        for case in rng.permutation(cases).tolist():
            buckets[next(cycle) % len(buckets)].append(case)
    bank = [
        {"fold": i, "fit": sorted(case for j, group in enumerate(buckets) if j not in (i, (i + 1) % 5) for case in group),
         "validation": sorted(buckets[(i + 1) % 5]), "test": sorted(test)}
        for i, test in enumerate(buckets)
    ]
    for row in bank:
        assert len(set(row["fit"] + row["validation"] + row["test"])) == len(actors)
    return bank


def grid_index(xyz, lower):
    grid = np.rint((xyz - lower) / SPACING).astype(np.int32)
    return grid, ((grid >= 0) & (grid < SHAPE)).all(axis=-1)


def compound(images, pose, raw, mapping, part, lower):
    width = int(SHAPE[1])
    num_pixels = int(SHAPE[0]) * width
    lane_values = np.unique(pose["lane"])
    accum = np.zeros((2, 5, num_pixels), np.float64)
    sizes = np.zeros((2, 5, num_pixels), np.int64)
    maxima = np.zeros((2, num_pixels), np.float32)
    lanes = np.zeros((2, num_pixels), np.int32)
    u = (np.arange(0, images.shape[-1], PIXEL_STRIDE) - 75) * .5
    v = np.arange(0, images.shape[-2], PIXEL_STRIDE) * .5
    sampled, retained = 0, 0
    for lane in lane_values:
        seen = np.zeros_like(lanes, dtype=bool)
        lane_frames = np.flatnonzero(pose["lane"] == lane)
        for start in range(0, len(lane_frames), 24):
            frame = lane_frames[start:start+24]
            basis = pose["basis"][frame]
            world = (pose["origin"][frame, None, None] +
                     u[None, None, :, None] * basis[:, None, None, :, 0] +
                     v[None, :, None, None] * basis[:, None, None, :, 2])
            grid, inside = grid_index(world, lower)
            # The source file retains established per-image percentile normalization.
            intensity = images[frame, 0, ::PIXEL_STRIDE, ::PIXEL_STRIDE].astype(np.float32)
            inside &= np.isfinite(intensity)
            index = grid[inside]
            value = intensity[inside]
            sampled += inside.size
            retained += len(index)
            for view, axis in enumerate((1, 2)):
                pixel = index[:, 0] * width + index[:, axis]
                slab = index[:, 3-axis] // (width // 4)
                flat = slab * num_pixels + pixel
                sizes[view, 0] += np.bincount(pixel, minlength=num_pixels)
                accum[view, 0] += np.bincount(pixel, weights=value, minlength=num_pixels)
                sizes[view, 1:] += np.bincount(flat, minlength=num_pixels*4).reshape(4, num_pixels)
                accum[view, 1:] += np.bincount(flat, weights=value, minlength=num_pixels*4).reshape(4, num_pixels)
                np.maximum.at(maxima[view], pixel, value)
                seen[view, pixel] = True
        lanes += seen
    grid, inside = grid_index(raw["xyz_mm"], lower)
    grid, mapping = grid[inside], mapping[inside]
    quality = np.clip(raw["score"][inside], 0., 1.)
    bone = np.zeros((2, 2, num_pixels), np.float32)
    sacral = part[mapping] == 3
    for view, axis in enumerate((1, 2)):
        pixel = grid[:, 0] * width + grid[:, axis]
        np.maximum.at(bone[view, 0], pixel, quality)
        np.maximum.at(bone[view, 1], pixel[sacral], quality[sacral])
    average = accum / np.maximum(sizes, 1)
    maps = np.concatenate((average[:, :1], maxima[:, None], average[:, 1:],
                           np.minimum(1., np.log1p(sizes[:, :1]) / 8.),
                           lanes[:, None] / max(1, len(lane_values)),
                           sizes[:, :1] > 0, bone), axis=1)
    maps = maps.reshape(2, len(CHANNELS), int(SHAPE[0]), width).astype(np.float16)
    longitudinal = np.any(maps[:, CHANNELS.index("observed")] > 0, axis=(0, 2))
    return maps, longitudinal, {"sampled_raster_positions": sampled,
                                "inside_raster_positions": retained, "lanes": len(lane_values)}


def build_actor(historical, shared, out, dataset, case, path):
    info = dataset["cases"][case]
    if case in info["baseline_fit"]:
        raise ValueError(f"{case} enters its own frozen detector fitting")
    pose, sources = public_pose(historical, case, dataset)
    _, _, card, (raw, _, mapping, _, error, _), provenance = existing(historical, shared, case, pose)
    base, v34 = verified_arrays(path.with_suffix(".npz"))
    xyz = base["xyz_mm"]
    # Shared fixed-size lattice centered from measured point coordinates alone.
    middle = (np.quantile(xyz, .005, axis=0) + np.quantile(xyz, .995, axis=0)) / 2.
    lower = middle - SPACING * (SHAPE - 1) / 2.
    images = np.load(historical / A3 / "supervision" / case / "images.npy", mmap_mode="r")
    views, observed, counts = compound(images, pose, raw, mapping, base["part"], lower)
    anchor = v34["records"][0].get("anchor") or card["numbering"]["anchor"]
    anchor_xyz = anchor.get("anchor_xyz")
    actor_path = out / "actor" / f"{case}.npz"
    np.savez_compressed(actor_path, coronal=views[0], sagittal=views[1], lower=lower, spacing=SPACING,
                        longitudinal_observed=observed, xyz=xyz, part=base["part"], side=base["side"],
                        levels=base["levels"][0], vertex=base["vertex"], membership=base["membership"],
                        anchor_valid=bool(anchor.get("valid")), anchor_xyz=np.nan if anchor_xyz is None else anchor_xyz,
                        anchor_uncertainty_mm=float(anchor.get("uncertainty_mm") or 6.))
    return {"actor_sha256": digest(actor_path), "registration_max_mm": error, "cohort": info["cohort"],
            "upstream_actor_stage": card["stage"], "baseline_detector_fit": info["baseline_fit"],
            "source_hashes": {**sources, **provenance}, "incumbent_actor": str(path),
            "input_raster_frames": len(images), "original_vertices": len(xyz),
            "observed_longitudinal_bins": int(observed.sum()), **counts}


def build_supervision(historical, out, case):
    actor = out / "actor" / f"{case}.npz"
    with np.load(actor, allow_pickle=False) as arrays:
        points = arrays["xyz"]
        lower = arrays["lower"]
        observed = arrays["longitudinal_observed"]
    reference, card = verified_arrays(historical / V17 / "evaluation" / f"{case}.npz", "reference_sha256")
    xyz, part, owner = (reference[k] for k in ("xyz", "part", "owner"))
    fixed = index_for(points, reference)
    np.testing.assert_array_equal(fixed, reference["E0_fixed_index"])
    grid, inside = grid_index(xyz, lower)
    valid = (fixed >= 0) & inside
    center, center_xyz, count = np.full(5, np.nan), np.full((5, 3), np.nan), np.zeros(5, dtype=int)
    foreground = np.zeros(len(observed), bool)
    for level in range(1, 6):
        selection = valid & (owner == level) & (part < 3)
        count[level - 1] = int(selection.sum())
        if selection.sum() >= 12:
            coords = xyz[selection]
            center_xyz[level - 1] = np.median(coords, axis=0)
            center[level - 1] = center_xyz[level - 1, 0]
            low, high = np.quantile(grid[selection, 0], [.10, .90]).astype(int)
            foreground[low:high + 1] = True
    boundary = (center[:-1] + center[1:]) / 2.
    sacrum_xyz = xyz[valid & (part == 3)]
    supervision = out / "supervision" / f"{case}.npz"
    np.savez_compressed(supervision, centers_mm=center, boundary_mm=boundary, centers_xyz=center_xyz,
                        qualified_center_points=count, foreground=foreground,
                        reference_xyz=xyz, owner=owner, part=part, side=reference["side"],
                        reference_owner=owner, reference_part=part, reference_side=reference["side"],
                        sacrum_xyz=sacrum_xyz, fixed_index=fixed)
    return {"supervision_sha256": digest(supervision), "reference_sha256": card["reference_sha256"],
            "centers": int(np.isfinite(center).sum()), "boundaries": int(np.isfinite(boundary).sum()),
            "matched_lumbar": int(((fixed >= 0) & (part < 3)).sum()),
            "sacrum_measured_reference_points": int(len(sacrum_xyz))}


def write(path, data):
    path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--historical", type=Path, required=True)
    parser.add_argument("--shared", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    output = args.cache
    for name in ("actor", "supervision"):
        (output / name).mkdir(parents=True, exist_ok=True)
    paths = sorted(archive_paths(args.shared).items())[:args.limit]
    dataset = sealed(args.historical / A3 / "dataset.json")
    actors = {}
    for case, path in paths:
        actors[case] = build_actor(args.historical, args.shared, output, dataset, case, path)
        print("registered", case, actors[case]["registration_max_mm"], actors[case]["observed_longitudinal_bins"], flush=True)
    write(output / "actor_manifest.json", {"channels": CHANNELS, "spacing": SPACING, "shape": SHAPE.tolist(),
          "pixel_stride": PIXEL_STRIDE, "cases": actors})
    if args.limit is None:
        assert len(actors) == 44
        write(output / "folds.json", folds(actors))
    # The actor cache and digest are finalized before opening any reference file.
    labels = {case: build_supervision(args.historical, output, case) for case, _ in paths}
    write(output / "supervision_manifest.json", {"cases": labels})


if __name__ == "__main__":
    main()
