"""Measure archived simulator first-hit coverage on physically uniform reference faces."""

from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import nibabel as nib
import numpy as np
from scipy.spatial import cKDTree

from run_stage1_confirmation import read_json
from .stage1_landmark_v5_data import BONE_CODES, PROTOCOL, sample_semantic
from .stage1_landmark_v6_data import check, sealed
from .stage1_landmark_v150 import chart_sources
from .stage1_multilane_clouds import read_cloud
from .stage1_multilane_evaluate import SPACING

PARTS = ("TP", "SAP", "SP")


def bin_keys(points, step):
    return {tuple(v) for v in np.unique(np.floor(points/step).astype(np.int32), axis=0)}


def occupied(points, step):
    if not len(points):
        return np.empty((0, 3))
    keys, inverse = np.unique(np.floor(points/step).astype(np.int64), axis=0, return_inverse=True)
    size = np.bincount(inverse)
    return np.column_stack([np.bincount(inverse, weights=col, minlength=len(keys))/size
                           for col in points.T])


def identity(code, part, side):
    return f"L{32-code}_{PARTS[part]}" + (f"_{'LR'[side]}" if part < 2 else "")


def faces(volume):
    bone = np.isin(volume, BONE_CODES)
    target = np.isin(volume, (25, 27, 28, 29, 30, 31))
    owners, points = [], []
    for axis in range(3):
        for sign in (-1, 1):
            adjacent = np.zeros_like(bone)
            src, dst = [slice(None)]*3, [slice(None)]*3
            src[axis], dst[axis] = (slice(1, None), slice(None, -1)) if sign > 0 else (slice(None, -1), slice(1, None))
            adjacent[tuple(dst)] = bone[tuple(src)]
            ix = np.argwhere(target & ~adjacent)
            q = (ix+.5)*SPACING
            q[:, axis] += sign*SPACING/2
            owners.append(ix)
            points.append(q)
    return np.concatenate(owners), np.concatenate(points)


def surfaces(root, inventory):
    label, seg, transform, registration, hashes = chart_sources(
        root, inventory["anatomy"], SimpleNamespace(public=Path(inventory["public"])))
    for k, v in hashes.items():
        if v != inventory["path_sha256"][k]:
            raise ValueError("Registered surface differs from the archived V15.0 asset")
    ray_path = transform.with_name("R1_raw.npz")
    check(ray_path, inventory["path_sha256"]["reference_r1_sha256"])
    rays = read_cloud(ray_path)
    volume = nib.load(label)
    if nib.aff2axcodes(volume.affine) != ("R", "A", "S") or not np.allclose(nib.affines.voxel_sizes(volume.affine), SPACING, atol=.01):
        raise ValueError("Reference surface grid does not match the archived ray transform")
    subregions = nib.load(seg)
    voxels = np.asarray(volume.dataobj, dtype=np.uint8)
    semantic = np.asarray(subregions.dataobj, dtype=np.uint8)
    inverse = np.linalg.inv(subregions.affine)
    rotation = np.asarray(registration["native_to_base_rotation"])
    origin = np.asarray(registration["native_to_base_translation_mm"])
    face_owners, native = faces(voxels)
    mapped = native@rotation.T+origin
    eye = (rays["xyz_mm"]-origin)@rotation
    ray_index = np.floor(eye/SPACING).astype(np.int32)
    in_volume = ((ray_index >= 0) & (ray_index < voxels.shape)).all(axis=1)
    ray_index = ray_index.clip(0, np.array(voxels.shape)-1)
    ray_code = voxels[tuple(ray_index.T)]
    in_volume &= ray_code == rays["level"]
    face_code = voxels[tuple(face_owners.T)]
    mapping = read_json(PROTOCOL)
    parts = np.full(256, -1, np.int8)
    for k, v in mapping["lumbar_subregion_to_class"].items():
        parts[int(k)] = v

    def owned(indices, codes):
        family = parts[sample_semantic(indices, volume.affine, semantic, inverse)]
        lateral = nib.affines.apply_affine(volume.affine, indices)[:, 0]
        side = np.full(len(indices), -1, np.int8)
        for code in range(27, 32):
            mid = np.median(nib.affines.apply_affine(volume.affine, np.argwhere(voxels == code))[:, 0])
            at = codes == code
            delta = lateral[at]-mid
            dead = mapping["boundary_side_deadband_mm"]
            side[at] = np.where(delta > dead, 1, np.where(delta < -dead, 0, -1))
        side[family == 2] = 2
        return family, side

    face_part, face_side = owned(face_owners, face_code)
    hit_part, hit_side = owned(ray_index, ray_code)
    lane_by_frame = {r["frame"]: r["lane"] for r in inventory["frames"]}
    lanes = np.asarray([lane_by_frame.get(int(f), -1) for f in rays["frame"]])
    output = {}
    for code, part, side in [(25, -1, -1), *((c, p, h) for c in range(27, 32)
                                          for p, h in ((0, 0), (0, 1), (1, 0), (1, 1), (2, 2)))]:
        on_surface = face_code == code
        incident = in_volume & (rays["level"] == code)
        if code != 25:
            on_surface &= (face_part == part) & (face_side == side)
            incident &= (hit_part == part) & (hit_side == side)
        full = mapped[on_surface]
        if not len(full):
            continue
        d, i = cKDTree(full).query(rays["xyz_mm"][incident], distance_upper_bound=SPACING)
        passed = np.isfinite(d)
        hit = i[passed]
        hit_lanes = lanes[incident][passed]
        by_lane = {int(l): set(hit[hit_lanes == l]) for l in np.unique(hit_lanes) if l >= 0}
        frequency = Counter(i for lane in by_lane.values() for i in lane)
        name = "Sacrum" if code == 25 else identity(code, part, side)
        output[name] = {"full": full, "visible": full[np.unique(hit)],
                        "incident_rays": int(incident.sum()), "matched_rays": int(passed.sum()),
                        "lanes": {l: {"faces": len(ix), "unique_faces": sum(frequency[i] == 1 for i in ix),
                                      "center": np.median(full[sorted(ix)], axis=0)}
                                  for l, ix in by_lane.items()}}
    return output


def spatial_loss(surface, measured, semantic, clustered, step):
    full, visible = (bin_keys(surface[k], step) for k in ("full", "visible"))
    stores = [bin_keys(points, step) for points in (measured, semantic, clustered)]
    return {"full_surface_faces": len(surface["full"]), "first_hit_faces": len(surface["visible"]),
            "full_bins": len(full), "visible_bins": len(visible),
            "model_a_visible_bins": len(stores[0] & visible),
            "model_b_visible_bins": len(stores[1] & visible),
            "g0_visible_bins": len(stores[2] & visible),
            "model_a_bins": len(stores[0]), "model_b_bins": len(stores[1]), "g0_bins": len(stores[2]),
            "incident_rays": surface["incident_rays"], "matched_rays": surface["matched_rays"],
            "lanes": surface["lanes"]}
