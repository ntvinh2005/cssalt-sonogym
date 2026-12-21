"""Calibrated coronal and transverse observations with separate fitted targets."""
from pathlib import Path

import numpy as np
from scipy.ndimage import maximum_filter

from experiments.multi_anatomy.stage1_v39.structure.archives import arrays, verified

SPACING_MM = 1.5
TRANSVERSE_STEP = 2
TRANSVERSE_HALF_WIDTH = 1
ROLE_NAMES = ("TP", "SAP", "SP")


def actor_views(path, sha):
    verified(path, sha)
    actor = arrays(path)
    volume = actor.pop("volume")
    observed = volume[4] > 0
    count = np.maximum(observed.sum(axis=-1), 1)
    coronal = volume.max(axis=-1)
    coronal[0] = volume[0].sum(axis=-1, dtype=np.float32) / count
    coronal[3] = volume[3].sum(axis=-1, dtype=np.float32) / count
    planes = np.flatnonzero(observed.sum(axis=(1, 2)) >= 30)
    planes = planes[planes % TRANSVERSE_STEP == 0]
    u, y, z = volume.shape[1:]
    offset = np.arange(-TRANSVERSE_HALF_WIDTH, TRANSVERSE_HALF_WIDTH + 1)
    index = np.clip(planes[:, None] + offset, 0, u - 1)
    slices = volume[:, index].max(axis=2).transpose(1, 0, 2, 3).copy()
    return actor, coronal, slices, planes


def gaussian(canvas, center, sigma):
    p, q = center
    radius = int(np.ceil(3 * sigma))
    pn, qn = int(round(p)), int(round(q))
    left, right = max(0, pn - radius), min(canvas.shape[0], pn + radius + 1)
    top, bottom = max(0, qn - radius), min(canvas.shape[1], qn + radius + 1)
    value = np.exp(-((np.arange(left, right)[:, None] - p) ** 2 +
                     (np.arange(top, bottom)[None, :] - q) ** 2) / (2 * sigma ** 2))
    np.maximum(canvas[left:right, top:bottom], value, out=canvas[left:right, top:bottom])


def targets(actor, label, coronal, slices, planes):
    coords = actor["point_voxel"]
    owner, part, side = (label[k] for k in ("target", "native_part", "native_side"))
    known = owner >= 0
    coronal_target = np.zeros(coronal.shape[-2:], np.float32)
    coronal_mask = coronal[4] > 0
    centers = []
    for group in range(1, 6):
        xyz = coords[owner == group]
        if len(xyz) >= 12:
            center = np.median(xyz, axis=0)
            gaussian(coronal_target, center[:2], 2.5)
            centers.append(center)
    center = np.array(centers, dtype=np.float32).reshape(-1, 3)
    trans_target = np.zeros((len(slices), 3, *slices.shape[-2:]), np.float16)
    trans_mask = np.zeros((len(slices), 1, *slices.shape[-2:]), bool)
    points = []
    for i, x in enumerate(planes):
        band = known & (np.abs(coords[:, 0] - x) <= TRANSVERSE_HALF_WIDTH)
        local = coords[band]
        interior = np.zeros(slices.shape[-2:], bool)
        if len(local):
            interior[local[:, 1], local[:, 2]] = True
        trans_mask[i, 0] = maximum_filter(interior, size=7) & (slices[i, 4] > 0)
        rows = []
        for group in np.unique(owner[band & (owner > 0)]):
            for role in range(len(ROLE_NAMES)):
                semantic = band & (owner == group) & (part == role)
                for laterality in np.unique(side[semantic]):
                    local = coords[semantic & (side == laterality), 1:]
                    if len(local) >= 2:
                        center_yz = np.median(local, axis=0)
                        point = local[np.argmin(np.linalg.norm(local - center_yz, axis=1))]
                        gaussian(trans_target[i, role], point, 1.7)
                        rows.append([role, int(point[0]), int(point[1])])
        points.append(np.array(rows, dtype=np.int16).reshape(-1, 3))
    # Positive gates require qualified observations near both projected targets.
    aligned = (np.min(np.abs(planes[:, None] - center[:, 0]), axis=1) <= 4
               if len(center) else np.zeros(len(planes), dtype=bool))
    aligned &= np.array([len(p) > 0 for p in points])
    return {"coronal": coronal_target, "coronal_mask": coronal_mask, "centers": center,
            "transverse": trans_target, "transverse_mask": trans_mask,
            "landmark_points": points, "aligned": aligned}


def volume_path(cache, case):
    return Path(cache) / "actor" / f"{case}.npz"
