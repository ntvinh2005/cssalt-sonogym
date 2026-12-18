"""Bounded rigid whole-shape comparisons on measured cortical endpoint pairs."""

from itertools import combinations

import nibabel as nib
import numpy as np
from scipy.ndimage import binary_erosion
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from .stage1_landmark_v5_data import sample_semantic
from .stage1_landmark_v38_evidence import OLD_PART, assets
from .stage1_multilane_evaluate import SPACING

PART_CODES = {p: k for k, p in OLD_PART.items()}


def library(root, dataset, cases, cfg):
    """Extract thin posterior shells. User-space templates contain no source level labels."""
    result, inputs = [], {}
    for case in cases:
        proc, semantic, _, metrics, hashes = assets(root, case, dataset[case])
        sim, ann = nib.load(proc), nib.load(semantic)
        vol = np.asarray(sim.dataobj, dtype=np.uint8)
        labels = np.asarray(ann.dataobj, dtype=np.uint8)
        inv = np.linalg.inv(ann.affine)
        rotation = np.asarray(metrics["native_to_base_rotation"])
        offset = np.asarray(metrics["native_to_base_translation_mm"])
        for level in range(27, 32):
            voxel = np.argwhere(vol == level)
            low, high = voxel.min(axis=0), voxel.max(axis=0) + 1
            box = tuple(slice(a, b) for a, b in zip(low, high))
            mask = vol[box] == level
            shell = np.argwhere(mask & ~binary_erosion(mask)) + low
            subtype = sample_semantic(shell, sim.affine, labels, inv)
            keep = np.isin(subtype, (3, 4, 5, 6, 7))
            if keep.sum() < 40:
                continue
            shell = shell[keep]
            subtype = subtype[keep]
            # A six-direction voxel outward normal is sufficient for the coarse ray screen.
            normals = np.zeros_like(shell, dtype=float)
            for axis in range(3):
                unit = np.eye(3, dtype=int)[axis]
                p = np.minimum(shell + unit, np.array(vol.shape) - 1)
                m = np.maximum(shell - unit, 0)
                normals[:, axis] = (vol[tuple(m.T)] == level).astype(float) - (vol[tuple(p.T)] == level)
            points = ((shell + .5) * SPACING) @ rotation.T + offset
            points -= np.median(points, axis=0)
            normals = normals @ rotation.T
            normal_len = np.linalg.norm(normals, axis=1)
            normals /= np.maximum(normal_len[:, None], 1e-6)
            stride = cfg["shape_voxel_mm"]
            _, at = np.unique(np.floor(points / stride).astype(int), axis=0, return_index=True)
            result.append({"source": case, "id": len(result), "xyz": points[at], "normal": normals[at],
                           "part": subtype[at]})
        inputs[case] = hashes
    return result, inputs


def samples(raw, pose, frame, membership, group):
    ids = np.flatnonzero((membership == group) & (raw["score"] >= .5))
    if not len(ids):
        return np.empty((0, 3)), np.empty((0, 3)), np.empty((0, 3))
    ids = ids[np.argsort(raw["frame"][ids], kind="stable")]
    ids = ids[np.linspace(0, len(ids) - 1, min(len(ids), 20), dtype=int)]
    rays = pose["basis"][frame[ids], :, 2]
    measured = raw["xyz_mm"][ids]
    origin = measured - .5 * raw["pixel_row"][ids, None] * rays
    return measured, origin, rays


def ray_screen(xyz, normals, samples_, cfg):
    """Check proximal contradictions only on registered rays with reliable deeper returns."""
    tested = contradictions = 0
    for measured, origin, axes in samples_:
        if not len(measured):
            continue
        relative = xyz[None, :, :] - origin[:, None, :]
        depth = np.einsum("nkj,nj->nk", relative, axes)
        lateral = (np.einsum("nkj,nkj->nk", relative, relative) - depth ** 2)
        incidence = -axes @ normals.T
        permissible = (depth > 0) & (lateral <= cfg["shape_ray_lateral_mm"] ** 2)
        permissible &= incidence >= cfg["shape_ray_min_cosine"]
        pred = np.min(np.where(permissible, depth, np.inf), axis=1)
        reliable = np.isfinite(pred)
        true = np.einsum("ij,ij->i", measured - origin, axes)
        contradictions += np.sum(reliable & (true - pred > cfg["shape_ray_conflict_mm"]))
        tested += reliable.sum()
    return int(tested), int(contradictions)


def fit_pair(a, b, templates, spacing, samples_, cfg):
    """Fit both hypotheses with the same rotation, spacing prior and translation DOF."""
    measured = [a["xyz"], b["xyz"]]
    centers = [p.mean(axis=0) for p in measured]
    parts = [PART_CODES[a["part"]], PART_CODES[b["part"]]]
    arm_names = ("centroid_extent", "surface", "semantic_surface", "visible_surface")
    best = {arm: {} for arm in arm_names}
    direction = 1 if centers[1][0] >= centers[0][0] else -1
    for t in templates:
        for degrees in cfg["shape_rotation_deg"]:
            yaw = Rotation.from_euler("z", degrees, degrees=True)
            xyz = yaw.apply(t["xyz"]) * cfg["shape_scale"]
            normal = yaw.apply(t["normal"])
            pp = [xyz[t["part"] == code] for code in parts]
            if min(map(len, pp)) < 3:
                continue
            trees = [cKDTree(p) for p in pp]
            tree = cKDTree(xyz)
            centers_t = [p.mean(axis=0) for p in pp]
            extent_t = [np.quantile(p, .9, axis=0) - np.quantile(p, .1, axis=0) for p in pp]
            extent = [np.quantile(p, .9, axis=0) - np.quantile(p, .1, axis=0) for p in measured]
            for model in ("same", "adjacent"):
                shift = np.array([spacing * direction, 0., 0.]) if model == "adjacent" else np.zeros(3)
                delta = ((centers[0] - centers_t[0]) + (centers[1] - centers_t[1] - shift)) / 2
                centered = [a["xyz"] - delta, b["xyz"] - delta - shift]
                center_loss = np.mean([np.linalg.norm(p - v) for p, v in zip(centers, (centers_t[0] + delta,
                                                                                          centers_t[1] + delta + shift))])
                center_loss += .25 * np.mean([np.linalg.norm(i - j) for i, j in zip(extent, extent_t)])
                symmetric_xyz = xyz + delta
                hypotheses = [symmetric_xyz] if model == "same" else [symmetric_xyz, symmetric_xyz + shift]
                surface_loss = np.mean([tree.query(p)[0].mean() for p in centered])
                semantic_loss = np.mean([tr.query(p)[0].mean() for tr, p in zip(trees, centered)])
                record = {"template": t["id"], "source": t["source"], "degrees": degrees,
                          "translation": delta.tolist(), "displacement": shift.tolist()}
                scores = [center_loss, surface_loss, semantic_loss]
                for name, value in zip(arm_names, scores):
                    if model not in best[name] or best[name][model]["cost"] > value:
                        best[name][model] = dict(record, cost=float(value))
                old = best["visible_surface"].get(model, {}).get("cost", np.inf)
                if semantic_loss >= old:
                    continue
                nrays, conflicts = ray_screen(np.concatenate(hypotheses),
                                              np.tile(normal, (len(hypotheses), 1)), samples_, cfg)
                if nrays < cfg["shape_min_check_rays"]:
                    continue
                value = semantic_loss + cfg["shape_visibility_penalty_mm"] * conflicts / nrays
                if value < old:
                    best["visible_surface"][model] = dict(record, cost=float(value),
                                                         rays=nrays, proximal_contradictions=conflicts)
    return best


def actor_pairs(case, nodes, public, raw, pose, frame, member, templates, spacing, cfg):
    """Pick geometry-relevant cases and seal fit costs before opening held ownership."""
    candidates = []
    for i, j in combinations(sorted(nodes), 2):
        a, b = nodes[i], nodes[j]
        separation = np.asarray(a["center"]) - np.asarray(b["center"])
        distance = np.linalg.norm(separation)
        if distance <= cfg["shape_pair_center_max_mm"] and abs(separation[0]) <= cfg["shape_pair_longitudinal_max_mm"]:
            if a["part"] != b["part"] or {a["side"], b["side"]} == {0, 1}:
                p = public.get((i, j), .5)
                candidates.append((abs(p - .5), distance, i, j))
    rows = []
    for _, distance, i, j in sorted(candidates)[:cfg["shape_pair_budget_per_anatomy"]]:
        a, b = nodes[i], nodes[j]
        inputs = []
        rays = []
        for group, item in ((i, a), (j, b)):
            hits = item["indices"]
            hits = hits[np.linspace(0, len(hits) - 1, min(len(hits), 48), dtype=int)]
            inputs.append(dict(xyz=pose["fused_xyz"][hits], part=item["part"]))
            rays.append(samples(raw, pose, frame, member, group))
        comparison = fit_pair(*inputs, templates, spacing, rays, cfg)
        rows.append({"anatomy": case, "i": i, "j": j, "distance_mm": float(distance),
                     "longitudinal_mm": abs(float(a["center"][0] - b["center"][0])), "E2": public.get((i, j)),
                     "family": "-".join(map(str, sorted((a["part"], b["part"])))), "models": comparison})
    return rows
