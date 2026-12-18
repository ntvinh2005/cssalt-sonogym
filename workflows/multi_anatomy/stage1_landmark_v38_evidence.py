"""Pre-fusion measured endpoint qualification and narrow local numbering replay."""

from collections import Counter, defaultdict
from itertools import combinations
from types import SimpleNamespace

import nibabel as nib
import numpy as np
from scipy.ndimage import distance_transform_edt
from scipy.spatial import cKDTree

from .stage1_landmark_v5_data import ray_indices, sample_semantic
from .stage1_landmark_v6_data import check
from .stage1_landmark_v92_evaluate import npz
from .stage1_landmark_v150 import chart_sources
from .stage1_landmark_v160_graph import translations
from .stage1_multilane_evaluate import SPACING

FAMILIES = (4, 5, 6)
OLD_PART = {4: 2, 5: 0, 6: 1}


def assets(root, sid, source):
    from pathlib import Path

    proc, semantic, register, metrics, hashes = chart_sources(root, sid, SimpleNamespace(public=Path(source["public"])))
    return proc, semantic, register, metrics, hashes


def native(root, sid, source, raw, mapping, frame, rays, cfg):
    """Keep geometry, first-hit echo evidence and fine reference quality separate."""
    proc, semantic, register, metrics, hashes = assets(root, sid, source)
    sim, ann = nib.load(proc), nib.load(semantic)
    volume = np.asarray(sim.dataobj, dtype=np.uint8)
    labels = np.asarray(ann.dataobj, dtype=np.uint8)
    rotation = np.asarray(metrics["native_to_base_rotation"])
    offset = np.asarray(metrics["native_to_base_translation_mm"])
    inv = np.linalg.inv(ann.affine)

    def load(kind, digest):
        path = register.with_name(f"{kind}_raw.npz")
        check(path, source["source_hashes"][digest])
        return npz(path)

    first = load("R1", "reference_r1_sha256")
    echo = load("R2", "r2_sha256")

    def sample(rows):
        voxel = np.floor((rows["xyz_mm"] - offset) @ rotation / SPACING).astype(int)
        inside = ((voxel >= 0) & (voxel < volume.shape)).all(axis=1)
        point = np.clip(voxel, 0, np.asarray(volume.shape) - 1)
        owner = volume[tuple(point.T)].astype(int)
        part = sample_semantic(point, sim.affine, labels, inv)
        inside &= np.isin(owner, range(27, 32)) & (owner == rows["level"])
        return point, np.where(inside, 32 - owner, 0), np.where(inside, part, 0)

    _, first_owner, first_part = sample(first)
    voxel, echo_owner, echo_part = sample(echo)
    # R1 records the first physical hit. R2 records an echo-compatible observed ray.
    correspondence = ray_indices(echo, first, cfg["same_ray_rows"], cfg["same_ray_mm"])
    agree = (correspondence >= 0) & (echo_owner > 0)
    agree &= echo_owner == first_owner[correspondence.clip(0)]
    agree &= echo_part == first_part[correspondence.clip(0)]
    coordinates = np.rint(nib.affines.apply_affine(inv @ sim.affine, voxel)).astype(int)
    med = np.array([np.median(voxel[echo_owner == l, 0]) if (echo_owner == l).any() else np.nan
                    for l in range(6)])
    side = np.where(voxel[:, 0] < med[echo_owner] - 2 / SPACING, 0,
                    np.where(voxel[:, 0] > med[echo_owner] + 2 / SPACING, 1, -1))
    side[echo_part == 4] = 2
    boundary = np.ones(len(echo_owner), bool)
    within = ((coordinates >= 0) & (coordinates < labels.shape)).all(axis=1)
    for part in cfg["native_parts"]:
        code = int(part)
        q = np.flatnonzero(within & agree & (echo_part == code))
        if not len(q):
            continue
        xyz = coordinates[q]
        low = np.maximum(xyz.min(axis=0) - 5, 0)
        high = np.minimum(xyz.max(axis=0) + 6, labels.shape)
        crop = tuple(slice(a, b) for a, b in zip(low, high))
        depth = distance_transform_edt(labels[crop] == code, sampling=nib.affines.voxel_sizes(ann.affine))
        boundary[q] = depth[tuple((xyz - low).T)] < cfg["boundary_mm"]
    link = ray_indices(raw, echo, cfg["same_ray_rows"], cfg["same_ray_mm"])
    k = link.clip(0)
    measured = (link >= 0) & (mapping >= 0)
    e = rays["target"][frame, raw["pixel_col"]]
    agrees_echo = measured & agree[k] & (e >= 0) & (e < 200)
    agrees_echo &= abs(e.astype(int) - raw["pixel_row"]) <= cfg["same_ray_rows"]
    fine = agrees_echo & ~boundary[k] & (side[k] >= 0)
    # Any qualified ray reporting another owner/subregion makes the fused endpoint ambiguous.
    identity = echo_owner[k] * 96 + echo_part[k] * 4 + side[k] + 1
    n = int(mapping.max()) + 1
    lo, hi = np.full(n, 10000), np.zeros(n, int)
    np.minimum.at(lo, mapping[fine], identity[fine])
    np.maximum.at(hi, mapping[fine], identity[fine])
    clean = fine & (lo[mapping.clip(0)] == hi[mapping.clip(0)])
    rows = []
    for part, name in cfg["native_parts"].items():
        code = int(part)
        q = clean & (echo_part[k] == code)
        ids = np.unique(np.column_stack((echo_owner[k][q], side[k][q])), axis=0)
        rows.append(dict(anatomy=sid, structure=name, native_voxels=int((labels == code).sum()),
                         processed_lumbar_present=int(np.any((first_part == code) & (first_owner > 0))),
                         first_visible_rays=int((first_part == code).sum()),
                         registered_reference_echo_rays=int((agree & (echo_part == code)).sum()),
                         measured_echo_rows=int((agrees_echo & (echo_part[k] == code)).sum()),
                         boundary_rejected=int((agrees_echo & boundary[k] & (echo_part[k] == code)).sum()),
                         unique_qualified_fused=len(np.unique(mapping[q])), qualified_hits=int(q.sum()),
                         measured_structures=len(ids), qualified_frames=len(np.unique(frame[q])),
                         qualified_lanes=len(np.unique(raw["lane"][q]))))
    return {"fine": clean, "owner": echo_owner[k], "part": echo_part[k], "side": side[k], "ct_index": coordinates[k]}, rows, hashes


def public_regions(raw, mapping, frame, membership, threshold, cfg):
    """Build actor regions from cortical pixels alone before exposing evaluator labels."""
    k = np.flatnonzero((mapping >= 0) & (raw["score"] >= threshold))
    order = k[np.lexsort((raw["pixel_row"][k], raw["pixel_col"][k], frame[k]))]
    col = raw["pixel_col"][order].astype(int)
    row = raw["pixel_row"][order].astype(int)
    breaks = np.r_[True, (np.diff(frame[order]) != 0) | (np.diff(col) > 2) |
                   (abs(np.diff(row)) > 4) | (np.diff(col) == 0)]
    chunks = np.split(order, np.flatnonzero(breaks)[1:])
    regions = []
    for chunk in chunks:
        if len(chunk) < cfg["minimum_region_hits"]:
            continue
        # Cap the width so a long cortical stripe cannot imply one physical identity.
        for i in range(0, len(chunk), cfg["region_max_span_columns"]):
            hits = chunk[i:i + cfg["region_max_span_columns"]]
            if len(hits) < cfg["minimum_region_hits"]:
                continue
            points = np.unique(mapping[hits])
            member = membership[points]
            pairs = Counter(member[member >= 0])
            cid = pairs.most_common(1)[0] if pairs else (-1, 0)
            original = cid[0] if cid[1] >= cfg["minimum_bound_vertices"] and cid[1] >= .8 * len(points) else -1
            regions.append(dict(id=len(regions), frame=int(frame[hits[0]]), hits=hits, vertex=points,
                                original=int(original), center=np.median(raw["xyz_mm"][hits], axis=0)))
    return regions


def qualify_regions(regions, qualified, mapping, membership, cfg):
    for r in regions:
        ids = r["hits"][qualified["fine"][r["hits"]]]
        regions_eval = {}
        if len(ids) >= cfg["minimum_region_hits"]:
            keys = np.column_stack([qualified[k][ids] for k in ("owner", "part", "side")])
            u, n = np.unique(keys, axis=0, return_counts=True)
            mode = u[n.argmax()]
            if n.max() >= .8 * len(ids) and n.max() >= cfg["minimum_region_hits"]:
                match = np.all(keys == mode, axis=1)
                exact = membership[np.unique(mapping[ids[match]])]
                targets = Counter(exact[exact >= 0])
                verified = (targets.most_common(1)[0] if targets else (-1, 0))
                if verified[1] < cfg["minimum_bound_vertices"] or len(targets) != 1:
                    verified = (-1, 0)
                regions_eval = dict(owner=int(mode[0]), part=int(mode[1]), side=int(mode[2]),
                                    qualified_hits=int(n.max()), verified=int(verified[0]), fine_hits=ids[match])
        yield {**r, **regions_eval}


def coobservations(regions, pose, cfg):
    valid = [r for r in regions if "owner" in r]
    frames = defaultdict(list)
    for r in valid:
        frames[r["frame"]].append(r)
    by_frame = set(frames)
    basis = pose["basis"]
    opposite = np.cos(np.radians(cfg["complement_min_angle_deg"]))
    axes = basis[:, :, 1]
    pose_pairs = cKDTree(pose["origin"]).query_pairs(cfg["complement_pose_mm"], output_type="ndarray")
    other = defaultdict(list)
    for i, j in pose_pairs:
        if i in by_frame and j in by_frame and abs(axes[i] @ axes[j]) <= opposite:
            other[int(i)].append(int(j))
    for f, q in frames.items():
        for a, b in combinations(q, 2):
            yield "image", a, b
        for h in range(f + 1, f + 1 + cfg["neighbor_frames"]):
            if h in by_frame and pose["lane"][f] == pose["lane"][h]:
                if np.linalg.norm(pose["origin"][h] - pose["origin"][f]) <= cfg["neighbor_pose_mm"]:
                    for a in q:
                        for b in frames[h]:
                            yield "window", a, b
        for h in other[f]:
            for a in q:
                for b in frames[h]:
                    yield "complementary", a, b


def facing(a, b, points, rays, cfg):
    direction = b["center"] - a["center"]
    distance = np.linalg.norm(direction)
    if not cfg["facet_min_mm"] <= distance <= cfg["facet_max_mm"]:
        return False
    if direction[0] <= 0 or a["side"] != b["side"] or a["side"] < 0:
        return False
    n = []
    for r in (a, b):
        x = points[r["fine_hits"]]
        if len(np.unique(x, axis=0)) < 4:
            return False
        _, s, v = np.linalg.svd(x - x.mean(axis=0), full_matrices=False)
        if s[1] < .4:
            return False
        normal = v[-1]
        ray = rays["basis"][r["frame"], :, 2]
        normal *= -np.sign(normal @ ray)
        n.append(normal)
    return min(n[0] @ (direction / distance), -n[1] @ (direction / distance)) >= cfg["minimum_facet_facing_cosine"]


def relation_rows(sid, regions, pose, raw, cfg):
    image = {}
    facet = {}
    for mode, a, b in coobservations(regions, pose, cfg):
        sides = (a.get("side"), b.get("side"))
        offset = b["owner"] - a["owner"]
        same_asset = (a["part"], a["side"], a["owner"]) == (b["part"], b["side"], b["owner"])
        if same_asset or abs(offset) > 1:
            continue
        asset = tuple(sorted((tuple(r[k] for k in ("owner", "part", "side")) for r in (a, b))))
        row = {"anatomy": sid, "observation": mode, "a": a["id"], "b": b["id"],
               "a_frame": a["frame"], "b_frame": b["frame"], "side_a": sides[0], "side_b": sides[1],
               "original_a": a["original"], "original_b": b["original"],
               "verified_a": a["verified"], "verified_b": b["verified"],
               "part_a": a["part"], "part_b": b["part"], "offset": offset}
        k = (mode, asset, a["original"], b["original"], a["verified"], b["verified"], offset)
        item = image.setdefault(k, dict(row, frame_votes=set()))
        item["frame_votes"].add((a["frame"], b["frame"]))
        if {a["part"], b["part"]} == {6, 7}:
            upper, lower = (a, b) if a["part"] == 7 else (b, a)
            # Measured facing evidence proposes direction. Reference checks it separately.
            candidate = facing(upper, lower, raw["xyz_mm"], pose, cfg)
            expected = lower["owner"] - upper["owner"] == 1
            k = (asset, upper["verified"], lower["verified"])
            item = facet.setdefault(k, dict(row, frame_votes=set(), geometry_supported=0, signed_correct=int(expected),
                                           cranial_iap=upper["verified"], caudal_sap=lower["verified"]))
            if candidate:
                item["geometry_supported"] += 1
                item["frame_votes"].add((upper["frame"], lower["frame"]))
    return list(image.values()), list(facet.values())


def constrained_local(nodes, constraints, incumbent, prior, anchor, cfg, boundaries=()):
    """Translate supported signed components while leaving unrelated clusters fixed."""
    neighbors = defaultdict(list)
    for i, j, offset in constraints:
        if i == j or i not in nodes or j not in nodes:
            continue
        neighbors[i].append((j, offset))
        neighbors[j].append((i, -offset))
    claims = {}
    diagnostics = Counter()
    remaining = set(neighbors)
    while remaining:
        start = min(remaining)
        offsets = {start: 0}
        pending = [start]
        conflict = False
        while pending:
            i = pending.pop()
            remaining.discard(i)
            for j, value in neighbors[i]:
                expected = offsets[i] + value
                if j in offsets:
                    conflict |= offsets[j] != expected
                else:
                    offsets[j] = expected
                    pending.append(j)
        if conflict:
            diagnostics["contradictory"] += 1
            continue
        if all(incumbent.get(i, 0) > 0 for i in offsets) and len({incumbent[i] - v for i, v in offsets.items()}) == 1:
            diagnostics["already_consistent"] += 1
            continue
        lo = min(offsets.values())
        span = max(offsets.values()) - lo
        if span > 4:
            diagnostics["out_of_domain"] += 1
            continue
        numberer = SimpleNamespace(by_id=nodes, prior=prior["prior"], priors=prior,
                                   cfg={"absolute_anchor_limit": cfg["numbering_residual_limit"]})
        options, pick = translations([(i, j - lo) for i, j in offsets.items()], numberer, [anchor],
                                     {"anchor_margin": cfg["numbering_margin"]})
        selected = next((r for r in options if r["start"] == pick), None)
        if selected is None:
            diagnostics["abstained_anchor"] += 1
            continue
        replacement = selected["labels"]
        proposed = {**incumbent, **claims, **replacement}
        # A previously consistent high-confidence external edge is a local veto.
        if any((i in offsets) != (j in offsets) and min(incumbent.get(i, 0), incumbent.get(j, 0)) > 0
               and incumbent[j] - incumbent[i] == expected and proposed[j] - proposed[i] != expected
               for i, j, expected in boundaries):
            diagnostics["retained_boundary_veto"] += 1
            continue
        claims.update(replacement)
        diagnostics["translated"] += 1
    return claims, diagnostics
