"""Generate deterministic descriptor variants with parent-only provenance."""

from copy import deepcopy
from hashlib import sha256

import numpy as np

CATEGORIES = (
    "geometry", "family", "track", "caudal", "internal_level",
    "geometry", "cranial", "unilateral", "duplicate", "anchor",
    "adjacent", "family_error", "side", "lookalike", "combined",
)


def limits(records, arm):
    gaps, residuals, offsets = [], [], []
    for actor, ref in records.values():
        centers = {int(i): np.median(list(parts.values())) for i, parts in ref["centers"].items()}
        gaps.extend(centers[i-1]-centers[i] for i in range(2, 6) if i-1 in centers and i in centers)
        offsets.extend(abs(v-centers[int(i)]) for i, parts in ref["centers"].items() for v in parts.values())
        a, r = actor[arm]["anchor"], ref["reference_edge"]
        if a["valid"] and r["valid"]:
            residuals.append(a["s"]-r["s"])
    d = np.asarray(residuals)
    center = np.median(d) if len(d) else 0.
    return {
        "spacing": np.clip(np.quantile(gaps, [.05, .95]), [12., 24.], [32., 52.]).tolist(),
        "offset": float(np.clip(np.quantile(offsets, .75)*.55, 2., 6.)),
        "anchor": float(np.clip(np.quantile(abs(d-center), .85), 4., 17.)) if len(d) else 8.,
    }


def move(row, delta, scale):
    median = np.asarray(row["median"])
    pts = median + (np.asarray(row["quantiles"])-median)*scale + delta
    row["median"] = (median+delta).tolist()
    row["quantiles"] = pts.tolist()
    row["extent"] = (np.asarray(row["extent"])*scale).tolist()
    row["cohesion_mm"] *= float(np.mean(scale))
    row["density_points_mm3"] /= float(np.prod(scale))


def anchor_move(anchor, dx):
    if anchor["valid"]:
        anchor["s"] += dx
        for k in ("interval", "support_interval_mm"):
            if anchor.get(k) is not None:
                anchor[k] = [x+dx for x in anchor[k]]
        if anchor.get("anchor_xyz") is not None:
            anchor["anchor_xyz"][0] += dx


def variant(actor, ref, arm, sid, index, seed, bounds, *, role, split, kind=None):
    digest = sha256(f"{seed}/{split}/{role}/{arm}/{sid}/{index}".encode()).digest()
    seed_value = int.from_bytes(digest[:8], "little")
    rng = np.random.default_rng(seed_value)
    if kind is None:
        kind = CATEGORIES[(index+int.from_bytes(sha256(sid.encode()).digest()[:2], "little")) % len(CATEGORIES)]
    strength = float(rng.uniform(.30, 1.) if role == "fit" else rng.uniform(.65, 1.20))
    shape = deepcopy(actor[arm])
    counts = deepcopy(ref["counts"][arm])
    owners = deepcopy(ref["owners"][arm])
    centers = deepcopy(ref["centers"])
    qualified_centers = {int(l): float(np.median(list(parts.values()))) for l, parts in centers.items()}
    qualified_edge = deepcopy(ref["reference_edge"])
    rows = shape["rows"]
    original = {r["id"]: r["id"] for r in rows}
    operations = {}
    if kind in ("geometry", "combined"):
        levels = sorted(qualified_centers, reverse=True)
        target = dict(qualified_centers)
        local_steps = {}
        for lower, upper in zip(levels, levels[1:]):
            old_step = (qualified_centers[upper]-qualified_centers[lower])/(lower-upper)
            if old_step <= 0:
                continue
            proposed = old_step + rng.normal(0., 2.5)*strength
            step = float(np.clip(proposed, *bounds["spacing"]))
            target[upper] = target[lower]+step*(lower-upper)
            local_steps[upper] = step
        # Keep the parent coordinate convention and use ownership only to construct variants.
        shifts = {l: target[l]-qualified_centers[l] for l in levels}
        family = rng.normal(0., bounds["offset"]*.36*strength, (3, 3))
        family = np.clip(family, -bounds["offset"], bounds["offset"])
        curvature = rng.uniform(-4., 4.)*strength
        asymmetry = rng.uniform(-.10, .10)*strength
        for row in rows:
            l = owners.get(str(row["id"]))
            if l not in target:
                l = min(levels, key=lambda i: abs(qualified_centers[i]-row["median"][0]), default=3)
            delta = family[row["part"]].copy()
            delta += [shifts.get(l, 0.), curvature*((l-3)/2)**2 + asymmetry*(row["side_offset_mm"] or 0.), 0.]
            move(row, delta, np.ones(3))
        for level, parts in centers.items():
            for p in parts:
                parts[p] += shifts[int(level)] + float(family[int(p), 0])
        dx = float(rng.uniform(-bounds["anchor"]*.42, bounds["anchor"]*.42))*strength
        anchor_move(shape["anchor"], dx)
        anchor_move(qualified_edge, dx)
        operations["geometry"] = {"level_shift_mm": shifts, "track_steps_mm": local_steps,
                                  "family_delta_mm": family.tolist(), "curvature_mm": curvature,
                                  "asymmetry": asymmetry, "edge_shift_mm": dx}
    level = int(rng.choice([2, 3, 4]))
    family_id = int(rng.integers(3))
    side = str(rng.choice(["L", "R"]))
    if kind in ("family", "track", "unilateral", "caudal", "cranial", "internal_level", "combined"):
        def removed(r):
            owner = owners.get(str(r["id"]))
            if kind == "family":
                return r["part"] == family_id and owner == level
            if kind == "track":
                return r["part"] == family_id and (family_id == 2 or r["chain_side"] == side)
            if kind == "unilateral":
                return r["part"] != 2 and r["chain_side"] == side
            if kind == "caudal":
                return owner == 5 and (strength > .8 or r["part"] != family_id)
            if kind == "cranial":
                return owner is not None and owner <= (2 if strength > .85 else 1)
            if kind == "internal_level":
                return owner == level
            return owner == level and r["part"] == family_id
        dropped = [r["id"] for r in rows if removed(r)]
        rows[:] = [r for r in rows if r["id"] not in dropped]
        for cid in dropped:
            counts.pop(str(cid), None)
            owners.pop(str(cid), None)
        operations["drop"] = {"ids": dropped, "level": level, "family": family_id, "side": side}
    if kind in ("anchor", "caudal", "combined"):
        dx = float(rng.choice([-1, 1])*bounds["anchor"]*strength)
        anchor_move(shape["anchor"], dx)
        weakened = kind == "anchor" and strength > .95
        if weakened:
            shape["anchor"]["valid"] = False
        operations["anchor_error"] = {"mm": dx, "invalidated": weakened}
    usable = [r for r in rows if str(r["id"]) in owners]
    if kind in ("adjacent", "side", "family_error", "duplicate", "lookalike", "combined") and usable:
        row = usable[int(rng.integers(len(usable)))]
        cid = row["id"]
        if kind in ("adjacent", "combined"):
            owner = owners[str(cid)]
            direction = -1 if owner == 5 else 1 if owner == 1 else int(rng.choice([-1, 1]))
            dx = float(-direction*(bounds["spacing"][0]*.18+bounds["offset"])*strength)
            scale = [1+.34*strength, 1., 1.]
            move(row, [dx, 0., 0.], scale)
            operations["adjacent"] = {"cluster": cid, "direction": direction, "mm": dx, "scale": scale}
        elif kind == "side":
            dy = float(-(row["side_offset_mm"] or 0.)*(.65+.55*strength))
            move(row, [0., dy, 0.], np.ones(3))
            operations["side"] = {"cluster": cid, "mm": dy}
        elif kind == "family_error":
            old = row["part"]
            row["part"] = (old+int(rng.integers(1, 3))) % 3
            row["weight"] *= .85
            operations["family_error"] = {"cluster": cid, "from": old, "to": row["part"], "weight_scale": .85}
        else:
            other = deepcopy(row)
            other["id"] = max(original)+1
            original[other["id"]] = cid
            direction = int(rng.choice([-1, 1]))
            if kind == "lookalike":
                edge_row = (max if direction > 0 else min)(rows, key=lambda r:r["median"][0])
                dx = float(edge_row["median"][0]-row["median"][0]+direction*bounds["spacing"][0]*.70)
            else:
                dx = float(direction*strength*bounds["offset"])
            move(other, [dx, 0., 0.], [.52, .72, .76])
            other["weight"] *= .63
            other["point_count"] = max(1, int(.29*row["point_count"]))
            other["vertices"] = row["vertices"][:max(1, len(row["vertices"])//3)]
            if kind == "duplicate":
                row["point_count"] -= min(row["point_count"]-1, other["point_count"])
                row["vertices"] = row["vertices"][len(other["vertices"]):] or row["vertices"]
                histogram = counts.get(str(cid), [0]*6)
                fragment = [n//3 for n in histogram]
                counts[str(cid)] = [a-b for a,b in zip(histogram,fragment,strict=True)]
                counts[str(other["id"])] = fragment
                owners[str(other["id"])] = owners[str(cid)]
            rows.append(other)
            operations[kind] = {"cluster": cid, "descendant": other["id"], "mm": dx,
                                "scale": [.52, .72, .76], "weight_scale": .63, "qualified": kind=="duplicate"}
    kept = sum(sum(hist) for hist in counts.values())
    original_kept = sum(sum(hist) for hist in ref["counts"][arm].values())
    denominator = ref["qualified_targets"]-(original_kept-kept)
    medians = [np.median(list(centers[str(l)].values())) for l in sorted(qualified_centers, reverse=True)]
    plausible = bool(all(7 < b-a < 75 for a,b in zip(medians,medians[1:]))) if kind=="geometry" else True
    observed = {str(r["id"]):original[r["id"]] for r in rows}
    manifest = {"parent": sid, "arm": arm, "split": split, "role": role, "index": index,
                "seed": seed_value, "kind": kind, "severity": strength, "operations": operations,
                "lineage": observed, "owners": owners, "retained_target": denominator,
                "qualified_cluster_support": kept, "plausible_anatomy": plausible, "observations": len(rows)}
    return shape, {**ref, "centers": centers, "reference_edge": qualified_edge, "qualified_targets": denominator,
                   "counts": {arm: counts}, "owners": {arm: owners}}, manifest
