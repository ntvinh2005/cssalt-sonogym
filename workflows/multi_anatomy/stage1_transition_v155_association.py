"""Associate local posterior margin pairs on a frozen anatomical candidate pool."""

from collections import defaultdict

import numpy as np

from .stage1_transition_v154_oracle import AXIS, associate, scorer


def bundle(pairs, provenance=()):
    pairs = np.asarray(pairs).reshape(-1, 2, 3)
    return {"pairs": pairs, "center": np.median(pairs.mean(axis=1), axis=0),
            "provenance": list(provenance)}


def local_bands(groups, width):
    bands = defaultdict(list)
    for i, group in enumerate(groups):
        bands[int(np.floor(group["center"][1]/width + .5))].append(i)
    return [sorted(members, key=lambda i: tuple(groups[i]["center"]))
            for _, members in sorted(bands.items())]


def many_to_one(matrix, bands, size):
    """Allow locally ordered observations to repeat a slot or abstain."""
    assignments = [None]*size
    for members in bands:
        states = {-1: (0., ())}
        for i in members:
            following = {}
            for earlier, (total, path) in states.items():
                options = [(earlier, -1, 0.)]
                options.extend((gap, gap, matrix[gap][i]) for gap in range(max(0, earlier),len(matrix))
                               if matrix[gap][i] > 0.)
                for gap, chosen, gain in options:
                    candidate = (total + gain, (*path, chosen))
                    incumbent = following.get(gap)
                    if incumbent is None or candidate[0] > incumbent[0]:
                        following[gap] = candidate
            states = following
        _, path = max(states.values(), key=lambda value: value[0])
        for i, gap in zip(members,path,strict=True):
            if gap >= 0:
                assignments[i] = gap
    return assignments


def canonical(groups, scale):
    if not groups:
        return []
    pairs = np.unique(np.concatenate([g["pairs"] for g in groups]), axis=0)
    rows = [{"type": "lumbar", "pair_mm": p*AXIS, "frame_lane_station": None} for p in pairs]
    return associate(rows, "lumbar", scale)


def prepared_score(n, groups, profiles, scale, plan, bounded=False, radius=None):
    radius = plan["radius_mm"] if radius is None else radius
    if bounded:
        groups = canonical(groups, scale)
    bands = local_bands(groups, scale[1]*plan["lateral_band_scale_fraction"])
    compatibility = scorer(n, groups, profiles, 1., radius, matrix_only=True)

    def score(slots, details=False):
        matrix = compatibility(slots)
        assigned = many_to_one(matrix, bands, len(groups))
        matched = sum(gap is not None for gap in assigned)
        value = 0.
        if matched:
            if bounded:
                peaks = {}
                for band, indices in enumerate(bands):
                    for i in indices:
                        gap = assigned[i]
                        if gap is not None:
                            key = (band, gap)
                            peaks[key] = max(peaks.get(key, 0.), matrix[gap][i])
                value = sum(peaks.values())/(len(bands)*4) * matched/len(groups)
            else:
                value = sum(matrix[gap][i] for i, gap in enumerate(assigned)
                            if gap is not None)/len(groups)
        if details:
            return {"score": value, "matrix": matrix, "assigned": assigned,
                    "unmatched": len(groups)-matched, "bands": bands}
        return value

    return score


def stress(groups, scale, plan):
    if not groups:
        return {k: [] for k in ("duplicate", "split", "merge", "remove", "longitudinal", "lateral", "spurious")}
    biggest = max(range(len(groups)), key=lambda i: len(groups[i]["pairs"]))
    first = groups[biggest]["pairs"]
    ordered = lambda rows: sorted(rows, key=lambda row: tuple(row["center"]))
    split = ordered([g for i,g in enumerate(groups) if i != biggest] +
                    [bundle(part) for part in np.array_split(first, 2) if len(part)])
    merge = groups
    choices = []
    for i, left in enumerate(groups):
        for j, right in enumerate(groups[i+1:], i+1):
            pairs = np.concatenate([left["pairs"],right["pairs"]])
            # A merge may bridge two slices across one additional lateral span.
            distance = float((np.ptp(pairs,axis=0)/(scale*[1,2,1])).max())
            if distance <= 1.:
                choices.append((distance,i,j,pairs))
    if choices:
        _,i,j,pairs = min(choices,key=lambda row:row[:3])
        merge = ordered([g for k,g in enumerate(groups) if k not in (i,j)] + [bundle(pairs)])
    # Assign duplicate pairs to duplicate bundles so T0 and T2 see the repeated support.
    return {
        "duplicate": ordered([*groups,*groups]),
        "split": split,
        "merge": merge,
        "remove": [bundle(g["pairs"][::2]) for g in groups],
        "longitudinal": [bundle(g["pairs"]+[plan["longitudinal_displacement_mm"],0,0]) for g in groups],
        "lateral": [bundle(g["pairs"]+[0,plan["lateral_displacement_mm"],0]) for g in groups],
        "spurious": ordered([*groups,bundle(first+[plan["spurious_displacement_mm"],0,0])]),
    }


def merge_touching(groups, scale):
    """Join two existing bundles only when two local margin pairs are neighbors."""
    nearest = None
    for i,left in enumerate(groups):
        a = np.asarray(left["pairs"])
        for j in range(i+1,len(groups)):
            b = np.asarray(groups[j]["pairs"])
            gap = float(np.max(np.abs(a[:,None]-b)/scale,axis=(2,3)).min())
            if gap <= 1. and (nearest is None or gap < nearest[0]):
                nearest = (gap,i,j)
    if nearest is None:
        return groups
    _,i,j = nearest
    pooled = bundle(np.concatenate([groups[i]["pairs"],groups[j]["pairs"]]))
    return sorted([g for k,g in enumerate(groups) if k not in (i,j)] + [pooled],
                  key=lambda g:tuple(g["center"]))
