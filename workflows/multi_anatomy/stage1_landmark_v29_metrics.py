"""Fixed-domain joint identity scoring and evaluator-only ceilings."""

from collections import Counter

import numpy as np


def fields(part, level, side):
    return np.column_stack((part, level, np.where(part == 2, 2, side)))


def compare_fixed(index, prediction, archive):
    seen = index >= 0
    truth = np.column_stack([archive[k] for k in ("part", "owner", "side")])
    guessed = prediction[np.maximum(index, 0)]
    correct = (guessed == truth) & seen[:, None]
    lumbar = truth[:, 0] < 3
    joint = correct.all(axis=1) | (correct[:, 0] & ~lumbar)
    return seen, truth, guessed, correct, lumbar, joint


def partition_ceiling(group, index, truth, eligible):
    """One complete joint identity per nonnegative measured unit."""
    selected = eligible & (index >= 0)
    units = group[index[selected]]
    valid = units >= 0
    identity = truth[selected][valid]
    unit = units[valid]
    if not len(unit):
        return 0
    coding = (identity[:, 0]*6 + identity[:, 1])*3 + identity[:, 2]
    hist = np.zeros((int(unit.max())+1, 72), int)
    np.add.at(hist, (unit, coding), 1)
    return int(hist.max(axis=1).sum())


def diagnostics(index, prediction, member, archive):
    seen, truth, guessed, correct, lumbar, joint = compare_fixed(index, prediction, archive)
    part, level, side = (correct[:, i] for i in range(3))
    matched = seen & lumbar
    member_at = member[np.maximum(index, 0)]
    mask = matched & ~side
    mixed = set()
    for m in np.unique(member_at[matched & (member_at >= 0)]):
        sides = truth[matched & (member_at == m) & (truth[:, 0] < 2), 2]
        if {0,1} <= set(sides):
            mixed.add(int(m))
    lateral = np.isin(guessed[:, 2], (0,1)) & np.isin(truth[:, 2], (0,1))
    unresolved = guessed[:, 2] < 0
    side_details = {
        "reversed_with_cluster":int((mask & lateral & (member_at >= 0)).sum()),
        "reversed_without_cluster":int((mask & lateral & (member_at < 0)).sum()),
        "unresolved_with_cluster":int((mask & unresolved & (member_at >= 0)).sum()),
        "unresolved_without_cluster":int((mask & unresolved & (member_at < 0)).sum()),
        "midline_lateral_disagreement":int((mask & ~lateral & ~unresolved).sum()),
        "wrong_side_in_reference_mixed_cluster":int((mask & np.isin(member_at, list(mixed))).sum()),
        "mixed_clusters":len(mixed),
        "no_correspondence":int((lumbar & ~seen).sum()),
    }
    signatures = Counter("".join("1" if t else "0" for t in row) for row in correct[matched])
    part_confusion = Counter(f"{i}:{j}" for i,j in zip(truth[seen,0],guessed[seen,0],strict=True))
    row = {"lumbar_den":int(lumbar.sum()), "full_den":len(lumbar), "matched":int(matched.sum()),
           "part":int((lumbar & part).sum()), "side":int((lumbar & side).sum()),
           "level":int((lumbar & level).sum()), "part_side":int((lumbar & part & side).sum()),
           "lumbar":int((lumbar & joint).sum()), "full":int(joint.sum()),
           "side_assigned":int((matched & ~unresolved).sum()),
           "clustered":int((matched & (member_at >= 0)).sum()),
           "perfect_part":int((matched & side & level).sum()),
           "perfect_side":int((matched & part & level).sum()),
           "perfect_level":int((matched & part & side).sum()),
           "perfect_part_side":int((matched & level).sum()),
           "perfect_part_level":int((matched & side).sum()),
           "perfect_side_level":int((matched & part).sum()),
           "partition_oracle":partition_ceiling(member, index, truth, lumbar),
           "intersections":dict(signatures), "confusion":dict(part_confusion), "side_errors":side_details}
    assert sum(signatures.values()) == row["matched"]
    assert sum(list(side_details.values())[:5]) == row["matched"] - row["side"]
    return row, joint, seen


def preservation(new, old, shared, lumbar):
    out = {}
    for key, scope in (("full", shared), ("lumbar", shared & lumbar)):
        out[key] = {"gained":int((new & ~old & scope).sum()),
                    "damaged":int((old & ~new & scope).sum()),
                    "preserved":int((old & new & scope).sum())}
    return out
