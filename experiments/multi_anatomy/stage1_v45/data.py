"""Observation-only geometric features and separate qualified supervised targets."""

from .common import *
from scipy.spatial import cKDTree
from functools import lru_cache


def features(a):
    xyz = a["xyz"].astype(np.float32) * np.array([-1, 1, 1], np.float32)
    centered = xyz - np.median(xyz, axis=0)
    distance, near = cKDTree(xyz).query(xyz, k=min(16, len(xyz)))
    if near.ndim == 1:
        near = near[:, None]
        distance = distance[:, None]
    delta = xyz[near] - xyz[:, None]
    mean = delta.mean(1)
    spread = delta.std(1)
    conf = a["vertex_confidence"]
    views = a["vertex_lanes"]
    f = np.column_stack(
        [
            centered / 100,
            mean / 10,
            spread / 10,
            conf,
            np.log1p(views) / 5,
            np.log1p(a["vertex_observations"]) / 5,
            distance[:, -1] / 10,
            np.linalg.norm(mean, axis=1) / 10,
            np.ones(len(xyz)),
        ]
    )
    assert f.shape == (len(xyz), 15) and np.isfinite(f).all()
    return f.astype(np.float32)


def spatial_indices(xyz, n=8192):
    if len(xyz) <= n:
        return np.arange(len(xyz))
    # Lexicographically ordered spatial grid, stratified deterministic sampling.
    order = np.lexsort(np.floor(xyz / 2).T[::-1])
    return order[np.linspace(0, len(order) - 1, n).astype(int)]


@lru_cache(120)
def scene(f, c):
    card = read(ROOT / "data" / str(f) / (c + ".json"))
    verified(Path(card["observation"]), card["observation_sha256"])
    verified(Path(card["label"]), card["label_sha256"])
    a = arrays(Path(card["observation"]))
    lab = arrays(Path(card["label"]))
    np.testing.assert_array_equal(a["vertex"], lab["vertex"])
    lumbar = np.isin(lab["part"], [0, 1, 2])
    assert np.isin(lab["owner"][lumbar], [1, 2, 3, 4, 5]).all()
    assert (lab["owner"][lab["part"] == 3] == 0).all()
    assert c not in card["detector_fit"]
    dst = ROOT / "features" / str(f)
    dst.mkdir(parents=True, exist_ok=True)
    path = dst / (c + ".npy")
    if not path.exists():
        np.save(path, features(a))
    return a, lab, np.load(path), card


def number(a, part, group, prior, probability):
    local = a["xyz"] * np.array([-1, 1, 1])
    sac = np.flatnonzero((part == 3) & (probability[:, 3] >= 0.5))
    side = score.laterality(local, part, sac)
    levels = np.zeros(len(part), np.int8)
    if len(sac) < 20:
        return side, levels
    edge = float(np.quantile(local[sac, 0], 0.90))
    groups = []
    for k in np.unique(group[group >= 0]):
        idx = np.flatnonzero(group == k)
        if len(idx) >= 20:
            groups.append((float(np.median(local[idx, 0])), int(k)))
    used = set()
    for center, k in sorted(groups):
        offset = (center - edge - prior["first"]) / prior["spacing"]
        step = int(np.rint(offset))
        level = 5 - step
        if 0 <= step <= 4 and abs(offset - step) <= 0.35 and level not in used:
            levels[group == k] = level
            used.add(level)
    return side, levels


def spacing_prior(f):
    _, _, fold, _ = plan(f)
    spacing = []
    offset = []
    for c in fold["fit"]:
        a, lab, _, _ = scene(f, c)
        x = -a["xyz"][:, 0]
        valid = (lab["part"] >= 0) & (lab["part"] < 3)
        centers = {
            int(k): np.median(x[valid & (lab["owner"] == k)])
            for k in np.unique(lab["owner"][valid])
            if k > 0
        }
        for k in range(1, 5):
            if k in centers and k + 1 in centers:
                d = centers[k] - centers[k + 1]
                if 10 < d < 70:
                    spacing.append(d)
        sac = lab["part"] == 3
        if sac.sum() >= 20 and 5 in centers:
            offset.append(centers[5] - np.quantile(x[sac], 0.90))
    assert spacing and offset
    return dict(
        spacing=float(np.median(spacing)),
        first=float(np.median(offset)),
        fitting_count=len(fold["fit"]),
        offset_count=len(offset),
        spacing_count=len(spacing),
    )
