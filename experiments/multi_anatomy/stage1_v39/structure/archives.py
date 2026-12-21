"""Read and independently score the immutable, evaluator-only V34 domain."""

import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree


def digest(path):
    hash_ = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            hash_.update(block)
    return hash_.hexdigest()


def verified(path, expected):
    found = digest(path)
    if found != expected:
        raise ValueError(f"SHA-256 mismatch for {path}: {found} != {expected}")
    return found


def sealed(path):
    verified(path, path.with_suffix(".sha256").read_text().split()[0])
    return json.loads(path.read_text())


def arrays(path):
    with np.load(path, allow_pickle=False) as data:
        return dict(data)


def verified_arrays(path, key="sha256"):
    card = sealed(path.with_suffix(".json"))
    verified(path, card[key])
    return arrays(path), card


def index_for(xyz, reference):
    distances, nearest = cKDTree(xyz).query(reference["xyz"])
    return np.where(distances <= 2.0, nearest, -1)


def score(data, level, index, reference, side=None):
    """Historical full-domain joint mask and the three lumbar field masks."""
    if side is None:
        side = data["side"]
    nearest = np.maximum(index, 0)
    seen = index >= 0
    lumbar = reference["part"] < 3
    part = seen & (data["part"][nearest] == reference["part"])
    owner = seen & (level[nearest] == reference["owner"])
    laterality = seen & (np.where(data["part"] == 2, 2, side)[nearest] == reference["side"])
    correct = part & ((owner & laterality) | ~lumbar)
    return seen, (part, owner, laterality), correct


def preservation(correct, seen, old_correct, old_seen, lumbar, anchor_ok):
    """Use the same shared- and off-support counts as the V32 MILP."""
    result = {
        "old_lumbar": int((old_correct & lumbar).sum()),
        "old_full": int(old_correct.sum()),
        "anchor_ok": bool(anchor_ok),
    }
    for name, scope in (("full", np.ones_like(lumbar)), ("lumbar", lumbar)):
        shared = scope & seen & old_seen
        result[name] = {
            "prior_shared": int((old_correct & shared).sum()),
            "lost_shared": int((old_correct & shared & ~correct).sum()),
            "lost_off_support": int((old_correct & scope & ~seen).sum()),
            "old_supported": int((old_seen & scope).sum()),
            "new_supported": int((seen & scope).sum()),
            "new": int((correct & ~old_correct & scope).sum()),
            "lost": int((old_correct & ~correct & scope).sum()),
        }
    return result
