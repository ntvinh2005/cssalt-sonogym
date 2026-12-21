"""Keep registered actor observations separate from native evaluator targets."""

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset
from torch.nn import functional as F

from experiments.multi_anatomy.stage1_v39.structure.archives import (
    digest,
    sealed,
    verified_arrays,
)
from workflows.multi_anatomy.stage1_landmark_v131_run import qualified_anchor, ORIGINAL
from workflows.multi_anatomy.stage1_landmark_v29_geometry import AXIS
from run_stage1_confirmation import read_json

MASKED = np.float32(-1.0)
HEADS = ("extent", "edge", "adjacent", "transition")
SIGMA_MM = (3.0, 4.0, 3.0)


def read_observation(cache, case):
    with np.load(cache / "actor" / f"{case}.npz", allow_pickle=False) as a:
        names = ("coronal", "sagittal", "lower", "spacing", "longitudinal_observed", "xyz", "part", "side", "levels")
        out = {key: np.asarray(a[key]) for key in names}
    extent = out["coronal"].shape[1]
    assert extent == out["sagittal"].shape[1] == out["longitudinal_observed"].size
    assert float(out["spacing"]) > 0
    assert np.isfinite(out["xyz"]).all()
    return out


def axis(out):
    return float(out["lower"][0]) + np.arange(len(out["longitudinal_observed"])) * float(out["spacing"])


def make_targets(out, reference, original):
    """The native measured vertices define qualified targets. Unobserved bins are masked."""
    xyz = out["xyz"]
    native_part = reference["E0_reference_part"]
    native_level = reference["E0_reference_level"]
    assert len(xyz) == len(native_part) == len(native_level)
    sacrum = native_part == 3
    lumber = np.isin(native_part, (0, 1, 2)) & (native_level >= 1) & (native_level <= 5)
    anchor = qualified_anchor(xyz * AXIS, {"sacrum": sacrum}, original)
    x = axis(out)
    valid = np.asarray(out["longitudinal_observed"], dtype=bool).ravel()
    target = np.full((len(HEADS), len(x)), MASKED, dtype=np.float32)
    index = np.rint((xyz[:, 0] - x[0]) / float(out["spacing"])).astype(int)
    inside = (index >= 0) & (index < len(x))
    foreground = np.bincount(index[sacrum & inside], minlength=len(x))
    other = np.bincount(index[lumber & inside], minlength=len(x))
    qualified = valid & ((foreground + other) >= 3)
    target[0, qualified] = foreground[qualified] / (foreground + other)[qualified]
    landmarks = np.full(3, np.nan)
    if anchor["valid"]:
        edge = float(anchor["s"] * AXIS[0])
        if np.any(valid & (np.abs(x - edge) <= 3.0)):
            landmarks[0] = edge
        adjacent = xyz[lumber & (native_level == 5), 0]
        if len(adjacent) >= 12 and np.isfinite(landmarks[0]):
            neighbor = float(np.median(adjacent))
            separation = (neighbor - edge) * AXIS[0]
            if 3.0 <= separation <= 65.0 and np.any(valid & (np.abs(x - neighbor) <= 3.0)):
                landmarks[1] = neighbor
                middle = (edge + neighbor) / 2
                if np.any(valid & (np.abs(x - middle) <= 3.0)):
                    landmarks[2] = middle
    for i, (event, sigma) in enumerate(zip(landmarks, SIGMA_MM, strict=True), 1):
        if np.isfinite(event):
            target[i, valid] = np.exp(-0.5 * ((x[valid] - event) / sigma) ** 2)
    return target, landmarks


def prepare(cache, references, destination):
    destination.mkdir(parents=True, exist_ok=True)
    original = read_json(ORIGINAL)
    rows = {}
    for path in sorted((cache / "actor").glob("s*.npz")):
        case = path.stem
        source = references / f"{case}.npz"
        observations = read_observation(cache, case)
        data, card = verified_arrays(source, "reference_sha256")
        np.testing.assert_array_equal(data["E0_vertex_index"], np.arange(len(observations["xyz"])))
        target, landmarks = make_targets(observations, data, original)
        path_out = destination / path.name
        np.savez_compressed(path_out, target=target, landmarks=landmarks)
        rows[case] = dict(actor_sha256=digest(path), reference_sha256=card["reference_sha256"],
                          supervision_sha256=digest(path_out), edge_qualified=bool(np.isfinite(landmarks[0])),
                          adjacent_qualified=bool(np.isfinite(landmarks[1])),
                          transition_qualified=bool(np.isfinite(landmarks[2])))
    if not rows:
        raise ValueError("Registered cache was empty")
    return rows


def projection(a):
    value = torch.as_tensor(a, dtype=torch.float32)
    return F.interpolate(value[None], (value.shape[-2], 48), mode="bilinear", align_corners=False)[0]


class Observations(Dataset):
    def __init__(self, cache, cases, target_dir=None, augment=False):
        self.items = []
        for name in cases:
            obs = read_observation(cache, name)
            views = (projection(obs["coronal"]), projection(obs["sagittal"]))
            support = torch.as_tensor(obs["longitudinal_observed"], dtype=torch.bool).flatten()
            coordinates = axis(obs)
            if target_dir is None:
                record = (name, views, support, coordinates, None, None)
            else:
                with np.load(Path(target_dir) / f"{name}.npz", allow_pickle=False) as t:
                    record = (name, views, support, coordinates, torch.as_tensor(t["target"]), t["landmarks"].copy())
            self.items.append(record)
        self.augment = augment

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        name, views, support, x, label, centers = self.items[i]
        if self.augment:
            views = tuple(a * (0.9 + 0.2 * torch.rand(())) for a in views)
        return name, views, support, x, label, centers


def collate(records):
    ids, views, valid, x, labels, landmarks = zip(*records, strict=True)
    n = max(len(v) for v in valid)
    images = tuple(torch.stack([F.pad(view[i], (0, 0, 0, n - view[i].shape[-2])) for view in views])
                   for i in range(2))
    support = torch.stack([F.pad(v, (0, n - len(v))) for v in valid])
    if labels[0] is not None:
        labels = torch.stack([F.pad(v, (0, n - v.shape[-1]), value=float(MASKED)) for v in labels])
    else:
        labels = None
    return ids, images, support, x, labels, landmarks
