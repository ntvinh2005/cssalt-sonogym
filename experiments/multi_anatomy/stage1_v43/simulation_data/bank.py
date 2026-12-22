"""Role-gated access to calibrated simulator frames and separate cortical targets."""

from functools import lru_cache
from pathlib import Path

import numpy as np

from experiments.multi_anatomy.stage1_v39.structure.archives import sealed, verified
from experiments.multi_anatomy.stage1_v42.lineage.semantic import roles


DATASET = "stage1-model-a-v3-20261211"
DATASET_SHA256 = "e3b6b46fbdd2b3226ea500fcf1e4e9cd23592a27fc52a79785ca68029022317a"
FOLD_SHA256 = "4d34fa9a49ae616127bdcbf94e71068c2a38fe6bf0a28809fa42e90ecb6f8b1f"
SCRATCH_SHA256 = "1494891bb7258afddb5d641c7c4462ed1cbd845d1c155faca6212e048b6b0b92"
POSE_FIELDS = ("frame", "lane", "origin", "basis")


class Bank:
    def __init__(self, historical, folds, artifacts):
        self.historical = Path(historical)
        if not (self.historical / DATASET).exists():
            self.historical /= "artifacts"
        self.data = self.historical / DATASET
        self.artifacts = Path(artifacts)
        self.folds_path = Path(folds)
        verified(self.folds_path, FOLD_SHA256)
        self.folds = {item["fold"]: item for item in roles(self.folds_path)}
        verified(self.data / "dataset.json", DATASET_SHA256)
        self.cases = sealed(self.data / "dataset.json")["cases"]
        if set(self.cases) != set().union(*(set(item["test"]) for item in self.folds.values())):
            raise ValueError("Tracked observations and fixed fold universe differ")

    def roster(self, fold, role="fit"):
        return tuple(sorted(self.folds[int(fold)][role]))

    def _folder(self, case):
        if case not in self.cases:
            raise ValueError("Case outside the eligible development dataset")
        return self.data / "supervision" / case

    @lru_cache(maxsize=64)
    def public(self, case):
        """Load exposures and poses without reading sealed supervised arrays."""
        folder = self._folder(case)
        files = self.cases[case]["files"]
        for name in ("rays.npz", "images.npy"):
            verified(folder / name, files[name])
        images = np.load(folder / "images.npy", mmap_mode="r", allow_pickle=False)
        with np.load(folder / "rays.npz", allow_pickle=False) as data:
            pose = {key: data[key] for key in POSE_FIELDS}
        n = len(images)
        if images.shape != (n, 1, 200, 150) or pose["origin"].shape != (n, 3) or pose["basis"].shape != (n, 3, 3):
            raise ValueError("Unexpected calibrated scan raster or pose shape")
        if pose["frame"].shape != (n,) or pose["lane"].shape != (n,) or np.any(np.diff(pose["frame"]) <= 0):
            raise ValueError("Tracking frame correspondence is not one to one and ordered")
        if not np.isfinite(pose["origin"]).all() or not np.isfinite(pose["basis"]).all():
            raise ValueError("Nonfinite tracked calibration")
        np.testing.assert_allclose(pose["basis"].transpose(0, 2, 1) @ pose["basis"],
                                   np.broadcast_to(np.eye(3), (n, 3, 3)), atol=2e-5)
        return images, pose

    def frame_count(self, case):
        return len(self.public(case)[0])

    def actor(self, case, index):
        images, pose = self.public(case)
        return {"image": np.array(images[index], dtype=np.float32),
                **{name: value[index] for name, value in pose.items()}}

    @lru_cache(maxsize=48)
    def _labels(self, case):
        from experiments.multi_anatomy.stage1_v39.structure.archives import arrays

        folder = self.artifacts / "labels"
        path = folder / f"{case}.npz"
        card = sealed(folder / f"{case}.json")
        if card["sources"] != self.cases[case]["files"]:
            raise ValueError("Simulation labels were made for different input data")
        verified(path, card["labels_sha256"])
        label = arrays(path)
        images, pose = self.public(case)
        np.testing.assert_array_equal(label["frame"], pose["frame"])
        if any(label[name].shape != (len(images), 150) for name in ("target", "part", "owner")):
            raise ValueError("Column target shape differs from the raster")
        return {name: label[name] for name in ("target", "part", "owner")}

    def window(self, fold, case, index, role="fit"):
        if role not in ("fit", "validation") or case not in self.roster(fold, role):
            raise ValueError("Unavailable supervised role in this fold")
        return {**self.actor(case, index),
                **{name: value[index] for name, value in self._labels(case).items()}}

    def context_indices(self, case, center, local=12, overview=4):
        """Choose nearby cross-pass observations and a deterministic sweep overview."""
        _, pose = self.public(case)
        lanes = pose["lane"]
        if len(lanes) < local + overview or not 0 <= center < len(lanes):
            raise ValueError("Sweep cannot supply the requested tracked window")
        focus = pose["origin"] + 50. * pose["basis"][..., 2]
        order = np.argsort(np.linalg.norm(focus - focus[center], axis=1), kind="stable")
        same = order[lanes[order] == lanes[center]][:local // 2]
        alternate = order[lanes[order] != lanes[center]][:local - len(same)]
        nearby = np.concatenate((same, alternate))
        if len(nearby) < local:
            nearby = np.concatenate((nearby, order[~np.isin(order, nearby)][:local - len(nearby)]))
        if not overview:
            return np.sort(nearby)
        elsewhere = np.flatnonzero(~np.isin(np.arange(len(lanes)), nearby))
        distributed = elsewhere[np.linspace(0, len(elsewhere) - 1, overview, dtype=int)]
        return np.sort(np.concatenate((nearby, distributed)))
