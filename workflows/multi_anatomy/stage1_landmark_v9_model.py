"""Learn anonymous anatomical-part embeddings on qualified measured points."""

import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial import cKDTree
import torch
from torch import nn
from torch.nn import functional as F

from .stage1_landmark_v5_evaluate import clusters


class PartEmbedding(nn.Module):
    def __init__(self, dimensions=8):
        super().__init__()
        self.head = nn.Sequential(nn.Linear(63, 64), nn.LayerNorm(64), nn.GELU(),
                                  nn.Linear(64, 64), nn.GELU(), nn.Linear(64, dimensions))
        nn.init.normal_(self.head[-1].weight, std=0.005)
        nn.init.zeros_(self.head[-1].bias)
        self.dimensions = dimensions

    def forward(self, xyz, frozen_features, probability):
        local = F.layer_norm(frozen_features, (frozen_features.shape[-1],))
        residual = self.head(torch.cat((xyz, local, probability), dim=1))
        return residual + F.pad(xyz, (0, self.dimensions - 3))


def supervision(xyz, instance, semantic, near_mm, seed):
    """Use every qualified point and sample hard relationships by identity."""
    rng = np.random.default_rng(seed)
    rows = []
    for part in range(3):
        ids = np.flatnonzero((semantic == part) & (instance >= 0))
        owners, first, local_ids = np.unique(instance[ids], return_index=True, return_inverse=True)
        canonical = np.argsort(np.argsort(first))
        local_ids = canonical[local_ids]
        by_owner = [ids[local_ids == k] for k in range(len(owners))]
        positives, negatives = [], []
        for j, points in enumerate(by_owner):
            pieces = clusters(xyz, points, 4., 1)
            if len(pieces) > 1:
                anchor = max(pieces, key=len)
                for fragment in pieces:
                    if fragment is not anchor:
                        positives.extend(zip(rng.choice(anchor, 8), rng.choice(fragment, 8)))
            for other in by_owner[j + 1:]:
                gap, nearest = cKDTree(xyz[other]).query(xyz[points])
                close = np.flatnonzero(gap <= near_mm)
                keep = rng.choice(close, min(len(close), 12), replace=False)
                negatives.extend(zip(points[keep], other[nearest[keep]]))
        rows.append((ids, local_ids, len(owners),
                     np.asarray(positives, dtype=np.int64).reshape(-1, 2),
                     np.asarray(negatives, dtype=np.int64).reshape(-1, 2)))
    return [row for row in rows if len(row[0])]


def instance_loss(embedding, rows, cfg, keep=None):
    terms = []
    zero = embedding.sum() * 0
    for points, groups, n_instances, positive, negative in rows:
        weights = torch.ones_like(groups, dtype=embedding.dtype) if keep is None else keep[points].to(embedding.dtype)
        values = embedding[points]
        counts = zero.new_zeros(n_instances).scatter_add(0, groups, weights)
        sums = zero.new_zeros((n_instances, embedding.shape[-1]))
        sums.index_add_(0, groups, values * weights[:, None])
        means = sums / counts.clamp_min(1)[:, None]
        valid = counts > 0
        point_distance = (values - means[groups]).norm(dim=1)
        deviation = F.relu(point_distance - cfg["pull_margin"]).square() * weights
        pulls = zero.new_zeros(n_instances).scatter_add(0, groups, deviation)
        pull = (pulls[valid] / counts[valid]).mean() if valid.any() else zero
        push = F.relu(cfg["push_distance"] - torch.pdist(means[valid])).square().mean() if valid.sum() > 1 else zero
        reg = means[valid].norm(dim=1).mean() if valid.any() else zero
        hard = []
        for is_positive, pairs in ((True, positive), (False, negative)):
            if keep is not None:
                pairs = pairs[keep[pairs].all(dim=1)]
            if len(pairs):
                distance = (embedding[pairs[:, 0]] - embedding[pairs[:, 1]]).norm(dim=1)
                margin = (distance - 2 * cfg["pull_margin"]) if is_positive else (0.9 - distance)
                hard.append(F.relu(margin).square().mean())
        hard_loss = torch.stack(hard).mean() if hard else zero
        terms.append(torch.stack((pull, push, reg, hard_loss)))
    values = torch.stack(terms).mean(dim=0) if terms else zero.repeat(4)
    pull, push, reg, hard = values.unbind()
    return pull + push + cfg["regularization_weight"] * reg + cfg["hard_pair_weight"] * hard, values


def decode(embedding, probability, cfg, distances):
    """Cut complete-link trees separately by predicted part."""
    semantics = probability.argmax(axis=1)
    supported = probability.max(axis=1) >= cfg["semantic_min_probability"]
    membership = {d: np.full(len(embedding), -1, np.int32) for d in distances}
    next_id = dict.fromkeys(distances, 0)
    for part in range(3):
        ids = np.flatnonzero(supported & (semantics == part))
        if len(ids) < cfg["minimum_measured_cluster"]:
            continue
        hierarchy = linkage(embedding[ids].astype(np.float64), method="complete")
        for d in distances:
            labels = fcluster(hierarchy, d, criterion="distance")
            counts = np.bincount(labels)
            accepted = np.flatnonzero(counts >= cfg["minimum_measured_cluster"])
            index = np.full(len(counts), -1, np.int32)
            index[accepted] = np.arange(next_id[d], next_id[d] + len(accepted))
            membership[d][ids] = index[labels]
            next_id[d] += len(accepted)
    return membership


def labeled_groups(membership, semantic):
    groups = []
    assigned = np.flatnonzero(membership >= 0)
    order = assigned[np.argsort(membership[assigned], kind="stable")]
    for points in np.split(order, np.flatnonzero(np.diff(membership[order])) + 1):
        if len(points):
            part = int(semantic[points[0]])
            if np.any(semantic[points] != part):
                raise ValueError("Instance crosses predicted semantic classes")
            groups.append({"vertices": points, "part": part, "side": -1})
    return groups
