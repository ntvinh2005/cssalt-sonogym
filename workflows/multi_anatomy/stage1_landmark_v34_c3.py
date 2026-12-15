"""Matched image, pose, and image–pose anatomical event classifiers."""

import numpy as np
import torch
from torch import nn


def spatial_context(position, rotations, valid, k=4, radius_mm=24):
    """Select neighbors by physical position and express SE(3) in the query frame."""
    positions = np.asarray(position)
    rotations = np.asarray(rotations)
    valid = np.asarray(valid, dtype=bool)
    indices = np.repeat(np.arange(len(valid))[:, None], k, axis=1)
    relative = np.zeros((len(valid), k, 12), dtype=np.float32)
    mask = np.zeros(indices.shape, dtype=bool)
    for i in np.flatnonzero(valid):
        delta = positions - positions[i]
        distance = np.linalg.norm(delta, axis=1)
        near = np.flatnonzero(valid & (distance <= radius_mm) & (np.arange(len(valid)) != i))
        near = near[np.lexsort((near, distance[near]))][:k]
        size = len(near)
        indices[i, :size] = near
        relative[i, :size, :3] = (delta[near] @ rotations[i]) / radius_mm
        relative[i, :size, 3:] = (rotations[i].T @ rotations[near]).reshape(size, 9)
        mask[i, :size] = True
    return indices, relative, mask


def image_input(images):
    arr = np.asarray(images, dtype=np.float32)
    low, high = np.quantile(arr.reshape(len(arr), -1), [.05, .95], axis=1).astype(np.float32)
    return np.clip((arr-low[:, None, None])/(high-low).clip(1e-6)[:, None, None], 0., 1.)


class C3(nn.Module):
    def __init__(self, arm):
        super().__init__()
        if arm not in ("C3-SLIDE", "C3-Pose", "C3-Spatial"):
            raise ValueError(arm)
        self.arm = arm
        if arm != "C3-Pose":
            self.encoder = nn.Sequential(
                nn.Conv2d(1, 16, 5, stride=2, padding=2), nn.GroupNorm(4, 16), nn.SiLU(),
                nn.Conv2d(16, 24, 3, stride=2, padding=1), nn.GroupNorm(4, 24), nn.SiLU(),
                nn.Conv2d(24, 32, 3, stride=2, padding=1), nn.GroupNorm(4, 32), nn.SiLU(),
                nn.AdaptiveAvgPool2d((3, 3)), nn.Flatten(), nn.Linear(288, 32), nn.SiLU())
        if arm != "C3-SLIDE":
            hidden = 12 if arm == "C3-Pose" else 44
            self.relative = nn.Sequential(nn.Linear(hidden, 32), nn.SiLU(), nn.Linear(32, 32), nn.SiLU())
            self.weight = nn.Linear(32, 1)
        self.head = nn.Linear(64 if arm == "C3-Spatial" else 32, 3)

    def forward(self, images, relative, mask):
        if self.arm == "C3-SLIDE":
            return self.head(self.encoder(images[:, 0]))
        if self.arm == "C3-Spatial":
            batch, channels = images.shape[:2]
            encoded = self.encoder(images.flatten(0, 1)).reshape(batch, channels, -1)
            relative = torch.cat((encoded[:, 1:], relative), dim=-1)
        features = self.relative(relative)
        logits = self.weight(features).squeeze(-1).masked_fill(~mask, -1e5)
        weights = torch.softmax(logits, dim=1) * mask
        context = torch.sum(features * weights[..., None], dim=1)
        representation = torch.cat((encoded[:, 0], context), 1) if self.arm == "C3-Spatial" else context
        return self.head(representation)
