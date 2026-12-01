"""Direct image-only models and matched pose-based controls."""

import numpy as np
from scipy import ndimage
import torch
from torch import nn
from torch.nn import functional as F

from two_stage_navigation.sonoanatomy_segmentation import load_segmentation_checkpoint, normalized_ultrasound

SHAPE = (200, 150)
COORDINATE_SCALE = np.array([SHAPE[0] - 1, SHAPE[1] - 1])


class TargetUNet(nn.Module):
    def __init__(self, pretrained, multitask):
        super().__init__()
        self.backbone, bundle = load_segmentation_checkpoint(pretrained, expected_level="L5")
        width = bundle["base_channels"]
        self.semantic = self.backbone.output
        self.backbone.output = nn.Identity()
        self.target = nn.Conv2d(width, 1, 1)
        nn.init.constant_(self.target.bias, -3.)
        self.visibility = nn.Linear(2 * width, 3) if multitask else None
        if not multitask:
            self.semantic.requires_grad_(False)

    def forward(self, image):
        feature = self.backbone(image)
        target = self.target(feature)[:, 0]
        if self.visibility is None:
            return target, None, None
        summary = torch.cat((feature.mean((2, 3)), feature.amax((2, 3))), dim=1)
        return target, self.semantic(feature), self.visibility(summary)


class PoseBaseline(nn.Module):
    def __init__(self, center, scale):
        super().__init__()
        self.register_buffer("center", torch.as_tensor(center, dtype=torch.float32))
        self.register_buffer("scale", torch.as_tensor(scale, dtype=torch.float32))
        self.net = nn.Sequential(nn.Linear(12, 48), nn.SiLU(), nn.Linear(48, 48), nn.SiLU(), nn.Linear(48, 3))

    def forward(self, pose):
        return self.net((pose - self.center) / self.scale)


def normalize(images):
    return torch.cat([normalized_ultrasound(batch) for batch in torch.as_tensor(images).split(32)])[:, None]


def to_world(rc, grids):
    return (grids[:, 0] + rc[:, :1] * (grids[:, 2] - grids[:, 0])
            + rc[:, 1:] * (grids[:, 1] - grids[:, 0]))


def centers(heat):
    row = np.arange(heat.shape[1])[None, :, None]
    col = np.arange(heat.shape[2])[None, None, :]
    mass = np.maximum(heat.sum((1, 2)), 1e-9)
    return np.column_stack(((heat * row).sum((1, 2)) / mass, (heat * col).sum((1, 2)) / mass))


def fit_constant(train):
    positive = np.isin(train["kind"], [2, 3])
    xyz = to_world(centers(train["heat"])[positive], train["grid_frame"][positive])
    return np.median(xyz, axis=0)


def predict_constant(point, grids):
    delta = np.asarray(point) - grids[:, 0]
    width = (grids[:, 1] - grids[:, 0]) * 2
    depth = (grids[:, 2] - grids[:, 0]) * 2
    separation = np.abs(np.sum(delta * np.cross(width, depth), axis=1))
    rc = np.column_stack((np.sum(delta * depth, axis=1), np.sum(delta * width, axis=1))) * 2
    visible = ((rc >= 0) & (rc <= COORDINATE_SCALE)).all(axis=1)
    score = np.exp(-.5 * (separation / 2.)**2) * visible
    return parametric_regions(rc.clip(0, COORDINATE_SCALE), score)


def parametric_regions(rc, score):
    return {"rc": rc, "score": score, "extent_mm": np.full(len(rc), 2.0, np.float32)}


def regions(heatmaps):
    rc, score, extent = [], [], []
    for image in heatmaps:
        peak = np.unravel_index(np.argmax(image), image.shape)
        maximum = float(image[peak])
        components, _ = ndimage.label(image >= maximum * .60)
        points = np.argwhere(components == components[peak])
        weights = image[tuple(points.T)]
        rc.append(np.average(points, axis=0, weights=np.maximum(weights, 1e-8)))
        score.append(maximum)
        extent.append(.5 * np.linalg.norm(np.ptp(points, axis=0) + 1))
    return {"rc": np.asarray(rc), "score": np.asarray(score), "extent_mm": np.asarray(extent)}


def masked_target_loss(logits, heat, valid, count):
    logits = logits.float()
    heat = heat.float()
    pixel = F.binary_cross_entropy_with_logits(logits, heat, reduction="none")
    positive = (heat > 0) & valid
    background = (heat == 0) & valid
    pos = (pixel * positive).sum() / positive.sum().clamp(min=1)
    thin_background = torch.topk((pixel * background).flatten(1), count, dim=1).values
    hard = thin_background.sum() / (thin_background > 0).sum().clamp(min=1)
    full = (pixel * background).sum() / background.sum().clamp(min=1)
    return pos + .7 * hard + .3 * full


@torch.inference_mode()
def predict_image(model, images, device, batch_size):
    output, semantic, visibility = [], [], []
    for batch in images.split(batch_size):
        logits, seg, vis = model(batch.to(device, memory_format=torch.channels_last))
        output.append(logits.sigmoid().cpu().numpy())
        if seg is not None:
            semantic.append(seg.argmax(1).byte().cpu().numpy())
            visibility.append(vis.softmax(1).cpu().numpy())
    heatmaps = np.concatenate(output)
    result = {**regions(heatmaps), "heatmaps": heatmaps}
    if semantic:
        result.update(segmentation=np.concatenate(semantic), visibility=np.concatenate(visibility))
    return result
