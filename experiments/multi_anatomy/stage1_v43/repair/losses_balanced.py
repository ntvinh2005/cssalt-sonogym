"""Add equally weighted conditional part supervision to the anchor repair."""

import torch
from torch.nn import functional as F

from .losses_anchor import simulation_losses as anchor_losses


def balanced_part_loss(output, target, part):
    """Average within each qualified class, then across the present classes."""
    depth_count = output["probability"].shape[1] - 1
    positive = (target >= 0) & (target < depth_count)
    known = (target >= 0) & (target <= depth_count)
    part = part[..., None].expand_as(output["row"])
    target_depth = target[..., None] * output["axial_spacing"] + output["axial_origin"]
    candidate_depth = output["row"] * output["axial_spacing"] + output["axial_origin"]
    distance = (candidate_depth - target_depth).abs()
    foreground = output["live"] & positive[..., None] & (distance <= 1.)
    qualified = output["live"] & known[..., None] & (~foreground | ((part >= 0) & (part < 4)))
    labels = torch.where(foreground, part, 4).clamp(0, 4).flatten().long()
    logits = output["part"].float().flatten(0, -2)
    error = F.cross_entropy(logits, labels, reduction="none")
    weights = qualified.flatten().to(error.dtype)
    counts = error.new_zeros(5).index_add(0, labels, weights)
    totals = error.new_zeros(5).index_add(0, labels, error * weights)
    return (totals / counts.clamp_min(1)).sum() / (counts > 0).sum().clamp_min(1)


def simulation_losses(output, target, part, owner):
    result = anchor_losses(output, target, part, owner)
    if output["context"]:
        result["part"] = balanced_part_loss(output, target, part)
    return result
