"""Coronal heatmap encoder and two genuine stacked transverse hourglasses."""
import torch
from torch import nn
from torch.nn import functional as F


class Block(nn.Sequential):
    def __init__(self, inside, outside):
        super().__init__(nn.Conv2d(inside, outside, 3, padding=1, bias=False),
                         nn.GroupNorm(4, outside), nn.SiLU(),
                         nn.Conv2d(outside, outside, 3, padding=1, bias=False),
                         nn.GroupNorm(4, outside), nn.SiLU())


class Hourglass(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.fine = Block(channels, channels)
        self.mid = Block(channels, channels)
        self.bottom = Block(channels, channels)
        self.up_mid = Block(channels * 2, channels)
        self.up_fine = Block(channels * 2, channels)

    @staticmethod
    def up(value, skip):
        return torch.cat((F.interpolate(value, skip.shape[-2:], mode="bilinear", align_corners=False), skip), dim=1)

    def forward(self, value):
        top = self.fine(value)
        mid = self.mid(F.max_pool2d(top, 2))
        bottom = self.bottom(F.max_pool2d(mid, 2))
        return self.up_fine(self.up(self.up_mid(self.up(bottom, mid)), top))


class CoronalHeatmap(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.stem = Block(channels, 12)
        self.encoder = Hourglass(12)
        self.head = nn.Conv2d(12, 1, 1)

    def forward(self, inputs):
        size = inputs.shape[-2:]
        resized = F.avg_pool2d(inputs, 2)
        return F.interpolate(self.head(self.encoder(self.stem(resized))), size, mode="bilinear", align_corners=False)


class StackedTransverse(nn.Module):
    def __init__(self, channels, roles):
        super().__init__()
        self.stem = Block(channels, 12)
        self.first = Hourglass(12)
        self.first_head = nn.Conv2d(12, roles, 1)
        self.bridge = nn.Conv2d(12 + roles, 12, 1)
        self.second = Hourglass(12)
        self.second_head = nn.Conv2d(12, roles, 1)

    def forward(self, inputs):
        size = inputs.shape[-2:]
        stem = self.stem(F.avg_pool2d(inputs, 2))
        first = self.first(stem)
        logits = self.first_head(first)
        second = self.second(stem + self.bridge(torch.cat((first, logits), dim=1)))
        return tuple(F.interpolate(value, size, mode="bilinear", align_corners=False)
                     for value in (logits, self.second_head(second)))


def heatmap_loss(logit, target, known):
    target = target.float()
    weight = (1 + 16 * target) * known
    loss = F.binary_cross_entropy_with_logits(logit.float(), target, reduction="none")
    return (loss * weight).sum() / weight.sum().clamp_min(1)
