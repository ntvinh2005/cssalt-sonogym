"""Categorical surface detectors with a common depth-plus-NONE interface."""

import math

import torch
from torch import nn
import torch.nn.functional as F


def norm(channels):
    return nn.GroupNorm(min(channels, 8), channels)


class Residual(nn.Module):
    def __init__(self, source, target, stride=1):
        super().__init__()
        self.first = nn.Conv2d(source, target, 3, stride, 1, bias=False)
        self.second = nn.Conv2d(target, target, 3, 1, 1, bias=False)
        self.a, self.b = norm(target), norm(target)
        self.skip = (nn.Identity() if source == target and stride == 1
                     else nn.Sequential(nn.Conv2d(source, target, 1, stride, bias=False), norm(target)))

    def forward(self, x):
        h = F.silu(self.a(self.first(x)))
        return F.silu(self.b(self.second(h)) + self.skip(x))


def resize(x, y):
    return F.interpolate(x, size=y.shape[-2:], mode="bilinear", align_corners=False)


class ColumnHeads(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.depth = nn.Conv2d(channels, 1, 1)
        self.none = nn.Conv1d(2 * channels, 1, 1)

    def forward(self, features):
        pooled = torch.cat((features.mean(dim=2), features.amax(dim=2)), dim=1)
        first = self.depth(features).squeeze(1)
        none = self.none(pooled) + math.log(features.shape[-2])
        return torch.cat((first, none), dim=1)


class ResidualUNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder0 = Residual(1, 16)
        self.encoder1 = Residual(16, 32, stride=2)
        self.bottom = nn.Sequential(Residual(32, 48, stride=2), Residual(48, 48))
        self.decoder1 = Residual(80, 24)
        self.decoder0 = Residual(40, 16)
        self.heads = ColumnHeads(16)

    def forward(self, x):
        x0 = self.encoder0(x)
        x1 = self.encoder1(x0)
        lower = self.bottom(x1)
        up = self.decoder1(torch.cat((resize(lower,x1), x1), dim=1))
        return self.heads(self.decoder0(torch.cat((resize(up,x0),x0),dim=1)))


class Hourglass(nn.Module):
    def __init__(self, widths):
        super().__init__()
        outer, inner, *rest = widths
        self.pass_through = Residual(outer, outer)
        self.down = Residual(outer, inner, stride=2)
        self.nested = Hourglass(widths[1:]) if rest else nn.Sequential(Residual(inner,inner), Residual(inner,inner))
        self.up = Residual(inner, outer)

    def forward(self, x):
        top = self.pass_through(x)
        deep = self.up(self.nested(self.down(x)))
        return top + resize(deep, top)


class StackedHourglass(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = Residual(1, 24)
        self.first = Hourglass((24, 32, 48, 64))
        self.second = Hourglass((24, 32, 48, 64))
        self.intermediate = ColumnHeads(24)
        self.refine = Residual(48, 24)
        self.final = ColumnHeads(24)

    def forward(self, x):
        stem = self.stem(x)
        first = self.first(stem)
        second = self.second(self.refine(torch.cat((first,stem),dim=1)))
        return self.intermediate(first), self.final(second)


class ResNet18FPN(nn.Module):
    """Two basic blocks per ResNet stage, fused using a top-down feature pyramid."""

    def __init__(self):
        super().__init__()
        channels = (64, 128, 256, 512)
        self.stem = nn.Sequential(nn.Conv2d(1, 64, 7, stride=2, padding=3, bias=False),
                                  norm(64), nn.SiLU(), nn.MaxPool2d(3, stride=2, padding=1))
        self.body = nn.ModuleList()
        for index, ch in enumerate(channels):
            previous = channels[max(0, index-1)]
            self.body.append(nn.Sequential(Residual(previous, ch, stride=2 if index else 1), Residual(ch, ch)))
        self.lateral = nn.ModuleList([nn.Conv2d(ch, 48, 1) for ch in channels])
        self.smooth = nn.ModuleList([nn.Conv2d(48, 16, 3, padding=1) for _ in channels])
        self.final = Residual(64, 24)
        self.heads = ColumnHeads(24)

    def forward(self, image):
        x = self.stem(image)
        grids = []
        for layer in self.body:
            x = layer(x)
            grids.append(x)
        top = self.lateral[-1](grids[-1])
        outputs = [self.smooth[-1](top)]
        for level in range(len(grids)-2,-1,-1):
            lateral = self.lateral[level](grids[level])
            top = lateral + resize(top,lateral)
            outputs.append(self.smooth[level](top))
        joined = torch.cat([resize(z,grids[0]) for z in outputs], dim=1)
        return self.heads(resize(self.final(joined),image))


NEW = {"residual": ResidualUNet, "shn2": StackedHourglass, "resnet18_fpn": ResNet18FPN}
