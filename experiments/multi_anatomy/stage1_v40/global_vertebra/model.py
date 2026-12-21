"""Lightweight full-field encoders with anonymous center and boundary output."""
import torch
from torch import nn
from torch.nn import functional as F


def block(x, y, stride=1):
    return nn.Sequential(nn.Conv2d(x, y, 3, stride=stride, padding=1, bias=False),
                         nn.GroupNorm(4, y), nn.SiLU())


class Projection(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.stem = block(channels, 16, (1, 2))
        self.down = block(16, 24, 2)
        self.context = nn.Sequential(block(24, 32, 2), block(32, 32))
        self.readout = nn.Conv1d(2 * (16 + 24 + 32), 32, 1)

    def forward(self, view):
        one = self.stem(view)
        two = self.down(one)
        three = self.context(two)
        features = []
        for stage in (one, two, three):
            collapsed = torch.cat((stage.mean(-1), stage.amax(-1)), 1)
            features.append(F.interpolate(collapsed, size=one.shape[2], mode="linear", align_corners=False))
        return self.readout(torch.cat(features, 1))


class GlobalModel(nn.Module):
    def __init__(self, views, channels=11):
        super().__init__()
        self.encoders = nn.ModuleList(Projection(channels) for _ in range(views))
        self.mix = nn.Sequential(nn.Conv1d(views*32, 32, 1), nn.SiLU())
        self.context = nn.ModuleList(
            nn.Sequential(nn.Conv1d(32, 32, 5, dilation=dilation, padding=2*dilation, bias=False),
                          nn.GroupNorm(4, 32), nn.SiLU())
            for dilation in (1, 2, 4, 8, 16, 32)
        )
        self.out = nn.Conv1d(32, 3, 1)

    def forward(self, projections):
        latent = self.mix(torch.cat([encoder(projections[:, i]) for i, encoder in enumerate(self.encoders)], 1))
        for block in self.context:
            latent = latent + block(latent)
        return self.out(latent)
