"""Compact volumetric encoders with measured-support graph heads."""
import torch
from torch import nn
from torch.nn import functional as F


class Conv(nn.Sequential):
    def __init__(self, inside, outside, stride=1, dilation=1):
        super().__init__(
            nn.Conv3d(inside, outside, 3, stride=stride, dilation=dilation, padding=dilation, bias=False),
            nn.GroupNorm(4, outside), nn.SiLU(),
        )


class Residual(nn.Module):
    def __init__(self, width, dilation):
        super().__init__()
        self.conv = Conv(width, width, dilation=dilation)
        self.project = nn.Conv3d(width, width, 1, bias=False)
        self.norm = nn.GroupNorm(4, width)

    def forward(self, features):
        return F.silu(features + self.norm(self.project(self.conv(features))))


class UNet3D(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.initial = Conv(channels, 8, stride=2)
        self.down = Conv(8, 16, stride=2)
        self.bottom = nn.Sequential(Conv(16, 24, stride=2), Conv(24, 24), Conv(24, 24))
        self.up_middle = Conv(40, 16)
        self.up_top = Conv(24, 12)
        self.width = 12

    @staticmethod
    def up(value, skip):
        return torch.cat((F.interpolate(value, skip.shape[-3:], mode="trilinear", align_corners=False), skip), dim=1)

    def forward(self, volume):
        top = self.initial(volume)
        middle = self.down(top)
        deep = self.bottom(middle)
        return self.up_top(self.up(self.up_middle(self.up(deep, middle)), top))


class Residual3D(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.initial = Conv(channels, 12, stride=2)
        self.context = nn.Sequential(Conv(12, 20, stride=2), Residual(20, 1), Residual(20, 2), Residual(20, 3))
        self.final = Conv(32, 12)
        self.width = 12

    def forward(self, volume):
        fine = self.initial(volume)
        broad = self.context(fine)
        broad = F.interpolate(broad, fine.shape[-3:], mode="trilinear", align_corners=False)
        return self.final(torch.cat((fine, broad), dim=1))


class VolumetricInstances(nn.Module):
    def __init__(self, architecture, channels):
        super().__init__()
        self.volume = {"unet3d": UNet3D, "residual3d": Residual3D}[architecture](channels)
        self.points = nn.Sequential(nn.Linear(self.volume.width + 3, 24), nn.LayerNorm(24), nn.SiLU())
        self.foreground = nn.Linear(24, 1)
        self.boundary = nn.Linear(24, 1)
        self.embedding = nn.Linear(24, 8)
        self.affinity = nn.Sequential(nn.Linear(24 * 2 + 4, 32), nn.SiLU(), nn.Linear(32, 1))

    def forward(self, volume, coords, measured):
        features = self.volume(volume)
        # Downsampling uses odd kernels with symmetric padding. A latent sample
        # at integer index j is centered at input index 2*j.
        half = coords / 2
        extent = torch.as_tensor(features.shape[-3:], dtype=half.dtype, device=half.device)
        grid = (2 * (half + .5) / extent - 1).flip(-1).reshape(1, -1, 1, 1, 3)
        sampled = F.grid_sample(features.float(), grid.float(), mode="bilinear", align_corners=False)
        values = self.points(torch.cat((sampled[0, :, :, 0, 0].T, measured), dim=1))
        return (self.foreground(values)[:, 0], self.boundary(values)[:, 0],
                F.normalize(self.embedding(values).float(), dim=1), values)

    def pair_logits(self, values, coords_mm, pairs):
        i, j = pairs.T
        delta = (coords_mm[i] - coords_mm[j]).abs() / 20.
        dnorm = torch.linalg.vector_norm(delta, dim=1, keepdim=True)
        features = torch.cat(((values[i] - values[j]).abs(), values[i] * values[j], delta, dnorm), dim=1)
        return self.affinity(features)[:, 0]


def balanced_bce(logit, target):
    qualified = target >= 0
    if not qualified.any():
        return logit.sum() * 0
    pred = logit[qualified].float()
    target = target[qualified].float()
    sample_loss = F.binary_cross_entropy_with_logits(pred, target, reduction="none")
    positive_rate = target.mean()
    if positive_rate == 0 or positive_rate == 1:
        return sample_loss.mean()
    weight = torch.where(target > 0, .5 / positive_rate, .5 / (1 - positive_rate))
    return (weight * sample_loss).mean()


def instance_loss(embeddings, owner):
    """Compact embeddings within an anonymous group, contrast qualified neighbors."""
    valid = owner > 0
    prototypes, pull = [], []
    for instance in owner[valid].unique():
        group = embeddings[owner == instance]
        if len(group) < 2:
            continue
        center = F.normalize(group.mean(dim=0), dim=0)
        prototypes.append(center)
        pull.append((1 - group @ center).mean())
    if not pull:
        return embeddings.sum() * 0
    pull = torch.stack(pull).mean()
    if len(prototypes) < 2:
        return pull
    prototypes = torch.stack(prototypes)
    i, j = torch.triu_indices(len(prototypes), len(prototypes), 1, device=owner.device)
    push = F.relu((prototypes[i] * prototypes[j]).sum(dim=1) - .25).mean()
    return pull + push
