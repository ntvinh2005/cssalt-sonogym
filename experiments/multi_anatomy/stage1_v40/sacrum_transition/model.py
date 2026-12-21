"""Global registered-context model for Sacrum evidence and relative adjacency."""

import torch
from torch import nn
from torch.nn import functional as F

MODES = {"boundary": 2, "transition": 4}


def view_encoder(channels, width):
    return nn.Sequential(
        nn.Conv2d(channels, width, (5, 5), padding=(2, 2), stride=(1, 2)),
        nn.GroupNorm(4, width),
        nn.SiLU(),
        nn.Conv2d(width, width, (5, 5), padding=(2, 2), stride=(1, 2)),
        nn.GroupNorm(4, width),
        nn.SiLU(),
    )


class AnchorNet(nn.Module):
    def __init__(self, channels, mode, width=24):
        super().__init__()
        self.mode = mode
        self.coronal = view_encoder(channels[0], width)
        self.sagittal = view_encoder(channels[1], width) if mode == "transition" else None
        self.reduce = nn.Conv1d(4 * width if self.sagittal is not None else 2 * width, width, 1)
        self.context = nn.ModuleList(
            nn.Sequential(
                nn.Conv1d(width, width, 5, padding=2 * dilation, dilation=dilation),
                nn.GroupNorm(4, width),
                nn.SiLU(),
            )
            for dilation in (1, 2, 4, 8)
        )
        self.output = nn.Conv1d(width, MODES[mode], 1)

    def forward(self, views, support):
        encoded = [self.coronal(views[0])]
        if self.sagittal is not None:
            encoded.append(self.sagittal(views[1]))
        features = [value for view in encoded for value in (view.mean(dim=-1), view.amax(dim=-1))]
        mask = support[:, None]
        x = self.reduce(torch.cat(features, dim=1)) * mask
        for step in self.context:
            x = (x + step(x)) * mask
        return self.output(x)


def objective(logits, labels):
    labels = labels[:, :logits.shape[1]]
    valid = labels >= 0
    actual = labels.clamp_min(0)
    losses = F.binary_cross_entropy_with_logits(logits, actual, reduction="none")
    # Give sparse physical event peaks adequate influence while preserving their soft shoulders.
    losses = losses * (1 + 5 * actual)
    per_head = (losses * valid).sum(dim=(0, 2)) / valid.sum(dim=(0, 2)).clamp_min(1)
    return per_head.mean()
