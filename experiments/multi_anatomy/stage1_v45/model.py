"""Whole-instance set prediction without clustering or absolute level heads."""

import math
import torch
from torch import nn
from torch.nn import functional as F
from scipy.optimize import linear_sum_assignment


class MaskNet(nn.Module):
    def __init__(self, attention=True, width=128, layers=3):
        super().__init__()
        self.attention = attention
        self.encoder = nn.Sequential(
            nn.Linear(15, width),
            nn.LayerNorm(width),
            nn.GELU(),
            nn.Linear(width, width),
            nn.GELU(),
        )
        self.context = nn.Sequential(
            nn.Linear(width * 2, width), nn.GELU(), nn.Linear(width, width)
        )
        self.queries = nn.Parameter(torch.empty(5, width))
        nn.init.orthogonal_(self.queries)
        if attention:
            self.decoder = nn.TransformerDecoder(
                nn.TransformerDecoderLayer(
                    width, 4, width * 2, dropout=0.0, batch_first=True
                ),
                layers,
            )
        else:
            self.decoder = nn.Sequential(
                nn.Linear(width * 2, width * 2),
                nn.GELU(),
                nn.Linear(width * 2, width),
                nn.LayerNorm(width),
                nn.GELU(),
                nn.Linear(width, width),
            )
        self.mask_features = nn.Linear(width, width)
        self.mask_query = nn.Linear(width, width)
        self.presence = nn.Linear(width, 1)
        self.part = nn.Linear(width, 5)

    def encode(self, x):
        return self.encoder(x)

    def query(self, memory):
        scene = self.context(torch.cat([memory.mean(0), memory.amax(0)]))
        q = self.queries + (0.1 if self.attention else 1.0) * scene
        if self.attention:
            return self.decoder(q[None], memory[None])[0]
        return self.decoder(torch.cat([q, scene.expand_as(q)], 1))

    def heads(self, features, q):
        return self.mask_features(features) @ self.mask_query(q).T / math.sqrt(
            features.shape[1]
        ), self.part(features)

    def forward(self, x):
        f = self.encode(x)
        q = self.query(f)
        mask, part = self.heads(f, q)
        return mask, self.presence(q)[:, 0], part


def objective(output, part, owner):
    mask, presence, sem = output
    known = (part >= 0) & (part < 5)
    valid_owner = (owner > 0) & (owner <= 5) & known & (part < 3)
    instances = owner[valid_owner].unique(sorted=True)
    # Only qualified vertices may supply evidence against membership.
    p = mask[known].sigmoid()
    target = (
        torch.stack(
            [(owner[known] == i) & (part[known] < 3) for i in instances], 1
        ).float()
        if len(instances)
        else mask.new_zeros((int(known.sum()), 0))
    )
    if len(instances):
        pos = target.sum(0).clamp_min(1)
        neg = (1 - target).sum(0).clamp_min(1)
        cost = (
            -(
                F.logsigmoid(mask[known]).T @ target / pos
                + F.logsigmoid(-mask[known]).T @ (1 - target) / neg
            )
            / 2
        )
        dice = 1 - (2 * p.T @ target + 1) / (
            p.sum(0)[:, None] + target.sum(0)[None] + 1
        )
        row, col = linear_sum_assignment((cost + dice).detach().cpu().numpy())
    else:
        row, col = [], []
    aligned = torch.zeros_like(p)
    for i, j in zip(row, col):
        aligned[:, i] = target[:, j]
    raw = F.binary_cross_entropy_with_logits(mask[known], aligned, reduction="none")
    terms = []
    for i in range(5):
        yes = aligned[:, i] > 0
        if yes.any() and (~yes).any():
            terms.append(0.5 * raw[yes, i].mean() + 0.5 * raw[~yes, i].mean())
        else:
            terms.append(raw[:, i].mean())
    zero = mask.sum() * 0
    bce = torch.stack(terms).mean() if known.any() else zero
    dc = 1 - (2 * (p * aligned).sum(0) + 1) / (p.sum(0) + aligned.sum(0) + 1)
    weights = torch.bincount(part[known], minlength=5).float()
    class_weight = torch.where(weights > 0, weights.sum() / weights.clamp_min(1), 0)
    ce = (
        F.cross_entropy(sem[known], part[known], weight=class_weight)
        if known.any()
        else zero
    )
    # An unmatched query's presence is unknown. Its qualified measured support
    # is still supervised to be empty by the mask objective.
    pr = (
        F.binary_cross_entropy_with_logits(
            presence[row], torch.ones_like(presence[row])
        )
        if len(row)
        else zero
    )
    ex = F.relu(p.sum(1) - 1).square().mean() if known.any() else zero
    losses = dict(
        bce=bce,
        dice=dc.mean() if known.any() else zero,
        presence=pr,
        part=ce,
        exclusive=ex,
    )
    return bce + losses["dice"] + pr + ce + 0.1 * ex, losses
