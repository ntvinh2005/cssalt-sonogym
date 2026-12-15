"""Matched Model C controls and genuinely supervised paired heads."""

import torch
from torch import nn


class C4(nn.Module):
    def __init__(self, arm):
        super().__init__()
        self.arm = arm
        self.image = arm != "Geometry"
        self.context = arm != "C3-SLIDE"
        self.pose = arm not in ("C3-SLIDE","C3-Context","C4-Image")
        self.learned_assoc = arm in ("Geometry","C4-Image","C4-Association","C4-Relative")
        self.learned_relative = arm in ("Geometry","C4-Relative")
        if self.image:
            self.image_encoder = nn.Sequential(
                nn.Conv2d(1,16,5,stride=2,padding=2),nn.GroupNorm(4,16),nn.SiLU(),
                nn.Conv2d(16,24,3,stride=2,padding=1),nn.GroupNorm(4,24),nn.SiLU(),
                nn.Conv2d(24,32,3,stride=2,padding=1),nn.GroupNorm(4,32),nn.SiLU(),
                nn.AdaptiveAvgPool2d((3,3)),nn.Flatten(),nn.Linear(288,32),nn.SiLU())
        self.context_encoder=nn.Sequential(nn.Linear(44,32),nn.SiLU(),nn.Linear(32,32),nn.SiLU())
        self.context_weight=nn.Linear(32,1)
        self.classifier=nn.Linear(64,3)
        self.association=nn.Sequential(nn.Linear(64+12,64),nn.SiLU(),nn.Linear(64,1))
        self.relative=nn.Sequential(nn.Linear(128+12,64),nn.SiLU(),nn.Linear(64,4))

    def raw_image(self, pixels):
        if not self.image:
            return pixels.new_zeros((len(pixels),32))
        return self.image_encoder(pixels)

    def embed(self, image, context, relative, mask):
        if not self.context:
            return torch.cat((image,torch.zeros_like(image)),dim=1)
        rel=relative if self.pose else torch.zeros_like(relative)
        z=self.context_encoder(torch.cat((context,rel),dim=-1))
        weights=self.context_weight(z).squeeze(-1).masked_fill(~mask,-1e5).softmax(dim=1)*mask
        return torch.cat((image,(weights[...,None]*z).sum(dim=1)),dim=1)

    def link(self, first, second, forward, backward):
        """Symmetric by construction. Context embeddings belong to endpoints."""
        if self.pose:
            pose=(forward.abs()+backward.abs())*.5
        else:
            pose=torch.zeros_like(forward)
        z=torch.cat(((first-second).abs(),pose),dim=-1)
        return self.association(z).squeeze(-1)

    def order(self, first, second, forward, backward):
        a=self.relative(torch.cat((first,second,forward),dim=-1))
        b=self.relative(torch.cat((second,first,backward),dim=-1))
        return (a+b[:,[0,2,1,3]])*.5
