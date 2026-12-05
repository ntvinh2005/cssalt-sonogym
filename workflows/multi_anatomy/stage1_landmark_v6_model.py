"""Measured geometry features and permutation-invariant instance learning."""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from scipy.spatial import cKDTree

from .stage1_landmark_v5_evaluate import clusters
from .stage1_landmark_v51_model import RadiusGeometry, semantic_loss


class InstanceModel(nn.Module):
    def __init__(self, arm, cfg, radii, semantic_checkpoint=None):
        super().__init__()
        self.arm = arm
        self.encoder = RadiusGeometry(5,radii)
        if semantic_checkpoint is not None:
            self.encoder.load_state_dict(semantic_checkpoint)
        if arm in ("I2","I2S"):
            self.encoder.requires_grad_(False)
        self.embedding = nn.Sequential(nn.Linear(56+(5 if arm in ("I2S","I3") else 0),64),
                                       nn.LayerNorm(64),nn.GELU(),nn.Linear(64,cfg["embedding_dim"]))
        self.lumbar = nn.Linear(56,2)

    def features(self, *inputs):
        # The hook reads the existing 56-dimensional input to the frozen semantic head.
        intermediate = []
        handle = self.encoder.out.register_forward_pre_hook(lambda _layer,args: intermediate.append(args[0]))
        try:
            self.encoder(*inputs)
        finally:
            handle.remove()
        return intermediate[0]

    def heads(self, h):
        p = self.encoder.out(h)
        features = torch.cat((h,p.softmax(-1)),dim=1) if self.arm in ("I2S","I3") else h
        return self.embedding(features), self.lumbar(h), p

    def forward(self, *inputs):
        return self.heads(self.features(*inputs))


def supervision_groups(xyz, truth, semantic, radius, rng):
    """Balance each observed component and retain difficult measured pairs."""
    groups = [clusters(xyz,np.flatnonzero(truth==k),radius,1) for k in np.unique(truth[truth>=0])]
    positive,negative = [],[]
    for i,gi in enumerate(groups):
        # Affinities cover spatially disconnected components and cross-part points.
        a = np.concatenate(gi)
        for g in sorted(gi,key=len,reverse=True)[:12]:
            h = a[~np.isin(a,g)]
            if len(h):
                aa = rng.choice(g, min(len(g),24), replace=False)
                _,order = cKDTree(xyz[h]).query(xyz[aa],k=min(16,len(h)))
                far = h[np.asarray(order).reshape(len(aa),-1)[:,-1]]
                positive.extend(zip(aa,far))
        shared = [a[semantic[a]==c] for c in (0,1,2,4) if np.any(semantic[a]==c)]
        if len(shared)>=2:
            for g,h in zip(shared,shared[1:]):
                positive.extend(zip(rng.choice(g,24,replace=True),rng.choice(h,24,replace=True)))
        for gj in groups[i+1:]:
            b = np.concatenate(gj)
            ds,j = cKDTree(xyz[b]).query(xyz[a])
            close = np.argsort(ds)[:64]
            negative.extend(zip(a[close],b[j[close]]))
            for c in (0,1,2,4):
                g,h = a[semantic[a]==c],b[semantic[b]==c]
                if len(g) and len(h):
                    ds,j = cKDTree(xyz[h]).query(xyz[g])
                    near = np.argsort(ds)[:24]
                    negative.extend(zip(g[near],h[j[near]]))
    return groups, np.asarray(positive,dtype=np.int64).reshape(-1,2), np.asarray(negative,dtype=np.int64).reshape(-1,2)


def embedding_loss(e, groups, positive, negative, cfg):
    zero = e.sum()*0
    means, spread = [],[]
    for regions in groups:
        mu = torch.stack([e[r].mean(0) for r in regions]).mean(0)
        means.append(mu)
        spread.append(torch.stack([(torch.linalg.vector_norm(e[r]-mu,dim=1)-cfg["pull_margin"]).relu().square().mean()
                                   for r in regions]).mean())
    pull = torch.stack(spread).mean() if spread else zero
    push = (2*cfg["push_margin"]-torch.pdist(torch.stack(means))).relu().square().mean() if len(means)>1 else zero
    reg = torch.linalg.vector_norm(torch.stack(means),dim=1).mean() if means else zero
    hard = []
    for pair, positive_pair in ((positive,True),(negative,False)):
        if len(pair):
            d = torch.linalg.vector_norm(e[pair[:,0]]-e[pair[:,1]],dim=1)
            v = d - 2*cfg["pull_margin"] if positive_pair else cfg["push_margin"]-d
            hard.append(v.relu().square().mean())
    hard_loss = torch.stack(hard).mean() if hard else zero
    return pull + push + cfg["regularizer"]*reg + cfg["hard_pair_weight"]*hard_loss, (pull,push,reg,hard_loss)


def objective(model, outputs, data, cfg):
    e,l,s = outputs
    ins, components = embedding_loss(e,*data["groups"],cfg)
    coarse = semantic_loss(l,data["lumbar"])
    semantic = semantic_loss(s,data["semantic"]) if model.arm=="I3" else s.sum()*0
    return ins + cfg["coarse_loss_weight"]*coarse + cfg["semantic_loss_weight"]*semantic, (*components,coarse,semantic)
