"""Multi-scale local geometry and a graph over observed landmark candidates."""

import numpy as np
from scipy.spatial import cKDTree
import torch
from torch import nn

from .stage1_landmark_v2_data import PARTS, identity


def neighborhood_features(xyz, radii):
    """Represent measured neighborhoods by relative first and second moments and extent."""
    tree = cKDTree(xyz)
    upper = np.triu_indices(3)
    features = np.empty((len(xyz), 13 * len(radii)), np.float32)
    xyz = xyz.astype(np.float64)
    for i, radius in enumerate(radii):
        for start in range(0, len(xyz), 512):
            end = min(start + 512, len(xyz))
            neighbors = tree.query_ball_point(xyz[start:end], radius)
            counts = np.array([len(row) for row in neighbors])
            ids = np.repeat(np.arange(end-start), counts)
            # Each observation is a member of its own neighborhood.
            offsets = (xyz[np.concatenate(neighbors)] - xyz[start+ids]) / radius
            start_index = np.r_[0, counts.cumsum()[:-1]]
            mean = np.add.reduceat(offsets, start_index, axis=0) / counts[:, None]
            centered = offsets - mean[ids]
            products = centered[:,upper[0]] * centered[:,upper[1]]
            covariance = np.add.reduceat(products, start_index, axis=0) / counts[:,None]
            extent = np.maximum.reduceat(offsets, start_index, axis=0) - np.minimum.reduceat(offsets, start_index, axis=0)
            features[start:end,13*i:13*(i+1)] = np.column_stack((mean, covariance, extent, np.log1p(counts)/5))
    return features


def region_indices(xyz, part, count, spacing):
    """Select separated measured region centers using only predicted part scores."""
    points = xyz.detach().cpu().numpy()
    scores = part.detach().softmax(1).cpu().numpy()
    order = np.argsort(-scores, axis=0, kind="stable")
    excluded = np.zeros(len(points), bool)
    picked = []
    for _ in range(count):
        for column in order.T:
            pool = column[~excluded[column]]
            if len(pool):
                candidate = pool[0]
                picked.append(candidate)
                excluded |= ((points-points[candidate])**2).sum(axis=1) < spacing**2
    return torch.as_tensor(picked, dtype=torch.long, device=xyz.device)


class RegionGraph(nn.Module):
    def __init__(self, width, cfg):
        super().__init__()
        self.cfg = cfg
        self.edge = nn.Sequential(nn.Linear(2*width + 4 + 2*len(PARTS), 48), nn.GELU(), nn.Linear(48, 3))
        self.message = nn.Sequential(nn.Linear(width + 4, 48), nn.GELU(), nn.Linear(48, width))
        self.join = nn.Sequential(nn.Linear(2*width, width), nn.GELU(), nn.LayerNorm(width))

    def forward(self, xyz, encoded, part):
        nodes = region_indices(xyz, part, self.cfg["proposals_per_part"], self.cfg["proposal_spacing_mm"])
        position, features, part_prob = xyz[nodes], encoded[nodes], part[nodes].softmax(1)
        delta = (position[None] - position[:,None]) / 32
        delta = torch.cat((delta, torch.linalg.vector_norm(delta, dim=2, keepdim=True)), dim=-1)
        z = features[None].expand(len(nodes), -1, -1)
        p = part_prob[None].expand(len(nodes), -1, -1)
        edge = self.edge(torch.cat((z.transpose(0,1), z, p.transpose(0,1), p, delta), dim=-1))
        # Symmetrize same-level evidence and reverse the ordering categories with direction.
        edge = (edge + edge.transpose(0,1)[..., [0,2,1]]) * .5
        same = edge.softmax(-1)[...,0]
        weight = same / same.sum(1, keepdim=True).clamp_min(1e-6)
        messages = self.message(torch.cat((z,delta), dim=-1))
        context = features + (weight[...,None]*messages).sum(1)
        distance, index = torch.cdist(xyz, position, compute_mode="donot_use_mm_for_euclid_dist").topk(min(len(nodes), self.cfg["neighbors_per_point"]),
                                                          dim=1, largest=False)
        interpolation = torch.softmax(-distance / self.cfg["proposal_spacing_mm"], dim=1)
        local = (context[index]*interpolation[...,None]).sum(1)
        return self.join(torch.cat((encoded,local), dim=1)), nodes, edge, index[:,0]


class LandmarkV2(nn.Module):
    def __init__(self, arm, names, cfg):
        super().__init__()
        self.absolute = arm == "V2-C+Home"
        self.factorized = arm != "V2-A"
        self.structural = arm in ("V2-C", "V2-C+Home")
        width = 64
        channels = 13 * len(cfg["radii_mm"]) + (3 if self.absolute else 0)
        self.encoder = nn.Sequential(nn.Linear(channels, 48), nn.GELU(), nn.Linear(48, width),
                                     nn.LayerNorm(width), nn.GELU())
        self.local = nn.Sequential(nn.Linear(3*width, width), nn.GELU())
        self.direct = nn.Linear(width, len(names))
        self.none = nn.Sequential(nn.Linear(2*width, 32), nn.GELU(), nn.Linear(32, len(names)))
        if self.factorized:
            self.part = nn.Linear(width, 3)
            self.level = nn.Linear(width, 2)
            self.side = nn.Linear(width, 3)
            for key, values in zip(("part_ids","level_ids","side_ids"), zip(*(identity(name) for name in names))):
                self.register_buffer(key, torch.tensor(values, dtype=torch.long))
        if self.structural:
            self.graph = RegionGraph(width, cfg)

    def forward(self, features, xyz):
        encoded = self.encoder(torch.cat((features, xyz/100), dim=1) if self.absolute else features)
        pool = torch.cat((encoded.amax(0), encoded.mean(0)))
        local = self.local(torch.cat((encoded, pool.expand(len(xyz), -1)), dim=1))
        out = {}
        if self.structural:
            local, out["nodes"], out["edges"], out["point_region"] = self.graph(xyz, local, self.part(local))
        logits = self.direct(local)
        if self.factorized:
            out.update(part=self.part(local), level=self.level(local), side=self.side(local))
            logits = logits + sum(out[key].log_softmax(1)[:,getattr(self, key+"_ids")]
                                 for key in ("part","level","side"))
        out["landmark"] = torch.cat((logits, (self.none(pool) + np.log(len(xyz)))[None]), dim=0)
        return out


def balanced_loss(logits, labels):
    keep = labels >= 0
    if not keep.any():
        return logits.sum() * 0
    labels = labels[keep].long()
    weight = torch.bincount(labels, minlength=logits.shape[-1]).float().clamp_min(1).reciprocal()
    return nn.functional.cross_entropy(logits[keep], labels, weight)


def losses(prediction, target, labels, cfg):
    supervised = target.sum(0) > 0
    probability = prediction["landmark"].log_softmax(0)
    loc = -(probability[:,supervised] * target[:,supervised]).sum(0).mean() if supervised.any() else probability.sum()*0
    terms = {"localization": loc}
    total = loc
    if "part" in prediction:
        for col, key in enumerate(("part", "level", "side")):
            terms[key] = balanced_loss(prediction[key], labels[:,col])
        total = total + cfg["auxiliary_weight"] * sum(terms[key] for key in ("part", "level", "side")) / 3
    if "edges" in prediction:
        vertex = labels[prediction["nodes"],1]
        target_edge = torch.where(vertex[:,None] == vertex[None], 0,
                                  torch.where(vertex[:,None] < vertex[None], 1, 2))
        unknown = (vertex[:,None]<0) | (vertex[None]<0) | torch.eye(len(vertex),dtype=torch.bool,device=vertex.device)
        terms["structure"] = balanced_loss(prediction["edges"].flatten(0,1), target_edge.masked_fill(unknown,-1).flatten())
        total = total + cfg["edge_weight"]*terms["structure"]
    return total, terms
