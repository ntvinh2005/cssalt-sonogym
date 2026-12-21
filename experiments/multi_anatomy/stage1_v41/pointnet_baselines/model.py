"""Matched PointNet variants on measured ultrasound geometry."""

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks
from scipy.spatial import cKDTree
import torch
from torch import nn

MODES = ("world", "centered", "anonymous", "local_anonymous")
OFFSET_MM = 48.0


class PointNet(nn.Module):
    def __init__(self, channels, output):
        super().__init__()
        self.local = nn.Sequential(nn.Linear(channels, 48), nn.ReLU(), nn.Linear(48, 72), nn.ReLU())
        self.global_point = nn.Sequential(nn.Linear(72, 96), nn.ReLU(), nn.Linear(96, 128), nn.ReLU())
        self.decoder = nn.Sequential(nn.Linear(200, 96), nn.ReLU(), nn.Linear(96, 48), nn.ReLU(), nn.Linear(48, output))

    def forward(self, x):
        p = self.local(x)
        g = self.global_point(p).amax(dim=0, keepdim=True).expand(len(p), -1)
        return self.decoder(torch.cat((p, g), dim=1))


def observed_features(xyz, mode):
    points = xyz if mode == "world" else xyz - np.median(xyz, axis=0)
    basic = points / 96.0
    if mode != "local_anonymous":
        return np.asarray(basic, dtype=np.float32)
    distance, index = cKDTree(xyz).query(xyz, k=17)
    local = xyz[index[:, 1:]] - xyz[:, None, :]
    context = np.column_stack((local.mean(axis=1) / 8, local.std(axis=1) / 8,
                               distance[:, -1] / 8, (distance[:, 1:] <= 5).mean(axis=1)))
    return np.column_stack((basic, context)).astype(np.float32)


def anonymous_offsets(x, level, qualified):
    "Fit-only anonymous longitudinal center offsets."
    target = np.zeros(len(x), dtype=np.float32)
    for instance in np.unique(level[qualified]):
        valid = qualified & (level == instance)
        target[valid] = np.clip((np.median(x[valid]) - x[valid]) / OFFSET_MM, -1, 1)
    return target


def instances(x, offset, geometry_mask):
    groups = np.full(len(x), -1, dtype=int)
    if geometry_mask.sum() < 30:
        return groups, {}
    votes = x + np.clip(offset, -1, 1) * OFFSET_MM
    start = np.floor(votes[geometry_mask].min()) - 6
    bins = np.arange(start, np.ceil(votes[geometry_mask].max()) + 7, 2.)
    hist = np.histogram(votes[geometry_mask], bins)[0]
    smooth = gaussian_filter1d(hist.astype(float), 2.0)
    peaks, _ = find_peaks(smooth, distance=7, prominence=max(4.0, .12 * smooth.max()))
    centers = (bins[peaks] + 1)[::-1]
    if not len(centers):
        return groups, {}
    absolute = np.abs(votes[:, None] - centers)
    closest = absolute.argmin(axis=1)
    for i in range(len(centers)):
        selects = geometry_mask & (closest == i) & (absolute[:, i] <= 16.)
        if selects.sum() >= 12:
            groups[selects] = i
    prior = {i: int(k) for i, k in enumerate(np.r_[0, np.cumsum(np.maximum(1, np.rint((centers[:-1] - centers[1:])/30).astype(int)))])}
    return groups, prior


class SetAbstraction(nn.Module):
    """Summarize metric neighborhoods around deterministically sampled observed points."""

    def __init__(self, inputs, outputs, count, neighbors):
        super().__init__()
        self.count, self.neighbors = count, neighbors
        self.edge = nn.Sequential(nn.Linear(inputs+3, outputs), nn.SiLU(),
                                  nn.Linear(outputs, outputs), nn.SiLU())

    def forward(self, xyz, features):
        n = min(self.count, len(xyz))
        order = torch.argsort(xyz[:,0]+.27*xyz[:,1]+.09*xyz[:,2])
        seeds = order[torch.linspace(0,len(xyz)-1,n,device=xyz.device).round().long()]
        center = xyz[seeds]
        distance = torch.cdist(center,xyz)
        _, index = distance.topk(min(self.neighbors,len(xyz)),dim=1,largest=False)
        relative = (xyz[index] - center[:,None]) * 6.
        value = self.edge(torch.cat((features[index],relative),dim=-1)).amax(dim=1)
        return center,value


class HierarchicalPointNet(nn.Module):
    """Two learned PointNet++-style set abstractions and inverse-distance feature propagation."""

    def __init__(self, channels):
        super().__init__()
        self.first = SetAbstraction(channels,40,128,24)
        self.second = SetAbstraction(40,64,32,12)
        self.fine = nn.Sequential(nn.Linear(channels+40+64,72),nn.SiLU(),
                                  nn.Linear(72,32),nn.SiLU(),nn.Linear(32,1))

    @staticmethod
    def propagate(target, source, vectors):
        distance, ids = torch.cdist(target,source).topk(min(3,len(source)),dim=1,largest=False)
        weights = distance.clamp_min(.003).reciprocal()
        weights = weights / weights.sum(dim=1,keepdim=True)
        return (vectors[ids]*weights[...,None]).sum(dim=1)

    def forward(self, value):
        xyz = value[:,:3]
        xyz1, a = self.first(xyz,value)
        xyz2, b = self.second(xyz1,a)
        return self.fine(torch.cat((value,self.propagate(xyz,xyz1,a),self.propagate(xyz,xyz2,b)),dim=1))
