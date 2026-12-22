"""Translation-relative sparse pooling and matched spatial mixing."""

from itertools import product

import torch
from torch import nn
from torch.nn import functional as F


CORNERS = tuple(product((0, 1), repeat=3))
OFFSETS = tuple(sorted(product((-1, 0, 1), repeat=3), key=lambda x: (sum(t*t for t in x), x)))


def sparse_pool(xyz, features, mass, views, spacing):
    """Choose neighbors discretely and keep interpolation weights in the graph."""
    position = xyz.float() / spacing
    low = position.detach().floor().to(torch.long)
    fraction = position - low
    choices = low[:, None] + low.new_tensor(CORNERS)
    corners = choices - low[:, None]
    interpolation = torch.where(corners.bool(), fraction[:, None], 1 - fraction[:, None]).prod(-1)
    cells, inverse = torch.unique(choices.reshape(-1, 3), dim=0, sorted=True, return_inverse=True)
    n = len(cells)
    vertex = inverse.reshape(-1, 8)
    # Cap any one independent acquisition's total contribution to a voxel at unit mass.
    views = torch.unique(views, sorted=True, return_inverse=True)[1]
    source = inverse * (len(xyz)+1) + views.repeat_interleave(8)
    source, pair = torch.unique(source, sorted=True, return_inverse=True)
    weights = (interpolation * mass[:, None]).flatten().float()
    by_view = weights.new_zeros(len(source)).index_add(0, pair, weights)
    weights = weights / by_view[pair].clamp_min(1)
    support = weights.new_zeros(n).index_add(0, inverse, weights)
    view_count = weights.new_zeros(n).index_add(0, source//(len(xyz)+1), (by_view>1e-6).float())
    feature_sum = features.float().new_zeros((n, features.shape[-1])).index_add(
        0, inverse, weights[:, None] * features.float().repeat_interleave(8, 0))
    offset = (xyz[:, None] - choices * spacing).reshape(-1, 3)
    spread = weights.new_zeros(n).index_add(0, inverse, weights * offset.square().sum(-1))
    total = support.clamp_min(1e-6)
    inputs = torch.cat((feature_sum/total[:, None], support.log1p()[:, None],
                        view_count.log1p()[:, None], (spread/total + 1e-8).sqrt()[:, None]/spacing), dim=-1)
    return cells, inputs, vertex, interpolation


def adjacency(cells, maximum=16):
    """Query lattice neighbors by integer keys, independent of proposal ordering."""
    if len(cells) == 0:
        empty = cells.new_empty((0, maximum))
        return empty, empty.bool()
    low, high = cells.amin(0) - 1, cells.amax(0) + 1
    size = high - low + 1
    stride = torch.stack((size[1]*size[2], size[2], size.new_tensor(1)))
    key = ((cells-low)*stride).sum(-1)
    house, order = key.sort()
    query = cells[:, None] + cells.new_tensor(OFFSETS)
    keys = ((query-low)*stride).sum(-1)
    at = torch.searchsorted(house, keys).clamp_max(len(house)-1)
    present = house[at] == keys
    # Pack the first actual occupied neighbors in distance order, including self.
    packed = torch.argsort((~present).to(torch.int8), dim=1, stable=True)[:, :maximum]
    keep = present.gather(1, packed)
    return order[at.gather(1, packed)], keep


class Mixer(nn.Module):
    """Use identical Q/K/V widths with attention or non-attentive neighborhood means."""
    def __init__(self, width, heads, attention):
        super().__init__()
        self.heads = heads
        self.size = width // heads
        self.attention = attention
        self.norm = nn.LayerNorm(width)
        self.query = nn.Linear(width, width)
        self.key = nn.Linear(width, width)
        self.value = nn.Linear(width, width)
        self.relative = nn.Sequential(nn.Linear(3, 16), nn.SiLU(), nn.Linear(16, heads))
        self.read = nn.Linear(width, width)
        self.ff = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 2*width), nn.SiLU(), nn.Linear(2*width,width))

    def forward(self, token, xyz, neighbors, live):
        n = len(token)
        normed = self.norm(token)
        q = self.query(normed).reshape(n,self.heads,self.size)
        k = self.key(normed).reshape(n,self.heads,self.size)
        v = self.value(normed).reshape(n,self.heads,self.size)
        results = []
        for start in range(0,n,1024):
            stop=start+1024
            picked = neighbors[start:stop]
            keep = live[start:stop, :, None]
            rel = self.relative(((xyz[picked]-xyz[start:stop,None])/12).clamp(-4,4))
            if self.attention:
                log_weights = (q[start:stop,None]*k[picked]).float().sum(-1)/(self.size**.5) + rel.float()
                weights = log_weights.masked_fill(~keep, -torch.inf).softmax(dim=1).to(v.dtype)
                shape = (weights[...,None] * v[picked]).sum(1)
            else:
                pooled = F.silu(k[picked] + rel[...,None]) + v[picked]
                shape = (pooled*keep[...,None]).sum(1)/keep.sum(1).clamp_min(1)[...,None]
                shape = shape + q[start:stop]
            results.append(shape.flatten(1))
        token=token+self.read(torch.cat(results, dim=0))
        return token+self.ff(token)


class Spatial(nn.Module):
    def __init__(self, width, heads, attention, voxel_mm, max_regions):
        super().__init__()
        self.voxel_mm = voxel_mm
        self.max_regions = max_regions
        self.voxel_embed = nn.Linear(width+3,width)
        self.local = nn.ModuleList(Mixer(width,heads,attention) for _ in range(2))
        self.regional = nn.ModuleList(Mixer(width,heads,attention) for _ in range(2))
        self.join = nn.Sequential(nn.LayerNorm(width*2), nn.Linear(width*2,width), nn.SiLU())

    def forward(self, xyz, features, mass, views):
        if len(xyz)==0:
            return features
        cells, pooled, indices, interpolation = sparse_pool(xyz,features,mass,views,self.voxel_mm)
        voxel_xyz = cells.float()*self.voxel_mm
        values=self.voxel_embed(pooled)
        nbr, live=adjacency(cells)
        for block in self.local:
            values=block(values,voxel_xyz,nbr,live)
        # Sorted voxel coordinates distribute region tokens across the measured window.
        n = len(voxel_xyz)
        count=min(self.max_regions,n)
        block=torch.arange(n,device=cells.device)*count//n
        sizes = values.new_zeros(count).index_add(0,block,values.new_ones(n))
        regions= values.new_zeros((count,values.shape[-1])).index_add(0,block,values)/sizes[:,None]
        region_xyz=voxel_xyz.new_zeros((count,3)).index_add(0,block,voxel_xyz)/sizes.float()[:,None]
        cross=torch.arange(count,device=cells.device)[None].expand(count,-1)
        for mixer in self.regional:
            regions=mixer(regions,region_xyz,cross,torch.ones_like(cross,dtype=torch.bool))
        resolved=self.join(torch.cat((values,regions[block]),dim=-1))
        return (resolved[indices]*interpolation[...,None].to(resolved.dtype)).sum(1)

