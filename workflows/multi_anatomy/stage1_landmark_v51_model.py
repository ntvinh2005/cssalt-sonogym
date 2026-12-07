"""Class and region reductions and physical radius neighborhoods."""

import numpy as np
from scipy.spatial import cKDTree
import torch
from torch import nn
from torch.nn import functional as F

from .stage1_landmark_v5_model import GeometryEncoder, PointClassifier, prepare


def semantic_loss(logits, labels, weights=None, regions=None):
    if not torch.any(labels >= 0):
        return logits.sum() * 0
    if weights is not None:
        return F.cross_entropy(logits, labels, weight=weights, ignore_index=-1)
    per_point = F.cross_entropy(logits, labels, ignore_index=-1, reduction="none")
    terms = []
    for c in range(logits.shape[-1]):
        select = labels == c
        if not torch.any(select):
            continue
        losses = per_point[select]
        if regions is None:
            terms.append(losses.mean())
        else:
            _, group, counts = torch.unique(regions[select], return_inverse=True, return_counts=True)
            sums = torch.zeros_like(counts,dtype=losses.dtype).scatter_add(0,group,losses)
            terms.append((sums/counts).mean())
    return torch.stack(terms).mean()


def radius_neighbors(xyz, radii):
    """Keep the closest inner and farthest outer point per octant, with measured self."""
    tree = cKDTree(xyz)
    n = len(xyz)
    tables = [np.repeat(np.arange(n,dtype=np.int32)[:,None],17,axis=1) for _ in radii]
    distance = [np.full((n,17),np.inf,np.float32) for _ in radii]
    counts = np.zeros((n,len(radii)),int)
    for d in distance:
        d[:,0]=0
    for start in range(0,n,256):
        stop=min(start+256,n)
        local=tree.query_ball_point(xyz[start:stop],radii[-1])
        count=np.fromiter(map(len,local),dtype=int)
        i=np.repeat(np.arange(start,stop),count)
        j=np.concatenate(local)
        delta=xyz[j]-xyz[i]
        distances=np.linalg.norm(delta,axis=1)
        octant=(delta>=0).astype(np.int8)@np.array([1,2,4],np.int8)
        for k,r in enumerate(radii):
            inside=distances<=r+1e-6
            counts[start:stop,k]=np.bincount(i[inside]-start,minlength=stop-start)
            inner=distances<=r/2
            take=inside&(i!=j)
            row=i[take]
            col=1+octant[take]+8*(~inner[take])
            ids=j[take]
            ds=distances[take]
            rank=np.where(inner[take], ds, -ds)
            key=row*17+col
            order=np.lexsort((ids,rank,key))
            if len(order):
                selected=order[np.r_[True,np.diff(key[order])!=0]]
                tables[k][row[selected],col[selected]]=ids[selected]
                distance[k][row[selected],col[selected]]=ds[selected]
    return tables,distance,counts


class RadiusGeometry(GeometryEncoder):
    def features(self, xyz, tables, distances):
        features=[]
        for radius, layer, neighbors, d in zip(self.radii,(self.near,self.middle,self.far),tables,distances):
            delta=xyz[neighbors]-xyz[:,None]
            local=torch.cat((delta,torch.linalg.vector_norm(delta,dim=-1,keepdim=True)),dim=-1)/radius
            if features:
                prior=features[-1]
                local=torch.cat((prior[:,None].expand(-1,neighbors.shape[1],-1),prior[neighbors]-prior[:,None],local),dim=-1)
            h=layer(local).masked_fill(~torch.isfinite(d)[...,None],-torch.inf).amax(1)
            features.append(h)
        x=self.join(torch.cat(features,dim=-1))
        return self.context(torch.cat((x,x.mean(0).expand_as(x),x.amax(0).expand_as(x)),dim=-1))

    def forward(self, xyz, tables, distances):
        return self.out(self.features(xyz, tables, distances))


def batch_inputs(arm,xyz,cfg,v5cfg,device):
    if arm=="E0":
        return prepare("S1",xyz,v5cfg,device)
    if arm in {"historical","balanced","R0","R1"}:
        return prepare("S2",xyz,v5cfg,device)
    x=(xyz.astype(np.float64)-xyz.mean(0,dtype=np.float64)).astype(np.float32)
    index,distance,_=radius_neighbors(x,cfg["radius_mm"])
    return (torch.as_tensor(x,device=device),tuple(torch.as_tensor(v,device=device,dtype=torch.long) for v in index),
            tuple(torch.as_tensor(v,device=device) for v in distance))


def network(arm,cfg):
    if arm=="E0":
        return PointClassifier(39,5)
    if arm in {"historical","balanced","R0","R1"}:
        return GeometryEncoder(4,cfg["radius_mm"])
    return RadiusGeometry(6 if arm=="E2" else 5 if arm=="E1" else 4,cfg["radius_mm"])


def hierarchy(logits):
    coarse=logits[:,:2].softmax(-1)
    fine=logits[:,2:].softmax(-1)
    return torch.cat((fine[:,:3]*coarse[:,1,None],coarse[:,0,None],fine[:,3:]*coarse[:,1,None]),dim=1)
