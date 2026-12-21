"""Observed fragment features and symmetric same-vertebra and boundary heads."""

from dataclasses import dataclass
import numpy as np
import torch
from torch import nn

POINTS = 24


@dataclass
class Fragments:
    vertices: list
    xyz: np.ndarray
    center: np.ndarray
    lower: np.ndarray
    upper: np.ndarray
    geom: np.ndarray
    cloud: np.ndarray


def fragments(actor):
    xyz = actor["xyz"].astype(float)
    part, side, membership = (actor[k] for k in ("part","side","membership"))
    valid = np.isin(part,(0,1,2))
    indexed = []
    for group in np.unique(membership[valid & (membership>=0)]):
        v = np.flatnonzero(valid & (membership==group))
        order = v[np.argsort(xyz[v,0],kind="stable")]
        starts = np.flatnonzero(np.diff(xyz[order,0])>9.)+1
        indexed.extend(x for x in np.split(order,starts) if len(x)>=4)
    parsed = sorted(indexed,key=lambda v: -np.median(xyz[v,0]))
    if not parsed:
        return Fragments([],xyz,np.empty((0,3)),np.empty(0),np.empty(0),
                         np.empty((0,12)),np.empty((0,POINTS,3)))
    center = np.array([np.median(xyz[v],axis=0) for v in parsed])
    ranges = np.array([np.quantile(xyz[v,0],(.05,.95)) for v in parsed])
    geom, cloud = [], []
    for i,v in enumerate(parsed):
        cloud.append((xyz[v[np.linspace(0,len(v)-1,POINTS).astype(int)]]-center[i])/20.)
        geom.append([np.log1p(len(v))/10.,*(np.std(xyz[v],axis=0)/20.),
                     *[(part[v]==p).mean() for p in (0,1,2)],
                     (side[v]==0).mean(),(side[v]==1).mean(),
                     actor["vertex_confidence"][v].mean(),
                     min(1.,actor["vertex_lanes"][v].mean()/3.),
                     min(1.,np.log1p(actor["vertex_observations"][v]).mean()/5.)])
    return Fragments(parsed,xyz,center,ranges[:,0],ranges[:,1],
                     np.array(geom,dtype=np.float32),np.array(cloud,dtype=np.float32))


def geometry(frag, edges):
    a,b = edges.T
    xyz = np.abs(frag.center[a]-frag.center[b])
    overlap = np.minimum(frag.upper[a],frag.upper[b])-np.maximum(frag.lower[a],frag.lower[b])
    bilateral = (frag.geom[a,7]*frag.geom[b,8]+frag.geom[b,7]*frag.geom[a,8])
    return np.column_stack((xyz/35.,overlap/30.,bilateral,frag.geom[a]+frag.geom[b],
                            abs(frag.geom[a]-frag.geom[b]))).astype(np.float32)


def labeled_pairs(frag,target):
    owner = np.zeros(len(frag.vertices),dtype=int)
    for i,v in enumerate(frag.vertices):
        good=target[v]
        good=good[np.isin(good,(1,2,3,4,5))]
        if len(good)<4:
            continue
        votes=np.bincount(good,minlength=6)
        if votes.max()>=.8*len(good) and len(good)>=.25*len(v):
            owner[i]=votes.argmax()
    i,j=np.triu_indices(len(owner),1)
    delta = abs(owner[i]-owner[j])
    usable = (owner[i]>0) & (owner[j]>0) & (delta<=1)
    usable &= (abs(frag.center[i,0]-frag.center[j,0])<=60)
    edges=np.column_stack((i[usable],j[usable]))
    return edges,np.column_stack((delta[usable]==0,delta[usable]==1)).astype(np.float32)


class Relations(nn.Module):
    def __init__(self, embeddings):
        super().__init__()
        self.embedding = (nn.Sequential(nn.Linear(3,32),nn.SiLU(),nn.Linear(32,64),nn.SiLU())
                          if embeddings else None)
        self.relations=nn.Sequential(nn.Linear(29+(128 if embeddings else 0),64),nn.SiLU(),
                                     nn.Linear(64,32),nn.SiLU(),nn.Linear(32,2))

    def forward(self,g,cloud,edges):
        if self.embedding is not None:
            enc=self.embedding(cloud).amax(1)
            a,b=enc[edges[:,0]],enc[edges[:,1]]
            g=torch.cat((g,torch.abs(a-b),a+b),dim=1)
        return self.relations(g)
