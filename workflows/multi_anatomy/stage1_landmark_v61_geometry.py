"""Propose and associate regions using measured points and frozen semantic scores."""

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks
from scipy.spatial import cKDTree, distance

from .stage1_landmark_v5_evaluate import clusters

PARTS=(0,1,2,4)
PART_IMPORTANCE={0:1.,1:.8,2:1.2,4:.25}


@dataclass
class Regions:
    xyz: np.ndarray
    vertices: list
    point_region: np.ndarray
    center: np.ndarray
    lower: np.ndarray
    upper: np.ndarray
    covariance: np.ndarray
    direction: np.ndarray
    probability: np.ndarray
    part: np.ndarray
    quality: np.ndarray
    quality_quantiles: np.ndarray
    size: np.ndarray
    parent: np.ndarray
    samples: list
    frames: np.ndarray
    lanes: np.ndarray


def component_patches(xyz, indices, radius, span, minimum):
    if len(indices)<minimum:
        return []
    u=xyz[indices,0]
    if np.ptp(u)<=span:
        return [indices]
    order=np.argsort(u,kind="stable")
    idx=indices[order]
    # Use gaps near the midpoint when available and otherwise take the midpoint.
    middle=(u.min()+u.max())/2
    sequence=xyz[idx,0]
    gaps=np.diff(sequence)
    low=max(int(.25*len(sequence)),1)
    high=min(int(.75*len(sequence))+1,len(sequence)-1)
    opts=np.arange(low,high)
    loc=(sequence[opts-1]+sequence[opts])/2
    cost=gaps[opts-1]-.12*np.abs(loc-middle)
    cut=opts[cost.argmax()]
    pieces=[]
    for sub in (idx[:cut],idx[cut:]):
        for component in clusters(xyz,sub,radius,minimum):
            pieces.extend(component_patches(xyz,component,radius,span,minimum))
    return pieces


def propose(measured, probability, mask, cfg, basis, split=True, source=None):
    # Centered coordinates in the common setup axes preserve the measured indices.
    xyz=np.round((measured-measured.mean(axis=0,dtype=float))@basis.T,decimals=5)
    top=probability.argmax(1)
    minimum,radius=cfg["region_minimum_vertices"],cfg["region_radius_mm"]
    span=cfg["region_maximum_longitudinal_span_mm"] if split else np.inf
    region_id=np.full(len(xyz),-1,dtype=np.int32)
    vertices,part,parent=[],[],[]
    n=0
    for k in PARTS:
        for component in clusters(xyz,np.flatnonzero(mask&(top==k)),radius,minimum):
            for piece in component_patches(xyz,component,radius,span,minimum):
                region_id[piece]=len(vertices)
                vertices.append(piece)
                part.append(k)
                parent.append(n)
            n+=1
    pts=[xyz[i] for i in vertices]
    covariance=np.array([np.cov(x.T) for x in pts]).reshape(-1,3,3)
    orientation=np.linalg.eigh(covariance)[1][:,:,-1]
    sizes=np.array([len(i) for i in vertices])
    count=[]
    for field in ("frame","lane"):
        if source is None:
            count.append(np.zeros(len(pts),dtype=int))
        else:
            source_id=region_id[source["map"]]
            valid=source_id>=0
            identities=np.unique(np.column_stack((source_id[valid],source[field][valid])),axis=0)
            count.append(np.bincount(identities[:,0],minlength=len(pts)))
    return Regions(xyz,vertices,region_id,np.array([x.mean(0) for x in pts]).reshape(-1,3),
                  np.array([x.min(0) for x in pts]).reshape(-1,3),np.array([x.max(0) for x in pts]).reshape(-1,3),
                  covariance,orientation,np.array([probability[i].mean(0) for i in vertices]).reshape(-1,5),
                  np.array(part,dtype=int),np.array([probability[i,k].mean() for i,k in zip(vertices,part)]),
                  np.array([np.quantile(probability[i,k],[.1,.5,.9]) for i,k in zip(vertices,part)]).reshape(-1,3),
                  sizes,np.array(parent,dtype=int),
                  [x[np.linspace(0,len(x)-1,min(len(x),24),dtype=int)] for x in pts],*count)


def profile(reg, pars, cfg):
    step=cfg["profile_bin_mm"]
    if not len(reg.center):
        return np.empty(0),np.empty((5,0)),np.empty(0)
    x=reg.center[:,0]
    start=x.min()-4*pars["smooth"]
    bins=np.arange(start,x.max()+4*pars["smooth"]+step,step)
    rid=np.argmin(np.abs(x[:,None]-bins),axis=1)
    scale=np.sqrt(np.minimum(reg.size,48)/48.)
    weights=reg.quality*scale
    parent_total=np.bincount(reg.parent,weights=weights)
    weights=weights/parent_total[reg.parent].clip(1.)
    curve=np.zeros((5,len(bins)))
    for j,k in enumerate(PARTS):
        ii=reg.part==k
        curve[j]=gaussian_filter1d(np.bincount(rid[ii],weights=weights[ii],minlength=len(bins)),pars["smooth"]/step)
    curve[-1]=sum(curve[j]*PART_IMPORTANCE[k] for j,k in enumerate(PARTS))
    peaks=find_peaks(curve[-1],distance=cfg["profile_peak_separation_mm"]/step,
                     prominence=pars["prominence"]*curve[-1].max())[0]
    return bins,curve,bins[peaks]


def pair_features(reg):
    i,j=np.triu_indices(len(reg.vertices),1)
    dx=np.abs(reg.center[i]-reg.center[j])
    ext=reg.upper-reg.lower
    overlap=np.maximum(0,np.minimum(reg.upper[i,0],reg.upper[j,0])-np.maximum(reg.lower[i,0],reg.lower[j,0]))
    overlap/=np.minimum(ext[i,0],ext[j,0]).clip(1)
    direction=np.abs(np.sum(reg.direction[i]*reg.direction[j],axis=1))
    gap=np.linalg.norm(np.maximum(0,np.maximum(reg.lower[i]-reg.upper[j],reg.lower[j]-reg.upper[i])),axis=1)
    # A low quantile over sampled surface pairs keeps a near-surface cue without using CT.
    surface=gap.copy()
    for k in np.flatnonzero((dx[:,0]<=45)&(gap<=22)):
        d=distance.cdist(reg.samples[i[k]],reg.samples[j[k]])
        surface[k]=np.quantile(np.r_[d.min(0),d.min(1)],.2)
    geom=np.column_stack((dx,np.linalg.norm(dx,axis=1),gap,surface,overlap,direction,
                          np.abs(np.log(reg.size[i]/reg.size[j])),
                          np.abs(ext[i]-ext[j]),np.minimum(reg.quality[i],reg.quality[j])))
    sem=np.column_stack((reg.probability[i]+reg.probability[j],np.abs(reg.probability[i]-reg.probability[j])))
    return i,j,geom,sem


def pair_scores(reg, feature, prior, learned=None):
    i,j,x,s=feature
    a=np.minimum(reg.part[i],reg.part[j])
    b=np.maximum(reg.part[i],reg.part[j])
    width=np.array([prior["part_width"].get(f"{p}/{q}",prior["default_width"]) for p,q in zip(a,b)]).reshape(-1,3)
    w=np.column_stack((np.maximum(width[:,0],4),np.maximum(width[:,1],12),np.maximum(width[:,2],6)))
    real=np.exp(-.5*np.sum((x[:,:3]/w)**2*[1.,.55,.65],axis=1))
    score=2*real-1
    if learned is not None:
        features=np.column_stack((x,s)) if learned["semantic"] else x
        logit=((features-np.array(learned["mean"]))/learned["scale"])@learned["coefficients"]+learned["intercept"]
        score=np.tanh(logit/2)
    scores=np.eye(len(reg.vertices))
    scores[i,j]=scores[j,i]=score
    return scores


def assign_regions(reg, seeds, affinity, prior, pars, arm):
    n,m=len(reg.center),len(seeds)
    chosen=np.full(n,-1,dtype=int)
    confidence=np.zeros(n,dtype=float)
    rank=np.full((n,m),-np.inf)
    if not m:
        return chosen,confidence,rank
    longitudinal=reg.center[:,0].copy()
    if arm!="G1":
        longitudinal-=np.array([prior["offset"].get(str(p),0.) for p in reg.part])
    delta=np.abs(longitudinal[:,None]-seeds)
    unary=1-delta/pars["search"]
    count=np.minimum(reg.size,48)
    # Process strong unambiguous proposals first. Check every current member for a veto.
    index=np.argsort(-(unary.max(1)+.35*reg.quality+.15*count/48),kind="stable")
    for q in index:
        rank[q]=unary[q]
        for c in np.flatnonzero(delta[q]<=pars["search"]):
            members=np.flatnonzero(chosen==c)
            if len(members) and arm!="G1":
                edges=affinity[q,members]
                rank[q,c]+= .46*np.average(edges,weights=count[members])
                if edges.min()<pars["veto"]:
                    rank[q,c]=-np.inf
        rank[q,delta[q]>pars["search"]]=-np.inf
        best=int(rank[q].argmax())
        second=np.max(np.delete(rank[q],best),initial=0.)
        margin=rank[q,best]-max(second,0.)
        if margin>=pars["margin"]:
            chosen[q],confidence[q]=best,np.clip(margin*reg.quality[q],0,1)
    return chosen,confidence,rank


def corrections(reg, labels, affinity, pars, cfg):
    final=labels.copy()
    changes=[]
    minimum=cfg["minimum_instance_vertices"]
    scale=pars["search"]
    for k in np.unique(labels[labels>=0]):
        ids=np.flatnonzero(labels==k)
        xx=reg.center[ids,0]
        ix=np.argsort(xx,kind="stable")
        for cut in np.argsort(-np.diff(xx[ix])):
            a,b=ids[ix[:cut+1]],ids[ix[cut+1:]]
            gap=float(np.min(reg.center[b,0])-np.max(reg.center[a,0]))
            q=affinity[np.ix_(a,b)]
            if gap>=.30*scale and min(reg.size[a].sum(),reg.size[b].sum())>=minimum and np.mean(q)<-.15:
                new=int(final.max()+1)
                final[b]=new
                changes.append({"kind":"split","old":int(k),"new":new,"regions":b.tolist(),"gap_mm":gap,
                                "mean_cross_score":float(np.mean(q))})
                break
    for a in np.unique(final[final>=0]):
        for b in np.unique(final[final>a]):
            ii,jj=np.flatnonzero(final==a),np.flatnonzero(final==b)
            if not len(ii) or not len(jj):
                continue
            q=affinity[np.ix_(ii,jj)]
            centers=abs(reg.center[ii,0].mean()-reg.center[jj,0].mean())
            if centers<=.60*scale and q.mean()>.42 and q.min()>pars["veto"]:
                final[jj]=a
                changes.append({"kind":"merge","old":int(b),"new":int(a),"regions":jj.tolist(),
                                "mean_cross_score":float(q.mean())})
    return final,changes


def point_labels(reg, labels, confidence, mask, min_points, refine=False, point_part=None):
    p=np.full(len(reg.xyz),-1,dtype=np.int16)
    conf=np.zeros(len(p),dtype=np.float32)
    for k in np.unique(labels[labels>=0]):
        ids=np.flatnonzero(labels==k)
        if reg.size[ids].sum()<min_points:
            continue
        for q in ids:
            p[reg.vertices[q]]=k
            conf[reg.vertices[q]]=confidence[q]
    refined=np.zeros(len(p),bool)
    if refine:
        assigned=np.flatnonzero(p>=0)
        queries=np.flatnonzero(mask&(reg.point_region<0))
        if len(assigned)>=3 and len(queries):
            ds,index=cKDTree(reg.xyz[assigned]).query(reg.xyz[queries],k=3,distance_upper_bound=3.)
            good=np.isfinite(ds).all(1)
            queries=queries[good]
            neighbors=assigned[index[good]]
            same=(p[neighbors]==p[neighbors[:,[0]]]).all(1)
            same&=(point_part[neighbors]==point_part[queries,None]).all(1)
            refined[queries[same]]=True
            p[queries[same]]=p[neighbors[same,0]]
            conf[queries[same]]=.5*np.min(conf[neighbors[same]],axis=1)
    return p,conf,refined


def decode(reg, feature, probability, mask, prior, pars, cfg, arm, learned=None):
    bins,curve,seeds=profile(reg,pars,cfg)
    affinity=pair_scores(reg,feature,prior,learned)
    initial,confidence,rank=assign_regions(reg,seeds,affinity,prior,pars,arm)
    labels,changes=(initial,[]) if arm in ("G1","G2") else corrections(reg,initial,affinity,pars,cfg)
    p,c,refined=point_labels(reg,labels,confidence,mask,cfg["minimum_instance_vertices"],arm in ("G3","L1"),probability.argmax(1))
    return {"instance":p,"confidence":c,"initial":initial,"regions":labels,"rank":rank,"affinity":affinity,
            "bins":bins,"profile":curve,"peaks":seeds,"changes":changes,"refined":refined}
