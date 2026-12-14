"""Regularized anatomical frames and measured, non-overlapping local units."""

from dataclasses import dataclass

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist

# Same cranial, patient-right and posterior axes as the registered V132 route.
AXIS = np.array([-1., 1., 1.])


def unit_vector(x):
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


@dataclass
class Frame:
    focus: float
    width: float
    coefficient: np.ndarray
    uncertainty: float
    support: np.ndarray
    basis: np.ndarray
    origin: np.ndarray
    source: str

    def interpolate(self, s):
        t = np.clip((s-self.focus)/self.width, -1., 1.)
        v = np.column_stack((np.ones_like(t), t, t**2))
        slope = np.column_stack((np.zeros_like(t), np.ones_like(t), 2*t))/self.width
        curve = v @ self.coefficient + (s-np.clip(s,self.focus-self.width,self.focus+self.width))[:,None]*(slope @ self.coefficient)
        return np.column_stack((s,curve)), unit_vector(np.column_stack((np.ones_like(t),slope @ self.coefficient)))

    def project(self, world):
        xyz = (world-self.origin) @ self.basis.T
        s = xyz[:, 0].copy()
        for _ in range(3):
            center, tangent = self.interpolate(s)
            s += np.clip(np.sum((xyz-center)*tangent,axis=1)*tangent[:,0], -10., 10.)
        center, tangent = self.interpolate(s)
        right = unit_vector(np.array([0.,1.,0.])-tangent*tangent[:,1,None])
        posterior = np.array([0.,0.,1.])-tangent*tangent[:,2,None]-right*right[:,2,None]
        posterior = unit_vector(posterior)
        delta = xyz-center
        distance = np.min(abs(s[:,None]-self.support[None,:]),axis=1) if len(self.support) else np.full(len(s),100.)
        uncertainty = self.uncertainty + np.minimum(12., distance*.10)
        u = np.column_stack((s, np.sum(delta*right,axis=1), np.sum(delta*posterior,axis=1)))
        return u, uncertainty

    def describe(self, limits):
        s = np.linspace(*limits, 17)
        center, tangent = self.interpolate(s)
        right = unit_vector(np.array([0.,1.,0.])-tangent*tangent[:,1,None])
        posterior = unit_vector(np.array([0.,0.,1.])-tangent*tangent[:,2,None]-right*right[:,2,None])
        return {"source":self.source,"points":center @ self.basis+self.origin,"tangent":tangent @ self.basis,
                "right":right @ self.basis,"posterior":posterior @ self.basis,
                "uncertainty_mm":self.uncertainty,"support_axial_mm":self.support}


def fit_frame(xyz, rows, anchors, cfg, *, bilateral=False, basis=None, origin=None, depth_offsets=None):
    basis = np.diag(AXIS) if basis is None else np.asarray(basis)
    origin = np.zeros(3) if origin is None else np.asarray(origin)
    xyz = (xyz-origin) @ basis.T
    centers = np.array([np.median(xyz[r["vertices"]],axis=0) for r in rows]).reshape(-1,3)
    is_sp = np.array([r["part"]==2 and r["point_count"]>=cfg["min_sp_points"] and
                      r["confidence"][1]>=.7 and len(r["lanes"])>=2 for r in rows],bool)
    points = list(centers[is_sp])
    weights = [1.]*len(points)
    kinds = ["SP"]*len(points)
    for a in anchors:
        ix = np.array(a.get("vertices",[]), dtype=int)
        if a["valid"] and a.get("confidence",0)>=.8 and len(ix)>=20:
            sac = np.median(xyz[ix],axis=0)
            # The Sacrum supports transverse origin. Its depth does not set lumbar SP depth.
            sac[2] = np.median(centers[is_sp,2]) if is_sp.any() else np.median(xyz[:,2])
            points.append(sac)
            weights.append(.65)
            kinds.append("Sacrum")
            break
    if bilateral and points:
        lo,hi = cfg["bilateral_range_mm"]
        guide = np.asarray(points)
        for part in (0,1):
            a = np.array([i for i,r in enumerate(rows) if r["part"]==part and r["point_count"]>=20
                          and r["confidence"][1]>=.7 and len(r["lanes"])>=2],int)
            if not len(a):
                continue
            c = centers[a]
            midpoint = guide[np.argmin(abs(c[:,0,None]-guide[:,0]),axis=1),1]
            l,r = c[c[:,1]<midpoint-5],c[c[:,1]>midpoint+5]
            if not (len(l) and len(r)):
                continue
            delta = abs(l[:,None,:]-r[None,:,:])
            valid = ((delta[:,:,1]>=lo)&(delta[:,:,1]<=hi)&(delta[:,:,0]<=cfg["pair_axial_mm"])
                     &(delta[:,:,2]<=cfg["pair_depth_mm"]))
            cost = np.where(valid,delta[:,:,0]+.5*delta[:,:,2],np.inf)
            for i,j in enumerate(cost.argmin(axis=1)):
                if np.isfinite(cost[i,j]) and cost[:,j].argmin()==i:
                    p = (l[i]+r[j])/2
                    offset = (depth_offsets or {}).get(str(part), [0.,0.])
                    p[[0,2]] -= offset
                    k = np.argmin(abs(p[0]-guide[:,0]))
                    if abs(p[1]-guide[k,1])<=10.:
                        points.append(p)
                        weights.append(.42)
                        kinds.append("bilateral")
    focus = float(np.median(xyz[:,0]))
    span = max(float(np.ptp(xyz[:,0])/2), 15.)
    if not points or not np.allclose(basis @ basis.T, np.eye(3), atol=1e-6):
        coefficient = np.vstack((np.median(xyz[:,1:],axis=0),np.zeros((2,2))))
        return Frame(focus,span,coefficient,np.inf,np.array([]),basis,origin,"orientation or center unavailable")
    p = np.asarray(points)
    focus = float(np.median(p[:,0]))
    span = max(float(np.max(abs(p[:,0]-focus))),15.)
    t = (p[:,0]-focus)/span
    v = np.column_stack((np.ones(len(p)), t, t**2))
    dated = p[np.asarray(kinds)!="Sacrum",0]
    terms = 3 if len(dated)>=4 and np.ptp(dated)>=45 else 2 if len(dated)>=2 and np.ptp(dated)>=15 else 1
    v = v[:,:terms]
    coefficient = np.zeros((3,2))
    w = np.asarray(weights)
    for axis in range(2):
        base = w.copy()
        if axis==1:
            base[np.asarray(kinds)=="Sacrum"] *= .05
        effective = base
        for _ in range(4):
            reg = np.diag([1e-8,.3,cfg["curvature_penalty"]])[:terms,:terms]
            a = np.linalg.solve(v.T @ (v*effective[:,None])+reg,v.T @ (effective*p[:,axis+1]))
            effective = base*np.minimum(1.,cfg["huber_mm"]/np.maximum(abs(p[:,axis+1]-v@a),1e-6))
        coefficient[:terms,axis] = a
    slope = np.max(abs(coefficient[1]+np.array([-2,2])[:,None]*coefficient[2]),axis=0)/span
    coefficient[1:] *= np.minimum(1.,cfg["maximum_slope"]/np.maximum(slope,1e-6))
    sigma = max(cfg["floor_mm"],1.48*np.median(abs(p[:,1]-v@coefficient[:terms,0])))
    if len(dated)<2:
        sigma += 6.
    return Frame(focus,span,coefficient,sigma,p[:,0],basis,origin,
                 f"{('constant','linear','quadratic')[terms-1]} / {','.join(sorted(set(kinds)))}")


def side_labels(part, local, uncertainty):
    side = np.full(len(part),-1,np.int8)
    valid = np.isin(part,(0,1)) & (abs(local[:,1])>uncertainty)
    side[valid] = (local[valid,1]>0).astype(np.int8)
    side[part==2] = 2
    return side


def coherent_groups(ids, xyz, embedding, cfg):
    if len(ids)<2*cfg["min_points"]:
        return [ids]
    ij = cKDTree(xyz[ids]).query_pairs(cfg["link_mm"],output_type="ndarray")
    if not len(ij):
        return [ids]
    e = np.linalg.norm(embedding[ids[ij[:,0]]]-embedding[ids[ij[:,1]]],axis=1)
    ij = ij[e <= cfg["embedding_radius"]]
    graph = coo_matrix((np.ones(len(ij)),(ij[:,0],ij[:,1])),shape=(len(ids),len(ids))).tocsr()
    _, c = connected_components(graph,directed=False)
    groups = sorted((ids[c==i] for i in np.unique(c)),key=lambda x:(-len(x),x[0]))
    return groups


def partition(pred, xyz, sides, cfg):
    """Revise only well-supported parents and retain a complete vertex partition."""
    member, embedding = pred["membership"], pred["embedding"]
    part = pred["semantic"]
    groups = []
    for parent in np.unique(member[member>=0]):
        ids = np.flatnonzero(member==parent)
        minimum = max(cfg["min_points"],len(ids)*cfg["minimum_split_fraction"])
        anchored = [ids[sides[ids]==s] for s in (0,1)]
        if min(map(len, anchored)) >= minimum:
            remaining = ids[~np.isin(ids,np.concatenate(anchored))]
            pieces = [*anchored,remaining] if len(remaining) else anchored
        else:
            pieces = coherent_groups(ids,xyz,embedding,cfg)
            supported = [p for p in pieces if len(p)>=minimum]
            if len(supported)<2 or len(supported)>cfg["max_parent_pieces"]:
                pieces = [ids]
            else:
                remaining = ids[~np.isin(ids,np.concatenate(supported))]
                pieces = [*supported,remaining] if len(remaining) and len(supported)<cfg["max_parent_pieces"] else (
                    supported if not len(remaining) else [ids])
        groups.extend((int(parent), piece) for piece in pieces)
    # Unadmitted points remain explicit non-seed units and must pass the recovery test.
    missing = np.flatnonzero(member<0)
    voxel = np.floor((xyz[missing]-xyz.min(axis=0)) / cfg["link_mm"]).astype(int)
    keys = np.column_stack((voxel,part[missing]))
    _, key = np.unique(keys,axis=0,return_inverse=True)
    order = np.argsort(key,kind="stable")
    bounds = np.flatnonzero(np.diff(key[order]))+1
    groups.extend((-1,piece) for piece in np.split(missing[order],bounds) if len(piece))
    index = np.full(len(part),-1,int)
    for i,(_,ids) in enumerate(groups):
        if (index[ids]>=0).any():
            raise ValueError("Measured vertex has multiple local units")
        index[ids] = i
    assert (index>=0).all()
    return groups,index


def frozen_context(pred, groups, xyz, side, cfg):
    """One-pass transfer to a unique nearby frozen instance, with a Sacrum veto."""
    p = pred["probability"]
    e = pred["embedding"]
    centers = np.array([np.median(e[ids],axis=0) for _,ids in groups])
    member = pred["membership"]
    parents = np.unique(member[member>=0])
    if not len(parents):
        return {}
    assigned = [np.flatnonzero(member==i) for i in parents]
    family = np.array([pred["semantic"][ids[0]] for ids in assigned])
    emb = np.array([np.median(e[ids],axis=0) for ids in assigned])
    d_emb = cdist(centers,emb)
    trees = [cKDTree(xyz[ids]) for ids in assigned]
    sac = xyz[(p[:,3]>=.9)]
    sac_tree = cKDTree(sac) if len(sac) else None
    moves = {}
    for j,(source,ids) in enumerate(groups):
        if len(ids) < cfg["min_points"]:
            continue
        mean = p[ids].mean(axis=0)
        label = int(pred["semantic"][ids[0]])
        allowed = (mean[family]>=cfg["alternative_minimum"]) & (mean[family]>=cfg["alternative_ratio"]*mean.max())
        eligible = np.flatnonzero(allowed & (d_emb[j]<=cfg["embedding_radius"]))
        if source>=0:
            eligible = eligible[(family[eligible]!=label)&(family[eligible]<2)&(label<2)]
            if not len(eligible) or mean[label]>.68:
                continue
        elif label==3 and (mean[:3].sum()<=mean[3]+.1 or sac_tree is None or
                           np.median(sac_tree.query(xyz[ids])[0])<=4.):
            continue
        distances = sorted((float(np.median(trees[k].query(xyz[ids])[0])),k) for k in eligible)
        if not distances or distances[0][0]>cfg["link_mm"]:
            continue
        dist,k = distances[0]
        if len(distances)>1 and distances[1][0]-dist < cfg["neighbor_margin_mm"]:
            continue
        if source>=0:
            # A frozen member includes this unit's vertices. Compare only external parent support.
            other = np.setdiff1d(assigned[int(np.searchsorted(parents,source))],ids)
            if len(other) and np.median(cKDTree(xyz[other]).query(xyz[ids])[0])<=dist+cfg["neighbor_margin_mm"]:
                continue
        predicted = side[ids]
        siblings = side[assigned[k]]
        if ((predicted==0).mean()>.75 and (siblings==1).mean()>.75 or
            (predicted==1).mean()>.75 and (siblings==0).mean()>.75):
            continue
        moves[j] = {"target":int(parents[k]),"part":int(family[k]),"distance_mm":dist,
                    "embedding_distance":float(d_emb[j,k])}
    return moves
