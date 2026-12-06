"""Measure local shape, surface continuation and scan provenance."""

import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components


def local_surface(x, semantic, radii=(5.,9.)):
    """Estimate unoriented normals and curvature from same-class neighborhoods."""
    surfaces = []
    for radius in radii:
        normals = np.zeros_like(x)
        curvature = np.zeros(len(x))
        planarity = np.zeros(len(x))
        reliable = np.zeros(len(x),bool)
        density = np.zeros(len(x),int)
        for k in range(3):
            ids = np.flatnonzero(semantic==k)
            if not len(ids):
                continue
            points=x[ids]
            distance, nearby = cKDTree(points).query(points, k=min(32,len(points)), distance_upper_bound=radius)
            distance,nearby = distance.reshape(len(points),-1),nearby.reshape(len(points),-1)
            valid = np.isfinite(distance)
            count = valid.sum(axis=1)
            offsets = points[np.minimum(nearby,len(points)-1)]-points[:,None]
            offsets = np.where(valid[:,:,None],offsets,0.)
            offsets -= offsets.sum(axis=1)[:,None]/count[:,None,None]
            v = offsets*valid[:,:,None]
            eigen, vectors = np.linalg.eigh(v.transpose(0,2,1)@v)
            density[ids] = count
            normals[ids] = vectors[:,:,0]
            curvature[ids] = eigen[:,0]/np.maximum(1.e-12,eigen.sum(axis=1))
            planarity[ids] = (eigen[:,1]-eigen[:,0])/np.maximum(1.e-12,eigen[:,2])
            reliable[ids] = (count>=6)&(planarity[ids]>=.15)&(eigen[:,0]<=.55*eigen[:,1])
        surfaces.append({"normal":normals,"curvature":curvature,"planarity":planarity,"reliable":reliable,"density":density})
    return surfaces


def provenance_sets(provenance, memberships, n):
    owners = np.full(n,-1,int)
    for j, at in enumerate(memberships):
        owners[at]=j
    mapping=provenance["map"]
    allocated = np.where(mapping>=0,owners[mapping],-1)
    pairs = np.column_stack([provenance["lane"],provenance["frame"]])
    return [set(map(tuple,pairs[allocated==j])) for j in range(len(memberships))]


def pair_geometry(x, a, b, surfaces):
    u,v = x[a],x[b]
    f,j = cKDTree(v).query(u)
    g,i = cKDTree(u).query(v)
    near = np.r_[f,g]
    extent = np.diff(np.quantile(np.vstack((u,v)),[.1,.9],axis=0),axis=0)[0]
    ua,ub = np.quantile(u,[.1,.9],axis=0)
    va,vb = np.quantile(v,[.1,.9],axis=0)
    center = np.abs(np.median(u,axis=0)-np.median(v,axis=0))
    small = near <= max(np.percentile(near,15),near.min()+1.)
    ia = np.r_[a,a[i]][small]
    ib = np.r_[b[j],b][small]
    feature={"minimum_mm":float(near.min()),"robust_mm":float(np.percentile(near,15)),
             "longitudinal_mm":float(center[0]),"lateral_mm":float(center[1]),"depth_mm":float(center[2]),
             "centroid_mm":float(np.linalg.norm(center)),
             "bbox_overlap_mm":np.maximum(0,np.minimum(ub,vb)-np.maximum(ua,va)).tolist(),
             "combined_extent_mm":extent.tolist(),
             "shape_difference":float(np.linalg.norm(np.log1p(ub-ua)-np.log1p(vb-va)))}
    displacement=x[ib]-x[ia]
    directions=displacement/np.maximum(.001,np.linalg.norm(displacement,axis=1)[:,None])
    for s, surf in enumerate(surfaces):
        good = surf["reliable"][ia]&surf["reliable"][ib]
        a_norm,b_norm=surf["normal"][ia[good]],surf["normal"][ib[good]]
        feature[f"normal_{s}"] = float(np.median(abs(np.sum(a_norm*b_norm,axis=1)))) if good.any() else None
        feature[f"orthogonal_{s}"] = float(np.median(.5*(abs(np.sum(a_norm*directions[good],axis=1))
                                                +abs(np.sum(b_norm*directions[good],axis=1))))) if good.any() else None
        feature[f"curvature_{s}"] = float(np.median(abs(surf["curvature"][ia[good]]-surf["curvature"][ib[good]]))) if good.any() else None
        feature[f"planarity_{s}"] = float(np.median(abs(surf["planarity"][ia[good]]-surf["planarity"][ib[good]]))) if good.any() else None
        feature[f"reliable_fraction_{s}"]=float(good.mean())
    return feature


def provenance_features(a,b):
    u={j for j,_ in a}; v={j for j,_ in b}
    gaps=[]
    for lane in u&v:
        f=np.array(sorted(j for k,j in a if k==lane))
        g=np.array(sorted(j for k,j in b if k==lane))
        k=np.searchsorted(g,f)
        gaps.append(min(np.min(abs(f-g[k.clip(0,len(g)-1)])),
                        np.min(abs(f-g[(k-1).clip(0,len(g)-1)]))))
    closest = int(min(gaps)) if gaps else None
    return {"common_frames":len(a&b), "shared_frame_fraction":len(a&b)/max(1,min(len(a),len(b))),
            "common_lanes":len(u&v), "lane_jaccard":len(u&v)/max(1,len(u|v)),
            "closest_frame_gap":closest}


def graph_components(size, edges):
    sparse=coo_matrix((np.ones(len(edges),bool),(edges[:,0],edges[:,1])),shape=(size,size))
    return connected_components(sparse,directed=False)[1]
