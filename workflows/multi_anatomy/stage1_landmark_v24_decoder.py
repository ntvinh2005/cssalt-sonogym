"""Bounded measured-only alternatives to the archived G0 memberships."""

import numpy as np
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist

from .stage1_landmark_v91_decoder import decode


def trace_g0(pred,cfg,factor):
    trace = {}
    result = decode(pred["xyz_mm"],pred["probability"],cfg,factor,embedding=pred["embedding"],trace=trace)
    for k,v in result.items():
        np.testing.assert_array_equal(v,pred[k],err_msg=f"Archived V91 G0 {k} differs")
    np.testing.assert_array_equal(trace["routing"]=="accepted",pred["membership"]>=0)
    return trace


def spatial_components(xyz,radius):
    if not len(xyz):
        return np.empty(0,dtype=int)
    tree = cKDTree(xyz)
    adjacency = tree.sparse_distance_matrix(tree,radius,output_type="coo_matrix")
    return connected_components(adjacency,directed=False,return_labels=True)[1]


def scaled_embedding(pred,cfg,factor,part):
    scale = np.array(cfg["bandwidth_mm"][part])*factor
    return pred["embedding"]*cfg["m1_units_to_mm"]/np.r_[scale,np.repeat(np.exp(np.log(scale).mean()),5)]


def split_proposals(pred,trace,g0,factor,cfg,mode):
    member = pred["membership"]
    xyz = pred["xyz_mm"]
    proposals = []
    for group in np.unique(member[member>=0]):
        ids = np.flatnonzero(member==group)
        if len(ids) < 2*cfg["decoder_minimum_split"]:
            continue
        sem = int(pred["semantic"][ids[0]])
        emb = scaled_embedding(pred,g0,factor,sem)[ids]
        split = spatial_components(xyz[ids],cfg["spatial_connectivity_mm"]) if mode=="G1" else trace["basin_id"][ids]
        unique,counts = np.unique(split,return_counts=True)
        order = np.argsort(-counts,kind="stable")
        if len(order)<2:
            continue
        major = [split==q for q in unique[order[:2]]]
        support = counts[order[:2]]
        if (support.min()<cfg["decoder_minimum_split"] or support.min()/len(ids)<cfg["minimum_split_fraction"] or
                support.sum()/len(ids)<.80):
            continue
        centers = np.stack([np.median(xyz[ids[m]],axis=0) for m in major])
        gap = float(np.linalg.norm(centers[0]-centers[1]))
        if gap<cfg["minimum_split_center_mm"]:
            continue
        center = np.stack([np.median(emb[m],axis=0) for m in major])
        spread = max(np.median(np.linalg.norm(emb[m]-c,axis=1)) for m,c in zip(major,center,strict=True))
        ratio = np.linalg.norm(center[0]-center[1])/max(spread,1e-9)
        if mode=="G2" and ratio<cfg["minimum_split_embedding_diameter_ratio"]:
            continue
        # Preserve every point and the two measured large components. Resolve residual
        # fragments by proximity to their physical or embedding medoid.
        where = cdist(xyz[ids],centers).argmin(1) if mode=="G1" else cdist(emb,center).argmin(1)
        where[major[0]],where[major[1]] = 0,1
        proposals.append({"group":int(group),"second":ids[where==1],"gap_mm":gap,"embedding_ratio":float(ratio),
                          "count":len(ids),"two_core_support":support})
    return sorted(proposals,key=lambda q:(-q["gap_mm"],q["group"]))


def splitting(pred,trace,g0,factor,cfg,mode):
    output = pred["membership"].copy()
    current = len(np.unique(output[output>=0]))
    limit = min(cfg["maximum_splits_per_scene"],max(1,int(current*cfg["maximum_cluster_growth_fraction"])))
    proposals = split_proposals(pred,trace,g0,factor,cfg,mode)[:limit]
    start = int(output.max())+1
    for i,p in enumerate(proposals):
        output[p["second"]] = start+i
    return output,proposals


def recovery(pred,g0,factor,membership,cfg):
    xyz = pred["xyz_mm"]
    semantics = pred["semantic"]
    confident = pred["probability"].max(1)>=cfg["recovery_probability"]
    result = membership.copy()
    attempts = []
    for part in range(3):
        known = np.flatnonzero((membership>=0)&(semantics==part))
        missing = np.flatnonzero((membership<0)&(semantics==part)&confident)
        if not len(known) or not len(missing):
            continue
        physical = cKDTree(xyz[known])
        neighbors = physical.query_ball_point(xyz[missing],cfg["recovery_radius_mm"])
        emb = scaled_embedding(pred,g0,factor,part)
        for i,local in zip(missing,neighbors,strict=True):
            if len(local)<cfg["recovery_neighbors"]:
                continue
            at = known[local]
            d = np.linalg.norm(emb[at]-emb[i],axis=1)
            support = at[d<=cfg["recovery_embedding_radius"]]
            if len(support)<cfg["recovery_neighbors"] or len(np.unique(membership[support]))!=1:
                continue
            attempts.append((float(d.min()),int(i),int(membership[support[0]])))
    cap = int(len(result)*cfg["maximum_recovery_fraction"])
    changes = sorted(attempts)[:cap]
    for _,i,group in changes:
        result[i] = group
    return result,changes
