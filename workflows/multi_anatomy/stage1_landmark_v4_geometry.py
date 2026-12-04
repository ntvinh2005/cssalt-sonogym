"""Estimate a spinal frame and anonymous instances from measured geometry."""

from itertools import combinations

import numpy as np
from scipy.special import expit
from scipy.spatial import cKDTree

from .stage1_landmark_v3_oracle import distinct


def local_frame(xyz, basis):
    origin=np.mean(xyz.astype(np.float64),axis=0)
    return (xyz-origin)@basis.T, origin


def sections(points, lanes, cfg):
    width=cfg["section_width_mm"]
    longitudinal=points[:,1]
    station=np.floor((longitudinal-longitudinal.min())/width+1e-7).astype(int)
    rows=[]
    for bin_id in np.unique(station):
        ix=np.flatnonzero(station==bin_id)
        count=len(np.unique(lanes[ix]))
        if count<cfg["section_minimum_lanes"] or len(ix)<8:
            continue
        lo,hi=np.quantile(points[ix,0],[.10,.90])
        rows.append({"station":int(bin_id),"vertices":ix,"width_mm":float(hi-lo),"lanes":count,
                     "center":np.array([(hi+lo)*.5,np.median(longitudinal[ix]),np.quantile(points[ix,2],.85)])})
    return rows


def part_regions(points, probabilities, frames, lanes, cfg):
    tree=cKDTree(points)
    result={}
    for i,name in enumerate(("TP","SAP","SP")):
        mask=probabilities[:,i]>=cfg["part_probability"]
        allowed=np.flatnonzero(mask)
        found=[]
        if len(allowed):
            candidates=distinct(probabilities[allowed,i],points[allowed],cKDTree(points[allowed]),
                                cfg["part_proposal_radius_mm"],cfg["part_candidate_limit"])
            for j in allowed[candidates]:
                neighborhood=np.array(tree.query_ball_point(points[j],cfg["sp_neighborhood_mm"]),int)
                members=neighborhood[mask[neighborhood]]
                support=len(np.unique(frames[members]))
                if support<cfg["part_minimum_frames"]:
                    continue
                found.append({"index":int(j),"score":float(probabilities[j,i]),"point_count":len(members),
                              "frames":support,"lanes":len(np.unique(lanes[members]))})
        result[name]=found
    return result


def sp_proposals(points, probs, frames, lanes, profiles, cfg):
    if not profiles:
        return []
    centers=np.array([r["center"] for r in profiles])
    change=np.argsort(centers[:,1])
    centers=centers[change]
    half_width=np.interp(points[:,1],centers[:,1],np.array([r["width_mm"] for r in profiles])[change])
    center_x=np.interp(points[:,1],centers[:,1],centers[:,0])
    surface_z=np.interp(points[:,1],centers[:,1],centers[:,2])
    mask=(probs[:,2]>=cfg["sp_probability"]) & (probs.argmax(1)==2)
    central=np.abs(points[:,0]-center_x)<=cfg["sp_maximum_lateral_fraction"]*half_width
    posterior=np.clip((points[:,2]-surface_z)/10.,-1,1)
    score=.7*probs[:,2]+.3*posterior
    candidates=np.flatnonzero(mask&central)
    order=candidates[np.argsort(-score[candidates],kind="stable")]
    tree=cKDTree(points)
    chosen=[]
    for index in order:
        s=points[index,1]
        if any(abs(s-x["point"][1])<cfg["sp_longitudinal_separation_mm"] for x in chosen):
            continue
        cluster=np.array(tree.query_ball_point(points[index],cfg["sp_neighborhood_mm"]),int)
        support=cluster[mask[cluster]]
        n_frames=len(np.unique(frames[support]))
        n_lanes=len(np.unique(lanes[support]))
        if n_frames<cfg["sp_minimum_frames"] or n_lanes<cfg["sp_minimum_lanes"]:
            continue
        chosen.append({"index":int(index),"point":points[index].tolist(),"frames":n_frames,"lanes":n_lanes,
                       "support_points":len(support),"score":float(score[index])})
    return sorted(chosen,key=lambda row:row["point"][1])


def fit_line(points, cfg):
    points=np.asarray(points)
    if len(points)<2:
        return None
    s=points[:,1]
    span=cfg["midline_minimum_span_mm"]
    limit=cfg["midline_maximum_residual_mm"]
    fit=[]
    for a,b in combinations(range(len(points)),2):
        if abs(s[b]-s[a])<span:
            continue
        lateral=(points[b,0]-points[a,0])/(s[b]-s[a])
        if abs(lateral)>.5:
            continue
        d=abs(points[:,0]-(points[a,0]+lateral*(s-s[a])))
        valid=d<=limit
        fit.append((int(valid.sum()),float(np.ptp(s[valid])),float(-np.median(d[valid])),valid))
    if not fit:
        return None
    n,covered,_,keep=max(fit,key=lambda value:value[:3])
    if n<2 or covered<span:
        return None
    a=np.column_stack((np.ones(n),s[keep]))
    beta=np.linalg.lstsq(a,points[keep][:,[0,2]],rcond=None)[0]
    lateral_error=np.abs(points[keep,0]-a@beta[:,0])
    origin=[float(beta[0,0]),0.,float(beta[0,1])]
    tangent=[float(beta[1,0]),1.,float(beta[1,1])]
    uncertainty=float(max(1.5,np.quantile(lateral_error,.9))+(2. if n==2 else 0.))
    return {"origin":origin,"tangent":tangent,"bounds":[float(s[keep].min()),float(s[keep].max())],
            "uncertainty_mm":uncertainty,"inliers":np.flatnonzero(keep).tolist(),"support_span_mm":covered,
            "residual_mm":float(np.median(lateral_error))}


def relative_side(points, line, margin, padding, orientation_known=True):
    if line is None or not orientation_known:
        return np.full(len(points),-1,int), np.full((len(points),3),1/3), np.zeros(len(points),bool), np.full(len(points),np.nan)
    tangent=np.asarray(line["tangent"])
    displacement=points-np.asarray(line["origin"])
    position=displacement@tangent/(tangent@tangent)
    right=np.array([1.,0.,0.])-tangent*tangent[0]/(tangent@tangent)
    right/=np.linalg.norm(right)
    distance=displacement@right
    epsilon=margin+line["uncertainty_mm"]
    scale=max(1.5,line["uncertainty_mm"])
    side_left=expit((-distance-epsilon)/scale)
    side_right=expit((distance-epsilon)/scale)
    probability=np.column_stack((side_left,side_right,1.-side_left-side_right))
    supported=(position>=line["bounds"][0]-padding)&(position<=line["bounds"][1]+padding)
    side=np.where(distance>epsilon,1,np.where(distance<-epsilon,0,2))
    side[~supported]=-1
    probability[~supported]=1/3
    return side, probability, supported, distance


def sacrum_hypothesis(points, probabilities, profiles, cfg):
    if not profiles:
        return None,np.empty(0,int)
    minimum, maximum=np.quantile(points[:,1],[.02,.98])
    caudal=minimum+cfg["anchor_caudal_fraction"]*(maximum-minimum)
    reference=np.quantile([p["width_mm"] for p in profiles],.80)
    broad=[p for p in profiles if p["center"][1]<=caudal and p["lanes"]>=cfg["anchor_minimum_lanes"]
           and p["width_mm"]>=cfg["anchor_width_fraction"]*reference]
    runs=[]
    for p in broad:
        if not runs or p["station"]!=runs[-1][-1]["station"]+1:
            runs.append([])
        runs[-1].append(p)
    runs=[s for s in runs if len(s)>=cfg["anchor_minimum_sections"]]
    if not runs:
        return None,np.empty(0,int)
    first=min(runs,key=lambda s:s[0]["station"])
    ids=np.concatenate([p["vertices"] for p in first])
    # Confirm a connected, measured dorsal surface rather than filling gaps in the section profile.
    dorsal=ids[points[ids,2]>=np.quantile(points[ids,2],.45)]
    from scipy.sparse.csgraph import connected_components

    spatial=cKDTree(points[dorsal]).sparse_distance_matrix(cKDTree(points[dorsal]),4.,output_type="coo_matrix")
    _,comp=connected_components(spatial,directed=False)
    biggest=int(np.bincount(comp).argmax())
    core=dorsal[comp==biggest]
    if len(core)<.35*len(dorsal):
        return None,np.empty(0,int)
    center=points[core].mean(0)
    peak=int(core[np.argmin(np.linalg.norm(points[core]-center,axis=1))])
    return {"representative":peak,"coordinates":points[peak].tolist(),
            "caudal_bound_mm":float(points[core,1].min()),"cranial_bound_mm":float(points[core,1].max()),
            "sections":len(first),"connected_points":len(core),"width_mm":float(np.ptp(points[core,0])),
            "mean_uninterpreted_SP_probability":float(probabilities[core,2].mean()),
            "status":"exploratory broad caudal cortex"},core


def analyze(xyz, probabilities, frames, lanes, basis, cfg):
    points,origin=local_frame(xyz,basis)
    profile=sections(points, lanes, cfg)
    proposals=sp_proposals(points,probabilities,frames,lanes,profile,cfg)
    center=fit_line([x["point"] for x in proposals],cfg)
    simple=fit_line([x["center"] for x in profile if x["width_mm"]>=24],cfg)
    sacrum,anchor_indices=sacrum_hypothesis(points,probabilities,profile,cfg)
    if center is not None:
        for i,p in enumerate(proposals):
            p["used_for_midline"]=i in center["inliers"]
    # Instance hypotheses retain measured SP representatives and their longitudinal order.
    anonymous=[{"index":p["index"],"cranial_mm":p["point"][1],"instance":j+1,"absolute_level":None,
                "regional_evidence":p["support_points"]} for j,p in enumerate(proposals)]
    return {"origin":origin.tolist(),"sp":proposals,"midline":center,"geometry_baseline":simple,
            "sacrum":sacrum,"anonymous_instances":anonymous,"profile":[{"station":r["station"],"width_mm":r["width_mm"],
              "lanes":r["lanes"],"center":r["center"].tolist()} for r in profile]},points,anchor_indices


def sequence_hypotheses(geometry, cfg):
    """Describe observed ordering and explicit reasons to withhold absolute numbers."""
    proposals=geometry["sp"]
    anchor=geometry["sacrum"]
    hypotheses={"relative_vertex_order":[p["index"] for p in proposals],
                "relative_instance_count":len(proposals),"tentative":[],"reasons":[],"counting_candidate":False}
    if anchor is None:
        hypotheses["reasons"].append("no connected caudal cortical proposal")
        return hypotheses
    bound=anchor["cranial_bound_mm"]
    cranial=[p for p in proposals if p["point"][1]>bound]
    hypotheses["tentative"]=[{"vertex":p["index"],"if_consecutive":f"L{5-i}",
                               "if_first_missing":f"L{4-i}"} for i,p in enumerate(cranial[:2])]
    if len(cranial)<3:
        hypotheses["reasons"].append("fewer than three observed cranial SP hypotheses for a spacing consistency check")
        return hypotheses
    centers=np.array([p["point"][1] for p in cranial])
    gaps=np.diff(centers)
    typical=float(np.median(gaps))
    width=cfg["section_width_mm"]
    profile=geometry["profile"]
    before=[p for p in profile if bound-width<=p["center"][1]<=bound]
    after=[p for p in profile if bound<p["center"][1]<=bound+2*width]
    if not before or not after or min(p["width_mm"] for p in after) >= cfg["anchor_width_fraction"]*max(p["width_mm"] for p in before):
        hypotheses["reasons"].append("no measured narrowing across the cranial end of the broad region")
    section=[p["center"][1] for p in profile if bound-width<=p["center"][1]<=centers[1]+width]
    if not section or np.diff(sorted(section)).max(initial=0)>1.5*width:
        hypotheses["reasons"].append("unobserved gap in the axial profile between anchor and second SP")
    if centers[0]-bound>1.75*typical or gaps[0]>1.75*typical:
        hypotheses["reasons"].append("first interval compatible with an unobserved instance")
    hypotheses["counting_candidate"]=not hypotheses["reasons"]
    return hypotheses
