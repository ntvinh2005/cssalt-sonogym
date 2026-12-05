"""Generate vertebral hypothesis positions for the unchanged G2 decoder."""

from dataclasses import replace

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks

from .stage1_landmark_v61_geometry import PARTS, assign_regions, point_labels, profile


def corrected_positions(reg, offsets):
    return reg.center[:,0]-np.array([offsets.get(str(p),0.) for p in reg.part])


def votes(reg, use_extent=False):
    weight=reg.quality*np.sqrt(np.minimum(reg.size,48)/48.)
    if use_extent:
        extent=np.linalg.norm(reg.upper-reg.lower,axis=1)
        weight*=np.clip(extent/8,.5,1)
    return weight/np.bincount(reg.parent,weights=weight)[reg.parent].clip(1.)


def bin_counts(points,bins):
    if not len(bins):
        return np.empty(0)
    ix=np.argmin(np.abs(points[:,None]-bins),axis=1)
    return np.bincount(ix,minlength=len(bins)).astype(float)


def peak_indices(values,pars,cfg):
    if not len(values) or values.max()<=0:
        return np.empty(0,dtype=int)
    return find_peaks(values,distance=cfg["profile_peak_separation_mm"]/cfg["profile_bin_mm"],
                      prominence=pars["prominence"]*values.max())[0]


def raw_profile(points, legacy_bins, pars, cfg, full_range):
    step=cfg["profile_bin_mm"]
    bins=legacy_bins
    if full_range and len(points):
        padding=4*pars["smooth"]
        anchor=bins[0] if len(bins) else 0.
        lo=np.floor((min(points)-padding-anchor)/step)
        hi=np.ceil((max(points)+padding-anchor)/step)
        bins=anchor+step*np.arange(lo,hi+1)
        assert bins[0]<=points.min() and bins[-1]>=points.max()
    if not len(bins):
        return bins,np.empty(0)
    return bins,gaussian_filter1d(bin_counts(points,bins),pars["smooth"]/step)


def part_profile(reg,position,weights,pars,cfg,protocol,spread,tp_sp_only):
    if not len(position):
        return np.empty(0),np.empty((5,0))
    step=cfg["profile_bin_mm"]
    padding=4*(pars["smooth"]+protocol["offset_uncertainty_cap_mm"])
    bins=np.arange(position.min()-padding,position.max()+padding+step,step)
    rows=[]
    for part in PARTS:
        q=reg.part==part
        width=np.hypot(pars["smooth"],min(protocol["offset_uncertainty_cap_mm"],
                                        1.4826*spread[str(part)]))
        rows.append(gaussian_filter1d(counts_weights(position[q],bins,weights[q]),width/step))
    factors=[protocol["tp_primary_weights"][str(p)] if not (p==1 and tp_sp_only) else 0. for p in PARTS]
    curves=np.array(rows)
    return bins,np.vstack((curves,np.array(factors)@curves))


def counts_weights(position,bins,weight):
    ix=np.argmin(np.abs(position[:,None]-bins),axis=1)
    return np.bincount(ix,weights=weight,minlength=len(bins))


def weighted_median(x,w):
    order=np.argsort(x,kind="stable")
    c=np.cumsum(w[order])
    return float(x[order[np.searchsorted(c,c[-1]/2)]])


def confirm_raw(reg,position,weights,bins,density,pars,cfg,protocol):
    ids=peak_indices(density,pars,cfg)
    radius=protocol["peak_confirm_radius_mm"]
    valid=np.isin(reg.part,(0,2))&(reg.size>=protocol["confirmation_minimum_vertices"])
    valid &= reg.quality>=protocol["confirmation_minimum_part_confidence"]
    seeds=[]
    for idx in ids:
        x=bins[idx]
        nearby=np.flatnonzero(valid&(np.abs(position-x)<=radius))
        by_parent={}
        for k in nearby:
            key=reg.parent[k]
            support=weights[k]*protocol["tp_primary_weights"][str(reg.part[k])]*(1-.5*abs(position[k]-x)/radius)
            previous=by_parent.get(key)
            if previous is None or support>previous[1]:
                by_parent[key]=(k,support)
        supporters=np.array([q for q,_ in by_parent.values()],int)
        evidence=np.array([w for _,w in by_parent.values()])
        single=np.any((reg.size[supporters]>=protocol["single_parent_minimum_vertices"])&
                      (reg.quality[supporters]>=protocol["single_parent_minimum_part_confidence"]))
        confirmed=len(supporters)>=2 or single
        estimate=weighted_median(np.r_[x,position[supporters]],np.r_[protocol["density_anchor_weight"],evidence])
        move=protocol["maximum_refinement_mm"]
        final=float(x+np.clip(estimate-x,-move,move))
        seeds.append({"raw_mm":float(x),"position_mm":final,"region_ids":supporters.tolist(),
                      "support_weight":float(evidence.sum()),"confirmed":bool(confirmed),
                      "reason":"independent parent support or strong measured TP/SP" if confirmed
                               else "insufficient measured TP/SP support",
                      "density_height":float(density[idx]/density.max())})
    # Refinement may bring distinct density peaks too close. Keep the supported alternative visible.
    kept=[]
    for q in sorted(seeds,key=lambda a:(-a["support_weight"],-a["density_height"],a["raw_mm"])):
        if not q["confirmed"]:
            continue
        if any(abs(q["position_mm"]-x)<cfg["profile_peak_separation_mm"] for x in kept):
            q["confirmed"]=False
            q["reason"]="competing refined peak within peak separation"
        else:
            kept.append(q["position_mm"])
    return np.array(sorted(kept)),seeds


def generate(reg,mask,pars,cfg,protocol,prior,spread):
    xyz=reg.center[:,0]
    offset=corrected_positions(reg,prior["offset"])
    weights=votes(reg,use_extent=True)
    base,base_curves,base_peaks=profile(reg,pars,cfg)
    h2reg=replace(reg,center=np.column_stack((offset,reg.center[:,1:])))
    b2,c2,p2=profile(h2reg,pars,cfg)
    b3,c3=part_profile(reg,offset,weights,pars,cfg,protocol,spread,False)
    b3a,c3a=part_profile(reg,offset,weights,pars,cfg,protocol,spread,True)
    rawbin,raw=raw_profile(reg.xyz[mask,0],base,pars,cfg,False)
    fullbin,full=raw_profile(reg.xyz[mask,0],base,pars,cfg,True)
    h4,decisions=confirm_raw(reg,offset,weights,fullbin,full,pars,cfg,protocol)

    def pack(bins,curves,peaks,notes=None):
        item={"bins":bins,"curves":curves,"peaks":peaks}
        if notes is None:
            notes=[]
            for s in peaks:
                q=np.flatnonzero(np.abs(offset-s)<=protocol["peak_confirm_radius_mm"])
                notes.append({"raw_mm":float(s),"position_mm":float(s),"region_ids":q.tolist(),"confirmed":True,
                              "reason":"profile peak","support_weight":float(weights[q].sum())})
        item["decisions"]=notes
        return item

    return {"H0":pack(rawbin,raw[None,:],rawbin[peak_indices(raw,pars,cfg)]),
            "H1":pack(base,base_curves,base_peaks),"H2":pack(b2,c2,p2),
            "H3":pack(b3,c3,b3[peak_indices(c3[-1],pars,cfg)]),
            "H4":pack(fullbin,full[None,:],h4,decisions),
            "H0-full-range":pack(fullbin,full[None,:],fullbin[peak_indices(full,pars,cfg)]),
            "H3-TP-SP":pack(b3a,c3a,b3a[peak_indices(c3a[-1],pars,cfg)])},xyz,offset,weights


def assign_peaks(reg, peaks, mask, affinity, prior, pars, cfg):
    groups,confidence,rank=assign_regions(reg,peaks,affinity,prior,pars,"G2")
    point,point_conf,_=point_labels(reg,groups,confidence,mask,cfg["minimum_instance_vertices"])
    return point,point_conf,groups,rank
