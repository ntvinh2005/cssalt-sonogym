"""Recover observed anatomical order and attach numbers only with transition evidence."""

from collections import defaultdict
from itertools import product

import numpy as np

from .stage1_landmark_v5_evaluate import clusters
from .stage1_landmark_v7 import (
    CLASSES, SEQUENCES, align, consolidate, geometric_side, identity, key_for, midline, region,
)


def robust_anchor(x, p, cfg, v7, *, regions=False):
    idx=np.flatnonzero((p[:,3]>=v7["sacrum_minimum_probability"])&(p.argmax(1)==3))
    step,window=cfg["anchor_bin_mm"],cfg["anchor_window_mm"]
    options=[]
    for ids in clusters(x,idx,v7["region_radius_mm"],v7["sacrum_minimum_vertices"]):
        s=x[ids,0]
        y=x[ids,1]
        centers=np.arange(np.floor(s.min()/step)*step,np.ceil(s.max()/step)*step+step,step)
        profile=[]
        for u in centers:
            local=np.abs(s-u)<=window/2
            v=y[local]
            profile.append((float(u),len(v),float(np.diff(np.quantile(v,[.1,.9]))[0]) if len(v)>=8 else 0.,
                            float(p[ids[local],3].mean()) if local.any() else 0.))
        a=np.asarray(profile)
        count=np.quantile(a[:,1],.80)
        broad=a[:,2]>=max(cfg["anchor_minimum_width_mm"],cfg["anchor_width_fraction"]*np.quantile(a[:,2],.80))
        good=broad&(a[:,1]>=max(12,cfg["anchor_density_fraction"]*count))
        runs=np.split(np.flatnonzero(good),np.flatnonzero(np.diff(np.flatnonzero(good))>1)+1)
        for run in runs:
            if len(run)<3:
                continue
            span=(a[run[0],0]-step/2,a[run[-1],0]+step/2)
            core=ids[(s>=span[0])&(s<=span[1])]
            if len(core)<v7["sacrum_minimum_vertices"]:
                continue
            mass=float(np.minimum(a[run,1],count).sum()*np.median(a[run,3]))
            options.append((mass,span,core,ids,profile))
    if not options and not regions:
        return {"vertices":np.empty(0,int),"valid":False,"reason":"insufficient broad continuous sacral support",
                "excluded":idx.tolist(),"profiles":[]}

    def describe(option):
        _,(lo,hi),core,ids,profile=option
        edge=float(np.quantile(x[core,0],.95))
        band=core[x[core,0]>=edge-v7["sacrum_edge_band_mm"]]
        y,z=np.median(x[band,1:],axis=0)
        return {"vertices":core,"valid":True,"reason":"cranial edge of broad measured sacral support",
                "s":edge,"lateral":float(y),"anchor_xyz":[edge,float(y),float(z)],
                "edge_vertices":len(band),"confidence":float(p[core,3].mean()),
                "support_interval_mm":[lo,hi],"profiles":profile,
                "excluded":np.setdiff1d(idx,core).tolist(),"component_vertices":len(ids)}

    if regions:
        return [describe(q) for q in sorted(options,key=lambda q:-q[0])]
    return describe(max(options,key=lambda q:q[0]))


def consensus_anchor(a,b,cfg):
    if not a["valid"] or not b["valid"] or abs(a["s"]-b["s"])>cfg["anchor_consensus_mm"]:
        return {**a,"valid":False,"reason":"R2 and E1 do not support a common sacral edge"}
    center=np.mean([a["anchor_xyz"],b["anchor_xyz"]],axis=0)
    return {**a,"s":float(center[0]),"lateral":float(center[1]),"anchor_xyz":center.tolist(),
            "vertices":np.intersect1d(a["vertices"],b["vertices"]),"reason":"R2 and E1 support nearby sacral edges",
            "edge_disagreement_mm":abs(a["s"]-b["s"])}


def estimate_sides(regions,anchor,v7):
    # A rejected transition does not invalidate the measured lateral centre.
    if "s" in anchor:
        line=midline(regions,{**anchor,"valid":True},v7)
    else:
        sp=[q["position"] for q in regions if q["part"]==2 and q["confidence"]>=.8]
        line=None
        if len(sp)>=3 and np.ptp(np.asarray(sp)[:,0])>=20:
            u,y,_=np.median(sp,axis=0)
            line=midline(regions,{"s":u,"lateral":y,"valid":True},v7)
    return line,[geometric_side(q,line,v7) for q in regions]


def sequences(x,regions,sides,prior,cfg,v7,width):
    grouped=defaultdict(list)
    for i,(q,side) in enumerate(zip(regions,sides)):
        if q["part"]>2:
            continue
        # Unknown side is one source of evidence for this part.
        name=key_for(q["part"],side[0]) or CLASSES[q["part"]]+"_?"
        grouped[name].append(i)
    seq={}
    for name in (*SEQUENCES,"TP_?","SAP_?"):
        groups=consolidate(x,regions,grouped[name],v7)
        obs=[]
        for g in groups:
            part=regions[g[0]]["part"]
            widths=[regions[j]["upper"][0]-regions[j]["lower"][0] for j in g]
            span=max(widths)
            pos=float(np.median([regions[j]["position"][0] for j in g]))-prior["offsets"][str(part)]
            weight=max(regions[j]["confidence"]*min(1.,np.sqrt(len(regions[j]["vertices"])/18))
                       for j in g)
            if width=="hard" and span>26:
                weight=0.
            elif width=="soft":
                weight/=np.sqrt(1+(span/prior["spacing"])**2)
            if name.endswith("?"):
                weight*=.65
            tol=np.hypot(cfg["sequence_tolerance_mm"],min(7.,prior["spread"][str(part)]))
            obs.append({"members":g,"position":pos,"weight":float(weight),"tol":float(tol),
                        "span":float(span),"part":part})
        seq[name]=obs
    return seq


def match_sequence(observations, centers):
    pos=np.array([o["position"] for o in observations])
    w=np.array([o["weight"] for o in observations])
    tol=np.array([o["tol"] for o in observations])
    mapping,weights,score=align(pos,w,centers,tol[:,None])
    return mapping,weights,score


def support(seq,pos):
    return {name:max((o["weight"]*max(0.,1-((o["position"]-pos)/o["tol"])**2)
                      for o in obs),default=0.) for name,obs in seq.items()}


def distinct_votes(name_weights, threshold):
    result={n for n,w in name_weights.items() if w>=threshold}
    # An unknown-side observation cannot duplicate either known side.
    return {n for n in result if not n.endswith("?") or not any(k.startswith(n[:-1]) and k!=n for k in result)}


def align_from_primary(seq, primary, spacing, cfg):
    minimum=cfg["minimum_spacing_fraction"]*spacing
    positions=[]; scores=[]
    for n,obs in seq.items():
        for o in obs:
            if o["weight"]<=0:
                continue
            w=support(seq,o["position"])
            votes=distinct_votes(w,.36)
            standalone=bool(o["weight"]>=.70 and o["span"]<spacing*.75)
            if len(votes)<2 and not standalone:
                continue
            evidence=sum(w[k] for k in votes)
            positions.append(o["position"])
            scores.append(.46*evidence+.36*w[primary]+.21*o["weight"]-.45)
    if not positions:
        return np.empty(0),{},0.
    order=np.argsort(positions,kind="stable")
    x=np.asarray(positions)[order]
    row=np.asarray(scores)[order]
    best=row.copy()
    predecessor=np.full(len(x),-1)
    for j in range(len(x)):
        d=x[j]-x[:j]
        valid=np.flatnonzero(d>=minimum)
        if not len(valid):
            continue
        steps=d[valid]/spacing
        residual=np.abs(steps-np.maximum(1,np.rint(steps)))
        values=best[valid]-cfg["spacing_penalty"]*(2*residual+np.maximum(0,steps-1.3))
        k=int(values.argmax())
        if values[k]>0:
            best[j]+=values[k]
            predecessor[j]=valid[k]
    j=int(best.argmax())
    if best[j]<=0:
        return np.empty(0),{},0.
    path=[]
    while j>=0:
        path.append(x[j])
        j=predecessor[j]
    pos=np.array(path[::-1])
    for _ in range(2):
        matches={n:match_sequence(obs,pos) for n,obs in seq.items()}
        target=pos.copy()
        for k in range(len(pos)):
            votes=[(obs[i]["position"],weights[i,k]) for n,obs in seq.items()
                   for i,j in matches[n][0].items() if j==k for weights in [matches[n][1]]
                   if weights[i,k]>=.28]
            if votes:
                u,w=np.array(votes).T
                target[k]=pos[k]+np.clip(np.average(u,weights=w)-pos[k],-4.,4.)
        if np.all(np.diff(target)>=minimum*.9):
            pos=target
    matches={n:match_sequence(obs,pos) for n,obs in seq.items()}
    ratio=np.diff(pos)/spacing
    irregular=np.abs(ratio-np.maximum(1,np.rint(ratio))).sum()
    support_score=sum(v[2] for v in matches.values())
    score=support_score-.65*len(pos)-.75*irregular
    return pos,matches,float(score)


def relative_fit(seq,spacing,cfg,force_primary=None):
    ordered=[n for n,obs in seq.items() if obs and not n.endswith("?")]
    if force_primary in ordered:
        ordered=[force_primary]
    if not ordered:
        ordered=[n for n,obs in seq.items() if obs]
    rows=[]
    for name in ordered:
        centers,matched,score=align_from_primary(seq,name,spacing,cfg)
        if len(centers):
            rows.append((name,centers,matched,score))
    rows.sort(key=lambda q:q[3],reverse=True)
    if not rows:
        return None,np.empty(0),{},[]
    name,centers,matched,_=rows[0]
    alternatives=[{"primary":n,"positions":p.tolist(),"score":v} for n,p,_,v in rows]
    return name,centers,matched,alternatives


def numberings(centers, seq, anchor, start, spacing, cfg):
    if not len(centers) or "s" not in anchor or not start:
        return [],False,"no observed sequence and sacral edge overlap for numbering"
    d=float(centers[0]-anchor["s"])
    first_std=start["scale"]
    w=support(seq,centers[0])
    votes=distinct_votes(w,.38)
    first_good=len(votes)>=2
    increments=[]
    for gap in np.diff(centers)/spacing:
        if gap>=1.45:
            center=max(1,min(4,int(np.rint(gap))))
            increments.append(list(range(max(1,center-1),min(4,center+1)+1)))
        else:
            increments.append([1])
    # Only a short lumbar prefix can receive an absolute level.
    checked=increments[:5]
    hypotheses=[]
    for first in (5,4,3):
        off=5-first
        first_error=(d-start["mean"]-off*spacing)/first_std
        for hops in product(*checked):
            offsets=np.r_[0,np.cumsum(hops)]
            ll=np.maximum(0,first-offsets).tolist()+[0]*max(0,len(centers)-len(offsets))
            gap_delta=np.diff(centers)[:len(hops)]/spacing-np.asarray(hops)
            errors=-(gap_delta**2/(2*cfg["gap_uncertainty_fraction"]**2)).sum()
            likelihood=float(errors-.5*first_error**2-.30*off)
            hypotheses.append({"levels":ll,"score":likelihood,"start":first,"steps":list(hops)})
    hypotheses.sort(key=lambda h:h["score"],reverse=True)
    best=hypotheses[0]
    alternative=next((h for h in hypotheses if h["start"]!=best["start"]),None)
    margin=best["score"]-alternative["score"] if alternative else np.inf
    # An omitted L5 remains a competing interpretation. Confirm the measured transition
    # only when the observed first structure is compatible with L5 and two independent cues.
    prev_overlap=d<max(-5.,start["mean"]-1.65*first_std)
    distant=abs(d-start["mean"])>1.65*first_std
    valid=bool(anchor["valid"] and first_good and best["start"]==5 and
               not prev_overlap and not distant and margin>=cfg["numbering_margin"])
    if not anchor["valid"]:
        reason="sacral edge evidence unresolved"
    elif not first_good:
        reason="first position lacks complementary transition support"
    elif prev_overlap or distant:
        reason="first observed position contradicts the fitted transition range"
    elif best["start"]!=5 or margin<cfg["numbering_margin"]:
        reason="competing starting levels"
    else:
        reason="measured edge and independent observations support L5"
    return hypotheses[:8],valid,reason


def split_regions(x,p,regions,centres,seq,prior,cfg):
    out=[]
    if not len(centres):
        return [q.copy() for q in regions]
    spacing=prior["spacing"]; offset=prior["offsets"]["1"]
    anatomical=[]
    for u in centres:
        w=support({n:obs for n,obs in seq.items() if not n.startswith("SAP")},u)
        if len(distinct_votes(w,.35))>=2:
            anatomical.append(u)
    for i,q in enumerate(regions):
        q={**q,"source_region":i}
        if q["part"]!=1 or q["upper"][0]-q["lower"][0]<spacing*.85 or len(anatomical)<2:
            out.append(q)
            continue
        idx=q["vertices"]; longitudinal=x[idx,0]-offset
        relevant=np.array([u for u in anatomical if np.sum(abs(longitudinal-u)<spacing*.35)>=cfg["split_minimum_points"]])
        if len(relevant)<2:
            out.append(q)
            continue
        boundaries=(relevant[1:]+relevant[:-1])/2
        cut=np.digitize(longitudinal,boundaries)
        groups=[idx[cut==j] for j in range(len(relevant))]
        n=max(cfg["split_minimum_points"],cfg["split_minimum_share"]*len(idx))
        strong=[len(ids)>=n and np.median(np.abs(x[ids,0]-offset-u))<spacing*.36
                for ids,u in zip(groups,relevant)]
        if not all(strong):
            out.append(q)
            continue
        out.extend({**region(x,p,1,g,q["parent"]),"source_region":i,"subdivided":True}
                   for g in groups)
    return out


def relative_decode(x,regions,anchor,prior,start,cfg,v7,width="soft",
                    force_primary=None,sides_override=None):
    rr=[q.copy() for q in regions]
    line,sides=estimate_sides(rr,anchor,v7)
    if sides_override is not None:
        sides=sides_override
    seq=sequences(x,rr,sides,prior,cfg,v7,width)
    primary,centers,matches,alternatives=relative_fit(seq,prior["spacing"],cfg,force_primary)
    nums,valid,reason=numberings(centers,seq,anchor,start,prior["spacing"],cfg)
    near=[h for h in nums if h["score"]>=nums[0]["score"]-cfg["numbering_margin"]]
    disposition={}
    traces={}
    for n,obs in seq.items():
        mapping,weights,_=matches.get(n,({},None,0.))
        rows=[]
        for i,o in enumerate(obs):
            k=mapping.get(i)
            margin=float(weights[i,k]-np.max(np.delete(weights[i],k),initial=0.)) if k is not None else 0.
            if margin>=cfg["match_margin"]:
                for j in o["members"]:
                    disposition[j]=(k,margin,n,o["members"])
            rows.append({"regions":o["members"],"position_mm":o["position"],"relative":0 if k is None else k+1,
                         "accepted_level":0,"match_margin":margin})
        traces[n]={"observations":rows,"missing_at_supported_levels":[],"score":matches.get(n,({},None,0.))[2]}
    for i,(q,(side,sc,signed)) in enumerate(zip(rr,sides)):
        part=q["part"]
        assigned=disposition.get(i)
        shifted=q["position"][0]-prior["offsets"].get(str(part),0.)
        if assigned is None and part!=3 and len(centers):
            distances=np.abs(centers-shifted)
            k=int(distances.argmin())
            residual=np.sort(distances)
            closest=abs(x[q["vertices"],0]-prior["offsets"].get(str(part),0.)-centers[k])
            if residual[0]<=8. and (len(centers)==1 or residual[1]-residual[0]>=5.) and np.mean(closest<=13.)>=.65:
                assigned=(k,float(.55*(1-residual[0]/13)),None,[i])
        k,m,n,fr=assigned if assigned is not None else (-1,0.,None,[])
        labels={h["levels"][k] for h in near} if k>=0 else set()
        level=next(iter(labels)) if valid and len(labels)==1 else 0
        status=("sacral semantic region" if part==3 else
                "competing or unsupported observed position" if k<0 else
                "absolute numbering supported" if level else (reason if not valid else "numbering ambiguous beyond a gap"))
        q.update(relative=k+1,level=int(level),side=int(side),side_confidence=sc,signed_mm=signed,
                 identity=identity(part,level,side),status=status,sequence=n,sequence_fragment=fr,
                 alternatives=sorted({identity(part,l,side) for l in labels if l!=level}),
                 level_confidence=float(m*min(1.,max(0.,nums[0]["score"]-nums[1]["score"]))) if level and len(nums)>1 else float(m) if level else 0.,
                 sacrum_relative_mm=float(shifted-anchor.get("s",0.)),relative_confidence=float(m))
    possible=sorted({q["level"] for q in rr if q["level"]},reverse=True)
    for obs in traces.values():
        for v in obs["observations"]:
            v["accepted_level"]=rr[v["regions"][0]]["level"]
        obs["missing_at_supported_levels"]=[j for j in possible if all(v["accepted_level"]!=j for v in obs["observations"])]
    return {"anchor":anchor,"regions":rr,"midline":line,"primary":primary,"sequences":traces,
            "cross_sequence_refinements":[],"transition_supported":valid,"transition_reason":reason,
            "relative_positions_mm":centers.tolist(),"alignment_alternatives":alternatives,
            "numbering_hypotheses":nums,"supported_levels":possible,"L5_support":[],
            "prior_positions_mm":[]},seq
