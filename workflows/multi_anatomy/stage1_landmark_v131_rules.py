"""Associate frozen anatomical clusters with a bounded set of lumbar sequences."""

import numpy as np

from .stage1_landmark_v13_rules import PARTS, align

FAMILIES={"TP":(0,), "SAP":(1,), "TP-SAP":(0,1), "TP-SAP-SP":(0,1,2)}


def cluster_features(rows, prior, cfg):
    return {
        "u":np.array([r["median"][0]-prior["offset"][r["part"]] for r in rows]),
        "lo":np.array([r["quantiles"][1][0]-prior["offset"][r["part"]] for r in rows]),
        "hi":np.array([r["quantiles"][3][0]-prior["offset"][r["part"]] for r in rows]),
        "width":np.array([r["quantiles"][4][0]-r["quantiles"][0][0] for r in rows]),
        "weight":np.array([np.clip(r["weight"],0,1.25) if r["point_count"]>=cfg["min_points"] else 0. for r in rows]),
        "part":np.array([r["part"] for r in rows],int),
        "side":np.array([{"L":0,"R":1}.get(r["side"],-1) for r in rows],int),
    }


def geometry(grids, q):
    """Keep one primary observation per supported side and retain close duplicates."""
    step=grids[:,1,None]
    centers=grids[:,0,None]+step*np.arange(5)
    delta=np.abs(centers[:,None,:]-q["u"][None,:,None])
    nearest=delta.argmin(axis=2)
    order=np.sort(delta,axis=2)
    plausible=(order[:,:,0] <= .43*step) & (q["weight"]>0)
    within=((q["lo"][None,:,None]-.10*step[:,:,None]<=centers[:,None,:])&
            (q["hi"][None,:,None]+.10*step[:,:,None]>=centers[:,None,:])).sum(axis=2)
    ambiguous=(within>1)&((order[:,:,1]-order[:,:,0]) < .20*step)
    strength=q["weight"]*(1-.66*(order[:,:,0]/(.43*step))**2)
    strength*=np.clip(1-.27*np.maximum(q["width"]/step-.6,0),.38,1.)
    strength=np.where(plausible&~ambiguous,strength,0.)
    selected=np.zeros(strength.shape,dtype=bool)
    evidence=np.zeros((len(grids),3,5))
    representatives=np.full((len(grids),3,5),np.nan)
    for part in range(3):
        part_mask=q["part"]==part
        for slot in range(5):
            eligible=(nearest==slot)&part_mask
            value=np.where(eligible,strength,0.)
            axes=[]
            for side in (-1,0,1) if part<2 else (-1,):
                vv=np.where(q["side"]==side,value,0.) if part<2 else value
                key=vv.argmax(axis=1)
                best=vv[np.arange(len(grids)),key]
                axes.append((key,best))
            if part<2:
                _, left,right=axes
                bilateral=(left[1]>=.34)&(right[1]>=.34)
                coherent=np.abs(q["u"][left[0]]-q["u"][right[0]])<=.34*grids[:,1]
                bilateral &= coherent
            else:
                bilateral=np.zeros(len(grids),dtype=bool)
            winner=np.argmax(np.stack([a[1] for a in axes]),axis=0)
            rank=np.stack([a[0] for a in axes])[winner,np.arange(len(grids))]
            peak=strength[np.arange(len(grids)),rank]
            active=value[np.arange(len(grids)),rank]>0.
            for k in np.flatnonzero(active & ~bilateral):
                selected[k,rank[k]]=True
            if part<2 and bilateral.any():
                sites=np.flatnonzero(bilateral)
                selected[sites,left[0][sites]]=True
                selected[sites,right[0][sites]]=True
                peak=np.where(bilateral,(left[1]+right[1])/2+.24,peak)
            # Limit each level's contribution to one unilateral or bilateral unit.
            evidence[:,part,slot]=np.where(active,peak,0.)
            representatives[:,part,slot]=np.where(active,q["u"][rank],np.nan)
    return centers,nearest,strength,selected,evidence,representatives


def positions_for(k, current, q, rows, families):
    c,slot,w,main,e,_=current
    result=[]
    for p in range(5):
        kinds=[j for j in families if e[k,j,p]>=.30]
        chosen=np.flatnonzero(main[k] & (slot[k]==p) & np.isin(q["part"],kinds))
        if len(chosen):
            result.append({"slot":p,"center":float(c[k,p]),"families":kinds,
                           "members":[rows[i]["id"] for i in chosen],
                           "quality":float(e[k,kinds,p].max()),
                           "bilateral":any((q["part"][chosen]==j).sum()>1 for j in (0,1))})
    return result


def independent(rows,q,prior,cfg):
    """Generate each family without inspecting other families or the sacral edge."""
    results={}
    for part,name in enumerate(PARTS):
        idx=np.flatnonzero((q["part"]==part)&(q["weight"]>=.30))
        if not len(idx):
            results[name]=[]
            continue
        family_rows=[rows[i] for i in idx]
        features={k:v[idx] for k,v in q.items()}
        grid=np.unique(np.array([(u-j*prior["spacing"]*s,prior["spacing"]*s)
                       for u in features["u"] for s in cfg["spacing_scales"] for j in range(5)]),axis=0)
        current=geometry(grid,features)
        scores=current[4][:,part,:].sum(1)-.6*abs(grid[:,1]/prior["spacing"]-1)
        records=[]
        signatures=set()
        for k in np.argsort(-scores,kind="stable"):
            credible=positions_for(k,current,features,family_rows,(part,))
            if not credible:
                continue
            first=credible[0]["slot"]
            sign=tuple((p["slot"]-first,tuple(p["members"])) for p in credible)
            if sign in signatures:
                continue
            signatures.add(sign)
            for p in credible:
                p["slot"]-=first
            records.append({"positions":credible,"spacing":float(grid[k,1]),"part":part,
                            "score":float(scores[k]),"duplicates":[]})
            if len(records)>=cfg["max_independent_hypotheses"]:
                break
        results[name]=records
    return results


def score_grids(grid,current,available,anchors,prior,start):
    center,slot,w,main,e,representatives=current
    active=e>=.30
    primary=tuple(i for i in available if i!=2)
    occupancy=active[:,primary].any(axis=1)
    occupied=occupancy.sum(1)
    missing=(~occupancy & (np.cumsum(occupancy,axis=1)>0)
              & (np.cumsum(occupancy[:,::-1],axis=1)[:,::-1]>0)).sum(1)
    # Each family has a comparable maximum. SP can substantiate existing positions
    # or fill an internal gap only after two longitudinal agreements.
    geo=e[:,primary,:].sum(axis=(1,2))/max(1,len(primary)) + .22*occupied
    cross=(active[:,0]&active[:,1]).sum(1)*(.39 if len(primary)>1 else 0.)
    if 2 in available:
        corroborates=active[:,2]&occupancy
        supported=(corroborates.sum(1)>=2)
        geo += .23*(e[:,2,:]*occupancy).sum(1)
        for j in range(1,4):
            before=occupancy[:,:j].any(axis=1)
            after=occupancy[:,j+1:].any(axis=1)
            geo += .22*e[:,2,j]*(supported & before & after & ~occupancy[:,j])
    geometry_term=geo+cross-.17*missing-.8*abs(grid[:,1]/prior["spacing"]-1.)
    costs=np.full((len(anchors),len(grid)),np.inf)
    for i,a in enumerate(anchors):
        if not a.get("valid"):
            continue
        gap=prior["gap"]+a.get("gap_mean_adjustment",0)
        associated=abs(grid[:,0]-(a["s"]+gap))
        interval=np.ptp(a["interval"])/2 if a.get("interval") else 0.
        scale=np.hypot(prior["gap_sd"],min(8.,interval))
        costs[i]=.5*(associated/scale)**2 + a.get("cost",0.)
    objective=geometry_term[None,:]-costs
    if start is not None:
        u,lev=start
        compatible=abs(center[:,5-lev]-u)<=.23*grid[:,1]
        objective[:,~compatible]=-np.inf
    return objective, costs, geometry_term, occupied


def resolve(rows, anchors, prior, cfg, family, margin, *, cached=None, start=None):
    available=FAMILIES[family]
    q, candidates = cached if cached is not None else cache(rows,prior,cfg)
    base_chains={name:(options[0] if options else {"positions":[],"spacing":prior["spacing"],
                     "part":k,"score":0.,"duplicates":[]})
                 for k,(name,options) in enumerate(candidates.items())}
    chains={}
    for k in available:
        chains.update({PARTS[k]:base_chains[PARTS[k]]})
    if not rows or not any(chains[p]["positions"] for p in chains):
        return empty_labels(rows,anchors,base_chains,"no independently supported chain")
    grids=[]
    for k in (part for part in available if part != 2):
        for h in candidates[PARTS[k]]:
            first=h["positions"][0]["center"]
            step=h["spacing"]
            for j in range(5):
                grids.append((first-j*step,step))
    for a in anchors:
        if a.get("valid"):
            for s in cfg["spacing_scales"]:
                for offset in (-10.,-5.,0.,5.,10.):
                    gap=prior["gap"]+a.get("gap_mean_adjustment",0)
                    grids.append((a["s"]+gap+offset,prior["spacing"]*s))
    if start is not None:
        u,lev=start
        grids.extend((u-(5-lev)*prior["spacing"]*s,prior["spacing"]*s) for s in cfg["spacing_scales"])
    grid=np.unique(np.round(grids,5),axis=0)
    current=geometry(grid,q)
    objective,costs,relative_score,observed=score_grids(grid,current,available,anchors,prior,start)
    valid=(observed>=2)&np.isfinite(objective)&(objective>=.60)
    ranking=np.argsort(-np.where(valid,objective,-np.inf).ravel(),kind="stable")
    qualified=ranking[np.isfinite(np.where(valid,objective,-np.inf).ravel()[ranking])]
    if len(qualified):
        at,top=np.unravel_index(qualified[0],objective.shape)
        compatible=qualified[(objective[at,top]-objective.ravel()[qualified])<=margin]
        relevant=np.unique(compatible % len(grid))
        accepted=bool(objective[at,top]-.60 > margin)
    else:
        at=0
        top=relative_score.argmax()
        relevant=np.array([top])
        accepted=False
    anchor=anchors[at]
    centers,slot,w,main,e,reps=current

    def occupancy(index):
        primary=np.any(e[index][:,[k for k in available if k!=2],:]>=.30,axis=1)
        if 2 in available:
            sp=e[index,2,:]>=.50
            internal=(np.cumsum(primary,axis=1)>0)&(np.cumsum(primary[:,::-1],axis=1)[:,::-1]>0)
            concordant=(primary&sp).sum(1)>=2
            primary |= sp&internal&concordant[:,None]
        return primary

    occupied=occupancy(relevant)
    present=occupied[np.arange(len(relevant))[:,None],slot[relevant]]
    supported=(w[relevant]>=.26)&present
    proposed=np.where(supported,5-slot[relevant],0)
    top_mask=occupancy(np.array([top]))[0]
    active_slots=np.flatnonzero(top_mask)
    first_slot=active_slots[0] if len(active_slots) else 0
    pos=[]
    for j in active_slots:
        members=np.flatnonzero(main[top]&(slot[top]==j)&(w[top]>.26))
        members=[i for i in members if q["part"][i] in available]
        families=[k for k in available if e[top,k,j]>=.30]
        pos.append({"slot":int(j-first_slot),"center":float(centers[top,j]),"families":families,
                    "members":[rows[i]["id"] for i in members],
                    "quality":float(e[top,:,j].max()),"bilateral":len(members)>len(families)})
    primary=max((k for k in available if k!=2),key=lambda k:float(e[top,k].sum()))
    groups={p["slot"]+first_slot:p for p in pos}
    output=[]
    for i,row in enumerate(rows):
        nearest=int(slot[top,i])
        observed_here=w[top,i]>=.26 and top_mask[nearest]
        alternatives=sorted(set(map(int,proposed[:,i]))-{0}) if accepted else []
        agreed=accepted and observed_here and len(alternatives)==1 and np.all(proposed[:,i]==alternatives[0])
        reason=("supported across plausible hypotheses" if agreed else
                "no accepted anchor and sequence" if not accepted else
                "inconsistent cluster association or level across hypotheses" if observed_here else
                "unmatched or mixed measured support")
        group=groups.get(nearest)
        duplicate=observed_here and not main[top,i] and e[top,row["part"],nearest]>.30
        output.append({"id":row["id"],"part":row["part"],"side":row["side"],
                       "level":alternatives[0] if agreed else None,
                       "relative":nearest-first_slot+1 if observed_here else None,
                       "families":group["families"] if observed_here else [],"duplicate":bool(duplicate),
                       "outlier":not observed_here,"evidence":float(w[top,i]),
                       "alternative_levels":alternatives,"reason":reason})
    hypotheses=[]
    for h in qualified[:cfg["max_reported_hypotheses"]]:
        i,j=np.unravel_index(h,objective.shape)
        occupied_h=occupancy(np.array([j]))[0]
        levels=(5-np.flatnonzero(occupied_h)).tolist()
        hypotheses.append({"first_level":levels[0] if levels else None,"observed_levels":levels,
                           "root_mm":grid[j,0],"spacing_mm":grid[j,1],"anchor":anchors[i].get("source","S0"),
                           "score":objective[i,j],"geometry_score":relative_score[j],"anchor_cost":costs[i,j]})
    hypotheses.append({"first_level":None,"score":.60,"reason":"null numbering"})
    first=next((z["level"] for z in output if z["relative"]==1 and z["level"] is not None),None)
    pairs = align([p["center"] for p in base_chains["TP"]["positions"]],
                  [p["center"] for p in base_chains["SAP"]["positions"]],.31*prior["spacing"])
    return {"anchor":anchor,"anchor_candidates":anchors,"chains":base_chains,
            "independent_hypotheses":candidates,"primary":int(primary),"cross_chain_pairs":pairs,
            "positions":pos,"hypotheses":hypotheses,"first_level":first,
            "clusters":output,"reason":"joint measured support" if accepted else "null absolute hypothesis",
            "plausible_count":len(relevant) if accepted else 0}


def cache(rows,prior,cfg):
    if not rows:
        return cluster_features(rows,prior,cfg), {p:[] for p in PARTS}
    q=cluster_features(rows,prior,cfg)
    return q,independent(rows,q,prior,cfg)


def empty_labels(rows,anchors,chains,reason):
    return {"anchor":anchors[0],"anchor_candidates":anchors,"chains":chains,
            "positions":[],"primary":None,"cross_chain_pairs":[],"hypotheses":[],"first_level":None,"reason":reason,
            "clusters":[{"id":r["id"],"part":r["part"],"side":r["side"],"level":None,"relative":None,
                         "families":[],"evidence":0.,"duplicate":False,"outlier":True,
                         "alternative_levels":[],"reason":reason} for r in rows]}
