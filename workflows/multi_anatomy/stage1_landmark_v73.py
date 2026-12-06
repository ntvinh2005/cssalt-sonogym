"""Apply matched observation, sequence and identity repairs to measured surfaces."""

from copy import deepcopy

import numpy as np

from . import stage1_landmark_v72 as old
from .stage1_landmark_v7 import geometric_side, identity
from .stage1_landmark_v72_controls import sides_v7


def combine_fragments(seq, regions, spacing, config):
    out = {}
    bound = config["fragment_spacing_fraction"]*spacing
    for name,obs in seq.items():
        if name.endswith("?") or len(obs)<2:
            out[name]=obs
            continue
        # Two observed positions from one independent named sequence oppose a merge.
        other={k:v for k,v in seq.items() if v and k[:2]!=name[:2] and not k.endswith("?")}
        consolidated=[]
        for q in obs:
            if not consolidated:
                consolidated.append(q)
                continue
            u=consolidated[-1]
            gap=q["position"]-u["position"]
            indices=u["members"]+q["members"]
            y=np.array([regions[j]["position"][1] for j in indices])
            compatible = 0 < gap <= bound and np.ptp(y)<=config["fragment_lateral_mm"]
            evidence=False
            contradicted=False
            for group in other.values():
                valid=[v for v in group if v["weight"]>=config["fragment_other_weight"]]
                a={i for i,v in enumerate(valid) if abs(v["position"]-u["position"])<=v["tol"]}
                b={i for i,v in enumerate(valid) if abs(v["position"]-q["position"])<=v["tol"]}
                evidence |= bool(a&b)
                contradicted |= bool(a and b and not a&b)
            # A complete-link extent stops a chain of fragments from spanning several levels.
            raw=np.array([regions[j]["position"][0] for j in indices])
            if compatible and evidence and not contradicted and np.ptp(raw)<=bound:
                z=np.array([u["position"],q["position"]])
                weight=np.array([u["weight"],q["weight"]])
                consolidated[-1]={**u,"position":float(np.average(z,weights=weight)),
                                  "members":indices,"weight":float(max(weight)),
                                  "span":float(max(u["span"],q["span"],gap))}
            else:
                consolidated.append(q)
        out[name]=consolidated
    return out


def bilateral_chain_score(obs, pos, partner, spacing):
    if not len(pos):
        return -np.inf
    rhythm=np.diff(pos)/spacing
    offset_penalty=float(np.mean(abs(rhythm-np.maximum(1,np.rint(rhythm))))) if len(rhythm) else .5
    agreement=old.match_sequence(partner,pos)[2]/len(pos)
    coverage=np.ptp(pos)/(np.ptp(pos)+spacing)
    return (float(np.mean([q["weight"] for q in obs]))+.65*agreement+.65*coverage
            +.22*np.log1p(len(pos))-.50*offset_penalty)


def bilateral_positions(seq,spacing,cfg,config):
    arms={}
    limit=config["bilateral_tolerance_spacing_fraction"]*spacing
    for part in ("TP","SAP"):
        left,right=(part+"_L",part+"_R")
        options=[]
        for key,partner in ((left,right),(right,left)):
            indices,rejected,_=old.primary_chain(key,seq,spacing,cfg)
            chosen=[seq[key][i] for i in indices]
            pos=np.array([q["position"] for q in chosen])
            if len(pos):
                opposite=[{**q,"tol":limit} for q in seq[partner]]
                matches,w,_=old.match_sequence(opposite,pos)
                paired={k:opposite[i] for i,k in matches.items() if w[i,k]>=cfg["insert_pair_weight"]}
                adjusted=[]
                for j,q in enumerate(chosen):
                    if j in paired:
                        b=paired[j]
                        adjusted.append({**q,"position":float(np.average([q["position"],b["position"]],
                                                          weights=[q["weight"],b["weight"]])),
                                         "members":q["members"]+b["members"]})
                    else:
                        adjusted.append(q)
                adjusted.sort(key=lambda q:q["position"])
                result=np.array([q["position"] for q in adjusted])
                quality=bilateral_chain_score(chosen,pos,opposite,spacing)
                options.append((quality,key,result,adjusted,[seq[key][j]["members"] for j in rejected]))
        if options:
            arms[part]=max(options,key=lambda q:q[0])
    if not arms:
        # SP cannot by itself establish a lateral primary chain. Keep the measured surfaces.
        return np.empty(0),{"primary":None,"initial_positions_mm":[],"primary_source_regions":[],
                            "duplicate_primary_regions":[],"insertions":[],"other_primary":[]}
    name=max(arms,key=lambda n:arms[n][0])
    _,side,pos,observations,duplicates=arms[name]
    log={"primary":side,"primary_part":name,"initial_positions_mm":pos.copy(),
         "primary_source_regions":[q["members"] for q in observations],
         "duplicate_primary_regions":duplicates,"insertions":[],
         "other_primary":[{"primary":q[1],"positions":q[2],"score":q[0]} for n,q in arms.items() if n!=name]}
    lateral={k:v for k,v in seq.items() if k.startswith(("TP","SAP"))}
    while True:
        matches=old.match_all(lateral,pos)
        offers=old.insertion_candidates(lateral,pos,matches,spacing,cfg)
        if not offers:
            break
        _,x,n,i,reason,votes=max(offers,key=lambda q:q[0])
        log["insertions"].append({"position_mm":x,"source":n,"regions":lateral[n][i]["members"],
                                  "reason":reason,"votes":votes})
        pos=np.sort(np.r_[pos,x])
    return pos,log


def recount(x, raw, anchors, fit, config, cfg, v71, v7, baseline, *, merge, split, bilateral):
    d=deepcopy(baseline)
    rr=d["regions"]
    anchor=anchors["E1"]
    spacing=fit["spacing"]
    fitting_start=fit["start"]["E1"]
    actor_sides=[(q["side"],q["side_confidence"],q["signed_mm"]) for q in rr]
    final_state=old.classify_regions(x,rr,anchor,spacing,cfg)
    if split:
        initial_seq=old.make_sequences(x,rr,actor_sides,final_state,fit,v71,v7)
    else:
        _,sides=sides_v7(raw,anchors["historic"],v7)
        state=old.classify_regions(x,raw,anchor,spacing,cfg)
        initial_seq=old.make_sequences(x,raw,sides,state,fit,v71,v7)
    if merge:
        initial_seq=combine_fragments(initial_seq,rr if split else raw,spacing,config)
    if bilateral:
        pos,log=bilateral_positions(initial_seq,spacing,cfg,config)
    else:
        pos,_,log=old.choose_positions(initial_seq,spacing,cfg,insert=True)
    starts,levels,message,valid=old.resolve_numbering(pos,initial_seq,anchor,fitting_start,spacing,cfg,v71)
    # Label the frozen P3 proposals and sides after counting. Region IDs and measured indices persist.
    final_seq=old.make_sequences(x,rr,actor_sides,final_state,fit,v71,v7)
    if merge:
        final_seq=combine_fragments(final_seq,rr,spacing,config)
    matches=old.match_all(final_seq,pos)
    d.update(primary=log["primary"], relative_positions_mm=pos.tolist(), start_evidence=starts,
             transition_supported=valid, transition_reason=message, sequence_trace=log, sequences={},
             alignment_alternatives=log["other_primary"],
             numbering_hypotheses=[{**s["best"],"relative_start":s["relative"],"valid_start":s["valid"]}
                                   for s in starts if s["best"]],
             supported_levels=sorted({int(k) for k in levels if k},reverse=True),
             cross_sequence_refinements=[])
    chosen={}
    support=[{"position":j+1,"sources":[]} for j in range(len(pos))]
    duplicate=[]
    for name,oo in final_seq.items():
        mapping,w,score=matches[name]
        t=[]
        for i,z in enumerate(oo):
            k=mapping.get(i)
            margin=float(w[i,k]-np.max(np.delete(w[i],k),initial=0.)) if k is not None else 0.
            accepted=k is not None and margin>=v71["match_margin"]
            level=int(levels[k]) if accepted else 0
            if accepted:
                for j in z["members"]:
                    chosen[j]=(k,margin,name,z["members"])
                support[k]["sources"].append({"sequence":name,"observation":i,"regions":z["members"]})
            elif k is None and len(pos):
                j=int(np.argmin(abs(pos-z["position"])))
                if j in mapping.values() and abs(pos[j]-z["position"])<z["tol"]:
                    duplicate.append({"sequence":name,"regions":z["members"],"near_position":j+1,
                                      "reason":"same sequence already matched to this position"})
            t.append({"regions":z["members"],"position_mm":z["position"],"relative":k+1 if accepted else 0,
                      "accepted_level":level,"match_margin":margin,"extent_mm":z["span"],
                      "observation_reliability":z["weight"]})
        d["sequences"][name]={"observations":t,"score":score,
                              "missing_at_supported_levels":[n for n in d["supported_levels"]
                                      if n not in {q["accepted_level"] for q in t}]}
    grouped={j+1:[] for j in range(len(pos))}
    for i,q in enumerate(rr):
        k=-1
        if i in chosen:
            k,margin,name,members=chosen[i]
        else:
            margin,name,members=0.,None,[]
            if q["state"] in ("eligible","transition"):
                offset=fit["offsets"][str(q["part"])]
                result=old.supplementary_match(x[q["vertices"],0]-offset,pos,cfg)
                if result is not None:
                    k,margin=result
        lv=int(levels[k]) if k>=0 else 0
        if k>=0:
            grouped[k+1].append(i)
        if q["part"]!=3:
            status=(q["filter_reason"] if q["state"] in ("excluded","unresolved") else
                    "measured sequence association with supported number" if lv else
                    message if k>=0 and not valid else "absolute count unresolved" if k>=0 else
                    "no observed match resolved within the ordered positions")
            alternatives=set()
            if k>=0:
                for s in starts:
                    j=k-s["relative"]+1
                    if s["best"] and 0<=j<len(s["best"]["levels"]):
                        alternatives.add(s["best"]["levels"][j])
            q.update(relative=k+1,level=lv,relative_confidence=margin,level_confidence=margin if lv else 0.,
                     sequence=name,sequence_fragment=members,identity=identity(q["part"],lv,q["side"]),
                     status=status,alternatives=[identity(q["part"],l,q["side"]) for l in sorted(alternatives) if l!=lv])
    log.update(independent_support=support,supported_by_regions=grouped,duplicate_observations=duplicate,
               excluded_regions=[i for i,q in enumerate(rr) if q["state"]=="excluded"],
               unresolved_caudal_regions=[i for i,q in enumerate(rr) if q["state"]=="unresolved"],
               complementary_matches=sum(o["relative"]>0 for n,t in d["sequences"].items()
                                         if n!=log["primary"] for o in t["observations"]),
               ambiguous_gaps=[i+1 for i,(a,b) in enumerate(zip(levels,levels[1:]))
                               if a>0 and b==0 and np.diff(pos)[i]>=1.45*spacing])
    if not split:
        for a in log["insertions"]:
            a["regions"]=[i for i,q in enumerate(rr) if q["source_region"] in a["regions"]]
    return d


def neighboring_sap(z, positions, spread, old_radius, cfg):
    radius=np.hypot(old_radius,spread)
    if not len(z) or not len(positions):
        return None
    support=np.mean(abs(z[:,None]-positions)<=radius,axis=0)
    order=np.argsort(-support,kind="stable")
    k=order[0]
    rival=support[order[1]] if len(order)>1 else 0.
    if support[k]>=cfg["label_minimum_share"] and support[k]-rival>=cfg["label_minimum_margin"]:
        return int(k),float(support[k]-rival)
    return None


def assign_sap(x, d, fit, cfg, config):
    pos=np.asarray(d["relative_positions_mm"])
    supported=[{q["part"] for q in d["regions"] if q["relative"]==i+1 and q["level"]>0}
               for i in range(len(pos))]
    numbers={q["relative"]:q["level"] for q in d["regions"] if q["relative"] and q["level"]}
    for i,q in enumerate(d["regions"]):
        if q["part"]!=1 or q["relative"] or q["confidence"]<config["label_minimum_confidence"] or q["state"] not in ("eligible","transition"):
            continue
        z=x[q["vertices"],0]-fit["offsets"]["1"]
        match=neighboring_sap(z,pos,fit["spread"]["1"],cfg["supplementary_radius_mm"],config)
        if match is None:
            continue
        k,margin=match
        level=numbers.get(k+1,0)
        if not level or not supported[k]&{0,2}:
            continue
        q.update(relative=k+1,level=level,identity=identity(1,level,q["side"]),
                 level_confidence=margin,relative_confidence=margin,
                 status="SAP surface labeled from unique support and an existing numbered non-SAP observation")
        d["sequence_trace"]["supported_by_regions"][k+1].append(i)


def update_side(d, spacing, cfg, v7):
    rr=d["regions"]
    known=[q for q in rr if q["part"]==2 and q["side"]==2 and q["relative"] and q["confidence"]>=.85]
    patches={}
    for k in (0,1):
        for j in set(q["relative"] for q in rr if q["relative"] and q["part"]==k):
            sides=[[q for q in rr if q["relative"]==j and q["side"]==l and q["part"]==k] for l in (0,1)]
            if all(sides):
                pair=[max(z,key=lambda q:len(q["vertices"])) for z in sides]
                patches[(k,j)]=np.mean([q["position"][:2] for q in pair],axis=0)
    for q in rr:
        if q["side"]>=0 or q["part"]>=3 or not q["relative"]:
            continue
        u=q["position"][0]
        evidence={(2,r["relative"]):r["position"][:2] for r in known if r["parent"]!=q["parent"]}
        evidence.update(patches)
        near=[v for v in evidence.values() if abs(v[0]-u)<=cfg["local_side_spacing_fraction"]*spacing]
        if len(near)<2:
            continue
        coords=np.asarray(near)
        center=float(np.median(coords[:,1]))
        spread=float(np.median(abs(coords[:,1]-center)))
        if spread>cfg["local_side_maximum_mad_mm"]:
            continue
        line={"s":u,"y":center,"slope":0.,"mad_mm":spread,"supports":near}
        side,confidence,signed=geometric_side(q,line,v7)
        if side>=0:
            q.update(side=side,side_confidence=confidence,signed_mm=signed,
                     identity=identity(q["part"],q["level"],side),side_recovered=True)


def repair(arm,x,p,raw,anchors,fit,config,cfg,v71,v7,baseline):
    combine=arm.startswith("Q-All")
    restructure=arm in ("Q1","Q1-split","Q2") or combine
    if restructure:
        d=recount(x,raw,anchors,fit,config,cfg,v71,v7,baseline,merge=arm=="Q1" or combine,
                  split=arm=="Q1-split" or combine,bilateral=arm in ("Q2","Q-All","Q-All-side"))
    else:
        d=deepcopy(baseline)
    if arm=="Q4" or combine:
        assign_sap(x,d,fit,cfg,config)
    if arm in ("Q6","Q-All-side"):
        update_side(d,fit["spacing"],config,v7)
    return d
