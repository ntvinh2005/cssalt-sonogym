"""Count observed anatomical structures in order from an independently chosen sequence."""

from collections import Counter

import numpy as np
from scipy.spatial import cKDTree

from .stage1_landmark_v7 import geometric_side, identity
from .stage1_landmark_v71 import (
    distinct_votes, match_sequence, numberings, sequences, split_regions, support,
)
from .stage1_landmark_v72_controls import sides_v7


def classify_regions(x, regions, anchor, spacing, cfg):
    state = []
    core_idx = np.asarray(anchor["vertices"], dtype=int)
    tree = cKDTree(x[core_idx]) if anchor["valid"] and len(core_idx) else None
    for q in regions:
        if q["part"] == 3:
            item = ("sacrum", 0., 0., "frozen Sacrum semantic proposal")
        elif tree is None:
            item = ("eligible", 0., 0., "no reliable sacral core for exclusion")
        else:
            coords = x[q["vertices"]]
            depth = cfg["sacral_depth_spacing_fraction"] * spacing
            deep = coords[:,0] < anchor["s"] - depth
            distance = tree.query(coords)[0]
            overlap = float(np.mean(deep & (distance <= cfg["sacral_neighbor_mm"])))
            caudal = float(np.mean(deep))
            if overlap >= cfg["sacral_overlap_fraction"]:
                item = ("excluded", overlap, caudal, "measured surface overlaps the deep sacral support")
            elif caudal >= cfg["strong_caudad_fraction"]:
                item = ("unresolved", overlap, caudal, "predominantly caudal with inconclusive sacral overlap")
            elif q["lower"][0] <= anchor["s"] + depth:
                item = ("transition", overlap, caudal, "observed near transition; retain despite overlap with edge coordinate")
            else:
                item = ("eligible", overlap, caudal, "measured observation cranial to the transition region")
        name, overlap, caudal, reason = item
        state.append({"state":name,"deep_overlap":overlap,"caudal_fraction":caudal,"filter_reason":reason})
    return state


def make_sequences(x, regions, side, status, fit, v71, v7):
    eligible = [i for i,z in enumerate(status) if z["state"] in ("eligible","transition")]
    seq = sequences(x,[regions[i] for i in eligible],[side[i] for i in eligible],fit,v71,v7,"soft")
    for obs in seq.values():
        for q in obs:
            q["members"] = [eligible[i] for i in q["members"]]
    return seq


def conflicts(a,b,others,spacing,cfg):
    distance = b["position"] - a["position"]
    if distance >= cfg["short_spacing_fraction"] * spacing:
        return False
    ranges_overlap = distance <= (a["span"]+b["span"])/2 + 4.
    common = any(
        q["weight"] >= cfg["insert_pair_weight"] and
        max(abs(a["position"]-q["position"]),abs(b["position"]-q["position"])) <=
        cfg["duplicate_evidence_fraction"]*q["tol"]
        for q in others)
    return ranges_overlap or common or distance < .40*spacing


def primary_chain(name, seq, spacing, cfg):
    obs = seq[name]
    other = [q for k,v in seq.items() if k != name and not k.endswith("?") for q in v]
    possible = [i for i,q in enumerate(obs) if q["weight"] >= cfg["primary_min_weight"]]
    score = np.zeros(len(possible))
    parent = np.full(len(possible),-1)
    for j,k in enumerate(possible):
        b = obs[k]
        q = support(seq,b["position"])
        votes = distinct_votes(q,cfg["insert_pair_weight"])-{name}
        evidence = min(sum(q[v] for v in votes),2.)
        score[j] = b["weight"] + .19*evidence
        best = 0.
        for i,h in enumerate(possible[:j]):
            a = obs[h]
            if conflicts(a,b,other,spacing,cfg):
                continue
            step = (b["position"]-a["position"])/spacing
            cost = .60*abs(step-max(1,round(step))) + .14*max(0.,step-1.)
            if step < cfg["short_spacing_fraction"]:
                cost += .70
            if score[i]-cost > best:
                parent[j], best = i, score[i]-cost
        score[j] += best
    if not possible:
        return [], [], -np.inf
    last = int(score.argmax())
    selected = []
    while last >= 0:
        selected.append(possible[last])
        last = parent[last]
    selected.reverse()
    rejected = [i for i in possible if i not in selected and any(
        conflicts(*sorted((obs[i],obs[j]),key=lambda q:q["position"]),other,spacing,cfg) for j in selected)]
    pos = np.array([obs[i]["position"] for i in selected])
    agreement = sum(match_sequence(v,pos)[2] for key,v in seq.items()
                    if key != name and not key.endswith("?"))
    completeness = min(1., np.ptp(pos)/(4*spacing))
    return selected,rejected,float(score.max() + .11*agreement + .15*completeness)


def match_all(seq, pos):
    return {key:match_sequence(obs,pos) for key,obs in seq.items()}


def insertion_candidates(seq, pos, matches, spacing, cfg):
    proposals = []
    for n,obs in seq.items():
        if n.endswith("?"):
            continue
        mapping,_,_ = matches[n]
        for i,o in enumerate(obs):
            if i in mapping or o["weight"] < cfg["insert_pair_weight"]:
                continue
            x = o["position"]
            k = int(np.searchsorted(pos,x))
            if np.min(abs(pos-x)) < max(o["tol"],cfg["insert_clearance_spacing_fraction"]*spacing):
                continue
            if any((j<i and level>=k) or (j>i and level<k) for j,level in mapping.items()):
                continue
            w = support(seq,x)
            votes = distinct_votes(w,cfg["insert_pair_weight"])
            strong = o["weight"] >= cfg["insert_single_weight"] and o["span"] <= .75*spacing
            if len(votes)<2 and not strong:
                continue
            if 0<k<len(pos):
                if pos[k]-pos[k-1]<cfg["insert_gap_spacing_fraction"]*spacing:
                    continue
                reason="unmatched observation fits measured interior gap"
            else:
                low,high=cfg["insert_endpoint_spacing"]
                d=float(np.min(abs(pos-x))/spacing)
                if not low<=d<=high:
                    continue
                # A lone caudal extension must not displace the already observed start.
                if k==0 and len(votes)<2:
                    continue
                reason="unmatched observation extends ordered endpoint"
            proposals.append((sum(w[j] for j in votes)+.15*o["weight"],x,n,i,reason,sorted(votes)))
    return proposals


def choose_positions(seq, spacing, cfg, insert=False, fixed_tp=False):
    pool = [n for n in seq if not n.endswith("?") and (not fixed_tp or n.startswith("TP"))]
    candidates = {n:primary_chain(n,seq,spacing,cfg) for n in pool}
    candidates = {n:v for n,v in candidates.items() if v[0]}
    if not candidates:
        return np.empty(0),match_all(seq,np.empty(0)),{
            "primary":None,"initial_positions_mm":[],"primary_source_regions":[],
            "duplicate_primary_regions":[],"insertions":[],"other_primary":[]}
    primary = max(candidates,key=lambda name:candidates[name][2])
    chosen,duplicates,_ = candidates[primary]
    positions = [seq[primary][i]["position"] for i in chosen]
    log = {"primary":primary,"initial_positions_mm":positions.copy(),
           "primary_source_regions":[seq[primary][i]["members"] for i in chosen],
           "duplicate_primary_regions":[seq[primary][i]["members"] for i in duplicates],
           "insertions":[],"other_primary":[{"primary":n,"positions":[seq[n][j]["position"] for j in v[0]],"score":v[2]}
                                           for n,v in candidates.items() if n!=primary]}
    matches = match_all(seq,np.asarray(positions))
    if insert:
        while True:
            offers=insertion_candidates(seq,np.asarray(positions),matches,spacing,cfg)
            if not offers:
                break
            _,x,n,i,reason,votes=max(offers,key=lambda q:q[0])
            positions=sorted([*positions,x])
            log["insertions"].append({"position_mm":x,"source":n,"regions":seq[n][i]["members"],
                                      "reason":reason,"votes":votes})
            matches=match_all(seq,np.asarray(positions))
    return np.asarray(positions),matches,log


def resolve_numbering(pos,seq,anchor,prior,spacing,cfg,v71):
    receipt=[]; viable=[]
    for i,x in enumerate(pos):
        h,valid,reason=numberings(pos[i:],seq,anchor,prior,spacing,v71)
        w=support(seq,x)
        votes=distinct_votes(w,cfg["insert_pair_weight"])
        if len(votes)<cfg["minimum_l5_votes"]:
            valid,reason=False,"insufficient independent observations at proposed start"
        # Keep a separate interpretation when earlier positions plausibly belong to lumbar.
        if i and "s" in anchor and prior:
            earlier=pos[:i]
            bound=anchor["s"]+prior["mean"]-1.65*prior["scale"]
            if np.any(earlier>=bound):
                valid,reason=False,"preceding observed position also compatible with lumbar"
        receipt.append({"relative":i+1,"position_mm":float(x),"valid":valid,"reason":reason,"votes":sorted(votes),
                        "best":h[0] if h else None})
        if valid:
            viable.append((i,h))
    levels = np.zeros(len(pos),dtype=int)
    if not viable:
        reason=(next((q["reason"] for q in receipt if q["best"] and q["best"]["start"]==5),None)
                or "no supported L5 starting position")
        return receipt,levels,reason,False
    viable.sort(key=lambda g:g[1][0]["score"],reverse=True)
    i,h=viable[0]
    if len(viable)>1 and h[0]["score"]-viable[1][1][0]["score"]<v71["numbering_margin"]:
        return receipt,levels,"competing supported L5 starts",False
    competing=[v["levels"] for v in h if h[0]["score"]-v["score"]<=v71["numbering_margin"]]
    for j in range(len(pos)-i):
        labels={v[j] for v in competing}
        if len(labels)==1:
            levels[i+j]=labels.pop()
    receipt[i]["selected"]=True
    receipt[i]["competing_paths"]=h
    return receipt,levels,"independent observations support the L5 starting position",bool(levels[i]==5)


def supplementary_match(z,pos,cfg):
    if not len(z) or not len(pos):
        return None
    fraction=np.mean(abs(z[:,None]-pos)<=cfg["supplementary_radius_mm"],axis=0)
    order=np.argsort(-fraction,kind="stable")
    top=order[0]
    if fraction[top]>=cfg["whole_support"] and (len(order)==1 or
                                          fraction[top]-fraction[order[1]]>=cfg["whole_margin"]):
        return int(top),float(fraction[top])
    return None


def decode(x,p,regions,anchors,fit,cfg,v71,v7,arm):
    key = "R2" if arm.endswith("-R2") else "consensus" if arm.endswith("-consensus") else cfg["principal_anchor"]
    anchor=anchors[key]
    rr = [{**q,"source_region":i} for i,q in enumerate(regions)]
    line,sides = sides_v7(rr,anchors["historic"],v7)
    status = classify_regions(x,rr,anchor,fit["spacing"],cfg)
    seq = make_sequences(x,rr,sides,status,fit,v71,v7)
    pos,matches,log = choose_positions(seq,fit["spacing"],cfg,insert=arm.startswith(("P2","P3")),
                                       fixed_tp=arm=="P0")
    starts,levels,message,valid=resolve_numbering(pos,seq,anchor,fit["start"][key],fit["spacing"],cfg,v71)
    if arm.startswith("P3"):
        proposed=split_regions(x,p,rr,pos,seq,fit,v71)
        if any(q.get("subdivided") for q in proposed):
            rr=proposed
            sides=[geometric_side(q,line,v7) if q.get("subdivided") else sides[q["source_region"]] for q in rr]
            status=classify_regions(x,rr,anchor,fit["spacing"],cfg)
            seq=make_sequences(x,rr,sides,status,fit,v71,v7)
            matches=match_all(seq,pos)
    choices={}; traces={}; duplicates=[]
    for n,obs in seq.items():
        matching,w,_=matches[n]; trace=[]
        for i,q in enumerate(obs):
            k=matching.get(i)
            margin=float(w[i,k]-np.max(np.delete(w[i],k),initial=0.)) if k is not None else 0.
            accepted=k is not None and margin>=v71["match_margin"]
            if accepted:
                choices.update({j:(k,margin,n,q["members"]) for j in q["members"]})
            if k is None and len(pos):
                j=int(np.argmin(abs(pos-q["position"])))
                if j in matching.values() and abs(pos[j]-q["position"])<q["tol"]:
                    duplicates.append({"sequence":n,"regions":q["members"],"near_position":j+1,
                                       "reason":"existing position already matched in this sequence"})
            trace.append({"regions":q["members"],"position_mm":q["position"],
                          "relative":k+1 if accepted else 0,"accepted_level":int(levels[k]) if accepted else 0,
                          "match_margin":margin,"extent_mm":q["span"],"observation_reliability":q["weight"]})
        traces[n]={"observations":trace,"score":matches[n][2],"missing_at_supported_levels":[]}
    numbered = sorted({int(k) for k in levels if k},reverse=True)
    for trace in traces.values():
        trace["missing_at_supported_levels"]=[n for n in numbered if n not in {o["accepted_level"] for o in trace["observations"]}]
    insertion_notes=[]
    for i,o in enumerate(log["insertions"]):
        ids=[j for j,q in enumerate(rr) if q["source_region"] in o["regions"]]
        insertion_notes.append({**o,"regions":ids})
    log["insertions"]=insertion_notes
    supporting={j+1:[] for j in range(len(pos))}
    for i,(q,(side,side_score,signed),state) in enumerate(zip(rr,sides,status)):
        part=q["part"]
        picked=choices.get(i)
        signed_offset=fit["offsets"].get(str(part),0.)
        followup=False
        if (picked is None and arm.startswith("P3") and part!=3 and state["state"] in ("eligible","transition")):
            near=supplementary_match(x[q["vertices"],0]-signed_offset,pos,cfg)
            if near is not None:
                picked=(near[0],near[1],None,[i]);followup=True
        j,score,n,g=picked if picked is not None else (-1,0.,None,[])
        l=int(levels[j]) if j>=0 else 0
        if j>=0:
            supporting[j+1].append(i)
        reason=("sacral semantic region" if part==3 else state["filter_reason"] if state["state"] in ("excluded","unresolved")
                else "whole region supported by a unique ordered position" if l and followup else
                "monotone sequence match and supported absolute numbering" if l else
                message if j>=0 and not valid else "relative position retained with ambiguous count across an unobserved interval" if j>=0
                else "competing or unsupported observed position")
        alt=set()
        if j>=0:
            for s in starts:
                k=j-s["relative"]+1
                if s["best"] and 0<=k<len(s["best"]["levels"]):
                    alt.add(s["best"]["levels"][k])
        q.update(state,relative=j+1,side=int(side),side_confidence=side_score,signed_mm=signed,level=l,
                 relative_confidence=score,level_confidence=score if l else 0.,sequence=n,sequence_fragment=g,
                 identity=identity(part,l,side),status=reason,
                 alternatives=[identity(part,jj,side) for jj in sorted(alt) if jj!=l],
                 sacrum_relative_mm=float(q["position"][0]-anchor.get("s",0.)))
    excluded_regions=[i for i,q in enumerate(status) if q["state"]=="excluded"]
    log.update(duplicate_observations=duplicates, excluded_regions=excluded_regions,
               unresolved_caudal_regions=[i for i,q in enumerate(status) if q["state"]=="unresolved"],
               complementary_matches=sum(o["relative"]>0 for n,t in traces.items() if n!=log["primary"] for o in t["observations"]),
               ambiguous_gaps=[i+1 for i,(a,b) in enumerate(zip(levels,levels[1:])) if a>0 and b==0 and np.diff(pos)[i]>=1.45*fit["spacing"]],
               supported_by_regions=supporting)
    return {"anchor":anchor,"regions":rr,"midline":line,"primary":log["primary"],"sequences":traces,
            "cross_sequence_refinements":[],"transition_supported":valid,"transition_reason":message,
            "relative_positions_mm":pos.tolist(),"alignment_alternatives":log["other_primary"],
            "numbering_hypotheses":[{**s["best"],"relative_start":s["relative"],"valid_start":s["valid"]} for s in starts if s["best"]],
            "start_evidence":starts,"supported_levels":numbered,"L5_support":[],
            "prior_positions_mm":[],"sequence_trace":log}
