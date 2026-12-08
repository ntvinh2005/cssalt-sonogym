"""Enumerate full-cluster relative assignments before independent absolute starts."""

from dataclasses import dataclass
from time import perf_counter

import numpy as np

from .stage1_landmark_v132_rules import TRACKS, TRACK_FAMILY
from .stage1_landmark_v133_priors import _components, _density, pair_features
from .stage1_landmark_v134a_rules import anchor_error, key_of, ranked_pool
from .stage1_landmark_v134b_rules import features

# Reward for explained support, degree-normalized compatibility, and distinct track evidence.
OBJECTIVES = ((.42, 1.00, .48), (.28, 1.20, .55), (.57, .82, .36))
TRACK_FAMILIES = np.array([TRACK_FAMILY[t] for t in TRACKS])


def canonical(labels):
    occup = labels[labels > 0]
    return np.where(labels>0,labels-int(occup.min())+1,0) if len(occup) else labels.copy()


@dataclass(frozen=True)
class Evidence:
    ids: np.ndarray
    center: np.ndarray
    reliability: np.ndarray
    tracks: np.ndarray
    order: np.ndarray
    costs: np.ndarray
    spacing: float


def evidence(numberer, config):
    rows = sorted(numberer.rows, key=lambda r:(r["s_common"],r["id"]))
    ids = np.array([r["id"] for r in rows],dtype=int)
    center = np.array([r["s_common"] for r in rows],dtype=float)
    weight = np.array([r["reliability"] for r in rows],dtype=float)
    tracks = np.array([TRACKS.index(r["track"]) if r["track"] in TRACKS else -1 for r in rows],dtype=int)
    spacing = numberer.prior["spacing"]
    distance = abs(center[:,None]-center)
    paired = (distance <= config["pair_window_slots"]*spacing) & ~np.eye(len(ids),dtype=bool)
    strength = np.exp(-.43*(distance/spacing)**2) * paired * np.sqrt(weight[:,None]*weight)
    normalization = np.maximum(1.,.5*(strength.sum(axis=1)[:,None]+strength.sum(axis=1)))
    costs = np.zeros((len(ids),len(ids),5),dtype=float)
    strong_order = np.zeros((len(ids),len(ids)),dtype=bool)
    for i,left in enumerate(rows):
        for j in range(i):
            right = rows[j]
            same_track = tracks[i]>=0 and tracks[i]==tracks[j]
            step = numberer.tracks[left["track"]]["spacing_mm"] if same_track else spacing
            gap = distance[i,j]/step
            strong_order[i,j] = same_track and min(weight[i],weight[j])>=config["support_order"] and gap>=config["order_gap_fraction"]
            if not paired[i,j]:
                continue
            row=pair_features(left,right)
            vectors=np.array([row["vector"]])
            estate=[]
            for category in ("same","adjacent","distant"):
                parts=_components(row["relation"],row["pool"],numberer.priors,category)
                estate.append(float(_density(vectors,parts)[0]) if parts else -5.)
            # Subtract a category-invariant offset before adding the spacing disagreement.
            centered=np.array(estate)-np.mean(estate)
            geometry=np.clip(centered[[0,1,2,2,2]],-1.5,1.5)
            ordinal=-.65*np.minimum(2.5,abs(np.arange(5)-gap))
            if same_track:
                ordinal[0]-=.35+.30*gap
            costs[i,j]=costs[j,i]=strength[i,j]/normalization[i,j]*(geometry+ordinal)
    return Evidence(ids,center,weight,tracks,strong_order,costs,spacing)


def structural_violations(problem, values):
    x = np.asarray(values)
    checks = []
    if np.any((x<0)|(x>5)) or len(x)!=len(problem.ids):
        return [{"constraint":"available slots or cluster alignment"}]
    i,j=np.nonzero(problem.order & (x[:,None]<x[None,:]) & (x[:,None]>0) & (x[None,:]>0))
    checks.extend({"constraint":"strong within-track order","earlier":int(problem.ids[b]),
                   "later":int(problem.ids[a]),"slots":[int(x[b]),int(x[a])]} for a,b in zip(i,j))
    centers=[float(np.average(problem.center[x==k], weights=np.maximum(.08,problem.reliability[x==k])))
             for k in sorted(set(x)-{0})]
    if any(a>=b for a,b in zip(centers,centers[1:])):
        checks.append({"constraint":"ordered relative group centers","centers_mm":centers})
    return checks


def _beam(problem, configuration, weights, reverse):
    """Score every assignment against the prefix with cached pair factors."""
    n=len(problem.ids)
    seq=np.arange(n-1,-1,-1) if reverse else np.arange(n)
    slots=np.arange(6)
    states=np.zeros((1,0),dtype=np.int8)
    score=np.zeros(1)
    votes=np.zeros((1,6,len(TRACKS)),dtype=np.float32)
    patterns=np.zeros(1,dtype=np.uint8)
    reward,pair_weight,consensus=weights
    attempts=deductions=0
    for step,i in enumerate(seq):
        indices=seq[:step]
        reliable=problem.reliability[i]
        track=problem.tracks[i]
        parent=states.shape[0]
        possible=np.ones((parent,6),dtype=bool)
        possible[patterns==0,2:]=False
        delta=abs(states[:,None,:]-slots[None,:,None])
        factor=problem.costs[i,indices][np.arange(step)[None,None,:],np.minimum(delta,4)]
        factor*=states[:,None,:]>0
        pair=factor.sum(axis=2)
        inverted=(states[:,None,:]>slots[None,:,None]) & (slots[None,:,None]>0)
        strong=problem.order[indices,i] if reverse else problem.order[i,indices]
        possible &= ~np.any(inverted & strong[None,None,:],axis=2)
        near=np.exp(-abs(problem.center[i]-problem.center[indices])/problem.spacing)
        soft_inversions=(inverted*near[None,None,:]*problem.reliability[indices]).sum(axis=2)
        candidate=score[:,None]+reward*(reliable-.38)+pair_weight*pair-.10*soft_inversions
        if track>=0:
            group=TRACK_FAMILIES==TRACK_FAMILIES[track]
            old=votes[:,:,group].sum(axis=2)
            lift=np.maximum(0.,reliable-votes[:,:,track])
            candidate+=consensus*(np.minimum(1.25,old+lift)-np.minimum(1.25,old))
            candidate-=.05*(votes[:,:,track]>0)*reliable
        candidate[:,0]=score
        if step:
            opening=~(patterns[:,None] & (1<<slots[None,:])).astype(bool)
            candidate-=.13*(opening & (slots[None,:]>0))
        attempts+=int(possible.size)
        deductions+=int((~possible).sum())
        candidate=np.where(possible,candidate,-np.inf).ravel()
        best=np.argsort(-candidate,kind="stable")
        best=best[np.isfinite(candidate[best])]
        masks=patterns[best//6] | np.where(best%6==0,0,1<<(best%6))
        distinct={}
        for k,mask in zip(best,masks,strict=True):
            distinct.setdefault(int(mask),k)
        cutoff=configuration["width"]
        retained=np.array(list(dict.fromkeys((*best[:cutoff//2],*distinct.values(),*best)))[:cutoff])
        which,s=retained//6,retained%6
        states=np.column_stack((states[which],s)).astype(np.int8)
        score=candidate[retained]
        patterns=(patterns[which]|np.where(s==0,0,1<<s)).astype(np.uint8)
        votes=votes[which].copy()
        if track>=0:
            votes[np.arange(len(s)),s,track]=np.maximum(votes[np.arange(len(s)),s,track],reliable)
    values=[]
    for row,v in zip(states,score,strict=True):
        slots=np.zeros(n,dtype=np.int8)
        slots[seq]=row
        if reverse:
            slots=np.where(slots>0,6-slots,0)
        slots=canonical(slots)
        occupied=len(set(slots)-{0})
        if occupied<configuration["relative_minimum_occupied"] or structural_violations(problem,slots):
            continue
        centers=[np.average(problem.center[slots==k],weights=np.maximum(.08,problem.reliability[slots==k]))
                 for k in sorted(set(slots)-{0})]
        positions=np.array(sorted(set(slots)-{0}))
        cadence=np.diff(centers)/np.diff(positions)/problem.spacing
        gap_penalty=.30*np.minimum(2.,abs(cadence-1.)).sum()+.15*(int(slots.max())-occupied)
        values.append((slots,float(v-gap_penalty)))
    return values,attempts,deductions


def solve(problem, configuration):
    start=perf_counter()
    pools=[]
    examined=pruned=0
    for style,weights in enumerate(OBJECTIVES):
        for reverse in (False,True):
            complete, count, impossible = _beam(problem,configuration,weights,reverse)
            complete.sort(key=lambda pair:(-pair[1],tuple(pair[0])))
            pools.append([(tuple(map(int,x)),s,style,reverse) for x,s in complete])
            examined+=count
            pruned+=impossible
    interleaved=(pool[i] for i in range(max(map(len,pools),default=0)) for pool in pools if i<len(pool))
    unique={}
    for row in interleaved:
        unique.setdefault(row[0],row)
    chosen=[]
    for distance in (max(2,len(problem.ids)//14),2,1):
        for key,row in unique.items():
            if len(chosen)>=configuration["partitions"]:
                break
            if all(sum(a!=b for a,b in zip(key,old[0],strict=True))>=distance for old in chosen):
                chosen.append(row)
    result=[{"indices":[int(i) for i in problem.ids],"slots":list(slots),"objective":score,"style":style,
             "reverse":reverse} for slots,score,style,reverse in chosen]
    return result,{"status":"bounded beam" if result else "no retained feasible partition",
                   "runtime_seconds":perf_counter()-start,"considered":examined,"structurally_pruned":pruned,
                   "complete_unique":len(unique),"returned":len(result),"exact_bound":None}


def absolute(partitions, numberer, config):
    confirmed=[]
    alternatives=[]
    for i,part in enumerate(partitions):
        labels={cid:slot for cid,slot in zip(part["indices"],part["slots"],strict=True) if slot}
        first_rows=[numberer.by_id[k] for k,s in labels.items() if s==1]
        center=np.average([r["s_common"] for r in first_rows],
                          weights=[max(.08,r["reliability"]) for r in first_rows])
        for first in range(max(labels.values()),6):
            valid=numberer.anchor.get("valid",False)
            residual=float(anchor_error(center,first,numberer.anchor,numberer.prior,numberer.priors)) if valid else None
            status=("missing measured anchor" if not valid else "anchor residual outside range"
                    if abs(residual)>config["anchor_residual_limit"] else "admitted")
            entry={"source":"global assignment","relative_index":i,
                   "labels":{k:first-s+1 for k,s in labels.items()},
                   "absolute_residual":residual,"absolute_status":status}
            alternatives.append(entry)
            if status=="admitted":
                confirmed.append(entry)
    return confirmed,alternatives


def scored_pool(numberer, candidates, old_pool=()):
    """Use the archived actor feature definition and frozen features for old maps."""
    old={key_of(h):h for h in old_pool}
    new=ranked_pool(candidates,numberer.by_id,numberer.tracks,numberer.anchor,numberer.prior,
                    numberer.cfg,numberer.priors,numberer.extent)
    all_rows=[*old_pool,*new]
    first=[(max(h["labels"].values()),{int(k) for k,l in h["labels"].items()
                                      if l==max(h["labels"].values())}) for h in all_rows]
    output=[]
    for i,h in enumerate(all_rows):
        key=key_of(h)
        if i>=len(old_pool) and key in old:
            continue
        level,ids=first[i]
        starts={v for v,peers in first if ids & peers}
        vector=h["features"] if i<len(old_pool) else features(h,(len(starts)-1)/4)
        output.append({**h,"id":len(output),"features":vector})
    return output
