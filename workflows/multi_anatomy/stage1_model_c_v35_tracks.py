"""Build consistent physical tracks and retain supported count hypotheses."""

from itertools import combinations

import numpy as np

from .stage1_landmark_v34_counting import BONE, GAP, SACRUM, has_coverage


def complete_link(position, events, probability, threshold, extent):
    """Require every cross-group link to agree before merging two tracks."""
    frames = np.flatnonzero(events == GAP)
    distance = np.linalg.norm(position[frames, None] - position[None, frames], axis=-1)
    scores = probability[np.ix_(frames, frames)]
    groups = {int(i):[j] for j,i in enumerate(frames)}
    ownership = frames.copy()
    edges = [(scores[i,j], i,j) for i,j in combinations(range(len(frames)),2)
             if scores[i,j] >= threshold and distance[i,j] <= extent]
    for _, i, j in sorted(edges, reverse=True):
        a,b = int(ownership[i]),int(ownership[j])
        if a == b:
            continue
        ids = np.ix_(groups[a],groups[b])
        if np.min(scores[ids]) < threshold or np.max(distance[ids]) > extent:
            continue
        ownership[groups[b]] = a
        groups[a].extend(groups.pop(b))
    return [sorted(frames[v].tolist()) for v in groups.values()]


def structured(scan, events, groups, cfg, relation=None):
    """Use a fixed anatomical polarity, an observed anchor, and witnessed edges.

    Model relation channels are same, cranially adjacent, caudally adjacent,
    and nonadjacent. When a transition cannot be established, retain all
    strictly increasing ordinal hypotheses including unobserved increments.
    """
    x = -scan["position"][:,0]
    valid = scan["valid"]
    groups = sorted(groups,key=lambda g:float(np.median(x[g])))
    stations = np.asarray([np.median(x[g]) for g in groups])
    observed = x[valid]
    sacrum = x[valid & (events == SACRUM)]
    bone = x[valid & (events == BONE)]
    anchor = (len(stations)>0 and len(sacrum)>1 and sacrum.max()<stations[0]
              and stations[0]-sacrum.max()<=26
              and has_coverage(sacrum.max(),stations[0],observed,cfg["max_coverage_step_mm"]))
    edges = []
    for k,(a,b) in enumerate(zip(groups,groups[1:])):
        left,right=stations[k:k+2]
        separated = (right-left>3 and np.any((bone>left)&(bone<right)))
        sampled = has_coverage(left,right,observed,cfg["max_coverage_step_mm"])
        confidence = float(np.median(relation[np.ix_(a,b)][:,:,1])) if relation is not None else None
        if confidence is None:
            adjacent = separated and sampled and right-left<=36
        else:
            adjacent = separated and sampled and confidence>=cfg["relation_probability"]
        edges.append(dict(cranial=k+1,caudal=k,adjacent=bool(adjacent),
                          bone_between=bool(separated),sampled=bool(sampled),probability=confidence))
    # In an unsupported edge permit skipped levels. The finite vocabulary is
    # representation capacity, never evidence for a count or for an anchor.
    options = [seq for seq in combinations(range(1,cfg["max_track_count"]+1),len(groups))
               if (not anchor or not seq or seq[0]==1)
               and all(not e["adjacent"] or seq[k+1]==seq[k]+1 for k,e in enumerate(edges))]
    current = np.zeros(len(events), dtype=np.int8)
    tracks=[]
    grounded=bool(anchor)
    for i,ids in enumerate(groups):
        if i and not edges[i-1]["adjacent"]:
            grounded=False
        values = sorted({seq[i] for seq in options})
        value = values[0] if grounded and len(values)==1 else 0
        current[ids]=value
        tracks.append(dict(frames=ids,relative_track=i+1,longitudinal_mm=float(stations[i]),
                           absolute_ordinal=value,ordinal_hypotheses=values,
                           reason="supported" if value else "ambiguous or unsupported connection"))
    return current,tracks,edges,bool(anchor)


def track_statistics(reference, ordinal, detected, tracks, *, legacy=False):
    """Only an adjudicated true GAP may provide reference track identity."""
    truth = (reference == GAP) & (ordinal > 0)
    trial = (detected == GAP)
    identities = set(ordinal[truth].tolist())
    counts = {k:0 for k in identities}
    spurious = unresolved = merged = false_claims = 0
    for t in tracks:
        ids = np.asarray(t["frames"],dtype=int)
        positive = ids if legacy else ids[truth[ids]]
        members = set(ordinal[positive].tolist()) & identities
        for code in members:
            counts[code] += 1
        merged += len(members)>1
        false_claims += int(np.sum((reference[ids]>=0)&~truth[ids]))
        if not members:
            if len(ids) and np.all(reference[ids]>=0):
                spurious+=1
            else:
                unresolved+=1
    return dict(gap_tracks=len(tracks), duplicates=sum(max(0,k-1) for k in counts.values()),
                merged=merged,spurious=spurious,unadjudicated_tracks=unresolved,
                false_gap_frames=int(np.sum(trial&(reference>=0)&~truth)),
                unadjudicated_gap_frames=int(np.sum(trial&(reference<0))),
                true_gap_frames=int(np.sum(trial&truth)),track_false_members=false_claims,
                missed=len(identities-set(ordinal[trial&truth].tolist())))


def count_statistics(reference, ordinal, detected, values, complete, tracks):
    truth=(reference==GAP)&(ordinal>0)
    wrong=(detected==GAP)&(reference>=0)&~truth
    matched=truth&(detected==GAP)&(values==ordinal)
    result=track_statistics(reference,ordinal,detected,tracks)
    return {**result,"qualified_gap_frames":int(truth.sum()),"ordinals_correct":int(matched.sum()),
            "ordinals_assigned":int((truth&(values>0)).sum()),"eligible_complete":bool(complete),
            "exact":bool(complete and truth.any() and np.all(matched[truth]) and not wrong.any()
                         and not result["duplicates"] and not result["merged"] and not result["spurious"]
                         and not result["unadjudicated_tracks"]),
            "partial_exact":bool(truth.any() and np.all(matched[truth]) and not wrong.any())}


def anonymous_tracks(events, ordinal):
    """Evaluator-only partition. Returned groups carry no anatomical names."""
    groups={}
    for i in np.flatnonzero((events==GAP)&(ordinal>0)):
        groups.setdefault(int(ordinal[i]),[]).append(int(i))
    return list(groups.values())


def oracle_relation(scan, events, ordinal, groups, cfg):
    """Evaluator evidence only for consecutive qualified events with an observed bone."""
    x=-scan["position"][:,0]
    result=np.zeros((len(events),len(events),4),dtype=np.float32)
    for a,b in combinations(groups,2):
        if np.median(x[a])>np.median(x[b]):
            a,b=b,a
        k,l=int(ordinal[a[0]]),int(ordinal[b[0]])
        bone=(events==BONE)&(ordinal==k)&(x>np.median(x[a]))&(x<np.median(x[b]))
        if l==k+1 and bone.any():
            result[np.asarray(a)[:,None],np.asarray(b),1]=1
            result[np.asarray(b)[:,None],np.asarray(a),2]=1
    return result
