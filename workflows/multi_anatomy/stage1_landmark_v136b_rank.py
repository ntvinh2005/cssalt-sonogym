"""Fit the archived nine-feature pairwise model on source-balanced candidate preferences."""

from collections import Counter
from itertools import combinations

import numpy as np

from .stage1_landmark_v134a_rules import key_of, ranked_pool
from .stage1_landmark_v134b_rules import features
from .stage1_landmark_v134b_run import scores_from_counts
from .stage1_landmark_v135a_rank import fit, gap, raw_order


def consistent(n, archive, controlled=()):
    """Deduplicate entire maps before extracting features in a common pool."""
    provenance={}
    input_rows=[]
    for source, rows in (("old",archive["old"]),("global",archive["global"]),("controlled",controlled)):
        for h in rows:
            k=key_of(h)
            provenance.setdefault(k,set()).add(source)
            labels={int(i):int(v) for i,v in k}
            if labels:
                input_rows.append({"source":source,"labels":labels})
    expected=set(provenance) if controlled else {key_of(h) for h in archive["expanded"]}
    result=ranked_pool(input_rows,n.by_id,n.tracks,n.anchor,n.prior,n.cfg,n.priors,n.extent)
    if {key_of(h) for h in result}!=expected:
        raise ValueError("Consistent feature extraction changed the archived candidate set")
    starts=[(max(h["labels"].values()),{k for k,v in h["labels"].items()
                                      if v==max(h["labels"].values())}) for h in result]
    for h,(_,first) in zip(result,starts,strict=True):
        possibilities={level for level,ids in starts if ids & first}
        h["features"]=features(h,(len(possibilities)-1)/4)
        h["provenance"]=sorted(provenance[key_of(h)])
    return result


def signature_set(candidates):
    return sorted(key_of(h) for h in candidates)


def source(h):
    kinds=set(h["provenance"])
    return "global" if kinds=={"global"} else "controlled" if kinds=={"controlled"} else "old"



def error_categories(h,counts):
    assigned=Counter()
    at_level={}
    for k,v in h["labels"].items():
        hist=counts.get(str(k),[])
        for l,points in enumerate(hist):
            if l and points:
                assigned[v-l]+=points
        if hist and sum(hist):
            owner=int(np.argmax(hist))
            if owner and hist[owner]>=.85*sum(hist):
                at_level.setdefault(v,[]).append(owner)
    n=sum(assigned.values())
    shifted=any(delta and amount>=.65*n for delta,amount in assigned.items())
    adjacent=sum(abs(a-b)==1 for levels in at_level.values() for a,b in combinations(levels,2))
    return shifted,adjacent

def preference_rows(pool, truth, frozen_head, settings):
    """Keep ordinary and difficult preferences in each source stratum."""
    q, counts=truth
    if not pool or not q:
        return np.empty((0,9)),{}
    ordered=raw_order(pool,frozen_head)
    values=np.array([scores_from_counts(r["labels"],counts)[0]/q for r in ordered])
    features=np.array([r["features"] for r in ordered])
    categories=[error_categories(h,counts) for h in ordered]
    bucket={}
    for high,low in combinations(range(len(ordered)),2):
        diff=values[high]-values[low]
        if abs(diff)<settings["pair_utility_threshold"]:
            continue
        good,bad=(high,low) if diff>0 else (low,high)
        family="/".join(sorted((source(ordered[good]),source(ordered[bad]))))
        bucket.setdefault(family,[]).append((good,bad,abs(diff)))
    selected=[]
    audit={}
    for family,pairs in sorted(bucket.items()):
        # Reserve preferences for start shifts and adjacent-level mixing as well as errors at the top.
        budget=settings["hard_pairs_per_source_stratum"]
        by_bad=lambda p:(p[1],-p[2],p[0])
        shift=sorted((p for p in pairs if not categories[p[0]][0] and categories[p[1]][0]),key=by_bad)[:budget//3]
        mixed=sorted((p for p in pairs if categories[p[0]][1]<categories[p[1]][1]),key=by_bad)[:budget//3]
        wrong=sorted((p for p in pairs if p[1]<p[0]),key=by_bad)
        hard=list(dict.fromkeys(shift+mixed+wrong))[:budget]
        occupied={(i,j) for i,j,_ in hard}
        available=[p for p in pairs if (p[0],p[1]) not in occupied]
        count=min(len(available),settings["ordinary_pairs_per_source_stratum"])
        drawn=[available[i] for i in np.linspace(0,len(available)-1,count,dtype=int)] if count else []
        choices=hard+drawn
        selected.extend(features[i]-features[j] for i,j,_ in choices)
        audit[family]={"available":len(pairs),"ordinary":len(drawn),"hard":len(hard),
                       "shift_pairs":sum(not categories[i][0] and categories[j][0] for i,j,_ in choices),
                       "adjacent_pairs":sum(categories[i][1]<categories[j][1] for i,j,_ in choices),
                       "frozen_misordered_pairs":sum(j<i for i,j,_ in choices)}
    return np.asarray(selected,dtype=float).reshape(-1,9),audit


def head(records, penalty, amount, pools):
    result=fit(records,penalty,amount)
    gaps=[]
    cross=[]
    for pool in pools:
        ranked=raw_order(pool,result)
        if (distance:=gap(ranked)) is not None and distance>1e-9:
            gaps.append(distance)
        old=next((h["score"] for h in ranked if source(h)=="old"),None)
        global_score=next((h["score"] for h in ranked if source(h)=="global"),None)
        if old is not None and global_score is not None:
            cross.append(global_score-old)
    result["margin_unit"]=float(np.median(gaps)) if gaps else .01
    result["fit_gap_count"]=len(gaps)
    result["fit_cross_source_gap_quantiles"]=np.quantile(cross,[.10,.50,.90]).tolist() if cross else []
    return result


def calibrated_candidate(n,ranked,baseline,baseline_raw,parts,trained,policy):
    """Compare the proposed top map to the exact archived raw selection on one score scale."""

    if policy.get("retain") or not ranked:
        return baseline,"retained"
    top=ranked[0]
    original=next((h for h in ranked if key_of(h)==key_of({"labels":baseline_raw})),None)
    if original is not None and (top is original or top["score"]-original["score"]<policy["override"]*trained["margin_unit"]):
        return baseline,"retained"
    result=n.apply(ranked,[],policy["margin"]*trained["margin_unit"],"cautious")
    return result,source(top)
