"""Matched tests of geometry and E2 topology on immutable cluster memberships."""

from collections import Counter
from itertools import combinations

import numpy as np

from .stage1_landmark_v160_graph import components
from .stage1_landmark_v161_graph import topology

TRACK = {(0,0):"TP-A",(0,1):"TP-B",(1,0):"SAP-A",(1,1):"SAP-B",(2,2):"SP"}


def revised_nodes(nodes, sides, local, prior, cfg):
    rows={}
    for i,old in nodes.items():
        r=dict(old)
        index=np.asarray(r["vertices"],int)
        side=sides[index]
        part=r["part"]
        sign = 2 if part==2 else next((s for s in (0,1) if (side==s).mean()>=cfg["side_consensus"]
                                      and not np.any(side==1-s)), -1)
        r.update(track=TRACK.get((part,sign)),geometric_side={0:"A",1:"B"}.get(sign))
        if local is not None:
            q=np.quantile(local[index],[.05,.25,.5,.75,.95],axis=0)
            r.update(median=q[2],quantiles=q,s_common=float(q[2,0]-prior["offset"][part]))
        rows[i]=r
    return rows


def offset(rows,edge,spacing):
    """Transparent signed spacing evidence shared by every topology."""
    i,j=edge
    return int(np.clip(np.rint((rows[i]["s_common"]-rows[j]["s_common"])/spacing),-4,4))


def plan_view(rows, graph, opportunities, spacing):
    return {"edges":graph,"offsets":[offset(rows,e,spacing) for e in graph],
            "original_edge_offsets":[offset(rows,e,spacing) for e in opportunities],
            "tracks":{i:r["track"] for i,r in rows.items()},
            "positions":{i:r["s_common"] for i,r in rows.items()},
            "local_centroid":{i:r["median"] for i,r in rows.items()}}


def build(card,local,sides,prior,graph_plan,solver,cfg):
    original={r["id"]:r for r in card["nodes"]}
    edges=[tuple(e) for e in card["edges"]]
    spacing=prior["spacing"]
    rebuilt=topology(original,spacing,graph_plan,solver,"E2")
    if rebuilt!=edges:
        raise ValueError("Original E2 graph no longer reproduces")
    arms={"G0":plan_view(original,edges,edges,spacing)}
    for mode,coords in (("G2",None),("G3",local)):
        rows=revised_nodes(original,sides,coords,prior,cfg["graph"])
        es=topology(rows,spacing,graph_plan,solver,"E2")
        arms[mode]=plan_view(rows,es,edges,spacing)
    arms["G0"]["learned_offsets"]=np.argmax(card["probabilities"]["learned"],axis=1)-4 if edges else []
    return arms


def qualified_nodes(card,part,level,side,cfg):
    """Reference-only node qualification. Mixed bilateral labels stay unresolved."""
    owners,tracks={},{}
    for row in card["nodes"]:
        i=row["id"]
        ix=np.asarray(row["vertices"],int)
        q=(level[ix]>0)&np.isin(part[ix],(0,1,2))
        if q.sum()<cfg["minimum_cluster_vertices"]:
            continue
        p=part[ix][q]
        l=level[ix][q]
        s=side[ix][q]
        counts=np.bincount(l,minlength=6)
        if counts.max()>=cfg["minimum_owner_purity"]*q.sum():
            owners[i]=int(counts.argmax())
        family=row["part"]
        legit=(p==family)&np.isin(s,(0,1))
        if family==2 and (p==2).mean()>=cfg["minimum_owner_purity"]:
            tracks[i]=2
        elif family<2 and legit.sum()>=cfg["minimum_cluster_vertices"] and (p==family).mean()>=cfg["minimum_owner_purity"]:
            unique=np.unique(s[legit])
            if len(unique)==1:
                tracks[i]=int(unique[0])
    return owners,tracks


def perfect_side(card,truth,prior,graph_plan,solver):
    rows={}
    for old in card["nodes"]:
        i=old["id"]
        side=truth.get(i,-1)
        rows[i]={**old,"track":TRACK.get((old["part"],side))}
    spacing=prior["spacing"]
    es=topology(rows,spacing,graph_plan,solver,"E2")
    return plan_view(rows,es,[tuple(e) for e in card["edges"]],spacing)


def score(view,owners,original,truth_track):
    e={tuple(k):v for k,v in zip(view["edges"],view["offsets"],strict=True)}
    values={k:v for k,v in e.items() if set(k)<=owners.keys()}
    original=tuple(map(tuple,original))
    q={pair:owners[pair[1]]-owners[pair[0]] for pair in combinations(sorted(owners),2)}
    same=sum(v==0 for v in q.values())
    adjacent=sum(abs(v)==1 for v in q.values())
    correct=sum(q[k]==v for k,v in values.items())
    adjacent_wrong=sum(abs(q[k])==1 and v!=q[k] for k,v in values.items())
    same_correct=sum(v==0 and q[k]==0 for k,v in values.items())
    common=[sum(q[k]==v for k,v in zip(original, offsets,strict=True) if k in q)
            for offsets in [view["original_edge_offsets"]]]
    cycles=[e[a,b]+e[b,c]!=e[a,c] for a,b,c in combinations(sorted(owners),3)
            if (a,b) in values and (b,c) in values and (a,c) in values]
    track={int(k):v for k,v in view["tracks"].items()}
    fragments=0
    for family in set(track.values())-{None}:
        sub=[k for k in owners if track[k]==family]
        fragments+=max(0,len(list(components(sub,values)))-1)
    cross=[q[k]==v for k,v in values.items() if track[k[0]] and track[k[1]] and track[k[0]]!=track[k[1]]]
    result={"edges":len(e),"qualified_edges":len(values),"qualified_nodes":len(owners),
            "qualified_connected":len({i for k in values for i in k}),"all_qualified_pairs":len(q),
            "signed_correct":correct,"same_correct":same_correct,"same_slots":same,
            "same_predicted":sum(v==0 for v in values.values()),
            "adjacent_confused":adjacent_wrong,"adjacent_slots":adjacent,
            "adjacent_on_edges":sum(abs(q[k])==1 for k in values),
            "original_pair_signed_correct":common[0],"original_pair_count":sum(k in q for k in original),
            "common_edges":len(set(e)&set(original)),"cross_track_correct":sum(cross),"cross_track":len(cross),
            "cycles":len(cycles),"contradictory_cycles":sum(cycles),
            "components":len(list(components(owners,values))),"track_fragments":fragments,
            "qualified_track_assigned":sum(track[i] is not None for i in truth_track),
            "qualified_track_correct":sum(track[i]==truth for i,truth in truth_track.items()),
            "qualified_track_count":len(truth_track)}
    if "learned_offsets" in view:
        result["archived_signed_correct"]=sum(q[k]==v for k,v in zip(original,view["learned_offsets"],strict=True)
                                             if k in q)
    return result
