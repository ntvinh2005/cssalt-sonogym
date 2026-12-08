"""Associate measured anatomical clusters before five-level numbering."""

from functools import partial
from itertools import combinations

import numpy as np

from .stage1_landmark_v132_rules import (
    absolute_paths, associations, candidates, paths, solve, tracks,
)
from .stage1_landmark_v133_priors import pair_evidence


def relation_cache(rows, priors, mode):
    by_id={r["id"]:r for r in rows}
    pairs={}
    base_mode="extent" if mode=="neighbor" else mode

    def evidence(i,j):
        key=tuple(sorted((i,j)))
        if key not in pairs:
            pairs[key]=pair_evidence(by_id[key[0]],by_id[key[1]],priors,base_mode)
        return pairs[key]

    return evidence,pairs


def group_nodes(rows, independent, prior, cfg, evidence, mode, oracle_owners=None):
    """Keep several pair-compatible groups per seed, with one vote per track."""
    source={r["id"]:r for r in rows}
    pool={p["representative"]:p for t in independent.values() for p in t["positions"]}
    for r in rows:
        if r["track"] is None and r["point_count"]>=12 and r["reliability"]>=.60:
            pool[r["id"]]={"members":[r["id"]],"representative":r["id"],"center":r["s_common"],
                            "weight":r["reliability"]}
    slots={i:source[i]["track"] or f"{source[i]['part']}-uncertain" for i in pool}
    neighbor={}
    for name,track in independent.items():
        ids=[p["representative"] for p in track["positions"]]
        for n,i in enumerate(ids):
            neighbor[i]={d:ids[n+d] for d in (-1,1) if 0<=n+d<len(ids)}
    radius=cfg["association_radius_fraction"]*prior["spacing"]
    selected={}

    def score(i,j):
        item=evidence(i,j)
        if oracle_owners and i in oracle_owners and j in oracle_owners:
            # Replace the compatibility decision while keeping the geometric weight for surviving groups.
            return 2. if oracle_owners[i]==oracle_owners[j] else -2.
        dims={"longitudinal":1,"lateral":2,"3d":3,"extent":3,"neighbor":3}[mode]
        delta=np.asarray(item["displacement_mm"])[:dims]-np.asarray(item["expected_mm"])[:dims]
        scale=np.asarray(item["expected_scale_mm"])[:dims]
        return float(item["score"]) if np.all(abs(delta)<=3.5*scale) else -2.

    def consistent(i,j):
        if mode!="neighbor":
            return False
        for k in (-1,1):
            ni,nj=neighbor.get(i,{}).get(k),neighbor.get(j,{}).get(k)
            if ni is None or nj is None:
                continue
            dis_i=abs(pool[ni]["center"]-pool[i]["center"])
            dis_j=abs(pool[nj]["center"]-pool[j]["center"])
            if .57<min(dis_i,dis_j)/prior["spacing"] and max(dis_i,dis_j)<1.55*prior["spacing"]:
                if score(ni,nj)>=cfg["pair_score_floor"]:
                    return True
        return False

    for seed in sorted(pool,key=lambda i:(pool[i]["center"],i)):
        options={}
        for i,item in pool.items():
            if slots[i]==slots[seed] or abs(item["center"]-pool[seed]["center"])>radius:
                continue
            value=score(seed,i)
            if value>=cfg["pair_score_floor"]:
                options.setdefault(slots[i],[]).append((item["weight"]+.15*np.tanh(value),i))
        beam=[(pool[seed]["weight"],(seed,))]
        for key,values in sorted(options.items()):
            extra=[]
            for goodness,group in beam:
                for _,i in sorted(values,reverse=True)[:cfg["partners_per_track"]]:
                    if any(source[j]["part"]==source[i]["part"] and
                           (source[j]["track"] is None or source[i]["track"] is None) for j in group):
                        continue
                    pair_values=[score(j,i) for j in group]
                    if min(pair_values)>=cfg["pair_score_floor"]:
                        extra.append((goodness+pool[i]["weight"]+.15*np.mean(np.tanh(pair_values)),(*group,i)))
            beam=sorted(beam+extra,reverse=True)[:cfg["group_beam"]]
        for _,group in beam:
            group=tuple(sorted(group))
            if group in selected:
                continue
            rel=max(pool[i]["weight"] for i in group)
            if rel<cfg["minimum_group_reliability"] or (len(group)==1 and rel<cfg["minimum_single_reliability"]):
                continue
            values=[pool[i]["weight"] for i in group]
            families=sorted({source[i]["part"] for i in group})
            votes=sum(min(1.25,sum(pool[i]["weight"] for i in group if source[i]["part"]==part))
                      for part in families)
            pairs=list(combinations(group,2))
            summary=np.mean([np.tanh(float(evidence(i,j)["score"])) for i,j in pairs]) if pairs else 0.
            support=np.mean([consistent(i,j) for i,j in pairs]) if pairs and mode=="neighbor" else 0.
            reward=.45+.62*votes+.29*(len(families)-1)+cfg["pair_reward"]*summary+cfg["continuity_reward"]*support
            names=[source[i]["track"] for i in group if source[i]["track"]]
            duplicates=[{"id":x,"kept":i} for i in group for x in pool[i]["members"] if x!=i]
            selected[group]={"center":float(np.average([pool[i]["center"] for i in group],weights=values)),
                "members":list(group),"families":families,"tracks":names,"missing_tracks":[t for t in
                ("TP-A","TP-B","SAP-A","SAP-B","SP") if t not in names],
                "support":float(min(1.,votes/3.5)),"quality":rel,"reward":float(reward),
                "bilateral":len(names)>len(families),"duplicate_ids":[x["id"] for x in duplicates],
                "suppression":duplicates,"lanes":sorted({lane for i in group for lane in source[i].get("lanes",())}),
                "neighbor_support":float(support)}
    return sorted(selected.values(),key=lambda p:(p["center"],p["members"]))


def anchored_ranks(forward,backward,nodes,anchor,prior,v132,limit,start,verify,*,priors,cfg):
    options=absolute_paths(forward,backward,nodes,anchor,prior,v132,limit,start,verify)
    if not options or start is not None or not anchor.get("valid"):
        return options
    spacing=prior["spacing"]
    reliable=[(i,p) for i,p in enumerate(nodes) if len(p["families"])>=2 and p["quality"]>=.65]
    for h in options:
        level=h["first_level"]
        first=nodes[h["positions"][0]]
        gap=first["center"]-anchor["s"]
        expected=prior["gap"]+(5-level)*spacing
        empirical=priors.get("start",{}).get(str(level),{}).get("consensus",{})
        n=empirical.get("anatomies",0)
        if n>=cfg["minimum_family_start_samples"]:
            expected=.50*expected+.50*empirical["median_mm"]
        uncertainty=(anchor.get("uncertainty_mm") or 5.)/1.645
        scale=np.hypot(uncertainty, max(prior["gap_sd"],empirical.get("scale_mm",0) if n else 0))
        cost=.5*((gap-expected)/scale)**2
        explained=[nodes[i]["center"] for i in h["positions"]]
        probable_l5=anchor["s"]+prior["gap"]
        clear_omission=any(abs(p["center"]-probable_l5)<.30*spacing and p["center"]<first["center"]-.38*spacing
                            and min(abs(p["center"]-s) for s in explained)>.35*spacing for _,p in reliable)
        h["baseline_anchor_cost"]=h["anchor_cost"]
        h["anchor_cost"]=float(cost)
        h["omitted_start_cost"]=float(cfg["omitted_support_penalty"]*clear_omission)
        h["score"]+=h["baseline_anchor_cost"]-cfg["anchor_penalty_multiple"]*cost-h["omitted_start_cost"]
    return sorted((h for h in options if h["score"]>.70),key=lambda h:-h["score"])


def cautious_assignment(rows,hypotheses,nodes,prior,v132,propagate,*,evidence,cfg):
    mapping,reasons=associations(rows,hypotheses,nodes,prior,v132,propagate)
    for h,m,r in zip(hypotheses,mapping,reasons,strict=True):
        members={i for node in h["positions"] for i in nodes[node]["members"]}
        for cid,level in list(m.items()):
            if cid in members:
                continue
            same_node=next(nodes[i] for i,slot in zip(h["positions"],h["slots"],strict=True)
                           if h["first_level"]-slot==level)
            other=[j for j in same_node["members"] if j!=cid]
            if not other:
                continue
            comparisons=[evidence(cid,j) for j in other]
            usable=[e for e in comparisons if not e.get("same_track",False)]
            compatible=[e["score"] for e in usable if e["score"]>=cfg["propagation_compatibility_floor"]]
            hard_conflict=sum(e["score"]<-.8 for e in usable)
            uncertain_start=h.get("anchor_cost",0)>1.5
            weak_position=(len(same_node["families"])<2 and same_node["quality"]<.78)
            if (usable and (not compatible or hard_conflict>len(compatible))) or (uncertain_start and weak_position):
                m.pop(cid)
                r[cid]="rejected_propagation"
    return mapping,reasons


def edge_view(result, checked):
    accepted={tuple(sorted((a,b))) for group in result["positions"] for a,b in combinations(group["members"],2)}
    chosen=sorted(checked,key=lambda key:(key not in accepted,-abs(float(checked[key]["score"])),key))[:120]
    return [{"ids":e.get("ordered_ids",list(key)),"delta_mm":e.get("displacement_mm"),"expected_same_mm":e.get("expected_mm"),
             "expected_adjacent_mm":e.get("expected_adjacent_mm"),
             "same_cost":e["same_cost"],"adjacent_cost":e["adjacent_cost"],"score":e["score"],
             "accepted":key in accepted,"relation":e["relation"],
             "reason":"selected measured group" if key in accepted else
                      ("neighboring-level evidence" if e["score"]<0 else "alternative group or path")}
            for key in chosen for e in (checked[key],)]


def solve_arm(rows,anchor,prior,old,cfg,priors,arm,*,mode="extent",margin=.25,best=False,
              shared=None,start=None,oracle_owners=None,oracle_nodes=None,details=True):
    """Reuse the consensus and label layers with controlled association and start switches."""
    independent,forms=shared if shared is not None else (tracks(rows,prior,old),{})
    new_group=arm in ("C1","C3","C4")
    new_start=arm in ("C2","C3","C4")
    if mode=="neighbor" and arm!="C1":
        raise ValueError("Neighbor support is evaluated only as an association ablation")
    group_key=(new_group,mode if new_group else "legacy")
    form=(*group_key,new_start)
    offline=oracle_owners is not None or oracle_nodes is not None
    if form not in forms or offline:
        if group_key in forms and not offline:
            nodes,evidence,pairs=forms[group_key]
        else:
            evidence,pairs=relation_cache(rows,priors,mode)
            nodes=oracle_nodes if oracle_nodes is not None else (
                group_nodes(rows,independent,prior,cfg,evidence,mode,oracle_owners) if new_group else
                candidates(rows,independent,prior,old,(0,1,2),"weighted"))
            if not offline:
                forms[group_key]=(nodes,evidence,pairs)
        search=({**old,"beam_per_position":cfg["absolute_beam"],"sequence_limit":cfg["absolute_paths"]}
                if new_start else old)
        fwd,rev=[paths(nodes,prior,search,old["lumbar_levels"],direction) for direction in (1,-1)]
        data=(nodes,fwd,rev,evidence,pairs)
        if not offline:
            forms[form]=data
    else:
        data=forms[form]
    nodes,fwd,rev,evidence,pairs=data
    rank=partial(anchored_ranks,priors=priors,cfg=cfg) if new_start else absolute_paths
    attach=partial(cautious_assignment,evidence=evidence,cfg=cfg) if arm=="C4" else associations
    result=solve(rows,anchor,prior,old,"B4",margin=margin,best_estimate=best,independent=independent,
                 cached=(nodes,fwd,rev),start=start,rank_paths=rank,associate=attach)
    if details:
        for group in result["positions"]:
            for i,j in combinations(group["members"],2):
                evidence(i,j)
        result["edges"]=edge_view(result,pairs)
        result["group_hypotheses"]=[{"center":p["center"],"members":p["members"],"tracks":p["tracks"],
                                     "support":p["support"],"reward":p["reward"]} for p in nodes]
        result["retained_path_nodes"]=sorted({i for _,indices,_ in fwd for i in indices})
    return result
