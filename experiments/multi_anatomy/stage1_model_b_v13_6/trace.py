"""Audit old ordinal option reachability with evaluator labels after actor freeze."""

import argparse
from pathlib import Path

import numpy as np

from workflows.multi_anatomy.stage1_landmark_v6_data import sealed
from workflows.multi_anatomy.stage1_landmark_v81_data import receipt
from workflows.multi_anatomy.stage1_landmark_v135a_rank import raw_order
from workflows.multi_anatomy.stage1_landmark_v134a_ordinal import _options
from workflows.multi_anatomy.stage1_landmark_v134b_data import historical
from workflows.multi_anatomy.stage1_landmark_v134b_priors import geometry, read_cache
from workflows.multi_anatomy.stage1_landmark_v134b_rules import Numbering, repair_tracks
from workflows.multi_anatomy.stage1_landmark_v136_run import (
    DEVELOPMENT_CASES, HISTORICAL_CASES, archive_actor, choice, config, group_sets,
)


def trace_level(n,owners,level,tracks,limit):
    """Exhaust required observed-track offsets with the old incremental ordering rule."""
    wanted={int(i) for i,l in owners.items() if l==level}
    required={}
    for cid in wanted:
        required.setdefault(n.by_id[cid]["track"],set()).add(cid)
    if None in required:
        return {"reachable":False,"reason":"qualified row has no old geometric track",
                "no_track":sorted(required[None])}
    options={name:_options(tracks[name],limit) for name in required}
    if any(not q for q in options.values()):
        return {"reachable":False,"reason":"required track has no retained ordinal options"}
    order=sorted(required,key=lambda name:(-options[name][0]["score"],name))
    attempts=0
    offset_compatible=0
    for slot in range(5):
        by_track={}
        for track,ids in required.items():
            choices=set()
            for h in options[track]:
                for position in h["positions"]:
                    if not ids<=set(position["members"]):
                        continue
                    offset=slot-position["slot"]
                    rel=tuple((p["slot"]+offset, p["representative"],tuple(p["members"])) for p in h["positions"])
                    if all(0<=k<5 for k,*_ in rel):
                        choices.add(rel)
            by_track[track]=sorted(choices)
        if any(not q for q in by_track.values()):
            continue
        offset_compatible+=1
        def add(i,positions):
            nonlocal attempts
            if i==len(order):
                return positions
            for options_here in by_track[order[i]]:
                attempts+=1
                updated={key:list(v) for key,v in positions.items()}
                conflict=False
                for k,c,ids in options_here:
                    if k==slot and any(str(index) in owners and owners[str(index)]!=level for index in ids):
                        conflict=True
                        break
                    updated.setdefault(k,[]).append(c)
                if conflict:
                    continue
                centers=[np.average([n.by_id[c]["s_common"] for c in updated[x]],
                         weights=[max(.08,n.by_id[c]["reliability"]) for c in updated[x]]) for x in sorted(updated)]
                if any(a>=b for a,b in zip(centers,centers[1:])):
                    continue
                match=add(i+1,updated)
                if match:
                    return match
            return None
        match=add(0,{})
        if match:
            return {"reachable":True,"reason":"required tracks can realize the clean group without beam pruning",
                    "attempts":attempts,"target_relative_slot":slot,"witness_representatives":match}
    return {"reachable":False,"reason":"no allowed incremental center order or uncontaminated target grouping"
            if offset_compatible else "required fragment grouping has no common legal track offset",
            "attempts":attempts,"common_offsets":offset_compatible}


def run(source,v135,out):
    results={}
    d=sealed(out/"development.json")["cases"]
    archived=sealed(out/"historical.json")["cohorts"]["retrospective"]["cases"]
    for case_ids,records,mode in [(DEVELOPMENT_CASES,d,"development"),(HISTORICAL_CASES,archived,"retrospective")]:
        inputs=read_cache(source,list(case_ids)) if mode=="development" else {
            q[0]:geometry(q,config()[1])[1] for q in historical(source.parent,source,mode) if q[0] in case_ids}
        for sid in case_ids:
            if mode=="development":
                previous=next(p.parent.parent for p in v135.glob(f"fold-*/actor/{sid}.json"))
                current=out/"frozen"/previous.name
            else:
                previous=v135/"locked"/mode
                current=out/"locked"/mode
            prior,head,_=choice(previous,"R2")
            n=Numbering(inputs[sid]["R2"],prior,*config())
            local=repair_tracks(n.rows,n.tracks,n.cfg,n.protocol)
            evaluated=records[sid]["R2"]
            owners=evaluated["feasibility"]["qualified_owner_clusters"]
            chosen=[l for l in range(1,6) if sum(v==l for v in owners.values())>=2]
            result={}
            for level in chosen:
                result[level]={"original":trace_level(n,owners,level,n.tracks,n.cfg["ordinal_track_hypotheses"]),
                               "local":trace_level(n,owners,level,local,12)}
            observed=archive_actor(current,sid)["R2"]
            ordered=raw_order(observed["pools"]["expanded"],head)
            desired={int(i) for i,v in owners.items() if v==3}
            ranked_l3=[]
            for i,h in enumerate(ordered,1):
                group=group_sets(h["labels"]).get(3,set())
                q={cid for cid in group if str(cid) in owners}
                if q and q<=desired:
                    ranked_l3.append({"rank":i,"score":h["score"],"source":h["source"],
                                      "qualified_members":sorted(q),"complete":q==desired})
            results[sid]={"role":mode,"traces":result,"ranked_clean_l3":ranked_l3,
                          "old_absolute_hypotheses":len(archive_actor(previous,sid)["R2"]["domains"]["0"]["pool"])}
            n.clear()
    receipt(out/"old_track_feasibility.json",results)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for field in ("source","v135","out"):
        p.add_argument(field,type=Path)
    a=p.parse_args()
    run(a.source,a.v135,a.out)
