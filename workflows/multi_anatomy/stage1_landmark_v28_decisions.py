"""Replay exact P2 gates and compare actor-only evidence on sealed candidates."""

import argparse
from pathlib import Path

import numpy as np

from run_stage1_confirmation import file_sha256, read_json
from .stage1_landmark_v6_data import check, sealed
from .stage1_landmark_v81_data import json_value, receipt
from .stage1_landmark_v134b_rules import Numbering
from .stage1_landmark_v138_run import config
from .stage1_landmark_v164_actor import P1A, P2
from .stage1_landmark_v17_actor import context
from .stage1_landmark_v17_data import measured
from .stage1_landmark_v26 import phase_cases, upstream
from .stage1_landmark_v27 import load_scene, original_start, rerank
from .stage1_landmark_v28_capacity import MODEL, PROTOCOL
from .stage1_landmark_v28_evidence import Evidence, level_map, replacement
from .stage1_model_a_v2_actor import measurement

MODELS = ("Selected","E4",MODEL)
CONDITIONS = ("positive_S2","S2_margin","reassignment_penalty","multiple_families",
              "absolute_anchor","relative_edges")


def checks(candidate, base, valid_anchors, baseline_score, margin, margin_unit, anchor_margin, assigned):
    m = level_map(candidate)
    first0 = {i for i,l in base.items() if l==max(base.values(),default=0)}
    first1 = {i for i,l in m.items() if l==max(m.values(),default=0)}
    comparable = bool(first0 and first0==first1)
    p = candidate["comparison"]
    gains = p["anchor_gains"]
    edge = p["mean_edge_probability_change"]
    score = candidate.get("score")
    delta = score-baseline_score if score is not None and baseline_score is not None else None
    value = delta/max(margin_unit,1e-12)-candidate["reassigned"]/max(assigned,1) if delta is not None else None
    provenance = sorted({r["family"] for r in candidate["provenance"]})
    positive = delta>0 if delta is not None else None
    strength = delta>margin if delta is not None and margin is not None else None
    absolute = min(gains)>=0 and max(gains)>=anchor_margin if gains else None
    statuses = {"positive_S2":positive,"S2_margin":strength,
                "reassignment_penalty":value>0 if value is not None else None,
                "multiple_families":len(provenance)>=2,"absolute_anchor":absolute,
                "relative_edges":edge>=-1e-12 if edge is not None else None}
    if gains:
        anchor_status = "favorable" if absolute else "contradicts" if min(gains)<0 else "unfavorable"
    elif not valid_anchors:
        anchor_status = "absent"
    else:
        anchor_status = "different caudal group" if not comparable else "unavailable"
    fill = candidate["reassigned"]==0 and candidate["filled"]>0
    return {"identity":candidate["identity"],"assigned":assigned-candidate["removed"]+candidate["filled"],
            "S2_comparison":baseline_score,"S2_delta":delta,"S2_margin":margin,"risk_score":value,
            "families":provenance,"anchor_status":anchor_status,"same_caudal_group":comparable,
            "caudal_A1":sorted(first0),"caudal_proposal":sorted(first1),
            "anchor_gains":gains,"mean_edge_probability_change":edge,
            "shared_edges":p["shared_edges"],"fill_only":fill,"conditions":statuses,
            "failed":[k for k,v in statuses.items() if v is False],
            "unavailable":[k for k,v in statuses.items() if v is None],
            "failed_applicable":([] if candidate["identity"]==0 else
                                 [k for k,v in statuses.items() if v is not True and (not fill or k=="positive_S2")])}


def eligible(trace, dropped=None):
    """Original P2, with an optional single-gate relaxation for evaluator stress."""
    if trace["identity"]==0 or trace["risk_score"] is None:
        return False
    names = ("positive_S2",) if trace["fill_only"] else CONDITIONS
    return all(trace["conditions"][k] is True for k in names if k!=dropped)


def pick(inventory, traces, relaxed=None):
    options = [(t["risk_score"],c["score"],-t["identity"])
               for c,t in zip(inventory,traces,strict=True) if eligible(t,relaxed)]
    return -max(options)[-1] if options else 0


def audit(root,out,plan,phase,model,fold,sid,cfg):
    v27 = out.parent/"sonogym-v27"
    path = (out if model==MODEL else v27)/phase/"actor"/model/fold/f"{sid}.json"
    expanded = sealed(path)
    d,original,pred = load_scene(out,plan,phase,model,fold,sid)
    check(d/"actor.json",expanded["source_sha256"])
    if not expanded["s2_compatible"] or expanded["G1"] is None:
        raise ValueError("Expanded inventory has no compatible S2/P2 decision trace")
    stage=fold if fold!="final" else original["cohort"]
    setup,_,_,solver,_,_ = context(root,stage)
    raw,_,mapping = measured(Path(original["reconstruction_dir"]))
    _,_,scene = measurement(pred,raw,mapping)
    n = Numbering(scene,setup["prior"],*config())
    start = original_start(n,setup,original["anchors"],original["baseline_numbering"])
    reconstructed = rerank(n,original,pred,setup,solver,expanded["inventory"],start)
    inventory = reconstructed["candidates"]
    if any(x.get("rank")!=y.get("rank") or not np.isclose(x.get("score",0),y.get("score",0),atol=1e-8,rtol=0)
           or x["point_sha256"]!=y["point_sha256"]
           for x,y in zip(inventory,expanded["inventory"],strict=True)):
        raise ValueError("Expanded S2 scores or provenance ceased to reproduce")
    p2 = reconstructed["arms"][P2]
    top = reconstructed["arms"][P1A]
    if (p2["id"],top["id"])!=(expanded["G1"]["id"],expanded["G1"]["top"]) or (
            json_value(p2["numbering"])!=expanded["G1"]["numbering"]):
        raise ValueError("Expanded S2/P2 output differs from the sealed decision")
    base = level_map(inventory[0])
    assigned = int(np.isin(pred["membership"],list(base)).sum())
    valid = sum(a["valid"] for a in original["anchors"])
    traces = [checks(c,base,valid,reconstructed["base_s2"],reconstructed["margin"],
                     setup["margin_unit"],solver["anchor_margin"],assigned) for c in inventory]
    if pick(inventory,traces)!=p2["id"]:
        raise ValueError("Independent P2 gate trace changed the chosen candidate")
    for t in traces:
        old = reconstructed["p2"][t["identity"]]
        t["terminal_reason"] = old["reason"]
        t["eligible"] = eligible(t)
        if t["eligible"]!=(old["reason"] in ("fill-only support","absolute anchor and cross-source support")):
            raise ValueError("Per-candidate eligibility differs from P2")
    e = Evidence(original["nodes"],original["edges"],original["probabilities"]["learned"],
                 expanded["landmark"],n.prior["spacing"],cfg)
    d0 = inventory[p2["id"]]
    proposal = inventory[top["id"]]
    contrast = e.compare(level_map(proposal),level_map(d0))
    verdict = replacement(proposal,d0,contrast,cfg)
    d1 = top if verdict["accepted"] else p2
    receipt(out/"traces"/phase/model/fold/f"{sid}.json",{
        "sid":sid,"fold":fold,"model":model,"cohort":original["cohort"],"source":str(path),
        "source_sha256":file_sha256(path),"graph_source":str(d),"graph_sha256":file_sha256(d/"actor.json"),
        "checkpoint":original["model_b"],"A1":0,"S2":top["id"],"D0":p2["id"],"D1":d1["id"],
        "D1_evidence":contrast,"D1_policy":verdict,
        "D0_numbering":p2["numbering"],"D1_numbering":d1["numbering"],
        "A1_numbering":original["baseline_numbering"],"S2_numbering":top["numbering"],
        "original_P2_eligible":[0,*[t["identity"] for t in traces if t["eligible"]]],
        "relaxations":{k:{"selected":pick(inventory,traces,k),
                          "eligible":[0,*[t["identity"] for t in traces if eligible(t,k)]]} for k in CONDITIONS},
        "inventory":[{**c,"P2_conditions":t,
                      "to_A1":e.compare(level_map(c),base),"to_D0":e.compare(level_map(c),level_map(d0))}
                     for c,t in zip(inventory,traces,strict=True)],
        "landmark":expanded["landmark"],"spacing":n.prior["spacing"],
        "measured_anchor_uncertainty_mm":[a.get("uncertainty_mm") for a in original["anchors"] if a["valid"]],
        "original_count":expanded["original_count"]})
    n.clear()
    print(phase,model,sid,"trace",len(inventory),"D0/D1",p2["id"],d1["id"],flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("phase",choices=("fitting","held"))
    p.add_argument("--workers",type=int,default=1)
    p.add_argument("--shard",type=int,default=0)
    a=p.parse_args()
    cfg=read_json(PROTOCOL)
    lock=sealed(a.out/"decision_lock.json")
    for f,h in lock["code"].items():
        check(Path(f),h)
    check(a.out/"run_lock.json",lock["run"])
    _,plan=upstream(a.root)
    cases=phase_cases(plan,"held" if a.phase=="held" else "reassess")
    models=MODELS if a.phase=="held" else MODELS[:2]
    for fold,sid in cases[a.shard::a.workers]:
        for m in models:
            audit(a.root,a.out,plan,a.phase,m,fold,sid,cfg)


if __name__=="__main__":
    main()
