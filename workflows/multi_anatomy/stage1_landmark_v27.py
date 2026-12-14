"""Actor-only search on sealed measured representations and original S2/P2."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np

from run_stage1_confirmation import file_sha256, read_json
from .stage1_landmark_v6_data import check, sealed
from .stage1_landmark_v81_data import json_value, receipt
from .stage1_landmark_v92_evaluate import npz
from .stage1_landmark_v134a_rules import key_of
from .stage1_landmark_v134b_rules import Numbering
from .stage1_landmark_v135a_rank import raw_order
from .stage1_landmark_v138_run import config
from .stage1_landmark_v141 import make_variant
from .stage1_landmark_v142 import labels_of
from .stage1_landmark_v162_decode import hypothesis
from .stage1_landmark_v164_actor import H0, P1A, P2, decide_case, point_labels, point_signature, rank_inputs, ranks
from .stage1_landmark_v17_actor import context
from .stage1_landmark_v17_data import measured
from .stage1_landmark_v21 import PROTOCOL as V21, card_edges
from .stage1_landmark_v21_factors import shifted
from .stage1_landmark_v22 import PROTOCOL as V22, verify_lock
from .stage1_landmark_v23 import AXIS, PROTOCOL as V23, unpack
from .stage1_landmark_v23_association import hypothesize, regions
from .stage1_landmark_v25_1_evaluate import selected_map
from .stage1_landmark_v26 import model_card, phase_cases, upstream
from .stage1_landmark_v27_solver import admissible, generate, precedence
from .stage1_model_a_v2_actor import measurement

PROTOCOL = Path("experiments/multi_anatomy/stage1_model_b_v27/protocol.json")
PRIMARY = "Selected"


def load_scene(out, plan, phase, model, fold, sid):
    previous = out.parent/"sonogym-v26"
    if phase=="held" and model==PRIMARY:
        d = out.parent/"sonogym-v25-1"/"actor"/"D1"/sid
        link = sealed(d/"routing_replay.json")
        check(d/"actor.json",link["actor"])
    else:
        stage = "reassess" if phase=="fitting" else "held"
        route_dir = previous/stage
        r = sealed(route_dir/"routes"/fold/f"{sid}.json")
        d = route_dir/"actor"/fold/r["models"][model]/"S1"/sid
        if r["sha256"][model] != model_card(sealed(previous/"lineage.json"),fold,model)["sha256"]:
            raise ValueError("Frozen representation checkpoint mismatch")
        route = sealed(d/"routing.json")
        check(d/"actor.json",route["actor"])
    card = sealed(d/"actor.json")
    expected = model_card(sealed(previous/"lineage.json"),fold,model)["sha256"]
    if card["model_b"]!=expected or card["anatomy"]!=sid:
        raise ValueError("Sealed representation lineage differs from the requested route")
    check(d/"prediction.npz",card["sha256"])
    pred = npz(d/"prediction.npz")
    selected_map(pred,card)
    return d,card,pred


def landmark(root,phase,fold,sid,pred,card,numberer):
    if phase!="held" or fold=="final":
        return [], {"status":"no eligible frozen detector route"}
    cfg = read_json(V23)
    legacy = read_json(V22)
    r = root/cfg["v22"]
    verify_lock(r)
    p = r/"actor"/f"{sid}.json"
    old = sealed(p)
    check(r/"reasoning_lock.json",old["lock"])
    detector = old["detector"]
    if old["stage"]!=fold or detector["scope"]!="held":
        raise ValueError("Model C is outside the requested detector-held route")
    v21 = read_json(V21)
    old_v21 = root/legacy["v21"]
    check(old_v21/"actor"/f"{sid}.json",old["v21_actor"])
    if fold in legacy["replicated_folds"]:
        replica = r/"detector_replicas"/fold
        split = sealed(replica/"split.json")
        frozen = sealed(replica/"inference_freeze.json")
        if sid not in split["held"] or sid in split["train"]+split["calibration"]:
            raise ValueError("Model C dependencies overlap its outer-held case")
        if detector["prediction_sha256"]!=frozen["cases"]["C1"][sid]:
            raise ValueError("Structured observation differs from frozen detector output")
        lineage = {"checkpoint_manifest":file_sha256(replica/"inference_freeze.json"),
                   "train":split["train"],"calibration":split["calibration"]}
    else:
        # V22 validates the original C1 seal, pose and ancestry from its V21 input.
        lineage = {"original_prediction_seal":detector["prediction_seal"],
                   "v21_actor":old["v21_actor"]}
    fit = sealed(old_v21/"bridge"/f"{fold}.json")
    nodes = numberer.by_id
    support = regions(card["anchors"],pred["xyz_mm"]*AXIS,cfg)
    edges = card_edges(card)
    observations = [unpack(o) for o in old["observations"]]
    spacing = numberer.prior["spacing"]
    def associate(views):
        return hypothesize("J5",nodes,edges,support,views,fit["offsets"],spacing,legacy,cfg)
    h, reasons, ambiguous = associate(observations)
    wrong, wrong_receipt, _ = associate([shifted(o,[spacing,0,0]) for o in observations])
    return ([] if ambiguous else h),{"status":detector["availability"],"source":file_sha256(p),
            "lineage":lineage,"hypotheses":h,"observations":old["observations"],
            "ambiguous":ambiguous,"association":reasons,"wrong_gap_proxy_count":len(wrong),
            "wrong_gap_proxy_association":wrong_receipt}


def legacy_inputs(numberer, inventory, anchors):
    result = []
    for c in inventory:
        for p in c["provenance"]:
            if not p.get("raw"):
                continue
            h = hypothesis(numberer,{int(i):v for i,v in p["raw"].items()},anchors,p["anchor"],
                           p["source_id"],p["source"])
            h["completed"] = {int(i):v for i,v in c["completed"].items()}
            result.append((p["family"],p["position"],c["identity"],h))
    ordered = sorted(result,key=lambda q:(("A1","H2","H3","V27").index(q[0]),q[1],q[2]))
    return [{**h,"id":i,"family":f,"identity":cid} for i,(f,_,cid,h) in enumerate(ordered)]


def original_start(n, setup, anchors, baseline):
    pool = n.verification_pool()
    ranked = raw_order(pool,setup["head"])
    if len(anchors)==1:
        return ranked[0]["labels"] if ranked else None
    result = make_variant(n,pool,ranked,{"numbering":baseline},
                          n.alignment("local")+n.alignment("longitudinal"),anchors[1:],setup)
    return result.get("selected_raw")


def rerank(n, card, pred, setup, solver, inventory, start):
    raw = legacy_inputs(n,inventory,card["anchors"])
    candidates = [{k:v for k,v in c.items() if k not in ("rank","score","raw_index","evidence")} for c in inventory]
    order = ranks(candidates,rank_inputs(raw),setup)
    payload = {"candidates":candidates,"ranked_raw":order,
               "original_assigned":int((point_labels(pred["membership"],labels_of(card["baseline_numbering"]))>0).sum())}
    archive = {**card,"arms":{H0:{"selected_raw":start}}}
    a1 = {"numbering":card["baseline_numbering"],"selected":0 if start else None}
    return decide_case(n,payload,archive,a1,card["anchors"],setup,solver["anchor_margin"])


def candidate_evidence(labels, nodes, edges, prob, anchors, hypotheses, n):
    edge = [(i,j,p[labels[j]-labels[i]+4]) for (i,j),p in zip(edges,prob,strict=True)
            if i in labels and j in labels]
    cross = [p for i,j,p in edge if nodes[i]["track"]!=nodes[j]["track"]]
    from .stage1_landmark_v134a_rules import anchor_error, label_groups, level_centers
    first = max(labels.values(), default=None)
    anchor = None
    if first is not None and any(a["valid"] for a in anchors):
        s = level_centers(label_groups(labels),nodes)[first]
        anchor = max(1/(1+anchor_error(s,first,a,n.prior,n.priors)**2) for a in anchors if a["valid"])
    return {"relative":float(np.mean([p for _,_,p in edge])) if edge else None,
            "cross_track":float(np.mean(cross)) if cross else None,
            "support":sum(nodes[i]["point_count"] for i in labels if i in nodes),
            "reliable_support":sum(nodes[i]["point_count"]*nodes[i]["reliability"] for i in labels if i in nodes),
            "sacrum":anchor,
            "landmark":sum(h["weight"]*sum(w for i,w in h["family_weights"].items() if labels.get(int(i))==5)
                           for h in hypotheses) if hypotheses else None}


def add_candidates(n,card,pred,old_inventory,trials,order):
    inventory = list(old_inventory)
    signatures = {c["point_sha256"] for c in inventory}
    base = labels_of(card["baseline_numbering"])
    base_map = point_labels(pred["membership"],base)
    anchors = card["anchors"]
    for t in trials:
        labels = t["raw"]
        if not labels:
            t["admission"] = "no solver incumbent"
            continue
        anchor = t["anchor"]
        if anchor is None:
            # Generate with the null absolute factor. S2 sees the existing measured
            # anchor, including its explicit invalid state where applicable.
            anchor = 0
        t["s2_anchor"] = anchor
        h = hypothesis(n,labels,anchors,anchor,t["trial"],"joint structural MILP")
        complete = h["completed"]
        if not admissible(complete,order):
            t["admission"] = "completion violates track precedence"
            continue
        point = point_labels(pred["membership"],complete)
        signature = point_signature(pred["vertex_index"],point)
        if signature in signatures:
            t["admission"] = "duplicate completed point-label map"
            continue
        signatures.add(signature)
        cid = len(inventory)
        changed = point!=base_map
        inventory.append({"identity":cid,"completed":complete,"point_sha256":signature,
                "provenance":[{"family":"V27","source":"joint structural MILP","source_id":t["trial"],
                               "position":t["trial"],"raw":labels,"completed":complete,"anchor":anchor}],
                "changed":int(changed.sum()),"reassigned":int((changed&(base_map>0)).sum()),
                "removed":int(((base_map>0)&(point==0)).sum()),"filled":int(((base_map==0)&(point>0)).sum()),
                "relabeled":int((changed&(base_map>0)&(point>0)).sum()),
                "affected_clusters":sum(base.get(i)!=complete.get(i) for i in base.keys()|complete.keys())})
        t.update(admission="new candidate", candidate=cid)
    return inventory


def actor(root,out,plan,phase,model,fold,sid,cfg,attempts):
    started = perf_counter()
    d, card, pred = load_scene(out,plan,phase,model,fold,sid)
    state = context(root,fold if fold!="final" else card["cohort"])
    setup,_,_,solver,_,edge_cap = state
    raw, fused, mapping = measured(Path(card["reconstruction_dir"]))
    np.testing.assert_array_equal(pred["xyz_mm"],fused["xyz_mm"])
    np.testing.assert_array_equal(pred["raw_to_fused"],mapping)
    np.testing.assert_array_equal(pred["vertex_index"],np.arange(len(fused["xyz_mm"])))
    _,_,observed = measurement(pred,raw,mapping)
    n = Numbering(observed,setup["prior"],*config())
    nodes = n.by_id
    if list(nodes)!=[r["id"] for r in card["nodes"]]:
        raise ValueError("Exact sealed graph node IDs changed")
    for old in card["nodes"]:
        if nodes[old["id"]]["s_common"]!=old["s_common"] or list(nodes[old["id"]]["vertices"])!=old["vertices"]:
            raise ValueError("Sealed node geometry or support changed")
    edges = [tuple(e) for e in card["edges"]]
    prob = card["probabilities"]["learned"]
    original = card["inventory"]
    h, observation = landmark(root,phase,fold,sid,pred,card,n) if attempts else ([],{"status":"baseline audit"})
    order = precedence(nodes,n.prior["spacing"],cfg)
    trials = generate(nodes,edges,prob,card["anchors"],h,n.prior,n.priors,solver,edge_cap,cfg,attempts) if attempts else []
    expanded = add_candidates(n,card,pred,original,trials,order)
    start = original_start(n,setup,card["anchors"],card["baseline_numbering"])
    base = rerank(n,card,pred,setup,solver,original,start)
    compatible = (base["arms"][P2]["id"]==card["selected_id"]
                  and json_value(base["arms"][P2]["numbering"])==card["numbering"]
                  and all(a.get("rank")==b.get("rank") and
                          np.isclose(a.get("score",0),b.get("score",0),rtol=0,atol=1e-8)
                          for a,b in zip(base["candidates"],original,strict=True)))
    ranking = rerank(n,card,pred,setup,solver,expanded,start) if compatible and trials else None
    receipt(out/phase/"actor"/model/fold/f"{sid}.json",
            {"sid":sid,"fold":fold,"model":model,"source":str(d),"source_sha256":file_sha256(d/"actor.json"),
             "checkpoint":card["model_b"],"cohort":card["cohort"],"s2_compatible":compatible,
             "experimental_fallback":None if ranking is not None else "exact sealed G0",
             "G0":{"id":card["selected_id"],"top":next((c["identity"] for c in original if c.get("rank")==1),0),
                   "numbering":card["numbering"],"p2":card["p2"][str(card["selected_id"])]},
             "G1":({"id":ranking["arms"][P2]["id"],"top":ranking["arms"][P1A]["id"],
                    "numbering":ranking["arms"][P2]["numbering"],"p2":ranking["p2"][ranking["arms"][P2]["id"]]}
                   if ranking is not None else None),
             "original_count":len(original),"inventory":ranking["candidates"] if ranking is not None else expanded,
             "solver":trials,"hard_order":order,"landmark":observation,
             "seconds":perf_counter()-started,"evidence":{c["identity"]:candidate_evidence(
                 {int(i):v for i,v in c["completed"].items()},nodes,edges,prob,card["anchors"],h,n)
                 for c in expanded}})
    n.clear()
    print(phase, model, sid, len(original), len(expanded), compatible, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("out",type=Path)
    parser.add_argument("phase",choices=("baseline","fitting","held"))
    parser.add_argument("--workers",type=int,default=1)
    parser.add_argument("--shard",type=int,default=0)
    args = parser.parse_args()
    cfg = read_json(PROTOCOL)
    _, plan = upstream(args.root)
    lock = sealed(args.out/"protocol_lock.json")
    for p,digest in lock["files"].items():
        check(Path(p),digest)
    phase = args.phase
    cases = phase_cases(plan,"held" if phase!="fitting" else "reassess")
    control = sealed(args.out/"capacity.json")["selected"]
    if phase=="held":
        fitting = sealed(args.out/"method_lock.json")
        check(args.out/"protocol_lock.json",fitting["protocol"])
        attempts = None
    else:
        attempts = cfg["extended_attempts"] if phase=="fitting" else 0
    for fold,sid in cases[args.shard::args.workers]:
        for model in (PRIMARY,control):
            target_phase = "held" if phase=="baseline" else phase
            if phase=="baseline":
                # Baseline feasibility audit is written separately from the later
                # held experiment and consumes only immutable archived predictions.
                from .stage1_landmark_v27_evaluate import baseline_case
                baseline_case(args.root,args.out,plan,model,fold,sid,cfg)
            else:
                budget = fitting["attempts"][fold]["attempts"] if phase=="held" else attempts
                actor(args.root,args.out,plan,target_phase,model,fold,sid,cfg,budget)


if __name__=="__main__":
    main()
