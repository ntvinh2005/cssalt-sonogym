"""Compare constrained grouping with the original graph and frozen numbering interfaces."""

import numpy as np

from run_stage1_confirmation import file_sha256
from .stage1_landmark_v6_data import check, sealed
from .stage1_landmark_v81_data import receipt
from .stage1_landmark_v92_evaluate import npz
from .stage1_landmark_v131_run import case_context
from .stage1_landmark_v134b_rules import Numbering
from .stage1_landmark_v138_graph import items
from .stage1_landmark_v138_run import config, measured
from .stage1_landmark_v141 import ARM, anchor_options
from .stage1_landmark_v142 import labels_of
from .stage1_landmark_v151 import STAGES
from .stage1_landmark_v153 import inputs
from .stage1_landmark_v160 import context
from .stage1_landmark_v160_graph import OFFSETS, translations
from .stage1_landmark_v161 import V160
from .stage1_landmark_v161_graph import topology
from .stage1_landmark_v162 import lock_predictions
from .stage1_landmark_v162_decode import ARMS, absolute, forest, integrate
from .stage1_landmark_v162_relation import LEARNED, design, probability, symmetric_logits
from .stage1_landmark_v163_reproduce import (
    FIT_STAGES, V161, V162, archived, neighbors, shortest_path,
)
from .stage1_landmark_v163_solver import constrained
from .stage1_transition_v155 import source_case

H0, H1R3, H1R4, H2, H3, H4 = (f"V163-{i}" for i in ("H0","H1-R3","H1-R4","H2","H3","H4"))


def component_audit(n, groups, edges, p, active, anchors, plan):
    rows = []
    prob = dict(zip(edges,p,strict=True))
    for group in groups:
        slots = dict(group)
        links = [e for e in active if set(e)<=slots.keys()]
        span = max(slots.values())
        options, selected = translations(group,n,anchors,plan)
        bridges = [e for e in links if not shortest_path(neighbors(slots,[q for q in links if q!=e]),*e)]
        rows.append({"nodes":slots, "span":span, "slots":sorted(set(slots.values())),
                     "legal":len(options), "admissible":sum(bool(q["passed"]) for q in options),
                     "starts":options, "selected":selected, "active_edges":links, "bridges":bridges,
                     "edge_confidence":[float(max(prob[e])) for e in links],
                     "different_from_mode":sum(slots[j]-slots[i]!=int(OFFSETS[prob[i,j].argmax()])
                                               for i,j in links),
                     "point_support":sum(n.by_id[i]["point_count"] for i in slots),
                     "node_reliability":{i:n.by_id[i]["reliability"] for i in slots}})
    return rows


def proxy(n, groups, active, anchors, plan, edges):
    support = sum(r["point_count"] for r in n.rows)
    assigned = blocked = 0
    for group in groups:
        mass = sum(n.by_id[i]["point_count"] for i,_ in group)
        assigned += mass
        if max(v for _,v in group)==4 and translations(group,n,anchors,plan)[1] is None:
            blocked += mass
    return {"blocked":blocked/max(1,support),"assigned":assigned/max(1,support),
            "edge_retention":len(active)/max(1,len(edges))}


def fitting(root,out,stage,plan,solver_plan):
    state, _, _, archive = context(root,stage)
    role, base, folder, *_ = state
    previous,_ = archived(root,stage)
    card = sealed(previous/"fitting.json")
    inner_index = plan["h3_validation_split"]
    inner = card["inner_splits"][inner_index]
    old = folder/f"inner-{inner_index}"
    check(old/"actor.json",inner["actor_sha256"])
    check(old/"pools.json",inner["priors_sha256"])
    ids = set(inner["validation"])
    if ids & set(card["held"]) or ids & set(inner["fit"]) or ids|set(inner["fit"])!=set(card["fit"]):
        raise ValueError("Fitting-side selection split overlaps held anatomies")
    priors = sealed(old/"pools.json")["prior"]
    graph_plan = sealed(root/V161/"protocol.json")
    cfg = config()
    cache = {}
    results = {}
    for item in items(root,archive,role,ids):
        sid = item[0]
        raw = measured(base,sid,ARM)
        n = Numbering(raw,priors,*cfg)
        cloud_path = base/"graph"/sid/"prediction.npz"
        check(cloud_path,sealed(cloud_path.with_name("actor.json"))["prediction_sha256"])
        x, visits = case_context(item,cfg[1])
        _, alternate = anchor_options(x,npz(cloud_path),visits,raw["anchor"],priors,cfg[1],cfg[0])
        anchors = [n.anchor,*alternate]
        spacing = n.prior["spacing"]
        edges = topology(n.by_id,spacing,graph_plan,solver_plan,"E2")
        f,b,_ = design(n.by_id,edges,spacing,n.priors)
        p = probability(symmetric_logits(card["models"][LEARNED],f,b),card["parameters"][LEARNED][1])
        groups,reasons = forest(n.by_id,edges,p,spacing,card["confidence_threshold"])
        fallback = [e for e,r in zip(edges,reasons,strict=True) if r=="accepted"]
        cache[sid] = n,edges,p,spacing,groups,fallback,anchors
        parts, info = constrained(n.by_id,edges,p,spacing,solver_plan,groups,fallback)
        results[sid] = {H2:{**proxy(n,parts[0] if parts else (),info["active_edges"],anchors,solver_plan,edges),
                            "solver":info}}
    if set(cache)!=ids:
        raise ValueError("Missing fitting-side validation measurements")
    blocked = sum(r[H2]["blocked"]>=plan["h3_case_blocked_support"] and r[H2]["solver"]["incumbent"]
                  for r in results.values())
    activation = blocked>=plan["h3_min_blocked_cases"]
    choice = H2
    if activation:
        for sid,(n,edges,p,spacing,groups,fallback,anchors) in cache.items():
            parts, info = constrained(n.by_id,edges,p,spacing,solver_plan,groups,fallback,
                                      deactivate=plan["h3_edge_penalty_nats"])
            results[sid][H3] = {**proxy(n,parts[0] if parts else (),info["active_edges"],anchors,solver_plan,edges),
                                "solver":info}
        reduction = np.mean([r[H2]["blocked"]-r[H3]["blocked"] for r in results.values()])
        assigned_loss = np.mean([r[H2]["assigned"]-r[H3]["assigned"] for r in results.values()])
        edge_retention = np.mean([r[H3]["edge_retention"] for r in results.values()])
        if (reduction>=plan["h3_min_blocked_reduction"] and assigned_loss<=plan["h3_max_assignment_loss"]
                and edge_retention>=plan["h3_min_retained_edges"]):
            choice = H3
    for n,*_ in cache.values():
        n.clear()
    receipt(out/"fitting"/f"{stage}.json",{"h3_active":activation,"chosen":choice,"blocked_cases":blocked,
            "cases":results,"outer_fitting":card["fit"],"outer_held":card["held"],"inner":inner,
            "source_model_sha256":file_sha256(previous/"fitting.json"),"protocol":file_sha256(out/"protocol.json")})
    print("Fitting",stage,"blocked cases",blocked,"H3",activation,"choice",choice,flush=True)


def predict(root,out,stage,plan,solver_plan):
    lock = sealed(out/"fitting_lock.json")
    historical = stage not in FIT_STAGES
    if historical:
        freeze = sealed(out/"development.json")["historical"]
    else:
        path = out/"fitting"/f"{stage}.json"
        check(path,lock["stages"][stage])
        freeze = sealed(path)
    previous, seal = archived(root,stage)
    state, *_ = context(root,stage)
    directory = out/"actor"/stage
    receipt(directory/"fitting.json",{"source_selection":freeze["chosen"],"h3_active":freeze["h3_active"],
                                     "selection_lock":file_sha256(out/"fitting_lock.json")})
    cases = {}
    for sid in seal["anatomies"]:
        archive = source_case(previous,sid,seal)
        n,pool,baseline,anchors,_ = inputs(root,sid,state)
        selected = pool[baseline["selected"]]["labels"] if baseline["selected"] is not None else None
        edges = [tuple(e) for e in archive["edges"]]
        p = np.asarray(archive["probabilities"][LEARNED]).reshape((-1,9))
        old = archive["arms"]
        fallback = old[ARMS[2]]["relative"]
        fallback = tuple(tuple(map(tuple,c)) for c in fallback[0]) if fallback else ()
        forest_edges = [e for e,r in zip(edges,archive["diagnostics"][ARMS[2]]["edge_disposition"],strict=True)
                        if r=="accepted"]
        arms = {k:old[v] for k,v in ((H0,ARMS[0]),(H1R3,ARMS[3]),(H1R4,ARMS[4]))}
        diagnostics = {}
        for arm in ((H2,H3) if freeze["h3_active"] else (H2,)):
            groups,info = constrained(n.by_id,edges,p,n.prior["spacing"],solver_plan,fallback,forest_edges,
                                      deactivate=plan["h3_edge_penalty_nats"] if arm==H3 else None)
            decision,candidates,starts = absolute(n,groups,anchors,solver_plan)
            arms[arm] = {"numbering":decision,"pool":candidates,"selected_raw":labels_of(decision),
                         "relative":groups,"absolute_candidates":starts,"disposition":info["decoder"]}
            diagnostics[arm] = {"solver":info,"components":component_audit(n,groups[0] if groups else (),
                                    edges,p,info["active_edges"],anchors,solver_plan)}
        chosen = freeze["chosen"]
        chosen_solver = diagnostics[chosen]["solver"]
        final, ranked, disposition = integrate(n,pool,arms[chosen]["pool"],baseline["numbering"],selected,anchors,state[4])
        arms[H4] = {"numbering":final,"pool":ranked,"disposition":disposition,
                    "selected_raw":ranked[0]["labels"] if disposition=="accepted graph candidate" else selected}
        r3 = old[ARMS[3]]["relative"]
        r3 = r3[0] if r3 else ()
        prior_active = (forest_edges if archive["solver"]["decoder"]!="MILP" else
                        [e for c in r3 for e in edges if set(e)<={i for i,_ in c}])
        diagnostics[H1R3] = {"solver":archive["solver"],
                             "components":component_audit(n,r3,edges,p,prior_active,anchors,solver_plan),
                             "active_edges":prior_active}
        diagnostics["archive_forest"] = component_audit(n,fallback,edges,p,forest_edges,anchors,solver_plan)
        target = directory/f"{sid}.json"
        receipt(target,{**archive,"arms":arms,"solver":chosen_solver,"constrained":diagnostics,
                        "selected_graph":chosen,"previous_actor_sha256":seal["anatomies"][sid],
                        "nodes":n.rows})
        cases[sid] = file_sha256(target)
        n.clear()
        print("Predicted",stage,sid,chosen,chosen_solver["decoder"],"certified",chosen_solver["certified"],
              "seconds",round(chosen_solver["seconds"],2),disposition,flush=True)
    receipt(directory/"seal.json",{"anatomies":cases,"fitting":file_sha256(directory/"fitting.json"),
                                    "protocol":file_sha256(out/"protocol.json")})


def dispatch(args,plan):
    root,out,stage = args.root,args.out,args.stage
    replay_lock = sealed(out/"baseline_lock.json")
    check(out/"reproduction_lock.json",replay_lock["domain"])
    solver_plan = sealed(root/V160/"protocol.json")
    if (solver_plan["solve_seconds_per_arm"],solver_plan["cap_relative"],plan["ordering_spacing"])!=(
            plan["solve_seconds"],plan["cap_relative"],.65):
        raise ValueError("The frozen optimizer settings differ")
    if args.action=="fitting":
        fitting(root,out,stage,plan,solver_plan)
    elif args.action=="lock-fitting":
        stages = {s:file_sha256(out/"fitting"/f"{s}.json") for s in FIT_STAGES}
        for s in stages:
            assert sealed(out/"fitting"/f"{s}.json")["protocol"]==file_sha256(out/"protocol.json")
        receipt(out/"fitting_lock.json",{"stages":stages,"protocol":file_sha256(out/"protocol.json")})
    elif args.action=="predict":
        predict(root,out,stage,plan,solver_plan)
    elif args.action.startswith("seal-"):
        name = args.action.split("-")[1]
        lock_predictions(out,FIT_STAGES if name=="development" else STAGES[4:],name)
    else:
        from .stage1_landmark_v163_evaluate import evaluate_stage, decide
        if args.action=="evaluate":
            evaluate_stage(root,out,stage)
        else:
            decide(root,out,plan)
