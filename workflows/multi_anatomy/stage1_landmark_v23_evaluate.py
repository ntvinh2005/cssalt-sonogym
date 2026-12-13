"""Evaluate correspondence, controlled oracle interventions and the fixed candidate pool."""

import argparse
from collections import Counter
import os
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.spatial.distance import cdist

from run_stage1_confirmation import file_sha256,read_json
from .stage1_landmark_v6_data import check,sealed
from .stage1_landmark_v18 import PROTOCOL as V18,inputs
from .stage1_landmark_v18_evaluate import reference_counts
from .stage1_landmark_v19_evaluate import COMPARISONS,SCOPES,boot,case_catastrophe,summarize,write_csv
from .stage1_landmark_v21 import PROTOCOL as V21
from .stage1_landmark_v21_evaluate import visibility
from .stage1_landmark_v21_factors import structured
from .stage1_landmark_v22 import PROTOCOL as V22,score_candidates
from .stage1_landmark_v22_evaluate import detector_summary
from .stage1_landmark_v22_graph import conditional,contrasts
from .stage1_landmark_v23 import AXIS,PROTOCOL,FrozenGraph,lock,scene_inputs,unpack
from .stage1_landmark_v23_association import ARMS,family_weights,hypothesize,l5_options,reweight,s1_options,track
from .stage1_landmark_v81_data import json_value,receipt
from .stage1_landmark_v92_evaluate import npz
from .stage1_transition_v152_data import CASE_LABELS
from .stage1_transition_v152_evaluate import error_stats

ACTUAL = ("T0","T1","T2","T3","T4","T5")
ORACLES = ("O1","O2","O3","G2","G3","O4","O5","O6","I_actual","O7_O4","O7_O5","O7_O6")
GAP_NAMES = ("L5-S1","L4-L5","L3-L4","L2-L3","L1-L2")
OLD_SCOPES = ("original_7","additional_21","D28")


def reproduce(root,out,sid,cfg):
    old = root/cfg["v22"]
    new = out/"reproduction"
    fields = {
        "actor":("choices","state","detector","observations","nominal_admissible","scores","reason","counts"),
        "evaluator":("selection","stress","oracle_associations","visibility","denominators","detector","associations"),
    }
    provenance = {}
    for sub,keys in fields.items():
        a,b = (sealed(p/sub/f"{sid}.json") for p in (old,new))
        for k in keys:
            if a[k]!=b[k]:
                raise ValueError(f"V22 exact replay differs on {sid}/{sub}/{k}")
        provenance[sub] = file_sha256(old/sub/f"{sid}.json")
    return provenance


def truth_domains(root,v17,sid,pred,nodes,cfg,ev):
    path = v17/"evaluation"/f"{sid}.npz"
    check(path,ev["reference_sha256"])
    archive = sealed(root/"stage1-model-b-v18"/"actor"/"R2"/f"{sid}.json")
    arm = archive["arm"]
    ref = npz(path)
    np.testing.assert_array_equal(pred["vertex_index"],ref[f"{arm}_vertex_index"])
    owner,part,side = (ref[f"{arm}_reference_{p}"] for p in ("level","part","side"))
    classified = (owner>0)&np.isin(part,(0,1,2))
    counts = reference_counts(pred["membership"],owner,classified)
    truth = {}
    for i,c in counts.items():
        n = int(c.sum())
        q = int(c.argmax())
        if i not in nodes or n<cfg["qualified_reference_points"] or c[q]<cfg["qualified_reference_purity"]*n:
            continue
        match = classified & (pred["membership"]==i) & (owner==q)
        fam = Counter(zip(part[match].tolist(),side[match].tolist(),strict=True)).most_common(1)[0]
        truth[i] = {"level":q,"part":int(fam[0][0]),"side":int(fam[0][1]),"qualified_points":n,
                    "level_purity":c[q]/n,"family_purity":fam[1]/int(match.sum())}
    return part,truth


def observed_reference(root,plan,sid):
    path = root/plan["v154"]/"annotations"/f"{sid}.npz"
    check(path,sealed(path.with_suffix(".json"))["arrays_sha256"])
    return npz(path)


def classify_mode(rows,cfg):
    """Use one vote per scan lane and preserve unavailable or mixed reference."""
    lanes = {}
    for q in rows:
        if q["identity"]!="unresolved":
            lanes.setdefault(q["lane"],[]).append(q["identity"])
    if len(lanes)<cfg["minimum_mode_identity_lanes"]:
        return "unresolved",None,len(lanes)
    votes = []
    for row in lanes.values():
        k,n = Counter(row).most_common(1)[0]
        votes.append(k if n/len(row)>=cfg["mode_identity_fraction"] else "mixed")
    k,n = Counter(votes).most_common(1)[0]
    if k=="mixed" or n/len(votes)<cfg["mode_identity_fraction"]:
        return "mixed",None,len(lanes)
    return ("correct" if k=="L5-S1" else "incorrect"),k,len(lanes)


def gap_identity(root,sid,old,fit,regions,cfg,v21,reference,actor,construct):
    if old["detector"]["scope"]!="held":
        return {"modes":[],"frames":[],"original_mode_count":0}
    annotation = root/v21["detector"]/"annotations"/f"{sid}.npz"
    check(annotation,sealed(annotation.with_suffix(".json"))["sha256"])
    legacy = npz(annotation)
    public = root/v21["detector"]/"public"/f"{sid}.npz"
    check(public,sealed(public.with_suffix(".json"))["sha256"])
    with np.load(public,allow_pickle=False) as f:
        np.testing.assert_array_equal(f["frame"],reference["frame"])
        np.testing.assert_array_equal(f["lane"],reference["lane"])
    lookup = {int(frame):i for i,frame in enumerate(reference["frame"])}
    frames = []
    for q in old["detector"]["accepted"]:
        i = lookup[q["frame"]]
        xyz = np.asarray(q["world"])
        category = CASE_LABELS[int(legacy["category"][i])]
        qualified = np.flatnonzero(reference["status"][i]==6)
        distances = np.linalg.norm(reference["xyz"][i,qualified]*AXIS-xyz,axis=2).max(axis=1)
        j = int(distances.argmin()) if len(distances) else None
        if j is not None and distances[j]<=cfg["direct_acquisition_link_mm"]:
            identity = GAP_NAMES[int(qualified[j])]
        else:
            identity = {"positive":"L5-S1","L4-L5":"L4-L5","other lumbar gap":"other gap",
                        "sacral":"sacral-only"}.get(category,"unresolved")
        delta = (xyz-legacy["xyz"][i]*AXIS) if category=="positive" else None
        peak = {"local":[xyz]}
        s1 = s1_options(regions,peak,cfg)
        frames.append({"frame":q["frame"],"lane":q["lane"],"category":category,"identity":identity,
                       "paired_geometry_match":j is not None and distances[j]<=cfg["direct_acquisition_link_mm"],
                       "score":q["score"],"signed_error_mm":delta,
                       "s1_contact":bool(s1 and s1[0]["cost"]<=cfg["s1_verified_maximum_cost"])})
    modes = []
    v22_obs = [unpack(o) for o in old["observations"]]
    for index,mode in enumerate(old["detector"]["modes"]):
        support = [frames[j] for j in mode["indexes"]]
        label,gap,known = classify_mode(support,cfg)
        detected = [old["detector"]["accepted"][j] for j in mode["indexes"]]
        views = structured([q["world"] for q in detected],fit["fitting_extent"],fit["fit_endpoint_offset"],
                           lanes=[q["lane"] for q in detected],minimum_lanes=2)
        view = None
        if views:
            pairs = {tuple(np.asarray(item["world"]).ravel()) for item in detected}
            overlap = [len(pairs & {tuple(p.ravel()) for p in o["pairs"]})/len(o["pairs"]) for o in v22_obs]
            if overlap and max(overlap)>=.5:
                view = int(np.argmax(overlap))
            views["confidence"] = float(np.median([q["score"] for q in detected]))
            h,audit,_ = construct("J5",[views])
            new_pass = bool(h)
        else:
            new_pass = False
            audit = []
        original_pass = old["detector"]["availability"]=="accepted landmark" and view is not None
        actual_pass = view is not None and any(h["mode"]==view for h in actor["arms"]["J5"]["hypotheses"])
        errors = np.asarray([q["signed_error_mm"] for q in support if q["identity"]=="L5-S1" and
                             q["signed_error_mm"] is not None],dtype=float).reshape(-1,2,3)
        modes.append({"mode":index,"classification":label,"identity":gap,"qualified_lanes":known,"lanes":mode["lanes"],
                      "frame_count":len(support),"identities":dict(Counter(q["identity"] for q in support)),
                      "original_pass":original_pass,"joint_pass":actual_pass,"available_to_joint_gate":view is not None,
                      "structured_gate_pass":new_pass,"s1_verified":bool(audit and audit[0]["identity_verified"]),
                      "v22_mode_index":view,"l5_error":error_stats(errors[:,0]),"s1_error":error_stats(errors[:,1])})
    return {"modes":modes,"frames":frames,"original_mode_count":len(old["detector"]["modes"])}


def compatible_regions(regions,obs,part,cfg):
    if obs is None:
        return []
    good = []
    by_id = {r["id"]:r for r in regions}
    for r in s1_options(regions,obs,cfg):
        labels = part[by_id[r["id"]]["vertices"]]
        relevant = np.isin(labels,(0,1,2,3))
        correct = labels==3
        if correct.sum()>=cfg["qualified_reference_points"] and correct.sum()>=cfg["qualified_reference_purity"]*relevant.sum():
            if r["verified_views"]>=1:
                good.append(r["id"])
    return good


def balanced_hypotheses(groups,obs,cost,sacra,nodes,legacy):
    if not groups:
        return []
    return reweight([{"mode":0,"members":members,"family_weights":family_weights(members,nodes),
                      "node":members[0],"cost":cost,"sacrum":sacrum,"confidence":obs.get("confidence",1.)}
                     for members in groups for sacrum in sacra],legacy["null_weight"])


def association_result(hypotheses,truth,nodes,sacrum):
    """Separate hypotheses, unique nodes, measured mass and ownership availability."""
    rows = []
    union = sorted({i for h in hypotheses for i in h["members"]})
    qualified = [i for i in union if i in truth]
    correct = [i for i in qualified if truth[i]["level"]==5]
    known_sacrum = None if sacrum is None else set(sacrum)
    def same_family(i):
        part,side = track(nodes[i]).split(":") if nodes[i]["part"]!=2 else ("2","M")
        return int(part)==truth[i]["part"] and {"L":0,"R":1,"M":2}.get(side,-2)==truth[i]["side"]
    for h in hypotheses:
        known = [i for i in h["members"] if i in truth]
        l5 = [i for i in known if truth[i]["level"]==5]
        family = [i for i in l5 if same_family(i)]
        rows.append({"mode":h["mode"],"members":h["members"],"cost":h["cost"],"weight":h["weight"],
                     "sacrum":h["sacrum"],"qualified_nodes":len(known),"l5_nodes":len(l5),
                     "family_matches":len(family),"purity":len(l5)/len(known) if known else None,
                     "all_members_l5":len(l5)==len(h["members"]),"sacrum_match":
                      h["sacrum"] in known_sacrum if h["sacrum"] is not None and known_sacrum else None,
                     "qualified_owner":{i:truth.get(i) for i in h["members"]}})
    return {"hypotheses":rows,"nodes":len(union),"qualified":len(qualified),"correct":len(correct),
            "correct_family":sum(same_family(i) for i in correct),
            "known_l5":sum(t["level"]==5 for t in truth.values()),
            "numerator_mass":sum(nodes[i]["point_count"] for i in correct),
            "qualified_mass":sum(nodes[i]["point_count"] for i in qualified),
            "total_mass":sum(nodes[i]["point_count"] for i in union),
            "wrong_lumbar":dict(Counter(truth[i]["level"] for i in qualified if i not in correct))}


def flow(state,truth,cfg):
    nodes = state["nodes"]
    output = []
    sources = {i for h in state["hypotheses"] for i in h.get("members",[h["node"]])}
    for k in ("P3","P4","P5"):
        effect,kl = contrasts(state,k)
        p = conditional(state["belief"][k])
        q = conditional(state["null"][k])
        for index,i in enumerate(nodes):
            rank = np.sort(p[index])
            path = state["paths"].get(str(i),state["paths"].get(i))
            output.append({"node":i,"graph":k,"directly_associated":i in sources,
                           "distance":len(path)-1 if path else None,"truth":truth.get(i,{}).get("level"),
                           "inferred":int(p[index].argmax())+1,"without_c":int(q[index].argmax())+1,
                           "l5_shift":float(effect[index,4]),"information_nats":float(kl[index]),
                           "informative":kl[index]>=cfg["margin_null_kl_min_nats"],
                           "entropy_nats":-float(np.dot(p[index],np.log(np.maximum(p[index],1e-12)))),
                           "margin":float(rank[-1]-rank[-2])})
    return output


def evaluate_case(root,out,sid,v17,cfg):
    started = perf_counter()
    legacy = read_json(V22)
    v21 = read_json(V21)
    replay = reproduce(root,out,sid,cfg)
    old,pred,card,pool,nodes,fit,edges,prior,regions = scene_inputs(root,sid,v17,cfg)
    ev = sealed(root/cfg["v22"]/"evaluator"/f"{sid}.json")
    a_path = out/"actor"/f"{sid}.json"
    actor = sealed(a_path)
    check(out/"interface_lock.json",actor["lock"])
    check(root/cfg["v22"]/"actor"/f"{sid}.json",actor["v22_actor"])
    part,truth = truth_domains(root,v17,sid,pred,nodes,cfg,ev)
    l5 = sorted(i for i,t in truth.items() if t["level"]==5)
    reference = observed_reference(root,v21,sid)
    vis,ideal,observed,wrong = visibility(root,v21,sid,fit)
    archive = sealed(root/v21["v20"]/"evaluator"/f"{sid}.json")
    metrics = archive["candidate_metrics"]
    base = old["choices"]["P0"]
    if set(map(int,metrics))!=set(pool) or max(m["native"] for m in metrics.values())!=ev["pool_oracle"]:
        raise ValueError("Candidate evaluator did not reproduce")
    graph = FrozenGraph(nodes,edges,card["anchors"],prior,legacy)

    def construct(arm,views):
        return hypothesize(arm,nodes,edges,regions,views,fit["offsets"],prior["prior"]["spacing"],legacy,cfg)

    identity = gap_identity(root,sid,old,fit,regions,cfg,v21,reference,actor,construct)
    ref_ideal = compatible_regions(regions,ideal,part,cfg)
    ref_observed = compatible_regions(regions,observed,part,cfg)
    geo_ideal = construct("J4",[ideal] if ideal else [])
    geo_observed = construct("J4",[observed] if observed else [])

    def matched_cost(rows):
        return min((h["cost"] for h in rows),default=legacy["anchor_cost_limit"])

    h4 = balanced_hypotheses([(i,) for i in l5],ideal,matched_cost(geo_ideal[0]),[None],nodes,legacy) if ideal else []
    h5 = balanced_hypotheses([tuple(l5)],ideal,matched_cost(geo_ideal[0]),ref_ideal,nodes,legacy) if ideal and l5 else []
    linked, direct, indirect = [],[],[]
    if observed:
        geometric = l5_options(nodes,observed,fit["offsets"],cfg)
        margin = np.asarray(observed["pairs"][:,0])
        for i in l5:
            points = pred["xyz_mm"][np.asarray(nodes[i]["vertices"],dtype=int)]*AXIS
            d = float(cdist(points,margin).min()) if len(points) else np.inf
            if d<=cfg["direct_acquisition_link_mm"]:
                direct.append(i)
            elif i in geometric and geometric[i]["cost"]<=legacy["anchor_cost_limit"]:
                indirect.append(i)
        linked = sorted(direct+indirect)
    h6 = balanced_hypotheses([tuple(linked)],observed,matched_cost(geo_observed[0]),ref_observed,nodes,legacy) if linked else []
    compatible_actual = {m["v22_mode_index"] for m in identity["modes"] if m["classification"]=="correct"
                         and m["v22_mode_index"] is not None}
    actual_obs = [unpack(o) for i,o in enumerate(old["observations"]) if i in compatible_actual]
    # Same measured geometry and confidence on verified correct detected modes. Supply only
    # measured L5 member identities and S1-compatible regions to the evaluator interface.
    h_actual = []
    if actual_obs and l5 and ref_observed:
        h_actual = balanced_hypotheses([tuple(l5)],actual_obs[0],
                    matched_cost(actor["arms"]["J4"]["hypotheses"]),ref_observed,nodes,legacy)

    def measure(candidate,ranking=None):
        result = metrics[str(candidate)]
        order = [metrics[str(i)]["native"] for i in (ranking or [candidate])]
        return {"id":candidate,**result,"native_regret":ev["pool_oracle"]-result["native"],
                "top3":max(order[:3]),"top5":max(order[:5]),
                "rank_best":next((i+1 for i,n in enumerate(order) if n==ev["pool_oracle"]),None),
                "newly_catastrophic":{c:case_catastrophe(result,{"fixed_lumbar":ev["baseline"][c]["lumbar"]},
                          ev["denominators"]["lumbar"],.2) for c in COMPARISONS}}

    def rank(state,arm="P5"):
        scores = score_candidates(pool,base,nodes,state,arm)
        order = sorted(pool,key=lambda i:(-scores[i]["score"],i!=base,i))
        return measure(order[0],order)

    selection = {k:measure(i) for k,i in actor["choices"].items()}
    for k,arm in (("T3","P3"),("T4","P5")):
        selection[k] = rank(actor["arms"]["J5"]["state"],arm)
        if selection[k]["id"]!=actor["choices"][k]:
            raise ValueError("Actor rank export changed")
    selection.update({"O1":ev["selection"]["O1"],"O2":ev["selection"]["Ideal_P5"],"O3":ev["selection"]["Observed_P5"]})
    oracle_hypotheses = {"O4":h4,"O5":h5,"O6":h6,"I_actual":h_actual}
    oracle = {}
    flows = {"J0":flow(old["state"],truth,legacy),"J3":flow(actor["arms"]["J3"]["state"],truth,legacy),
             "J4":flow(actor["arms"]["J4"]["state"],truth,legacy),"J5":flow(actor["arms"]["J5"]["state"],truth,legacy)}
    for key,h in (("G2",geo_ideal[0]),("G3",geo_observed[0]),*oracle_hypotheses.items()):
        state = graph.infer(h)
        selection[key] = rank(state)
        flows[key] = flow(state,truth,legacy)
        oracle[key] = {"hypotheses":h,"direct":rank(state,"P3"),"single":rank(state,"P4"),
                       "belief":state["belief"],"null":state["null"],"nodes":state["nodes"],"paths":state["paths"]}
    ceiling = {}
    for key,h in oracle_hypotheses.items():
        if key=="I_actual":
            continue
        matching = [k for k,z in pool.items() if any(all(z.get(i)==5 for i in q["members"]) for q in h)]
        native = max(matching,key=lambda k:(metrics[str(k)]["native"],-k)) if matching else None
        lumbar = max(matching,key=lambda k:(metrics[str(k)]["lumbar"],-k)) if matching else None
        ceiling[key] = {"available":bool(h),"compatible_candidates":len(matching),
                        "native_optimum":measure(native) if native is not None else None,
                        "lumbar_optimum":measure(lumbar) if lumbar is not None else None}
        selection["O7_"+key] = measure(native if native is not None else base)
    association = {k:{**association_result(r["hypotheses"],truth,nodes,ref_observed if observed else None),
                      "ambiguous":r.get("ambiguous",False),"ranking":r["ranking"]}
                   for k,r in actor["arms"].items()}

    wrong_local = structured(reference["xyz"][reference["status"][:,1]==6,1]*AXIS,fit["fitting_extent"],
                              fit["fit_endpoint_offset"],lanes=reference["lane"][reference["status"][:,1]==6],
                              minimum_lanes=2)
    tests = {}
    for name,view in (("full_correct",ideal),("full_wrong",wrong),("local_correct",observed),("local_wrong",wrong_local)):
        h,audit,ambig = construct("J5",[view] if view else [])
        tests[name] = {"available":view is not None,"accepted":bool(h),"ambiguous":ambig,"reason":
                       audit[0]["reason"] if audit else "no evidence","selected":rank(graph.infer(h))}
    tests["V22_wrong"] = {"available":wrong is not None,"selected":ev["stress"]["wrong_L4-L5"]["P5"]}

    headroom = max(m["lumbar"] for m in metrics.values())-selection["T0"]["lumbar"]
    flags = []
    if not ev["detector"]["held"]:
        flags.append("no held route")
    elif not old["observations"]:
        flags.append("no admitted spatial mode")
    if any(q["classification"] in {"mixed","incorrect"} and q["original_pass"] for q in identity["modes"]):
        flags.append("original accepted mixed or incorrect identity")
    if old["observations"] and not actor["arms"]["J5"]["hypotheses"]:
        flags.append("joint correspondence unavailable or rejected")
    if headroom <= 42 and ev["perfect"]-ev["pool_oracle"]>=50:
        flags.append("candidate availability")
    if not observed:
        flags.append("no two-lane paired-echo oracle")
    if h5 and selection["O5"]["lumbar"]<max(m["lumbar"] for m in metrics.values()):
        flags.append("graph or candidate ranking residual with ideal association")
    if selection["T4"]["lumbar"]>selection["T5"]["lumbar"]:
        flags.append("emission evidence")
    receipt(out/"evaluator"/f"{sid}.json",{"sid":sid,"stage":old["stage"],"cohort":old["cohort"],
        **{k:ev[k] for k in ("denominators","comparators","baseline","shared_same","perfect","pool_oracle","detector")},
        "selection":selection,"identity":identity,"reproduced":replay,"association":association,
        "oracle":oracle,"ceiling":ceiling,"visibility":vis,"stress":tests,"flow":flows,"candidate_lumbar_headroom":headroom,
        "l5_full":l5,"linked_direct":direct,"linked_indirect":indirect,"l5_unsupported":sorted(set(l5)-set(linked)),
        "sacrum_full":ref_ideal,"sacrum_observed":ref_observed,"flags":flags,"actor_sha256":file_sha256(a_path),
        "reason":actor["reason"],"proposal_failures":actor["failures"].get(str(actor["choices"]["T4"]),[]),
        "actor_seconds":actor["seconds"],"seconds":perf_counter()-started})
    print(sid,actor["choices"],len(l5),len(linked),flags,flush=True)


def association_summary(cases):
    result = {}
    for arm in ARMS:
        records = [r["association"][arm] for r in cases]
        valid = [r for r in records if r["qualified"]]
        flat = [h for row in records for h in row["hypotheses"]]
        truths = [h for h in flat if h["qualified_nodes"]]
        regions = [h for h in flat if h["sacrum_match"] is not None]
        chosen = [max(r["hypotheses"],key=lambda h:h["weight"]) for r in records if r["hypotheses"]]
        result[arm] = {"cases":len(records),"available":len(chosen),"ambiguous":sum(r["ambiguous"] for r in records),
                       "hypotheses":len(flat),"hypotheses_with_ownership":len(truths),
                       "hypothesis_member_qualified":sum(h["qualified_nodes"] for h in flat),
                       "hypothesis_member_l5":sum(h["l5_nodes"] for h in flat),
                       "multi_node_groups":sum(len(h["members"])>1 for h in flat),
                       "fully_qualified_all_l5_groups":sum(h["all_members_l5"] for h in flat),
                       "top_all_l5_groups":sum(h["all_members_l5"] for h in chosen),
                       "macro_precision":float(np.mean([r["correct"]/r["qualified"] for r in valid])) if valid else None,
                       "macro_group_purity":float(np.mean([h["purity"] for h in truths])) if truths else None,
                       "sacrum_qualified":len(regions),"sacrum_supported":sum(h["sacrum_match"] for h in regions),
                       "wrong_lumbar":dict(Counter(k for r in records for k,v in r["wrong_lumbar"].items() for _ in range(v))),
                       **{k:sum(r[k] for r in records) for k in ("nodes","qualified","correct","correct_family","known_l5",
                                                               "numerator_mass","qualified_mass","total_mass")}}
    return result


def ranking_report(rows,cfg):
    summaries = []
    for arm in ("J0","J3","J4","J5","G2","G3","O4","O5","O6","I_actual"):
        for graph in ("P3","P4","P5"):
            data = [item for r in rows for item in r["flow"][arm] if item["graph"]==graph and item["truth"] is not None]
            for scope in ("all","associated","one_hop","two_hops","three_plus","unreachable"):
                group = [v for v in data if scope=="all" or
                         (scope=="associated" and v["directly_associated"]) or
                         (scope=="one_hop" and v["distance"]==1) or (scope=="two_hops" and v["distance"]==2) or
                         (scope=="three_plus" and v["distance"] is not None and v["distance"]>=3) or
                         (scope=="unreachable" and v["distance"] is None)]
                if not group:
                    continue
                summaries.append({"arm":arm,"graph":graph,"distance":scope,"nodes":len(group),
                    "correct":sum(v["inferred"]==v["truth"] for v in group),
                    "without_c":sum(v["without_c"]==v["truth"] for v in group),
                    "above_information_threshold":sum(v["informative"] for v in group),
                    "maximum_information_nats":max(v["information_nats"] for v in group),
                    "mean_l5_shift":float(np.mean([v["l5_shift"] for v in group])),
                    "median_entropy_nats":float(np.median([v["entropy_nats"] for v in group])),
                    "median_margin":float(np.median([v["margin"] for v in group]))})
    return summaries


def summarize_cases(out,cfg):
    legacy = read_json(V22)
    rows = [sealed(p) for p in sorted((out/"evaluator").glob("s*.json"))]
    counts = {k:sum(r["counts"][k] for r in (sealed(p) for p in sorted((out/"actor").glob("s*.json"))))
              for k in ("maps","nodes","edges")}
    if len(rows)!=44 or counts!={"maps":1167,"nodes":2136,"edges":5235}:
        raise ValueError("The frozen 44-scene inventory changed")
    scopes = {"original_7":[r for r in rows if r["stage"]==legacy["original_fold"]],
              "additional_21":[r for r in rows if r["stage"] in legacy["replicated_folds"]],
              "D28":[r for r in rows if r["cohort"]=="D28"],"all44":rows,
              **{k:[r for r in rows if r["cohort"]==k] for k in ("calibration","retrospective")}}
    tables = {k:summarize(rr,legacy,(*ACTUAL,*ORACLES)) for k,rr in scopes.items()}
    d28 = tables["D28"]
    if [d28[k]["lumbar"] for k in ("T0","T1","T2","O1")] != [11479,10862,11635,12754]:
        raise ValueError("The sealed actor/evaluator baseline was not reproduced")
    if d28["O1"]["native"]!=32040:
        raise ValueError("Candidate oracle did not reproduce")
    t5 = d28["T5"]
    same = t5["vs_same"]
    promotion = {"lumbar_gain":t5["lumbar"]-d28["T0"]["lumbar"],"full_gain":t5["full"]-d28["T0"]["full"],
                 "anatomies_improved":same["lumbar"]["fixed_improved_cases"],
                 "new_catastrophes":same["catastrophes"],
                 "full_preservation":same["full"]["ratio"],"lumbar_preservation":same["lumbar"]["ratio"]}
    promotion["component"] = (promotion["lumbar_gain"]>=legacy["min_advancement_bins"] and promotion["full_gain"]>=0
                              and promotion["anatomies_improved"]>=legacy["min_advancement_anatomies"]
                              and not promotion["new_catastrophes"] and same["lumbar"]["fixed_ci"][0]>0
                              and min(promotion["full_preservation"],promotion["lumbar_preservation"])>=legacy["min_preservation"])
    association = {k:association_summary(scopes[k]) for k in OLD_SCOPES}
    stress = []
    modes = []
    detector = {k:detector_summary(scopes[k]) for k in OLD_SCOPES}
    identity = []
    flow_rows = []
    ceilings = []
    for scope, group in scopes.items():
        if scope in OLD_SCOPES:
            flow_rows.extend({"scope":scope,**row} for row in ranking_report(group,cfg))
            for cls in ("correct","incorrect","mixed","unresolved"):
                mode = [m for r in group for m in r["identity"]["modes"] if m["classification"]==cls]
                modes.append({"scope":scope,"class":cls,"total":len(mode),
                              **{key:sum(m[key] for m in mode) for key in ("original_pass","joint_pass","available_to_joint_gate",
                                                                            "structured_gate_pass","s1_verified")}})
            for name in ("L5-S1","L4-L5","other gap","L3-L4","L2-L3","L1-L2","sacral-only","unresolved"):
                valid = [f for r in group for f in r["identity"]["frames"] if f["identity"]==name]
                identity.append({"scope":scope,"identity":name,"accepted_frame_margins":len(valid),
                                 "s1_contact":sum(x["s1_contact"] for x in valid),"paired_geometry_match":
                                 sum(x["paired_geometry_match"] for x in valid)})
        for name in group[0]["stress"]:
            s = [r["stress"][name] for r in group]
            use = [q["selected"] for q in s]
            stress.append({"scope":scope,"test":name,"available":sum(q["available"] for q in s),
                           "admitted":sum(q.get("accepted",False) for q in s) if name!="V22_wrong" else None,
                           "fixed_lumbar":sum(q["lumbar"] for q in use),
                           "gained":sum(q["vs_same"]["lumbar"]["gained"] for q in use),
                           "damaged":sum(q["vs_same"]["lumbar"]["damaged"] for q in use),
                           "new_catastrophes":sum(q["newly_catastrophic"]["vs_same"] for q in use)})
        for arm in ("O4","O5","O6"):
            compatible = [r for r in group if r["ceiling"][arm]["compatible_candidates"]>0]
            ceilings.append({"scope":scope,"arm":arm,"oracle_available":sum(r["ceiling"][arm]["available"] for r in group),
                "compatible_anatomies":len(compatible),"compatible_candidates":sum(r["ceiling"][arm]["compatible_candidates"] for r in group),
                "best_compatible_native":sum(r["ceiling"][arm]["native_optimum"]["native"] for r in compatible),
                "best_compatible_lumbar":sum(r["ceiling"][arm]["lumbar_optimum"]["lumbar"] for r in compatible),
                "unconstrained_native_on_same_cases":sum(r["pool_oracle"] for r in compatible),
                "perfect_cluster_on_same_cases":sum(r["perfect"] for r in compatible),
                "selected_native_on_same_cases":sum(r["selection"][arm]["native"] for r in compatible)})
    cohort_rows = []
    for scope, tab in tables.items():
        for arm,stats in tab.items():
            cohort_rows.append({"scope":scope,"arm":arm,**{k:v for k,v in stats.items() if k not in COMPARISONS},
                **{f"{c}_{s}_{k}":v for c in COMPARISONS if c in stats for s in SCOPES for k,v in stats[c][s].items()},
                **{f"{c}_catastrophes":stats[c]["catastrophes"] for c in COMPARISONS if c in stats}})
    anatomy_rows = []
    for row in rows:
        for arm,v in row["selection"].items():
            anatomy_rows.append({"sid":row["sid"],"stage":row["stage"],"cohort":row["cohort"],"arm":arm,"candidate":v["id"],
                **{k:v[k] for k in ("native","native_assigned","native_regret","full","lumbar","top3","top5","rank_best")},
                **{f"{k}_den":value for k,value in row["denominators"].items()},
                **{f"{c}_{s}_{k}":value for c in COMPARISONS for s in SCOPES for k,value in v[c][s].items()},
                "catastrophes":v["newly_catastrophic"],"held_detector":row["detector"]["held"],
                "oracle_supplied":bool(row["oracle"].get(arm,{}).get("hypotheses")) if arm in row["oracle"] else None,
                "reason":row["reason"] if arm=="T5" else None,"flags":row["flags"]})
    audit = [{"sid":r["sid"],"fold":r["stage"],"flags":r["flags"],"modes":r["identity"]["modes"],
              "direct_l5":r["linked_direct"],"indirect_l5":r["linked_indirect"],"unsupported_l5":r["l5_unsupported"],
              "oracle_full_regions":r["sacrum_full"],"oracle_observed_regions":r["sacrum_observed"],
              "candidate_lumbar_headroom":r["candidate_lumbar_headroom"],"cluster_oracle_native":r["perfect"],
              "candidate_oracle_native":r["pool_oracle"],"reason":r["reason"],"failed_guard_checks":r["proposal_failures"]}
             for r in rows]
    paired = {}
    for scope in OLD_SCOPES:
        for left,right in (("J4","J0"),("J5","J0"),("J4","J3")):
            data = [(r["association"][left],r["association"][right]) for r in scopes[scope]]
            matched = [(l["correct"]/l["qualified"]-q["correct"]/q["qualified"],1) for l,q in data
                       if l["qualified"] and q["qualified"]]
            paired[f"{scope}/{left}-{right}"] = {"anatomies":len(matched),"accuracy_delta":
                float(np.mean([a for a,_ in matched])) if matched else None,"ci":boot(matched,legacy)}
    folder = out/"results"
    folder.mkdir(exist_ok=True)
    for name,data in (("per_anatomy",anatomy_rows),("per_cohort",cohort_rows),("bottlenecks",audit),
                      ("associations",[{"scope":k,"arm":arm,**v} for k,rr in association.items() for arm,v in rr.items()]),
                      ("sensitivity",stress),("modes",modes),("identity_frames",identity),("flow",flow_rows),("oracles",ceilings)):
        write_csv(folder/f"{name}.csv",data)
    receipt(folder/"summary.json",{"tables":tables,"associations":association,"association_paired":paired,
        "detector":detector,"modes":modes,"identity":identity,"stress":stress,"ceiling":ceilings,
        "advancement":promotion,"counts":counts,"flow":flow_rows,"cluster_oracle_d28":sum(r["perfect"] for r in scopes["D28"]),
        "runtime":{"actor_seconds":sum(r["actor_seconds"] for r in rows),"evaluation_seconds":sum(r["seconds"] for r in rows)},
        "job":os.getenv("SLURM_JOB_ID")})
    print(promotion,flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("action",choices=("cases","summarize"))
    p.add_argument("--workers",type=int,default=1)
    p.add_argument("--shard",type=int,default=0)
    args = p.parse_args()
    cfg = read_json(PROTOCOL)
    lock(args.out)
    if args.action=="summarize":
        summarize_cases(args.out,cfg)
    else:
        _,v17,manifest = inputs(args.root,V18)
        for sid in sorted(manifest["cases"])[args.shard::args.workers]:
            evaluate_case(args.root,args.out,sid,v17,cfg)
