"""Compare expanded numbering inventories under matched search capacities."""

from collections import Counter
from functools import lru_cache
from pathlib import Path
from resource import RUSAGE_SELF, getrusage
from time import perf_counter

import numpy as np

from run_stage1_confirmation import file_sha256, read_json
from .stage1_landmark_v6_data import check, sealed
from .stage1_landmark_v81_data import receipt
from .stage1_landmark_v134a_ordinal import align_tracks
from .stage1_landmark_v134a_rules import anchor_error, common_score, key_of, propagate
from .stage1_landmark_v134b_rules import Numbering, pool_features, repair_tracks
from .stage1_landmark_v135a_rank import raw_order
from .stage1_landmark_v138_run import config, measured
from .stage1_landmark_v141 import ARM
from .stage1_landmark_v142 import frozen_actor
from .stage1_landmark_v150_oracle import MAX_COST, MIN_FAMILIES, l5_costs
from .stage1_landmark_v151 import SOURCE, load_stage
from .stage1_transition_v152_evaluate import AXIS, verify

SPEC = Path("experiments/multi_anatomy/stage1_model_b_v15_3/protocol.json")
V152 = "stage1-model-b-v15-2-20261209"
METHODS = ("G1-control","G1","G2-control","G2")


def inputs(root,sid,state):
    _,base,_,old,setup,_,release,freeze = state
    card = frozen_actor(release,freeze,sid)
    source = root/"stage1-model-b-v14-1-20261208"/old.name
    a1 = frozen_actor(source,sealed(source/"actor_freeze.json"),sid)
    n = Numbering(measured(base,sid,ARM),setup["prior"],*config())
    pool = [{**h,**{k:{int(i):v for i,v in h[k].items()} for k in ("labels","completed")}} for h in card["pool"]]
    return n,pool,card["arms"]["B0"],[n.anchor,*a1["alternatives"]],a1


def ideal_region(root,sid,extent=None):
    p = root/SOURCE/"observability"/sid/"inventory.json"
    data = sealed(p)["reference_support"]
    if data is None:
        return None
    return np.array(data["center_robot_mm"])*AXIS,np.array(data["half_extent_robot_mm"] if extent is None else extent)


def absolute_starts(alignment):
    positions = alignment["positions"]
    if len(positions)<2:
        return
    low,high = positions[0]["slot"],positions[-1]["slot"]
    for first in range(5,high-low,-1) if "first_level" not in alignment else (alignment["first_level"],):
        if not high-low<first<=5:
            raise ValueError("Absolute alignment outside the fixed L1–L5 range")
        labels = {}
        for p in positions:
            level = first-p["slot"]+low
            for cid in (*p["members"],*(d["id"] for d in p.get("suppression",()))):
                if cid in labels:
                    raise ValueError("Cluster appears more than once")
                labels[cid] = level
        yield first,labels


def sacrum(n,anchors,alignment,first):
    values = [float(anchor_error(alignment["positions"][0]["center"],first,a,n.prior,n.priors))
              if a.get("valid") else None for a in anchors]
    passed = [i for i,r in enumerate(values) if r is not None and abs(r)<=n.cfg["absolute_anchor_limit"]]
    anchor = (passed or sorted(range(len(values)),key=lambda i:(abs(values[i]) if values[i] is not None else float("inf"),i)))[0]
    return values,passed,anchor


def landmark_bonus(n,offsets,region,radius,maximum):
    points = () if region is None else tuple(region[0]+np.array([shift,0,0]) for shift in (-radius,radius))

    @lru_cache(maxsize=None)
    def evaluate(members):
        if not members or not points:
            return 0.,None
        terms = [l5_costs({"labels":dict.fromkeys(members,5)},n.by_id,q,region[1],offsets)[0] for q in points]
        if len(terms[0])<MIN_FAMILIES:
            return 0.,None
        cost = max(float(np.mean(list(value.values()))) for value in terms)
        return maximum*max(0.,1-cost/MAX_COST),cost

    return evaluate


def relative_alignments(n):
    return {"local":n.alignment("local"),"longitudinal":n.alignment("longitudinal")}


def extended_alignments(n,settings,bonus,trace,transition_score=None):
    cfg = {**n.cfg,"ordinal_alignment_beam":settings["absolute_alignment_beam"],
           "ordinal_alignment_hypotheses":settings["absolute_alignment_output"]}
    tracks = repair_tracks(n.rows,n.tracks,n.cfg,n.protocol)
    return {branch:align_tracks(n.rows,options,n.prior,branch_cfg,n.priors,
                                absolute_score=lambda members:bonus(members)[0],audit=trace,transition_score=transition_score)
            for branch,options,branch_cfg in (
                ("local",tracks,{**cfg,"ordinal_track_hypotheses":12}),
                ("longitudinal",n.tracks,cfg))}


def proposals(n,baseline,alignments,anchors,bonus,cap,trace):
    existing = {key_of(h) for h in baseline}
    unique = {}
    for branch,states in alignments.items():
        for index,alignment in enumerate(states):
            for first,labels in absolute_starts(alignment):
                trace["legal_starts"] += 1
                key = key_of({"labels":labels})
                if key in existing:
                    trace["already_archived"] += 1
                    continue
                if any(cid not in n.by_id for cid,_ in key):
                    raise ValueError("Unknown cluster in absolute hypothesis")
                residuals,passed,anchor = sacrum(n,anchors,alignment,first)
                reward,cost = bonus(tuple(cid for cid,level in key if level==5))
                if not passed:
                    trace["original_residual_gate_failed"] += 1
                if cost is None:
                    trace["no_direct_landmark_support"] += 1
                structure = alignment.get("geometry_score",alignment["score"])
                residual = residuals[anchor]
                ranking = (-structure-reward,abs(residual) if residual is not None else float("inf"),key)
                origin = {"branch":branch,"alignment":index,"first_level":first,"sacrum_residuals":residuals,
                          "sacrum_passed_anchors":passed,"landmark_cost":cost,"landmark_bonus":reward}
                if key in unique:
                    trace["duplicate_proposal"] += 1
                    item = unique[key]
                    history = item[2]+[origin]
                    if item[0]<=ranking:
                        unique[key] = (item[0],item[1],history)
                        continue
                else:
                    history = [origin]
                unique[key] = (ranking,{"labels":labels,"anchor_index":anchor,"admission":origin},history)
    trace["distinct_additions_before_cap"] = len(unique)
    trace["candidate_cap_pruned"] = max(0,len(unique)-cap)
    return [{**h,"provenance":history} for _,h,history in sorted(unique.values(),key=lambda x:x[0])[:cap]]


def rank_and_complete(n,pool,new,anchors,setup):
    for j,h in enumerate(new,len(pool)):
        anchor = anchors[h["anchor_index"]]
        value,terms = common_score(h,n.by_id,n.tracks,anchor,n.prior,n.cfg,n.priors,n.extent)
        h.update(source="expanded alignment",sources=["expanded alignment"],score=value,evidence=terms,id=j)
        h["completed"] = propagate(h,n.by_id,n.prior,n.cfg,n.extent,True)
    original = [h["score"] for h in pool]
    rescored = raw_order(pool_features(pool+new),setup["head"])
    by_key = {key_of(h):h for h in rescored}
    alternative_feature = [{"raw_key":key_of(h),"archived":h["features"][-1],
                            "expanded":by_key[key_of(h)]["features"][-1],
                            "archived_score":s,"expanded_score":by_key[key_of(h)]["score"]}
                           for h,s in zip(pool,original,strict=True)]
    if any(by_key[key_of(h)]["features"][:-1]!=h["features"][:-1] for h in pool):
        raise ValueError("Frozen non-inventory features changed")
    return rescored,alternative_feature


def generate_arm(n,pool,base,anchors,setup,settings,offsets,method,region,relative,*,transition_score=None):
    start = perf_counter()
    audit = Counter()
    bonus = landmark_bonus(n,offsets,region if not method.endswith("-control") else None,
                          settings["longitudinal_radius_mm"],settings["max_landmark_bonus"])
    states = relative if method.startswith("G1") else extended_alignments(n,settings,bonus,audit,transition_score)
    new = proposals(n,pool,states,anchors,bonus,settings["additional_candidate_cap"],audit)
    ranked,feature_changes = rank_and_complete(n,pool,new,anchors,setup)
    original_keys = {key_of(h) for h in pool}
    index = base["selected"]
    scores = {key_of(h):h for h in ranked}
    margin = setup["policy"][0]*setup["margin_unit"]
    base_key = key_of(pool[index]) if index is not None else ()
    chosen = None
    if ranked and key_of(ranked[0]) not in original_keys and (
            not base_key or ranked[0]["score"]-scores[base_key]["score"]>margin):
        top = ranked[0]
        chosen = n.apply(ranked,[],margin,setup["policy"][1],
                         anchor=anchors[top["anchor_index"]],anchors=[*n.anchors,*anchors[1:]])
    matched = [scores[key_of(h)] for h in pool+new]
    unchanged = verify(n,matched,index,offsets,region,settings["verification_radii_mm"])
    identifiers = {name:choice for name,choice in unchanged["choices"].items()}
    counts = {"relative_alignments":sum(map(len,states.values())),"raw":len(new) + len(pool),
              "distinct_completed":len({key_of({"labels":h["completed"]}) for h in matched})}
    omitted = n.by_id.keys()
    for h in new:
        absent = sorted(omitted-h["completed"].keys())
        h["omitted_clusters"] = absent
        h["omitted_reliability"] = sum(n.by_id[i]["reliability"] for i in absent)
    return {"additions":new,"choices":identifiers,"s2":chosen,
            "statistics":{**counts,**audit,"seconds":perf_counter()-start,
                          "worker_peak_rss_kib":getrusage(RUSAGE_SELF).ru_maxrss},
            "feature_changes":feature_changes,
            "verification":unchanged,"landmark_available":region is not None}


def actor_study(root,out,stage,mode="ideal"):
    settings = read_json(SPEC)
    state = load_stage(root,stage)
    _,_,_,_,setup,ctx,_,freeze = state
    plan = sealed(out/"protocol.json")
    if plan!=settings:
        raise ValueError("Search settings changed after the freeze")
    detector = root/V152
    if mode=="detector":
        gate = sealed(out/"development.json")
        arms = gate["eligible"]
        if stage!="fold-1" or not arms:
            raise ValueError("Detector test is limited to the original held fold and eligible arms")
        policy = sealed(detector/"policy.json")
        if sorted(sealed(detector/"split.json")["held"])!=sorted(ctx["validation"]):
            raise ValueError("Detector holdout differs from the archived fold")
        integration = sealed(detector/"integration_freeze.json")
        check(detector/"policy.json",integration["policy_sha256"])
        methods = [i for m in arms for i in (m,m+"-control")]
    else:
        methods = METHODS
    names = ctx["validation"]
    frozen = {}
    for sid in names:
        n,pool,baseline,anchors,_ = inputs(root,sid,state)
        relative = relative_alignments(n)
        region = ideal_region(root,sid)
        variants = {}
        if mode=="detector":
            p = detector/"actor"/f"{sid}.json"
            check(p,integration["cases"][sid])
            card = sealed(p)
            check(state[6]/"actor"/f"{sid}.json",card["source_sha256"])
            center = card["arms"]["C1"]["measurement"].get("center_mm")
            extent = policy["fitting_extent_robot_mm"]
            predicted = (np.array(center)*AXIS,np.array(extent)) if center is not None else None
            variants = {"predicted":predicted,"extent-matched":ideal_region(root,sid,extent)}
        else:
            variants = {"ideal":region}
        result = {}
        for label,landmark in variants.items():
            for method in methods:
                result[f"{label}/{method}"] = generate_arm(n,pool,baseline,anchors,setup,settings,ctx["offsets"],
                                                            method,landmark,relative)
        path = out/"actors"/mode/stage/f"{sid}.json"
        receipt(path,{"source_sha256":freeze["actors"][sid],"results":result})
        frozen[sid] = file_sha256(path)
        n.clear()
        print("sealed",mode,stage,sid,flush=True)
    receipt(out/"actors"/mode/stage/"seal.json",{"anatomies":frozen,"protocol_sha256":file_sha256(out/"protocol.json")})
