"""Rerank measured ultrasound candidates and assign unique landmarks jointly."""

import numpy as np
from scipy.spatial import cKDTree

from .stage1_landmark_v2_data import identity
from .stage1_landmark_v3_inputs import FACTORS
from .stage1_landmark_v3_oracle import distinct, log_probability

ARMS = ("V3-R", "V3-J", "V3-J-NoGraph")


def measured_candidates(cloud, xyz, evidence, names, cfg):
    tree = cKDTree(xyz)
    pools = {}
    for col, name in enumerate(names):
        dense = evidence["landmark"][:,col]
        score = log_probability(dense)
        ids = distinct(score[:-1], xyz, tree, cfg["region_radius_mm"], cfg["candidates_per_landmark"])
        neighborhood = tree.query_ball_point(xyz[ids], cfg["legacy_confidence_radius_mm"])
        pools[name] = []
        part, level, side = identity(name)
        for rank,(ix,nearby) in enumerate(zip(ids,neighborhood),1):
            factors = {k:evidence[k][ix].tolist() for k in FACTORS}
            mass = float(dense[nearby].sum())
            peak_decrease = score[ix]-score[ids[0]]
            unary = log_probability(mass)-score[-1]+cfg["peak_log_ratio_weight"]*peak_decrease
            factor_sum=sum(log_probability(factors[k][i]) for k,i in zip(FACTORS,(part,level,side)))
            graph_node = int(evidence["point_region"][ix])
            pools[name].append({
                "index":int(ix),"rank":rank,"unary":float(unary),"confidence":mass,"none":float(dense[-1]),
                "peak_probability":float(dense[ix]),"direct_log_score_up_to_constant":float(score[ix]-factor_sum),
                "factors":factors,"graph_region":graph_node,"graph_proposal_vertex":int(evidence["nodes"][graph_node]),
                "xyz_base_mm":cloud["xyz_mm"][ix].tolist(),"xyz_home_mm":xyz[ix].tolist(),
                "frame":int(cloud["frame"][ix]),"lane":int(cloud["lane"][ix]),"pixel_row":int(cloud["pixel_row"][ix]),
                "pixel_col":int(cloud["pixel_col"][ix]),"observations":int(cloud["observations"][ix]),
                "frames":int(cloud["frames"][ix]),"lanes":int(cloud["lanes"][ix]),
                "model_a_confidence":float(cloud["score"][ix]),
            })
    return pools


def joint_assign(pools, edges, cfg, graph_weight):
    names = list(pools)
    beam = [(0.,(),())]
    for col,name in enumerate(names):
        next_beam = []
        level = identity(name)[1]
        for score, state, used in beam:
            # NONE participates in every partial assignment.
            next_beam.append((score,state+(-1,),used))
            for i,candidate in enumerate(pools[name]):
                vertex=candidate["index"]
                if vertex in used:
                    continue
                value=score+candidate["unary"]
                if graph_weight:
                    for earlier, j in enumerate(state):
                        if j < 0:
                            continue
                        other=pools[names[earlier]][j]
                        p_same=edges[candidate["graph_region"],other["graph_region"],0]
                        same_expected = level == identity(names[earlier])[1]
                        compatible = p_same if same_expected else 1-p_same
                        limit=cfg["graph_log_ratio_limit"]
                        value += graph_weight * float(np.clip(log_probability(2*compatible),-limit,limit))
                next_beam.append((value,state+(i,),used+(vertex,)))
        beam = sorted(next_beam,key=lambda item:(-item[0],item[1]))[:cfg["beam_width"]]
    best = beam[0]
    return best[0],best[1],float(best[0]-beam[1][0]) if len(beam)>1 else None


def level_alternative(pools, assignment):
    # A global L4/L5 exchange preserves every same-vertebra relation.
    log_odds = 0.
    named, swapped = {}, {}
    for (name,options),index in zip(pools.items(),assignment):
        if index < 0:
            continue
        level = identity(name)[1]
        p = options[index]["factors"]["level"]
        log_odds += log_probability(p[level])-log_probability(p[1-level])
        named[name] = {"level":f"L{4+level}","vertex":options[index]["index"]}
        swapped[name] = {"level":f"L{5-level}","vertex":options[index]["index"]}
    return {"as_named":named,"level_exchanged":swapped,"level_log_odds":float(log_odds)}


def decode(pools, edges, cfg, arm):
    if arm not in ARMS:
        raise ValueError(f"Unknown arm {arm}")
    if arm == "V3-R":
        indices = tuple(max(range(len(values)),key=lambda ix:values[ix]["unary"]) if values else -1
                        for values in pools.values())
        indices = tuple(i if i>=0 and pool[i]["unary"]>0 else -1 for i,pool in zip(indices,pools.values()))
        objective=sum(pool[i]["unary"] for i,pool in zip(indices,pools.values()) if i>=0)
        margin=None
    else:
        weight=cfg["graph_pair_weight"] if arm=="V3-J" else 0.
        objective,indices,margin=joint_assign(pools,edges,cfg,weight)
    alternative=level_alternative(pools,indices)
    complete = alternative["level_log_odds"] >= cfg["minimum_configuration_level_log_odds"]
    review = {}
    for (name,pool),i in zip(pools.items(),indices):
        if i < 0:
            review[name] = {"selected":False,"top_index":pool[0]["index"] if pool else None,
                            "anatomical_gate":False,"confidence":0.,"none":pool[0]["none"] if pool else 1.,
                            "failure_reason":"NONE won the assignment"}
            continue
        candidate=pool[i]
        expected_part,level,side=identity(name)
        f=candidate["factors"]
        gate_part = int(np.argmax(f["part"])) == expected_part
        gate_level = f["level"][level]-f["level"][1-level] >= cfg["minimum_point_level_margin"]
        gate_side = int(np.argmax(f["side"])) == side
        gate_configuration = arm=="V3-R" or complete
        failed = [key for key,ok in (("part",gate_part),("absolute level",gate_level),("side",gate_side),
                                      ("alternative configuration",gate_configuration)) if not ok]
        review[name] = {**candidate,"selected":True,"top_index":candidate["index"],
                        "anatomical_gate":not failed,"part_recognized":gate_part,"level_recognized":gate_level,
                        "side_recognized":gate_side,"configuration_level_gate":gate_configuration,
                        "failure_reason":("uncertain "+", ".join(failed)) if failed else None}
    seen=[c["top_index"] for c in review.values() if c["selected"]]
    graph_pairs=[]
    for i,left in enumerate(review):
        a=review[left]
        if not a["selected"]:
            continue
        for right in list(review)[i+1:]:
            b=review[right]
            if not b["selected"]:
                continue
            edge=edges[a["graph_region"],b["graph_region"]]
            graph_pairs.append({"landmarks":[left,right],"graph_same":float(edge[0]),
                                "graph_order_L4_to_L5":float(edge[1]),"graph_order_L5_to_L4":float(edge[2]),
                                "assignment_same_level":identity(left)[1]==identity(right)[1]})
    return {"calls":review,"objective":float(objective),"runner_up_gap":margin,"alternative_level_hypothesis":alternative,
            "duplicate_vertices":len(seen)-len(set(seen)),"relationships":graph_pairs}


def accept(call, threshold):
    return bool(call["anatomical_gate"] and call["confidence"]>=threshold and call["confidence"]>call["none"])
