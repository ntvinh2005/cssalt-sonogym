"""Diagnose frozen-ranking failure with offline, explicitly masked interventions."""

import argparse
from collections import Counter
import csv
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy.special import softmax
from scipy.spatial import cKDTree

from run_stage1_confirmation import file_sha256, read_json, write_json, write_seal
from .stage1_landmark_v2_data import identity, public_cloud
from .stage1_landmark_v3_inputs import (
    EXPERIMENT, FACTORS, cal_evidence, evaluator_session, frozen_inputs, held_evidence,
)

INTERVENTIONS = {"part":(0,), "level":(1,), "side":(2,), "part_level":(0,1), "part_level_side":(0,1,2)}


def log_probability(p):
    return np.log(np.asarray(p, dtype=np.float64).clip(min=1e-35))


def distinct(score, xyz, tree, radius, k):
    selected = []
    blocked = np.zeros(len(score), dtype=bool)
    for ix in np.argsort(-score, kind="stable"):
        if blocked[ix]:
            continue
        selected.append(int(ix))
        blocked[tree.query_ball_point(xyz[ix], radius)] = True
        if len(selected) == k:
            break
    return np.array(selected, dtype=np.int32)


def best_rank(order, valid):
    ranks = np.flatnonzero(np.isin(order, valid))
    return int(ranks[0])+1 if len(ranks) else None


def pool_bounds(order, eligible, strict, budget):
    rank, verified = best_rank(order, eligible), best_rank(order, strict)
    return {"eligible_rank":rank, "strict_rank":verified,
            "eligible":{str(k):bool(rank is not None and rank <= k) for k in budget},
            "strict":{str(k):bool(verified is not None and verified <= k) for k in budget}}


def gate(factors, expected):
    return (bool(np.argmax(factors[0]) == expected[0]),
            bool(factors[1][expected[1]] - factors[1][1-expected[1]] >= .10),
            bool(np.argmax(factors[2]) == expected[2]))


def correct_factors(base_log, factors, labels, expected, dimensions, success_probability):
    modified = base_log.copy()
    for col in dimensions:
        known = labels[:,col] >= 0
        alternative = (1-success_probability)/(factors[col].shape[1]-1)
        target = np.where(labels[known,col] == expected[col],success_probability,alternative)
        modified[:-1][known] += log_probability(target)-log_probability(factors[col][known,expected[col]])
    return modified


def intervention_row(base, factors, labels, expected, dims, eligible, strict, tree, xyz, cfg, frozen_threshold):
    p = cfg["oracle_correct_probability"]
    original = int(np.argmax(base[:-1]))
    corrected = correct_factors(base, factors, labels, expected, dims, p)
    top = int(np.argmax(corrected[:-1]))
    corrected_probability = softmax(corrected)
    current_gate = gate([values[top] for values in factors], expected)
    mass = float(corrected_probability[tree.query_ball_point(xyz[top],cfg["confidence_radius_mm"])].sum())
    score_accept = bool(all(current_gate) and mass >= frozen_threshold and mass > corrected_probability[-1])
    flags = list(gate([f[original] for f in factors], expected))
    gate_known = all(labels[original,d] >= 0 for d in dims)
    original_probability = np.exp(base)
    original_mass = float(original_probability[tree.query_ball_point(xyz[original],cfg["confidence_radius_mm"])].sum())
    gate_accept = None
    if gate_known:
        for k in dims:
            flags[k] = labels[original,k] == expected[k]
        gate_accept = bool(all(flags) and original_mass >= frozen_threshold and original_mass > original_probability[-1])
    fully_known = np.flatnonzero((labels>=0).all(1))
    level_known = np.flatnonzero(labels[:,1]>=0)
    common_pool = fully_known
    orig_rank = best_rank(common_pool[np.argsort(-base[common_pool], kind="stable")], eligible)
    new_rank = best_rank(common_pool[np.argsort(-corrected[common_pool], kind="stable")], eligible)
    own_mask = np.flatnonzero((labels[:,dims]>=0).all(1))
    own_base = best_rank(own_mask[np.argsort(-base[own_mask], kind="stable")], eligible)
    own_new = best_rank(own_mask[np.argsort(-corrected[own_mask], kind="stable")], eligible)
    return {"corrected_vertices_by_factor":{FACTORS[d]:int((labels[:,d]>=0).sum()) for d in dims},
            "eligible_on_factor_mask":int(np.isin(eligible,own_mask).sum()),"factor_mask_points":len(own_mask),
            "factor_mask_baseline_rank":own_base,"factor_mask_oracle_rank":own_new,
            "common_label_vertices":len(common_pool),"level_label_vertices":len(level_known),
            "eligible_on_common_mask":int(np.isin(eligible,common_pool).sum()),
            "common_baseline_rank":orig_rank,"common_oracle_rank":new_rank,
            "new_top":top,"new_rank":best_rank(np.argsort(-corrected[:-1],kind="stable"),eligible),
            "new_top_eligible":bool(top in eligible),"new_top_strict":bool(top in strict),
            "score_only_accept":score_accept,"score_only_strict_accept":bool(score_accept and top in strict),
            "gate_only_evaluable":gate_known,"gate_only_accept":gate_accept,
            "gate_only_original_accept":bool(all(gate([f[original] for f in factors],expected))
                and original_mass >= frozen_threshold and original_mass > original_probability[-1]) if gate_known else None,
            "gate_only_strict_accept":None if gate_accept is None else bool(gate_accept and original in strict)}


def pair_interventions(names, pools, evidence, labels, eligible, strict, cfg):
    records = []
    for a,b in combinations(range(len(names)),2):
        left,right = pools[a],pools[b]
        left = left[labels[left,1]>=0]
        right = right[labels[right,1]>=0]
        if not len(left) or not len(right):
            continue
        ga,gb = evidence["point_region"][left], evidence["point_region"][right]
        expected_a,expected_b = identity(names[a])[1],identity(names[b])[1]
        wanted = 0 if expected_a == expected_b else 1 if expected_a < expected_b else 2
        attested_a,attested_b = labels[left,1][:,None], labels[right,1][None,:]
        truth = np.where(attested_a==attested_b, 0, np.where(attested_a<attested_b,1,2))
        raw = evidence["edges"][ga[:,None],gb[None,:]]
        total = log_probability(evidence["landmark"][left,a])[:,None]+log_probability(evidence["landmark"][right,b])[None,:]
        admissible = left[:,None] != right[None,:]
        if not admissible.any():
            continue
        p = cfg["oracle_correct_probability"]
        graph_weight = cfg["candidate_pair_weight"]
        p_true = np.where(truth==wanted,p,(1-p)/2)
        result={"landmarks":[names[a],names[b]],"verified_endpoint_pairs":int(admissible.sum()),
                "two_eligible_available":bool((admissible & np.isin(left,eligible[names[a]])[:,None]
                                                & np.isin(right,eligible[names[b]])[None,:]).any()),
                "two_strict_available":bool((admissible & np.isin(left,strict[names[a]])[:,None]
                                              & np.isin(right,strict[names[b]])[None,:]).any()),
                "relation_correct":int(((raw.argmax(2)==truth)&admissible).sum()),"wanted_relation":wanted,
                "baseline":{},"oracle":{}}
        for key, probabilities in (("baseline",raw[:,:,wanted]),("oracle",p_true)):
            i,j=np.unravel_index(np.argmax(np.where(admissible,total+graph_weight*log_probability(probabilities),-np.inf)), total.shape)
            result[key]={"vertices":[int(left[i]),int(right[j])],
                         "eligible_hits":int(left[i] in eligible[names[a]])+int(right[j] in eligible[names[b]]),
                         "strict_hits":int(left[i] in strict[names[a]])+int(right[j] in strict[names[b]])}
        records.append(result)
    return records


def write_oracle_csv(path, records):
    keys=("session","anatomy","role","landmark","annotation_reviewed","observability","deferred",
          "eligible_vertices","strict_vertices","nearest_eligible_anchor_distance_mm",
          "highest_ranked_eligible_anchor_distance_mm","intervention","eligible_rank","strict_rank",
          "strict_region_rank_8mm","gate_flags","common_mask_baseline_rank","common_mask_oracle_rank",
          "factor_mask_baseline_rank","factor_mask_oracle_rank","new_rank","new_top_strict",
          "score_only_strict_accept","gate_only_evaluable","gate_only_original_accept","gate_only_corrected_accept",
          "gate_only_strict_accept")
    with path.open("w",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=keys)
        writer.writeheader()
        for row in records:
            point=row.get("point_retrieval",{})
            spatial=row.get("distinct_retrieval",{}).get("8",{})
            flags=" | ".join(k for k,v in row.get("flags",{}).items() if v)
            for intervention,detail in row.get("oracle",{"deferred":{}}).items():
                values={**row,**detail,"intervention":intervention,"eligible_rank":point.get("eligible_rank"),
                        "strict_rank":point.get("strict_rank"),"strict_region_rank_8mm":spatial.get("strict_rank"),
                        "gate_flags":flags,"gate_only_corrected_accept":detail.get("gate_only_accept")}
                writer.writerow({k:values.get(k) for k in keys})


def audit(v1, v2, prior, out):
    audit_inputs, frozen = frozen_inputs(v1,v2)
    cfg = read_json(EXPERIMENT/"oracle.json")
    names = audit_inputs["landmarks"]
    v2_checkpoint = read_json(v2/"models/V2-C/frozen.json")
    calibrations = {s:(e,c) for s,e,c in cal_evidence(v1,v2,audit_inputs)}
    records, pair_records, graph = [], [], {}
    sources = {}
    for session, entry in audit_inputs["sessions"].items():
        role = entry["source_role"]
        if role not in ("evaluation","calibration"):
            continue
        rows, cloud, labels, ray, eligible, strict = evaluator_session(v1,prior,audit_inputs,session)
        _,xyz,_ = public_cloud(v1,entry,session)
        tree = cKDTree(xyz)
        if role == "calibration":
            dense, old = calibrations[session]
        else:
            dense = held_evidence(v2,frozen,session)
            old = frozen["sessions"][session]["arms"]["V2-C"]["calls"]
        factors = [dense[k] for k in FACTORS]
        pools = []
        for col, name in enumerate(names):
            row = rows[name]
            probabilities = dense["landmark"][:,col]
            base = log_probability(probabilities)
            order = np.argsort(-base[:-1], kind="stable")
            top = int(order[0])
            expected = identity(name)
            indices = eligible[name]
            if top != old[name]["top_index"]:
                raise ValueError(f"V2-C recorded top candidate did not reproduce for {session}:{name}")
            local_mass = float(probabilities[tree.query_ball_point(xyz[top],cfg["confidence_radius_mm"])].sum())
            flags = gate([f[top] for f in factors],expected)
            threshold = v2_checkpoint["threshold"]
            accepted = bool(all(flags) and local_mass >= threshold and local_mass > probabilities[-1])
            if role == "evaluation" and accepted != old[name]["accepted"]:
                raise ValueError(f"Historical V2-C gate did not reproduce for {session}:{name}")
            direct = base[:-1]-sum(log_probability(f[:,expected[j]]) for j,f in enumerate(factors))
            rank = best_rank(order, indices)
            region = {}
            for r in cfg["nms_radii_mm"]:
                pool = distinct(base[:-1], xyz, tree, r, max(cfg["retrieval_k"]))
                region[str(r)] = pool_bounds(pool,indices,strict[name],cfg["retrieval_k"])
                if r == cfg["candidate_pair_radius_mm"]:
                    pools.append(pool[:cfg["candidate_pair_pool_k"]])
            near = None if not len(indices) else float(np.min(np.linalg.norm(cloud["xyz_mm"][indices]-row["reference_base_mm"],axis=1)))
            evidence_flags = {
                "missing_observation":row["observability"] in ("UNOBSERVED","PARTIALLY_SUPPORTED"),
                "missing_measured_candidate":row["observability"]=="OBSERVED_SUPPORTED" and not len(indices),
                "ranking":rank is not None and rank>1,
                "part_gate":not flags[0],"level_gate":not flags[1],"side_gate":not flags[2],
                "none_gate":bool(local_mass<=probabilities[-1]),"confidence_gate":bool(local_mass<threshold),
                "wrong_part_if_labelled":None if labels[top,0]<0 else bool(labels[top,0]!=expected[0]),
                "wrong_level_if_labelled":None if labels[top,1]<0 else bool(labels[top,1]!=expected[1]),
                "wrong_side_if_labelled":None if labels[top,2]<0 else bool(labels[top,2]!=expected[2]),
                "eligible_top_beyond_5mm_or_unverified":bool(rank == 1 and top not in strict[name]),
            }
            records.append({"session":session,"anatomy":entry["anatomy"],"role":role,"landmark":name,
                "annotation_reviewed":row["annotation_reviewed"],"observability":row["observability"],
                "eligible_vertices":len(indices),"strict_vertices":len(strict[name]),"nearest_eligible_anchor_distance_mm":near,
                "highest_ranked_eligible_anchor_distance_mm":None if rank is None else
                    float(np.linalg.norm(cloud["xyz_mm"][order[rank-1]]-row["reference_base_mm"])),
                "top_vertex":top,"top_verified":bool(top in strict[name]),"frozen_accepted":accepted,
                "top_distance_mm":float(np.linalg.norm(cloud["xyz_mm"][top]-row["reference_base_mm"])) if row["annotation_reviewed"] else None,
                "top_factors":{k:f[top].tolist() for k,f in zip(FACTORS,factors)},
                "top_local_mass":local_mass,"none":float(probabilities[-1]),
                "point_retrieval":pool_bounds(order,indices,strict[name],cfg["retrieval_k"]),
                "distinct_retrieval":region,"direct_only_rank":best_rank(np.argsort(-direct,kind="stable"),indices),
                "flags":evidence_flags,"oracle":{key:intervention_row(base,factors,labels,expected,dims,indices,
                   strict[name],tree,xyz,cfg,threshold) for key,dims in INTERVENTIONS.items()}})
        for name,row in rows.items():
            if name not in names:
                records.append({"session":session,"anatomy":entry["anatomy"],"role":role,"landmark":name,
                                "annotation_reviewed":row["annotation_reviewed"],"observability":row["observability"],
                                "eligible_vertices":len(eligible[name]),"strict_vertices":len(strict[name]),"deferred":True})
        pair_records.extend({**p,"session":session,"role":role} for p in pair_interventions(
            names,pools,dense,labels,eligible,strict,cfg))
        graph_level=labels[dense["nodes"],1]
        known=(graph_level[:,None]>=0)&(graph_level[None,:]>=0)&np.triu(np.ones((len(graph_level),len(graph_level)),bool),1)
        true=np.where(graph_level[:,None]==graph_level[None,:],0,np.where(graph_level[:,None]<graph_level[None,:],1,2))
        graph[session]={"role":role,"known_pairs":int(known.sum()),"ordered_correct":int((known & (dense["edges"].argmax(2)==true)).sum()),
                         "same_different_correct":int((known & ((dense["edges"].argmax(2)==0)==(true==0))).sum())}
        sources[session]={"vertices":len(xyz),
                          "known_parts":int((labels[:,0]>=0).sum()),"known_levels":int((labels[:,1]>=0).sum()),
                          "known_laterality":int((labels[:,2]>=0).sum()),"all_three_known":int((labels>=0).all(1).sum()),
                          "inference":entry["source_role"]}
    summary = {}
    for role in ("calibration","evaluation"):
        rows = [r for r in records if r["role"]==role and r.get("point_retrieval") and r["eligible_vertices"]]
        keyset = cfg["retrieval_k"]
        def retrieval(location):
            return {str(k):{kind:sum(location(row)[kind][str(k)] for row in rows)
                             for kind in ("eligible","strict")} for k in keyset}
        factors = {}
        for key in INTERVENTIONS:
            entries = [r["oracle"][key] for r in rows]
            known_rows = [r for r in entries if r["gate_only_evaluable"]]
            common = [r for r in entries if r["eligible_on_common_mask"]]
            own = [r for r in entries if r["eligible_on_factor_mask"]]
            factors[key] = {"full_vertex_baseline_top1":sum(r["point_retrieval"]["eligible"]["1"] for r in rows),
                "full_vertex_corrected_top1":sum(r["new_top_eligible"] for r in entries),
                "score_only_strict_accepts":sum(r["score_only_strict_accept"] for r in entries),
                "gate_only_denominator":len(known_rows),"gate_only_original_accepts":sum(r["gate_only_original_accept"] for r in known_rows),
                "gate_only_corrected_accepts":sum(r["gate_only_accept"] for r in known_rows),
                "gate_only_strict_accepts":sum(r["gate_only_strict_accept"] for r in known_rows),
                "common_mask_denom":len(common),"common_mask_baseline_top1":sum(r["common_baseline_rank"]==1 for r in common),
                "common_mask_corrected_top1":sum(r["common_oracle_rank"]==1 for r in common),
                "factor_mask_denom":len(own),"factor_mask_baseline_top1":sum(r["factor_mask_baseline_rank"]==1 for r in own),
                "factor_mask_corrected_top1":sum(r["factor_mask_oracle_rank"]==1 for r in own)}
        match_pairs = [p for p in pair_records if p["role"]==role and p["two_strict_available"]]
        summary[role]={"evaluable":len(rows),"point":retrieval(lambda r:r["point_retrieval"]),
                       "regions":{str(r):retrieval(lambda row:row["distinct_retrieval"][str(r)]) for r in cfg["nms_radii_mm"]},
                       "direct_only_top1":sum(r["direct_only_rank"]==1 for r in rows),"factors":factors,
                       "flag_counts":dict(Counter(k for r in rows for k,v in r["flags"].items() if v)),
                       "pairs_with_both_strict_options":len(match_pairs),
                       "pair_baseline_strict_hits":sum(p["baseline"]["strict_hits"] for p in match_pairs),
                       "pair_oracle_strict_hits":sum(p["oracle"]["strict_hits"] for p in match_pairs)}
    result = out/"oracle_diagnosis.json"
    write_json(result,{"protocol_sha256":file_sha256(EXPERIMENT/"oracle.json"),"sources":sources,"graph":graph,
                       "summary":summary,"opportunities":records,"pair_interventions":pair_records})
    write_seal(result)
    write_oracle_csv(out/"oracle_per_landmark.csv",records)
    print("Oracle",summary["evaluation"],flush=True)
    print("Graph verified pairs",graph,flush=True)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ("v1","v2","prior","out"):
        parser.add_argument(key,type=Path)
    args=parser.parse_args()
    audit(args.v1,args.v2,args.prior,args.out)
