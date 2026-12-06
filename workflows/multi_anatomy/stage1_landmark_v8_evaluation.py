"""Score anonymous measured structures with qualified anatomical references."""

from collections import Counter

import numpy as np
from scipy.optimize import linear_sum_assignment

from .stage1_landmark_v7_study import reference

PARTS = ("TP", "SAP", "SP")
STRATA = (*PARTS, "TP_L", "TP_R", "SAP_L", "SAP_R")
TARGETS = ("L4_TP_R", "L4_SAP_R", "L5_TP_R", "L5_SAP_R")


def references(record, provenance, cfg):
    lv, part, side, lumbar, sacrum, joint = reference(record)
    mask = lumbar & joint & (part < 3)
    assignment = np.full(len(lv), -1, dtype=np.int16)
    assignment[sacrum] = -2
    membership = []
    for level, kind, hand in sorted(set(zip(lv[mask],part[mask],side[mask]))):
        at = np.flatnonzero(mask & (lv == level) & (part == kind) & (side == hand))
        source = np.isin(provenance["map"], at)
        name = f"L{level}_{PARTS[kind]}" + (f"_{'LR'[hand]}" if kind < 2 else "")
        qualification = len(at) >= cfg["minimum_reference_vertices"]
        assignment[at] = len(membership)
        membership.append({"identity":name, "part":int(kind), "side":int(hand), "vertices":at,
                           "eligible":qualification,
                           "extent_mm":np.ptp(record["xyz"][at], axis=0),
                           "frames":np.unique(provenance["frame"][source]),
                           "lanes":np.unique(provenance["lane"][source])})
    unknown = {"S1":int(np.sum(record["instance"] == -3)),
               "lumbar_without_joint_part_reference":int(np.sum(lumbar&~mask)),
               "unqualified_nonsacral":int(np.sum((assignment==-1)&~lumbar))}
    return assignment,membership,unknown


def matching(overlap, qualified, reference_size, same_part, eligible, cfg, coverage):
    purity = overlap / np.maximum(1, qualified[:,None])
    cover = overlap / np.maximum(1, reference_size[None,:])
    valid = (purity >= cfg["minimum_qualified_purity"]) & (cover >= coverage) & (overlap > 0) & same_part & eligible[None,:]
    # First maximize the number of strict matches, then favor coverage and purity.
    score = valid * (1 + (cover + purity)/(3*(min(valid.shape)+1)))
    rows, cols = linear_sum_assignment(score, maximize=True)
    return {int(j):int(i) for i,j in zip(rows,cols) if valid[i,j]}


def evaluate(clusters, truth, reference_rows, semantic, cfg):
    n = len(truth)
    membership = np.full(n, -1, dtype=np.int16)
    eligible = np.array([q["eligible"] for q in reference_rows], dtype=bool)
    counts = np.array([len(q["vertices"]) for q in reference_rows], dtype=int)
    semantic_support = np.array([np.sum(semantic[q["vertices"]] == q["part"]) for q in reference_rows], dtype=int)
    overlap = np.zeros((len(clusters), len(reference_rows)), dtype=int)
    qualified = np.zeros(len(clusters),int)
    for i,c in enumerate(clusters):
        at = np.asarray(c["vertices"],dtype=int)
        assert len(np.unique(at)) == len(at) and np.all(membership[at] == -1)
        assert np.all(semantic[at] == c["part"])
        membership[at] = i
        values = truth[at]
        qualified[i] = np.sum(values != -1)
        overlap[i] = np.bincount(values[values >= 0], minlength=len(reference_rows))
    same_part = np.equal.outer([c["part"] for c in clusters],[r["part"] for r in reference_rows])
    strict, fuller = [matching(overlap,qualified,counts,same_part,eligible,cfg,q) for q in cfg["coverage_thresholds"]]
    conditional_mask = eligible & (semantic_support >= cfg["minimum_reference_vertices"])
    conditional = matching(overlap,qualified,semantic_support,same_part,conditional_mask,cfg,.50)
    substantial = cfg["minimum_substantial_vertices"]
    share = cfg["substantial_reference_share"]
    rows, predicted = [], []
    for j,r in enumerate(reference_rows):
        fragments = np.flatnonzero(same_part[:,j] & (overlap[:,j] >= substantial)
                                   & (overlap[:,j] >= share*counts[j]))
        best = int(np.max(overlap[same_part[:,j],j],initial=0))
        supported = int(np.sum(overlap[same_part[:,j],j]))
        matched = strict.get(j)
        rows.append({**{k:v for k,v in r.items() if k!="vertices"},"reference":int(counts[j]),
                     "semantic_points":int(semantic_support[j]),"assigned_correct_part":supported,
                     "best_cluster_points":best,"matched_cluster":matched,"recovered_75":j in fuller,
                     "conditional_eligible":bool(conditional_mask[j]),"conditional_recovered":j in conditional,
                     "matched_side_agrees":matched is not None and clusters[matched]["side"]==r["side"],
                     "fragments":[{"cluster":int(i),"reference_points":int(overlap[i,j]),
                                   "measured_points":len(clusters[i]["vertices"])} for i in fragments]})
    for i,c in enumerate(clusters):
        refs = overlap[i]
        best = int(refs.argmax()) if np.any(refs) else None
        contenders = np.flatnonzero((refs >= substantial) & (refs >= share*qualified[i]))
        pure = int(refs[best])/int(qualified[i]) if best is not None else None
        predicted.append({"cluster":i,"part":c["part"],"side":c["side"],"measured":len(c["vertices"]),
                          "qualified":int(qualified[i]),"unlabelled":int(len(c["vertices"])-qualified[i]),
                          "dominant":None if best is None else reference_rows[best]["identity"],
                          "purity":pure,"coverage":None if best is None else float(refs[best]/counts[best]),
                          "unresolved":bool(qualified[i]<cfg["minimum_reference_vertices"] or
                                            pure is None or pure<cfg["minimum_qualified_purity"]),
                          "merged":len(contenders)>1,
                          "identities":{reference_rows[j]["identity"]:int(refs[j]) for j in np.flatnonzero(refs)},
                          "qualified_sacrum":int(qualified[i]-refs.sum())})
    merged_by = {i for i,q in enumerate(predicted) if q["merged"]}
    groups = {}
    for key in STRATA:
        part = PARTS.index(key.split("_")[0])
        side = 'LR'.index(key[-1]) if "_" in key else None
        raj = [q for q in rows if q["part"]==part and (side is None or q["side"]==side)]
        r = [q for q in raj if q["eligible"]]
        c = [q for q in predicted if q["part"]==part and (side is None or q["side"]==side)]
        frag = [q for q in r if len(q["fragments"])>1]
        adequately_referenced = [q for q in c if q["qualified"]>=cfg["minimum_reference_vertices"]]
        groups[key] = {"reference":len(r),"sparse":len(raj)-len(r),
                       "matched_50":sum(q["matched_cluster"] is not None for q in r),
                       "matched_75":sum(q["recovered_75"] for q in r),
                       "matched_with_side":sum(q["matched_side_agrees"] for q in r),
                       "conditional_reference":sum(q["conditional_eligible"] for q in r),
                       "conditional_matched":sum(q["conditional_recovered"] for q in r),
                       "no_semantic_support":sum(q["semantic_points"]==0 for q in r),
                       "insufficient_semantic_support":sum(q["semantic_points"]<q["reference"]*.5 for q in r),
                       "predicted":len(c),"unsupported":sum(q["qualified"]<cfg["minimum_reference_vertices"] for q in c),
                       "unresolved":sum(q["unresolved"] for q in c),
                       "merged":sum(q["merged"] for q in c),
                       "fragmented":len(frag),"excess_fragments":sum(len(q["fragments"])-1 for q in frag),
                       "merged_misses":sum(q["matched_cluster"] is None and
                                           any(v["cluster"] in merged_by for v in q["fragments"]) for q in r),
                       "reference_points":sum(q["reference"] for q in r),
                       "best_cluster_points":sum(q["best_cluster_points"] for q in r),
                       "covered_points":sum(q["assigned_correct_part"] for q in r),
                       "qualified_purities":[q["purity"] if q["purity"] is not None else 0. for q in adequately_referenced]}
    return {"groups":groups,"references":rows,"clusters":predicted,
            "unresolved_vertices":int(np.sum((membership<0)&(semantic!=3)))}


def oracle(clusters, truth, cfg, *, split=False, merge=False):
    """Evaluator-only subdivision or consolidation, with unknown measurements retained."""
    buckets, result = {}, []
    for c in clusters:
        at = np.asarray(c["vertices"],dtype=int)
        ids,counts = np.unique(truth[at][truth[at]>=0], return_counts=True)
        support = int(np.sum(truth[at]!=-1))
        if split and len(ids)>1:
            substantial = ids[(counts>=cfg["minimum_substantial_vertices"])
                              &(counts>=cfg["substantial_reference_share"]*support)]
            if len(substantial)>1:
                result.extend({**c,"vertices":at[truth[at]==j]} for j in substantial)
                remainder = at[~np.isin(truth[at],substantial)]
                if len(remainder):
                    result.append({**c,"vertices":remainder})
                continue
        best = int(counts.argmax()) if len(counts) else None
        if merge and best is not None and counts[best]>=cfg["minimum_substantial_vertices"] and counts[best]>=.85*support:
            key = (c["part"],int(ids[best]))
            if key in buckets:
                buckets[key]["vertices"] = np.r_[buckets[key]["vertices"],at]
            else:
                buckets[key] = {**c,"vertices":at.copy()}
        else:
            result.append(c)
    return result + list(buckets.values())
