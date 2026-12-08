"""Score association before and after search and preserve the V13.2 numbering masks."""

from itertools import combinations

import numpy as np

from .stage1_landmark_v131_evaluate import reference_domains
from .stage1_landmark_v132_evaluate import _qualified_owners, aggregate, measure
from .stage1_landmark_v132_rules import candidates, paths, tracks


def association_context(rows, actor, ref, prior, protocol):
    independent=tracks(rows,prior,protocol)
    legacy=candidates(rows,independent,prior,protocol,(0,1,2),"weighted")
    kept=paths(legacy,prior,protocol,protocol["lumbar_levels"],1)
    qualified=_qualified_owners(actor,ref,reference_domains(ref)["target_semantic"])
    known=[r for r in rows if r["id"] in qualified]
    pairs={}
    for a,b in combinations(known,2):
        if abs(a["s_common"]-b["s_common"])>1.55*prior["spacing"]:
            continue
        if a["track"] is not None and a["track"]==b["track"]:
            continue
        gap=abs(qualified[a["id"]]-qualified[b["id"]])
        pairs[tuple(sorted((a["id"],b["id"])))] = gap
    return (qualified,pairs,legacy,sorted({i for _,path,_ in kept for i in path}))


def paired_members(groups):
    return {tuple(sorted(pair)) for group in groups for pair in combinations(group["members"],2)}


def audit_groups(result, context):
    qualified,pairs,legacy,kept=context
    alternatives=result.get("group_hypotheses",legacy)
    indices=result.get("retained_path_nodes",kept)
    chosen=result["positions"]
    possible=paired_members(alternatives)
    after=paired_members([alternatives[i] for i in indices])
    accepted=paired_members(chosen)
    positives={pair for pair,gap in pairs.items() if gap==0}
    adjacent={pair for pair,gap in pairs.items() if gap==1}
    selected=accepted & pairs.keys()
    mixed=sum(len({qualified[c] for c in p["members"] if c in qualified})>1 for p in chosen)
    return {"same_pairs":len(positives),"adjacent_pairs":len(adjacent),"total_pairs":len(pairs),
            "same_selected":len(positives&selected),"adjacent_selected":len(adjacent&selected),
            "other_selected":len(selected-positives-adjacent),
            "same_in_candidate":len(positives&possible),
            "same_in_retained_path":len(positives&after),
            "groups":len(alternatives),"mixed_selected_groups":mixed,
            "same_pair_accuracy_count":len(positives&selected)+len((pairs.keys()-positives)-selected)}


def score(actor,result,ref,base,reference,context):
    value=measure(actor,result,ref,base,reference)
    return {**value,"association_3d":audit_groups(result,context)}


def summary(rows):
    rows=list(rows)
    value=aggregate(rows)
    accuracy=[]
    assigned_low=0
    for r in rows:
        target=r["domains"]["target_semantic"]
        accuracy.append(target["correct"]/target["qualified"])
        assigned_low += bool(target["assigned"] and target["correct"]/target["assigned"]<.50)
    count={k:sum(r["association_3d"][k] for r in rows) for k in rows[0]["association_3d"]}
    denom=count["same_selected"]+count["adjacent_selected"]+count["other_selected"]
    count["precision"]=count["same_selected"]/denom if denom else None
    count["recall"]=count["same_selected"]/count["same_pairs"] if count["same_pairs"] else None
    count["pair_accuracy"]=count["same_pair_accuracy_count"]/count["total_pairs"] if count["total_pairs"] else None
    value["association_3d"]=count
    value["reliability"]={"min":min(accuracy),"median":float(np.median(accuracy)),
                          "below_20":sum(x<.20 for x in accuracy),"below_50":sum(x<.50 for x in accuracy),
                          "below_80":sum(x<.80 for x in accuracy),"assigned_below_50":assigned_low}
    value["first_level_correct"]=sum(r["first_identity_correct"] for r in rows)
    return value
