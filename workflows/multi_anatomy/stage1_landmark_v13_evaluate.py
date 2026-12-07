"""Score relative and absolute labels without exposing references to the actor."""

from collections import Counter
from itertools import combinations

import numpy as np

from run_stage1_confirmation import read_json
from .stage1_landmark_v8_audit import PROTOCOL as V8
from .stage1_landmark_v8_evaluation import matching
from .stage1_landmark_v9_evaluate import score_prediction
from .stage1_landmark_v13_rules import PARTS, descriptors, label, sacral_support


def maps(prediction, result):
    source = prediction["membership"]
    absolute = np.zeros(len(source), np.int8)
    relative = np.zeros(len(source), np.int8)
    side = np.full(len(source), -1, np.int8)
    flags = np.zeros(len(source), np.uint8)
    for item in result["clusters"]:
        at = source == item["id"]
        absolute[at], relative[at] = item["level"] or 0, item["relative"] or 0
        side[at] = {None:-1,"L":0,"R":1}[item["side"]]
        flags[at] = (1 if item["duplicate"] else 0) | (2 if item["outlier"] else 0)
    return absolute, relative, side, flags


def point_counts(expected, predicted, mask):
    assigned = mask & (predicted>0)
    error = predicted[assigned]-expected[assigned]
    return {"qualified":int(mask.sum()),"assigned":int(assigned.sum()),
            "correct":int(np.sum(error==0)),"unknown":int((mask&~assigned).sum()),
            "off_by_one":int(np.sum(abs(error)==1)),"off_by_more":int(np.sum(abs(error)>1)),
            "signed_errors":dict(Counter(map(int,error)))}


def overlaps(baseline, refs):
    counts = np.zeros((len(baseline["clusters"]),len(refs)),int)
    names = {r["identity"]:i for i,r in enumerate(refs)}
    for i,c in enumerate(baseline["clusters"]):
        for identity,n in c["identities"].items():
            counts[i,names[identity]]=n
    return counts


def score(prediction, result, ref, baseline):
    absolute, relative, side, flags = maps(prediction,result)
    points = point_counts(ref["owner"],absolute,ref["lumbar"])
    qualified_target = ref["truth"] >= 0
    joint = qualified_target & (ref["part"]==prediction["semantic"]) & (absolute==ref["owner"])
    refs = ref["references"]
    matched = {r["identity"]:baseline["clusters"][r["matched_cluster"]]["instance_id"]
               for r in baseline["references"] if r["eligible"] and r["matched_cluster"] is not None}
    items = {r["id"]:r for r in result["clusters"]}
    matches = overlaps(baseline,refs)
    predicted_levels = [items[c["instance_id"]]["level"] for c in baseline["clusters"]]
    ref_levels = [int(r["identity"][1]) for r in refs]
    part_ok = np.equal.outer([c["part"] for c in baseline["clusters"]],[r["part"] for r in refs])
    level_ok = np.equal.outer(np.array(predicted_levels,object),np.asarray(ref_levels))
    criteria = read_json(V8)
    args = (matches,np.array([c["qualified"] for c in baseline["clusters"]]),
            np.array([len(r["vertices"]) for r in refs]),part_ok & level_ok,
            np.array([r["eligible"] for r in refs]),criteria)
    numbered = {str(v):matching(*args,v) for v in (.5,.75)}
    recovered = [refs[i]["identity"] for i in numbered["0.5"]]
    supported = {ref_levels[i] for i,r in enumerate(refs) if r["eligible"]}
    sparse = {ref_levels[i] for i,r in enumerate(refs) if not r["eligible"]} - supported
    recovered_levels = {int(key[1]) for key in recovered}
    order = Counter()
    wrong_levels = []
    observed_first = []
    instance_correct_points=0
    for identity,key in matched.items():
        expected = int(identity[1])
        item = items[key]
        guessed = item["level"]
        if item["relative"] == 1:
            observed_first.append(expected)
        if guessed is not None and guessed != expected:
            wrong_levels.append(identity)
    for j,i in numbered["0.5"].items():
        instance_correct_points += int(matches[i,j])
    for (id_a,key_a),(id_b,key_b) in combinations(matched.items(),2):
        a,b = items[key_a],items[key_b]
        if id_a[1] == id_b[1]:
            order["same_total"]+=1
            order["same_correct"]+=int(a["relative"] is not None and a["relative"]==b["relative"])
        else:
            order["different_total"]+=1
            if a["relative"] is not None and b["relative"] is not None:
                order["different_ordered"]+=int((int(id_a[1])-int(id_b[1]))*(a["relative"]-b["relative"])<0)
                order["duplicate_level"]+=int(a["relative"]==b["relative"])
    different = sum(n for k,n in points["signed_errors"].items() if k!=0)
    shift = next((k for k,n in points["signed_errors"].items()
                  if k!=0 and n>=.65*points["assigned"] and different>0 and len(recovered_levels)<len(supported)),0)
    l5 = result["first_level"]==5 and bool(observed_first) and set(observed_first)=={5}
    first_identity_correct = result["first_level"] is not None and set(observed_first)=={result["first_level"]}
    part_counts = {p:{"qualified":int(sum(r["eligible"] and r["part"]==k for r in refs)),
                      "numbered_50":sum(refs[i]["part"]==k for i in numbered["0.5"]),
                      "numbered_75":sum(refs[i]["part"]==k for i in numbered["0.75"]),
                      "points":point_counts(ref["owner"],absolute,qualified_target & (ref["part"]==k))}
                   for k,p in enumerate(PARTS)}
    by_level = {str(l):point_counts(ref["owner"],absolute,ref["lumbar"]&(ref["owner"]==l)) for l in range(1,6)}
    side_mask = qualified_target & np.isin(ref["side"], (0,1)) & (side>=0)
    return {"owner":points,"part_level_points":int(joint.sum()),"joint_denominator":int(qualified_target.sum()),
            "part_instance_level_points":instance_correct_points,"numbered_50":len(numbered["0.5"]),
            "numbered_75":len(numbered["0.75"]),"eligible_instances":sum(r["eligible"] for r in refs),
            "parts":part_counts,"levels":by_level,"order":dict(order),"matched_before_numbering":len(matched),
            "numbered_identities":recovered,"supported_levels":sorted(supported),"sparse_only_levels":sorted(sparse),
            "unobserved_levels":sorted(set(range(1,6))-supported-sparse),"correct_levels":sorted(recovered_levels),
            "missed_levels":sorted(supported-recovered_levels),"wrong_matched_instances":sorted(wrong_levels),
            "duplicate_hypotheses":int(sum(r["duplicate"] for r in result["clusters"])),
            "exact_observed_chain":bool(supported and supported==recovered_levels and not wrong_levels),
            "anchor_valid":result["anchor"]["valid"],"five_observed":5 in supported,"L5_first_correct":l5,
            "L5_recovered":5 in recovered_levels,"first_identity_correct":bool(first_identity_correct),
            "systematic_shift":int(shift),"geometric_side_assigned":int(side_mask.sum()),
            "geometric_side_correct":int((side_mask&(side==ref["side"])).sum())}


def oracle_results(x, actor, visits, ref, cfg, prior, margin, selected):
    results = {}
    oracle_p = np.zeros((len(x),4))
    oracle_p[ref["sacrum"],3] = 1.
    correct_anchor = sacral_support(x,oracle_p,cfg)
    reference_route=actor["semantic"].copy()
    qualified = ref["truth"] >= 0
    reference_route[qualified] = ref["part"][qualified]
    ref_probability=actor["probability"].copy()
    ref_probability[qualified]=0
    ref_probability[np.flatnonzero(qualified),reference_route[qualified]]=1
    clean={**actor,"semantic":reference_route,"membership":np.where(qualified,ref["truth"],-1)}
    original_anchor=sacral_support(x,actor["probability"],cfg)
    for key, anch, cloud in (("A",correct_anchor,actor),("C",original_anchor,clean),("AC",correct_anchor,clean)):
        rows=descriptors(x,cloud["semantic"],cloud["probability"],cloud["membership"],visits,anch,cfg)
        rule=selected if selected!="C0" else "C3"
        rel=label(rows,anch,prior,cfg,rule,margin)
        base=score_prediction(cloud["membership"],cloud["semantic"],ref["truth"],ref["references"])
        results[key]={"numbering":rel,"score":score(cloud,rel,ref,base)}
        if key=="AC" and rel["positions"]:
            support = rel["positions"][0]["members"]
            estimates = Counter(int(ref["references"][i]["identity"][1]) for i in support)
            if estimates:
                start=estimates.most_common(1)[0][0]
                if start>rel["positions"][-1]["slot"]:
                    start_oracle=label(rows,anch,prior,cfg,rule,margin,oracle_start=start)
                    results["AC_start"]={"numbering":start_oracle,"score":score(cloud,start_oracle,ref,base)}
    return results


def complement(case):
    t,a,c,sp = (case[k] for k in ("C1","C2","C3","C4"))
    x,y,z,w = (set(d["correct_levels"]) for d in (t,a,c,sp))
    return {"TP_correct":len(x),"SAP_correct":len(y),"both_correct":len(x&y),"fused_correct":len(z),
            "gained_over_TP":sorted(z-x),"gained_over_SAP":sorted(z-y),"gained_over_both":sorted(z-(x|y)),
            "gained_from_SAP_support":sorted((z-x)&y),"gained_from_TP_support":sorted((z-y)&x),
            "lost_from_independent":sorted((x|y)-z),"SP_delta":len(w)-len(z),
            "fused_wrong_extra":len(set(c["wrong_matched_instances"])-set(t["wrong_matched_instances"])-set(a["wrong_matched_instances"])),
            "TP_unavailable":t["chain_positions"]==0,"SAP_unavailable":a["chain_positions"]==0,
            "both_fail":not (x|y),"aligned_positions":c["aligned_positions"]}


def robustness(rows, anch, prior, cfg, rule, margin, x, actor):
    original=label(rows,anch,prior,cfg,rule,margin)
    bounds={r["id"]:r for r in original["clusters"]}
    best = {p:max((r for r in rows if r["part"]==p and bounds[r["id"]]["relative"] is not None),
                  key=lambda r:r["weight"],default=None) for p in (0,1)}
    midway=max((q["slot"]+1 for q in original["positions"]),default=0)//2+1
    remove={
        "one_TP":{best[0]["id"]} if best[0] else set(),
        "one_SAP":{best[1]["id"]} if best[1] else set(),
        "unilateral_chain":{r["id"] for r in rows if r["part"]<2 and r["chain_side"]=="R"},
        "one_TP_level":{r["id"] for r in rows if r["part"]==0 and bounds[r["id"]]["relative"]==midway},
        "both_families_one_level":{r["id"] for r in rows if r["part"]<2 and bounds[r["id"]]["relative"]==midway},
    }
    candidates={k:([r for r in rows if r["id"] not in ids],anch) for k,ids in remove.items()}
    if rows and best[0]:
        dupe={**best[0],"id":max(bounds)+1}
        candidates["duplicate"]=(rows+[dupe],anch)
    outside=min((r for r in rows if bounds[r["id"]]["outlier"]),key=lambda r:r["point_count"],default=None)
    if outside is not None:
        # Hold an existing measured outlier out of the comparator, then include it.
        before=[r for r in rows if r["id"]!=outside["id"]]
        candidates["measured_outlier"]=(rows,anch)
    if anch["valid"]:
        omit=np.asarray(anch["vertices"])[x[anch["vertices"],0]>=anch["s"]-6]
        candidates["reduced_sacrum"]=(rows,sacral_support(x,actor["probability"],cfg,omit=omit))
        candidates["sacral_edge_8mm"]=(rows,{**anch,"s":anch["s"]+8})
    results={}
    for name,(rr,a) in candidates.items():
        if name=="measured_outlier":
            start={r["id"]:r for r in label(before,anch,prior,cfg,rule,margin)["clusters"]}
        else:
            start=bounds
        after={r["id"]:r for r in label(rr,a,prior,cfg,rule,margin)["clusters"]}
        at=[i for i in start.keys() & after.keys() if start[i]["level"] is not None]
        changes=[after[i]["level"]-start[i]["level"] for i in at if after[i]["level"] is not None]
        cranial=[i for i in at if start[i]["relative"] and start[i]["relative"]>midway]
        delta=[after[i]["level"]-start[i]["level"] for i in cranial if after[i]["level"] is not None]
        results[name]={"retained_numbered_before":len(at),"numbered_after":len(changes),
                       "changed":sum(d!=0 for d in changes),"lost":len(at)-len(changes),
                       "cranial_comparator_count":len(cranial),"cranial_signed_changes":Counter(delta),
                       "whole_cranial_shift":bool(len(delta)>=2 and len(delta)==len(cranial) and len(set(delta))==1 and delta[0]!=0)}
    return results
