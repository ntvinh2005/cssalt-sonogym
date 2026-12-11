"""Decode signed relations and integrate admitted hypotheses with frozen S2."""

import warnings

import numpy as np

from .stage1_landmark_v134a_rules import common_score, key_of, propagate
from .stage1_landmark_v134b_rules import pool_features
from .stage1_landmark_v135a_rank import raw_order
from .stage1_landmark_v142 import replace_map
from .stage1_landmark_v160_graph import (
    OFFSETS, alternatives, costs, integrate_offsets, optimize, translations,
)

ARMS = tuple(f"V162-R{i}" for i in range(5))


def ordered(partition, rows, spacing):
    for component in partition:
        if max(r for _,r in component)>4:
            return False
        tracks = {}
        for i,r in component:
            track = rows[i]["track"]
            if track:
                tracks.setdefault(track,[]).append((rows[i]["s_common"],r))
        for values in tracks.values():
            for s,l in values:
                if any(t-s>=.65*spacing and q>l for t,q in values):
                    return False
    return True


def forest(rows, edges, p, spacing, threshold):
    selected, reasons = {}, {}
    confidence = p.max(axis=1)
    for k in sorted(range(len(edges)),key=lambda k:(-confidence[k],edges[k])):
        edge = edges[k]
        if confidence[k]<threshold:
            reasons[edge] = "below confidence threshold"
            continue
        trial = {**selected, edge:int(OFFSETS[p[k].argmax()])}
        try:
            groups = integrate_offsets(trial)
        except ValueError as error:
            if "cycle" not in str(error):
                raise
            reasons[edge] = "contradictory cycle"
            continue
        if not ordered(groups,rows,spacing):
            reasons[edge] = "relative span or track ordering"
            continue
        selected = trial
        reasons[edge] = "accepted"
    return integrate_offsets(selected), [reasons[e] for e in edges]


def global_decode(rows, edges, p, spacing, plan, independent, *, record_principal=False):
    penalties, matrices = costs(rows,edges,p,spacing,plan)
    # HiGHS accepts threads through SciPy's forwarding option.
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Unrecognized options detected.*", category=RuntimeWarning)
        labels, info = optimize(penalties,matrices,plan["solve_seconds_per_arm"])
    if record_principal:
        info["principal_slots"] = labels
    if info["incumbent"] and labels:
        raw = alternatives(labels,penalties,matrices,plan["cap_relative"])
        relative = [tuple(group for group in configuration if len(group)>1) for configuration in raw]
        adm = [p for p in dict.fromkeys(relative) if p and ordered(p,rows,spacing)]
        if adm:
            return adm,{**info,"decoder":"MILP","admissible_relative":len(adm),
                        "incumbent_admissible":relative[0] in adm}
    coarse = [independent] if independent else []
    return coarse,{**info,"decoder":"confidence forest" if coarse else "abstained",
                   "admissible_relative":len(coarse),"incumbent_admissible":False}


def hypothesis(n, labels, anchors, anchor, index, source):
    h = {"labels":labels,"id":index,"source":source,"sources":[source],"anchor_index":anchor}
    value,evidence = common_score(h,n.by_id,n.tracks,anchors[anchor],n.prior,n.cfg,n.priors,n.extent)
    complete = propagate(h,n.by_id,n.prior,n.cfg,n.extent,True)
    return {**h,"score":value,"evidence":evidence,"completed":complete}


def absolute(n, partitions, anchors, plan):
    cap = plan["cap_relative"]
    combinations = {}
    audit = []
    standalone = {}
    selected_anchor = 0
    common_anchors = set(range(len(anchors)))
    for k, partition in enumerate(partitions):
        records = []
        for group in partition:
            options, pick = translations(group,n,anchors,plan)
            records.append({"relative":group,"translations":options,"selected":pick})
        audit.append(records)
        if k==0:
            candidates = []
            for r in records:
                for option in r["translations"]:
                    if option["start"] == r["selected"]:
                        standalone.update(option["labels"])
                        common_anchors.intersection_update(option["passed"])
                        candidates.extend((max(option["labels"].values()),option["residuals"][a],a)
                                          for a in option["passed"])
            if candidates:
                selected_anchor = min(candidates,key=lambda x:(-x[0],x[1],x[2]))[-1]
        for a in range(len(anchors)):
            beam = [(0.,{})]
            for r in records:
                allowed = [q for q in r["translations"] if a in q["passed"]]
                if not allowed:
                    continue
                trial = [(score+q["residuals"][a],{**labels,**q["labels"]})
                         for score,labels in beam for q in allowed]
                beam = sorted(trial,key=lambda x:(x[0],tuple(sorted(x[1].items()))))[:cap]
            for rank,(score,labels) in enumerate(beam):
                if not labels:
                    continue
                key = tuple(sorted(labels.items()))
                priority = (rank,k,score,a)
                if key not in combinations or priority<combinations[key][0]:
                    combinations[key]=(priority,labels,a)
    if standalone and common_anchors:
        key=tuple(sorted(standalone.items()))
        # Preserve the directly decoded map in the diagnostic pool.
        a = selected_anchor if selected_anchor in common_anchors else min(common_anchors)
        combinations[key]=((-1,0,0.,a),standalone,a)
    ranked = sorted(combinations.values(),key=lambda x:(x[0],tuple(sorted(x[1].items()))))[:cap]
    generated = [hypothesis(n,labels,anchors,a,i,"signed graph") for i,(_,labels,a) in enumerate(ranked)]
    # R1–R3 evaluate the raw graph-derived point decisions without S2 or propagation.
    initial = [hypothesis(n,standalone,anchors,selected_anchor,0,"signed graph")] if standalone else []
    output = n.apply(initial,[],0.,None,best=True,anchor=anchors[selected_anchor],anchors=[*n.anchors,*anchors[1:]])
    return output, generated, audit


def integrate(n, old, generated, baseline, selected, anchors, setup):
    archived = {key_of(h) for h in old}
    generator = [c for c in generated if key_of(c) not in archived]
    if not generator:
        return baseline, old, "no distinct graph candidate"
    # The same common feature implementation is applied to both inventories.
    old_ranked = raw_order(pool_features(old),setup["head"])
    before = {key_of(h):h for h in old_ranked}
    for h in old:
        np.testing.assert_allclose(before[key_of(h)]["features"],h["features"],atol=1e-12,rtol=0)
        np.testing.assert_allclose(before[key_of(h)]["score"],h["score"],atol=1e-10,rtol=0)
    new = [{**c,"id":i} for i,c in enumerate(generator,len(old))]
    ranked = raw_order(pool_features(old+new),setup["head"])
    if key_of(ranked[0]) in before:
        return baseline, ranked, "highest S2 candidate is archived"
    if selected is None:
        # A1 abstained with no ranked reference for the frozen comparison margin.
        return baseline, ranked, "no archived comparison score"
    fraction, policy = setup["policy"]
    revised, changed = replace_map(n,ranked,baseline,selected,anchors,fraction,setup["margin_unit"],policy)
    return revised,ranked,"accepted graph candidate" if changed else "below frozen A1 replacement margin"
