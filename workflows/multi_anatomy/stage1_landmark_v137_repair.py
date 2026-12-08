"""Generate contiguous, ownership-closed repairs of an archived numbering map."""

from collections import Counter
from itertools import combinations

import numpy as np

from .stage1_landmark_v134a_rules import anchor_error, label_groups, level_centers, local_repairs, ranked_pool
from .stage1_landmark_v136_solver import structural_violations

FEATURES = ("same_level", "adjacent_conflict", "family_support", "ordinal",
            "local_spacing", "boundary_spacing", "shared_boundary", "anchor",
            "changed_support", "removed_support", "new_support", "donor_agreement")


def labels_of(value):
    return {int(i): int(l) for i, l in value.items() if l}


def changed(before, after):
    return {i: (before.get(i, 0), after.get(i, 0)) for i in sorted(before.keys() | after.keys())
            if before.get(i) != after.get(i)}


def signature(labels):
    return tuple(sorted(labels.items()))


def closed_segment(base, donor, levels, keep_missing):
    for i in base.keys() & donor.keys():
        if (base[i] in levels) != (donor[i] in levels):
            return None
    result = {i:l for i,l in base.items() if l not in levels or (keep_missing and i not in donor)}
    result.update({i:l for i,l in donor.items() if l in levels})
    return result


def coherent_start(base, donor, rows, fraction):
    offsets = Counter()
    levels = set()
    for i in base.keys() & donor.keys():
        if rows[i]["reliability"] >= .70:
            offsets[donor[i]-base[i]] += rows[i]["reliability"]
            levels.add(base[i])
    return len(levels) < 2 or not any(k and v >= fraction*sum(offsets.values())
                                     for k,v in offsets.items())


def check_map(n, problem, predicted, cfg, anchor_limit):
    values = np.array([predicted.get(int(i), 0) for i in problem.ids])
    if predicted.keys()-n.by_id.keys() or set(predicted.values())-set(range(1, 6)):
        return "invalid_cluster_or_level", {}
    if structural_violations(problem, np.where(values, 6-values, 0)):
        return "within_track_order_or_group_centers", {}
    groups = label_groups(predicted)
    if not groups:
        return "empty_edit", {}
    centers = level_centers(groups, n.by_id)
    ratios = {(a,b):(centers[b]-centers[a])/(a-b)/problem.spacing
              for a,b in zip(centers, list(centers)[1:])}
    if any(not cfg["minimum_spacing_ratio"] <= v <= cfg["maximum_spacing_ratio"] for v in ratios.values()):
        return "local_or_boundary_spacing", {}
    for _, ids in groups:
        for i,j in combinations(ids, 2):
            a,b = n.by_id[i], n.by_id[j]
            if (a["track"] and a["track"] == b["track"] and min(a["reliability"],b["reliability"]) >= .70
                    and abs(a["s_common"]-b["s_common"]) > cfg["fragment_separation_ratio"]*problem.spacing):
                return "duplicate_position", {}
    if not n.anchor.get("valid"):
        return "missing_measured_anchor", {}
    first = next(iter(centers))
    residual = float(anchor_error(centers[first], first, n.anchor, n.prior, n.priors))
    if abs(residual) > anchor_limit:
        return "anchor_residual", {}
    return None, {"centers":centers, "spacing_ratios":[[a,b,v] for (a,b),v in ratios.items()],
                  "anchor_residual":residual}


def evidence(n, base, after, donor, levels, geometry, votes, total):
    edits = changed(base, after)
    def measures(labels):
        groups = label_groups(labels)
        local = {l:ids for l,ids in groups if l in levels}
        def capped(ids):
            by_track = {}
            for i in ids:
                row = n.by_id[i]
                if row["track"]:
                    prior = by_track.get(row["track"], 0.)
                    by_track[row["track"]] = max(prior, row["reliability"])
            return sum(min(1.25,sum(w for t,w in by_track.items() if t.startswith(family)))
                       for family in ("TP","SAP","SP"))/3.75
        same = [np.tanh(n.extent(i,j)["score"]) for ids in local.values() for i,j in combinations(ids,2)
                if n.by_id[i]["track"] != n.by_id[j]["track"]]
        adjacent = [max(0., np.tanh(n.extent(i,j)["score"])) for (a,ids),(b,other) in zip(groups,groups[1:])
                    if a-b==1 and (a in levels or b in levels) for i in ids for j in other]
        t = sorted((r["track"],r["s_common"],i,labels[i]) for i,r in n.by_id.items()
                   if i in labels and r["track"])
        ordered = [a[3]>=b[3] for a,b in zip(t,t[1:]) if a[0]==b[0] and (a[3] in levels or b[3] in levels)]
        centers = level_centers(groups,n.by_id)
        inner, border = [], []
        for a,b in zip(centers,list(centers)[1:]):
            if a not in levels and b not in levels:
                continue
            agreement = max(0., 1-abs((centers[b]-centers[a])/(a-b)/n.prior["spacing"]-1))
            (inner if a in levels and b in levels else border).append(agreement)
        return np.array([np.mean(same) if same else 0., -np.mean(adjacent) if adjacent else 0.,
                         sum(capped(ids) for ids in local.values())/len(levels),
                         np.mean(ordered) if ordered else .5,
                         np.mean(inner) if inner else .5, np.mean(border) if border else .5])
    support = lambda ids:sum(n.by_id[i]["reliability"] for i in ids)/max(1.,total)
    shared = [i for i in base if base[i] not in levels and base[i]==donor.get(i)]
    outside = [i for i in base if base[i] not in levels]
    shared_fraction = support(shared)/support(outside) if outside else 0.
    after_evidence = measures(after)
    boundary_value = (after_evidence[5]+shared_fraction)/2
    agreement = sum(votes[i][new]-votes[i][old] for i,(old,new) in edits.items())/max(1,len(edits))
    vector = [*(after_evidence-measures(base)), shared_fraction,
              1/(1+.42*geometry["anchor_residual"]**2),
              support(edits), support(i for i,(old,new) in edits.items() if old and not new),
              support(i for i,(old,new) in edits.items() if not old and new), agreement]
    return list(map(float,vector)), float(boundary_value)


def proposals(n, problem, base, candidates, cfg, allow_two=False):
    rejects = Counter()
    donors = {}
    for h in candidates:
        labels = labels_of(h["labels"])
        if labels:
            donors.setdefault(signature(labels), h)
    donor_maps = [dict(k) for k in donors]
    votes = {i:Counter(d.get(i,0) for d in donor_maps) for i in n.by_id}
    totals = sum(r["reliability"] for r in n.by_id.values())
    if donor_maps:
        votes = {i:{l:p[l]/len(donor_maps) for l in range(6)} for i,p in votes.items()}
    anchor_limit = cfg["anchor_limit"]
    result = {}

    def register(labels, intervals, donor, source, destination):
        if labels == base:
            rejects["no_change"] += 1
            return
        key = signature(labels)
        if key in destination:
            rejects["duplicate_map"] += 1
            return
        error, proof = check_map(n,problem,labels,cfg,anchor_limit)
        if error:
            rejects[error] += 1
            return
        levels = set().union(*(set(range(a,b+1)) for a,b in intervals))
        edits = changed(base,labels)
        if any(old and old not in levels or new and new not in levels for old,new in edits.values()):
            raise ValueError("Repair edits an unaffected level")
        vector,boundary = evidence(n,base,labels,donor,levels,proof,votes,totals)
        destination[key] = {"labels":labels,"intervals":intervals,"changed":edits,"donor":donor,
                            "source":source,"proof":proof,"features":vector,"boundary":boundary}

    for width in range(1,cfg["maximum_extension_interval"]+1):
        for lo in range(1,7-width):
            hi = lo+width-1
            levels = set(range(lo,hi+1))
            for donor,h in zip(donor_maps,donors.values(),strict=True):
                if not any(l in levels for l in donor.values()):
                    continue
                if not coherent_start(base,donor,n.by_id,cfg["shift_agreement_fraction"]):
                    rejects["dominant_donor_shift"] += 1
                    continue
                for retain in (False,True):
                    candidate = closed_segment(base,donor,levels,retain)
                    if candidate is None:
                        rejects["crosses_interval_boundary"] += 1
                    else:
                        register(candidate,[(lo,hi)],donor,h["source"],result)
    primary = [v for v in result.values() if v["intervals"][0][1]-v["intervals"][0][0] < cfg["maximum_primary_interval"]]
    extension = [v for v in result.values() if v["intervals"][0][1]-v["intervals"][0][0] >= cfg["maximum_primary_interval"]]
    combined = {}
    if allow_two:
        for a,b in combinations(primary,2):
            if a["intervals"][0][1] < b["intervals"][0][0] or b["intervals"][0][1] < a["intervals"][0][0]:
                result = dict(base)
                for i,(_,new) in (a["changed"] | b["changed"]).items():
                    if new:
                        result[i] = new
                    else:
                        result.pop(i,None)
                if signature(result) not in {signature(a["labels"]),signature(b["labels"])}:
                    register(result,sorted(a["intervals"]+b["intervals"]),a["donor"]|b["donor"],
                             "two compatible donors",combined)

    earlier = local_repairs({"labels":base},[{"labels":d} for d in donor_maps],n.cfg["max_hybrids"])
    restricted = {}
    for h in earlier:
        candidate = h["labels"]
        modified = {l for pair in changed(base,candidate).values() for l in pair if l}
        register(candidate,[(min(modified),max(modified))],candidate,h["source"],restricted)
    order = ranked_pool([{"source":"no repair","labels":base},
                         *({"source":"historical local repair","labels":h["labels"]} for h in restricted.values())],
                        n.by_id,n.tracks,n.anchor,n.prior,n.cfg,n.priors,n.extent)
    old_selected = restricted.get(signature(order[0]["labels"])) if order else None
    return {"single":primary,"width_three":extension,"double":list(combined.values()),
            "restricted":list(restricted.values()),"restricted_selected":old_selected,
            "rejected":dict(rejects),"unique_donors":len(donors)}


def deterministic(h):
    geometry,conflict,votes,order,spacing,boundary,shared,anchor,affected,removed,new,agreement = h["features"]
    return (.14*geometry+.08*conflict+.15*votes+.08*order+.12*spacing+.16*boundary
            +.07*(shared-.5)+.05*(anchor-.5)-.10*affected-.25*removed+.20*new+.08*agreement)
