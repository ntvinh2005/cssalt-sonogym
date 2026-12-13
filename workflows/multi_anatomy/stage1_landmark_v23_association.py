"""Candidate-independent joint correspondence on frozen measured vertices."""

from collections import defaultdict

import numpy as np

ARMS = ("J0", "J1", "J2", "J3", "J4", "J5")


def track(row):
    if row["part"] == 2:
        return "SP"
    side = row["side"] or row["chain_side"] or "unknown"
    return f"{row['part']}:{side}"


def l5_options(nodes, obs, offsets, cfg):
    """Use lane-balanced local pairs and fitted part offsets, preserving lateral locality."""
    pairs = np.asarray(obs["local"])
    separation = np.linalg.norm(pairs[:,0] - pairs[:,1], axis=1)
    valid = (pairs[:,0,0] > pairs[:,1,0]) & (separation >= 3) & (separation <= 22)
    indexes = np.flatnonzero(valid)
    result = {}
    for i,row in nodes.items():
        profile = offsets.get(str(row["part"]))
        if profile is None or row["point_count"] < 4 or row["reliability"] < .12 or not len(indexes):
            continue
        center = np.asarray(row["median"])
        expected = np.asarray(profile["median_mm"]) - obs["fit_endpoint_offset"]
        scale = np.maximum(profile["scale_mm"], [cfg["l5_minimum_axial_scale_mm"],
                            cfg["l5_minimum_lateral_scale_mm"],cfg["l5_minimum_posterior_scale_mm"]])
        # The legacy offsets express lateral magnitude, not an anatomical side label.
        delta = center - pairs[indexes,0]
        delta[:,1] = abs(delta[:,1])
        # Local within-mode acoustic spread is uncertainty. A full-field extent does not
        # turn a large longitudinal fit residual into evidence for a particular vertebra.
        spread = np.minimum(obs.get("local_uncertainty_mm", np.zeros(3)), scale)
        uncertainty = np.hypot(scale, spread)
        residual = abs(delta - expected)/uncertainty
        costs = residual @ np.array([1., .25, .25])
        best = int(np.argmin(costs))
        result[i] = {"cost":float(costs[best]), "track":track(row),
                     "view":int(indexes[best]), "residual_mm":delta[best]-expected}
    return result


def regions(anchors, xyz, cfg):
    """Preserve original region IDs and deduplicate regions with shared measured support."""
    result = []
    for index,row in enumerate(anchors):
        if not row["valid"]:
            continue
        ids = np.unique(np.asarray(row.get("vertices",[]),dtype=int))
        if not len(ids):
            continue
        if ids.min() < 0 or ids.max() >= len(xyz):
            raise ValueError("Sacrum support is not on the sealed measured cloud")
        duplicate = next((r for r in result if len(np.intersect1d(r["vertices"],ids)) /
                          len(np.union1d(r["vertices"],ids)) >= cfg["sacrum_overlap_dedup"]), None)
        if duplicate is not None:
            duplicate["aliases"].append(index)
        else:
            result.append({"id":index,"aliases":[index],"xyz":xyz[ids],"vertices":ids,
                           "center":row["anchor_xyz"],"uncertainty_mm":row.get("uncertainty_mm") or 0.})
    return result


def s1_options(regions, obs, cfg):
    """Compare S1 to local measured cortical support and a local cranial envelope."""
    scale = np.asarray(cfg["s1_surface_scale_mm"])
    spread = np.minimum(obs.get("local_uncertainty_mm", np.zeros(3)), scale)
    result = []
    for r in regions:
        rows = []
        for pair in obs["local"]:
            l5,s1 = pair
            gap = np.linalg.norm(l5-s1)
            if not (l5[0] > s1[0] and 3 <= gap <= 22):
                continue
            patch = r["xyz"][abs(r["xyz"][:,1]-s1[1]) <= cfg["s1_lateral_band_mm"]]
            if len(patch) < cfg["s1_minimum_local_vertices"]:
                continue
            d = patch-s1
            residual = np.linalg.norm(d/np.hypot(scale,spread),axis=1)
            order = np.argsort(residual)[:cfg["s1_minimum_local_vertices"]]
            closest = patch[order[0]]
            cranial = float(np.percentile(patch[:,0],90))
            bandwidth = cfg["s1_boundary_slack_mm"] + min(r["uncertainty_mm"],cfg["s1_boundary_uncertainty_cap_mm"])
            boundary_cost = abs(s1[0]-cranial)/bandwidth
            # Both tests look at the same patch and must not be multiplied.
            cost = max(float(np.median(residual[order])), boundary_cost)
            rows.append({"cost":cost,"nearest_vertex_mm":closest,"s1_mm":s1,"cranial_mm":cranial,
                         "residual_mm":d[order[0]],"patch_vertices":len(patch)})
        if rows:
            result.append({"id":r["id"],"aliases":r["aliases"],"center":r["center"],
                           "cost":float(np.median([p["cost"] for p in rows])),
                           "verified_views":sum(p["cost"]<=cfg["s1_verified_maximum_cost"] for p in rows),
                           "views":rows})
    return sorted(result,key=lambda r:(r["cost"],r["id"]))


def group_options(options,nodes,edges,spacing,cfg):
    """Bounded expansion from each local seed using existing plausible zero-offset links."""
    adjacency = defaultdict(dict)
    radius = spacing * cfg["same_level_max_spacing_fraction"]
    for edge in edges:
        i,j = edge["nodes"]
        p = edge["probabilities"]
        if i in options and j in options and abs(nodes[i]["s_common"]-nodes[j]["s_common"]) <= radius:
            adjacency[i][j] = adjacency[j][i] = float(p[4])
    threshold = cfg["same_level_link_minimum"]
    order = sorted(options,key=lambda i:(options[i]["cost"],i))
    hypotheses = set()
    for seed in order:
        chosen = [seed]
        families = defaultdict(list, {options[seed]["track"]:[seed]})
        for _ in range(len(options)):
            compatible = []
            for i in order:
                f = options[i]["track"]
                previous = families.get(f,[])
                if i in chosen or len(previous) >= cfg["maximum_same_family_fragments"]:
                    continue
                strengths = [adjacency[j][i] for j in chosen if i in adjacency[j]]
                if not strengths or max(strengths) < threshold:
                    continue
                if max(abs(nodes[j]["s_common"]-nodes[i]["s_common"]) for j in chosen) > radius:
                    continue
                if previous and not all(j in adjacency[i] and adjacency[i][j] >= threshold and
                        abs(nodes[j]["s_common"]-nodes[i]["s_common"]) <= cfg["fragment_max_axial_mm"] for j in previous):
                    continue
                compatible.append((options[i]["cost"],-max(strengths),i))
            if not compatible:
                break
            _,_,i = min(compatible)
            chosen.append(i)
            families[options[i]["track"]].append(i)
        hypotheses.add(tuple(sorted(chosen)))
    return sorted(hypotheses)


def family_weights(members,nodes):
    by_family = defaultdict(list)
    for i in sorted(set(members)):
        by_family[track(nodes[i])].append(i)
    return {i: 1/(len(by_family)*len(m)) for m in by_family.values() for i in m}


def reweight(hypotheses, null):
    if not hypotheses:
        return []
    modes = defaultdict(list)
    for h in hypotheses:
        modes[h["mode"]].append(h)
    confidence = {k:max(h["confidence"] for h in rows) for k,rows in modes.items()}
    total = sum(confidence.values())
    if not total:
        return []
    result = []
    for k, rows in modes.items():
        logits = np.array([-h["cost"] for h in rows])
        alternatives = defaultdict(int)
        for h in rows:
            alternatives[tuple(h["members"])] += 1
        relative = np.exp(logits-logits.max()) / [alternatives[tuple(h["members"])] for h in rows]
        relative /= relative.sum()
        for h,w in zip(rows,relative,strict=True):
            result.append({**h,"weight":float((1-null)*confidence[k]*w/total)})
    return result


def hypothesize(arm,nodes,edges,regions,observations,offsets,spacing,legacy,cfg):
    result, audit = [], []
    for mode, obs in enumerate(observations):
        l5 = l5_options(nodes, obs, offsets, cfg)
        l5 = {i:r for i,r in l5.items() if r["cost"] <= legacy["anchor_cost_limit"]
              and i != legacy.get("excluded_association_node")}
        sacrum = s1_options(regions,obs,cfg)
        best = next(iter(sacrum),None)
        local = np.asarray(obs["local"])
        gap = np.linalg.norm(local[:,0]-local[:,1],axis=1)
        plausible_pair = (local[:,0,0]>local[:,1,0]) & (gap>=3) & (gap<=22)
        # Full-region evaluator geometry lacks lane IDs. Confirm its physical support
        # identically without interpreting reference slices as recorded observations.
        minimum_views = cfg["s1_minimum_corroborating_views"]
        vetted = bool(best and best["cost"] <= cfg["s1_verified_maximum_cost"]
                      and best["verified_views"] >= minimum_views
                      and np.mean(plausible_pair) >= cfg["mode_identity_fraction"])
        audit.append({"mode":mode,"l5":l5,"sacrum":sacrum,"identity_verified":vetted,
                      "joint_available":bool(l5 and best),
                      "reason":"S1 locally corroborated" if vetted else "S1 missing or outside local support"})
        if not l5 or (arm in {"J2","J4","J5"} and best is None) or (arm=="J5" and not vetted):
            continue
        groups = group_options(l5,nodes,edges,spacing,cfg) if arm in {"J3","J4","J5"} else [(i,) for i in l5]
        current = []
        for members in groups:
            weights = family_weights(members,nodes)
            cost_l5 = sum(weights[i]*l5[i]["cost"] for i in members)
            # Region alternatives share one transition. Keep a single cost-normalized
            # record for each group and measured region. Overlaps were deduplicated.
            for r in sacrum if arm in {"J2","J4","J5"} else [None]:
                if arm=="J5" and (r["cost"]>cfg["s1_verified_maximum_cost"] or r["verified_views"]<minimum_views):
                    continue
                cost = cost_l5 if r is None else ((1-cfg["joint_cost_share_s1"])*cost_l5
                                                  + cfg["joint_cost_share_s1"]*r["cost"])
                if cost <= legacy["anchor_cost_limit"]:
                    current.append({"mode":mode,"members":members,"family_weights":weights,
                                    "node":min(members,key=lambda i:(l5[i]["cost"],i)),
                                    "sacrum":r["id"] if r else None,"cost":cost,"cost_l5":cost_l5,
                                    "cost_s1":r["cost"] if r else None,"confidence":obs.get("confidence",1.)})
        result.extend(sorted(current,key=lambda h:(h["cost"],h["members"],h["sacrum"] or -1))[:cfg["maximum_groups_per_mode"]])
    ranked = sorted(result,key=lambda h:(h["cost"],h["mode"],h["members"]))
    ambiguous = len({h["mode"] for h in ranked}) > 1 or (
        len(ranked)>1 and ranked[1]["cost"]-ranked[0]["cost"]<=legacy["association_ambiguous_cost_gap"]
        and not set(ranked[0]["members"]) & set(ranked[1]["members"]))
    return reweight(ranked,legacy["null_weight"]),audit,ambiguous
