"""Align measured anatomical tracks using local gaps and an independent sacral anchor."""

import numpy as np

TRACKS = ("TP-A", "TP-B", "SAP-A", "SAP-B", "SP")
FAMILIES = ("TP", "SAP", "SP")
TRACK_FAMILY = dict(zip(TRACKS, (0, 0, 1, 1, 2), strict=True))


def descriptors(rows, prior, cfg):
    """Use local measured geometry for side and remove fitting family offsets before alignment."""
    if not rows:
        return []
    medians = np.asarray([r["median"] for r in rows])
    is_sp = np.asarray([r["part"] == 2 and r["point_count"] >= 20 for r in rows])
    # Fitting prior offsets align observations of the same level, without any translation in Y.
    axis = medians[:, 0] - np.asarray([prior["offset"][r["part"]] for r in rows])
    if is_sp.sum() >= 3 and np.ptp(axis[is_sp]) >= prior["spacing"]:
        center = np.median(medians[is_sp, 1])
        p = axis[is_sp]
        y = medians[is_sp, 1]
        slopes = [(y[j]-y[i])/(p[j]-p[i]) for i in range(len(p)) for j in range(i+1,len(p))
                  if abs(p[j]-p[i]) >= prior["spacing"]]
        slope = np.clip(np.median(slopes), -.20, .20) if slopes else 0.
        focus = np.median(p)
    else:
        candidates = [r["median"][1]-r["side_offset_mm"] for r in rows if r.get("side_offset_mm") is not None]
        center = float(np.median(candidates)) if candidates else float(np.median(medians[:,1]))
        slope, focus = 0., np.median(axis)
    output = []
    for row, along in zip(rows, axis, strict=True):
        median, quantiles = row["median"], np.asarray(row["quantiles"])
        midline = center + slope * (along-focus)
        displacement = median[1]-midline
        clear_side = abs(displacement) >= cfg["minimum_side_mm"] and (
            quantiles[1,1] > midline or quantiles[3,1] < midline)
        part = row["part"]
        track = "SP" if part == 2 else f"{FAMILIES[part]}-{'A' if displacement<0 else 'B'}" if clear_side else None
        spread = quantiles[4,0]-quantiles[0,0]
        confidence = float(np.clip(row["weight"],0,1.))
        confidence *= .87+.13*min(1.,len(row.get("lanes",()))/3)
        confidence *= 1/(1+.38*max(0.,spread/prior["spacing"]-.65))
        output.append({**row, "track": track, "s_common": float(along), "local_midline_mm": float(midline),
                       "spread_mm": float(spread), "reliability": confidence,
                       "geometric_side": None if part==2 or not clear_side else ("A" if displacement<0 else "B")})
    return output


def gap_options(distance, spacing, cfg, scan=True):
    """Return plausible local jumps with soft spacing costs and explicit missing positions."""
    results = []
    for steps in range(1, cfg["max_gap_steps"]+1):
        step = distance/steps/spacing
        if cfg["min_gap_fraction"] <= step <= cfg["max_gap_fraction"]:
            cost = .5*((step-1)/cfg["gap_scale_fraction"])**2*np.sqrt(steps)
            cost += (steps-1)*cfg["missing_penalty"]*(1. if scan else .72)
            results.append((steps,float(cost)))
    return results


def tracks(rows, prior, cfg):
    output = {}
    for name in TRACKS:
        eligible = sorted((r for r in rows if r["track"]==name and r["point_count"]>=cfg["minimum_points"]),
                          key=lambda r:(r["s_common"],int(r["vertices"][0])))
        positions = []
        for row in eligible:
            previous = positions[-1] if positions else None
            if previous and row["s_common"]-previous["start"]<=cfg["track_duplicate_fraction"]*prior["spacing"]:
                previous["members"].append(row["id"])
                if row["reliability"]>previous["weight"]:
                    previous.update(center=row["s_common"],representative=row["id"],weight=row["reliability"])
            else:
                positions.append({"slot":len(positions),"start":row["s_common"],"center":row["s_common"],
                                  "members":[row["id"]],"representative":row["id"],"weight":row["reliability"]})
        for p, q in zip(positions, positions[1:]):
            q["gap_hypotheses"] = [{"steps": n,"cost": cost} for n,cost in gap_options(
                q["center"]-p["center"],prior["spacing"],cfg)]
        output[name] = {"positions":positions}
    return output


def candidates(rows, independent, prior, cfg, families, vote, one_track=None):
    name_list = tuple(n for n in TRACKS if TRACK_FAMILY[n] in families and (one_track is None or n==one_track))
    pool = [p | {"track":name} for name in name_list for p in independent[name]["positions"]]
    observed_lanes = {r["id"]:r.get("lanes",()) for r in rows}
    radius = cfg["position_radius_fraction"]*prior["spacing"]
    seen = {}
    for seed in sorted(pool,key=lambda p:p["center"]):
        neighbors = [p for p in pool if abs(p["center"]-seed["center"])<=radius]
        present = {}
        for track in name_list:
            options = [p for p in neighbors if p["track"]==track]
            if options:
                present[track] = max(options,key=lambda p:p["weight"]-.34*abs(p["center"]-seed["center"])/radius)
        stable_center = float(np.average([p["center"] for p in present.values()],
                              weights=[max(.08,p["weight"]) for p in present.values()]))
        members = [p["representative"] for p in present.values()]
        family_votes = [min(1.25,sum((p["weight"] if vote=="weighted" else .67)
                        for name,p in present.items() if TRACK_FAMILY[name]==part))
                        for part in families]
        observed_families = [part for part,v in zip(families,family_votes,strict=True) if v>0.]
        reliability = max(p["weight"] for p in present.values())
        if reliability < (.32 if one_track else .50) or (
                one_track is None and len(present)==1 and reliability<.66):
            continue
        center_cost = float(np.mean([abs(p["center"]-stable_center)/radius for p in present.values()]))
        reward = .45+.62*sum(family_votes)+.29*(len(observed_families)-1)-.24*center_cost
        if one_track:
            reward = .38+.9*reliability
        signature = tuple(sorted(members))
        alternatives = [{"id":i,"kept":p["representative"]} for p in present.values()
                        for i in p["members"] if i!=p["representative"]]
        seen[signature] = {"center":stable_center,"members":members,"tracks":list(present),
                           "families":observed_families,"missing_tracks":[n for n in name_list if n not in present],
                           "duplicate_ids":[r["id"] for r in alternatives],"suppression":alternatives,
                           "support":float(np.clip(sum(family_votes)/max(1.,sum(1.25 if f<2 else 1. for f in families)),0,1)),
                           "quality":reliability, "reward":float(reward), "bilateral":len(present)>len(observed_families),
                           "lanes":sorted({lane for i in members for lane in observed_lanes[i]})}
    return sorted(seen.values(),key=lambda p:(p["center"],tuple(p["members"])))


def paths(nodes, prior, cfg, span, direction=1):
    """Keep a bounded beam per terminal observation and number of identity slots consumed."""
    beam = {}
    order = range(len(nodes)) if direction>0 else range(len(nodes)-1,-1,-1)
    spacing = prior["spacing"]
    for j in order:
        node = nodes[j]
        scores = {1:[(node["reward"],(j,),(0,))]}
        for i, endings in beam.items():
            delta = abs(node["center"]-nodes[i]["center"])
            if delta > cfg["max_gap_fraction"]*cfg["max_gap_steps"]*spacing or (
                    set(node["members"]) & set(nodes[i]["members"])):
                continue
            shared = set(node["tracks"]) & set(nodes[i]["tracks"])
            same_lanes = set(node.get("lanes",())) & set(nodes[i].get("lanes",()))
            for step, cost in gap_options(delta,spacing,cfg,bool(shared and same_lanes)):
                for size, entries in endings.items():
                    if size+step > span:
                        continue
                    new = scores.setdefault(size+step,[])
                    for score, trail, slots in entries:
                        new.append((score+node["reward"]-cost+.10*bool(shared),trail+(j,),slots+(size+step-1,)))
        beam[j] = {k:sorted(v,reverse=True)[:cfg["beam_per_position"]] for k,v in scores.items()}
    all_paths = [p for ending in beam.values() for values in ending.values() for p in values]
    all_paths.sort(reverse=True)
    ordered = []
    starts = set()
    for rank, (score, ids, slots) in enumerate(all_paths):
        start = ids[0] if direction>0 else ids[-1]
        if rank>=cfg["sequence_limit"] and (start,len(slots)) in starts:
            continue
        starts.add((start,len(slots)))
        if direction<0:
            ids, slots = ids[::-1], tuple(slots[-1]-s for s in slots[::-1])
        ordered.append((float(score),ids,slots))
    return ordered


def position_view(nodes, path):
    return [{**nodes[i],"slot":slot} for i,slot in zip(path[1],path[2],strict=True)] if path else []


def correction(anchor, bias, cfg):
    """Translate by the frozen S1 bias and summarize cross-fitted edge residuals."""
    if not anchor.get("valid") or bias.get("bias_mm") is None:
        return {**anchor, "source":"S1", "uncertainty_mm":None}
    residual = [abs(r["corrected_error_mm"]) for r in bias["leave_one_anatomy_out"]]
    width = max(4.,float(np.quantile(residual,cfg["anchor_residual_quantile"])))
    center = anchor["s"]-bias["bias_mm"]
    reported = anchor.get("anchor_xyz")
    return {**anchor,"source":"S1","s":center,"interval":[center-width,center+width],
            "uncertainty_mm":width,
            "anchor_xyz":[center,*reported[1:]] if reported is not None else None}


def absolute_paths(forward, backward, nodes, anchor, prior, cfg, limit, start, verify):
    hypotheses = []
    width = anchor.get("uncertainty_mm") or 5.
    scale = np.hypot(prior["gap_sd"],width/1.645)
    reverse = backward[:5]
    for relative, ids, slots in forward:
        if len(ids)<2 or (not anchor.get("valid") and start is None):
            continue
        repeated = {m for i in ids for m in nodes[i]["members"]}
        if sum(len(nodes[i]["members"]) for i in ids)!=len(repeated):
            continue
        discrepancy = 0.
        if verify and reverse:
            consistent = max(sum(a in rid and b in rid and rs[rid.index(b)]-rs[rid.index(a)]==sb-sa
                                 for a,b,sa,sb in zip(ids,ids[1:],slots,slots[1:]))
                             for _,rid,rs in reverse)
            discrepancy = .38*(len(ids)-1-consistent)
        for level in range(1, cfg["lumbar_levels"]+1):
            if limit and slots[-1]>=level:
                continue
            gap = nodes[ids[0]]["center"]-anchor["s"] if anchor.get("s") is not None else 0.
            error = (gap-prior["gap"]-(cfg["lumbar_levels"]-level)*prior["spacing"])/scale
            if start is not None:
                s, expected = start
                if not any(level-slot==expected and abs(nodes[i]["center"]-s)<=.35*prior["spacing"]
                           for i,slot in zip(ids,slots,strict=True)):
                    continue
            elif abs(error)>cfg["anchor_sigma_limit"]:
                continue
            cost = .5*error**2 if start is None else 0.
            score = relative-discrepancy-cost
            if score>.70:
                hypotheses.append({"first_level":level,"score":float(score),"positions":ids,"slots":slots,
                                   "anchor_cost":float(cost),"reverse_cost":float(discrepancy)})
    return sorted(hypotheses,key=lambda h:-h["score"])


def associations(rows, hypotheses, nodes, prior, cfg, propagate):
    mapping = []
    reasons = []
    for h in hypotheses:
        levels, rejected = {}, {}
        chosen = [nodes[i] for i in h["positions"]]
        values = [h["first_level"]-j for j in h["slots"]]
        for group, level in zip(chosen,values,strict=True):
            if 1 <= level <= cfg["lumbar_levels"]:
                levels.update({i:level for i in group["members"]})
            else:
                rejected.update({i:"outside_scope" for i in group["members"]})
        if propagate:
            centers = np.array([p["center"] for p in chosen])
            good = set(np.flatnonzero((np.array(values)>=1)&(np.array(values)<=cfg["lumbar_levels"])).tolist())
            for row in rows:
                cid = row["id"]
                if cid in levels or cid in rejected:
                    continue
                u = row["s_common"]
                order = np.argsort(abs(centers-u),kind="stable")
                q,r = order[:2]
                lo,hi = np.asarray(row["quantiles"])[[1,3],0]-prior["offset"][row["part"]]
                if ((lo<=centers)&(centers<=hi)).sum()>1:
                    rejected[cid] = "mixed_level"
                elif q not in good or (u<centers.min()-.6*prior["spacing"] or u>centers.max()+.6*prior["spacing"]):
                    rejected[cid] = "outside_scope"
                elif abs(centers[r]-u)-abs(centers[q]-u)<cfg["boundary_fraction"]*prior["spacing"]:
                    rejected[cid] = "ambiguous_boundary"
                elif row["reliability"]<.12 or row["point_count"]<4:
                    rejected[cid] = "insufficient_evidence"
                elif abs(centers[q]-u)>cfg["propagation_fraction"]*prior["spacing"]:
                    rejected[cid] = "rejected_propagation"
                else:
                    levels[cid] = values[q]
        mapping.append(levels)
        reasons.append(rejected)
    return mapping,reasons


def relative_paths(rows, prior, cfg, method, family, vote, constraint, independent, oracle_positions=None):
    dominant = None
    if method=="B1":
        dominant = max((sum(p["weight"] for p in chain["positions"]),name)
                       for name,chain in independent.items() if TRACK_FAMILY[name] in family)[1]
    nodes = oracle_positions if oracle_positions is not None else candidates(rows,independent,prior,cfg,family,vote,dominant)
    limit = method!="B1" and constraint
    span = cfg["lumbar_levels"] if limit else cfg["unbounded_observed_span"]
    forward, backward = [paths(nodes,prior,cfg,span,d) for d in (1,-1)]
    return nodes,forward,backward


def solve(rows, anchor, prior, cfg, method, *, family=(0,1,2), vote="weighted", constraint=True,
          margin=None, best_estimate=False, start=None, oracle_positions=None, independent=None, cached=None,
          rank_paths=absolute_paths, associate=associations):
    """Return one level layer and retain different absolute assignments as hypotheses."""
    margin = cfg["default_margin"] if margin is None else margin
    independent = independent if independent is not None else tracks(rows,prior,cfg)
    nodes,forward,backward = cached if cached is not None else relative_paths(
        rows,prior,cfg,method,family,vote,constraint,independent,oracle_positions)
    limit = method!="B1" and constraint
    hypotheses = rank_paths(forward,backward,nodes,anchor,prior,cfg,limit,start,method in ("B3","B4"))
    plausible = [h for h in hypotheses if hypotheses[0]["score"]-h["score"]<=margin]
    top = hypotheses[0] if hypotheses else None
    relative_path = (top["score"],top["positions"],top["slots"]) if top else forward[0] if forward else None
    positions = position_view(nodes,relative_path)
    mapping, reasons = associate(rows,plausible,nodes,prior,cfg,method=="B4")
    main = {cid: p["slot"] for p in positions for cid in p["members"]}
    duplicates = [r for p in positions for r in p["suppression"]]
    lookup = {r["id"]:r["kept"] for r in duplicates}
    result = []
    for row in rows:
        cid = row["id"]
        votes = [m.get(cid) for m in mapping]
        level = votes[0] if votes else None
        supported = level is not None and all(v == level for v in votes)
        options = sorted({x for x in votes if x is not None})
        rel = main.get(cid,main.get(lookup.get(cid)))
        if rel is None and level is not None:
            rel = top["first_level"]-level
        if supported:
            code = "propagated" if cid not in main else "consensus"
        elif not hypotheses:
            code = "no_absolute_start" if positions else "insufficient_evidence"
        elif level is not None or options:
            global_shift = len({h["first_level"]+h["slots"][0] for h in plausible})>1 and len(options)>1
            code = "competing_shift" if global_shift else "ambiguous_boundary"
        else:
            code = reasons[0].get(cid,"rejected_propagation" if method=="B4" else "rejected_sequence")
        group = next((p for p in positions if p["slot"]==rel),None)
        emitted = level if supported or best_estimate else None
        confidence = (sum(v==level for v in votes) / len(votes) * row["reliability"]
                      if votes and level is not None else 0.)
        result.append({"id":cid,"part":row["part"],"side":row["side"],
                       "level":emitted,"relative":rel+1 if rel is not None else None,
                       "families":group["families"] if group else [],"duplicate":cid in lookup,
                       "outlier":rel is None,"evidence":float(confidence),"alternative_levels":options,
                       "reason":code.replace("_"," "),"reason_code":code,
                       "confidence":float(confidence),"track":row["track"],
                       "uncertain":not supported,"outside_scope":code=="outside_scope",
                       "propagated":emitted is not None and cid not in main})
    for p in positions:
        values = {r["level"] for r in result if r["id"] in p["members"] and r["level"] is not None}
        p["level"] = next(iter(values)) if len(values)==1 else None
    latent = [{"slot":i,"level":top["first_level"]-i if top and len({h["first_level"] for h in plausible})==1 else None,
               "members":[],"latent":True}
              for i in range(positions[-1]["slot"] if positions else 0)
              if i not in {p["slot"] for p in positions}]
    rendered = [{**h,"labels":m, "observed_levels":[h["first_level"]-s for s in h["slots"]]}
                for h,m in zip(plausible[:10],mapping[:10],strict=True)]
    aliases = {f:{"positions":sorted([p for t,c in independent.items() if TRACK_FAMILY[t]==k
                                     for p in c["positions"]],key=lambda p:p["center"])}
               for k,f in enumerate(FAMILIES)}
    observed_first = {r["level"] for r in result if r["relative"]==1 and r["level"] is not None}
    families_supported = [sum(part in p["families"] for p in positions) for part in range(3)]
    return {"anchor":anchor,"anchor_candidates":[anchor], "chains":aliases, "tracks":independent,
            "primary":int(np.argmax(families_supported)) if positions else None,
            "cross_chain_pairs":[p["members"] for p in positions if 0 in p["families"] and 1 in p["families"]],
            "positions":positions, "forward":position_view(nodes,forward[0] if forward else None),
            "backward":position_view(nodes,backward[0] if backward else None),
            "hypotheses":rendered, "latent_positions":latent, "duplicates":duplicates,
            "first_level":next(iter(observed_first)) if len(observed_first)==1 else None,
            "clusters":result,"reason":"anchored local sequence" if top else "no supported absolute start",
            "plausible_count":len(plausible)}
