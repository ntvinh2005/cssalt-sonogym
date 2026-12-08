"""Number frozen anatomical instances using measured geometry and sacral support."""

from pathlib import Path

import numpy as np

from run_stage1_confirmation import read_json
from .stage1_landmark_v7 import sacrum
from .stage1_landmark_v71 import robust_anchor

PROTOCOL = Path("experiments/multi_anatomy/stage1_model_b_v13/protocol.json")
V7 = Path("experiments/multi_anatomy/stage1_model_b_v7/protocol.json")
V71 = Path("experiments/multi_anatomy/stage1_model_b_v7_1/protocol.json")
PARTS = ("TP", "SAP", "SP")


def positions(xyz, cfg):
    return xyz * np.asarray(cfg["coordinate_sign"])


def sacral_support(x, probability, cfg, *, naive=False, omit=None):
    v7, v71 = read_json(V7), read_json(V71)
    p = probability.copy()
    if omit is not None:
        p[omit] = 0
    if naive:
        a = sacrum(x, p, v7)
        return {**a, "interval": [a["s"], a["s"]] if a["valid"] else None}
    anchors = [robust_anchor(x, p, v71, {**v7, "sacrum_minimum_probability": t})
               for t in cfg["anchor_probabilities"]]
    good = [a for a in anchors if a["valid"]]
    if not good:
        return {**anchors[1], "interval": None}
    ordered = sorted(good, key=lambda a: a["s"])
    a = anchors[1] if anchors[1]["valid"] else ordered[len(ordered)//2]
    interval = [ordered[0]["s"], ordered[-1]["s"]]
    valid = (len(good) >= cfg["anchor_minimum_stable_profiles"]
             and np.ptp(interval) <= cfg["anchor_maximum_interval_mm"])
    return {**a, "valid": bool(valid), "interval": interval,
            "reason": a["reason"] if valid else "inconsistent sacral support profiles",
            "profiles_agreeing": len(good)}


def sacral_regions(x, probability, visits, cfg):
    """Group repeated observations of a measured support region across thresholds."""
    v7, v71 = read_json(V7), read_json(V71)
    groups = []
    tolerance = cfg["anchor_maximum_interval_mm"]
    for threshold in cfg["anchor_probabilities"]:
        settings = {**v7, "sacrum_minimum_probability": threshold}
        for region in robust_anchor(x, probability, v71, settings, regions=True):
            region["threshold"] = threshold
            region["lanes"] = [] if visits is None else np.unique(
                visits["lane"][np.isin(visits["map"], region["vertices"])]).tolist()
            def agrees(group):
                return all(abs(other["s"] - region["s"]) <= tolerance and
                           np.intersect1d(other["vertices"], region["vertices"]).size
                           for other in group)
            match = next((group for group in groups if agrees(group)), None)
            if match is None:
                groups.append([region])
            elif all(other["threshold"] != threshold for other in match):
                match.append(region)
    output = []
    for group in groups:
        representative = min(group, key=lambda r: abs(r["threshold"] - .75))
        interval = [min(r["s"] for r in group), max(r["s"] for r in group)]
        output.append({**representative, "interval": interval, "profiles_agreeing": len(group),
                       "thresholds": [r["threshold"] for r in group],
                       "valid": len(group) >= cfg["anchor_minimum_stable_profiles"]})
    return sorted(output, key=lambda r: (-r["profiles_agreeing"], -len(r["lanes"]), -len(r["vertices"]), r["s"]))


def descriptors(x, semantic, probability, membership, visits, anchor, cfg):
    result = []
    across = anchor.get("lateral")
    if across is None:
        transverse = x[np.isin(semantic, (0, 1)), 1]
        across = float(np.median(transverse)) if len(transverse) else 0.
    for key in np.unique(membership[membership >= 0]):
        at = np.flatnonzero(membership == key)
        label = np.unique(semantic[at])
        if len(label) != 1 or label[0] not in (0, 1, 2):
            raise ValueError(f"Frozen cluster {key} lacks a unique target part")
        part = int(label[0])
        q = np.quantile(x[at], [.05, .25, .5, .75, .95], axis=0)
        confidence = np.quantile(probability[at, part], [.1, .5, .9])
        direction = float(q[2, 1] - across)
        side = ("R" if direction > 0 else "L") if (
            part < 2 and abs(direction) >= cfg["minimum_side_offset_mm"]
            and (q[1, 1] > across or q[3, 1] < across) and anchor["valid"]) else None
        lane = frame = []
        if visits is not None:
            recorded = np.isin(visits["map"], at)
            lane = np.unique(visits["lane"][recorded]).tolist()
            frame = np.unique(visits["frame"][recorded]).tolist()
        box = q[-1] - q[0]
        density = len(at) / np.prod(np.maximum(2, box))
        reliability = float(np.minimum(1.25, np.sqrt(len(at)/65)) * confidence[1])
        result.append({"id": int(key), "part": part, "vertices": at, "median": q[2],
                       "quantiles": q, "extent": np.ptp(x[at], axis=0), "confidence": confidence,
                       "side": side, "chain_side": "R" if direction > 0 else "L",
                       "side_offset_mm": direction, "lanes": lane, "frames": frame,
                       "point_count": len(at), "density_points_mm3": float(density),
                       "cohesion_mm": float(np.median(np.linalg.norm(x[at]-q[2], axis=1))),
                       "weight": reliability})
    return result


def align(a, b, tolerance):
    """Match ordered positions one-to-one, allowing either chain to omit positions."""
    n, m = len(a), len(b)
    scores = np.zeros((n+1, m+1))
    moves = np.zeros((n+1, m+1), np.int8)
    for i in range(1, n+1):
        for j in range(1, m+1):
            dist = abs(a[i-1]-b[j-1])
            options = [scores[i-1, j], scores[i, j-1],
                       scores[i-1, j-1]+2-dist/tolerance if dist <= tolerance else -np.inf]
            step = int(np.argmax(options))
            scores[i, j], moves[i, j] = options[step], step
    matched = []
    while n and m:
        step = moves[n, m]
        if step == 2:
            matched.append((n-1, m-1))
        n -= step != 1
        m -= step != 0
    return matched[::-1]


def independent_chain(rows, part, prior, cfg):
    """Fit one family on a relative lattice before allowing cross-family evidence."""
    spacing = prior["spacing"]
    offset = np.asarray(prior["offset"])[part]
    typed = [r for r in rows if r["part"] == part and r["point_count"] >= cfg["minimum_candidate_points"]
             and r["quantiles"][4, 0]-r["quantiles"][0, 0] <= cfg["maximum_primary_extent_fraction"]*spacing]
    typed.sort(key=lambda r: (*r["median"], -r["point_count"]))
    if not typed:
        return {"positions": [], "spacing": spacing, "score": 0., "part": part, "duplicates": []}
    u = np.array([r["median"][0]-offset for r in typed])
    w = np.array([r["weight"] for r in typed])
    hand = np.array([r["chain_side"] for r in typed])
    best = None
    for scale in cfg["spacing_scale"]:
        step = scale*spacing
        positions = np.arange(5)*step
        for start in np.unique((u[:,None]-positions).ravel()):
            err = np.abs(u[:,None]-start-positions)
            codes = err.argmin(1)
            d = err[np.arange(len(u)), codes]/step
            supported = []
            duplicates = []
            score = -.2*abs(scale-1)
            for k in range(5):
                ix = np.flatnonzero((codes == k) & (d <= cfg["lattice_tolerance_fraction"]))
                if len(ix) == 0:
                    continue
                value = w[ix] - 2.5*d[ix]**2
                selected = [ix[value.argmax()]]
                if part < 2:
                    other = np.flatnonzero((hand[ix] != hand[selected[0]]) & (np.abs(u[ix]-u[selected[0]]) <= .34*step))
                    if len(other):
                        selected.append(ix[other[value[other].argmax()]])
                old = set(ix)-set(selected)
                score += .55 + np.mean(w[selected]-2.5*d[selected]**2) + .36*(len(selected)-1)
                score -= .08*sum(w[list(old)])
                supported.append({"slot": k, "center": float(np.average(u[selected], weights=w[selected])),
                                  "families": [part], "members": [typed[i]["id"] for i in selected],
                                  "bilateral": len(selected)==2, "quality": float(max(w[selected]))})
                duplicates.extend(typed[i]["id"] for i in sorted(old))
            if supported and (best is None or score > best[0]+1e-10):
                best=(score, step, supported, duplicates)
    value, step, supported, duplicates = best
    first = supported[0]["slot"]
    for q in supported:
        q["slot"] -= first
    return {"positions": supported, "spacing": step, "score": float(value), "part": part,
            "duplicates": duplicates}


def fuse_chains(t, a, sp, anchor, prior, cfg, rule):
    if rule in ("C0","C1","C2"):
        primary = t if rule != "C2" else a
        if rule == "C0" and not t["positions"]:
            primary = a
        return [p.copy() for p in primary["positions"]], primary["part"], []
    left, right = t["positions"], a["positions"]
    tolerance = prior["spacing"]*cfg["matching_tolerance_fraction"]
    matches = align([p["center"] for p in left], [p["center"] for p in right], tolerance)
    chains = (t, a)

    def reliability(c):
        slot0 = c["positions"][0]["center"]-anchor.get("s", 0) if c["positions"] and anchor["valid"] else None
        penalty = 0. if slot0 is None else min(abs(slot0-prior["gap"]-i*prior["spacing"]) for i in range(5))/max(5., prior["gap_sd"])
        return c["score"]-.35*min(3., penalty) + .25*len(matches) - .05*len(c["duplicates"])

    k = int(reliability(a)>reliability(t))
    first, second = chains[k], chains[1-k]
    result = [q.copy() for q in first["positions"]]
    aligned = [(i,j) if k==0 else (j,i) for i,j in matches]
    shifts = []
    for i,j in aligned:
        to, src = result[i], second["positions"][j]
        shifts.append(to["slot"]-src["slot"])
        to.update(center=(to["center"]+src["center"])/2., families=[0,1],
                  members=to["members"]+src["members"], quality=max(to["quality"],src["quality"]))
    used = {j for _,j in aligned}
    consistent_alignment = shifts and len(set(shifts)) == 1
    if consistent_alignment:
        fitted_origin = np.median([p["center"]-p["slot"]*first["spacing"] for p in result])
        for j, src in enumerate(second["positions"]):
            slot = src["slot"]+shifts[0]
            if (j not in used and src["quality"] >= .55 and
                abs(src["center"]-fitted_origin-slot*first["spacing"]) < tolerance and
                slot not in {q["slot"] for q in result} and
                max(slot, *(q["slot"] for q in result))-min(slot, *(q["slot"] for q in result)) < 5):
                result.append({**src,"slot":slot})
    result.sort(key=lambda q:q["slot"])
    if result:
        root = result[0]["slot"]
        for p in result:
            p["slot"] -= root
    if rule == "C4" and len(sp["positions"]) >= 2 and len(result) >= 2:
        join = align([q["center"] for q in result], [q["center"] for q in sp["positions"]], tolerance*.85)
        if len(join) >= 2:
            for i,j in join:
                main, supporting = result[i], sp["positions"][j]
                if supporting["quality"] >= .55:
                    main.update(center=.82*main["center"]+.18*supporting["center"],
                                families=main["families"]+[2], members=main["members"]+supporting["members"])
            shifts_sp = {result[i]["slot"]-sp["positions"][j]["slot"] for i,j in join}
            if len(shifts_sp) == 1:
                for j,src in enumerate(sp["positions"]):
                    slot = src["slot"]+next(iter(shifts_sp))
                    if (result[0]["slot"] < slot < result[-1]["slot"]
                        and slot not in {q["slot"] for q in result} and src["quality"] >= .68):
                        root = np.median([q["center"]-q["slot"]*first["spacing"] for q in result])
                        if abs(src["center"]-(root+slot*first["spacing"])) < tolerance*.65:
                            result.append({**src,"slot":slot})
                result.sort(key=lambda q:q["slot"])
    return result, first["part"], matches


def numbering(positions_, anchor, prior, rule, margin, oracle_start=None):
    if not positions_ or (not anchor["valid"] and oracle_start is None):
        return [], None, "insufficient sacral support" if positions_ else "no supported chain"
    if rule == "C0":
        return [{"first_level": 5, "cost": 0.}], 5, "nearest ordered position"
    gap = positions_[0]["center"]-anchor.get("s", positions_[0]["center"]-prior["gap"])
    interval = (np.ptp(anchor["interval"])/2 if anchor.get("interval") else 0)
    sd = np.hypot(prior["gap_sd"], interval)
    hypotheses = [{"first_level": 5-j,"cost": float(.5*((gap-prior["gap"]-j*prior["spacing"])/sd)**2)}
                  for j in range(5-positions_[-1]["slot"])]
    hypotheses.sort(key=lambda h:h["cost"])
    if oracle_start is not None:
        return hypotheses, oracle_start, "offline observed starting level"
    if hypotheses[0]["cost"] > 4.5:
        return hypotheses, None, "first position inconsistent with sacral spacing"
    if len(hypotheses)>1 and hypotheses[1]["cost"]-hypotheses[0]["cost"] < margin:
        return hypotheses, None, "competing starting levels"
    return hypotheses, hypotheses[0]["first_level"], "supported sacral offset"


def label(rows, anchor, prior, cfg, rule, margin, *, oracle_start=None):
    t, a, sp = [independent_chain(rows, p, prior, cfg) for p in range(3)]
    pos, primary, matches = fuse_chains(t,a,sp,anchor,prior,cfg,rule)
    if rule == "C0":
        pos = []
        candidates = sorted((r for r in rows if r["part"] == primary and r["point_count"] >= cfg["minimum_candidate_points"]),
                            key=lambda r: (*r["median"], -r["point_count"]))
        for row in candidates:
            u = row["median"][0]-prior["offset"][primary]
            if not anchor["valid"] or u < anchor["s"]:
                continue
            if pos and u-pos[-1]["center"] < 5 and row["chain_side"] != pos[-1]["hand"]:
                old = pos[-1]
                old.update(center=(old["center"]+u)/2, members=old["members"]+[row["id"]], bilateral=True)
            elif len(pos) < 5:
                pos.append({"slot":len(pos), "center":float(u), "families":[primary], "members":[row["id"]],
                            "bilateral":False, "quality":row["weight"], "hand":row["chain_side"]})
    hypotheses, first, reason = numbering(pos,anchor,prior,rule,margin,oracle_start)
    supports = {key:i for i,g in enumerate(pos) for key in g["members"]}
    centers = np.array([p["center"] for p in pos])
    labels = []
    for row in rows:
        key, part = row["id"], row["part"]
        u = row["median"][0]-prior["offset"][part]
        best = supports.get(key)
        d = abs(centers-u)
        if best is None and len(d):
            nearest = int(d.argmin())
            tol = cfg["association_tolerance_fraction"]*prior["spacing"]
            span = row["quantiles"][4,0]-row["quantiles"][0,0]
            mixed = span>prior["spacing"] and (d<=.7*prior["spacing"]).sum()>1
            if d[nearest]<=tol and row["point_count"]>=cfg["minimum_candidate_points"] and not mixed:
                best = nearest
        group = pos[best] if best is not None else None
        level = first-group["slot"] if group is not None and first is not None else None
        duplicate = bool(group and key not in supports and any(
            r["id"] in group["members"] and r["part"]==part
            and (part==2 or r["chain_side"]==row["chain_side"]) for r in rows))
        labels.append({"id":key,"part":part,"side":row["side"],"level":level,
                       "relative":group["slot"]+1 if group else None,
                       "families":group["families"] if group else [],"duplicate":duplicate,
                       "outlier":group is None,
                       "evidence":float(max(0.,1-d[best]/prior["spacing"])*row["weight"]) if group else 0.,
                       "alternative_levels":[h["first_level"]-group["slot"] for h in hypotheses] if group else [],
                       "reason":("insufficient or mixed association" if not group else reason)})
    return {"anchor":anchor,"chains":{"TP":t,"SAP":a,"SP":sp},"primary":primary,
            "cross_chain_pairs":matches,"positions":pos,"hypotheses":hypotheses,
            "first_level":first,"clusters":labels,"reason":reason}
