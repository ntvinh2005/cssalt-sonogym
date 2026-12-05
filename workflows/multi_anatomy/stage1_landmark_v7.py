"""Identify measured anatomical surfaces from ordered sacrum-relative observations."""

from collections import defaultdict

import numpy as np
from scipy.spatial import cKDTree

from .stage1_landmark_v5_evaluate import clusters

CLASSES = ("TP", "SAP", "SP", "Sacrum", "Other")
SEQUENCES = ("TP_R", "TP_L", "SAP_R", "SAP_L", "SP")
SIDES = ("L", "R", "M")


def identity(part, level, side):
    if part == 3:
        return "SACRUM"
    if part < 0 and not level:
        return "UNKNOWN"
    name = CLASSES[part] if 0 <= part < 3 else "PART_UNKNOWN"
    lead = f"L{level}" if level else "LEVEL_UNKNOWN"
    return f"{lead}_{name}" if part == 2 else f"{lead}_{name}_{SIDES[side] if side >= 0 else 'SIDE_UNKNOWN'}"


def sacrum(xyz, probability, cfg):
    idx = np.flatnonzero((probability[:, 3] >= cfg["sacrum_minimum_probability"]) &
                         (probability.argmax(1) == 3))
    regions = clusters(xyz, idx, cfg["region_radius_mm"], cfg["sacrum_minimum_vertices"])
    # Rank by measured longitudinal extent and support.
    best = max(regions, key=lambda q: np.ptp(xyz[q, 0]) * np.sqrt(len(q)), default=np.empty(0, int))
    if not len(best):
        return {"vertices": best, "valid": False, "reason": "no supported sacral component"}
    x = xyz[best]
    edge = float(np.quantile(x[:, 0], cfg["sacrum_edge_quantile"]))
    band = x[:, 0] >= edge - cfg["sacrum_edge_band_mm"]
    span = np.ptp(x, axis=0)
    valid = bool(span[0] >= cfg["sacrum_minimum_longitudinal_mm"] and
                 span[1] >= cfg["sacrum_minimum_lateral_mm"] and
                 band.sum() >= cfg["sacrum_minimum_edge_vertices"])
    return {"vertices": best, "valid": valid,
            "reason": "measured cranial sacral edge" if valid else "insufficient extent or cranial-edge support",
            "s": edge, "lateral": float(np.median(x[band, 1])),
            "span_mm": span.tolist(), "edge_vertices": int(band.sum()),
            "confidence": float(probability[best, 3].mean()),
            "anchor_xyz": [edge, *np.median(x[band, 1:], axis=0).tolist()]}


def region(xyz, probability, part, idx, parent):
    coords = xyz[idx]
    bounds = np.quantile(coords, [.1, .9], axis=0)
    pos = np.median(coords, axis=0)
    return {"vertices": idx, "part": int(part), "parent": int(parent),
            "position": pos, "lower": bounds[0], "upper": bounds[1],
            "xyz_bounds": [coords.min(0).tolist(), coords.max(0).tolist()],
            "confidence": float(probability[idx, part].mean()),
            "probability": probability[idx].mean(0).tolist()}


def extract(xyz, probability, cfg):
    top = probability.argmax(1)
    good = probability.max(1) >= cfg["semantic_minimum"]
    out = []
    for k in range(probability.shape[1]):
        for idx in clusters(xyz, np.flatnonzero(good & (top == k)), cfg["region_radius_mm"],
                            cfg["region_minimum_vertices"]):
            out.append(region(xyz, probability, k, idx, len(out)))
    return out


def midline(regions, anchor, cfg):
    if not anchor["valid"]:
        return None
    x, y = anchor["s"], anchor["lateral"]
    # Each 12 mm band contributes one SP estimate, so fragments carry limited weight.
    votes = defaultdict(list)
    for q in regions:
        u, lat, _ = q["position"]
        if q["part"] == 2 and abs(lat - y) <= cfg["midline_sp_window_mm"] and q["confidence"] >= .72:
            votes[int(np.floor((u-x)/12))].append((u, lat))
    centres = np.array([(x,y)] + [tuple(np.median(a,axis=0)) for a in votes.values()])
    u, v = np.triu_indices(len(centres), 1)
    distances = centres[v,0]-centres[u,0]
    far = np.abs(distances)>=12
    slope = float(np.clip(np.median((centres[v[far],1]-centres[u[far],1])/distances[far]), -.22, .22)) if far.any() else 0.
    intercept = float(np.median(centres[:,1]-slope*(centres[:,0]-x)))
    error = float(np.median(np.abs(centres[:,1]-intercept-slope*(centres[:,0]-x))))
    return {"s": x, "y": intercept, "slope": slope, "mad_mm": error,
            "supports": centres.tolist()}


def geometric_side(q, line, cfg):
    if line is None or q["part"] == 3:
        return -1, 0., None
    s,y,_ = q["position"]
    signed = float(y-line["y"]-(s-line["s"])*line["slope"])
    nearest = min(abs(s-x) for x,_ in line["supports"])
    clearance = cfg["side_minimum_clearance_mm"] + 1.5*line["mad_mm"] + .08*nearest
    if q["part"] == 2:
        return (2, float(1-abs(signed)/(2*clearance)), signed) if abs(signed)<=clearance else (-1,0.,signed)
    left = q["upper"][1]-y+signed
    right = q["lower"][1]-y+signed
    side = 0 if left < -clearance else 1 if right > clearance else -1
    confidence = float(np.clip((abs(signed)-clearance)/max(2*clearance,1),0,1)) if side>=0 else 0.
    return side, confidence, signed


def key_for(part, side):
    if part == 2:
        return "SP"
    if part in (0, 1) and side in (0, 1):
        return f"{CLASSES[part]}_{SIDES[side]}"
    return None


def consolidate(xyz, regions, ids, cfg):
    result = []
    for i in sorted(ids, key=lambda j: regions[j]["position"][0]):
        q = regions[i]
        if result:
            group = result[-1]
            compatible = all(
                abs(q["position"][0]-regions[j]["position"][0]) <= cfg["fragment_longitudinal_mm"] and
                abs(q["position"][1]-regions[j]["position"][1]) <= cfg["fragment_lateral_mm"] for j in group)
            if compatible and any(
                cKDTree(xyz[regions[j]["vertices"]]).query(xyz[q["vertices"]], k=1)[0].min()
                <= cfg["fragment_surface_gap_mm"] for j in group):
                group.append(i)
                continue
        result.append([i])
    return result


def align(position, quality, centres, tolerance):
    """Maximum-evidence monotone matching with free skips on either side."""
    n, m = len(position), len(centres)
    dist = np.abs(np.subtract.outer(position, centres))
    weight = quality[:,None] * np.maximum(0., 1.-(dist/tolerance)**2)
    score = np.zeros((n+1, m+1))
    op = np.zeros_like(score,dtype=np.int8)
    for i in range(1,n+1):
        for j in range(1,m+1):
            choices = (score[i-1,j], score[i,j-1], score[i-1,j-1]+weight[i-1,j-1])
            choice = int(np.argmax(choices))
            score[i,j], op[i,j] = choices[choice], choice
    mapping = {}
    i,j = n,m
    while i>0 and j>0:
        k = op[i,j]
        if k == 2:
            mapping[i-1] = j-1
        i -= k!=1
        j -= k!=0
    return mapping, weight, float(score[n,m])


def count(xyz, regions, anchor, prior, cfg, arm, side_override=None, fragment_override=None, width_mode="historical"):
    line = midline(regions,anchor,cfg)
    sides = [geometric_side(q,line,cfg) for q in regions] if side_override is None else side_override
    shift = prior["offsets"] if arm in ("C3","C4") else {}
    delta = np.array([shift.get(str(q["part"]),0.) for q in regions])
    edge = anchor.get("s",0.)
    positions = np.array([q["position"][0]-edge for q in regions])-delta
    predictor = prior.get("step_mm",[])
    centres = np.asarray(predictor, dtype=float)
    sequences = {}
    for name in SEQUENCES:
        ids=[i for i,(q,side) in enumerate(zip(regions,sides)) if key_for(q["part"],side[0])==name]
        groups=consolidate(xyz,regions,ids,cfg)
        if fragment_override is not None:
            groups=fragment_override(groups,ids)
        ev=[]
        for members in groups:
            w=np.array([regions[i]["confidence"] for i in members])
            i=members[int(np.argmax(w))]
            width=regions[i]["upper"][0]-regions[i]["lower"][0]
            support=min(1.,np.sqrt(len(regions[i]["vertices"])/18.))
            tolerance=cfg["alignment_tolerance_mm"]
            if arm in ("C3","C4"):
                tolerance=float(np.hypot(tolerance, min(7.,prior["spread"].get(str(regions[i]["part"]),0.))))
            ev.append((float(np.median(positions[members])), float(w.max()*support), tolerance, float(width)))
        evidence=np.asarray(ev).reshape(-1,4)
        sequences[name]={"groups":groups,"evidence":evidence}
    if len(centres)==0:
        anchor={**anchor,"valid":False,"reason":"insufficient fitting anchor evidence"}
        centres=np.arange(5)*28.+18.
    def align_sequence(sequence, targets):
        a=sequence["evidence"]
        pos,q,tol,width=a.T
        if width_mode == "historical":
            q = q*(width<=26)
        elif width_mode == "soft":
            q = q/np.sqrt(1+(width/26.)**2)
        return align(pos,q,targets,tol[:,None])

    initial = {n:align_sequence(seq,centres) for n,seq in sequences.items()}
    rankings = {name: value[2] + .16*len(value[0]) - .08*(len(sequences[name]["groups"])-len(value[0]))
                for name,value in initial.items()}
    if arm == "C0":
        primary = None
    else:
        pool = ("TP_R","TP_L") if arm == "C1" else SEQUENCES
        primary = max(pool,key=rankings.get)
        if not initial[primary][0]:
            primary = None
    refinements=[]
    if primary:
        seed=centres.copy()
        cap=cfg["primary_refinement_limit_mm"]
        for i,k in initial[primary][0].items():
            observed=sequences[primary]["evidence"][i,0]
            centres[k]+=np.clip(.55*(observed-centres[k]),-cap,cap)
        agreement={n:align_sequence(seq,centres) for n,seq in sequences.items()}
        for k in range(len(centres)):
            votes=[(n,float(sequences[n]["evidence"][i,0]))
                   for n,(mapping,w,_) in agreement.items() for i,j in mapping.items()
                   if j==k and w[i,k]>=.38]
            if len(votes)>=2:
                consensus=float(np.median([x for _,x in votes]))
                proposed=seed[k]+float(np.clip(.65*(consensus-seed[k]),-cap,cap))
                lo=centres[k-1]+9 if k else -np.inf
                hi=centres[k+1]-9 if k+1<len(centres) else np.inf
                if lo<proposed<hi:
                    refinements.append({"level":5-k,"initial_mm":float(centres[k]),
                                        "aligned_mm":proposed,"support":votes})
                    centres[k]=proposed
        if arm!="C1":
            strength={n:align_sequence(seq,centres)[2] for n,seq in sequences.items()}
            challenger=max(SEQUENCES,key=strength.get)
            if strength[challenger]>strength[primary]+.15:
                primary=challenger
    final={n:align_sequence(seq,centres) for n,seq in sequences.items()}
    # Reject unsupported starting numbers and weak alternatives before propagating levels.
    l5_support = []
    assignments={}
    for name,(mapping,weights,_) in final.items():
        for i,k in mapping.items():
            weight=float(weights[i,k])
            alternative=float(np.max(np.delete(weights[i],k),initial=0.))
            if weight-alternative < cfg["alternative_margin"]:
                continue
            if k==0:
                l5_support.append((name,weight))
            assignments.update({g:(k,weight-alternative,name) for g in sequences[name]["groups"][i]})
    starting = (anchor["valid"] and (sum(w>=.38 for _,w in l5_support)>=2 or
                                   any(w>=cfg["minimum_anchor_evidence"] for _,w in l5_support)))
    if arm == "C0":
        usable = {n for n,w in l5_support if anchor["valid"] and w>=cfg["minimum_anchor_evidence"]}
    else:
        usable = set(SEQUENCES) if starting else set()
    supported = {k for k,_,n in assignments.values() if n in usable}
    for i,(q,sd) in enumerate(zip(regions,sides)):
        part=q["part"]
        side,side_conf,signed=sd
        item=assignments.get(i)
        distances=np.abs(centres-positions[i])+np.where(np.isin(np.arange(5),list(supported)),0.,1e3)
        k=int(np.argmin(distances))
        fallback=(arm!="C0" and starting and part!=3 and (part==4 or key_for(part,side) is None) and
                  distances[k]<=8 and np.sort(distances)[1]-distances[k]>=5 and
                  q["upper"][0]-q["lower"][0]<=18)
        if item is not None and item[2] in usable:
            k,confidence,sequence=item
            status="ordered sequence match"
        elif fallback:
            confidence=float(1-distances[k]/8)*.70
            sequence=None
            status="consistent with an independently supported level"
        else:
            confidence=0.
            sequence=None
            status="sacral semantic region" if part==3 else "unresolved sequence or sacral transition"
        level=5-k if confidence>0 else 0
        alternatives=np.argsort(np.abs(centres-positions[i]))[:2]
        alternate=[identity(part,5-int(j),side) for j in alternatives if 5-int(j)!=level]
        q.update(side=int(side),side_confidence=side_conf,signed_mm=signed,level=level,
                 level_confidence=confidence,sequence=sequence,status=status,
                 identity=identity(part,level,side),alternatives=alternate if part!=3 else [],
                 sacrum_relative_mm=float(positions[i]),sequence_fragment=[])
    traces={}
    for name,seq in sequences.items():
        mapping,_,_=final[name]
        rows=[]
        for j,g in enumerate(seq["groups"]):
            for i in g:
                regions[i]["sequence_fragment"]=g
            rows.append({"regions":g,"position_mm":float(seq["evidence"][j,0]),
                         "candidate_level":int(5-mapping[j]) if j in mapping else 0,
                         "accepted_level":int(regions[g[0]]["level"])})
        traces[name]={"score":float(rankings[name]),"observations":rows,
                      "missing_at_supported_levels":[5-int(k) for k in sorted(supported)
                                                     if 5-k not in {r["accepted_level"] for r in rows}]}
    return {"regions":regions,"anchor":anchor,"midline":line,"primary":primary,
            "sequences":traces,"cross_sequence_refinements":refinements,"transition_supported":bool(starting),"L5_support":l5_support,
            "supported_levels":[5-int(k) for k in sorted(supported)],
            "prior_positions_mm":centres.tolist()}
