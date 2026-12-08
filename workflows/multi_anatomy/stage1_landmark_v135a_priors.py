"""Mix robust statistics from geometry-only variants with their real parent fit."""

from collections import defaultdict

import numpy as np

from .stage1_landmark_v132_rules import descriptors
from .stage1_landmark_v133_priors import pair_features, score_vectors
from .stage1_landmark_v134b_priors import overview, per_arm


def mixed_profile(real, synthetic, weight):
    return {**real, **{k: ((1-weight)*np.asarray(real[k])+weight*np.asarray(synthetic[k])).tolist()
                       for k in ("center","scale","shape_median")}}


def blend(real, synthetic, weight):
    out = {**real}
    numeric = ("spacing", "gap", "gap_sd", "spacing_scale", "offset")
    out["prior"] = {**real["prior"], **{k: ((1-weight)*np.asarray(real["prior"][k])
                                           +weight*np.asarray(synthetic["prior"][k])).tolist() for k in numeric}}
    out["prior"]["track_spacing"] = {}
    for key,r in real["prior"]["track_spacing"].items():
        s = synthetic["prior"]["track_spacing"][key]
        out["prior"]["track_spacing"][key] = {**r, **{k:(1-weight)*r[k]+weight*s[k]
                                                       for k in ("median_mm", "scale_mm")}}
    new = synthetic["pairs"]
    out["pairs"] = {"global": {g:mixed_profile(v,new["global"][g],weight) if g in new["global"] else v
                              for g,v in real["pairs"]["global"].items()}}
    for mode in ("relations","pool"):
        out["pairs"][mode] = {group: {kind:mixed_profile(v,new[mode][group][kind],weight)
                                    if kind in new[mode].get(group,{}) else v for kind,v in r.items()}
                              for group,r in real["pairs"][mode].items()}
    out["start"] = {}
    for group,r in real["start"].items():
        out["start"][group] = {}
        for name,row in r.items():
            alt = synthetic["start"].get(group,{}).get(name,{})
            out["start"][group][name] = {**row, **{k:(1-weight)*row[k]+weight*alt[k]
                       for k in ("median_mm","scale_mm") if k in row and k in alt}}
    return out


def fit_augmented(real, variants, arm, old, weight):
    # Equalize the number of geometry draws per represented parent before estimating distributions.
    grouped = defaultdict(list)
    for actor, ref, meta in variants:
        if meta["kind"] == "geometry" and meta["plausible_anatomy"]:
            grouped[meta["parent"]].append((actor,ref))
    n = min(map(len,grouped.values()), default=0)
    samples = {f"{sid}/{j}":({arm:actor},ref) for sid,rows in grouped.items()
               for j,(actor,ref) in enumerate(rows[:n])}
    if len(grouped)<5:
        raise ValueError("Insufficient fitting parents for the geometry augmentation arm")
    proposal = per_arm(samples, arm, overview(samples), old)
    return blend(real,proposal,weight),{
        "parent_count":len(grouped), "descendants_used_per_parent":n,
        "plausible_geometry_variants":sum(map(len,grouped.values())),
        "synthetic_mixture_weight":weight, "synthetic_profile":proposal,
    }


def discriminate(measured, ref, arm, stats, old):
    rows = descriptors(measured["rows"],stats["prior"],old)
    owners = ref["owners"][arm]
    correct,total = defaultdict(int),defaultdict(int)
    for i,a in enumerate(rows):
        for b in rows[i+1:]:
            if str(a["id"]) not in owners or str(b["id"]) not in owners:
                continue
            delta = abs(owners[str(a["id"])]-owners[str(b["id"])])
            if delta>1:
                continue
            r = pair_features(a,b)
            same,adjacent,_ = score_vectors([r["vector"]],r["relation"],r["pool"],stats["pairs"])
            key = "same" if delta==0 else "adjacent"
            correct[key] += bool((same[0]<=adjacent[0])==(delta==0))
            total[key] += 1
    return {k:[correct[k],total[k]] for k in ("same","adjacent")}
