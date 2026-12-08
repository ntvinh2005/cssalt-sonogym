"""Fit and calibrate weighted pairwise preferences on anatomy-grouped examples."""

from collections import defaultdict
from itertools import product

import numpy as np
from scipy.special import expit

from .stage1_landmark_v93_binary import fit_logistic
from .stage1_landmark_v134a_rules import key_of, propagate, ranked_pool
from .stage1_landmark_v134b_rules import FEATURES, features, reorder
from .stage1_landmark_v134b_run import scores_from_counts


def with_utilities(pool, record, arm):
    counts = record["counts"][arm]
    q = record["qualified_targets"]
    return [{**h, "utility": scores_from_counts(h["labels"], counts)[0]/q} for h in pool] if q else []


def altered(numberer, pool):
    """Rescore controlled alternatives through the same actor feature function."""
    if not pool:
        return []
    distinct = {key_of(h) for h in pool}
    alternatives = []
    for h in pool[:2]:
        labels = {int(k): v for k,v in h["labels"].items()}
        first = max(labels.values())
        for shift in (-2, -1, 1, 2):
            alternatives.append({k: v+shift for k,v in labels.items() if 1 <= v+shift <= 5})
        alternatives.append({k: v for k,v in labels.items() if v != first})
        alternatives.append({k: v for k,v in labels.items() if v >= first-1})
        for index in range(2, 5):
            alternatives.append({k: v+(v<=index) for k,v in labels.items()})
            alternatives.append({k: v-(v<index) for k,v in labels.items() if v>1 or v>=index})
            alternatives.append({k: index if v==index-1 else index-1 if v==index else v for k,v in labels.items()})
        filled = propagate({**h, "labels": labels}, numberer.by_id, numberer.prior,
                           numberer.cfg, numberer.extent, False)
        alternatives.append({k: v if k in labels else v+1 for k,v in filled.items() if k in labels or v<5})
    raw = [{"labels": v, "source": "controlled"} for v in alternatives
           if v and tuple(sorted(v.items())) not in distinct]
    expanded = ranked_pool(raw, numberer.by_id, numberer.tracks, numberer.anchor,
                           numberer.prior, numberer.cfg, numberer.priors, numberer.extent)
    result = []
    for h in expanded:
        first = max(h["labels"].values())
        ids = {k for k,v in h["labels"].items() if v == first}
        starts = {max(other["labels"].values()) for other in [*pool, h]
                  if ids & {int(k) for k,v in other["labels"].items() if v == max(other["labels"].values())}}
        result.append({**h, "features": features(h, (len(starts)-1)/4)})
    return result


def differences(high_pool, low_pool=None, cap=64):
    if not high_pool:
        return np.empty((0, len(FEATURES)))
    left = np.array([r["features"] for r in high_pool])
    right = left if low_pool is None else np.array([r["features"] for r in low_pool]).reshape(-1, len(FEATURES))
    a = np.array([r["utility"] for r in high_pool])
    b = a if low_pool is None else np.array([r["utility"] for r in low_pool])
    i, j = np.nonzero(abs(a[:, None]-b) >= .015) if low_pool is not None else np.nonzero(a[:, None]-b >= .015)
    if len(i) > cap:
        keep = np.linspace(0, len(i)-1, cap, dtype=int)
        i,j = i[keep],j[keep]
    return (left[i]-right[j])*np.sign(a[i]-b[j])[:, None]


def fit(records, penalty, fraction, *, feature_names=FEATURES):
    """Balance parent anatomies, then normalize natural and synthetic scene contributions."""
    values, weights, parents = [], [], {}
    for sid, groups in sorted(records.items()):
        present = {k: [v for v in matrices if len(v)] for k,matrices in groups.items()}
        original = present.pop("real")
        extra = {k: matrices for k,matrices in present.items() if matrices}
        if not original:
            continue
        amount = fraction if extra else 0.
        groups = {"real": (1-amount, original)}
        groups.update({k: (amount/len(extra), m) for k,m in extra.items()})
        parents[sid] = {}
        for key,(weight,matrices) in groups.items():
            if not weight:
                continue
            parents[sid][key] = {"scenes": len(matrices), "weight": weight, "pairs": sum(map(len,matrices))}
            for d in matrices:
                values.append(d)
                weights.append(np.full(len(d), weight/(len(matrices)*len(d))))
    if not values:
        raise ValueError("No development pairwise ranking observations")
    x,w = np.concatenate(values),np.concatenate(weights)/len(parents)
    scale = np.maximum(np.sqrt(np.average(x*x, axis=0, weights=w)), .08)
    coef,trace = fit_logistic(np.concatenate((x,-x))/scale, np.repeat([1.,0.],len(x)),
                             np.tile(w*.5,2), penalty=penalty)
    return {"features": feature_names, "coefficients": (coef[:-1]/scale).tolist(), "scale": scale.tolist(),
            "penalty": penalty, "synthetic_fraction": fraction, "objective": trace, "parents": parents}


def raw_order(pool, head):
    if not pool:
        return []
    pool = reorder(pool)
    logits = np.array([h["features"] for h in pool])@np.asarray(head["coefficients"])
    return sorted([{**h, "score": float(z), "labels": {int(k):v for k,v in h["labels"].items()}}
                   for h,z in zip(pool, logits, strict=True)], key=lambda h:(-h["score"],key_of(h)))


def gap(ranked):
    return ranked[0]["score"]-ranked[1]["score"] if len(ranked)>1 else None


def scale_for(pools, head):
    values = [g for p in pools if (g:=gap(raw_order(p,head))) is not None and g>1e-9]
    return float(np.median(values)) if values else .01


def confidence_trials(numberer, ranked, scale, settings):
    for fraction, policy in product(settings["raw_margin_fractions"], settings["propagation"]):
        yield (fraction, policy), numberer.apply(ranked, [], fraction*scale, policy)


def scale_diagnostics(ranked):
    if len(ranked)<2:
        return {"raw_gap": None, "sigmoid_gap": None, "top_logit": None}
    a,b = [h["score"] for h in ranked[:2]]
    return {"raw_gap": a-b, "sigmoid_gap": float(expit(a)-expit(b)), "top_logit": a}
