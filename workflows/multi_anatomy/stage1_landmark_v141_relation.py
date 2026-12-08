"""Learn instance relations on anatomy-disjoint measured pairs."""

from functools import lru_cache
from itertools import combinations, combinations_with_replacement

import numpy as np
from scipy.optimize import minimize
from scipy.special import log_softmax

from .stage1_landmark_v132_rules import descriptors
from .stage1_landmark_v133_priors import _components, _density, pair_features

CLASSES = ("same", "adjacent", "distant")
PARTS = tuple(combinations_with_replacement(range(3), 2))
REGULARIZATION = .05


def pair_design(first, second, spacing, prior):
    pair = pair_features(first, second)
    s, y, z, extent = pair["vector"]
    # The fitted robust densities already encode family and side specific relationships.
    vector = np.asarray([pair["vector"]])
    geometry = np.array([_density(vector, _components(pair["relation"], pair["pool"], prior, c))[0]
                         for c in CLASSES])
    geometry = np.maximum(geometry, -20.)
    parts = tuple(sorted((first["part"], second["part"])))
    a, b = first.get("geometric_side"), second.get("geometric_side")
    feature = [abs(s)/spacing, abs(y)/spacing, abs(z)/spacing, extent,
               pair["longitudinal_overlap_mm"]/spacing, pair["common_gap_mm"]/spacing,
               min(first["reliability"], second["reliability"]),
               bool(a and b and a == b), bool(a and b and a != b),
               geometry[0]-geometry[1], geometry[1]-geometry[2]]
    feature.extend(parts == pair for pair in PARTS)
    return feature, geometry


def training_pairs(measured, owners, stats, cfg):
    rows = descriptors(measured["rows"], stats["prior"], cfg)
    owners = {int(i): level for i, level in owners.items() if level in range(1, 6)}
    examples = [(a, b) for a, b in combinations(rows, 2) if a["id"] in owners and b["id"] in owners]
    if not examples:
        return np.empty((0, 17)), np.empty(0, int), np.empty((0, 3))
    design = [pair_design(a, b, stats["prior"]["spacing"], stats["pairs"]) for a, b in examples]
    truth = [min(2, abs(owners[a["id"]]-owners[b["id"]])) for a, b in examples]
    return np.asarray([d[0] for d in design]), np.asarray(truth), np.asarray([d[1] for d in design])


def fit_relation(scenes):
    scenes = [(x, y) for x, y, _ in scenes if len(y)]
    arrays, labels = (np.concatenate(v) for v in zip(*scenes, strict=True))
    if set(labels) != {0, 1, 2}:
        raise ValueError("All three relations require qualified fitting pairs")
    weights = np.concatenate([1/np.bincount(y)[y]/len(np.unique(y)) for _, y in scenes])/len(scenes)
    center = np.average(arrays, axis=0, weights=weights)
    scale = np.maximum(np.sqrt(np.average((arrays-center)**2, axis=0, weights=weights)), .05)
    x = np.column_stack(((arrays-center)/scale, np.ones(len(arrays))))
    truth = np.eye(3)[labels]

    def objective(params):
        coef = params.reshape(x.shape[1], 3)
        logp = log_softmax(x@coef, axis=1)
        value = -np.sum(weights[:, None]*truth*logp) + .5*REGULARIZATION*np.sum(coef[:-1]**2)
        gradient = x.T@((np.exp(logp)-truth)*weights[:, None])
        gradient[:-1] += REGULARIZATION*coef[:-1]
        return value, gradient.ravel()

    result = minimize(objective, np.zeros(x.shape[1]*3), jac=True, method="L-BFGS-B",
                      options={"maxiter": 120, "ftol": 1e-10})
    if not result.success:
        raise ValueError(result.message)
    return {"center":center.tolist(), "scale":scale.tolist(),
            "coef":result.x.reshape(x.shape[1], 3).tolist(), "parents":len(scenes),
            "class_counts":np.bincount(labels).tolist(), "loss":float(result.fun)}


def logits(model, features):
    x = (np.atleast_2d(features)-np.asarray(model["center"]))/np.asarray(model["scale"])
    return np.column_stack((x, np.ones(len(x))))@np.asarray(model["coef"])


def compare_pairs(data, model):
    x, truth, geometry = data
    tables = {}
    for name, estimate in (("geometry", geometry), ("learned", logits(model, x))):
        counts = np.zeros((3, 3), int)
        np.add.at(counts, (truth, estimate.argmax(axis=1)), 1)
        tables[name] = counts.tolist()
    return tables


def relation_score(numberer, model):
    @lru_cache(maxsize=None)
    def score(a, b):
        x, _ = pair_design(numberer.by_id[a], numberer.by_id[b], numberer.prior["spacing"], numberer.priors)
        p = np.exp(log_softmax(logits(model, x)[0]))
        return float(p[0]-max(p[1:]))
    return score
