"""Fit compact anatomical edge affinity from qualified fitting graphs."""

import numpy as np
from scipy.special import expit

from .stage1_landmark_v93_binary import fit_logistic
from .stage1_landmark_v10_graph import FEATURE_NAMES

ARMS = ("A2", "A3", "A4")
PARTS = ("TP", "SAP", "SP")


def geometric(graph):
    features = graph["features"]
    x = lambda name: features[:, FEATURE_NAMES.index(name)]
    # Use soft directional compatibility, observed contact and weak initial agreement.
    longitudinal = np.asarray([13., 10., 11.])[graph["node_part"][graph["edge"][:, 0]]]
    logits = (1.0 - x("surface_distance_mm") / 7.
              - x("longitudinal_mm") / longitudinal
              - x("lateral_mm") / 22.
              - x("posterior_mm") / 26.
              + .4 * (x("normal_cosine") - .5) * x("normal_reliability")
              + .6 * x("same_g0"))
    return expit(logits)


def eligible(data, arm):
    return (data["target"] >= 0) & ((data["source"] == 1) if arm == "A2" else (data["source"] > 0))


def sample_indices(cases, arm, class_id, label, budget, hard_fraction, rng):
    """Draw a fixed budget with equal case, source and independent identity-group mass."""
    samples = []
    for hard_only, n in ((True, int(np.rint(budget * hard_fraction)) if arm == "A4" else 0),
                         (False, budget - (int(np.rint(budget * hard_fraction)) if arm == "A4" else 0))):
        if not n and not samples:
            continue
        by_case = []
        for slot, data in enumerate(cases):
            valid = eligible(data, arm) & (data["part"] == class_id) & (data["target"] == label)
            if hard_only:
                valid &= data["hard"]
            indices = np.flatnonzero(valid)
            if not len(indices):
                continue
            source = data["source"][indices]
            weights = np.zeros(len(indices))
            for tier in np.unique(source):
                mask = source == tier
                _, inverse, counts = np.unique(data["edge_group"][indices[mask]], return_inverse=True,
                                               return_counts=True)
                weights[mask] = 1. / (len(counts) * counts[inverse] * len(np.unique(source)))
            by_case.append((slot, indices, weights))
        if not by_case and hard_only:
            samples.append((None, n))
            continue
        if not by_case:
            raise ValueError(f"Missing fitting affinity stratum {class_id}/{label}")
        if samples and samples[-1][0] is None:
            n += samples.pop()[1]
        slots = rng.integers(len(by_case), size=n)
        for k, (slot, indices, weights) in enumerate(by_case):
            amount = int(np.sum(slots == k))
            if amount:
                selected = rng.choice(indices, size=amount, replace=True, p=weights / weights.sum())
                samples.append((slot, selected))
    return samples


def fit(cases, arm, settings):
    rng = np.random.default_rng(settings["seed"])
    features, targets, counts = [], [], {}
    for k, part in enumerate(PARTS):
        for label in (0, 1):
            picks = sample_indices(cases, arm, k, label, settings["draws_per_class_and_target"],
                                   settings["hard_fraction"], rng)
            rows = [cases[slot]["features"][indices] for slot, indices in picks]
            sample = np.concatenate(rows)
            features.append(sample)
            targets.append(np.full(len(sample), label))
            unique = {(slot, int(i)) for slot, indices in picks for i in indices}
            counts[f"{part}/{label}"] = {
                "draws": len(sample), "unique_edges": len(unique),
                "hard_draws": sum(int(cases[slot]["hard"][indices].sum()) for slot, indices in picks),
                "ownership_draws": sum(int((cases[slot]["source"][indices] == 2).sum()) for slot, indices in picks),
                "anatomies": len({slot for slot, _ in picks}),
            }
    matrix = np.concatenate(features).astype(np.float64)
    target = np.concatenate(targets)
    mean = matrix.mean(axis=0)
    scale = np.maximum(matrix.std(axis=0), .001)
    for name in ("same_g0", "both_g0_assigned"):
        scale[FEATURE_NAMES.index(name)] /= settings["g0_feature_scale"]
    weights = np.full(len(target), 1. / len(target))
    coefficient, trace = fit_logistic((matrix - mean) / scale, target, weights, penalty=settings["l2"])
    return {"mean": mean, "scale": scale, "coefficient": coefficient,
            "feature_names": np.asarray(FEATURE_NAMES)}, {"sampling": counts, "loss": trace}


def predict(graph, model):
    if tuple(model["feature_names"]) != FEATURE_NAMES:
        raise ValueError("The sealed affinity checkpoint uses different feature definitions")
    standardized = (graph["features"] - model["mean"]) / model["scale"]
    return expit(standardized @ model["coefficient"][:-1] + model["coefficient"][-1])


def edge_metrics(cases, scores):
    """Evaluate probabilities on the same qualified edges for every arm."""
    target = np.concatenate([case["target"] for case in cases])
    source = np.concatenate([case["source"] for case in cases])
    hard = np.concatenate([case["hard"] for case in cases])
    part = np.concatenate([case["part"] for case in cases])
    probability = np.concatenate(scores)
    result = {}
    for k, name in enumerate(PARTS):
        p = probability[part == k]
        t = target[part == k]
        tier = source[part == k]
        difficulty = hard[part == k]
        row = {}
        for cohort, include in (("full", tier == 1), ("full_and_ownership", tier > 0),
                                ("hard", (tier > 0) & difficulty), ("ownership", tier == 2)):
            mask = include & (t >= 0)
            pred, expected = p[mask], t[mask]
            positive, negative = int((expected == 1).sum()), int((expected == 0).sum())
            order = np.argsort(-pred, kind="stable")
            boundaries = np.r_[np.flatnonzero(np.diff(pred[order])), len(order)-1] if len(order) else []
            tp = np.cumsum(expected[order])[boundaries] if len(boundaries) else np.array([])
            precision = tp / (np.asarray(boundaries) + 1)
            recall = tp / positive if positive else np.zeros(len(tp))
            select = np.unique(np.linspace(0, len(tp)-1, min(81, len(tp)), dtype=int)) if len(tp) else []
            row[cohort] = {
                "positive": positive, "negative": negative,
                "positive_correct": int(((pred >= .5) & (expected == 1)).sum()),
                "negative_correct": int(((pred < .5) & (expected == 0)).sum()),
                "average_precision": float(np.sum(np.diff(np.r_[0., recall]) * precision)) if positive else None,
                "precision_recall": np.column_stack((precision[select], recall[select])).tolist(),
                "brier": float(np.mean((pred-expected)**2)) if len(expected) else None,
            }
        result[name] = row
    return result


def crosscheck(cases, arm, settings):
    """Two fitting-only anatomy-disjoint folds, then fit the eight-scene checkpoint."""
    forecasts = [None] * len(cases)
    folds = []
    for parity in (0, 1):
        validation = [i for i in range(len(cases)) if i % 2 == parity]
        training = [i for i in range(len(cases)) if i not in validation]
        model, report = fit([cases[i] for i in training], arm, settings)
        for i in validation:
            forecasts[i] = predict(cases[i], model)
        folds.append({"fit": [cases[i]["case"] for i in training],
                      "validate": [cases[i]["case"] for i in validation], **report})
    model, report = fit(cases, arm, settings)
    report.update(folds=folds, fitting_oof=edge_metrics(cases, forecasts),
                  fitting_checkpoint=edge_metrics(cases, [predict(data, model) for data in cases]))
    return model, report
