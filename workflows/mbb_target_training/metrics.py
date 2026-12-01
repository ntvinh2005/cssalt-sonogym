"""Score supported echo localization and validation-only confidence thresholds."""

import numpy as np


def average_precision(scores, labels):
    if not labels.any() or not (~labels).any():
        return None
    order = np.argsort(-scores, kind="stable")
    y, s = labels[order], scores[order]
    ends = np.r_[np.flatnonzero(s[:-1] != s[1:]), len(s) - 1]
    total = np.cumsum(y)[ends]
    return float(np.sum((total / (ends + 1)) * np.diff(np.r_[0, total])) / y.sum())


def two_dimensional_error(pred, data):
    error = np.full(len(pred["rc"]), np.nan)
    for i in np.flatnonzero(np.isin(data["kind"], [2, 3])):
        pixels = np.argwhere(data["echo"][i])
        error[i] = .5 * np.linalg.norm(pixels - pred["rc"][i], axis=1).min()
    return error


def operating_point(scores, category, error, cutoff):
    pos = np.isin(category, [2, 3])
    neg = category <= 1
    accepted = scores >= cutoff
    tp, fp, fn = (int(mask.sum()) for mask in (pos & accepted, neg & accepted, pos & ~accepted))
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / int(pos.sum()) if pos.any() else None
    return {"threshold": float(cutoff), "tp": tp, "fp": fp, "fn": fn,
            "positive_count": int(pos.sum()), "negative_count": int(neg.sum()),
            "precision": p, "recall": r, "f1": 2 * p * r / (p + r) if r is not None and p + r else 0.,
            "fpr": fp / int(neg.sum()) if neg.any() else None,
            "fraction_positive_within_2mm": float(np.mean(accepted[pos] & (error[pos] <= 2))) if pos.any() else None,
            "fraction_positive_within_5mm": float(np.mean(accepted[pos] & (error[pos] <= 5))) if pos.any() else None,
            "abstention": float(np.mean(~accepted)), "accepted_count": int(accepted.sum())}


def pick_threshold(pred, data, settings):
    scores, category = pred["score"], data["kind"]
    error = two_dimensional_error(pred, data)
    candidates = [operating_point(scores, category, error, val) for val in np.r_[np.unique(scores[scores > 0]), 1.000001]]
    usable = [r for r in candidates if r["fpr"] is not None and r["fpr"] <= settings["max_fpr"]]
    if not usable:
        raise ValueError("validation must contain supervised negatives")
    best = max(usable, key=lambda r: (r["fraction_positive_within_5mm"], r["f1"], r["threshold"]))
    mask = category <= 3
    best["ap"] = average_precision(scores[mask], np.isin(category[mask], [2, 3]))
    best["selection_score"] = .5 * best["ap"] + .5 * best["fraction_positive_within_5mm"]
    return best
