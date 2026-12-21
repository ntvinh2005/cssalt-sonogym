"""Paired cluster inference. Average repeated seeds within unit before calling."""

from itertools import product

import numpy as np

from .contracts import PROTOCOL


def pairs(candidate, baseline):
    if not candidate or set(candidate) != set(baseline):
        raise ValueError("Unmatched statistical cluster keys")
    return np.asarray([candidate[k] - baseline[k] for k in sorted(candidate)], dtype=np.float64)


def paired(differences, seed=None):
    diffs = np.asarray(differences, dtype=np.float64)
    if diffs.ndim != 1 or len(diffs) < 2 or not np.isfinite(diffs).all():
        raise ValueError("Expected at least two finite paired cluster differences")
    policy = PROTOCOL["inference"]
    rng = np.random.default_rng(policy["bootstrap_seed"] if seed is None else seed)
    n = len(diffs)
    sample = rng.integers(n, size=(policy["bootstrap_draws"], n))
    ci = np.quantile(diffs[sample].mean(1), [.025, .975])
    if n <= 16:
        signs = np.asarray(list(product((-1, 1), repeat=n)), dtype=np.int8)
        simulated = signs @ diffs
        p = float((np.abs(simulated) >= abs(diffs.sum())-1e-12).mean())
    else:
        signs = rng.integers(2, size=(100_000, n), dtype=np.int8) * 2 - 1
        simulated = signs @ diffs
        p = float(((np.abs(simulated) >= abs(diffs.sum())-1e-12).sum()+1)/(len(simulated)+1))
    leave_one = (diffs.sum() - diffs) / (n-1)
    return {"n":n, "delta": float(diffs.mean()), "ci95": ci.tolist(), "p_sign_flip":p,
            "loo_low":float(leave_one.min()),"loo_high":float(leave_one.max()),
            "improved":int((diffs>0).sum()),"worse":int((diffs<0).sum()),"ties":int((diffs==0).sum()),
            "worst_delta":float(diffs.min())}


def holm(primary):
    expected = PROTOCOL["inference"]["holm_endpoints"]
    if set(primary) != set(expected):
        raise ValueError("Use the prespecified family including missing endpoints")
    order = sorted(expected,key=lambda cls: 1. if primary[cls] is None else primary[cls])
    adjusted = {}
    running = 0.
    for i, key in enumerate(order):
        value = primary[key]
        if value is None:
            adjusted[key] = None
            continue
        if not 0 <= value <= 1:
            raise ValueError("Invalid p-value")
        running = max(running, (len(order)-i)*value)
        adjusted[key] = min(1., running)
    return adjusted
