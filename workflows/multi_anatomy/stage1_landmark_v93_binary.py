"""Fit a bounded binary Other gate on frozen measured features."""

from argparse import ArgumentParser
from pathlib import Path
from time import perf_counter

import numpy as np
import scipy
from scipy.optimize import minimize
from scipy.special import expit, logit

from run_stage1_confirmation import file_sha256, read_json
from .stage1_landmark_v6_data import check, sealed
from .stage1_landmark_v81_data import emit, receipt
from .stage1_landmark_v9_data import CALIBRATION, FIT
from .stage1_landmark_v91_run import PROTOCOL as V91_PROTOCOL
from .stage1_landmark_v93_run import PROTOCOL

COSTS = (2, 5)
THRESHOLDS = (.50, .65, .75, .85, .95)
PENALTY = .002
LABELS = ("TP", "SAP", "SP", "Sacrum", "Other")
SUBTYPES = {1: "Body", 2: "Pedicle", 3: "Lamina", 7: "IAP"}


def feature_matrix(v9_run, sid, cloud_digest=None):
    path = v9_run / "features" / f"{sid}.npz"
    meta = sealed(path.with_suffix(".json"))
    check(path, meta["actor_array_sha256"])
    if meta["reference_input"] is not False or (cloud_digest and meta["cloud_sha256"] != cloud_digest):
        raise ValueError(f"Frozen measured feature lineage conflict: {sid}")
    with np.load(path, allow_pickle=False) as source:
        xyz, features, probability, index, semantic = (
            source[name] for name in ("xyz_mm", "features", "probability", "vertex_index", "semantic")
        )
    np.testing.assert_array_equal(index, np.arange(len(xyz)))
    np.testing.assert_array_equal(semantic, probability.argmax(axis=1))
    centered = xyz.astype(np.float64) - xyz.mean(axis=0, dtype=np.float64)
    matrix = np.column_stack((features, probability, centered))
    if not np.isfinite(matrix).all():
        raise ValueError(f"Nonfinite frozen actor features: {sid}")
    return matrix, xyz, index, probability, semantic


def case_weights(labels, subtype, cost):
    """Balance qualified anatomy, negative target classes and positive subtypes."""
    weights = np.zeros(len(labels), dtype=np.float64)
    negative = sorted(set(labels[labels >= 0]) - {4})
    positive = np.unique(subtype[labels == 4])
    if not negative or not len(positive):
        raise ValueError("Fitting anatomy requires qualified Other and negative references")
    if not set(positive).issubset(SUBTYPES):
        raise ValueError("Qualified Other lacks supported subtype provenance")
    for label in negative:
        mask = labels == label
        weights[mask] = cost / ((1 + cost) * len(negative) * mask.sum())
    for native in positive:
        mask = (labels == 4) & (subtype == native)
        weights[mask] = 1 / ((1 + cost) * len(positive) * mask.sum())
    return weights


def fit_logistic(matrix, target, weights, penalty=PENALTY, increasing=False):
    features = np.column_stack((matrix, np.ones(len(matrix))))
    initial = np.zeros(features.shape[1])
    initial[-1] = logit(np.clip(np.average(target, weights=weights), 1e-6, 1 - 1e-6))
    trace = []

    def objective(parameters):
        logits = features @ parameters
        value = weights @ (np.logaddexp(0, logits) - target * logits)
        gradient = features.T @ (weights * (expit(logits) - target))
        gradient[:-1] += penalty * parameters[:-1]
        return value + penalty * (parameters[:-1] @ parameters[:-1]) / 2, gradient

    trace.append(float(objective(initial)[0]))
    bounds = [(0., None), (None, None)] if increasing else None
    result = minimize(objective, initial, jac=True, method="L-BFGS-B", bounds=bounds,
                      callback=lambda p: trace.append(float(objective(p)[0])),
                      options={"maxiter": 200, "ftol": 1e-11, "gtol": 1e-7})
    if not result.success or not np.isfinite(result.x).all():
        raise ValueError(f"Binary logistic optimization failed: {result.message}")
    return result.x, trace


def fit_head(cases, cost):
    matrices, targets, weights = [], [], []
    for case in cases:
        w = case_weights(case["label"], case["subtype"], cost)
        keep = w > 0
        matrices.append(case["features"][keep])
        targets.append(case["label"][keep] == 4)
        weights.append(w[keep] / len(cases))
    features = np.concatenate(matrices)
    target = np.concatenate(targets)
    weight = np.concatenate(weights)
    center = np.average(features, axis=0, weights=weight)
    scale = np.maximum(np.sqrt(np.average((features - center) ** 2, axis=0, weights=weight)), 1e-6)
    parameters, trace = fit_logistic((features - center) / scale, target, weight)
    return (center, scale, parameters), trace


def logits(head, matrix):
    center, scale, parameters = head
    return (matrix - center) / scale @ parameters[:-1] + parameters[-1]


def predict_scores(checkpoint: Path, v9_run: Path, sid: str) -> dict[int, np.ndarray]:
    """Return calibrated Other probabilities in original measured vertex order."""
    matrix, *_ = feature_matrix(v9_run, sid)
    with np.load(checkpoint, allow_pickle=False) as archive:
        return {
            int(cost): expit(
                archive["platt"][i, 0] * logits(
                    (archive["center"][i], archive["scale"][i], archive["parameters"][i]), matrix
                ) + archive["platt"][i, 1]
            ).astype(np.float32)
            for i, cost in enumerate(archive["costs"])
        }


def stats(cases, probabilities, eligibility):
    labels = np.concatenate([case["label"] for case in cases])
    sub = np.concatenate([case["subtype"] for case in cases])
    tier = np.concatenate([case["tier"] for case in cases])
    probability = np.concatenate(probabilities)
    routed = np.concatenate([case["routed"] for case in cases])
    original = np.concatenate([case["semantic"] for case in cases])
    scoring = np.ones(len(labels), dtype=bool) if not eligibility else routed
    qualified = scoring & (labels >= 0)
    y = labels[qualified] == 4
    q = probability[qualified]
    if not len(q):
        raise ValueError("No qualified observations for binary assessment")
    order = np.argsort(-q, kind="stable")
    q, y = q[order], y[order]
    boundaries = np.r_[np.flatnonzero(q[:-1] != q[1:]), len(q) - 1]
    tp = np.cumsum(y)[boundaries]
    precision = tp / (boundaries + 1)
    recall = tp / max(int(y.sum()), 1)
    keep = np.unique(np.linspace(0, len(boundaries) - 1, min(101, len(boundaries)), dtype=int))
    reliability = []
    for i in range(10):
        bin_ = np.minimum((q * 10).astype(int), 9) == i
        if bin_.any():
            reliability.append({"range": [i / 10, (i + 1) / 10], "count": int(bin_.sum()),
                                "mean_score": float(q[bin_].mean()), "other_frequency": float(y[bin_].mean())})
    table = {}
    for threshold in THRESHOLDS:
        reject = (probability >= threshold) & scoring
        routing = [(labels == k) & routed & (original == k) for k in range(3)]
        table[str(threshold)] = {
            "retained": int((scoring & ~reject).sum()),
            "unknown_reference_rejected": int((reject & (labels < 0)).sum()),
            "rejected_by_reference_class": {
                name: [int((scoring & (labels == code)).sum()), int((reject & (labels == code)).sum())]
                for code, name in enumerate(LABELS)
            },
            "other_by_subtype": {
                name: [int((scoring & (labels == 4) & (sub == code)).sum()),
                       int((reject & (labels == 4) & (sub == code)).sum())]
                for code, name in SUBTYPES.items()
            },
            "other_by_reference_tier": {
                name: [int((scoring & (labels == 4) & (tier == code)).sum()),
                       int((reject & (labels == 4) & (tier == code)).sum())]
                for code, name in ((1, "historical_lamina"), (2, "source_provisional"))
            },
            "genuine_correct_routing": {
                name: [int((labels == k).sum()), int(routing[k].sum()), int((routing[k] & ~reject).sum())]
                for k, name in enumerate(LABELS[:3])
            },
        }
    return {
        "scope": "original decoder eligible" if eligibility else "all measured",
        "measured": int(scoring.sum()), "qualified": len(q), "qualified_other": int(y.sum()),
        "average_precision": float(np.sum(np.diff(np.r_[0., recall]) * precision)),
        "brier": float(np.mean((q - y)**2)),
        "ece_10_equal_width": float(sum(
            b["count"] * abs(b["mean_score"] - b["other_frequency"]) for b in reliability
        ) / len(q)),
        "precision_recall": np.column_stack((q[boundaries[keep]], precision[keep], recall[keep])),
        "reliability": reliability, "thresholds": table,
    }


def assess(cases, probability):
    return {"qualified": stats(cases, probability, False),
            "eligible": stats(cases, probability, True)}


def train(release, v9_run, v92_run, output):
    started = perf_counter()
    g1_path = output / "g1_development.json"
    g1 = sealed(g1_path)
    check(PROTOCOL, g1["protocol_sha256"])
    if not g1["run_g2"] or g1["qualifying"]:
        raise ValueError("A qualifying G1 gate makes the G2 detector unnecessary")
    cfg = read_json(PROTOCOL)
    if tuple(cfg["binary_costs"]) != COSTS or tuple(cfg["other_thresholds"]) != THRESHOLDS:
        raise ValueError("Binary comparison settings must match the sealed V9.3 protocol")
    actor = sealed(release / "actor_manifest.json")
    source_path = v92_run / "development_reference_manifest.json"
    source = sealed(source_path)
    if set(source["sessions"]) != set(FIT + CALIBRATION):
        raise ValueError("Expected the frozen V9.2 development-only references")
    v9_freeze = sealed(v9_run / "freeze.json")
    selection = sealed(v92_run / "selection.json")
    check(release / "dataset.json", v9_freeze["dataset_sha256"])
    check(release / "dataset.json", g1["dataset_sha256"])
    check(v9_run / "freeze.json", selection["v9_freeze_sha256"])
    check(v92_run / "freeze.json", g1["v92_freeze_sha256"])
    check(source_path, g1["development_reference_manifest_sha256"])
    check(source_path, selection["development_reference_manifest_sha256"])
    decoder_threshold = float(read_json(V91_PROTOCOL)["semantic_min_probability"])
    cases = {}
    for sid in FIT + CALIBRATION:
        row = actor["sessions"][sid]
        matrix, xyz, index, probability, semantic = feature_matrix(v9_run, sid, row["cloud_sha256"])
        path = v92_run / "references" / f"{sid}.npz"
        check(path, source["sessions"][sid]["sha256"])
        with np.load(path, allow_pickle=False) as ref:
            np.testing.assert_array_equal(xyz, ref["xyz_mm"])
            np.testing.assert_array_equal(index, ref["vertex_index"])
            if not np.isin(ref["expanded_target"], (-1, 0, 1, 2, 3, 4)).all():
                raise ValueError(f"Invalid expanded semantic target: {sid}")
            cases[sid] = {"features": matrix, "label": ref["expanded_target"],
                          "subtype": ref["native_subtype"], "tier": ref["other_tier"],
                          "semantic": semantic,
                          "routed": (semantic < 3) & (probability.max(axis=1) >= decoder_threshold)}

    folds = (FIT[::2], FIT[1::2])
    fitting = [cases[sid] for sid in FIT]
    calibration = [cases[sid] for sid in CALIBRATION]
    heads, calibrators, evidence = [], [], {}
    for cost in COSTS:
        oof, fold_records = {}, []
        for held, fit in ((folds[0], folds[1]), (folds[1], folds[0])):
            head, trace = fit_head([cases[sid] for sid in fit], cost)
            for sid in held:
                oof[sid] = logits(head, cases[sid]["features"])
            fold_records.append({"training": fit, "validation": held, "objective": trace})
        valid = [case["label"] >= 0 for case in fitting]
        oof_fit = np.concatenate([oof[sid][mask] for sid, mask in zip(FIT, valid)])
        target = np.concatenate([case["label"][mask] == 4 for case, mask in zip(fitting, valid)])
        weights = np.concatenate([np.full(mask.sum(), 1 / (len(FIT) * mask.sum())) for mask in valid])
        platt, platt_trace = fit_logistic(oof_fit[:, None], target, weights, penalty=1e-6, increasing=True)
        head, trace = fit_head(fitting, cost)
        heads.append(head)
        calibrators.append(platt)
        oof_scores = [expit(platt[0] * oof[sid] + platt[1]).astype(np.float32) for sid in FIT]
        cal_scores = [expit(platt[0] * logits(head, case["features"]) + platt[1]).astype(np.float32)
                      for case in calibration]
        evidence[str(cost)] = {
            "folds": fold_records, "fit_objective": trace, "calibration_objective": platt_trace,
            "fitting_oof_raw": assess(fitting, [expit(oof[sid]) for sid in FIT]),
            "fitting_oof_calibrator_fit": assess(fitting, oof_scores),
            "calibration": assess(calibration, cal_scores),
            "by_anatomy": {sid: assess([cases[sid]], [score])
                           for sid, score in zip(FIT + CALIBRATION, oof_scores + cal_scores)},
        }
        print(f"G2 cost {cost} fitted", flush=True)
    center, scale, parameters = map(np.stack, zip(*heads))
    checkpoint = output / "binary_checkpoint.npz"
    checkpoint_sha = emit(checkpoint, costs=np.array(COSTS), center=center, scale=scale,
                          parameters=parameters, platt=np.stack(calibrators))
    receipt(output / "binary_training.json", {
        "architecture": "logistic regression with L2 penalty",
        "features": ["frozen R2 features", "original R2 probabilities", "mean-centered measured XYZ"],
        "penalty": PENALTY, "costs": COSTS, "thresholds": THRESHOLDS, "fitting": FIT, "calibration": CALIBRATION,
        "qualified_weighting": "equal anatomy mass, equal target class shares, equal Other subtype shares",
        "probability_calibration": "monotone Platt fit on anatomy-disjoint fitting-fold logits",
        "fit_mask": "qualified labels only, including source-provisional Other with separately reported tier",
        "decoder_semantic_threshold": decoder_threshold,
        "precision_recall_columns": ["threshold", "precision", "recall"],
        "rejected_count_columns": ["qualified_scope", "rejected_scope"],
        "genuine_routing_columns": ["qualified_reference", "original_correct_routing", "retained_correct_routing"],
        "v92_development_reference_manifest_sha256": file_sha256(source_path),
        "v9_freeze_sha256": file_sha256(v9_run / "freeze.json"),
        "checkpoint_sha256": checkpoint_sha, "feature_count": int(center.shape[1]),
        "g1_development_sha256": file_sha256(g1_path), "protocol_sha256": g1["protocol_sha256"],
        "numpy_version": np.__version__, "scipy_version": scipy.__version__,
        "seconds": perf_counter() - started, "evidence": evidence,
    })


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("train",))
    for option in ("release", "v9-run", "v92-run", "output"):
        parser.add_argument(f"--{option}", required=True, type=Path)
    args = parser.parse_args()
    train(args.release, args.v9_run, args.v92_run, args.output)
