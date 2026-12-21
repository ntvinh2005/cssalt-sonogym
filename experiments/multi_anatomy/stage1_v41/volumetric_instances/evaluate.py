"""Decode anonymous measured instances and independently score the frozen domains."""
import argparse
import json
from pathlib import Path
import time

import numpy as np
from scipy.spatial import cKDTree
from sklearn.metrics import average_precision_score

from experiments.multi_anatomy.stage1_v39.structure.archives import arrays, digest, score, verified, verified_arrays
from experiments.multi_anatomy.stage1_v40.global_vertebra.cache import write
from experiments.multi_anatomy.stage1_v40.global_vertebra.evaluate import (
    bootstrap, geometry_metrics, measured_numbering, write_csv,
)
from workflows.multi_anatomy.v36_surface import V17

FOREGROUND_THRESHOLD = .50
AFFINITY_THRESHOLD = .58
MINIMUM_GROUP_VERTICES = 12
MINIMUM_FIT_GROUP_VERTICES = 12


def actor_metadata(path):
    with np.load(path, allow_pickle=False) as actor:
        return {key: actor[key] for key in actor.files if key != "volume"}


def fit_prior(cache, fit):
    longitudinal_spacing, historical_gap, widths = [], [], []
    offsets = [[], [], []]
    for case in fit:
        actor = actor_metadata(cache / "actor" / f"{case}.npz")
        label = arrays(cache / "supervision" / f"{case}.npz")
        start = np.full(5, np.nan)
        for owner in range(1, 6):
            choose = label["target"] == owner
            if choose.sum() < MINIMUM_FIT_GROUP_VERTICES:
                continue
            x = actor["xyz"][choose, 0]
            center = np.median(x)
            start[owner - 1] = center
            a, b = np.quantile(x, [.01, .99])
            widths.append(float(b - a))
            for part in range(3):
                local = xyz = actor["xyz"][choose & (label["native_part"] == part), 0]
                if len(local) >= 5:
                    offsets[part].append(float(np.median(xyz) - center))
        if np.isfinite(start[4]) and bool(actor["anchor_valid"]):
            historical_gap.append(float(actor["anchor_xyz_world"][0] - start[4]))
        longitudinal_spacing.extend(np.diff(start)[np.isfinite(np.diff(start))])
    if not len(historical_gap) or not len(longitudinal_spacing):
        raise ValueError("Training-side longitudinal or measured-anchor prior is unavailable")
    return {"spacing": float(np.median(longitudinal_spacing)), "gap": float(np.median(historical_gap)),
            "max_x_span": float(np.quantile(widths, .90) + 4.),
            "part_offset": [float(np.median(part)) for part in offsets],
            "fit_anchor_count": len(historical_gap), "fit_spacing_count": len(longitudinal_spacing)}


def decode(actor, prediction, prior):
    """Use only test-time calibrated geometry, predicted affinities and fit priors."""
    xyz, part = actor["xyz"], actor["part"]
    x = xyz[:, 0] - np.r_[prior["part_offset"], 0.][part.clip(0, 3)]
    permitted = (prediction["foreground"] >= FOREGROUND_THRESHOLD) & np.isin(part, (0, 1, 2))
    edges = prediction["pairs"]
    emb = prediction["embedding"]
    a, b = edges.T
    compatibility = (emb[a] * emb[b]).sum(axis=1)
    boundary = np.sqrt(prediction["boundary"][a] * prediction["boundary"][b])
    strength = prediction["affinity"] - .10 * boundary + .08 * (compatibility - .5)
    keep = permitted[a] & permitted[b] & (strength >= AFFINITY_THRESHOLD)
    edges, strength = edges[keep], strength[keep]
    node = np.arange(len(x))
    size = np.ones(len(x), np.int32)
    lower, upper = x.copy(), x.copy()

    def find(k):
        while node[k] != k:
            node[k] = node[node[k]]
            k = node[k]
        return k

    for a, b in edges[np.argsort(-strength, kind="stable")]:
        left, right = find(a), find(b)
        if left == right:
            continue
        low, high = min(lower[left], lower[right]), max(upper[left], upper[right])
        if high - low > prior["max_x_span"]:
            continue
        if size[left] < size[right]:
            left, right = right, left
        node[right] = left
        size[left] += size[right]
        lower[left], upper[left] = low, high

    candidates = np.flatnonzero(permitted)
    root = np.array([find(i) for i in candidates], dtype=np.int64)
    components, inverse, counts = np.unique(root, return_inverse=True, return_counts=True)
    index = np.flatnonzero(counts >= MINIMUM_GROUP_VERTICES)
    centers = np.array([np.median(x[candidates[inverse == k]]) for k in index])
    order = np.argsort(centers, kind="stable")
    centers = centers[order]
    assignment = np.full(len(x), -1, np.int16)
    for group, k in enumerate(index[order]):
        assignment[candidates[inverse == k]] = group

    anchor = float(actor["anchor_xyz_world"][0]) if bool(actor["anchor_valid"]) else np.nan
    numbering = measured_numbering(centers, anchor, float(actor["anchor_uncertainty_mm"]), prior)
    levels = np.r_[numbering, 0][assignment]
    return {"instance": assignment, "level": levels, "centers_mm": centers, "absolute_levels": numbering,
            "allowed_vertex_count": int(permitted.sum()), "kept_edge_count": len(edges),
            "cluster_count_before_minimum": len(components), "anchor_valid": bool(actor["anchor_valid"])}


def binary_summary(values, target):
    known = target >= 0
    pred = values[known]
    truth = target[known] > 0
    if len(pred):
        selected = pred >= .5
        correct = int((selected & truth).sum())
        positive, predicted = int(truth.sum()), int(selected.sum())
        ap = float(average_precision_score(truth, pred)) if truth.any() else None
    else:
        correct = positive = predicted = 0
        ap = None
    return {"qualified": int(known.sum()), "positive": positive, "predicted": predicted,
            "correct": correct, "ap": ap}


def point_support(actor, prediction, label):
    a, b = prediction["pairs"].T
    owner = label["target"]
    targets = np.where((owner[a] > 0) & (owner[b] > 0), owner[a] == owner[b], -1)
    target_fg = np.where(owner >= 0, owner > 0, -1)
    result = {key: binary_summary(prediction[key], target) for key, target in (
        ("foreground", target_fg), ("boundary", label["measured_boundary"]), ("affinity", targets),
    )}
    points = actor["xyz"]
    qualified = label["measured_boundary"] >= 0
    boundary = points[qualified & (prediction["boundary"] >= .5)]
    reference = points[label["measured_boundary"] == 1]
    if len(boundary) and len(reference):
        distances = cKDTree(reference).query(boundary)[0]
        result["boundary"]["median_directed_mm"] = float(np.median(distances))
    else:
        result["boundary"]["median_directed_mm"] = None
    return result


def metric_row(case, fold, cohort, arm, actor, group, levels, ref, fixed, baseline, duration):
    xyz = actor["xyz"]
    if len(levels) != len(xyz) or len(group) != len(xyz):
        raise ValueError("Anonymous ownership must stay on the original measured support")
    base = {key: actor[key] for key in ("part", "side")}
    lumbar = ref["part"] < 3
    evaluated = (fixed >= 0) & lumbar
    seen, fields, correct = score(base, levels, fixed, ref)
    native = {key: ref[f"E0_reference_{k}"] for key, k in (("part", "part"), ("owner", "level"), ("side", "side"))}
    native_eligible = np.isin(native["owner"], range(1, 6)) & np.isin(native["part"], range(3))
    _, _, native_correct = score(base, levels, np.arange(len(levels)), native)
    grouping = geometry_metrics(group[fixed[evaluated]], ref["owner"][evaluated])
    return {"case": case, "fold": fold, "cohort": cohort, "arm": arm,
            "lumbar_joint": int((correct & lumbar).sum()), "lumbar_den": int(lumbar.sum()),
            "full_joint": int(correct.sum()), "full_den": len(correct),
            "v34_lumbar": int((baseline & lumbar).sum()), "v34_full": int(baseline.sum()),
            "level_correct": int((fields[1] & lumbar).sum()),
            "native_joint": int((native_correct & native_eligible).sum()), "native_den": int(native_eligible.sum()),
            "measured_fixed_seen_lumbar": int((seen & lumbar).sum()),
            "gained": int((correct & ~baseline & lumbar).sum()), "damaged": int((baseline & ~correct & lumbar).sum()),
            "gained_full": int((correct & ~baseline).sum()), "damaged_full": int((baseline & ~correct).sum()),
            "matched_lumbar_abstained": int((levels[fixed[evaluated]] <= 0).sum()),
            "absolute_count_error": abs(grouping["instance_predicted"] - grouping["instance_reference"]),
            "seconds_actor_and_eval": duration, **grouping}


def summarize(rows, support):
    summaries = {}
    for arm in sorted({row["arm"] for row in rows}):
        selected = [row for row in rows if row["arm"] == arm]
        result = bootstrap(selected)
        summed = {key: sum(row[key] for row in selected) for key in (
            "full_joint", "full_den", "v34_full", "gained_full", "damaged_full", "v34_lumbar", "native_joint", "native_den",
            "measured_fixed_seen_lumbar", "matched_lumbar_abstained", "instance_predicted", "instance_reference",
            "iou_50", "iou_75", "split", "merge", "assigned_bins", "purity_correct", "completeness_numerator",
            "completeness_denominator", "relative_order_correct", "relative_order_pairs", "absolute_count_error",
        )}
        assert result["denominator"] == 28138 and summed["full_den"] == 82788 and len(selected) == 44
        result.update(summed)
        result["lumbar_preserved_fraction"] = 1. - result["damaged"] / result["v34_lumbar"]
        result["full_preserved_fraction"] = 1. - result["damaged_full"] / result["v34_full"]
        result["mean_case_seconds"] = float(np.mean([row["seconds_actor_and_eval"] for row in selected]))
        summaries[arm] = result
    heads = {}
    for head in ("foreground", "boundary", "affinity"):
        result = {key: sum(row[head][key] for row in support) for key in ("qualified", "positive", "predicted", "correct")}
        ap = [row[head]["ap"] for row in support if row[head]["ap"] is not None]
        result["macro_average_precision"] = float(np.mean(ap)) if ap else None
        result["precision"] = result["correct"] / max(1, result["predicted"])
        result["recall"] = result["correct"] / max(1, result["positive"])
        if head == "boundary":
            errors = [row[head]["median_directed_mm"] for row in support if row[head]["median_directed_mm"] is not None]
            result["median_case_directed_mm"] = float(np.median(errors)) if errors else None
        heads[head] = result
    return {"fixed_domain": summaries, "head_metrics": heads}


def run(cache, fits, historical, output):
    if (output / "summary.json").exists():
        raise FileExistsError("Use a new scoring directory for a revised decoder")
    output.mkdir(parents=True, exist_ok=True)
    (output / "maps").mkdir(exist_ok=True)
    actor_manifest = json.loads((cache / "actor_manifest.json").read_text())["cases"]
    sup_manifest = json.loads((cache / "supervision_manifest.json").read_text())["cases"]
    folds = json.loads((cache / "folds.json").read_text())
    rows, support, priors = [], [], {}
    for fold in folds:
        fit = json.loads((fits / f"fold-{fold['fold']}" / "receipt.json").read_text())
        if fit["fold"] != fold:
            raise ValueError("Cross-fitted predictions have a mismatched split")
        prior = fit_prior(cache, fold["fit"])
        priors[str(fold["fold"])] = prior
        for case in fold["test"]:
            start = time.perf_counter()
            actor_path = cache / "actor" / f"{case}.npz"
            pred_path = fits / "held" / f"{case}.npz"
            verified(actor_path, actor_manifest[case]["actor_sha256"])
            verified(pred_path, fit["held"][case])
            actor, prediction = actor_metadata(actor_path), arrays(pred_path)
            decoded = decode(actor, prediction, prior)
            # Predictions are immutable before the test reference is opened.
            saved = output / "maps" / f"{case}.npz"
            np.savez_compressed(saved, **decoded)
            elapsed = time.perf_counter() - start
            label_path = cache / "supervision" / f"{case}.npz"
            verified(label_path, sup_manifest[case]["supervision_sha256"])
            label = arrays(label_path)
            ref, _ = verified_arrays(historical / V17 / "evaluation" / f"{case}.npz", "reference_sha256")
            np.testing.assert_array_equal(actor["vertex"], ref["E0_vertex_index"])
            np.testing.assert_array_equal(label["fixed_index"], ref["E0_fixed_index"])
            index = label["fixed_index"]
            incumbent = actor["incumbent_levels"]
            base = {k: actor[k] for k in ("part", "side")}
            _, _, baseline = score(base, incumbent, index, ref)
            arms = {
                "V34": (np.where(incumbent > 0, incumbent.astype(int) - 1, -1), incumbent),
                "3D_instances": (decoded["instance"], decoded["level"]),
                "3D_instances_with_incumbent_fallback": (
                    decoded["instance"], np.where(decoded["level"] > 0, decoded["level"], incumbent)),
            }
            for arm, (group, level) in arms.items():
                row = metric_row(case, fold["fold"], actor_manifest[case]["cohort"], arm, actor,
                                 group, level, ref, index, baseline, elapsed)
                rows.append(row)
            support.append({"case": case, "map_sha256": digest(saved), **point_support(actor, prediction, label)})
            print(fit["architecture"], fold["fold"], case, len(decoded["centers_mm"]),
                  [r["lumbar_joint"] for r in rows[-3:]], flush=True)
    write_csv(output / "per_anatomy.csv", rows)
    write(output / "head_per_anatomy.json", support)
    write(output / "fitting_priors.json", priors)
    summary = summarize(rows, support)
    write(output / "summary.json", summary)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("cache", "fits", "historical", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    args = parser.parse_args()
    run(args.cache, args.fits, args.historical, args.out)
