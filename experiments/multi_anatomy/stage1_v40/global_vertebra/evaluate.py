"""Score sealed global predictions in the unchanged measured V34 domain."""
import argparse
import csv
import json
from pathlib import Path
import time

import numpy as np
from scipy.optimize import linear_sum_assignment

from experiments.multi_anatomy.stage1_v39.structure.archives import arrays, digest, score, verified, verified_arrays
from workflows.multi_anatomy.stage1_landmark_v29_geometry import AXIS
from .train import TOLERANCES, match


def fitting_priors(cache, cases):
    """Derive anatomical distances and part offsets only from fitting labels."""
    spacing, gap = [], []
    offsets = [[], [], []]
    for case in cases:
        ref = arrays(cache / "supervision" / f"{case}.npz")
        centers = ref["centers_mm"]
        spacing.extend(np.diff(centers)[np.isfinite(np.diff(centers))].tolist())
        if np.isfinite(centers[4]) and len(ref["sacrum_xyz"]) >= 12:
            gap.append(float(np.quantile(ref["sacrum_xyz"][:, 0], .10) - centers[4]))
        for level, center in enumerate(centers, 1):
            if np.isfinite(center):
                for part in range(3):
                    take = (ref["owner"] == level) & (ref["part"] == part) & (ref["fixed_index"] >= 0)
                    if take.sum() >= 5:
                        offsets[part].append(float(np.median(ref["reference_xyz"][take, 0])-center))
    return {"spacing": float(np.median(spacing)), "gap": float(np.median(gap)),
            "offset": [float(np.median(x)) if x else 0. for x in offsets]}


def group_positions(xyz, parts, centers, boundaries, radius, offset=None):
    """Assign a single anonymous group per observed point, allowing cluster splits."""
    boundaries = np.asarray(boundaries)
    assignment = np.full(len(xyz), -1, dtype=np.int16)
    if not len(centers):
        return assignment
    s = xyz[:, 0]
    if offset is not None:
        s = s - np.array([*offset, 0.])[parts.clip(0, 3)]
    left, right = centers[:-1], centers[1:]
    cuts = (left + right)/2
    for i, (a, b) in enumerate(zip(left, right, strict=True)):
        legal = boundaries[(boundaries >= a+.20*(b-a)) & (boundaries <= b-.20*(b-a))]
        if len(legal):
            cuts[i] = legal[np.argmin(np.abs(legal - cuts[i]))]
    index = np.searchsorted(cuts, s)
    selected = (parts >= 0) & (parts < 3) & (np.abs(s - centers[index]) <= radius)
    assignment[selected] = index[selected]
    return assignment


def legacy_anchor_to_world(legacy, valid):
    """Archive stores Sacrum x in the cranial-positive V29 frame."""
    return float(legacy[0] * AXIS[0]) if valid and len(legacy) == 3 else np.nan


def measured_numbering(centers, anchor, uncertainty, prior):
    """Infer L1–L5 from distances to measured sacral evidence, or abstain."""
    if not len(centers) or not np.isfinite(anchor):
        return np.zeros(len(centers), dtype=np.int8)
    spacing, gap = prior["spacing"], prior["gap"]
    expected = anchor - gap - spacing * np.arange(5)
    error = np.abs(centers[:, None] - expected)
    limit = min(.45*spacing, max(6., uncertainty + 5.))
    allowed = error <= limit
    position, level = linear_sum_assignment(np.where(allowed, error, 10000.))
    assigned = np.zeros(len(centers), dtype=np.int8)
    for i, j in zip(position, level, strict=True):
        row = np.sort(error[i])
        if allowed[i, j] and row[1] - row[0] >= 2.:
            assigned[i] = 5-j
    return assigned


def geometry_metrics(assignment, owner):
    """Score fixed-support instance ownership, permitting explicit abstention."""
    prediction = sorted(int(x) for x in np.unique(assignment[assignment >= 0]))
    truth = sorted(int(x) for x in np.unique(owner[owner > 0]))
    overlap = np.zeros((len(prediction), len(truth)), dtype=int)
    iou = overlap.copy().astype(float)
    truth_sizes = np.array([(owner == val).sum() for val in truth])
    pred_sizes = np.array([(assignment == val).sum() for val in prediction])
    for i, group in enumerate(prediction):
        chosen = assignment == group
        for j, actual in enumerate(truth):
            overlap[i, j] = int((chosen & (owner == actual)).sum())
            iou[i, j] = overlap[i, j] / max(1, int(pred_sizes[i] + truth_sizes[j] - overlap[i, j]))
    rows, cols = linear_sum_assignment(-iou)
    matched = iou[rows, cols]
    assigned = int((assignment >= 0).sum())
    agreement = 0
    pairs = 0
    # X-order is cranial to caudal. Compare distinctly observed truth pairs.
    for i, a in enumerate(rows):
        for j, b in enumerate(rows):
            if j > i and matched[i] > 0 and matched[j] > 0:
                agreement += int((a-b) * (cols[i]-cols[j]) > 0)
                pairs += 1
    return {"instance_predicted": len(prediction), "instance_reference": len(truth),
            "iou_50": int((matched >= .5).sum()), "iou_75": int((matched >= .75).sum()),
            "split": int(np.count_nonzero(((overlap >= .15*truth_sizes[None]) & (overlap > 0)).sum(axis=0) > 1)),
            "merge": int(np.count_nonzero(((overlap >= .20*pred_sizes[:, None]) & (overlap > 0)).sum(axis=1) > 1)),
            "assigned_bins": assigned, "purity_correct": int(overlap.max(axis=1, initial=0).sum()),
            "completeness_numerator": int(overlap.max(axis=0, initial=0).sum()),
            "completeness_denominator": int(truth_sizes.sum()),
            "relative_order_correct": agreement, "relative_order_pairs": pairs}


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def bootstrap(rows):
    rng = np.random.default_rng(40771)
    ix = rng.integers(len(rows), size=(10000, len(rows)))
    denom = np.array([r["lumbar_den"] for r in rows])
    correct = np.array([r["lumbar_joint"] for r in rows])
    baseline = np.array([r["v34_lumbar"] for r in rows])
    absolute = correct/denom
    delta = ((correct - baseline)[ix].sum(axis=1)/denom[ix].sum(axis=1))*100
    return {"pooled": float(correct.sum()/denom.sum()), "bins": int(correct.sum()), "denominator": int(denom.sum()),
            "macro": float(absolute.mean()), "median": float(np.median(absolute)),
            "lower_quartile": float(np.quantile(absolute, .25)),
            "weakest_quartile_mean": float(np.sort(absolute)[:len(rows)//4].mean()),
            "worst": float(absolute.min()), "improved": int((correct > baseline).sum()),
            "deteriorated": int((correct < baseline).sum()),
            "catastrophic_under_20pct": int((absolute < .20).sum()),
            "paired_ci_95_pp": np.quantile(delta, [.025, .975]).tolist(),
            "gained": sum(r["gained"] for r in rows), "damaged": sum(r["damaged"] for r in rows)}


def run(cache, predictions, output, historical):
    split = json.loads((cache / "folds.json").read_text())
    actor_manifest = json.loads((cache / "actor_manifest.json").read_text())["cases"]
    supervision_manifest = json.loads((cache / "supervision_manifest.json").read_text())["cases"]
    (output / "point_maps").mkdir(parents=True, exist_ok=True)
    detection_rows, classification_rows = [], []
    for fold in split:
        receipt = json.loads((predictions / f"fold-{fold['fold']}_receipt.json").read_text())
        if receipt["fold"] != fold:
            raise ValueError("Checkpoint fold provenance mismatch")
        lock = {row["case"]: row["sha256"] for row in receipt["held"]}
        prior = fitting_priors(cache, fold["fit"])
        for case in fold["test"]:
            start = time.perf_counter()
            observed = cache / "actor" / f"{case}.npz"
            held = predictions / "held" / f"{case}.npz"
            verified(observed, actor_manifest[case]["actor_sha256"])
            verified(held, lock[case])
            actor, pred = arrays(observed), arrays(held)
            centers, bounds = pred["centers_mm"], pred["boundary_mm"]
            radius = .68 * prior["spacing"]
            maps = {"centers": group_positions(actor["xyz"], actor["part"], centers, [], radius),
                    "boundaries": group_positions(actor["xyz"], actor["part"], centers, bounds, radius),
                    "semantics": group_positions(actor["xyz"], actor["part"], centers, bounds, radius, prior["offset"])}
            anchor_xyz = np.asarray(actor["anchor_xyz"]).reshape(-1)
            anchor = legacy_anchor_to_world(anchor_xyz, actor["anchor_valid"])
            numbering = measured_numbering(centers, anchor, float(actor["anchor_uncertainty_mm"]), prior)
            assigned_levels = {name: np.r_[numbering, 0][group] for name, group in maps.items()}
            for name in ("centers", "boundaries", "semantics"):
                group = maps[name]
                assert (group >= -1).all() and (group < len(centers)).all()
            # Seal point-level predictions before opening the test references.
            file = output / "point_maps" / f"{case}.npz"
            np.savez_compressed(file, **maps, **{f"{k}_level": v for k, v in assigned_levels.items()},
                                centers_mm=centers, boundary_mm=bounds, numbering=numbering)
            reference_path = cache / "supervision" / f"{case}.npz"
            verified(reference_path, supervision_manifest[case]["supervision_sha256"])
            ref = arrays(reference_path)
            for key, points, truth, tol in zip(("center", "boundary"), (centers, bounds),
                                                (ref["centers_mm"], ref["boundary_mm"]), TOLERANCES, strict=True):
                errors, predicted, count = match(points, truth, tol)
                detection_rows.append({"case": case, "fold": fold["fold"], "head": key, "tolerance_mm": tol,
                                       "predicted": predicted, "qualified": count, "correct": len(errors),
                                       "sum_mm": sum(errors), "median_mm": float(np.median(errors)) if errors else "",
                                       "absolute_count_error": abs(predicted-count)})
            reference, _ = verified_arrays(historical / "stage1-model-b-v17-20261211/evaluation" / f"{case}.npz", "reference_sha256")
            base = dict(part=actor["part"], side=actor["side"])
            fixed = ref["fixed_index"]
            lumbar = reference["part"] < 3
            _, _, baseline = score(base, actor["levels"], fixed, reference)
            np.testing.assert_array_equal(reference["E0_vertex_index"], actor["vertex"])
            native_ref = {key: reference[f"E0_reference_{k}"] for key, k in
                          (("owner", "level"), ("part", "part"), ("side", "side"))}
            native_eligible = np.isin(native_ref["owner"], range(1, 6)) & np.isin(native_ref["part"], range(3))
            evaluated = (fixed >= 0) & lumbar
            v34_groups = np.where(actor["levels"] > 0, actor["levels"].astype(int) - 1, -1)
            group_arms = {"V34": (v34_groups, actor["levels"])}
            for name, group in maps.items():
                level = assigned_levels[name]
                group_arms[name] = (group, level)
                if name == "semantics":
                    group_arms["semantics_with_incumbent_fallback"] = (group, np.where(level > 0, level, actor["levels"]))
            for name, (group, level) in group_arms.items():
                _, fields, correct = score(base, level, fixed, reference)
                _, _, native_correct = score(base, level, np.arange(len(level)), native_ref)
                grouping = geometry_metrics(group[fixed[evaluated]], reference["owner"][evaluated])
                classification_rows.append({
                    "case": case, "fold": fold["fold"], "cohort": actor_manifest[case]["cohort"], "arm": name,
                    "lumbar_joint": int((correct & lumbar).sum()), "lumbar_den": int(lumbar.sum()),
                    "full_joint": int(correct.sum()), "full_den": len(correct), "v34_lumbar": int((baseline & lumbar).sum()),
                    "level_correct": int((fields[1] & lumbar).sum()), "native_joint": int((native_correct & native_eligible).sum()),
                    "native_den": int(native_eligible.sum()), "gained": int((correct & ~baseline & lumbar).sum()),
                    "damaged": int((baseline & ~correct & lumbar).sum()),
                    "matched_lumbar_abstained": int((level[fixed[evaluated]] <= 0).sum()),
                    "missing_vertebral_positions": int(5 - len(np.unique(level[(level > 0) & (actor["part"] < 3)]))),
                    "seconds_per_case_actor_and_eval": time.perf_counter()-start, **grouping})
    report = {name: bootstrap([r for r in classification_rows if r["arm"] == name])
              for name in sorted({r["arm"] for r in classification_rows})}
    detection = {}
    for head in ("center", "boundary"):
        rows = [r for r in detection_rows if r["head"] == head]
        totals = {key: sum(r[key] for r in rows) for key in ("predicted", "qualified", "correct", "sum_mm")}
        detection[head] = {**totals, "precision": totals["correct"]/max(1, totals["predicted"]),
                           "recall": totals["correct"]/max(1, totals["qualified"]),
                           "mean_matched_mm": totals["sum_mm"]/max(1, totals["correct"])}
    write_csv(output / "detection_per_anatomy.csv", detection_rows)
    write_csv(output / "structural_per_anatomy.csv", classification_rows)
    (output / "summary.json").write_text(json.dumps({"detection": detection, "fixed_domain": report}, indent=2) + "\n")
    print(json.dumps({"detection": detection, "fixed_domain": report}, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("cache", "predictions", "output", "historical"):
        parser.add_argument("--"+name, required=True, type=Path)
    args = parser.parse_args()
    run(args.cache, args.predictions, args.output, args.historical)
