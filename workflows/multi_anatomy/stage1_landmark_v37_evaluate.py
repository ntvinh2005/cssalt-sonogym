"""Summarize sealed V37 pilot outputs on matched pairs and fixed bins."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import average_precision_score, roc_auc_score

from run_stage1_confirmation import file_sha256, read_json
from .stage1_landmark_v6_data import check, sealed
from .stage1_landmark_v19_evaluate import write_csv
from .stage1_landmark_v29_evaluate import reference
from .stage1_landmark_v29_metrics import compare_fixed, fields
from .stage1_landmark_v31_evaluate import fixed_index
from .stage1_landmark_v37_audit import SPEC
from .stage1_landmark_v37_train import partition
from .stage1_landmark_v151 import load_stage
from .stage1_landmark_v81_data import receipt
from .stage1_landmark_v92_evaluate import npz


def read(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def comparisons(rows):
    groups = defaultdict(list)
    for r in rows:
        groups[r["anatomy"], r["part_pair"]].append(r)
    for family in groups.values():
        same = [r for r in family if r["same"] == "1"]
        adjacent = [r for r in family if r["same"] == "0"]
        if not same or not adjacent:
            continue
        a = np.array([float(r["distance_mm"]) for r in same])
        b = np.array([float(r["distance_mm"]) for r in adjacent])
        dist = np.abs(a[:, None] - b)
        i, j = linear_sum_assignment(np.where(dist <= 4., dist, 1000.))
        yield from ((same[x], adjacent[y]) for x, y in zip(i, j) if dist[x, y] <= 4.)


def pair_stats(rows):
    methods = defaultdict(list)
    for row in rows:
        methods[row["representation"]].append(row)
    result = []
    rng = np.random.default_rng(37)
    for arm, all_rows in sorted(methods.items()):
        for scope, source in (("all", all_rows), ("E2_common", [r for r in all_rows if r["e2_same"]]),
                              ("E2_absent", [r for r in all_rows if not r["e2_same"]])):
            both = list(comparisons(source))
            for tag, data in (("all_distances", source), ("matched_4mm", [r for ab in both for r in ab])):
                for family in ["all", *sorted({r["part_pair"] for r in data})]:
                    subset = [r for r in data if family == "all" or r["part_pair"] == family]
                    positives = sum(int(r["same"]) for r in subset)
                    if not 0 < positives < len(subset):
                        continue
                    for score, sign in (("embedding_distance", -1), ("distance_mm", -1),
                                        ("longitudinal_mm", -1), ("e2_same", 1)):
                        selected = [r for r in subset if r[score] != ""]
                        truth = [int(r["same"]) for r in selected]
                        if len(set(truth)) < 2:
                            continue
                        value = [sign * float(r[score]) for r in selected]
                        grouped = defaultdict(list)
                        for r in selected:
                            grouped[r["anatomy"]].append(r)
                        auc = []
                        for anatomy in grouped.values():
                            labels = [int(r["same"]) for r in anatomy]
                            if len(set(labels)) == 2:
                                auc.append(roc_auc_score(labels, [sign * float(r[score]) for r in anatomy]))
                        interval = np.quantile(rng.choice(auc, (5000, len(auc)), replace=True).mean(axis=1),
                                               [.025, .975]) if auc else [None, None]
                        result.append({"arm": arm, "support": scope, "match": tag, "part_pair": family,
                                       "score": score, "n": len(truth), "positive": sum(truth),
                                       "anatomies": len(grouped), "within_anatomy_auc": float(np.mean(auc)) if auc else None,
                                       "within_anatomy_auc_lower": interval[0], "within_anatomy_auc_upper": interval[1],
                                       "auc": roc_auc_score(truth, value), "ap": average_precision_score(truth, value)})
    return result


def cluster_translation(index, pred, arm, truth):
    """Reference-optimal independent group translation with original fallback for unresolved points."""
    level = pred[f"{arm}_level"].copy()
    groups = pred[f"{arm}_groups"]
    seen, _, _, parts, lumbar, joint = compare_fixed(index, fields(pred["part"], level, pred["side"]), truth)
    qualifying = seen & parts[:, 0] & parts[:, 2] & lumbar
    for group in np.unique(groups[groups >= 0]):
        same = groups[index[qualifying]] == group
        counts = np.bincount(truth["owner"][qualifying][same], minlength=6)
        if counts[1:].any():
            level[groups == group] = counts[1:].argmax() + 1
    _, _, _, _, _, mapped = compare_fixed(index, fields(pred["part"], level, pred["side"]), truth)
    return int((mapped & lumbar).sum()), int((joint & lumbar).sum()), int((lumbar & qualifying).sum())


def recover_seal(out, v17, lock):
    """Verify retained pilot arrays and recover file hashes from the original job output."""
    pilot = out / "pilot"
    sources = sealed(pilot / "predictions_lock.json")
    recovered = {}
    cfg = read_json(SPEC)
    fold = cfg["pilot_fold"]
    prior = load_stage(v17.parent, fold)[4]["prior"]
    arms = list(lock["arms"])
    for role in ("inner", "held"):
        for case in lock["split"][role]:
            source = sources[case]
            parent = out.parent / "sonogym-v31" / "actors" / role / fold / case
            archived = sealed(parent / "B0-12.json")
            check(parent / "B0-12.npz", source["s1"])
            stage = npz(parent / "B0-12.npz")
            upstream = Path(archived["actor_source"])
            check(upstream / "actor.json", source["actor"])
            card = sealed(upstream / "actor.json")
            upstream_prediction = source.get("upstream_prediction", source["prediction"])
            if upstream_prediction != card["sha256"]:
                raise ValueError("Upstream hash differs from the archived E3 actor")
            check(upstream / "prediction.npz", upstream_prediction)
            original = npz(upstream / "prediction.npz")
            file = pilot / "predictions" / f"{role}-{case}.npz"
            data = npz(file)
            for k, v in (("xyz_mm", "xyz_mm"), ("vertex", "vertex_index"), ("part", "semantic"),
                         ("membership", "membership"), ("B0_level", "level")):
                np.testing.assert_array_equal(data[k], original[v])
            np.testing.assert_array_equal(data["side"], stage["S1"])
            for arm in arms:
                remap, level, _ = partition({"card": card, "pred": original, "cfg": cfg, "prior": prior},
                                            arm, data[f"{arm}_vector"], lock["arms"][arm]["threshold"])
                np.testing.assert_array_equal(data[f"{arm}_level"], level)
                np.testing.assert_array_equal(data[f"{arm}_groups"],
                                              [remap.get(int(i), -1) for i in original["membership"]])
            digest = file_sha256(file)
            if "upstream_prediction" in source and digest != source["prediction"]:
                raise ValueError("Sealed pilot array hash differs")
            recovered[case] = {**source, "prediction": digest, "upstream_prediction": upstream_prediction}
    receipt(pilot / "predictions_replay_lock.json", recovered)
    return recovered


def summarize(out, v17):
    pilot = out / "pilot"
    lock = sealed(pilot / "selection_lock.json")
    sources = recover_seal(out, v17, lock)
    fixed = read(pilot / "fixed_output.csv")
    grouping = read(pilot / "grouping.csv")
    pairs = read(pilot / "pair_predictions.csv")
    summaries = []
    oracle = []
    arms = list(lock["arms"])
    rng = np.random.default_rng(37)
    for scope in ("inner", "held"):
        baseline = {r["anatomy"]: int(r["joint"]) for r in fixed if r["scope"] == scope and r["arm"] == "B0"}
        for case in lock["split"][scope]:
            file = pilot / "predictions" / f"{scope}-{case}.npz"
            check(file, sources[case]["prediction"])
            pred = npz(file)
            ref, _ = reference(v17, case)
            ix = fixed_index(pred["xyz_mm"], ref)
            for arm in arms:
                cap, actual, part_side = cluster_translation(ix, pred, arm, ref)
                oracle.append({"arm": arm, "scope": scope, "anatomy": case, "best_per_group_level": cap,
                               "actual": actual, "part_side": part_side,
                               "local_predicted_raw_groups": len(np.unique(pred[f"{arm}_groups"][pred[f"{arm}_groups"] >= 0]))})
        for arm in [*arms, "V34"]:
            g = [r for r in grouping if r["arm"] == arm and r["scope"] == scope]
            f = [r for r in fixed if r["arm"] == arm and r["scope"] == scope]
            p = [r for r in pairs if r["representation"] == f"{arm}_{scope}"]
            o = [r for r in oracle if r["arm"] == arm and r["scope"] == scope]
            accuracy = np.array([int(r["joint"]) / int(r["lumbar_den"]) for r in f])
            paired = np.array([int(r["joint"]) - baseline[r["anatomy"]] for r in f])
            low, high = np.quantile(rng.choice(paired, (10000, len(paired)), replace=True).sum(axis=1), [.025, .975])
            row = {"scope": scope, "arm": arm, "joint_macro": float(accuracy.mean()),
                   "worst": float(accuracy.min()), "q25": float(np.quantile(accuracy, .25)),
                   "above_90": int((accuracy > .90).sum()), "below_20": int((accuracy < .20).sum()),
                   "net_vs_B0_low": low, "net_vs_B0_high": high,
                   "iou50": sum(int(r["iou50"]) for r in g), "iou75": sum(int(r["iou75"]) for r in g),
                   "references": sum(int(r["truth"]) for r in g), "predicted": sum(int(r["predicted"]) for r in g),
                   "clusters_translated": sum(int(r["absolute_clusters"]) for r in g),
                   "oracle_per_group": sum(r["best_per_group_level"] for r in o) if o else None,
                   "part_side_ceiling": sum(r["part_side"] for r in o) if o else None}
            for k in ["joint", "full_joint", "lumbar_den", "full_den", "level",
                      *[k for k in f[0] if k.endswith(("_new", "_lost", "_prior_shared", "_lost_shared", "_lost_off_support"))]]:
                row[k] = sum(int(r[k]) for r in f if r.get(k)) if any(r.get(k) for r in f) else None
            row["same_pairs"] = sum(int(r["same"]) for r in p)
            row["adjacent_pairs"] = len(p) - row["same_pairs"]
            row["same_connected"] = sum(int(r["same"]) * int(r["group_association"]) for r in p)
            row["adjacent_connected"] = sum((1 - int(r["same"])) * int(r["group_association"]) for r in p)
            for k in ("mean_matched_iou", "pq50", "ari", "center_median_error_mm", "vote_dispersion_mm"):
                values = [float(r[k]) for r in g if r.get(k)]
                row[k] = float(np.mean(values)) if values else None
            for k in ("merges", "fragments", "unassigned", "sacrum_contamination"):
                row[k] = sum(int(r[k]) for r in g)
            summaries.append(row)
    write_csv(pilot / "summary.csv", summaries)
    write_csv(pilot / "oracle_predicted_groups.csv", oracle)
    write_csv(pilot / "matched_pairs_summary.csv", pair_stats(pairs))
    receipt(pilot / "decision.json", {"selected_on_inner": lock["selected"], "expanded_training": False,
            "incumbent": "V34", "predicted_group_oracle": "evaluator-only, independent group assignment",
            "scope": "fold-0 only", "promotion": False})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("v17", type=Path)
    args = p.parse_args()
    summarize(args.out, args.v17)
