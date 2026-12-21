"""Replay frozen V3 measured geometry and labels through its fixed-domain scorer."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

TOLERANCE_MM = 2.0
SEED = 390001
RESAMPLES = 10_000
FIELDS = ("semantic", "level", "side")


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest() if hasattr(hashlib, "file_digest") else hash_stream(stream)


def hash_stream(stream):
    digest = hashlib.sha256()
    for block in iter(lambda: stream.read(1024 * 1024), b""):
        digest.update(block)
    return digest.hexdigest()


def sealed_json(path):
    expected = path.with_suffix(".sha256").read_text().split()[0]
    if sha256(path) != expected:
        raise ValueError(f"Invalid receipt for {path}")
    return json.loads(path.read_text())


def archived_arrays(path, digest):
    if sha256(path) != digest:
        raise ValueError(f"Invalid archive hash for {path}")
    with np.load(path, allow_pickle=False) as arrays:
        return dict(arrays)


def prediction(root, arm, anatomy):
    path = root / "pipeline" / arm / anatomy
    actor = sealed_json(path / "actor.json")
    return actor, archived_arrays(path / "prediction.npz", actor["sha256"])


def correspondence(points, reference):
    distance, index = cKDTree(points).query(reference["xyz"])
    return np.where(distance <= TOLERANCE_MM, index, -1)


def fixed_correct(mapping, pred, reference):
    at = np.maximum(mapping, 0)
    part = pred["semantic"][at]
    side = np.where(part == 2, 2, pred["side"][at])
    return (
        (mapping >= 0)
        & (part == reference["part"])
        & ((pred["level"][at] == reference["owner"]) | (part == 3))
        & ((side == reference["side"]) | (part == 3))
    )


def partition_change(old, new):
    """Count original vertices outside their largest reciprocal cluster overlap."""
    shared = (old >= 0) & (new >= 0)
    labels, counts = np.unique(np.column_stack((old[shared], new[shared])), axis=0,
                               return_counts=True)
    size = {(a, b): int(c) for (a, b), c in zip(labels, counts)}
    old_max = {}
    new_max = {}
    for (a, b), count in size.items():
        old_max[a] = max(old_max.get(a, 0), count)
        new_max[b] = max(new_max.get(b, 0), count)
    reciprocal = sum(count for (a, b), count in size.items()
                     if count == old_max[a] == new_max[b])
    return int(shared.sum() - reciprocal + ((old >= 0) != (new >= 0)).sum())


def propagation(old, new, old_actor, new_actor):
    n = len(old["xyz_mm"])
    np.testing.assert_array_equal(old["xyz_mm"], new["xyz_mm"][:n])
    np.testing.assert_array_equal(old["vertex_index"], new["vertex_index"][:n])
    raw_count = len(old["raw_to_fused"])
    np.testing.assert_array_equal(old["raw_to_fused"], new["raw_to_fused"][:raw_count])
    before = old_actor["numbering"]["anchor"]
    after = new_actor["numbering"]["anchor"]
    shift = None
    if before["valid"] and after["valid"]:
        shift = float(np.linalg.norm(np.asarray(before["anchor_xyz"]) - after["anchor_xyz"]))
    # This is a diagnostic 16-neighbor graph, including the query vertex itself.
    # It does not stand in for the network's dynamic feature-space graph.
    same_query = old["xyz_mm"]
    _, near_old = cKDTree(old["xyz_mm"]).query(same_query, k=16)
    _, near_new = cKDTree(new["xyz_mm"]).query(same_query, k=16)
    graph_change = np.any(np.sort(near_old, axis=1) != np.sort(near_new, axis=1), axis=1)
    probability_shift = np.abs(old["probability"] - new["probability"][:n])
    embedding_shift = np.linalg.norm(old["embedding"] - new["embedding"][:n], axis=1)
    return {
        "original_vertices": n,
        "added_vertices": len(new["xyz_mm"]) - n,
        "original_raw_returns": raw_count,
        "added_raw_returns": len(new["raw_to_fused"]) - raw_count,
        "original_reassigned_voxels": 0,
        "original_changed_16nn": int(graph_change.sum()),
        "original_changed_clusters": partition_change(old["membership"], new["membership"][:n]),
        "median_probability_absolute_change": float(np.median(probability_shift)),
        "median_embedding_l2_change": float(np.median(embedding_shift)),
        "changed_original_semantic": int((old["semantic"] != new["semantic"][:n]).sum()),
        "changed_original_level": int((old["level"] != new["level"][:n]).sum()),
        "changed_original_side": int((old["side"] != new["side"][:n]).sum()),
        "anchor_before_valid": before["valid"],
        "anchor_after_valid": after["valid"],
        "anchor_displacement_mm": shift,
        "edge_count_before": len(old_actor["edges"]),
        "edge_count_after": len(new_actor["edges"]),
        "candidate_count_before": len(old_actor["inventory"]),
        "candidate_count_after": len(new_actor["inventory"]),
        "selected_candidate_before": old_actor["selected_id"],
        "selected_candidate_after": new_actor["selected_id"],
    }


def counterfactuals(old, add):
    n = len(old["xyz_mm"])
    original = {field: add[field][:n] for field in FIELDS}
    append = {field: np.concatenate((old[field], add[field][n:])) for field in FIELDS}
    unlabelled = {field: np.concatenate((old[field], np.full(len(add[field]) - n, -1)))
                  for field in FIELDS}
    out = {
        "E4_geometry_only_new_unresolved": ("E4", unlabelled),
        "E4_labels_on_original_geometry": ("E0", original),
        "E4_persistent_overlay": ("E4", append),
    }
    for field in FIELDS:
        out[f"E4_original_{field}_only"] = ("E0", {**old, field: original[field]})
    return out


def save_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def score_row(anatomy, cohort, arm, domain, mask, matched, correct, old_match, old_correct):
    joint = correct & mask
    previous = old_correct & mask
    shared = old_match & matched & mask
    return {"anatomy": anatomy, "cohort": cohort, "arm": arm, "domain": domain,
            "denominator": int(mask.sum()), "matched": int((matched & mask).sum()),
            "joint": int(joint.sum()), "gain": int((joint & ~previous).sum()),
            "damage": int((previous & ~joint).sum()),
            "shared_baseline_correct": int((previous & shared).sum()),
            "shared_damage": int((previous & shared & ~joint).sum())}


def report_stats(rows):
    grouped = {}
    for row in rows:
        for cohort in (row["cohort"], "all"):
            key = (cohort, row["arm"], row["domain"])
            grouped.setdefault(key, []).append(row)
    result = []
    for (cohort, arm, domain), items in sorted(grouped.items()):
        baseline = {row["anatomy"]: row["joint"] for row in grouped[cohort, "E0", domain]}
        denominator = np.array([row["denominator"] for row in items])
        joints = np.array([row["joint"] for row in items])
        gains = np.array([row["gain"] - row["damage"] for row in items])
        old = np.array([baseline[row["anatomy"]] for row in items])
        assert np.array_equal(joints - old, gains)
        rng = np.random.default_rng(SEED)
        draws = rng.integers(len(items), size=(RESAMPLES, len(items)))
        low, high = np.quantile(100. * gains[draws].sum(axis=1) / denominator[draws].sum(axis=1),
                                (0.025, 0.975))
        acc = 100. * joints / denominator
        shared_den = sum(row["shared_baseline_correct"] for row in items)
        shared_damage = sum(row["shared_damage"] for row in items)
        result.append({
            "cohort": cohort, "arm": arm, "domain": domain, "anatomies": len(items),
            "denominator": int(denominator.sum()), "joint": int(joints.sum()),
            "matched": sum(row["matched"] for row in items),
            "gained": sum(row["gain"] for row in items),
            "damaged": sum(row["damage"] for row in items),
            "delta_pp": float(100. * gains.sum() / denominator.sum()),
            "ci95_lower_pp": float(low), "ci95_upper_pp": float(high),
            "macro": float(acc.mean()), "median": float(np.median(acc)),
            "lower_quartile": float(np.quantile(acc, 0.25)),
            "weakest_quartile": float(np.sort(acc)[:max(1, len(items) // 4)].mean()),
            "worst": float(acc.min()), "improved": int((gains > 0).sum()),
            "deteriorated": int((gains < 0).sum()),
            "below_20_pct": int((acc < 20).sum()),
            "shared_preservation_pct": 100. * (1. - shared_damage / shared_den),
        })
    return result


def main(root, output):
    rows, audit = [], []
    for receipt_path in sorted((root / "evaluation").glob("s*.json")):
        anatomy = receipt_path.stem
        evaluation = sealed_json(receipt_path)
        reference = archived_arrays(receipt_path.with_suffix(".npz"), evaluation["reference_sha256"])
        cohort = evaluation["cohort"]
        archives = {arm: prediction(root, arm, anatomy) for arm in ("E0", "E1", "E4")}
        mapping = {
            arm: correspondence(pred["xyz_mm"], reference)
            for arm, (_, pred) in archives.items()
        }
        labels = {arm: (arm, pred) for arm, (_, pred) in archives.items()}
        old_actor, old = archives["E0"]
        add_actor, add = archives["E4"]
        labels.update(counterfactuals(old, add))
        original = reference["E0_fixed_correct"]
        domains = {"full": np.ones(len(original), dtype=bool), "lumbar": reference["part"] < 3}
        for arm, (geometry, pred) in labels.items():
            indices = mapping[geometry]
            correct = fixed_correct(indices, pred, reference)
            if arm in archives:
                np.testing.assert_array_equal(indices, reference[f"{arm}_fixed_index"])
                np.testing.assert_array_equal(correct, reference[f"{arm}_fixed_correct"])
            for domain, mask in domains.items():
                rows.append(score_row(anatomy, cohort, arm, domain, mask, indices >= 0,
                                      correct, mapping["E0"] >= 0, original))
        row = {"anatomy": anatomy, "cohort": cohort, **propagation(old, add, old_actor, add_actor)}
        for arm in ("MA0", "A2", "A4"):
            recon = evaluation["reconstruction"][arm]
            for metric in ("outliers_5", "points"):
                row[f"{arm}_{metric}"] = recon["3d"][metric]
            row[f"{arm}_qualified_lumbar_coverage"] = recon["3d"]["lumbar_echo"]["within_2"]
        audit.append(row)
    assert len(audit) == 44
    output.mkdir(parents=True, exist_ok=True)
    save_csv(output / "per_anatomy.csv", rows)
    save_csv(output / "propagation.csv", audit)
    save_csv(output / "summary.csv", report_stats(rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    main(args.archive, args.output)
