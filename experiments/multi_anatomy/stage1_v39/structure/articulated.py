"""Exploratory two-body shape discriminator with archived independent-lane checks."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
from sklearn.metrics import roc_auc_score

from archives import digest, sealed
from views import independent_lanes, read_csv
from workflows.multi_anatomy.stage1_landmark_v141 import directories
from workflows.multi_anatomy.stage1_landmark_v151 import cohort
from workflows.multi_anatomy.stage1_landmark_v38_shape import PART_CODES, library
from workflows.multi_anatomy.v36_surface import A3, existing, nodes, public_pose


def shell_library(templates, cfg):
    result = []
    for item in templates:
        for angle in cfg["shape_rotation_deg"]:
            rotation = Rotation.from_euler("z", angle, degrees=True)
            xyz = rotation.apply(item["xyz"])
            normals = rotation.apply(item["normal"])
            parts = {part: xyz[item["part"] == native] for part, native in PART_CODES.items()}
            if min(map(len, parts.values())) < 3:
                continue
            result.append({
                "id": item["id"], "source": item["source"], "angle": angle, "xyz": xyz,
                "normal": normals, "parts": parts, "tree": {part: cKDTree(points) for part, points in parts.items()},
                "center": {part: np.mean(points, axis=0) for part, points in parts.items()},
            })
    return result


def sampled_endpoint(raw, pose, frames, selected):
    ids = np.flatnonzero(selected)
    first_frame, at = np.unique(frames[ids], return_index=True)
    if len(first_frame) < 4:
        return None
    # Retain physical views spread across their executed sequence, never random adjacent frames.
    keep = np.linspace(0, len(first_frame) - 1, min(len(first_frame), 32), dtype=int)
    ids = ids[at[keep]]
    axis = pose["basis"][frames[ids], :, 2]
    measured = raw["xyz_mm"][ids]
    depth = raw["pixel_row"][ids] * 0.5
    return measured, measured - depth[:, None] * axis, axis, depth


def fit_models(train, parts, shells, spacing):
    centers = [np.mean(view[0], axis=0) for view in train]
    singles = ([], [])
    same = None
    for shell in shells:
        delta = [center - shell["center"][part] for center, part in zip(centers, parts, strict=True)]
        shared = (delta[0] + delta[1]) / 2.0
        residual = [shell["tree"][part].query(view[0] - shared)[0] for part, view in zip(parts, train, strict=True)]
        same_cost = float(np.mean([np.median(values) for values in residual]))
        if same is None or same_cost < same[0]:
            same = same_cost, ((shell, shared),)
        for part, view, shift, options in zip(parts, train, delta, singles, strict=True):
            cost = float(np.median(shell["tree"][part].query(view[0] - shift)[0]))
            options.append((cost, shell, shift))
    adjacent = None
    for loss_a, first, x in sorted(singles[0], key=lambda item: item[0])[:12]:
        for loss_b, second, y in sorted(singles[1], key=lambda item: item[0])[:12]:
            separation = np.abs(x - y)
            if not 0.55 * spacing <= separation[0] <= 1.45 * spacing:
                continue
            if np.linalg.norm(separation[1:]) > 0.50 * spacing:
                continue
            regularizer = (0.25 * abs(separation[0] - spacing) + 0.15 * np.linalg.norm(separation[1:])
                           + 0.04 * abs(first["angle"] - second["angle"]))
            total = float(0.5 * (loss_a + loss_b) + regularizer)
            if adjacent is None or total < adjacent[0]:
                adjacent = total, ((first, x), (second, y))
    return same, adjacent


def first_depth(model, sample, cfg):
    cloud = np.concatenate([shell["xyz"] + shift for shell, shift in model])
    normal = np.concatenate([shell["normal"] for shell, _ in model])
    _, origins, axes, _ = sample
    relative = cloud[None, :, :] - origins[:, None, :]
    projected = np.einsum("nkj,nj->nk", relative, axes)
    lateral2 = np.einsum("nkj,nkj->nk", relative, relative) - projected ** 2
    valid = (projected > 0) & (lateral2 <= cfg["shape_ray_lateral_mm"] ** 2)
    valid &= (-axes @ normal.T) >= cfg["shape_ray_min_cosine"]
    return np.min(np.where(valid, projected, np.inf), axis=1)


def test_models(same, adjacent, held, cfg):
    measurements = np.concatenate([source[3] for source in held])
    depth = [np.concatenate([first_depth(model[1], source, cfg) for source in held])
             for model in (same, adjacent)]
    valid = np.isfinite(depth[0]) & np.isfinite(depth[1])
    if int(valid.sum()) < cfg["shape_min_check_rays"]:
        return None, int(valid.sum()), len(measurements)
    error = [float(np.median(np.abs(candidate[valid] - measurements[valid]))) for candidate in depth]
    return error[1] - error[0], int(valid.sum()), len(measurements)


def sign(scores):
    return None if not scores else float(np.mean(scores))


def public_fit(shared, historical, output):
    cfg_path = Path("experiments/multi_anatomy/stage1_model_b_v38/protocol.json")
    cfg = json.loads(cfg_path.read_text())
    endpoints_file = shared / "sonogym-v38" / "matched" / "endpoints.json"
    targets = defaultdict(list)
    for case, a, b in sealed(endpoints_file)["endpoint_ids"]:
        targets[case].append((a, b))
    support = read_csv(output / "lane_support.csv")
    prospective = {row["pair"] for row in support if row["bidirectional_qualified"] == "True"}
    donors = set(cfg["template_anatomies"])
    if donors & set(targets):
        raise ValueError("Fitting-only shape library overlaps archived comparison anatomies")
    if len(prospective) < 4 or len({pair.split("/")[0] for pair in prospective}) < 2:
        return {"status": "INSUFFICIENT_LANE_SUPPORT", "eligible_endpoints": len(prospective), "pairs": []}
    dataset = sealed(historical / A3 / "dataset.json")["cases"]
    templates, hashes = library(historical, dataset, cfg["template_anatomies"], cfg)
    shells = shell_library(templates, cfg)
    results = []
    for case, pairs in sorted(targets.items()):
        pairs = [(a, b) for a, b in pairs if f"{case}/{a}-{b}" in prospective]
        if not pairs:
            continue
        pose, _ = public_pose(historical, case, {"cases": dataset})
        base, pred, actor, (raw, _, mapping, frame, _, member), _ = existing(historical, shared, case, pose)
        poses, _, _ = independent_lanes(pose)
        observed = np.where(mapping >= 0, member[mapping.clip(0)], -1)
        groups = nodes(base, pred)
        role, stage = cohort(actor["stage"])
        prior = sealed(directories(historical, role, stage)[1] / "S2/configuration.json")["prior"]["prior"]
        for a, b in pairs:
            use = [np.stack([
                (observed == endpoint) & (raw["score"] >= 0.50) & (poses[frame] == partition)
                for partition in range(2)
            ]) for endpoint in (a, b)]
            samples = [[sampled_endpoint(raw, pose, frame, selected) for selected in endpoint] for endpoint in use]
            parts = [groups[endpoint]["part"] for endpoint in (a, b)]
            fit_scores, held_scores, counts = [], [], []
            for direction in range(2):
                train = [endpoint[direction] for endpoint in samples]
                test = [endpoint[1 - direction] for endpoint in samples]
                if any(item is None for item in train + test):
                    continue
                same, adjacent = fit_models(train, parts, shells, prior["spacing"])
                if same is None or adjacent is None:
                    counts.append({"fit_direction": direction, "fitted_both": False})
                    continue
                fit_scores.append(adjacent[0] - same[0])
                margin, ray_count, ray_total = test_models(same, adjacent, test, cfg)
                counts.append({"fit_direction": direction, "fitted_both": True, "common_rays": ray_count,
                               "total_rays": ray_total, "test_margin_mm": margin})
                if margin is not None:
                    held_scores.append(margin)
            results.append({"anatomy": case, "pair": f"{case}/{a}-{b}", "train_margin": sign(fit_scores),
                            "test_margin": sign(held_scores), "directions": counts})
    return {"status": "COMPLETED", "eligible_endpoints": len(prospective), "pairs": results,
            "shape_donors": hashes, "shape_shells": len(shells), "endpoint_sha256": digest(endpoints_file),
            "config_sha256": digest(cfg_path)}


def score_panel(actor_file, shared, output):
    actor = json.loads(actor_file.read_text())
    matched = {row["pair"]: row for row in read_csv(shared / "sonogym-v38" / "matched" / "pairs.csv")}
    rows = []
    for row in actor["pairs"]:
        reference = matched[row["pair"]]
        fields = ("longitudinal_distance", "G1_E2_score", "semantic_surface", "visible_surface")
        rows.append({
            "anatomy": row["anatomy"], "pair": row["pair"], "reference": int(reference["reference"]),
            **{key: float(reference[key]) if reference[key] else None for key in fields},
            "articulated_fit": row["train_margin"], "articulated_held_view": row["test_margin"],
            "held_directions": sum(direction.get("test_margin_mm") is not None for direction in row["directions"]),
            "held_common_rays": sum(direction.get("common_rays", 0) for direction in row["directions"]),
        })
    summary = {"status": actor["status"], "eligible_endpoints": actor["eligible_endpoints"],
               "actor_sha256": digest(actor_file), "metrics": {}}
    if rows:
        with (output / "articulation_pairs.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        common = [row for row in rows if row["articulated_held_view"] is not None]
        for key in (*fields, "articulated_fit", "articulated_held_view"):
            use = [row for row in common if row[key] is not None]
            labels = [row["reference"] for row in use]
            summary["metrics"][key] = {
                "pairs": len(use), "same": sum(labels), "anatomies": len({row["anatomy"] for row in use}),
                "auc": float(roc_auc_score(labels, [row[key] for row in use])) if len(set(labels)) == 2 else None,
                "signed_accuracy": float(np.mean([(row[key] > 0.0) == bool(row["reference"]) for row in use])) if use else None,
            }
    (output / "articulation_summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    print(summary, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shared", required=True, type=Path)
    parser.add_argument("--historical-root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    actor = public_fit(args.shared, args.historical_root, args.output)
    target = args.output / "articulation_actor.json"
    target.write_text(json.dumps(actor, indent=2, sort_keys=True) + "\n")
    score_panel(target, args.shared, args.output)
