"""Build measured node evidence and score all sealed R2 candidates before evaluation."""

import argparse
import os
from functools import lru_cache
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
import torch

from run_stage1_confirmation import file_sha256, read_json
from .stage1_landmark_v6_data import check, sealed
from .stage1_landmark_v11_model import JointAnatomicalModel, V9, centered, geometry
from .stage1_landmark_v13_rules import positions
from .stage1_landmark_v138_run import config
from .stage1_landmark_v164_actor import point_labels, point_signature
from .stage1_landmark_v17_actor import fold_for
from .stage1_landmark_v17_data import V3, measured
from .stage1_landmark_v18 import PROTOCOL as V18, inputs, map_from, parameter_source
from .stage1_landmark_v19_factors import ARMS, Factors, disagreement, node_reliability
from .stage1_landmark_v81_data import receipt
from .stage1_landmark_v92_evaluate import npz


PROTOCOL = Path("experiments/multi_anatomy/stage1_model_b_v19/protocol.json")


@lru_cache(maxsize=5)
def model_at(path, digest, device):
    check(path, digest)
    model = JointAnatomicalModel().to(device).eval()
    model.load_state_dict(torch.load(path, map_location=device, weights_only=True))
    return model


@torch.inference_mode()
def neural_features(checkpoint, digest, pred, plan, device="cpu"):
    model = model_at(checkpoint, digest, device)
    cloud = pred["xyz_mm"]
    values = model.r2.features(*geometry(cloud, torch.device(device)))
    probability = model.r2.out(values).softmax(-1)
    embedding = model.embed(torch.from_numpy(centered(cloud, read_json(V9))).to(device), values, probability, None)
    numerics = {}
    compatible = True
    for field, value in (("probability", probability.cpu().numpy()), ("embedding", embedding.cpu().numpy())):
        reference = pred[field]
        if value.shape != reference.shape or not np.isfinite(value).all():
            raise ValueError(f"Malformed deterministic replay {field}")
        error = np.abs(value - reference)
        good = np.allclose(value, reference, **plan["neural_check"])
        compatible &= good
        numerics[field] = {"max_abs": float(error.max()), "mean_abs": float(error.mean()),
                           "p99_abs": float(np.quantile(error, .99)), "within_tolerance": good}
    numerics["argmax_changes"] = int((probability.cpu().numpy().argmax(1) != pred["probability"].argmax(1)).sum())
    if values.shape != (len(cloud), 56):
        raise ValueError("Expected the existing 56-dimensional pre-head representation")
    numerics["available"] = bool(compatible)
    return (values.cpu().numpy() if compatible else None), numerics


def observation_data(root, sid, source, case, raw, plan):
    supervision = root / V3 / "supervision" / sid
    # Deliberately load only the measured pose and image correspondence arrays.
    rays_path = supervision / "rays.npz"
    images_path = supervision / "images.npy"
    check(rays_path, case["files"]["rays.npz"])
    check(images_path, case["files"]["images.npy"])
    with np.load(rays_path, allow_pickle=False) as f:
        pose = {k: f[k] for k in ("frame", "image_sha256", "origin", "basis", "lane")}
    columns_path = source / "columns.npz"
    check(columns_path, sealed(source / "actor.json")["files"]["columns.npz"])
    columns = npz(columns_path)
    for k in ("frame", "image_sha256"):
        np.testing.assert_array_equal(columns[k], pose[k])
    frame_index = {int(frame): k for k, frame in enumerate(pose["frame"])}
    fr = np.array([frame_index[frame] for frame in raw["frame"]])
    row, col = raw["pixel_row"].astype(int), raw["pixel_col"].astype(int)
    np.testing.assert_array_equal(raw["lane"], pose["lane"][fr])
    np.testing.assert_array_equal(row, columns["row"][fr, col])
    np.testing.assert_array_equal(raw["score"], columns["confidence"][fr, col])
    images = np.load(images_path, mmap_mode="r", allow_pickle=False)
    signal = images[fr, 0, row, col].astype(np.float32)
    offset = plan["observation"]["contrast_half_window_px"]
    neighbors = (row >= offset) & (row < images.shape[-2] - offset)
    shadow = np.full(len(fr), np.nan, dtype=np.float32)
    contrast = shadow.copy()
    f, z, x = fr[neighbors], row[neighbors], col[neighbors]
    before = images[f, 0, z - offset, x].astype(np.float32)
    after = images[f, 0, z + offset, x].astype(np.float32)
    contrast[neighbors] = signal[neighbors] - (before + after) / 2
    shadow[neighbors] = before - after
    # A pose cell combines origin and beam direction. It is a coarse diversity indicator.
    pos_bin = np.floor(pose["origin"] / plan["observation"]["view_position_mm"]).astype(int)
    step = np.deg2rad(plan["observation"]["view_angle_deg"])
    rotation = pose["basis"]
    beam = rotation[:, :, 2]
    azimuth = np.arctan2(beam[:, 1], beam[:, 0])
    elevation = np.arcsin(np.clip(beam[:, 2], -1, 1))
    angle_bin = np.floor(np.column_stack((azimuth + np.pi, elevation + np.pi / 2)) / step).astype(int)
    _, views = np.unique(np.column_stack((pos_bin, angle_bin)), axis=0, return_inverse=True)
    return {"frames": fr, "views": views[fr], "origins": pose["origin"], "directions": beam,
            "contrast": contrast, "shadow_proxy": shadow, "intensity": signal,
            "confidence_margin_none": raw["score"] - columns["none"][fr, col],
            "inputs": {str(p): file_sha256(p) for p in (rays_path, images_path, columns_path)}}


def distribution(values):
    valid = values[np.isfinite(values)]
    return {"n": int(len(valid)), "quantiles_10_50_90": np.quantile(valid, (.1, .5, .9)) if len(valid) else None}


def fragments(xyz, radius):
    pairs = cKDTree(xyz).query_pairs(radius, output_type="ndarray")
    graph = coo_matrix((np.ones(len(pairs)), pairs.T), shape=(len(xyz), len(xyz)))
    _, part = connected_components(graph, directed=False)
    return part


def cluster_evidence(nodes, pred, raw, mapping, observations, shared, plan):
    full = {}
    xyz_all = positions(pred["xyz_mm"], config()[1])
    for i, node in nodes.items():
        idx = np.asarray(node["vertices"])
        if not len(idx) or not np.all(pred["membership"][idx] == i):
            raise ValueError(f"Invalid measured membership for {i}")
        xyz = xyz_all[idx]
        prob, emb = pred["probability"][idx], pred["embedding"][idx]
        median = np.median(xyz, axis=0)
        qs = np.quantile(xyz, (.1, .5, .9), axis=0)
        discrete = np.floor(xyz / plan["geometry"]["voxel_mm"]).astype(int)
        clusters = fragments(xyz, plan["geometry"]["fragment_radius_mm"])
        sizes = np.bincount(clusters)
        centered_emb = emb - np.median(emb, axis=0)
        dispersion = float(np.median(np.linalg.norm(centered_emb, axis=1)))
        margin = np.diff(np.sort(prob, axis=1)[:, -2:], axis=1).ravel()
        disagrees = pred["semantic"][idx] != node["part"]
        cov = np.cov(xyz.T) if len(idx) >= plan["geometry"]["minimum_axes_points"] else None
        eig, axes = (np.linalg.eigh(cov) if cov is not None else (None, None))
        support = np.flatnonzero(np.isin(mapping, idx))
        ff = np.unique(observations["frames"][support])
        orig = observations["origins"][ff]
        beam = observations["directions"][ff]
        lane_support = {}
        for lane in np.unique(raw["lane"][support]):
            take = support[raw["lane"][support] == lane]
            unique_points = np.unique(mapping[take])
            location = xyz_all[unique_points]
            lane_support[int(lane)] = {"frames": len(np.unique(raw["frame"][take])),
                                       "center_mm": np.median(location, axis=0),
                                       "extent_mm": np.diff(np.quantile(location, (.1, .9), axis=0), axis=0)[0],
                                       "physical_points": len(unique_points)}
        acoustic = {k: distribution(observations[k][support]) for k in
                    ("contrast", "shadow_proxy", "intensity", "confidence_margin_none")}
        acoustic.update(confidence=distribution(raw["score"][support]),
                        depth_mm=distribution(raw["pixel_row"][support] * .5),
                        depth_uncertainty=None, surface_peak_margin=None)
        reliable = node_reliability(np.median(margin), dispersion, sizes.max() / len(idx))
        normal = axes[:, 0] if eig is not None and eig[1] > 1e-8 and eig[0] / eig[1] < .25 else None
        y = shared[idx] if shared is not None else None
        full[i] = {
            "part": node["part"], "track": node["track"], "point_count": len(idx),
            "legacy_reliability": node["reliability"], "reliability": reliable,
            "center_uncertainty_mm": float(np.linalg.norm(qs[2] - qs[0]) / np.sqrt(len(np.unique(discrete, axis=0)))),
            "semantic": {"mean": prob.mean(0), "median": np.median(prob, axis=0),
                         "quantiles_10_90": np.quantile(prob, (.1, .9), axis=0),
                         "entropy": float(np.mean(-np.sum(prob * np.log(np.maximum(prob, 1e-12)), axis=1))),
                         "median_margin": float(np.median(margin)), "dominant_agreement": float(1 - disagrees.mean()),
                         "disagreement_bins": np.unique(discrete[disagrees], axis=0)},
            "instance": {"center": np.median(emb, axis=0), "covariance": np.cov(emb.T) if len(idx) > 1 else None,
                         "median_distance": dispersion, "fragment_sizes": sizes,
                         "fragment_embeddings": [np.median(emb[clusters == k], axis=0)
                                                 for k, n in enumerate(sizes) if n >= 3]},
            "geometry": {"center_mm": median, "quantiles_mm": qs, "extent_mm": qs[2] - qs[0],
                         "covariance": cov, "principal_axes": axes if eig is not None and eig[1] > 1e-8 else None,
                         "eigenvalue_ratios": eig / eig.sum() if eig is not None and eig.sum() > 1e-8 else None,
                         "occupied_bins": int(len(np.unique(discrete, axis=0))),
                         "density_points_mm3": node["density_points_mm3"], "surface_normal_proxy": normal,
                         "curvature": None},
            "neural_168": np.concatenate((y.mean(0), y.max(0), y.std(0))) if y is not None else None,
            "acoustic": acoustic,
            "observation": {"raw_points": len(support), "frames": raw["frame"][support].tolist()
                            if len(support) < 3 else np.unique(raw["frame"][support]),
                            "pose_cells": int(len(np.unique(observations["views"][support]))),
                            "lane_support": lane_support, "origin_quantiles_mm": np.quantile(orig, (.1, .5, .9), axis=0),
                            "axis_quantiles": np.quantile(beam, (.1, .5, .9), axis=0),
                            "origin_span_mm": float(np.linalg.norm(np.ptp(orig, axis=0))),
                            "observation_support_mm": np.ptp(raw["xyz_mm"][support], axis=0)}}
    for i, row in full.items():
        near = [j for j in full if j != i and row["part"] == full[j]["part"]]
        if near:
            other = min(near, key=lambda j: np.linalg.norm(row["geometry"]["center_mm"] -
                                                         full[j]["geometry"]["center_mm"]))
            row["instance"]["nearby_cluster"] = other
            row["instance"]["nearby_embedding_distance"] = float(np.linalg.norm(row["instance"]["center"] -
                                                                               full[other]["instance"]["center"]))
    return full


def conservative(baseline, ranked, records, plan):
    chosen = ranked[0]
    a, b = records[baseline], records[chosen]
    margin = a["F4"] - b["F4"]
    reason = "accept"
    scenarios = []
    # Absolute-uncertainty scenarios and independent bounded perturbations of factors.
    for t in (1, 2):
        scenarios.append({k: x["F3"] + plan["anchor_weight"] * x["anchor_detail"]["costs"][t]
                          for k, x in records.items()})
    for factor in ("node", "edge", "group", "anchor"):
        for sign in (-1, 1):
            scenarios.append({k: x["F4"] + sign * plan["factor_perturbation"] * x[factor]
                              for k, x in records.items()})
    stable = all(min(scores, key=lambda k: (scores[k], k)) == chosen for scores in scenarios)
    votes = sum(b[q] < a[q] - plan["tie_tolerance"] for q in ("edge", "group", "anchor"))
    if chosen == baseline:
        reason = "exact original has minimum energy"
    elif margin < plan["replacement_margin"]:
        reason = "insufficient total margin"
    elif not all(i is not None for i in b["anchor_detail"]["chosen"]):
        reason = "measured absolute admission is unstable"
    elif b["assigned"] < a["assigned"] * plan["minimum_ranking_support_ratio"]:
        reason = "assigned support loss exceeds budget"
    elif votes < 2:
        reason = "fewer than two discriminating factor families"
    elif not stable:
        reason = "candidate order changes under evidence perturbation"
    return {"selected": chosen if reason == "accept" else baseline, "proposed": chosen, "reason": reason,
            "equal_best": sum(abs(records[k]["F4"] - b["F4"]) <= plan["tie_tolerance"] for k in ranked),
            "margin": margin, "stable": stable, "favorable_factors": votes}


def actor(root, out, sid, settings, v17, manifest):
    start = perf_counter()
    source = root / settings["archive"] / "actor" / settings["primary"] / f"{sid}.json"
    public = sealed(source)
    upstream = Path(public["folder"])
    card = sealed(upstream / "actor.json")
    check(upstream / "actor.json", public["source_sha256"])
    prediction = upstream / "prediction.npz"
    check(prediction, card["sha256"])
    pred = npz(prediction)
    cloud = Path(public["model_a"])
    check(cloud / "actor.json", card["prediction_source_sha256"])
    raw, fused, mapping = measured(cloud)
    np.testing.assert_array_equal(pred["xyz_mm"], fused["xyz_mm"])
    np.testing.assert_array_equal(pred["raw_to_fused"], mapping)
    np.testing.assert_array_equal(pred["vertex_index"], np.arange(len(fused["xyz_mm"])))
    stage = fold_for(manifest, sid)
    parameter_stage = stage if stage != "final" else public["cohort"]
    checkpoint = v17 / "fits" / stage / public["arm"] / "checkpoint.pt"
    features, numerical = neural_features(checkpoint, public["model_b"], pred, settings)
    obs = observation_data(root, sid, cloud, manifest["cases"][sid], raw, settings)
    nodes = {node["id"]: node for node in card["nodes"]}
    evidence = cluster_evidence(nodes, pred, raw, mapping, obs, features, settings)
    prior, _, legacy, _ = parameter_source(root, v17, parameter_stage, settings["primary"])
    limit = config()[2]["absolute_anchor_limit"]
    probability = np.asarray(card["probabilities"]["learned"])
    factors = Factors(nodes, card["edges"], probability, prior["prior"], card["anchors"], limit, legacy, settings, evidence)
    candidates = {row["identity"]: row for row in public["candidates"]}
    maps = {k: map_from(row) for k, row in candidates.items()}
    values = {}
    for k, row in candidates.items():
        vertices = point_labels(pred["membership"], maps[k])
        if point_signature(pred["vertex_index"], vertices) != row["point_sha256"]:
            raise ValueError(f"Candidate {sid} {k} changed vertex identity")
        values[k] = {**factors.score(maps[k]), "assigned": int((vertices > 0).sum()),
                     "point_sha256": row["point_sha256"]}
    baseline = public["selected"]
    np.testing.assert_array_equal(point_labels(pred["membership"], maps[baseline]), pred["level"])
    ranks = {a: sorted(values, key=lambda k: (values[k][a], k))
             for a in ARMS if a not in {"F0", "F5", "S2"}}
    ranks["S2"] = sorted(candidates, key=lambda k: (-(candidates[k].get("score") or -np.inf), k))
    decision = conservative(baseline, ranks["F4"], values, settings)
    ranking = {**ranks, "F0": [baseline], "F5": [decision["selected"]]}
    probe = sorted(set(v[0] for v in ranking.values()))
    changed = {k: disagreement(maps[baseline], maps[k], factors) for k in probe}
    details = {k: factors.score(maps[k], detailed=True) for k in probe}
    receipt(out / "actor" / f"{sid}.json", {
        "case": sid, "cohort": public["cohort"], "stage": stage, "model_a": manifest["model_a"][stage],
        "model_b": {"path": str(checkpoint), "sha256": public["model_b"], "validation": numerical},
        "input": {"archive_sha256": file_sha256(source), "prediction": str(prediction),
                  "prediction_sha256": card["sha256"], "acquisition": obs["inputs"],
                  "v17_plan_sha256": file_sha256(v17 / "plan.json")},
        "nodes": evidence, "anchors": public["anchor"], "landmark_availability": public["c1"]["reason"],
        "legacy_costs": {k: legacy[k] for k in ("unresolved_cost", "ordering_cost", "probability_floor")},
        "edges": [{"nodes": list(edge), "probabilities": q, "legacy_weight": factors.weights[edge],
                   "precision_weight": factors.weights[edge] * factors.adjustment[edge]}
                  for edge, q in zip(factors.edges, probability, strict=True)],
        "candidate_energies": values, "ranks": ranking, "decision": decision, "comparison_to_original": changed,
        "selected_details": details, "seconds": perf_counter()-start, "job": os.getenv("SLURM_JOB_ID"),
        "protocol_sha256": file_sha256(PROTOCOL)})
    print("V19 actor", sid, len(nodes), len(candidates), numerical, decision, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--case")
    cli.add_argument("--shard", type=int, default=0)
    cli.add_argument("--workers", type=int, default=1)
    cli.add_argument("--cohort", choices=("D28", "historical"), default="D28")
    args = cli.parse_args()
    torch.set_num_threads(1)
    settings = read_json(PROTOCOL)
    _, v17, manifest = inputs(args.root, V18)
    cases = [sid for sid, row in sorted(manifest["cases"].items())
             if (row["cohort"] == "D28") == (args.cohort == "D28")]
    if args.case and args.case not in cases:
        raise ValueError("Case is outside the requested cohort")
    if args.cohort == "historical":
        check(PROTOCOL, sealed(args.output / "d28_lock.json")["protocol_sha256"])
    for case in ([args.case] if args.case else cases[args.shard::args.workers]):
        actor(args.root, args.output, case, settings, v17, manifest)
