"""Seal inference and score visible evidence on held-out simulator acquisitions."""

import argparse
from collections import Counter
import json
from pathlib import Path
from types import SimpleNamespace

import nibabel as nib
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree
import torch

from two_stage_navigation.contracts import ultrasound_sha256
from two_stage_navigation.simple_landmark_mapping import project_image
from workflows.mbb_direct_sonographic.prepare import digest, read_json, verify, write_json
from workflows.mbb_target_guided.evaluate import capture_records, run as classify_capture
from .data import CATEGORIES, ARRAYS, label_record, pose_arrays, pose_distances
from .metrics import average_precision, operating_point, two_dimensional_error
from .models import PoseBaseline, TargetUNet, normalize, predict_constant, predict_image, to_world
from .prospective import patient_to_base
from .train import load_arrays, predict_pose

ARMS = ("B0", "B1", "M1", "M2")


def read_ledger(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def replay_inputs(opts, split, config, nominal_schedule, prospective_capture):
    data = load_arrays(opts.split / "retrospective.npz", split["array_sha256"]["retrospective"])
    info = split["partitions"]["retrospective"]
    source = {r["acquisition_id"]: r for r in read_ledger(
        opts.previous / "capture-53620897/session/privileged/full_pose_replay.jsonl")}
    result = {"retrospective": (data, info, [source[r["acquisition_id"]] for r in info])}
    if not (prospective_capture / "capture_summary.json").is_file():
        return result, None
    plan = read_json(nominal_schedule)
    summary, public, private, statuses = capture_records(prospective_capture, plan, digest(nominal_schedule))
    candidates = [i for i, f in enumerate(public) if f["image_valid"]]
    if not candidates:
        return result, {"capture": summary, "status": "NO_VALID_FRAMES"}
    source_pool = read_json(opts.previous / "training_pool/manifest.json")["frames"]
    poses = pose_arrays([public[i] for i in candidates])
    threshold = config["minimum_pose_mm"], config["minimum_pose_deg"]
    distance, angle = pose_distances(poses, pose_arrays(source_pool))
    collide = (distance <= threshold[0]) & (angle <= threshold[1])
    broad = (distance <= config["broader_pose_mm"]) & (angle <= config["broader_pose_deg"])
    hashes = {r["frame_sha256"] for r in source_pool}
    pack = {"images": [], "pose": [], "grid_frame": []}
    rows, native, rejected = [], [], {}
    for j, i in enumerate(candidates):
        frame = public[i]
        if frame["frame_sha256"] in hashes:
            rejected[i] = "exact_duplicate"
            continue
        if collide[j].any():
            rejected[i] = "achieved_pose_within_2mm_and_1deg_of_source"
            continue
        image = np.load(prospective_capture / f"public/bmode_{i:03d}.npy", allow_pickle=False)
        if ultrasound_sha256(image) != frame["frame_sha256"]:
            raise ValueError("B-mode differs from the sealed native capture ledger")
        hashes.add(frame["frame_sha256"])
        world = project_image(frame, image.shape, .5)
        pack["images"].append(image)
        pack["pose"].append(np.r_[frame["actor_base_to_ee_position_m"], np.ravel(frame["actor_base_to_ee_rotation_columns"])])
        pack["grid_frame"].append(world[[0, 0, 1], [0, 1, 0]])
        rows.append({**frame, "sweep": f"frozen-prospective-{summary['seed']}"})
        native.append(private[i])
    if rows:
        result["prospective"] = ({k: np.stack(v) for k, v in pack.items()}, rows, native)
    return result, {"capture": summary, "retained": len(rows), "excluded_frames": rejected,
                    "statuses": dict(Counter(statuses.values())), "narrow_overlap_retained": 0,
                    "broader_pair_count_before_purge": int(broad.sum()),
                    "retained_with_broader_neighbor": int(sum(
                        broad[j].any() for j, i in enumerate(candidates) if i not in rejected))}


def shuffle_indices(rows):
    poses = pose_arrays(rows)
    delta, _ = pose_distances(poses, poses)
    normals = poses[1][:, :, 1]
    angle = np.rad2deg(np.arccos(np.clip(np.abs(normals @ normals.T), 0, 1)))
    cost = angle + .05 * delta
    np.fill_diagonal(cost, 1e6)
    i, j = linear_sum_assignment(cost)
    return j, {"median_plane_angle_deg": float(np.median(angle[i, j])),
               "median_pose_translation_mm": float(np.median(delta[i, j])),
               "self_pairs": int(np.sum(i == j)), "mapping": j.tolist()}


def remove_local(images, rc):
    answer = images.clone()
    for i, center in enumerate(rc):
        r, c = np.rint(center).astype(int)
        a, b = max(0, r - 16), min(images.shape[2], r + 17)
        d, e = max(0, c - 16), min(images.shape[3], c + 17)
        background = images[i, 0, a:b].median(dim=1).values
        answer[i, 0, a:b, d:e] = background[:, None]
    return answer


def infer(opts, models, inputs, out, frozen, config):
    for name, (data, rows, _) in inputs.items():
        where = out / name
        where.mkdir()
        images = normalize(data["images"])
        indices, metadata = shuffle_indices(rows)
        write_json(where / "perturbation.json", metadata)
        hashes = {}
        for arm in ARMS:
            checkpoint = models / f"{arm}.pt"
            verify(checkpoint, frozen["arms"][arm]["checkpoint_sha256"])
            state = torch.load(checkpoint, weights_only=True, map_location="cpu")["state"]
            if arm == "B0":
                variants = {"original": predict_constant(state["point_mm"], data["grid_frame"])}
            elif arm == "B1":
                model = PoseBaseline(state["center"], state["scale"])
                model.load_state_dict(state)
                variants = {"original": predict_pose(model.eval(), data["pose"], "cpu")}
            else:
                model = TargetUNet(opts.t4, arm == "M2")
                model.load_state_dict(state)
                model.eval()
                batch = config["training"]["batch_size"]
                original = predict_image(model, images, "cpu", batch)
                variants = {"original": original, "blank": predict_image(model, torch.zeros_like(images), "cpu", batch),
                            "shuffle": predict_image(model, images[indices], "cpu", batch),
                            "local_mask": predict_image(model, remove_local(images, original["rc"]), "cpu", batch)}
            for variant, values in variants.items():
                file = where / f"{arm}_{variant}.npz"
                prediction = {k: (x.astype(np.float16) if k == "heatmaps" else x) for k, x in values.items()}
                prediction["base_mm"] = to_world(values["rc"], data["grid_frame"])
                np.savez_compressed(file, **prediction)
                hashes[file.name] = digest(file)
        write_json(where / "prediction_seal.json", {"frame_sha256": [r["frame_sha256"] for r in rows],
                                                    "predictions": hashes, "model_sha256": digest(models / "frozen.json")})


def attach_prospective_labels(opts, inputs, capture, out, plan):
    if "prospective" not in inputs:
        return
    annotate = out / "prospective_labels"
    classify_capture(SimpleNamespace(protocol=plan.with_name("capture_protocol.json"), archived=opts.reference.parent.parent,
                                    reference=opts.reference.parent, labels=opts.labels, semantics=opts.semantics,
                                    schedule=plan, survey=opts.previous / "reproduction_plan_sealed/poses.json",
                                    capture=capture, output=annotate, primary=None))
    _, rows, native = inputs["prospective"]
    info = read_json(annotate / "manifest.json")
    verify(annotate / "labels.npz", info["labels_sha256"])
    by_id = {r["frame_sha256"]: r for r in info["frames"]}
    with np.load(annotate / "labels.npz", allow_pickle=False) as archive:
        arrays = {k: archive[k] for k in ARRAYS}
    records = [label_record(by_id[f["frame_sha256"]], arrays, by_id[f["frame_sha256"]]["label_archive_index"]) for f in rows]
    for original in rows:
        original.update(by_id[original["frame_sha256"]])
        original["sweep"] = f"frozen-prospective-{original['seed']}"
    inputs["prospective"] = ({k: np.stack([r[k] for r in records]) for k in records[0]}, rows, native)


def pretraining_audit(rows, native, train_manifest, config):
    poses = (1000 * np.asarray([r["human_to_ee_position_m"] for r in native]),
             np.asarray([r["human_to_ee_rotation_columns"] for r in native]))
    previous = (1000 * np.asarray([r["position_m"] for r in train_manifest]),
                np.asarray([r["rotation"] for r in train_manifest]))
    d, a = pose_distances(poses, previous)
    hashes = {p[k] for p in train_manifest for k in ("image_sha256", "training_image_sha256")}
    ids = {p["source_acquisition"] for p in train_manifest}
    return {"exact_image_overlap": sum(p["frame_sha256"] in hashes for p in rows),
            "source_acquisition_overlap": sum(p["acquisition_id"] in ids for p in rows),
            "frames_with_native_neighbor_within_2mm_1deg": int(((d <= 2) & (a <= 1)).any(axis=1).sum()),
            "frames_with_native_neighbor_within_5mm_10deg": int(((d <= 5) & (a <= 10)).any(axis=1).sum()),
            "training_rows_audited": len(train_manifest),
            "parent_checkpoint_coverage": "T4-specific 2000-row fitting manifest; ancestral coverage unverified"}


def error_stats(value, mask):
    selected = value[mask]
    return {"median": float(np.median(selected)), "p90": float(np.quantile(selected, .9))} if len(selected) else {
        "median": None, "p90": None}


def evaluate_arm(pred, data, rows, native, threshold, geometry, group):
    core, envelope, affine = geometry
    kind = data["kind"]
    positive = np.isin(kind, [2, 3])
    supervised = kind <= 3
    accepted = pred["score"] >= threshold
    err2 = two_dimensional_error(pred, data)
    world = pred["base_mm"]
    ras = []
    for r, source, point in zip(rows, native, world):
        rotation, offset = patient_to_base(r, source)
        ras.append(nib.affines.apply_affine(affine, ((point - offset) @ rotation) / 1.5))
    ras = np.stack(ras)
    err3, unc = core.query(ras)[0], envelope.query(ras)[0]
    measure = operating_point(pred["score"], kind, err2, threshold)
    measure["ap"] = average_precision(pred["score"][supervised], positive[supervised])
    measure["2d_accepted_positive_mm"] = error_stats(err2, positive & accepted)
    measure["3d_core_accepted_positive_mm"] = error_stats(err3, positive & accepted)
    measure["3d_envelope_accepted_positive_mm"] = error_stats(unc, positive & accepted)
    measure["3d_fraction_positive_within_2mm"] = float(np.mean(accepted[positive] & (err3[positive] <= 2))) if positive.any() else None
    measure["3d_fraction_positive_within_5mm"] = float(np.mean(accepted[positive] & (err3[positive] <= 5))) if positive.any() else None
    measure["median_extent_accepted_positive_mm"] = error_stats(pred["extent_mm"], positive & accepted)["median"]
    hard_neg = (kind <= 1) & (np.isin(data["semantic"], [1, 2]).sum(axis=(1, 2)) >= 3)
    subsets = {name: kind == j for j, name in enumerate(CATEGORIES)}
    subsets["hard_negative"] = hard_neg
    for i in sorted(set(group)):
        subsets[f"plane_neighborhood_{i}"] = np.asarray(group) == i
    for sweep in {r["sweep"] for r in rows}:
        subsets[f"session_{sweep}"] = np.array([r["sweep"] == sweep for r in rows])
    measure["stratified"] = {key: {**operating_point(pred["score"][m], kind[m], err2[m], threshold),
                                  "2d_accepted_positive_mm": error_stats(err2, m & positive & accepted),
                                  "3d_core_accepted_positive_mm": error_stats(err3, m & positive & accepted)}
                              for key, m in subsets.items() if m.any()}
    curve = []
    for t in np.r_[np.unique(pred["score"]), 1.000001]:
        point = operating_point(pred["score"], kind, err2, t)
        point["median_2d_accepted_positive_mm"] = error_stats(err2, positive & (pred["score"] >= t))["median"]
        curve.append(point)
    matched_recall = {}
    for target in (.25, .50, .75):
        retrievable = [p["fpr"] for p in curve if p["recall"] is not None and p["recall"] >= target and p["fpr"] is not None]
        matched_recall[str(target)] = min(retrievable) if retrievable else None
    measure["fpr_at_matched_recall"] = matched_recall
    ranked = np.flatnonzero(supervised)[np.argsort(-pred["score"][supervised], kind="stable")]
    measure["matched_coverage"] = {}
    for coverage in (.25, .50, .75):
        picked = ranked[:max(1, round(coverage * len(ranked)))]
        selected = picked[positive[picked]]
        measure["matched_coverage"][str(coverage)] = {
            "accepted": len(picked), "accepted_positive": len(selected), "false_positive": int((kind[picked] <= 1).sum()),
            "median_2d_mm": float(np.median(err2[selected])) if len(selected) else None,
            "localization_recall_5mm": float(np.sum(err2[selected] <= 5) / positive.sum()) if positive.any() else None,
        }
    per_frame = [{**r, "row_col": pred["rc"][i].tolist(), "position_robot_base_mm": world[i].tolist(),
                  "position_ras_mm": ras[i].tolist(), "confidence": float(pred["score"][i]),
                  "accept": bool(accepted[i]), "candidate_extent_mm": float(pred["extent_mm"][i]),
                  "supported_error_2d_mm": float(err2[i]) if positive[i] else None,
                  "core_distance_mm": float(err3[i]), "envelope_distance_mm": float(unc[i]),
                  "visibility": CATEGORIES[kind[i]], "plane_group": group[i]} for i, r in enumerate(rows)]
    return measure, curve, per_frame


def orientation_groups(rows, cutoff):
    normals = pose_arrays(rows)[1][:, :, 1]
    representatives, groups = [], []
    for normal in normals:
        distances = [np.rad2deg(np.arccos(np.clip(abs(normal @ v), 0, 1))) for v in representatives]
        group = next((j for j, distance in enumerate(distances) if distance < cutoff), len(representatives))
        if group == len(representatives):
            representatives.append(normal)
        groups.append(group)
    return groups


def readiness(results, frozen, config, test_integrity):
    if "prospective" not in results:
        return {"decision": "NOT_READY_NO_PROSPECTIVE_EVIDENCE"}
    case = results["prospective"]
    name = frozen["selected_image_model"]
    measure = case["models"][name]["original"]
    baseline = [case["models"][arm]["original"]["ap"] for arm in ("B0", "B1")]
    policy = config["readiness"]
    ap = measure["ap"]
    image_gain = None if None in [ap, *baseline] else ap - max(baseline)
    differences = {variant: ap - case["models"][name][variant]["ap"] if ap is not None else None
                   for variant in ("blank", "shuffle", "local_mask")}
    error = measure["3d_core_accepted_positive_mm"]["median"]
    pre = case["pretraining"]
    flags = {
        "integrity": test_integrity["narrow_overlap_retained"] == 0 and pre["exact_image_overlap"] == 0
                     and pre["source_acquisition_overlap"] == 0,
        "positive_count": measure["positive_count"] >= policy["min_prospective_positives"],
        "negative_count": measure["negative_count"] >= policy["min_prospective_negatives"],
        "precision": measure["precision"] >= policy["precision"],
        "recall": measure["recall"] is not None and measure["recall"] >= policy["recall"],
        "fpr": measure["fpr"] is not None and measure["fpr"] <= policy["fpr"],
        "core_median": error is not None and error <= policy["median_core_mm"],
        "localized_positive_fraction": measure["3d_fraction_positive_within_5mm"] is not None and
                                       measure["3d_fraction_positive_within_5mm"] >= policy["min_recall_within_5mm"],
        "image_benefit_over_both_baselines": image_gain is not None and image_gain >= policy["min_ap_gain_over_both_baselines"],
        "dependence_on_image": all(differences[x] is not None and differences[x] >= policy["min_ap_drop_for_blank_and_shuffle"]
                                   for x in ("blank", "shuffle")),
    }
    return {"decision": "PASS" if all(flags.values()) else "NOT_READY", "selected_image_model": name,
            "checks": flags, "ap_gain_over_best_pose_baseline": image_gain, "ap_drops": differences}


def run(opts):
    torch.set_num_threads(2)
    config = read_json(opts.config)
    split = read_json(opts.split / "split.json")
    frozen = read_json(opts.models / "frozen.json")
    verify(opts.config, frozen["config_sha256"])
    verify(opts.split / "split.json", frozen["split_sha256"])
    verify(opts.t4, config["t4_sha256"])
    opts.output.mkdir(parents=True, exist_ok=False)
    inputs, integrity = replay_inputs(opts, split, config, opts.plan, opts.capture)
    infer(opts, opts.models, inputs, opts.output, frozen, config)
    attach_prospective_labels(opts, inputs, opts.capture, opts.output, opts.plan)
    verify(opts.reference, config["reference_sha256"])
    with np.load(opts.reference, allow_pickle=False) as archive:
        geometry = (cKDTree(archive["annotation_core"]), cKDTree(archive["annotation_uncertainty_region"]),
                    nib.load(opts.labels).affine)
    pretrain = read_json(opts.t4.with_name("training_manifest.json"))
    results = {}
    for name, (data, rows, native) in inputs.items():
        where = opts.output / name
        seal = read_json(where / "prediction_seal.json")
        if seal["frame_sha256"] != [r["frame_sha256"] for r in rows]:
            raise ValueError("predictions and evaluation labels use different frames")
        groups = orientation_groups(rows, config["plane_neighborhood_deg"])
        summary = {"counts": dict(Counter(CATEGORIES[i] for i in data["kind"])), "models": {},
                   "pretraining": pretraining_audit(rows, native, pretrain, config), "frame_count": len(rows)}
        for file, expected in seal["predictions"].items():
            arm, variant = Path(file).stem.split("_", 1)
            pred = load_arrays(where / file, expected)
            threshold = frozen["arms"][arm]["threshold"]
            measure, curve, frames = evaluate_arm(pred, data, rows, native, threshold, geometry, groups)
            summary["models"].setdefault(arm, {})[variant] = measure
            write_json((where / file).with_suffix(".json"), {"curve": curve, "frames": frames})
        np.savez_compressed(where / "review_data.npz", **data)
        write_json(where / "results.json", summary)
        results[name] = summary
    gate = readiness(results, frozen, config, integrity)
    write_json(opts.output / "results.json", {"cohorts": results, "prospective_integrity": integrity, "readiness": gate})
    print(gate, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("config", "split", "models", "t4", "reference", "labels", "semantics",
                 "previous", "plan", "capture", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    run(parser.parse_args())
