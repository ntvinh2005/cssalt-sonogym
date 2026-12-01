"""Replay the sealed matched-pose acquisitions with the frozen target predictors."""

import argparse
from collections import Counter
import csv
from pathlib import Path
from types import SimpleNamespace
import json

import nibabel as nib
import numpy as np
from scipy.spatial import cKDTree
import torch

from two_stage_navigation.contracts import ultrasound_sha256
from two_stage_navigation.simple_landmark_mapping import project_image
from two_stage_navigation.ultrasound_plane_geometry import rotation_columns_from_quaternion_wxyz
from workflows.mbb_direct_sonographic.prepare import digest, read_json, verify, write_json
from workflows.mbb_target_guided.evaluate import capture_records, csv_table, run as classify_capture
from workflows.mbb_target_training.data import ARRAYS, CATEGORIES, label_record, pose_arrays, pose_distances
from workflows.mbb_target_training.evaluate import (
    ARMS, error_stats, evaluate_arm, infer, orientation_groups, pretraining_audit, readiness,
)
from workflows.mbb_target_training.train import load_arrays

from .match import match

FROZEN_SHA = "77c6d5a5bba79fc91b27b133c9ba70f86bf9606aee61e09eee544ee694d9ff6e"
PARENT_SHA = "ca13c8fb6bf99bd363dd87c5e30dc1eeb5b22da5cf3f87e991893fad96b41acf"


def verify_prediction_receipt(where):
    receipt = read_json(where / "prediction_seal.json")
    if receipt["model_sha256"] != FROZEN_SHA:
        raise ValueError("Unexpected frozen-model provenance")
    for name, checksum in receipt["predictions"].items():
        verify(where / name, checksum)
    return receipt


def verify_models(opts, config, campaign):
    verify(opts.models / "frozen.json", FROZEN_SHA)
    frozen = read_json(opts.models / "frozen.json")
    if (frozen["selected_image_model"] != "M1"
            or frozen["arms"]["M1"]["threshold"] != campaign["threshold_primary"]):
        raise ValueError("historical model selection or threshold changed")
    verify(opts.config, frozen["config_sha256"])
    verify(opts.training / "split/split.json", frozen["split_sha256"])
    verify(opts.t4, config["t4_sha256"])
    verify(opts.reference, config["reference_sha256"])
    verify(opts.parent / "s0010_l5_sonoanatomy_unet_v1.pt", PARENT_SHA)
    for arm in ARMS:
        verify(opts.models / f"{arm}.pt", frozen["arms"][arm]["checkpoint_sha256"])
    previous = opts.training / "evaluation_verified"
    seals = {name: verify_prediction_receipt(previous / name) for name in ("retrospective", "prospective")}
    return frozen, {
        "model_thresholds": {arm: frozen["arms"][arm]["threshold"] for arm in ARMS},
        "model_sha256": {arm: frozen["arms"][arm]["checkpoint_sha256"] for arm in ARMS},
        "frozen_sha256": FROZEN_SHA, "recipe_sha256": digest(opts.config),
        "t4_sha256": digest(opts.t4), "reference_sha256": digest(opts.reference),
        "original_prediction_seals": {name: digest(previous / name / "prediction_seal.json") for name in seals},
        "inference_device": "CPU FP32",
    }


def load_public(opts, campaign):
    records, rows, native, passes = [], [], [], {}
    for i, seed in enumerate(campaign["acquisition_seeds"], 1):
        name = f"pass{i}"
        location, schedule_path = opts.capture / name, opts.plan / f"{name}_manifest.json"
        schedule = read_json(schedule_path)
        if not (location / "capture_summary.json").is_file():
            passes[name] = {"seed": seed, "status": "no sealed capture summary"}
            continue
        if schedule["seed"] != seed or seed in campaign["reserved_seeds"]:
            raise ValueError("unexpected or reserved seed")
        summary, public, private, statuses = capture_records(location, schedule, digest(schedule_path))
        passes[name] = {**summary, "outcomes": dict(Counter(statuses.values()))}
        for row, pose in zip(public, private):
            if not row["image_valid"]:
                continue
            index = row["frame_sequence"]
            image = np.load(location / f"public/bmode_{index:03d}.npy", allow_pickle=False)
            if image.shape != (200, 150) or ultrasound_sha256(image) != row["frame_sha256"]:
                raise ValueError("recorded image checksum, geometry or alignment failed")
            grid = project_image(row, image.shape, .5)
            probes = np.r_[row["actor_base_to_ee_position_m"], np.ravel(row["actor_base_to_ee_rotation_columns"])]
            records.append({"images": image, "pose": probes, "grid_frame": grid[[0, 0, 1], [0, 1, 0]]})
            rows.append({**row, "sweep": name})
            native.append(pose)
    if len(rows) < 2 or len({r["acquisition_id"] for r in rows}) != len(rows):
        raise ValueError("insufficient or non-unique valid acquisition records")
    data = {k: np.stack([r[k] for r in records]) for k in records[0]}
    return data, rows, native, passes


def previous_replay(opts, frozen, config, output):
    origin = opts.training / "evaluation_verified/prospective"
    rows = read_json(origin / "B0_original.json")["frames"]
    with np.load(origin / "review_data.npz", allow_pickle=False) as archive:
        data = {k: archive[k] for k in ("images", "pose", "grid_frame")}
    infer(opts, opts.models, {"historical_cpu_replay": (data, rows, None)}, output, frozen, config)
    replay = output / "historical_cpu_replay"
    old, new = verify_prediction_receipt(origin), verify_prediction_receipt(replay)
    if old["frame_sha256"] != new["frame_sha256"] or old["predictions"].keys() != new["predictions"].keys():
        raise ValueError("historical replay did not cover the same predictions")
    delta = {}
    for name, checksum in new["predictions"].items():
        with np.load(origin / name, allow_pickle=False) as a, np.load(replay / name, allow_pickle=False) as b:
            cutoff = frozen["arms"][name.split("_")[0]]["threshold"]
            delta[name] = {"identical_archive": old["predictions"][name] == checksum,
                           "max_confidence_delta": float(np.max(np.abs(a["score"] - b["score"]))),
                           "max_robot_base_center_delta_mm": float(np.linalg.norm(a["base_mm"] - b["base_mm"], axis=1).max()),
                           "changed_decisions": int(np.count_nonzero((a["score"] >= cutoff) != (b["score"] >= cutoff)))}
    return delta


def label_after_seal(opts, rows, output):
    assets = {}
    for name in sorted({r["sweep"] for r in rows}):
        folder = output / name
        classify_capture(SimpleNamespace(
            protocol=opts.plan / "capture_protocol.json", archived=opts.reference.parent.parent,
            reference=opts.reference.parent, labels=opts.labels, semantics=opts.semantics,
            schedule=opts.plan / f"{name}_manifest.json", survey=opts.plan / "poses.json",
            capture=opts.capture / name, output=folder, primary=None))
        manifest = read_json(folder / "manifest.json")
        verify(folder / "labels.npz", manifest["labels_sha256"])
        with np.load(folder / "labels.npz", allow_pickle=False) as arrays:
            load = {key: arrays[key] for key in ARRAYS}
        for item in manifest["frames"]:
            assets[item["acquisition_id"]] = item, label_record(item, load, item["label_archive_index"])
    records = []
    for r in rows:
        label, content = assets[r["acquisition_id"]]
        if r["frame_sha256"] != label["frame_sha256"]:
            raise ValueError("sealed prediction and offline label B-mode mismatch")
        r.update(label)
        records.append(content)
    return {k: np.stack([r[k] for r in records]) for k in records[0]}


def audit_overlap(opts, config, rows, native):
    training = opts.training
    previous = read_json(training / "evaluation_verified/prospective/B0_original.json")["frames"]
    t4 = read_json(opts.t4.with_name("training_manifest.json"))
    with (opts.parent / "l5_split_manifest.csv").open(newline="") as stream:
        parent = []
        for row in csv.DictReader(stream):
            if row["included"] != "True" or row["split"] != "train":
                continue
            if row["split_pose_source"] != "privileged_full_pose_replay_not_model_input":
                raise ValueError("parent checkpoint pose provenance changed")
            parent.append({
                "position_m": json.loads(row["split_pose_position_m"]),
                "rotation": rotation_columns_from_quaternion_wxyz(json.loads(row["split_pose_quaternion_wxyz"])).tolist(),
                "image_sha256": row["frame_sha256"], "training_image_sha256": row["frame_sha256"],
                "source_acquisition": row["acquisition_id"],
            })
    split = read_json(training / "split/split.json")["partitions"]
    public, private = pose_arrays(rows), (1000 * np.asarray([r["human_to_ee_position_m"] for r in native]),
                                        np.asarray([r["human_to_ee_rotation_columns"] for r in native]))
    report, exclusions = {}, {}
    for name, references in {
        "development": read_json(opts.pool / "manifest.json")["frames"], "fitting": split["train"],
        "validation": split["validation"], "previous_prospective": previous,
        "t4": t4, "parent_fitting": parent,
    }.items():
        if name in {"t4", "parent_fitting"}:
            original = (1000 * np.asarray([r["position_m"] for r in references]), np.asarray([r["rotation"] for r in references]))
            hashes = {r[key] for r in references for key in ("image_sha256", "training_image_sha256")}
            starts = {r["source_acquisition"] for r in references}
            position = private
        else:
            original, position = pose_arrays(references), public
            hashes = {r["frame_sha256"] for r in references}
            starts = {r.get("acquisition_id") for r in references}
        distance, angle = pose_distances(position, original)
        narrow = ((distance <= config["minimum_pose_mm"]) & (angle <= config["minimum_pose_deg"])).any(axis=1)
        broad = ((distance <= config["broader_pose_mm"]) & (angle <= config["broader_pose_deg"])).any(axis=1)
        exact = np.asarray([r["frame_sha256"] in hashes for r in rows])
        source = np.asarray([r["acquisition_id"] in starts for r in rows])
        exclusions[name] = narrow | exact | source
        report[name] = {"source_rows": len(references), "actual_pose_frame": "native" if position is private else "robot_base",
                        "exact_images": int(exact.sum()), "source_acquisitions": int(source.sum()),
                        "within_2mm_and_1deg": int(narrow.sum()), "within_5mm_and_10deg": int(broad.sum()),
                        "excluded_frame_ids": [r["acquisition_id"] for i, r in enumerate(rows) if exclusions[name][i]]}
    fitted_hashes = [r["frame_sha256"] for r in rows]
    duplicate = np.array([h in fitted_hashes[:i] for i, h in enumerate(fitted_hashes)])
    primary = ~(duplicate | exclusions["development"])
    strict = ~(duplicate | np.logical_or.reduce(list(exclusions.values())))
    return report, primary, strict, duplicate, t4


def subset(sequence, mask):
    return [item for ok, item in zip(mask, sequence) if ok]


def score_cohort(where, predictions, data, rows, native, frozen, config, geometry, t4, mask):
    if not mask.any():
        return {"frame_count": 0}, {}
    where.mkdir(exist_ok=True)
    rows, native = subset(rows, mask), subset(native, mask)
    data = {k: v[mask] for k, v in data.items()}
    groups = orientation_groups(rows, config["plane_neighborhood_deg"])
    summary = {"counts": dict(Counter(CATEGORIES[i] for i in data["kind"])), "models": {},
               "pretraining": pretraining_audit(rows, native, t4, config), "frame_count": len(rows)}
    measurements = {}
    for name, pred in predictions.items():
        arm, variant = Path(name).stem.split("_", 1)
        measure, curve, frames = evaluate_arm(
            {k: v[mask] for k, v in pred.items()}, data, rows, native, frozen["arms"][arm]["threshold"], geometry, groups)
        summary["models"].setdefault(arm, {})[variant] = measure
        write_json((where / name).with_suffix(".json"), {"curve": curve, "frames": frames})
        if variant == "original":
            measurements[arm] = frames
    return summary, measurements


def pair_results(rows, frames, cfg):
    if not rows:
        return {"pairs": {}, "metrics": {}}
    output, metrics = match(rows, cfg), {}
    for category, pairs in output.items():
        for p in pairs:
            i, j = p["positive_index"], p["comparison_index"]
            p["positive_id"], p["comparison_id"] = rows[i]["acquisition_id"], rows[j]["acquisition_id"]
            p["measurements"] = {}
            for arm, predictions in frames.items():
                plus, minus = predictions[i], predictions[j]
                delta = plus["confidence"] - minus["confidence"]
                rank = .5 if abs(delta) <= cfg["score_tie"] else float(delta > 0.)
                p["measurements"][arm] = {
                    "score_positive": plus["confidence"], "score_comparison": minus["confidence"],
                    "delta": delta, "ranking_value": rank,
                    "acceptance": (("both_accepted" if minus["accept"] else "only_supported_accepted")
                                   if plus["accept"] else ("only_comparison_accepted" if minus["accept"] else "both_rejected")),
                    "positive_core_mm": plus["core_distance_mm"], "comparison_core_mm": minus["core_distance_mm"],
                    "supported_2d_mm": plus["supported_error_2d_mm"],
                }
            p["near_equal_b0"] = abs(p["measurements"]["B0"]["delta"]) <= cfg["near_equal_b0"]
        metrics[category] = {}
        for label, eligible in {"all": pairs, "strict_pose": [p for p in pairs if p["strict"]],
                                "effectively_identical": [p for p in pairs if p["effectively_identical"]],
                                "near_equal_b0": [p for p in pairs if p["near_equal_b0"]]}.items():
            group = {}
            for arm in ARMS:
                arm_values = [p["measurements"][arm] for p in eligible]
                distribution = dict(Counter(x["acceptance"] for x in arm_values))
                conf = [x["delta"] for x in arm_values]
                group[arm] = {"n": len(arm_values),
                              "ranking_accuracy": float(np.mean([v["ranking_value"] for v in arm_values])) if arm_values else None,
                              "median_delta": float(np.median(conf)) if conf else None, "acceptance_counts": distribution,
                              "correct_selective_acceptance": distribution.get("only_supported_accepted", 0) / len(arm_values) if arm_values else None,
                              "comparison_acceptance": (distribution.get("only_comparison_accepted", 0) +
                                                        distribution.get("both_accepted", 0)) / len(arm_values) if arm_values else None}
            for control in ("B0", "B1"):
                delta = np.array([p["measurements"]["M1"]["ranking_value"] -
                                  p["measurements"][control]["ranking_value"] for p in eligible])
                interval = None
                if len(delta) >= 10:
                    draws = np.random.default_rng(2501).choice(delta, (4000, len(delta)), replace=True).mean(axis=1)
                    interval = np.quantile(draws, [.025, .975]).tolist()
                group[f"M1_minus_{control}"] = {"mean_ranking_difference": float(delta.mean()) if len(delta) else None,
                                                "group_bootstrap_95_percentile_interval": interval}
            metrics[category][label] = group
    return {"pairs": output, "metrics": metrics}


def common_localization(frames, data):
    if not frames:
        return {}
    positives = np.isin(data["kind"], [2, 3])
    common = positives & np.array([r["accept"] for r in frames["B0"]]) & np.array(
        [r["accept"] for r in frames["M1"]])
    return {"supported_positives": int(positives.sum()), "common_accepted": int(common.sum()),
            "M1": error_stats(np.array([r["core_distance_mm"] for r in frames["M1"]]), common),
            "B0": error_stats(np.array([r["core_distance_mm"] for r in frames["B0"]]), common),
            "common_ids": [r["acquisition_id"] for i, r in enumerate(frames["M1"]) if common[i]]}


def shuffle_label_audit(perturbation, category):
    kind = np.where(category <= 1, "supervised_negative",
                    np.where(category <= 3, "supported", "diagnostic"))
    counts = Counter(f"{original} -> {donor}" for original, donor in zip(kind, kind[perturbation["mapping"]]))
    return {**{k: v for k, v in perturbation.items() if k != "mapping"},
            "original_to_donor_supervision": dict(counts)}


def run(opts):
    torch.set_num_threads(2)
    opts.models = opts.training / "run-53623441/models"
    campaign, config = read_json(opts.plan / "experiment_config.json"), read_json(opts.config)
    for line in (opts.plan / "SHA256SUMS").read_text().splitlines():
        sha, name = line.split()
        verify(opts.plan / name, sha)
    frozen, integrity = verify_models(opts, config, campaign)
    opts.output.mkdir(parents=True)
    public, rows, native, passes = load_public(opts, campaign)
    infer(opts, opts.models, {"prospective": (public, rows, None)}, opts.output, frozen, config)
    where = opts.output / "prospective"
    receipt = verify_prediction_receipt(where)
    if receipt["frame_sha256"] != [r["frame_sha256"] for r in rows]:
        raise ValueError("initial prediction archive is not sealed against fresh image order")
    overlap, primary, strict, duplicated, t4 = audit_overlap(opts, config, rows, native)
    write_json(opts.output / "overlap.json", {"sources": overlap,
                                             "within_cohort_exact_duplicates": int(duplicated.sum()),
                                             "primary_pose_clean_ids": [r["acquisition_id"] for r in subset(rows, primary)],
                                             "strict_overlap_excluded_ids": [r["acquisition_id"] for r in subset(rows, strict)]})
    data = label_after_seal(opts, rows, opts.output / "labels")
    write_json(opts.output / "shuffle_label_audit.json",
               shuffle_label_audit(read_json(where / "perturbation.json"), data["kind"]))
    with np.load(opts.reference, allow_pickle=False) as archive:
        geometry = (cKDTree(archive["annotation_core"]), cKDTree(archive["annotation_uncertainty_region"]),
                    nib.load(opts.labels).affine)
    predictions = {name: load_arrays(where / name, checksum) for name, checksum in receipt["predictions"].items()}
    summaries, pairsets = {}, {}
    for label, mask in {"prospective": np.ones(len(rows), bool), "original_eligibility": primary,
                        "strict_no_history_or_pretraining_overlap": strict}.items():
        summary, frames = score_cohort(opts.output / label, predictions, data, rows, native, frozen, config, geometry, t4, mask)
        summary["common_M1_B0_localization"] = common_localization(frames, {"kind": data["kind"][mask]})
        summaries[label] = summary
        if frames:
            indices = ~duplicated[mask]
            pairsets[label] = pair_results(subset(subset(rows, mask), indices),
                                          {k: subset(v, indices) for k, v in frames.items()}, campaign["matching"])
    np.savez_compressed(where / "review_data.npz", **data)
    write_json(opts.output / "pairs.json", pairsets)
    rows_for_csv = [{"cohort": cohort, "category": kind, **{k: v for k, v in p.items() if k != "measurements"},
                     **{f"{arm}_{key}": value for arm, measure in p["measurements"].items() for key, value in measure.items()}}
                    for cohort, result in pairsets.items() for kind, prs in result["pairs"].items() for p in prs]
    csv_table(opts.output / "pairs.csv", rows_for_csv)
    gates = {}
    for name, result in summaries.items():
        measurable = result.get("models") and all(
            result["models"]["M1"][v]["ap"] is not None for v in ("original", "blank", "shuffle", "local_mask"))
        gates[name] = readiness({"prospective": result} if measurable else {}, frozen, config, {
            "narrow_overlap_retained": int((~primary).sum()) if name == "prospective" else 0})
    gate = gates["original_eligibility"]
    comparisons = pairsets["prospective"]["pairs"]["supervised_negative"]
    result = {"integrity": integrity, "passes": passes, "cohorts": summaries,
              "readiness": gate, "readiness_sensitivities": gates,
              "primary_matched_neighborhoods": len(comparisons),
              "matched_supervised_status": ("EXPLORATORY_INSUFFICIENT_INDEPENDENT_NEIGHBORHOODS"
                                            if len(comparisons) < campaign["min_primary_neighborhoods"] else
                                            "MATCHED_POSE_EVALUATED"),
              "matching_rules": campaign["matching"], "frozen_protocol_sha256": digest(opts.plan / "experiment_config.json"),
              "qualification_note": "Original eligibility excludes exact or 2 mm/1 degree development neighbors. Strict sensitivity also excludes prior prospective and native pretraining neighbors. Subset shuffle scores use the same sealed full-cohort donor mapping."}
    write_json(opts.output / "results.json", result)
    print(json.dumps({"cohort_counts": {k: v.get("counts", {}) for k, v in summaries.items()},
                      "matched_neighborhoods": len(comparisons), "original_gate": gate}, indent=2), flush=True)
    replay = previous_replay(opts, frozen, config, opts.output)
    write_json(opts.output / "historical_cpu_parity.json", replay)
    if any(r["changed_decisions"] for name, r in replay.items() if name.endswith("_original.npz")):
        raise ValueError("frozen historical original inference decisions changed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("plan", "capture", "training", "pool", "reference", "config", "t4", "parent", "labels", "semantics", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    run(parser.parse_args())

