"""Replay, label, fit and evaluate the locked multi-anatomy Stage 1 pilot."""

import argparse
from collections import Counter, defaultdict
import csv
from pathlib import Path
import time

import joblib
import numpy as np
from scipy.spatial import cKDTree
import yaml

from run_stage1_confirmation import file_sha256, read_json, validate_seal, write_json, write_seal
from run_stage1_group_a_confirmation import evaluate_actor_result
from train_stage1 import fit_model, validate_capture
from train_stage1_group_a import fit_anatomy_model
from .stage1_actor import FULL, maps, public_sweep, score_candidates
from .stage1_evaluate import aggregate, session_result
from .stage1_handoff import make_handoff
from .stage1_labels import label_session
from .stage1_prepare import PROTOCOL, require_hash, study

V7 = Path("experiments/unity_two_stage_transfer/stage1_group_a_protocol_v7.yaml")
EVAL_V1 = "stage1_group_a_confirmation_evaluation_protocol_v1.yaml"


def load_sweep(case, partition, session, source, spec, bundle, audit, complete=True):
    declared, rows, images, candidates = public_sweep(source, spec, session, bundle)
    return {"case": case, "partition": partition, "session": session, "source": source,
            "spec": spec, "declared": declared, "motion_complete": complete,
            "rows": rows, "images": images, "candidates": candidates, "audit": audit}


def acquired(args, split, bundle):
    attempts, sweeps, seen_seeds = [], [], set()
    audits = read_json(args.prepared / "anatomical_coverage_audit.json")
    validate_seal(args.prepared / "anatomical_coverage_audit.json")
    for partition in ("development", "validation"):
        for case in split[partition]:
            review = audits[case]
            for planned in review["planned_sessions"]:
                name = planned["session"]
                source = args.acquired / case / name
                if not source.is_dir():
                    continue
                summary = source / "summary.json"
                status = read_json(summary) if summary.is_file() else {"status": "NO_RECEIPT"}
                spec = args.prepared / case / "schedule" / name / "actor_capture.yaml"
                require_hash(spec, spec.with_suffix(".sha256").read_text().split()[0])
                row = {"case": case, "partition": partition, "session": name,
                       "source": str(source), "status": status["status"],
                       "planned_frames": planned["planned_frames"], "error": status.get("error")}
                attempts.append(row)
                if status.get("frame_count", status.get("captured_prefix_frames", 0)) < 2:
                    continue
                sweep = load_sweep(case, partition, name, source, spec, bundle, review, status["status"] == "PASSED")
                if status["protocol_sha256"] != file_sha256(spec):
                    raise ValueError(f"acquisition and sealed schedule differ: {name}")
                seed = sweep["declared"]["seed"]
                if seed in seen_seeds or 2026111400 <= seed <= 2026111403 or 2026121800 <= seed <= 2026121803:
                    raise ValueError(f"duplicate or reserved acquisition seed: {seed}")
                seen_seeds.add(seed)
                sweeps.append(sweep)
                row["accepted_frames"] = len(sweep["rows"])
                row["candidate_count"] = len(sweep["candidates"])
                print(f"verified {case}/{name}: {len(sweep['rows'])} frames, {len(sweep['candidates'])} candidates", flush=True)
    return sweeps, attempts


def export_predictions(root, arm, bundle_path, bundle, sweeps, protocol):
    dst = root / "predictions" / arm
    dst.mkdir(parents=True, exist_ok=False)
    scores, actors, handoffs = {}, {}, {}
    checkpoint = file_sha256(bundle_path)
    for sweep in sweeps:
        name = sweep["session"]
        rows, candidates = (sweep[k] for k in ("rows", "candidates"))
        pair = score_candidates(candidates, bundle)
        result = maps(candidates, *pair, bundle, rows)
        actors[name], scores[name] = result, pair
        handoffs[name] = make_handoff(sweep["case"], name, arm, result, rows, protocol["acquisition"]["scope"])
        actor_file = dst / f"{name}.json"
        probability_file = dst / f"{name}.npz"
        np.savez_compressed(probability_file, primary=pair[0], anatomy=pair[1],
                            frame_sequence=np.array([c.frame_sequence for c in candidates], dtype=int),
                            coordinate_mm=np.array([c.coordinate_mm for c in candidates]))
        write_json(actor_file, {
            "session_id": name, "checkpoint_sha256": checkpoint, "inputs": [
                "b_mode", "executed_home_relative_odometry", "public_robot_base_pose", "scan_direction",
                "image_calibration", "original_training_priors"],
            "frame_hashes": [row["frame_sha256"] for row in rows], "probability_archive_sha256": file_sha256(probability_file),
            "result": result, "handoff": handoffs[name],
        })
        write_seal(actor_file)
    return actors, scores, handoffs


def historical_sweeps(archive, bundle, *, fitting):
    protocol_file = archive / "context" / ("protocol.yaml" if fitting else "stage1_group_a_confirmation_actor_protocol_v1.yaml")
    validate_seal(protocol_file)
    sessions = yaml.safe_load(protocol_file.read_text())["sessions"]
    if fitting:
        sessions = [s for s in sessions if s["split"] == "train_dev"]
    role = "historical_fitting" if fitting else "historical_confirmation_regression_only"
    return [load_sweep("s0010", role, s["session_id"], archive / "sessions" / s["session_id"],
                       protocol_file, bundle, {"usable_levels": list(FULL)}) for s in sessions]


def verify_split(sweeps):
    roles = defaultdict(set)
    for sweep in sweeps:
        type_ = sweep["partition"]
        for row in sweep["rows"]:
            roles[row["frame_sha256"]].add((sweep["case"], type_))
    collisions = {key: sorted(value) for key, value in roles.items() if len(value) != 1}
    if collisions:
        raise ValueError(f"exact frame hash overlaps across patient or partition: {list(collisions)[:5]}")
    return {"unique_frames": len(roles),
            "exact_duplicate_occurrences_within_role": sum(len(s["rows"]) for s in sweeps) - len(roles),
            "exact_cross_patient_partition_hash_matches": 0}


def fit_data(sweeps, labels, objective):
    features, y, patients = [], [], []
    seen = {}
    used = defaultdict(list)
    for sweep in sweeps:
        if sweep["partition"] not in ("development", "historical_fitting"):
            raise ValueError("fitter used a non-development partition")
        ids = [row["frame_sha256"] for row in sweep["rows"]]
        for i, (c, label) in enumerate(zip(sweep["candidates"], labels[sweep["session"]][objective])):
            if label < 0:
                continue
            digest = ids[c.frame_sequence]
            if seen.setdefault(digest, (sweep["session"], c.frame_sequence)) != (sweep["session"], c.frame_sequence):
                continue
            features.append(c.feature)
            y.append(int(label))
            patients.append(sweep["case"])
            used[sweep["session"]].append(i)
    if not features:
        raise ValueError("fitting labels absent")
    group_counts = Counter(zip(patients, y))
    classes_by_case = Counter(case for case, _ in group_counts)
    weights = np.array([1.0 / (classes_by_case[case] * group_counts[(case, label)])
                        for case, label in zip(patients, y)])
    weights *= len(weights) / weights.sum()
    counts = {case: {str(label): size for (c, label), size in group_counts.items() if c == case}
              for case in sorted(set(patients))}
    return np.stack(features).astype(np.float32), np.array(y), weights, counts, used


def refit(root, arm, training, labels, frozen, v7, heldout):
    if set(heldout) & {item["case"] for item in training}:
        raise ValueError("held-out patient leaked into fit")
    start = time.monotonic()
    dst = root / "models" / arm
    dst.mkdir(parents=True, exist_ok=False)
    config = dict(v7["models"], class_weight=None)
    def fit(which, fitter):
        X, y, weights, patient_counts, selection = fit_data(training, labels, which)
        estimator = fitter(X, y, config, sample_weight=weights)
        inventories = [{
            "patient": sweep["case"], "partition": sweep["partition"], "session": sweep["session"],
            "frame_hashes": [sweep["rows"][i]["frame_sha256"] for i in sorted({
                sweep["candidates"][j].frame_sequence for j in selection[sweep["session"]]})],
            "raw_label_archive_sha256": labels[sweep["session"]]["archive_sha256"],
        } for sweep in training if sweep["session"] in selection]
        return estimator, {"patient_class_counts": patient_counts,
                           "fit_session_manifest": inventories, "fit_patches": len(y)}
    primary, primary_receipt = fit("primary", lambda X, y, cfg, sample_weight:
                                  fit_model(X, y, cfg, 0, sample_weight=sample_weight))
    identity, identity_receipt = fit("labels", fit_anatomy_model)
    fitting_patients = sorted(set(primary_receipt["patient_class_counts"]) | set(identity_receipt["patient_class_counts"]))
    if len(fitting_patients) < 2:
        raise ValueError("no new anatomy contributed to fitting")
    bundle = {**frozen, "primary_model": primary, "anatomy_model": identity,
              "multi_anatomy_training_patients": fitting_patients}
    path = dst / "stage1_group_a_multi.joblib"
    joblib.dump(bundle, path, compress=0)
    record = {"arm": arm, "fitting_patients": fitting_patients, "withheld_patients": sorted(heldout),
              "calibration_patients": [], "parameters": config, "primary": primary_receipt, "identity": identity_receipt,
              "checkpoint_sha256": file_sha256(path), "retained_frozen_ancestral_priors": True,
              "acceptance_threshold": frozen["acceptance_threshold"], "training_seconds": time.monotonic() - start}
    write_json(dst / "training_manifest.json", record)
    write_seal(dst / "training_manifest.json")
    print(f"fitted {arm}: {fitting_patients}, {identity_receipt['fit_patches']} identity patches", flush=True)
    return path, bundle


def registry(out, sweeps, labels):
    inventory = []
    for s in sweeps:
        if s["session"] not in labels:
            continue
        label = labels[s["session"]]
        images_sha = file_sha256(s["source"] / "public/ultrasound.npz")
        acquisition_sha = file_sha256(s["spec"])
        for i, row in enumerate(s["rows"]):
            inventory.append({
                "patient": s["case"], "partition": s["partition"], "session": s["session"], "frame": i,
                "frame_sha256": row["frame_sha256"], "seed": s["declared"]["seed"], "phase": row["phase"],
                "relative_position_home_mm": row["relative_position_home_mm"],
                "actor_base_to_ee_position_m": row.get("actor_base_to_ee_position_m"),
                "actor_base_to_ee_rotation_columns": row.get("actor_base_to_ee_rotation_columns"),
                "ultrasound_archive": str(s["source"] / "public/ultrasound.npz"), "ultrasound_archive_sha256": images_sha,
                "label_archive": label["archive"], "label_archive_sha256": label["archive_sha256"],
                "acquisition_specification": str(s["spec"]), "acquisition_specification_sha256": acquisition_sha,
                "acquisition_mode": "ASSISTED" if s["case"] != "s0010" else "ARCHIVED_HISTORICAL",
                "supervision_protocol": "FROZEN_S0010_PATCH_LABELS" if s["case"] == "s0010" else "FIRST_BONE_TRACK_MATCH",
                "native_ct_sha256": s["audit"].get("native_ct_sha256"),
                "processed_label_sha256": s["audit"].get("processed_label_sha256"),
                "motion_complete": s["motion_complete"], "geometric_levels": label["geometric_levels"][i],
                "first_bone_levels": label["first_bone_visible_levels"][i],
                "patch_counts": label["per_frame"][i], "longitudinal_references_mm_evaluator_only": label["references"],
            })
    write_json(out / "dataset_registry.json", inventory)
    if inventory:
        with (out / "dataset_registry.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(inventory[0]))
            writer.writeheader()
            writer.writerows(inventory)
    near = {}
    for case in sorted({row["patient"] for row in inventory}):
        poses = [row for row in inventory if row["patient"] == case and row["actor_base_to_ee_position_m"] is not None]
        if not poses:
            continue
        pairs = cKDTree(np.asarray([row["actor_base_to_ee_position_m"] for row in poses]) * 1000.0).query_pairs(.75)
        close = cross_sessions = reverse = 0
        rt = np.asarray([row["actor_base_to_ee_rotation_columns"] for row in poses])
        limit = 1.0 + 2.0 * np.cos(np.deg2rad(.5))
        for i, j in pairs:
            if np.sum(rt[i] * rt[j]) >= limit:
                close += 1
                cross_sessions += poses[i]["session"] != poses[j]["session"]
                reverse += poses[i]["phase"] != poses[j]["phase"]
        near[case] = {"frames_with_public_pose": len(poses), "near_pose_pairs": close,
                      "cross_session_pairs": cross_sessions, "cross_phase_pairs": reverse}
    write_json(out / "pose_overlap_audit.json", {
        "within_patient_near_poses_0_75mm_and_0_5deg": near,
        "patient_partitions": "No cross-patient pose equivalence assumed",
    })


def group_report(rows):
    return {mode: aggregate(rows, mode=mode) for mode in ("full", "lower")}


def assess(args, protocol, split, bundle, sweeps, attempts):
    # No new private label file is opened until the complete frozen inference is sealed.
    root = args.output
    pred0 = export_predictions(root, "P1-Frozen", args.bundle, bundle, sweeps, protocol)
    label = {}
    development = [s for s in sweeps if s["partition"] == "development"]
    validation = [s for s in sweeps if s["partition"] == "validation"]
    for s in development:
        label[s["session"]] = label_session(s, bundle, protocol["labeling"])
    v7 = yaml.safe_load(V7.read_text())
    old_train = []
    if not args.no_fit:
        validate_capture(v7, args.historical_fit)
        old_train = historical_sweeps(args.historical_fit, bundle, fitting=True)
        for s in old_train:
            label[s["session"]] = label_session(s, bundle, protocol["labeling"], historical=True)
    integrity = verify_split([*sweeps, *old_train])
    multi_error = None
    models = {}
    if development and not args.no_fit:
        try:
            path, model = refit(root, "P1-Multi", [*old_train, *development], label, bundle, v7,
                                set(split["validation"]) | set(split["reserved_test"]))
            models["P1-Multi"] = (path, model, validation, export_predictions(
                root, "P1-Multi", path, model, validation, protocol))
        except ValueError as error:
            multi_error = str(error)
    for s in validation:
        label[s["session"]] = label_session(s, bundle, protocol["labeling"])
    registry(root, [*sweeps, *old_train], label)

    def score(arm, cohorts, pred):
        actors, scores, handoffs = pred
        scored = []
        for s in cohorts:
            name = s["session"]
            seal = validate_seal(root / "predictions" / arm / f"{name}.json")
            row = session_result(s, arm, actors[name], scores[name], label[name], protocol, bundle, handoffs[name])
            row["actor_prediction_sha256"] = seal
            scored.append(row)
        return scored

    scored = score("P1-Frozen", sweeps, pred0)
    if "P1-Multi" in models:
        _, _, cohort, pred = models["P1-Multi"]
        scored += score("P1-Multi", cohort, pred)
    write_json(root / "session_evaluation.json", scored)
    write_json(root / "integrity.json", integrity)
    write_json(root / "attempts.json", attempts)
    regression = None
    if "P1-Multi" in models:
        _, model, _, _ = models["P1-Multi"]
        regressions = historical_sweeps(args.historical_confirmation, bundle, fitting=False)
        verify_split([*sweeps, *old_train, *regressions])
        trace = []
        for s in regressions:
            primary, anatomy = score_candidates(s["candidates"], model)
            trace.append({"session_id": s["session"], **maps(s["candidates"], primary, anatomy, model, s["rows"])["full"]})
        regression_path = root / "s0010_multi_regression_actor.json"
        write_json(regression_path, {"results": trace})
        write_seal(regression_path)
        evaluation = args.historical_confirmation / "context" / EVAL_V1
        validate_seal(evaluation)
        metrics, sessions = evaluate_actor_result(read_json(regression_path), yaml.safe_load(evaluation.read_text()),
                                                   args.historical_confirmation)
        regression = {"metrics": metrics, "sessions": sessions}
        write_json(root / "s0010_multi_regression.json", regression)

    folds = {}
    if "P1-Multi" in models and len({s["case"] for s in development}) >= 2:
        for case in sorted({s["case"] for s in development}):
            train = [s for s in development if s["case"] != case]
            test = [s for s in development if s["case"] == case]
            arm = f"P1-Multi-LOO-{case}"
            if time.time() + 120 > args.stop_epoch:
                folds[case] = {"status": "GLOBAL_TIME_BUDGET"}
                continue
            try:
                path, model = refit(root, arm, [*old_train, *train], label, bundle, v7,
                                    {case, *split["validation"], *split["reserved_test"]})
                all_rows = score(arm, test, export_predictions(root, arm, path, model, test, protocol))
                scored += all_rows
                folds[case] = {"status": "EVALUATED", **group_report(all_rows)}
                write_json(root / "session_evaluation.json", scored)
            except ValueError as error:
                folds[case] = {"status": "UNAVAILABLE", "reason": str(error)}
            write_json(root / "development_leave_one_anatomy_out.json", folds)
    patients = {}
    for row in scored:
        patients.setdefault(row["patient"], {}).setdefault(row["arm"], []).append(row)
    per_patient = {case: {arm: group_report(group) for arm, group in arms.items()} for case, arms in patients.items()}
    pooled = {f"{arm}/{scope}": group_report([r for r in scored if r["arm"] == arm and r["partition"] == scope])
              for arm in ("P1-Frozen", "P1-Multi") for scope in ("development", "validation")}
    loo_rows = [r for r in scored if r["arm"].startswith("P1-Multi-LOO-")]
    pooled["P1-Multi-LOO/development"] = group_report(loo_rows)
    macro = {}
    for name, report in pooled.items():
        arm, scope = name.split("/")
        for level in ("L4", "L5"):
            for measure in ("precision_supported", "recall_supported"):
                values = []
                for case, records in per_patient.items():
                    if case not in split[scope]:
                        continue
                    arm_record = records.get(f"{arm}-{case}" if arm == "P1-Multi-LOO" else arm)
                    value = arm_record["lower"]["levels"][level][measure] if arm_record else None
                    if value is not None:
                        values.append(value)
                macro.setdefault(name, {})[f"{level}_{measure}"] = {
                    "patients": len(values), "mean": float(np.mean(values)) if values else None}
    write_json(root / "summary.json", {
        "study_protocol_sha256": file_sha256(PROTOCOL), "reference": protocol["medical_technical_reference"],
        "development_subjects_acquired": sorted({s["case"] for s in development}),
        "validation_subjects_acquired": sorted({s["case"] for s in validation}),
        "new_valid_frames": sum(len(s["rows"]) for s in sweeps),
        "new_unique_images": len({row["frame_sha256"] for s in sweeps for row in s["rows"]}),
        "multi_model_trained": "P1-Multi" in models, "multi_training_limitation": multi_error,
        "s0010_regression": regression["metrics"] if regression else None,
        "per_patient": per_patient, "pooled": pooled, "patient_macro": macro,
        "loo_folds": folds, "leakage_audit": integrity,
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("prepared", "acquired", "bundle", "historical-fit", "historical-confirmation", "output"):
        parser.add_argument("--" + field, required=True, type=Path)
    parser.add_argument("--stop-epoch", type=int, required=True)
    parser.add_argument("--no-fit", action="store_true")
    args = parser.parse_args()
    if time.time() >= args.stop_epoch:
        raise SystemExit("Study stopped before analysis at the campaign cutoff")
    protocol, split = study()
    require_hash(args.bundle, protocol["frozen_bundle_sha256"])
    bundle = joblib.load(args.bundle)
    args.output.mkdir(parents=True, exist_ok=False)
    sweeps, attempts = acquired(args, split, bundle)
    if not sweeps:
        write_json(args.output / "attempts.json", attempts)
        raise SystemExit("No eligible new ultrasound acquisition")
    assess(args, protocol, split, bundle, sweeps, attempts)


if __name__ == "__main__":
    main()
