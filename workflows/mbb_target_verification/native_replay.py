"""Replay complete acquisition prefixes, then score sealed decisions independently."""

import argparse
from collections import Counter
from pathlib import Path
import time

import nibabel as nib
import numpy as np
from scipy.spatial import cKDTree
import torch

from two_stage_navigation.acquisition_integrity import validate_actor_6dof_record
from two_stage_navigation.contracts import ultrasound_sha256
from workflows.mbb_direct_sonographic.localize import verify_session
from workflows.mbb_direct_sonographic.prepare import digest, read_json, verify, write_json
from workflows.mbb_direct_target_learning.label_pilot import POSITIVE
from workflows.mbb_target_training.evaluate import read_ledger
from workflows.mbb_target_training.models import TargetUNet
from workflows.mbb_target_training.prospective import patient_to_base
from .live import BASE, M1_SHA, RULES_SHA, T4_SHA, THRESHOLD, candidate_from_prediction, image_prediction
from .native_verifier import HypothesisAttempt, observation

JOBS = ("53660199", "53660335")
REFERENCE_SHA = "79044102231592d14a14263dd37774e55faf17d988eb1903750c4c976441d14e"
PROTOCOL = BASE / "mbb_m1_native_verifier_v1.json"


def legacy_at(frames, results, rules, index, bypass_context):
    selected, hashes, rows = [], set(), []
    for i, (frame, row) in enumerate(zip(frames, results)):
        rows.append({**row, "status": "LONGITUDINAL_CONTEXT" if row["longitudinal_context"] else row["status"]})
        if frame["image_valid"] and frame["frame_sha256"] not in hashes:
            selected.append(i)
            hashes.add(frame["frame_sha256"])
    if bypass_context and selected:
        # Diagnostic ablation of the context precondition on the same prefix.
        rows[selected[0]]["status"] = "LONGITUDINAL_CONTEXT"
    decision = verify_session(frames, rows, selected, rules)
    source = results[index]["source_for_local"]
    support = decision["support_frames"]
    linked = any(results[j].get("source_for_local") == source and results[j]["distinct_from_source"]
                 and results[j]["new_image_hash"] for j in support)
    accepted = decision["accepted"] and source in support and linked
    status = ("MULTI_VIEW_VERIFIED" if accepted else
              "SOURCE_AND_FRESH_LOCAL_SUPPORT_NOT_BOTH_INCLUDED" if decision["accepted"] else decision["status"])
    return {**decision, "frame": index, "source_frame": source, "status": status, "accepted": accepted,
            "contradictions": [p for p in decision["pairs"] if p["p95_mm"] > rules["max_disagreement_mm"]]}


def predict_recordings(prior, checkpoint, t4, output):
    protocol_sha = digest(PROTOCOL)
    rules = read_json(BASE / "mbb_direct_sonographic_v2.json")
    verify(BASE / "mbb_direct_sonographic_v2.json", RULES_SHA)
    verify(checkpoint, M1_SHA)
    verify(t4, T4_SHA)
    torch.set_num_threads(1)
    model = TargetUNet(t4, False)
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True)["state"])
    model.eval()
    report = {"protocol_sha256": protocol_sha, "M1_sha256": M1_SHA, "threshold": THRESHOLD, "sessions": {}}
    for job in JOBS:
        started = time.monotonic()
        folder = prior / f"robot-{job}/session"
        seal = folder / "direct_target_actor.sha256"
        for line in seal.read_text().splitlines():
            expected, name = line.split()
            verify(folder / name, expected)
        actor = read_json(folder / "direct_target_actor.json")
        pose = read_ledger(folder / "public/frames.jsonl")
        with np.load(folder / "public/ultrasound.npz", allow_pickle=False) as archive:
            images = archive["ultrasound"]
        with np.load(folder / "direct_target_heatmaps.npz", allow_pickle=False) as archive:
            archived_heatmaps = archive["heatmaps"]
        run = read_json(folder / "actor_result.json")
        l5_boundary = run["stage1_region"]["ambiguous_z"][0]
        if not len(actor["frames"]) == len(images) == len(pose) == 126:
            raise ValueError("unexpected archive size")
        a0, a1, a2, predictions, hashes, previous_groups = [], [], [], [], set(), []
        windows = actor["local_attempts"]
        active, last_heat_error = None, 0.
        for i, (frame, image, archived) in enumerate(zip(pose, images, actor["frames"])):
            if (frame["frame_sequence"] != i or ultrasound_sha256(image) != frame["frame_sha256"]
                    or archived["acquisition_id"] != frame["acquisition_id"]):
                raise ValueError("recording order or identity differs")
            prediction = {}
            if frame["image_valid"]:
                validate_actor_6dof_record(frame)
                model_result = image_prediction(model, image)
                prediction = candidate_from_prediction(model_result, frame, rules)
                last_heat_error = max(last_heat_error, float(np.max(np.abs(model_result["heatmaps"][0] - archived_heatmaps[i]))))
                if any(prediction[k] != archived[k] for k in ("status", "direct_candidate", "model_detected",
                                                              "candidate_xyz_mm", "candidate_extent_mm")):
                    raise ValueError(f"frozen prediction region changes at {job}:{i}")
            current = {**archived, **prediction}
            predictions.append(current)
            if current["local"]:
                a0.append(legacy_at(pose[:i+1], predictions, rules, i, False))
                a1.append(legacy_at(pose[:i+1], predictions, rules, i, True))
                if active is None:
                    raise ValueError("local observation outside a declared attempt")
                source_index, attempt = active
                obs = observation(frame, current, l5_boundary, pose[source_index]["acquisition_id"],
                                  len(a2))
                if attempt is not None:
                    attempt.add(obs)
                last_command = windows[len(a2)]["first_command_index"] + len(windows[len(a2)]["planned_commands"]) - 1
                if current["local_command_index"] == last_command:
                    decision = (attempt.decision(previous_groups) if attempt is not None else
                                {"source_frame": source_index, "accepted": False, "status": "OUTSIDE_STAGE1_L5_COMMAND_BAND",
                                 "latest_observed_frame": i, "associations": [], "hypotheses": [], "pairs": [],
                                 "contradictions": [], "region_xyz_mm": [], "support_frames": []})
                    a2.append(decision)
                    if attempt:
                        previous_groups.extend(attempt.groups[g["id"]] for g in decision["hypotheses"] if g["independently_supported"])
                    active = None
            elif len(a2) < len(windows) and windows[len(a2)]["source_frame"] == i:
                source = observation(frame, current, l5_boundary)
                active = (i, HypothesisAttempt(source, len(a2), rules, hashes)
                          if source.l5_command_band and source.image_hash not in hashes else None)
            hashes.add(frame["frame_sha256"])
        if active or len(a2) != len(windows):
            raise ValueError(f"{job}: completed {len(a2)}/{len(windows)} windows, active={bool(active)}, "
                             f"max heatmap difference={last_heat_error:.9g}")
        if [x["status"] for x in a0] != [x["status"] for x in actor["verification_steps"]]:
            raise ValueError("historical decisions not reproduced")
        report["sessions"][job] = {"frames_processed": len(pose), "historical_capture_sha256": digest(seal),
                                   "max_heatmap_absolute_error": last_heat_error,
                                   "seconds": time.monotonic() - started, "A0": a0, "A1": a1, "A2": a2,
                                   "A2_first_acceptance_frame": next(
                                       (d["latest_observed_frame"] for d in a2 if d["accepted"]), None)}
    output.mkdir(parents=True, exist_ok=True)
    path = output / "REPLAY_DECISIONS.json"
    write_json(path, report)
    (output / "REPLAY_DECISIONS.sha256").write_text(f"{digest(path)}  {path.name}\n")


def evaluate_decisions(prior, reference, labels, output):
    path = output / "REPLAY_DECISIONS.json"
    verify(path, (output / "REPLAY_DECISIONS.sha256").read_text().split()[0])
    report = read_json(path)
    verify(PROTOCOL, report["protocol_sha256"])
    verify(reference, REFERENCE_SHA)
    verify(labels, read_json(BASE / "mbb_direct_target_learning_v1.json")["label_map_sha256"])
    provenance = {line.split()[1]: line.split()[0] for line in (prior / "SHA256SUMS").read_text().splitlines()}
    affine = nib.load(labels).affine
    with np.load(reference, allow_pickle=False) as ref:
        core, envelope = cKDTree(ref["annotation_core"]), cKDTree(ref["annotation_uncertainty_region"])
    summary, incorrect, correct = {}, 0, 0
    for job, run in report["sessions"].items():
        public = read_ledger(prior / f"robot-{job}/session/public/frames.jsonl")
        label_path = f"review-{job}/frame_results.json"
        native_path = f"robot-{job}/session/privileged/full_pose_replay.jsonl"
        evidence = read_json(prior / label_path)
        verify(prior / label_path, provenance[label_path])
        verify(prior / native_path, provenance[native_path])
        native = read_ledger(prior / native_path)
        cases = {"frames": run["frames_processed"]}
        for config in ("A0", "A1", "A2"):
            originals = run[config]
            accepted = []
            for d in originals:
                if not d["accepted"]:
                    continue
                support = []
                for index in d["support_frames"]:
                    e = evidence[index]
                    if any(e[k] != public[index][k] or native[index][k] != public[index][k]
                           for k in ("acquisition_id", "frame_sha256")):
                        raise ValueError("offline evaluation joined different images")
                    support.append({k: e[k] for k in ("frame_sequence", "visibility", "image_supported_core_columns",
                                                     "center_to_qualified_echo_mm", "core_center_distance_mm",
                                                     "envelope_center_distance_mm")})
                i = support[0]["frame_sequence"]
                rotation, translation = patient_to_base(public[i], native[i])
                points = np.asarray(d["region_xyz_mm"])
                mapped = nib.affines.apply_affine(affine, ((points - translation) @ rotation) / 1.5)
                median_point = nib.affines.apply_affine(affine, ((np.median(points, axis=0) - translation) @ rotation) / 1.5)
                target_core = float(core.query(median_point)[0])
                median_region = float(np.median(core.query(mapped)[0]))
                correct_support = all(e["visibility"] in POSITIVE and e["image_supported_core_columns"] > 0
                                      and e["center_to_qualified_echo_mm"] is not None
                                      and e["center_to_qualified_echo_mm"] <= 2 for e in support)
                valid = correct_support and target_core <= 2 and median_region <= 2
                if config == "A2":
                    incorrect += int(not valid)
                    correct += int(valid)
                accepted.append({"source_frame": d["source_frame"],
                                 "decision_frame": d.get("latest_observed_frame", d.get("frame")),
                                 "support": support, "independently_correct": valid,
                                 "median_point_core_mm": target_core, "median_region_core_mm": median_region,
                                 "median_point_envelope_mm": float(envelope.query(median_point)[0]),
                                 "max_disagreement_mm": d["max_disagreement_mm"], "extent_mm": d["diameter_mm"]})
            cases[config] = {"decisions": len(originals), "status_counts": dict(Counter(x["status"] for x in originals)),
                             "acceptances": accepted}
        summary[job] = cases
    final = {"sessions": summary, "incorrect_native_replay_acceptances": incorrect,
             "correct_native_replay_acceptances": correct,
             "fresh_execution_authorized_by_replay": incorrect == 0 and correct > 0,
             "sealed_decisions_sha256": digest(path), "protocol_sha256": report["protocol_sha256"],
             "anatomical_scoring": "checksum-verified archived first-visible L5 echo labels, frozen reference geometry, and achieved native pose"}
    write_json(output / "REPLAY_EVALUATION.json", final)
    print(final, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=("decisions", "evaluate"))
    for k in ("prior", "checkpoint", "t4", "reference", "labels", "output"):
        cli.add_argument(f"--{k}", type=Path)
    args = cli.parse_args()
    if args.mode == "decisions":
        predict_recordings(args.prior, args.checkpoint, args.t4, args.output)
    else:
        evaluate_decisions(args.prior, args.reference, args.labels, args.output)

