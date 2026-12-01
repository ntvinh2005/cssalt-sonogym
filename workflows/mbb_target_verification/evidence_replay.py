"""Run and seal chronological A3 decisions and image-only diagnostic cohorts."""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from two_stage_navigation.contracts import ultrasound_sha256
from workflows.mbb_direct_sonographic.prepare import digest, read_json, verify, write_json
from workflows.mbb_target_training.evaluate import read_ledger
from workflows.mbb_target_training.models import TargetUNet
from .evidence_verifier import CONFIRMATION_ELIGIBLE, PROPOSAL_ONLY, EvidenceAttempt, role
from .image_echo import echo_for
from .live import BASE, M1_SHA, RULES_SHA, T4_SHA, THRESHOLD, candidate_from_prediction, image_prediction
from .native_replay import JOBS, PROTOCOL as HISTORICAL_PROTOCOL, evaluate_decisions
from .native_verifier import observation

CONFIG = BASE / "mbb_m1_evidence_confirmation_v1.json"


def seal(out, name, data):
    path = out / f"{name}.json"
    write_json(path, data)
    (out / f"{name}.sha256").write_text(f"{digest(path)}  {path.name}\n")


def load_seal(out, name):
    path = out / f"{name}.json"
    verify(path, (out / f"{name}.sha256").read_text().split()[0])
    return read_json(path)


def replay(prior, historical, output):
    base = load_seal(historical, "REPLAY_DECISIONS")
    rules = read_json(BASE / "mbb_direct_sonographic_v2.json")
    verify(BASE / "mbb_direct_sonographic_v2.json", RULES_SHA)
    config = read_json(CONFIG)
    sessions = {}
    for job in JOBS:
        folder = prior / f"robot-{job}/session"
        receipt = folder / "direct_target_actor.sha256"
        verify(receipt, base["sessions"][job]["historical_capture_sha256"])
        for line in receipt.read_text().splitlines():
            expected, filename = line.split()
            verify(folder / filename, expected)
        frames = read_ledger(folder / "public/frames.jsonl")
        actor = read_json(folder / "direct_target_actor.json")
        l5 = read_json(folder / "actor_result.json")["stage1_region"]["ambiguous_z"][0]
        with np.load(folder / "public/ultrasound.npz", allow_pickle=False) as archive:
            images = archive["ultrasound"]
        if not len(frames) == len(actor["frames"]) == len(images) == base["sessions"][job]["frames_processed"]:
            raise ValueError("archive length differs from the re-inferred historical replay")
        windows, hashes, previous, attempts, events = actor["local_attempts"], set(), [], [], []
        tracker = None
        for i, (f, p, image) in enumerate(zip(frames, actor["frames"], images)):
            if i != f["frame_sequence"] or p["acquisition_id"] != f["acquisition_id"] or ultrasound_sha256(image) != f["frame_sha256"]:
                raise ValueError("replay order or image identity differs")
            echo = echo_for(image, p, rules, config)
            obs = observation(f, p, l5, tracker.source.acquisition if p["local"] and tracker else None,
                              tracker.index if p["local"] and tracker else None)
            record = {"frame": i, "acquisition": obs.acquisition, "image_hash": obs.image_hash, "echo": echo,
                      "role": role(obs, echo, rules), "confidence": obs.confidence, "extent_mm": obs.extent_mm,
                      "candidate_pixels": p.get("candidate_pixels", []), "center_rc": p.get("row_col", []),
                      "region_xyz_mm": obs.region_mm, "source": obs.source, "attempt": obs.attempt}
            events.append(record)
            if p["local"]:
                if tracker is None or p["source_for_local"] != tracker.source.frame:
                    raise ValueError("local observation not dispatched for the open source")
                record["association"] = tracker.add(obs, echo)["association"]
                window = windows[tracker.index]
                if p["local_command_index"] == window["first_command_index"] + len(window["planned_commands"]) - 1:
                    decision = tracker.decision(previous)
                    attempts.append(decision)
                    previous.extend(tracker.groups[g["id"]] for g in decision["hypotheses"] if g["independently_supported"])
                    tracker = None
            elif len(attempts) < len(windows) and windows[len(attempts)]["source_frame"] == i:
                tracker = EvidenceAttempt(obs, echo, len(attempts), rules, hashes)
                record["association"] = "DISCOVERY_PROPOSAL"
            hashes.add(obs.image_hash)
        if tracker or len(attempts) != len(windows):
            raise ValueError("historical source windows incomplete")
        sessions[job] = {"frames_processed": len(events), "historical_capture_sha256": digest(receipt),
                         "frames": events, "A3": attempts,
                         "first_A3_release": next((d["latest_observed_frame"] for d in attempts if d["accepted"]), None)}
    output.mkdir(parents=True, exist_ok=True)
    seal(output, "A3_DECISIONS", {"protocol_sha256": digest(CONFIG),
                                  "historical_decisions_sha256": digest(historical / "REPLAY_DECISIONS.json"),
                                  "sessions": sessions})


def evaluate(prior, historical, reference, labels, output, tests_log):
    decisions = load_seal(output, "A3_DECISIONS")
    verify(CONFIG, decisions["protocol_sha256"])
    verify(historical / "REPLAY_DECISIONS.json", decisions["historical_decisions_sha256"])
    base = load_seal(historical, "REPLAY_DECISIONS")
    # Feed only A3 confirming frames and vertices to the unchanged historical scorer.
    adapted = output / "historical_scorer_adapter"
    adapted.mkdir(exist_ok=True)
    report = {"protocol_sha256": digest(HISTORICAL_PROTOCOL), "source_a3_seal": digest(output / "A3_DECISIONS.json"),
              "sessions": {}}
    for job, run in decisions["sessions"].items():
        report["sessions"][job] = {"frames_processed": run["frames_processed"], "A0": [], "A1": [], "A2": run["A3"]}
        known = base["sessions"][job]
        if run["historical_capture_sha256"] != known["historical_capture_sha256"]:
            raise ValueError("A3 and historical replay differ in provenance")
        for d in run["A3"]:
            if d["accepted"] and any(run["frames"][i]["role"] != CONFIRMATION_ELIGIBLE for i in d["support_frames"]):
                raise ValueError("a proposal entered the evaluator's accepted support")
    seal(adapted, "REPLAY_DECISIONS", report)
    evaluate_decisions(prior, reference, labels, adapted)
    scoring = read_json(adapted / "REPLAY_EVALUATION.json")
    correct, incorrect = scoring["correct_native_replay_acceptances"], scoring["incorrect_native_replay_acceptances"]
    regression = tests_log.read_text()
    passed_tests = regression.rstrip().endswith("OK") and "FAILED" not in regression and "Ran " in regression
    historical_parity = read_json(historical / "HISTORICAL_PARITY.json")["identical_A0_A1_A2"]
    result = {"sessions": {j: s["A2"] for j, s in scoring["sessions"].items()},
              "correct_a3_replay_acceptances": correct, "incorrect_a3_replay_acceptances": incorrect,
              "fresh_execution_authorized_by_replay": bool(correct and not incorrect and passed_tests and historical_parity),
              "sealed_decisions_sha256": digest(output / "A3_DECISIONS.json"),
              "protocol_sha256": digest(CONFIG), "regression_sha256": digest(tests_log),
              "all_regression_tests_pass": passed_tests, "historical_parity": historical_parity,
              "input_boundary": "Raw B-mode, frozen M1 component, achieved public pose, Stage 1 L5 command routing; labels opened after seal"}
    write_json(output / "A3_EVALUATION.json", result)
    print(result, flush=True)


def diagnostic(cohorts, checkpoint, t4, output):
    rules, config = read_json(BASE / "mbb_direct_sonographic_v2.json"), read_json(CONFIG)
    verify(BASE / "mbb_direct_sonographic_v2.json", RULES_SHA)
    verify(checkpoint, M1_SHA)
    verify(t4, T4_SHA)
    torch.set_num_threads(1)
    model = TargetUNet(t4, False)
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True)["state"])
    model.eval()
    report = {}
    for root in cohorts:
        archived = read_json(root / "prediction_seal.json")
        verify(root / "M1_original.npz", archived["predictions"]["M1_original.npz"])
        with np.load(root / "M1_original.npz", allow_pickle=False) as data:
            original = data["score"].copy()
        with np.load(root / "review_data.npz", allow_pickle=False) as data:
            images, poses = data["images"], data["pose"]
        frames = []
        for i, (img, p) in enumerate(zip(images, poses)):
            if ultrasound_sha256(img) != archived["frame_sha256"][i]:
                raise ValueError("diagnostic B-mode differs from sealed cohort")
            frame = {"actor_base_to_ee_position_m": p[:3], "actor_base_to_ee_rotation_columns": p[3:].reshape(3, 3)}
            pred = candidate_from_prediction(image_prediction(model, img), frame, rules)
            if pred["model_detected"] != bool(original[i] >= THRESHOLD):
                raise ValueError("diagnostic inference changed frozen decision")
            frames.append({"frame": i, "hash": archived["frame_sha256"][i], "detected": pred["model_detected"],
                           "candidate_pixels": pred["candidate_pixels"], "center_rc": pred["row_col"],
                           "echo": echo_for(img, pred, rules, config), "confidence": pred["confidence"],
                           "within_extent_limit": pred["direct_candidate"]})
        report[str(len(images))] = {"source": str(root), "frames": frames}
    output.mkdir(parents=True, exist_ok=True)
    seal(output, "DIAGNOSTIC_DECISIONS", report)


def score_diagnostic(output):
    report = load_seal(output, "DIAGNOSTIC_DECISIONS")
    results = {}
    for name, cohort in report.items():
        historical = read_json(Path(cohort["source"]) / "M1_original.json")["frames"]
        summary = {}
        for frame, label in zip(cohort["frames"], historical, strict=True):
            if frame["hash"] != label["frame_sha256"]:
                raise ValueError("diagnostic label not paired to the sealed image")
            v = label["visibility"]
            row = summary.setdefault(v, Counter())
            row["total"] += 1
            row["m1_detected"] += int(frame["detected"])
            row["retained_by_echo"] += int(frame["detected"] and frame["echo"]["passes"])
            row["retained_by_echo_and_extent"] += int(frame["within_extent_limit"] and frame["echo"]["passes"])
            row["m1_rejected_by_echo"] += int(frame["detected"] and not frame["echo"]["passes"])
        results[name] = {k: dict(v) for k, v in summary.items()}
    write_json(output / "DIAGNOSTIC_EVALUATION.json", results)
    print(results, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=("decisions", "evaluate", "diagnostic", "score-diagnostic"))
    for key in ("prior", "historical", "reference", "labels", "output", "checkpoint", "t4", "tests-log"):
        cli.add_argument(f"--{key}", type=Path)
    cli.add_argument("--cohorts", nargs=2, type=Path)
    a = cli.parse_args()
    if a.mode == "decisions":
        replay(a.prior, a.historical, a.output)
    elif a.mode == "evaluate":
        evaluate(a.prior, a.historical, a.reference, a.labels, a.output, a.tests_log)
    elif a.mode == "diagnostic":
        diagnostic(a.cohorts, a.checkpoint, a.t4, a.output)
    else:
        score_diagnostic(a.output)

