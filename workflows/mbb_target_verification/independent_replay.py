"""Seal chronological A4 decisions and apply the unchanged anatomical scorer."""

import argparse
from pathlib import Path

from two_stage_navigation.contracts import ultrasound_sha256
from workflows.mbb_direct_sonographic.prepare import digest, read_json, verify, write_json
from workflows.mbb_target_training.evaluate import read_ledger
import numpy as np

from .evidence_replay import load_seal, seal
from .evidence_verifier import CONFIRMATION_ELIGIBLE, role
from .feasibility import FEASIBILITY_FIELDS
from .independent_live import CONFIG, protocol
from .independent_verifier import DISCOVERY_PROPOSAL_ONLY, IndependentAttempt, discovery_role
from .live import BASE, RULES_SHA
from .native_replay import JOBS, PROTOCOL, evaluate_decisions
from .native_verifier import observation


def verify_historical_parity(archived, historical, a3, output):
    old_native = load_seal(archived / "historical", "REPLAY_DECISIONS")
    old_a3 = load_seal(archived / "replay", "A3_DECISIONS")
    native = load_seal(historical, "REPLAY_DECISIONS")
    rerun_a3 = load_seal(a3, "A3_DECISIONS")
    verify(historical / "REPLAY_DECISIONS.json", rerun_a3["historical_decisions_sha256"])
    for job in JOBS:
        for key in ("frames_processed", "historical_capture_sha256", "A0", "A1", "A2"):
            if native["sessions"][job][key] != old_native["sessions"][job][key]:
                raise ValueError(f"{job} differs on {key}")
        if rerun_a3["sessions"][job] != old_a3["sessions"][job]:
            raise ValueError(f"{job} differs on A3")
    if rerun_a3["protocol_sha256"] != old_a3["protocol_sha256"]:
        raise ValueError("A3 protocol differs")
    write_json(output, {"identical_A0_A1_A2_A3": True,
                        "reproduced_A0_A1_A2_sha256": digest(historical / "REPLAY_DECISIONS.json"),
                        "reproduced_A3_sha256": digest(a3 / "A3_DECISIONS.json"),
                        "archived_A0_A1_A2_sha256": digest(archived / "historical/REPLAY_DECISIONS.json"),
                        "archived_A3_sha256": digest(archived / "replay/A3_DECISIONS.json"),
                        "max_archived_heatmap_difference": {
                            job: native["sessions"][job]["max_heatmap_absolute_error"] for job in JOBS}})

def replay(prior, historical, a3_path, output):
    a3 = load_seal(a3_path, "A3_DECISIONS")
    verify(historical / "REPLAY_DECISIONS.json", a3["historical_decisions_sha256"])
    base = load_seal(historical, "REPLAY_DECISIONS")
    rules_path = BASE / "mbb_direct_sonographic_v2.json"
    verify(rules_path, RULES_SHA)
    rules = read_json(rules_path)
    protocol(CONFIG)
    sessions = {}
    for job in JOBS:
        folder = prior / f"robot-{job}/session"
        receipt = folder / "direct_target_actor.sha256"
        previous_run = a3["sessions"][job]
        verify(receipt, base["sessions"][job]["historical_capture_sha256"])
        verify(receipt, previous_run["historical_capture_sha256"])
        for row in receipt.read_text().splitlines():
            expected, filename = row.split()
            verify(folder / filename, expected)
        frames = read_ledger(folder / "public/frames.jsonl")
        actor = read_json(folder / "direct_target_actor.json")
        if actor["actor_fields"] != list(FEASIBILITY_FIELDS):
            raise ValueError("archived actor contract changed")
        l5_boundary = read_json(folder / "actor_result.json")["stage1_region"]["ambiguous_z"][0]
        with np.load(folder / "public/ultrasound.npz", allow_pickle=False) as archive:
            images = archive["ultrasound"]
        windows = actor["local_attempts"]
        hashes, previous, attempts, events = set(), [], [], []
        tracker, released_at = None, None
        for frame, prediction, record, image in zip(frames, actor["frames"], previous_run["frames"], images, strict=True):
            i = frame["frame_sequence"]
            if (i != len(events) or i != record["frame"] or prediction["acquisition_id"] != record["acquisition"]
                    or ultrasound_sha256(image) != frame["frame_sha256"] or frame["frame_sha256"] != record["image_hash"]):
                raise ValueError("A4 frame differs from previously sealed public inputs")
            public = {key: frame[key] for key in FEASIBILITY_FIELDS}
            echo = record["echo"]
            local = prediction["local"]
            obs = observation(public, prediction, l5_boundary, tracker.source.acquisition if local and tracker else None,
                              tracker.index if local and tracker else None)
            if role(obs, echo, rules) != record["role"]:
                raise ValueError("A3 image-only eligibility differs")
            event = {**record, "local": local, "image_valid": obs.integrity,
                     "role": record["role"] if local else discovery_role(obs, echo, rules),
                     "beyond_first_a4_release": released_at is not None}
            events.append(event)
            if local:
                if tracker is None or prediction["source_for_local"] != tracker.source.frame:
                    raise ValueError("local image was not dispatched for the open attempt")
                event["association"] = tracker.add(obs, echo)["association"]
                window = windows[tracker.index]
                if prediction["local_command_index"] == window["first_command_index"] + len(window["planned_commands"]) - 1:
                    decision = tracker.decision(previous)
                    decision["beyond_first_a4_release"] = released_at is not None
                    attempts.append(decision)
                    if decision["accepted"] and released_at is None:
                        released_at = i
                    previous.extend(tracker.groups[g["id"]] for g in decision["hypotheses"] if g["independently_supported"])
                    tracker = None
            elif len(attempts) < len(windows) and windows[len(attempts)]["source_frame"] == i:
                tracker = IndependentAttempt(obs, echo, len(attempts), rules, hashes)
                event["association"] = DISCOVERY_PROPOSAL_ONLY
            hashes.add(obs.image_hash)
        if tracker or len(attempts) != len(windows):
            raise ValueError("incomplete historical attempt")
        sessions[job] = {"frames_processed": len(events), "valid_images": sum(x["image_valid"] for x in events),
                         "historical_capture_sha256": digest(receipt), "frames": events, "A4": attempts,
                         "first_A4_release": released_at}
    output.mkdir(parents=True, exist_ok=False)
    seal(output, "A4_DECISIONS", {"protocol_sha256": digest(CONFIG),
                                  "historical_decisions_sha256": digest(historical / "REPLAY_DECISIONS.json"),
                                  "a3_decisions_sha256": digest(a3_path / "A3_DECISIONS.json"),
                                  "actor_fields": list(FEASIBILITY_FIELDS), "sessions": sessions})


def evaluate(prior, historical, reference, labels, output, tests_log, parity):
    decisions = load_seal(output, "A4_DECISIONS")
    verify(CONFIG, decisions["protocol_sha256"])
    verify(historical / "REPLAY_DECISIONS.json", decisions["historical_decisions_sha256"])
    adapted = output / "historical_scorer_adapter"
    adapted.mkdir()
    report = {"protocol_sha256": digest(PROTOCOL), "source_a4_seal": digest(output / "A4_DECISIONS.json"),
              "sessions": {}}
    for job, run in decisions["sessions"].items():
        for d in run["A4"]:
            if d["accepted"] and (len(d["support_frames"]) < 2 or any(
                    i == d["source_frame"] or not run["frames"][i]["local"]
                    or run["frames"][i]["role"] != CONFIRMATION_ELIGIBLE for i in d["support_frames"])):
                raise ValueError("a discovery source or ineligible frame entered anatomical scoring")
        report["sessions"][job] = {"frames_processed": run["frames_processed"], "A0": [], "A1": [], "A2": run["A4"]}
    seal(adapted, "REPLAY_DECISIONS", report)
    evaluate_decisions(prior, reference, labels, adapted)
    scoring = read_json(adapted / "REPLAY_EVALUATION.json")
    correct, incorrect = scoring["correct_native_replay_acceptances"], scoring["incorrect_native_replay_acceptances"]
    tests = tests_log.read_text()
    passed_tests = tests.rstrip().endswith("OK") and "FAILED" not in tests and "Ran " in tests
    parity_receipt = read_json(parity)
    historical_parity = bool(parity_receipt["identical_A0_A1_A2_A3"] and
                             parity_receipt["reproduced_A3_sha256"] == decisions["a3_decisions_sha256"] and
                             parity_receipt["reproduced_A0_A1_A2_sha256"] == decisions["historical_decisions_sha256"])
    public_boundary = decisions["actor_fields"] == list(FEASIBILITY_FIELDS)
    result = {"sessions": {job: value["A2"] for job, value in scoring["sessions"].items()},
              "correct_a4_replay_acceptances": correct, "incorrect_a4_replay_acceptances": incorrect,
              "fresh_execution_authorized_by_replay": bool(not incorrect and passed_tests and historical_parity and public_boundary),
              "sealed_decisions_sha256": digest(output / "A4_DECISIONS.json"), "protocol_sha256": digest(CONFIG),
              "regression_sha256": digest(tests_log), "parity_sha256": digest(parity),
              "all_regression_tests_pass": passed_tests, "historical_parity": historical_parity,
              "public_actor_information_boundary": public_boundary}
    write_json(output / "A4_EVALUATION.json", result)
    print(result, flush=True)


def verify_fresh_gate(root, config, tests):
    gate = read_json(root / "A4_EVALUATION.json")
    verify(root / "A4_DECISIONS.json", gate["sealed_decisions_sha256"])
    verify(root / "HISTORICAL_PARITY.json", gate["parity_sha256"])
    verify(tests, gate["regression_sha256"])
    verify(config, gate["protocol_sha256"])
    if (not gate["fresh_execution_authorized_by_replay"] or not gate["historical_parity"]
            or not gate["all_regression_tests_pass"] or not gate["public_actor_information_boundary"]
            or gate["incorrect_a4_replay_acceptances"]):
        raise ValueError("A4 did not clear the frozen independent replay gate")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("decisions", "evaluate", "parity"))
    for key in ("prior", "historical", "a3", "archived", "output", "reference", "labels", "tests-log", "parity"):
        parser.add_argument(f"--{key}", type=Path)
    opts = parser.parse_args()
    if opts.mode == "decisions":
        replay(opts.prior, opts.historical, opts.a3, opts.output)
    elif opts.mode == "parity":
        verify_historical_parity(opts.archived, opts.historical, opts.a3, opts.output)
    else:
        evaluate(opts.prior, opts.historical, opts.reference, opts.labels, opts.output, opts.tests_log, opts.parity)
