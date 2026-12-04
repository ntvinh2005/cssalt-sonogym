"""Prepare and run the matched R4 and expanded anatomy-held-out experiment."""

import argparse
from datetime import datetime, timezone
from pathlib import Path
import time

from run_stage1_confirmation import file_sha256, read_json, validate_seal, write_json, write_seal

from .stage1_learned_evaluate import evaluate_case
from .stage1_learned_labels import BASELINE, PROTOCOL, prepare
from .stage1_learned_surface import fit, predict
from .stage1_multilane_actor import ultrasound_cloud
from .stage1_multilane_evaluate import evaluate

COHORT = Path("experiments/multi_anatomy/stage1_scaled_surface/cohort.json")


def link(path, target):
    if path.is_symlink():
        if path.resolve(strict=True) != target.resolve(strict=True):
            raise ValueError(f"input changed at {path}")
        return
    path.symlink_to(target.resolve(strict=True), target_is_directory=True)


def prepare_cohort(study, original_raster):
    cohort = read_json(COHORT)
    reference = read_json(PROTOCOL)
    base = study / "matched"
    for folder in ("acquisitions", "clouds", "prepared"):
        (base / folder).mkdir(parents=True, exist_ok=True)
    audit_source = study / "prepared/boundary_audit.json"
    original_audit = original_raster / "prepared/boundary_audit.json"
    validate_seal(audit_source)
    validate_seal(original_audit)
    audit = read_json(audit_source)
    source_audit = read_json(original_audit)
    sessions = {}
    requests = [(c, c, original_raster) for c in cohort["archived_cases"]]
    requests += [(c, c, study) for c in cohort["new_cases"]]
    recovery = cohort["recovery_case"]
    requests.append((f"{recovery}_recovery", recovery, study))
    raster_cfg = read_json(BASELINE)
    for session, case, source in requests:
        capture = source / "acquisitions" / f"{case}_raster"
        summary_path = capture / "summary.json"
        preflight_path = source / "acquisitions" / f"{case}_preflight" / "summary.json"
        summary = read_json(summary_path) if summary_path.exists() else {}
        count = summary.get("valid_raster_samples", 0)
        record = {"anatomy": case, "capture_path": str(capture), "represented": False,
                  "capture": summary, "preflight": read_json(preflight_path) if preflight_path.exists() else {}}
        sessions[session] = record
        if not count or summary.get("status") == "FAILED":
            record["reason"] = "no valid complete capture archive"
            continue
        required = ("public/frames.jsonl", "public/ultrasound.npz",
                    "privileged/annotations.jsonl", "privileged/raw_labels.npz")
        if not all((capture / name).is_file() for name in required):
            record["reason"] = "incomplete capture archive"
            continue
        if source == original_raster:
            audit[session] = source_audit[case]
            link(base / "clouds" / session, source / "clouds" / case)
        else:
            audit[session] = audit[case]
            directory = base / "clouds" / session
            if not (directory / "actor/seal.sha256").is_file():
                ultrasound_cloud(capture / "public", directory / "actor", raster_cfg)
            if not (directory / "evaluator/metrics.json").is_file():
                evaluate(capture, directory / "actor", directory / "evaluator", audit[session], raster_cfg)
        link(base / "acquisitions" / f"{session}_raster", capture)
        record["represented"] = True
        record["summary_sha256"] = file_sha256(summary_path)
        if (capture / "raster_commands.jsonl").is_file():
            record["waypoints_sha256"] = file_sha256(capture / "raster_commands.jsonl")
        print(session, count, "validated reconstruction", flush=True)
    inputs = {s:v["anatomy"] for s,v in sessions.items() if v["represented"]}
    anatomy_ids = list(dict.fromkeys(inputs.values()))
    config = {**reference, "base_commit": cohort["base_commit"],
              "frame_counts": {s:sessions[s]["capture"]["valid_raster_samples"] for s in inputs},
              "session_anatomies": inputs, "folds": {f"F{i}":c for i,c in enumerate(anatomy_ids,1)}}
    path = base / "prepared/boundary_audit.json"
    write_json(path, audit)
    write_seal(path)
    path = study / "acquisition.json"
    write_json(path, sessions)
    write_seal(path)
    path = study / "protocol.json"
    write_json(path, config)
    write_seal(path)
    prepare(base, study / "data", config, path)


def frozen_schedule(study, prior, cfg):
    cohort = read_json(COHORT)
    archived = read_json(PROTOCOL)
    archived_hash = validate_seal(prior / "data/dataset.json")
    result = []
    for fold, held in archived["folds"].items():
        model = prior / "folds" / fold
        seal = validate_seal(model / "frozen.json")
        receipt = read_json(model / "frozen.json")
        if (receipt["held_out"] != held or receipt["checkpoint_sha256"] != cohort["frozen_r4_checkpoints"][fold]
                or receipt["threshold"] != cohort["frozen_r4_thresholds"][fold]
                or receipt["dataset_manifest_sha256"] != archived_hash
                or file_sha256(model / "checkpoint.pt") != receipt["checkpoint_sha256"]):
            raise ValueError(f"original frozen R4 identity mismatch in {fold}")
        for case, anatomy in cfg["session_anatomies"].items():
            # For the old three anatomies, only their original held-out checkpoint is eligible.
            if anatomy in cohort["archived_cases"] and anatomy != held:
                continue
            result.append((fold, case, seal))
    return result


def check_limit(deadline, minimum=30):
    if deadline and time.time() + minimum >= deadline:
        raise TimeoutError("campaign compute cutoff approaching")


def frozen_r4(study, prior, cfg, deadline):
    schedule = frozen_schedule(study, prior, cfg)
    base = study / "matched"
    entries = []
    for fold, case, model_seal in schedule:
        check_limit(deadline)
        model = prior / "folds" / fold
        branch = study / "frozen" / fold
        output = branch / "actor" / case
        expected = branch / "evaluation" / case / "metrics.json"
        if case in read_json(COHORT)["archived_cases"]:
            link_parent = expected.parent.parent
            link_parent.mkdir(parents=True, exist_ok=True)
            output.parent.mkdir(parents=True, exist_ok=True)
            link(output, prior / "actor" / case)
            # Historical acquisitions have this same sole eligible frozen prediction.
            # Rescore against the sealed current matched reference denominators.
        elif not (output / "actor.sha256").exists():
            predict(base / "acquisitions" / f"{case}_raster/public", model, output, cfg, case=case)
        if not expected.exists():
            evaluate_case(base, branch, fold, case, cfg, data_dir=study / "data", model=model,
                          frozen_training_data=prior / "data", diagnostics=False)
        metrics = read_json(expected)
        actor_seal = validate_seal(output / "actor.json")
        if metrics["actor_seal_sha256"] != actor_seal:
            raise ValueError("frozen score provenance mismatch")
        entries.append({"fold": fold, "session": case, "anatomy": cfg["session_anatomies"][case],
                        "metrics": str(expected), "metrics_sha256": file_sha256(expected),
                        "actor_seal_sha256": actor_seal, "checkpoint_seal_sha256": model_seal})
    receipt = study / "frozen_r4.json"
    write_json(receipt, {"completed_at": datetime.now(timezone.utc).isoformat(),
                         "entries": entries, "dataset_sha256": validate_seal(study / "data/dataset.json"),
                         "protocol_sha256": validate_seal(study / "protocol.json")})
    write_seal(receipt)


def expanded(study, prior, cfg, deadline):
    receipt_path = study / "frozen_r4.json"
    validate_seal(receipt_path)
    receipt = read_json(receipt_path)
    expected = {(f,c,h) for f,c,h in frozen_schedule(study, prior, cfg)}
    observed = {(e["fold"],e["session"],e["checkpoint_seal_sha256"]) for e in receipt["entries"]}
    if (observed != expected or len(receipt["entries"]) != len(expected)
            or receipt["dataset_sha256"] != validate_seal(study / "data/dataset.json")
            or receipt["protocol_sha256"] != validate_seal(study / "protocol.json")
            or any(e["metrics_sha256"] != file_sha256(Path(e["metrics"])) for e in receipt["entries"])):
        raise ValueError("expanded fitting requires all eligible frozen R4 evaluations to be sealed")
    audit = study / "expanded_started.json"
    for entry in receipt["entries"]:
        if file_sha256(Path(entry["metrics"])) != entry["metrics_sha256"]:
            raise ValueError("sealed R4 metrics changed")
    if not audit.exists():
        write_json(audit, {"started_at": datetime.now(timezone.utc).isoformat(),
                           "input_frozen_r4_sha256": file_sha256(receipt_path)})
    protocol = study / "protocol.json"
    for fold, held in cfg["folds"].items():
        check_limit(deadline, 190)
        model = study / "folds" / fold
        fit(study / "data", model, fold, cfg, protocol_path=protocol)
        for case, anatomy in cfg["session_anatomies"].items():
            if anatomy != held:
                continue
            check_limit(deadline)
            output = study / "actor" / case
            if not (output / "actor.sha256").exists():
                predict(study / "matched/acquisitions" / f"{case}_raster/public", model, output, cfg,
                        protocol_path=protocol, case=case, arm="R5")
            expected = study / "evaluation" / case / "metrics.json"
            if not expected.exists():
                evaluate_case(study / "matched", study, fold, case, cfg, arm="R5", diagnostics=False)


if __name__ == "__main__":
    ps = argparse.ArgumentParser(description=__doc__)
    ps.add_argument("stage", choices=["prepare", "frozen", "expanded"])
    ps.add_argument("study", type=Path)
    ps.add_argument("input_directory", type=Path)
    ps.add_argument("--cutoff", type=int, default=0)
    args = ps.parse_args()
    if args.stage == "prepare":
        prepare_cohort(args.study, args.input_directory)
    else:
        cfg = read_json(args.study / "protocol.json")
        if args.stage == "frozen":
            frozen_r4(args.study, args.input_directory, cfg, args.cutoff)
        else:
            expanded(args.study, args.input_directory, cfg, args.cutoff)
