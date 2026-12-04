"""Generate landmark-pilot clouds with strictly nested Model A dependencies."""

import argparse
from pathlib import Path

from run_stage1_confirmation import file_sha256, read_json, validate_seal, write_json, write_seal

from .stage1_landmark_ct import PROTOCOL, cases
from .stage1_learned_surface import fit, predict


def validate_dependencies(allowed, receipt, target):
    required = set(allowed)
    if target in required or set(receipt["training_side"]) != required:
        raise ValueError(f"Model A dependency leak or missing training anatomy for {target}")
    by_role = receipt["training_side_sessions_by_role"]
    if set(by_role) != {"fit", "selection", "calibration"} or any(
            set(inputs) != required for inputs in by_role.values()):
        raise ValueError(f"unexpected Model A per-role dependency for {target}")


def run(prior, study):
    cfg = read_json(PROTOCOL)
    training = cfg["training"]
    verify = study / "landmark_protocol.json"
    if read_json(verify) != cfg:
        raise ValueError("landmark protocol changed after CT stage")
    validate_seal(verify)
    train_data = study / "model_a_data"
    train_data.mkdir(parents=True, exist_ok=True)
    previous_protocol = prior / "protocol.json"
    validate_seal(previous_protocol)
    original = read_json(previous_protocol)
    counts = original["frame_counts"]
    sessions = original["session_anatomies"]
    dataset_receipt = prior / "data/dataset.json"
    validate_seal(dataset_receipt)
    old_dataset = read_json(dataset_receipt)
    folds = {f"F{i}":case for i,case in enumerate(training, 1)}
    folds["F7"] = "all_training"
    protocol = train_data / "protocol.json"
    fit_config = {**original, "folds":folds, "frame_counts":{c:counts[c] for c in training},
                  "session_anatomies":{c:c for c in training}}
    write_json(protocol,fit_config)
    write_seal(protocol)
    manifest = train_data / "dataset.json"
    train_entries = {}
    for case in training:
        path = train_data / f"{case}.npz"
        source = prior / "data" / path.name
        if not path.exists():
            path.symlink_to(source.resolve(strict=True))
        train_entries[case] = old_dataset["cases"][case]
        if path.resolve() != source.resolve() or file_sha256(path) != train_entries[case]["dataset_sha256"]:
            raise ValueError("training-side data changed")
    write_json(manifest,{"protocol_sha256":file_sha256(protocol),"cases":train_entries,
                        "source_subset_of_sha256":file_sha256(dataset_receipt)})
    write_seal(manifest)
    records = {}
    for fold, held in folds.items():
        model = study / "model_a" / fold
        fit(train_data,model,fold,fit_config,protocol_path=protocol)
        model_receipt = read_json(model / "frozen.json")
        allowed = [c for c in training if c != held]
        validate_dependencies(allowed, model_receipt, held)
        targets = [held] if held != "all_training" else [c for c in sessions if sessions[c] in cfg["calibration"]+cfg["evaluation"]]
        for case in targets:
            anatomy = sessions[case]
            if anatomy in allowed or anatomy not in cases(cfg):
                raise ValueError("unexpected inference anatomy")
            actor = study / "actor" / case
            public = prior / "matched/acquisitions" / f"{case}_raster" / "public"
            if not (actor / "actor.sha256").exists():
                predict(public,model,actor,original,protocol_path=protocol,case=case,arm="A")
            seal = actor/"actor.json"
            validate_seal(seal)
            actor_receipt = read_json(seal)
            if (actor_receipt["anatomy"] != anatomy or actor_receipt["held_out"] != case
                    or actor_receipt["model_seal_sha256"] != file_sha256(model / "frozen.json")):
                raise ValueError("unexpected Model A inference provenance")
            records[case] = {"anatomy":anatomy, "inference_public":str(public),
                             "checkpoint_sha256":model_receipt["checkpoint_sha256"],
                             "checkpoint_manifest":str(model / "frozen.json"),
                             "actor_sha256":file_sha256(seal), "threshold":model_receipt["threshold"],
                             "fitting_selection_and_calibration":model_receipt["training_side_sessions_by_role"]}
    if set(records) != {s for s,c in sessions.items() if c in cases(cfg)}:
        raise ValueError("incomplete nested cloud set")
    path = study / "model_a_dependencies.json"
    write_json(path,{"model_b_partition":{k:cfg[k] for k in ("training","calibration","evaluation")},
                     "input_protocol_sha256":file_sha256(protocol),"sessions":records})
    write_seal(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prior",type=Path)
    parser.add_argument("study",type=Path)
    a = parser.parse_args()
    run(a.prior,a.study)
