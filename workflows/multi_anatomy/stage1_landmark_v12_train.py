"""Freeze anatomy roles and train joint models from the archived initialization."""

import argparse
from pathlib import Path

import numpy as np
import torch

from run_stage1_confirmation import file_sha256, read_json
from .stage1_landmark_v6_data import check, sealed
from .stage1_landmark_v81_data import emit, receipt
from .stage1_landmark_v92_evaluate import npz
from .stage1_landmark_v11_data import V9, V91, actor, sources
from .stage1_landmark_v11_model import JointAnatomicalModel, centered, geometry, train
from .stage1_landmark_v11_run import decoded
from .stage1_landmark_v112_run import source_freeze

PROTOCOL = Path("experiments/multi_anatomy/stage1_model_b_v12/protocol.json")


def roster(data, previous, refinement, out):
    split = sealed(previous / "split.json")
    models = sealed(previous / "models.json")
    check(V91, models["decoder_sha256"])
    check(data / "partitions.json", split["partition_sha256"])
    check(data / "release/actor_manifest.json", split["actor_manifest_sha256"])
    check(data / "privileged/fitting/manifest.json", split["fitting_manifest_sha256"])
    lineage = dict(split["initialization"])
    lineage["J0"] = {"path": models["models"]["J1-D16"]["checkpoint"], "sha256": models["models"]["J1-D16"]["sha256"]}
    lineage["B0"] = {"path": models["models"]["B2-D16"]["checkpoint"], "sha256": models["models"]["B2-D16"]["sha256"]}
    for row in lineage.values():
        check(Path(row["path"]), row["sha256"])
    selection = sealed(refinement / "selection.json")
    check(refinement / "J0/affinity.npz", selection["models"]["J0"])
    core = split["training"]
    initial = {a for values in split["initialization_roles"].values() for a in values}
    roles = {"D16-Core": core, "D12-Graph": list(source_freeze(previous, "historical")["case_receipts"]),
             "calibration": list(source_freeze(previous, "calibration")["case_receipts"]),
             "retrospective": list(source_freeze(previous, "fresh")["case_receipts"])}
    reserved = set(sealed(data / "partitions.json")["reserved_metadata_only"])
    joined = [sid for values in roles.values() for sid in values]
    if len(core) != 16 or len(joined) != 44 or len(set(joined)) != 44 or reserved.intersection(joined):
        raise ValueError("Ambiguous or protected anatomy roles")
    folds = [core[k:k+2] for k in range(8, 16, 2)]
    if initial.intersection(a for f in folds for a in f):
        raise ValueError("An excluded case already entered archived initialization")
    if any(a in initial or a in core for a in roles["D12-Graph"]):
        raise ValueError("Graph development case already entered the upstream")
    config = read_json(PROTOCOL)
    if set(config["pilot"]) - set(core[8:]):
        raise ValueError("Pilot leaves the authorized fitting sources")
    inventory = sealed(previous / "confirmation_plan.json")
    prior_candidates = set(inventory["initial"])
    for stratum in inventory["strata"]:
        prior_candidates.update(stratum["replacements"])
    touched = set(p.name for p in (previous / "native").iterdir()) | set(joined) | reserved
    remaining = sorted(prior_candidates - touched)
    receipt(out / "roles.json", {"roles": roles, "folds": folds, "checkpoints": lineage,
        "source_manifests": {role: sha_source(previous, role) for role in ("training","historical","calibration","fresh")},
        "pilot": config["pilot"], "reserved_count": len(reserved), "unused_cached_candidates": remaining,
        "previous_split_sha256": file_sha256(previous / "split.json"),
        "previous_refinement_sha256": file_sha256(refinement / "selection.json"),
        "protocol_sha256": file_sha256(PROTOCOL)})


def sha_source(previous, role):
    return file_sha256(previous / ("benchmark/freeze.json" if role == "fresh" else f"{role}_predictions.json"))


def prepare(out, previous, name, ids, held, alternates=None):
    folder = out / "joint" / name
    folder.mkdir(parents=True, exist_ok=True)
    prior_split = sealed(previous / "split.json")
    plan = sealed(previous / "training_inputs.json")
    check(previous / "split.json", plan["split_sha256"])
    alternatives = {} if alternates is None else alternates
    paths = {}
    for sid in [*ids, *alternatives.values()]:
        src = previous if sid in ids else out / "target_inputs"
        record = plan["cases"][sid] if sid in ids else sealed(src / "receipts" / f"{sid}.json")
        for tier, key in (("actor/fitting", "actor_sha256"), ("privileged/training", "training_target_sha256")):
            p = src / tier / f"{sid}.npz"
            check(p, record[key])
            destination = folder / tier / p.name
            destination.parent.mkdir(parents=True, exist_ok=True)
            if not destination.is_symlink():
                destination.symlink_to(p)
            check(destination, record[key])
        paths[sid] = record
    receipt(folder / "split.json", {**prior_split, "training": ids, "internal_test": held,
                                     "alternates": alternatives, "roles_sha256": file_sha256(out / "roles.json")})
    receipt(folder / "training_inputs.json", {"cases": paths, "split_sha256": file_sha256(folder / "split.json")})
    return folder


def load_joint(checkpoint, device):
    record = sealed(checkpoint.with_name("training.json"))
    check(checkpoint, record["checkpoint_sha256"])
    model = JointAnatomicalModel().to(device)
    model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True))
    return model.eval()


def prediction(scene, split, model, device):
    xyz = scene["xyz"]
    with torch.inference_mode():
        logits, emb = model(geometry(xyz, device), torch.from_numpy(centered(xyz, read_json(V9))).to(device))
        return decoded(scene, split, logits.softmax(1).cpu().numpy(), emb.cpu().numpy())


def fold(data, previous, out, index):
    role = sealed(out / "roles.json")
    check(PROTOCOL, role["protocol_sha256"])
    check(previous / "split.json", role["previous_split_sha256"])
    held = role["folds"][index]
    fit = [s for s in role["roles"]["D16-Core"] if s not in held]
    if len(fit) != 14 or set(fit) & set(held):
        raise ValueError("Incorrect fold exclusion")
    folder = prepare(out, previous, f"fold-{index}", fit, held)
    device = torch.device("cuda")
    torch.set_num_threads(2)
    train(folder, "J1", device, seed=61)
    checkpoint = folder / "checkpoints/J1/checkpoint.pt"
    model = load_joint(checkpoint, device)
    split = sealed(folder / "split.json")
    bundle = sources(data)
    dest = folder / "predictions"
    dest.mkdir(exist_ok=True)
    stamps = {}
    for sid in held:
        row, scene = actor(data, bundle, sid)
        pred = prediction(scene, split, model, device)
        stamps[sid] = {"prediction_sha256": emit(dest / f"{sid}.npz", **pred),
                       "cloud_sha256": row["cloud_sha256"], "vertices": len(scene["xyz"])}
    receipt(folder / "prediction.json", {"fit": fit, "excluded": held, "predictions": stamps,
                                            "checkpoint": str(checkpoint), "checkpoint_sha256": file_sha256(checkpoint)})


def joint(previous, out, mode):
    roles = sealed(out / "roles.json")
    check(PROTOCOL, roles["protocol_sha256"])
    views = sealed(out / "D16-Hard.json")["target_views"] if mode == "JH" else {}
    if mode == "JH" and not views:
        raise ValueError("Target acquisitions have not qualified for J-Hard")
    folder = prepare(out, previous, mode, roles["roles"]["D16-Core"], [], views)
    train(folder, "J1", torch.device("cuda"), seed=61)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("roles", "fold", "JC", "JH"))
    for key in ("data", "previous", "refinement", "out"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--index", type=int)
    args = parser.parse_args()
    if args.mode == "roles":
        roster(args.data, args.previous, args.refinement, args.out)
    elif args.mode == "fold":
        fold(args.data, args.previous, args.out, args.index)
    else:
        joint(args.previous, args.out, args.mode)
