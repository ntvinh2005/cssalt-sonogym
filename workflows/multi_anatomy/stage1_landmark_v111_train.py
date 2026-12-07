"""Prepare D16 and run the two original V11 training strategies."""

from argparse import ArgumentParser
from pathlib import Path

import torch

from run_stage1_confirmation import file_sha256, read_json
from .stage1_landmark_v6_data import check, sealed
from .stage1_landmark_v81_data import receipt
from .stage1_landmark_v101_benchmark import load_partitions
from .stage1_landmark_v11_data import PROTOCOL as V11
from .stage1_landmark_v11_model import train
from .stage1_landmark_v11_run import prepare_training
from .stage1_landmark_v111_source import PROTOCOL

ARMS = ("B0", "B2-D16", "J1-D16")


def prepare(data, previous, out):
    prior = sealed(previous / "split.json")
    check(V11, prior["protocol_sha256"])
    check(data / "partitions.json", prior["partition_sha256"])
    check(data / "release/actor_manifest.json", prior["actor_manifest_sha256"])
    check(data / "privileged/fitting/manifest.json", prior["fitting_manifest_sha256"])
    _, subsets = load_partitions(data / "partitions.json")
    expected = {"measured": 199498, "complete_instances": 18328, "lumbar_owners": 68141}
    if (tuple(prior["training"] + prior["internal_test"]) != subsets["D16"]
            or prior["totals"] != expected or set(prior["cases"]) != set(subsets["D16"])):
        raise ValueError("V11 and V10.1 disagree on D16")
    plan = sealed(previous / "training_inputs.json")
    check(previous / "split.json", plan["split_sha256"])
    receipt(out / "split.json", {**prior, "training": list(subsets["D16"]), "internal_test": [],
                                "previous_split_sha256": file_sha256(previous / "split.json"),
                                "v111_protocol_sha256": file_sha256(PROTOCOL)})
    prepare_training(data, out, previous=previous)


def path_for(out, seed):
    primary = read_json(PROTOCOL)["primary_seed"]
    return out / "checkpoints" if seed == primary else out / "checkpoints" / f"seed-{seed}"


def optimize(out, arm, seed):
    split = sealed(out / "split.json")
    check(PROTOCOL, split["v111_protocol_sha256"])
    plan = read_json(PROTOCOL)
    seeds = [plan["primary_seed"], *plan["calibration_only_seeds"]]
    if seed not in seeds:
        raise ValueError("Unregistered V11.1 training seed")
    train(out, arm, torch.device("cuda"), seed=seed, checkpoint_dir=path_for(out, seed))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="phase", required=True)
    prep = modes.add_parser("prepare")
    for name in ("data", "previous", "out"):
        prep.add_argument(name, type=Path)
    learn = modes.add_parser("train")
    learn.add_argument("out", type=Path)
    learn.add_argument("arm", choices=("B2", "J1"))
    learn.add_argument("seed", type=int)
    args = parser.parse_args()
    torch.set_num_threads(2)
    if args.phase == "prepare":
        prepare(args.data, args.previous, args.out)
    else:
        optimize(args.out, args.arm, args.seed)
