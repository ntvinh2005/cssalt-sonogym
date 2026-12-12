"""Recover inspection-only pre-head descriptors on the original V17 GPU backend."""

import argparse
import os
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from run_stage1_confirmation import file_sha256, read_json
from .stage1_landmark_v6_data import check, sealed
from .stage1_landmark_v18 import PROTOCOL as V18, inputs
from .stage1_landmark_v19 import PROTOCOL, neural_features
from .stage1_landmark_v17_actor import fold_for
from .stage1_landmark_v81_data import receipt
from .stage1_landmark_v92_evaluate import npz


def recover(root, out, historical):
    settings = read_json(PROTOCOL)
    archive = root / settings["archive"] / "actor" / settings["primary"]
    _, v17, plan = inputs(root, V18)
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high")
    gpu = torch.cuda.get_device_name()
    if historical:
        check(PROTOCOL, sealed(out / "d28_lock.json")["protocol_sha256"])
    for sid, case in sorted(plan["cases"].items()):
        if (case["cohort"] != "D28") != historical:
            continue
        start = perf_counter()
        prior = sealed(archive / f"{sid}.json")
        path = Path(prior["folder"]) / "prediction.npz"
        check(path.with_name("actor.json"), prior["source_sha256"])
        check(path, sealed(path.with_name("actor.json"))["sha256"])
        prediction = npz(path)
        ckpt = v17 / "fits" / fold_for(plan, sid) / prior["arm"] / "checkpoint.pt"
        values, check_result = neural_features(ckpt, prior["model_b"], prediction, settings, "cuda")
        rows = {}
        if values is not None:
            for i in np.unique(prediction["membership"]):
                if i < 0:
                    continue
                q = values[prediction["membership"] == i]
                rows[i] = np.concatenate((q.mean(0), q.max(0), q.std(0)))
        receipt(out / "neural" / f"{sid}.json", {
            "case": sid, "gpu": gpu, "torch": torch.__version__, "matmul": torch.get_float32_matmul_precision(),
            "check": check_result, "checkpoint": prior["model_b"], "cloud": file_sha256(path),
            "dimensions": 168, "vectors": rows, "job": os.getenv("SLURM_JOB_ID"),
            "seconds": perf_counter() - start, "protocol_sha256": file_sha256(PROTOCOL)})
        print(sid, len(rows), check_result, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--historical", action="store_true")
    args = cli.parse_args()
    recover(args.root, args.output, args.historical)
