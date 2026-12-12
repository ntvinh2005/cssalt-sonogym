"""Run outcome-free descriptor diagnostics on the four isolated inner scenes per V17 fold."""

import argparse
import os
from pathlib import Path

import numpy as np
import torch

from run_stage1_confirmation import file_sha256, read_json
from .stage1_landmark_v6_data import check, sealed
from .stage1_landmark_v17_actor import input_actor
from .stage1_landmark_v17_adapt import check_fitting_source
from .stage1_landmark_v17_data import FOLDS, measured
from .stage1_landmark_v18 import PROTOCOL as V18, inputs, parameter_source
from .stage1_landmark_v19 import PROTOCOL as V19, cluster_evidence, neural_features, observation_data
from .stage1_landmark_v20 import PROTOCOL, redundancy
from .stage1_landmark_v20_factors import quality_signals
from .stage1_landmark_v81_data import receipt
from .stage1_model_a_v2_actor import Numbering, config, measurement


def predictability(cases, penalty=1.0):
    """Leave one fitting-side anatomy out; fit descriptor targets without labels."""
    names = list(next(iter(next(iter(cases.values())).values())))
    result = {}
    for k, name in enumerate(names):
        by_case = {}
        for held in cases:
            series = {}
            for sid, rows in cases.items():
                values = np.array([[r[s] if r[s] is not None else np.nan for s in names] for r in rows.values()])
                series[sid] = values[np.isfinite(values).all(axis=1)]
            test = series[held]
            fit = [y for sid, y in series.items() if sid != held and len(y)]
            if not len(test) or not fit:
                continue
            data = np.concatenate(fit)
            w = np.concatenate([np.full(len(a), 1/len(a)) for a in fit])
            mu = np.average(data, axis=0, weights=w)
            dev = np.sqrt(np.average((data-mu)**2, axis=0, weights=w))
            dev = np.where(dev > 1e-8, dev, 1)
            x = np.delete((data-mu)/dev, k, axis=1)
            y = data[:, k]-mu[k]
            beta = np.linalg.solve(x.T @ (w[:, None]*x) + penalty*np.eye(x.shape[1]), x.T @ (w*y))
            pred = np.delete((test-mu)/dev, k, axis=1) @ beta + mu[k]
            base_error = float(np.mean((test[:, k]-mu[k])**2))
            error = float(np.mean((test[:, k]-pred)**2))
            by_case[held] = {"n": len(test), "error": error, "mean_only_error": base_error,
                            "r2_over_fitting_mean": 1-error/base_error if base_error > 1e-12 else None}
        result[name] = by_case
    return result


def measure(root, output):
    _, v17, plan = inputs(root, V18)
    settings = read_json(V19)
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high")
    for stage in FOLDS:
        stage_path = v17 / "fitting" / f"{stage}.json"
        routing = sealed(stage_path)
        selection = routing["selected"]
        ckpt = v17 / "fits" / stage / selection / "checkpoint.pt"
        setup = parameter_source(root, v17, stage, "R2")[0]
        spacing = setup["prior"]["prior"]["spacing"]
        fit, cases, receipts = plan["splits"][stage], {}, {}
        for sid in fit["inner"]:
            check_fitting_source(plan, stage, sid, stage, selection)
            pred, cloud, digest = input_actor(root, v17, stage, selection, sid)
            if digest != routing["arms"][selection]["checkpoint"]:
                raise ValueError("Model B fitting checkpoint changed")
            upstream = sealed(cloud / "inference.json")
            if upstream["checkpoint"] != plan["model_a"][stage]["checkpoint"]:
                raise ValueError("Model A fitting checkpoint changed")
            check(cloud / "actor.json", upstream["cloud_receipt"])
            raw, fused, mapping = measured(cloud)
            np.testing.assert_array_equal(fused["xyz_mm"], pred["xyz_mm"])
            _, _, row = measurement(pred, raw, mapping)
            node = Numbering(row, setup["prior"], *config()).by_id
            vectors, numerical = neural_features(ckpt, digest, pred, settings, "cuda")
            if vectors is None:
                raise ValueError(f"Checkpoint replay mismatch {stage} {sid}")
            observation = observation_data(root, sid, cloud, plan["cases"][sid], raw, settings)
            rich = cluster_evidence(node, pred, raw, mapping, observation, vectors, settings)
            descriptors = np.array([rich[i]["neural_168"] for i in node])
            scale = max(1e-9, float(np.median(np.linalg.norm(
                descriptors[:, :56] - np.median(descriptors[:, :56], axis=0), axis=1))))
            cases[sid] = {i: quality_signals(r, r["neural_168"], scale, spacing) for i, r in rich.items()}
            receipts[sid] = {**redundancy(cases[sid], descriptors), "replay": numerical,
                             "model_a": upstream["checkpoint"], "model_b": digest, "cloud": file_sha256(cloud / "actor.json")}
        receipt(output / "fitting" / f"{stage}.json", {
            "cases": receipts, "predictability": predictability(cases), "train": fit["fit"], "inner": fit["inner"],
            "held": fit["held"], "model_a_dependencies": plan["model_a"][stage]["dependencies"],
            "model_b_selection": selection, "v17_fitting_sha256": file_sha256(stage_path),
            "protocol": file_sha256(PROTOCOL), "used_for_v20_selection": False, "job": os.getenv("SLURM_JOB_ID")})
        print(stage, "fitting descriptor diagnostics", len(cases), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    measure(args.root, args.output)
