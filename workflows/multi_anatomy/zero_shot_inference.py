"""Apply the frozen M1 using B-mode and the permitted public projection data."""

import argparse
from pathlib import Path

import numpy as np
import torch

from two_stage_navigation.acquisition_integrity import validate_actor_6dof_record
from two_stage_navigation.contracts import ultrasound_sha256
from workflows.mbb_direct_sonographic.prepare import digest, read_json, verify, write_json
from workflows.mbb_target_guided.evaluate import ledger
from workflows.mbb_target_training.models import SHAPE, TargetUNet, normalize, predict_image
from workflows.mbb_target_verification.live import (
    M1_SHA, RULES_SHA, T4_SHA, THRESHOLD, candidate_from_prediction,
)

RULES = Path("experiments/unity_two_stage_transfer/mbb_direct_sonographic_v2.json")
TRAIN = Path("experiments/unity_two_stage_transfer/mbb_direct_target_training_v1.json")
PERMITTED_FRAME_FIELDS = ("frame_sequence", "frame_sha256", "acquisition_id",
                          "actor_base_to_ee_position_m", "actor_base_to_ee_rotation_columns")


def infer(args):
    torch.set_num_threads(2)
    frozen = read_json(args.frozen)["arms"]["M1"]
    if frozen["checkpoint_sha256"] != M1_SHA or frozen["threshold"] != THRESHOLD:
        raise ValueError("M1 checkpoint or threshold differs from the frozen configuration")
    verify(args.m1, M1_SHA)
    verify(args.t4, T4_SHA)
    verify(RULES, RULES_SHA)
    rules = read_json(RULES)
    config = read_json(TRAIN)
    allowed = None
    if args.frame_seal:
        allowed = read_json(args.frame_seal)["frame_sha256"]
        if len(set(allowed)) != len(allowed):
            raise ValueError("Historical frame seal has repeated image hashes")
    rows = []
    images = []
    for frame in ledger(args.public / "frames.jsonl"):
        if not frame["image_valid"] or (allowed is not None and frame["frame_sha256"] not in allowed):
            continue
        validate_actor_6dof_record(frame)
        row = {key: frame[key] for key in PERMITTED_FRAME_FIELDS}
        image = np.load(args.public / f"bmode_{row['frame_sequence']:03d}.npy", allow_pickle=False)
        if image.shape != SHAPE or not np.isfinite(image).all() or ultrasound_sha256(image) != row["frame_sha256"]:
            raise ValueError("B-mode image does not match its public record")
        rows.append(row)
        images.append(image)
    if not rows:
        raise ValueError("No valid recorded B-mode images")
    if allowed is not None:
        positions = {r["frame_sha256"]: i for i, r in enumerate(rows)}
        where = [positions[h] for h in allowed]
        rows, images = [rows[i] for i in where], [images[i] for i in where]
    model = TargetUNet(args.t4, False)
    model.load_state_dict(torch.load(args.m1, map_location="cpu", weights_only=True)["state"])
    result = predict_image(model.eval(), normalize(np.stack(images)), "cpu", config["training"]["batch_size"])
    decisions = []
    for i, row in enumerate(rows):
        decisions.append({**row, **candidate_from_prediction({k: v[i:i + 1] for k, v in result.items()},
                                                               row, rules)})
    args.output.mkdir(exist_ok=False, parents=True)
    np.savez_compressed(args.output / "M1.npz", **{
        key: v.astype(np.float16) if key == "heatmaps" else v for key, v in result.items()
    })
    write_json(args.output / "candidates.json", decisions)
    write_json(args.output / "prediction_seal.json", {
        "frame_sha256": [r["frame_sha256"] for r in decisions],
        "prediction_sha256": digest(args.output / "M1.npz"),
        "candidate_sha256": digest(args.output / "candidates.json"),
        "checkpoint_sha256": M1_SHA, "t4_sha256": T4_SHA, "threshold": THRESHOLD,
        "frozen_receipt_sha256": digest(args.frozen), "inference_device": "CPU",
        "model_input": "only original B-mode pixels with frozen per-image normalization",
        "post_inference_projection": "public end-effector pose and frozen image calibration",
    })
    print(len(decisions), "M1 predictions sealed")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("public", "m1", "frozen", "t4", "output"):
        cli.add_argument(f"--{key}", type=Path, required=True)
    cli.add_argument("--frame-seal", type=Path)
    infer(cli.parse_args())
