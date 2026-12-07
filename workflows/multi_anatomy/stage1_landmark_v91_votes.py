"""Fit measured anatomical instance offset votes with frozen V9 inputs."""

from argparse import ArgumentParser
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from run_stage1_confirmation import file_sha256, read_json
from .stage1_landmark_v6_data import check, sealed
from .stage1_landmark_v8_evaluation import PARTS
from .stage1_landmark_v81_data import receipt
from .stage1_landmark_v9_data import CALIBRATION, FIT, load_scene
from .stage1_landmark_v9_features import PROTOCOL as V9_PROTOCOL
from .stage1_landmark_v9_train import scene_inputs

CONFIG = Path("experiments/multi_anatomy/stage1_model_b_v9_1/votes.json")


class CenterOffsetHead(nn.Module):
    """Predict three offset components from the 63 frozen inputs."""

    def __init__(self, coordinate_scale_mm):
        super().__init__()
        self.coordinate_scale_mm = coordinate_scale_mm
        self.layers = nn.Sequential(nn.Linear(63, 64), nn.LayerNorm(64), nn.GELU(),
                                    nn.Linear(64, 64), nn.GELU(), nn.Linear(64, 3))
        nn.init.zeros_(self.layers[-1].bias)
        nn.init.zeros_(self.layers[-1].weight)

    def forward(self, xyz, features, probability):
        local = F.layer_norm(features, (features.shape[-1],))
        return self.layers(torch.cat((xyz, local, probability), dim=1))


def supervision(scene, rows, coordinate_scale_mm):
    """Mask unstable identities, retaining equal instance and part weight."""
    parts = [[] for _ in PARTS]
    for reference, stability in zip(scene["references"], rows, strict=True):
        if not stability["eligible_for_offsets"]:
            continue
        index = np.asarray(reference["vertices"], dtype=np.int64)
        offset = (np.asarray(stability["center"]) - scene["xyz"][index]) / coordinate_scale_mm
        parts[reference["part"]].append((torch.from_numpy(index), torch.from_numpy(offset.astype(np.float32))))
    return parts


def balanced_loss(estimate, parts, beta):
    losses = []
    for part in parts:
        if part:
            losses.append(torch.stack([F.smooth_l1_loss(estimate[index], offset, beta=beta)
                                       for index, offset in part]).mean())
    if not losses:
        raise ValueError("No stable, qualified center target in this case")
    return torch.stack(losses).mean()


def load_vote_head(checkpoint):
    checkpoint = Path(checkpoint)
    model_info = sealed(checkpoint.with_suffix(".json"))
    check(checkpoint, model_info["checkpoint_sha256"])
    head = CenterOffsetHead(model_info["coordinate_scale_mm"])
    head.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    head.eval()
    return head


def predict_votes(model, old_run, sid):
    inputs, data = scene_inputs(Path(old_run), sid, {"coordinate_scale_mm": model.coordinate_scale_mm})
    with torch.inference_mode():
        offset = model(*inputs).numpy() * model.coordinate_scale_mm
    vote = data["xyz_mm"].astype(np.float32) + offset
    if not np.isfinite(vote).all():
        raise ValueError(f"Nonfinite center votes for {sid}")
    return vote


def load_training_case(release, old_run, sid, v9_cfg):
    if sid not in FIT + CALIBRATION:
        raise ValueError(f"Offset target access outside fitting and calibration: {sid}")
    # Import the reference stability code only on the supervised path.
    from .stage1_landmark_v91_audit import center_targets

    scene = load_scene(release, sid, targets=True)
    inputs, data = scene_inputs(old_run, sid, v9_cfg)
    np.testing.assert_array_equal(data["xyz_mm"], scene["xyz"])
    np.testing.assert_array_equal(data["vertex_index"], scene["vertex_index"])
    np.testing.assert_array_equal(data["probability"], scene["probability"])
    rows = center_targets(scene["xyz"], scene["references"], scene["lane"])
    return scene, inputs, rows


def vote_error(scene, targets, votes):
    result = {}
    for part, name in enumerate(PARTS):
        stable = []
        eligible = []
        for ref, target in zip(scene["references"], targets, strict=True):
            if ref["part"] != part or not ref["eligible"]:
                continue
            index = ref["vertices"]
            error = np.linalg.norm(votes[index] - target["center"], axis=1)
            eligible.append(error)
            if target["eligible_for_offsets"]:
                stable.append(error)
        result[name] = {}
        for key, rows in (("eligible_references", eligible), ("stable_references", stable)):
            points = np.concatenate(rows) if rows else np.empty(0)
            result[name][key] = {
                "instances": len(rows), "points": len(points),
                "median_instance_mean_error_mm": float(np.median([x.mean() for x in rows])) if rows else None,
                "pooled_point_p90_error_mm": float(np.quantile(points, .9)) if len(points) else None,
            }
    return result


def train(release, old_run, out):
    release, old_run, out = Path(release), Path(old_run), Path(out)
    dataset = release / "dataset.json"
    freeze = old_run / "freeze.json"
    archive = sealed(freeze)
    check(dataset, archive["dataset_sha256"])
    cfg = read_json(CONFIG)
    v9_cfg = read_json(V9_PROTOCOL)
    scale = float(v9_cfg["coordinate_scale_mm"])
    seed = cfg["seed"]
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    prepared = []
    support = {}
    for sid in FIT:
        scene, inputs, rows = load_training_case(release, old_run, sid, v9_cfg)
        parts = supervision(scene, rows, scale)
        support[sid] = {name: {"instances": len(part), "points": sum(len(index) for index, _ in part)}
                        for name, part in zip(PARTS, parts, strict=True)}
        if any(parts):
            prepared.append((inputs, parts))
    if not prepared or any(not any(parts[p] for _, parts in prepared) for p in range(len(PARTS))):
        raise ValueError("Offset training requires stable measured supervision for every anatomical part")

    model = CenterOffsetHead(scale)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["learning_rate"],
                                  weight_decay=cfg["weight_decay"])
    model.train()
    start = perf_counter()
    history = []
    for step in range(cfg["epochs"]):
        losses = []
        for i in rng.permutation(len(prepared)):
            (xyz, features, probability), parts = prepared[i]
            xyz = xyz + torch.randn(1, 3) * (cfg["center_jitter_mm"] / scale)
            features = F.dropout(features, p=cfg["feature_dropout"])
            optimizer.zero_grad(set_to_none=True)
            prediction = model(xyz, features, probability)
            loss = balanced_loss(prediction, parts, cfg["huber_beta_mm"] / scale)
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite center-offset loss")
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach()))
        history.append(float(np.mean(losses)))

    target_dir = out / "center_votes"
    target_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = target_dir / "checkpoint.pt"
    torch.save(model.state_dict(), checkpoint)
    receipt(checkpoint.with_suffix(".json"), {
        "checkpoint_sha256": file_sha256(checkpoint), "coordinate_scale_mm": scale,
        "parameters": sum(p.numel() for p in model.parameters()),
    })
    receipt(target_dir / "training.json", {
        "config": cfg, "configuration_sha256": file_sha256(CONFIG),
        "v9_archive_sha256": file_sha256(freeze), "dataset_sha256": file_sha256(dataset),
        "fitting_supervision": support, "elapsed_seconds": perf_counter() - start,
        "fitting_losses": history, "frozen_checkpoint_epoch": step + 1,
        "checkpoint_sha256": file_sha256(checkpoint),
    })
    predictions = {}
    model = load_vote_head(checkpoint)
    for sid in CALIBRATION:
        scene, _, rows = load_training_case(release, old_run, sid, v9_cfg)
        votes = predict_votes(model, old_run, sid)
        predictions[sid] = {"zero_offset": vote_error(scene, rows, scene["xyz"]),
                            "learned_offset": vote_error(scene, rows, votes)}
    receipt(target_dir / "calibration.json", {
        "fixed_epoch": cfg["epochs"], "cases": predictions,
        "diagnostic": "Point-to-qualified-measured-center error before instance decoding",
    })
    print(f"D2 trained {len(prepared)} fitting scenes in {perf_counter() - start:.1f}s: {checkpoint}",
          flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("release", "v9_run", "out"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    train(args.release, args.v9_run, args.out)
