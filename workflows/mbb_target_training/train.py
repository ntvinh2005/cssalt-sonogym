"""Fit B0, B1, M1 and M2 using only sealed training and validation arrays."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from two_stage_navigation.sonoanatomy_segmentation import interface_loss
from workflows.mbb_direct_sonographic.prepare import digest, read_json, verify, write_json
from .metrics import pick_threshold
from .models import (COORDINATE_SCALE, PoseBaseline, TargetUNet, centers, fit_constant, masked_target_loss,
                     normalize, parametric_regions, predict_constant, predict_image)


def load_arrays(path, expected):
    verify(path, expected)
    with np.load(path, allow_pickle=False) as archive:
        return {k: archive[k] for k in archive.files}


@torch.inference_mode()
def predict_pose(model, pose, device):
    result = model(torch.as_tensor(pose, device=device, dtype=torch.float32)).sigmoid().cpu().numpy()
    return parametric_regions(result[:, 1:] * COORDINATE_SCALE, result[:, 0])


def fit_pose(train, val, config, output):
    started = perf_counter()
    rng = np.random.default_rng(config["training"]["seed"])
    torch.manual_seed(config["training"]["seed"])
    pose_input = torch.tensor(train["pose"], dtype=torch.float32)
    kind = torch.tensor(train["kind"])
    valid = kind <= 3
    present = (kind == 2) | (kind == 3)
    target = torch.tensor(centers(train["heat"]) / COORDINATE_SCALE, dtype=torch.float32)
    model = PoseBaseline(pose_input.mean(0), pose_input.std(0).clamp(min=1e-4))
    optimizer = torch.optim.AdamW(model.parameters(), lr=.003, weight_decay=.001)
    best = -1
    history = []
    for epoch in range(1, config["training"]["epochs"] + 1):
        groups = rng.permutation(np.flatnonzero(valid))
        losses = []
        model.train()
        for indices in np.array_split(groups, max(1, len(groups) // 32)):
            result = model(pose_input[indices])
            truth = present[indices]
            detection = F.binary_cross_entropy_with_logits(result[:, 0], truth.float())
            coord = F.smooth_l1_loss(result[truth, 1:].sigmoid(), target[indices][truth], reduction="sum")
            loss = detection + 12. * coord / truth.sum().clamp(min=1)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach()))
        model.eval()
        prediction = predict_pose(model, val["pose"], "cpu")
        threshold = pick_threshold(prediction, val, config["threshold_selection"])
        history.append({"epoch": epoch, "loss": float(np.mean(losses)), **threshold})
        if threshold["selection_score"] > best:
            best = threshold["selection_score"]
            write_checkpoint(output, "B1", model.state_dict(), threshold, epoch, prediction)
    write_json(output / "B1_history.json", history)
    return perf_counter() - started


def write_checkpoint(out, name, parameters, threshold, epoch, prediction):
    checkpoint = out / f"{name}.pt"
    torch.save({"schema": "s0010-direct-target-v1", "arm": name, "epoch": epoch, "state": parameters,
                "threshold": threshold["threshold"]}, checkpoint)
    write_json(out / f"{name}_validation.json", {**threshold, "epoch": epoch, "checkpoint_sha256": digest(checkpoint)})
    np.savez_compressed(out / f"{name}_validation_predictions.npz", **prediction)


def fit_image(name, args, train, val, config, output, device):
    started = perf_counter()
    cfg = config["training"]
    torch.manual_seed(cfg["seed"])
    rng = np.random.default_rng(cfg["seed"])
    model = TargetUNet(args.t4, name == "M2").to(device=device, memory_format=torch.channels_last)
    optimizer = torch.optim.AdamW([
        {"params": model.backbone.parameters(), "lr": cfg["trunk_lr"]},
        {"params": (p for k, p in model.named_parameters() if not k.startswith("backbone.") and p.requires_grad),
         "lr": cfg["head_lr"]},
    ], weight_decay=cfg["weight_decay"])
    train_images, val_images = normalize(train["images"]), normalize(val["images"])
    heat = torch.from_numpy(train["heat"])
    valid = torch.from_numpy(train["valid"])
    semantic = torch.from_numpy(train["semantic"]).long()
    kind = train["kind"]
    vis = torch.tensor(np.array([1, 1, 0, 0, 1, 2])[kind])
    cls_weight = torch.tensor([.12, 1., 1., .4], device=device)
    blocks = [np.isin(kind, [2, 3]), kind <= 1, kind >= 4]
    weights = sum(weight * group / group.sum() for weight, group in zip([.45, .45, .10], blocks))
    best, best_epoch = -1, 0
    history = []
    for epoch in range(1, cfg["epochs"] + 1):
        epoch_at = perf_counter()
        model.train()
        losses = []
        sampled = rng.choice(len(heat), len(heat), replace=True, p=weights)
        for indices in np.array_split(sampled, int(np.ceil(len(heat) / cfg["batch_size"]))):
            images = train_images[indices].to(device, memory_format=torch.channels_last)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                logits, seg, visibility = model(images)
                loss = masked_target_loss(logits, heat[indices].to(device), valid[indices].to(device),
                                          cfg["hard_background_pixels_per_image"])
                if name == "M2":
                    loss = (loss + cfg["seg_weight"] * interface_loss(seg.float(), semantic[indices].to(device), cls_weight)
                            + cfg["visibility_weight"] * F.cross_entropy(visibility.float(), vis[indices].to(device)))
            if not torch.isfinite(loss):
                raise FloatingPointError(f"{name} diverged")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.)
            optimizer.step()
            losses.append(float(loss.detach()))
        model.eval()
        prediction = predict_image(model, val_images, device, cfg["batch_size"])
        threshold = pick_threshold(prediction, val, config["threshold_selection"])
        history.append({"epoch": epoch, "loss": float(np.mean(losses)), "seconds": perf_counter() - epoch_at, **threshold})
        if threshold["selection_score"] > best:
            best, best_epoch = threshold["selection_score"], epoch
            write_checkpoint(output, name, {k: v.cpu() for k, v in model.state_dict().items()}, threshold, epoch, prediction)
        write_json(output / f"{name}_history.json", history)
        print(name, epoch, "loss", round(float(np.mean(losses)), 4), "val_ap", round(threshold["ap"], 4),
              "val_recall_5mm", threshold["fraction_positive_within_5mm"], flush=True)
        if epoch >= cfg["min_epochs"] and epoch - best_epoch >= cfg["patience"]:
            break
    return perf_counter() - started


def run(args):
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    config = read_json(args.config)
    info = read_json(args.split / "split.json")
    verify(args.config, info["config_sha256"])
    verify(args.t4, config["t4_sha256"])
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("requested GPU unavailable")
    device = torch.device(args.device)
    output = args.output
    output.mkdir(parents=True, exist_ok=False)
    train, val = (load_arrays(args.split / f"{k}.npz", info["array_sha256"][k]) for k in ("train", "validation"))
    started = perf_counter()
    constant = fit_constant(train)
    prediction = predict_constant(constant, val["grid_frame"])
    threshold = pick_threshold(prediction, val, config["threshold_selection"])
    write_checkpoint(output, "B0", {"point_mm": torch.as_tensor(constant)}, threshold, 0, prediction)
    timers = {"B0": perf_counter() - started}
    timers["B1"] = fit_pose(train, val, config, output)
    for name in ("M1", "M2"):
        timers[name] = fit_image(name, args, train, val, config, output, device)
    arms = {arm: read_json(output / f"{arm}_validation.json") for arm in ("B0", "B1", "M1", "M2")}
    best_image = max(("M1", "M2"), key=lambda arm: arms[arm]["selection_score"])
    write_json(output / "frozen.json", {"selection_scope": "validation only", "arms": arms,
                                        "selected_image_model": best_image, "seconds": timers,
                                        "split_sha256": digest(args.split / "split.json"),
                                        "config_sha256": digest(args.config),
                                        "gpu_peak_bytes": torch.cuda.max_memory_allocated() if device.type == "cuda" else None})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("config", "split", "t4", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--device", default="cuda", choices=("cuda", "cpu"))
    run(parser.parse_args())
