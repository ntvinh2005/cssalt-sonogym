"""Fit spatial B-mode surface detectors and seal actor-only reconstructions."""

import argparse
from pathlib import Path
import random

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset

from run_stage1_confirmation import file_sha256, read_json, validate_seal, write_json, write_seal

from .stage1_learned_labels import IGNORE, PROTOCOL
from .stage1_multilane_actor import public_frames
from .stage1_multilane_clouds import fuse, image_points, stack, write_cloud


def block(in_channels, out_channels):
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, 3, padding=1), nn.GroupNorm(4, out_channels), nn.ReLU(),
        nn.Conv2d(out_channels, out_channels, 3, padding=1), nn.GroupNorm(4, out_channels), nn.ReLU(),
    )


class SurfaceUNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder0 = block(1, 8)
        self.encoder1 = block(8, 16)
        self.middle = block(16, 24)
        self.decoder1 = block(24+16, 16)
        self.decoder0 = block(16+8, 8)
        self.depth = nn.Conv2d(8, 1, 1)
        self.none = nn.Conv1d(16, 1, 1)

    def forward(self, image):
        width = image.shape[-1]
        features0 = self.encoder0(F.pad(image, (0, (-width) % 4, 0, 0), mode="replicate"))
        features1 = self.encoder1(F.max_pool2d(features0, 2))
        middle = self.middle(F.max_pool2d(features1, 2))
        decoded1 = self.decoder1(torch.cat((features1, F.interpolate(middle, scale_factor=2)), dim=1))
        features = self.decoder0(torch.cat((features0, F.interpolate(decoded1, scale_factor=2)), dim=1))[..., :width]
        depth = self.depth(features).squeeze(1)
        pooled = torch.cat((features.mean(dim=2), features.amax(dim=2)), dim=1)
        none = self.none(pooled) + np.log(image.shape[-2])
        return torch.cat((depth, none), dim=1)


def normalize(images):
    images = np.asarray(images, dtype=np.float32)
    low, high = np.quantile(images, [.05, .95], axis=(-2, -1)).astype(np.float32)
    normalized = (images-low[:, None, None]) / np.maximum(high-low, 1e-6)[:, None, None]
    return torch.from_numpy(np.clip(normalized, 0, 1)[:, None])


def decode(probability, neighborhood_px):
    depth = probability[:, :-1]
    none = probability[:, -1]
    row = depth.argmax(dim=1)
    transposed = depth.transpose(1, 2)
    window = 2*neighborhood_px+1
    mass = F.avg_pool1d(transposed, window, stride=1, padding=neighborhood_px, count_include_pad=True)*window
    return row, mass.gather(2, row.unsqueeze(-1)).squeeze(-1), none


def classify(target, row, score, none, threshold, cfg):
    pos = (target >= 0) & (target < 200)
    neg = target == 200
    accept = (score >= threshold) & (score > none)
    error = abs(row.astype(np.int16)-target)*cfg["spacing_mm"]
    return pos, neg, accept, error


def ratio(a, b):
    return float(a/b) if b else None


def performance(target, row, score, none, threshold, cfg):
    pos, neg, accepted, error = classify(target, row, score, none, threshold, cfg)
    match = accepted & pos & (error <= cfg["matching_mm"])
    tp = int(match.sum())
    n_pos, n_neg = int(pos.sum()), int(neg.sum())
    n_det = int((accepted & (pos | neg)).sum())
    wrong_depth = int((accepted & pos & ~match).sum())
    fp_none = int((accepted & neg).sum())
    ignored = ~pos & ~neg
    raw_none = none >= score
    return {
        "positive_columns": n_pos, "negative_columns": n_neg, "ignored_columns": int(ignored.sum()),
        "matched": tp, "wrong_depth_on_positive": wrong_depth, "accepted_on_negative": fp_none,
        "accepted_on_ignored": int((accepted & ignored).sum()), "accepted_columns": int(accepted.sum()),
        "accepted_fraction": ratio(accepted.sum(), target.size), "precision": ratio(tp, n_det),
        "recall": ratio(tp, n_pos), "f1": ratio(2*tp, n_det+n_pos),
        "none_specificity": ratio(n_neg-fp_none, n_neg), "negative_false_positive_fraction": ratio(fp_none, n_neg),
        "none_evidence_on_negative": ratio((raw_none & neg).sum(), n_neg),
        "none_evidence_on_positive": ratio((raw_none & pos).sum(), n_pos),
        "missed_positives": n_pos-tp,
        "median_matched_depth_error_mm": float(np.median(error[match])) if tp else None,
        "p90_matched_depth_error_mm": float(np.quantile(error[match], .9)) if tp else None,
    }


def curve(target, row, score, none, grid, cfg):
    return [{"threshold": float(t), **performance(target, row, score, none, t, cfg)} for t in grid]


def collect(model, images, device, cfg):
    decoded = []
    with torch.inference_mode():
        for image in images.split(cfg["batch_size"]):
            probability = model(image.to(device)).softmax(dim=1)
            decoded.append([v.cpu().numpy() for v in decode(probability, round(cfg["neighborhood_mm"]/cfg["spacing_mm"]))])
    return tuple(np.concatenate(col, axis=0) for col in zip(*decoded))


def training_data(data, manifest, cases, role):
    images, targets = [], []
    for case in cases:
        path = data / f"{case}.npz"
        if file_sha256(path) != manifest["cases"][case]["dataset_sha256"]:
            raise ValueError("prepared supervision changed")
        with np.load(path, allow_pickle=False) as archive:
            select = archive["roles"] == role
            images.append(archive["images"][select])
            targets.append(archive["target"][select])
    return TensorDataset(normalize(np.concatenate(images)), torch.from_numpy(np.concatenate(targets).astype(np.int64)))


def fit(data, output, fold, cfg, protocol_path=PROTOCOL):
    output.mkdir(parents=True, exist_ok=True)
    seal = output / "frozen.json"
    if seal.exists():
        validate_seal(seal)
        receipt = read_json(seal)
        if (receipt["fold"] != fold or receipt["protocol_sha256"] != file_sha256(protocol_path)
                or receipt["checkpoint_sha256"] != file_sha256(output / "checkpoint.pt")
                or receipt["dataset_manifest_sha256"] != validate_seal(data / "dataset.json")):
            raise ValueError("inconsistent existing checkpoint")
        return
    held = cfg["folds"][fold]
    sessions = cfg.get("session_anatomies", {case:case for case in cfg["frame_counts"]})
    cases = [case for case, anatomy in sessions.items() if anatomy != held]
    validate_seal(data / "dataset.json")
    manifest = read_json(data / "dataset.json")
    if manifest["protocol_sha256"] != file_sha256(protocol_path):
        raise ValueError("protocol and prepared data differ")
    roles = ("fit", "selection", "calibration")
    role_cases = {role:[case for case in cases if role in manifest["cases"][case]["counts"]] for role in roles}
    dataset, selection, calibration = (training_data(data, manifest, role_cases[role], role)
                                       for role in roles)
    for role in ("fit", "selection", "calibration"):
        if min(sum(manifest["cases"][case]["counts"][role][state] for case in role_cases[role])
               for state in ("positive", "negative")) <= 0:
            raise ValueError(f"{role} lacks positive or negative supervision in {fold}")
    seed = cfg["seed"] + int(fold[1:])
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = SurfaceUNet().to(device)
    batches = DataLoader(dataset, batch_size=cfg["batch_size"], shuffle=True,
                         generator=torch.Generator().manual_seed(seed), drop_last=False)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["learning_rate"], weight_decay=.01)
    select_images, select_targets = selection.tensors
    best = float("inf")
    history = []
    for epoch in range(1, cfg["epochs"]+1):
        model.train()
        sums = torch.zeros(2, device=device, dtype=torch.float64)
        for image, target in batches:
            image, target = image.to(device), target.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(image)
            loss_sum = F.cross_entropy(logits, target, ignore_index=IGNORE, reduction="sum")
            count = (target != IGNORE).sum()
            (loss_sum/count.clamp_min(1)).backward()
            optimizer.step()
            sums += torch.stack((loss_sum.detach(), count))
        model.eval()
        with torch.inference_mode():
            val_sum = 0.
            for img, tgt in DataLoader(selection, batch_size=cfg["batch_size"]):
                val_sum += float(F.cross_entropy(model(img.to(device)), tgt.to(device), ignore_index=IGNORE, reduction="sum"))
        train_loss = float(sums[0]/sums[1].clamp_min(1))
        val_loss = val_sum/int((select_targets != IGNORE).sum())
        history.append({"epoch": epoch, "fit_loss": train_loss, "selection_loss": val_loss})
        if val_loss < best:
            best, selected = val_loss, epoch
            torch.save(model.state_dict(), output / "checkpoint.pt")
        write_json(output / "history.json", history)
        print(f"{fold} epoch {epoch:02} fit={train_loss:.4f} selection={val_loss:.4f}", flush=True)
    model.load_state_dict(torch.load(output / "checkpoint.pt", map_location=device, weights_only=True))
    model.eval()
    cal_images, cal_targets = calibration.tensors
    rows, scores, nones = collect(model, cal_images, device, cfg)
    contenders = curve(cal_targets.numpy(), rows, scores, nones, np.linspace(0, 1, 101), cfg)
    operating = max(contenders, key=lambda v: (v["f1"] or 0, v["precision"] or 0, v["threshold"]))
    write_json(output / "calibration.json", contenders)
    receipt = {"fold": fold, "held_out": held,
               "training_side": sorted({sessions[c] for group in role_cases.values() for c in group}),
               "training_side_sessions_by_role": role_cases,
               "seed": seed,
               "protocol_sha256": file_sha256(protocol_path), "dataset_manifest_sha256": file_sha256(data / "dataset.json"),
               "checkpoint_sha256": file_sha256(output / "checkpoint.pt"), "selected_epoch": selected,
               "threshold": operating["threshold"], "calibration_operating_point": operating,
               "selection_sha256": file_sha256(output / "history.json"),
               "calibration_sha256": file_sha256(output / "calibration.json"),
               "parameters": sum(p.numel() for p in model.parameters()), "torch": torch.__version__,
               "device": torch.cuda.get_device_name() if device.type == "cuda" else "CPU",
               "job_id": __import__("os").environ.get("SLURM_JOB_ID")}
    write_json(seal, receipt)
    write_seal(seal)


def predict(public, model_dir, output, cfg, protocol_path=PROTOCOL, case=None, arm="R4"):
    seal = model_dir / "frozen.json"
    validate_seal(seal)
    receipt = read_json(seal)
    if (receipt["checkpoint_sha256"] != file_sha256(model_dir / "checkpoint.pt")
            or receipt["protocol_sha256"] != file_sha256(protocol_path)):
        raise ValueError("frozen checkpoint/configuration changed")
    case = case or receipt["held_out"]
    anatomy = cfg.get("session_anatomies", {}).get(case, case)
    if anatomy in receipt["training_side"]:
        raise ValueError(f"model was exposed to anatomy {anatomy}")
    checked = [(m, i, s) for m, i, s in public_frames(public) if "lane_id" in m]
    if len(checked) != cfg["frame_counts"][case]:
        raise ValueError("unexpected public frame count")
    images = normalize(np.stack([i for _, i, _ in checked]))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = SurfaceUNet().to(device).eval()
    model.load_state_dict(torch.load(model_dir / "checkpoint.pt", map_location=device, weights_only=True))
    output.mkdir(parents=True, exist_ok=True)
    # Write a regular array after inference to avoid mapped writes on shared storage.
    depth_volume = np.empty((len(checked), 201, 150), dtype=np.float16)
    rows, scores, nones = [], [], []
    start = 0
    phases = []
    points = []
    with torch.inference_mode():
        for batch in images.split(cfg["batch_size"]):
            probs = model(batch.to(device)).softmax(dim=1)
            row, score, none = [t.cpu().numpy() for t in decode(probs, round(cfg["neighborhood_mm"]/cfg["spacing_mm"]))]
            depth_volume[start:start+len(batch)] = probs.cpu().numpy()
            for i, (r, s, n) in enumerate(zip(row, score, none)):
                metadata, _, snapshot = checked[start+i]
                selected = np.flatnonzero((s >= receipt["threshold"]) & (s > n))
                points.append(image_points(snapshot, r[selected], selected, s[selected], metadata))
                phases.append(metadata["frame_sequence"])
            rows.append(row)
            scores.append(score)
            nones.append(none)
            start += len(batch)
    temporary = output / "probabilities.tmp.npy"
    np.save(temporary, depth_volume, allow_pickle=False)
    temporary.replace(output / "probabilities.npy")
    del depth_volume
    raw = stack(points)
    write_cloud(output / f"{arm}_raw", raw)
    write_cloud(output / f"{arm}_fused", fuse(raw, cfg["voxel_mm"]))
    np.savez_compressed(output / "columns.npz", frame=phases, row=np.concatenate(rows).astype(np.int16),
                        confidence=np.concatenate(scores), none=np.concatenate(nones),
                        image_sha256=np.array([m["frame_sha256"] for m, _, _ in checked]))
    file = output / "actor.json"
    write_json(file, {"model_seal_sha256": file_sha256(seal), "checkpoint_sha256": receipt["checkpoint_sha256"],
                      "held_out": case, "anatomy": anatomy, "threshold": receipt["threshold"], "raster_frames": len(checked),
                      "public_frames_sha256": file_sha256(public / "frames.jsonl"),
                      "public_ultrasound_sha256": file_sha256(public / "ultrasound.npz"),
                      "files": {p.name: file_sha256(p) for p in output.iterdir()
                                if p.is_file() and p.name not in {"actor.json", "actor.sha256"}}})
    write_seal(file)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    train = sub.add_parser("fit")
    train.add_argument("data", type=Path)
    train.add_argument("output", type=Path)
    train.add_argument("fold")
    inference = sub.add_parser("predict")
    inference.add_argument("public", type=Path)
    inference.add_argument("model", type=Path)
    inference.add_argument("output", type=Path)
    args = parser.parse_args()
    config = read_json(PROTOCOL)
    if args.command == "fit":
        fit(args.data, args.output, args.fold, config)
    else:
        predict(args.public, args.model, args.output, config)
