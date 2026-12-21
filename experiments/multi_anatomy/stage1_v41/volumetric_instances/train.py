"""Cross-fit genuine 3D encoders, locking actor-only held maps before scoring."""
import argparse
import copy
import json
from pathlib import Path
import time

import numpy as np
from scipy.spatial import cKDTree
import torch
from torch.nn import functional as F

from experiments.multi_anatomy.stage1_v39.structure.archives import arrays, digest, verified
from experiments.multi_anatomy.stage1_v40.global_vertebra.cache import write
from .cache import CHANNELS, SPACING
from .model import VolumetricInstances, balanced_bce, instance_loss

MAX_EPOCHS = 100
PATIENCE = 15
SEED = 41029
LR = 3e-4
WD = 1e-4


def selected_pairs(xyz, allowed, train=False):
    points = np.flatnonzero(allowed)
    if len(points) < 2:
        return np.empty((0, 2), np.int64)
    if train:
        return points[cKDTree(xyz[points]).query_pairs(22., output_type="ndarray")]
    # Keep local edges as well as a small set of longer measured bridges.
    ranks = [*range(1, 12), 13, 17, 23, 31, 41, 55, 71]
    distance, near = cKDTree(xyz[points]).query(xyz[points], k=np.array(ranks) + 1, distance_upper_bound=25.)
    rank = np.broadcast_to(np.arange(len(points))[:, None], near.shape)
    valid = np.isfinite(distance)
    edges = np.column_stack((points[rank[valid]], points[near[valid]]))
    return np.unique(np.sort(edges, axis=1), axis=0)


def load_actor(cache, case, manifest):
    path = cache / "actor" / f"{case}.npz"
    verified(path, manifest[case]["actor_sha256"])
    actor = arrays(path)
    volume = actor.pop("volume")
    active = (volume[4] > 0) | (volume[5] > 0)
    axes = [np.flatnonzero(active.any(axis=tuple(a for a in range(3) if a != i))) for i in range(3)]
    start = np.array([max(0, int(axis[0]) - 5) for axis in axes])
    end = np.array([min(size, int(axis[-1]) + 6) for axis, size in zip(axes, active.shape, strict=True)])
    end = np.minimum(active.shape, end + (8 - (end - start) % 8) % 8)
    box = tuple(slice(a, b) for a, b in zip(start, end, strict=True))
    actor["volume"] = np.ascontiguousarray(volume[(slice(None), *box)])
    actor["coords"] = ((actor["xyz"] - actor["origin_mm"]) / SPACING - start).astype(np.float32)
    actor["crop_ijk"] = start
    actor["measured"] = np.column_stack((
        actor["vertex_confidence"], np.log1p(actor["vertex_observations"]).clip(0, 5) / 5,
        np.log1p(actor["vertex_lanes"]).clip(0, 4) / 4,
    )).astype(np.float32)
    return actor


def load_label(cache, case, labels, actor):
    path = cache / "supervision" / f"{case}.npz"
    verified(path, labels[case]["supervision_sha256"])
    label = arrays(path)
    owner = label["target"]
    edges = selected_pairs(actor["xyz"], owner > 0, train=True)
    same = owner[edges[:, 0]] == owner[edges[:, 1]]
    label["positive_edges"] = edges[same]
    label["negative_edges"] = edges[~same]
    return label


def view_augmentation(volume, coords, rng):
    voxel = np.array(volume.shape[-3:], dtype=np.float32)
    center = (voxel - 1) / 2
    theta = float(rng.uniform(-.035, .035))
    c, s = np.cos(theta), np.sin(theta)
    flip = -1. if rng.uniform() < .50 else 1.
    rotation = np.array([[c, -s*flip, 0], [s, c*flip, 0], [0, 0, 1]], dtype=np.float32)
    shift = rng.uniform(-2, 2, size=3).astype(np.float32)
    coords = (coords - center) @ rotation.T + center + shift
    # The resampling transform maps output locations into the original scene.
    affine = np.empty((3, 4), np.float32)
    affine[:, :3] = (rotation.T * voxel[None, :] / voxel[:, None])[::-1, ::-1]
    affine[:, 3] = (-2 * (rotation.T @ shift) / voxel)[::-1]
    grid = F.affine_grid(torch.from_numpy(affine).to(volume)[None], volume.shape, align_corners=False)
    smooth = F.grid_sample(volume[:, [0, 1, 2, 3, 5, 6]], grid, align_corners=False)
    observed = F.grid_sample(volume[:, 4:5], grid, mode="nearest", align_corners=False) > .5
    smooth[:, :2] = (smooth[:, :2] * rng.uniform(.88, 1.12) + rng.uniform(-.025, .025)).clamp(0, 1)
    smooth[:, :4].masked_fill_(~observed, 0.)
    volume = torch.cat((smooth[:, :4], observed.to(volume.dtype), smooth[:, 4:]), dim=1)
    visible = ((coords >= 0) & (coords <= voxel - 1)).all(axis=1)
    if rng.uniform() < .4:
        # Remove an actor-space observation block and its affected supervision.
        all_points = coords[visible]
        center = all_points[rng.integers(len(all_points))]
        half_size = np.array([rng.uniform(5, 14), rng.uniform(4, 12), rng.uniform(4, 10)])
        low = np.maximum(0, (center - half_size).astype(int))
        high = np.minimum(voxel.astype(int), (center + half_size).astype(int) + 1)
        volume[(slice(None), slice(None), *(slice(a, b) for a,b in zip(low, high, strict=True)))] = 0
        visible &= ~((coords >= low) & (coords < high)).all(axis=1)
    return volume, coords, visible


def sample_edges(edges, count, rng, visible):
    if not len(edges):
        return edges
    if len(edges) > count:
        edges = edges[rng.choice(len(edges), count, replace=False)]
    return edges[visible[edges].all(axis=1)]


def to_device(data, device):
    return torch.as_tensor(data, device=device)


def loss_on_scene(model, actor, label, device, rng, augment):
    volume = to_device(actor["volume"], device).float()[None]
    coords = actor["coords"]
    visible = np.ones(len(coords), bool)
    if augment:
        volume, coords, visible = view_augmentation(volume, coords, rng)
    points = to_device(coords, device)
    owner = to_device(np.where(visible, label["target"], -1), device)
    target_fg = torch.where(owner < 0, -1, (owner > 0).to(owner))
    target_boundary = to_device(np.where(visible, label["measured_boundary"], -1), device)
    positive = sample_edges(label["positive_edges"], 4096, rng, visible)
    negative = sample_edges(label["negative_edges"], 4096, rng, visible)
    pairs = to_device(np.concatenate((positive, negative)), device)
    target_affinity = torch.arange(len(pairs), device=device) < len(positive)
    with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
        fg, boundary, embeddings, values = model(volume, points, to_device(actor["measured"], device))
        affinity = model.pair_logits(values, points * SPACING, pairs)
    losses = torch.stack((balanced_bce(fg, target_fg), balanced_bce(boundary, target_boundary),
                          balanced_bce(affinity, target_affinity), instance_loss(embeddings, owner)))
    return (losses[:3].sum() + .5 * losses[3]), losses.detach().cpu().tolist()


def load_bank(cache, fold, manifest, label_manifest):
    bank = {}
    for case in fold["fit"] + fold["validation"]:
        actor = load_actor(cache, case, manifest)
        bank[case] = actor, load_label(cache, case, label_manifest, actor)
    return bank


def to_probability(logit):
    return logit.float().sigmoid().cpu().numpy()


@torch.no_grad()
def predict(model, actor, device):
    model.eval()
    candidates = selected_pairs(actor["xyz"], np.isin(actor["part"], (0, 1, 2)))
    volume = to_device(actor["volume"], device).float()[None]
    point = to_device(actor["coords"], device)
    with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
        fg, boundary, vector, values = model(volume, point, to_device(actor["measured"], device))
        probabilities = [to_probability(model.pair_logits(values, point * SPACING, to_device(block, device)))
                         for block in np.array_split(candidates, 1 + len(candidates) // 16000)]
    return {"foreground": to_probability(fg), "boundary": to_probability(boundary),
            "embedding": vector.cpu().numpy(), "pairs": candidates, "affinity": np.concatenate(probabilities)}


def check_gradients(model, bank, fold, device, seed):
    case = fold["fit"][0]
    scenes = [bank[case], bank[fold["fit"][1]]]
    model.train()
    model.zero_grad(set_to_none=True)
    rng = np.random.default_rng(seed)
    loss, _ = loss_on_scene(model, *scenes[0], device, rng, True)
    loss.backward()
    for name, param in model.named_parameters():
        if param.grad is None or not torch.isfinite(param.grad).all():
            raise ValueError(f"Missing or invalid gradient {name}")
    if any(not any(param.grad.abs().sum() > 0 for param in branch.parameters())
           for branch in (model.volume, model.foreground, model.boundary, model.affinity, model.embedding)):
        # The first anatomy can lack a qualified negative ownership edge.
        loss, _ = loss_on_scene(model, *scenes[1], device, rng, True)
        loss.backward()
        assert all(any(param.grad.abs().sum() > 0 for param in branch.parameters())
                   for branch in (model.volume, model.foreground, model.boundary, model.affinity, model.embedding))
    model.zero_grad(set_to_none=True)
    probe = copy.deepcopy(model)
    optimizer = torch.optim.AdamW(probe.parameters(), lr=1e-3, weight_decay=WD)
    initial = None
    for i in range(12):
        optimizer.zero_grad(set_to_none=True)
        objective, _ = loss_on_scene(probe, *scenes[0], device, np.random.default_rng(seed), False)
        if i == 0:
            initial = float(objective.detach())
        objective.backward()
        optimizer.step()
    final, _ = loss_on_scene(probe, *scenes[0], device, np.random.default_rng(seed), False)
    if not float(final.detach()) < initial:
        raise ValueError("A fitting-scene optimization witness did not lower the qualified objective")
    return {"initial": initial, "after_12_updates": float(final.detach()), "gradient_heads": 5}


def train_fold(args, fold, manifest, label_manifest, device):
    fold_id = fold["fold"]
    output = args.out / f"fold-{fold_id}"
    output.mkdir(parents=True, exist_ok=True)
    checkpoint = output / "best.pt"
    if checkpoint.exists():
        raise FileExistsError(f"Use a distinct fit directory: {checkpoint.parent}")
    started = time.perf_counter()
    seed = SEED + fold_id
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = VolumetricInstances(args.architecture, len(CHANNELS)).to(device)
    bank = load_bank(args.cache, fold, manifest, label_manifest)
    smoke = check_gradients(model, bank, fold, device, seed)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=3e-5)
    best = float("inf")
    best_epoch = updates = 0
    curves = []
    for epoch in range(1, args.epochs + 1):
        begin = time.perf_counter()
        model.train()
        training = []
        for case in rng.permutation(fold["fit"]):
            optimizer.zero_grad(set_to_none=True)
            loss, components = loss_on_scene(model, *bank[case], device, rng, True)
            if not torch.isfinite(loss):
                raise ValueError(f"Nonfinite fit objective at epoch {epoch}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5., error_if_nonfinite=True)
            optimizer.step()
            updates += 1
            training.append([float(loss.detach()), *components])
        model.eval()
        validation = []
        with torch.no_grad():
            for case in fold["validation"]:
                loss, comp = loss_on_scene(model, *bank[case], device, np.random.default_rng(seed), False)
                validation.append([float(loss), *comp])
        v_loss = float(np.mean(validation, axis=0)[0])
        if v_loss < best - .0001:
            best, best_epoch = v_loss, epoch
            torch.save({"state_dict": model.state_dict(), "fold": fold_id, "seed": seed,
                        "arch": args.architecture, "epoch": epoch, "updates": updates}, checkpoint)
        row = {"epoch": epoch, "seconds": time.perf_counter() - begin, "lr": optimizer.param_groups[0]["lr"],
               "training": np.mean(training, axis=0).tolist(), "validation": np.mean(validation, axis=0).tolist(),
               "optimizer_updates": updates}
        curves.append(row)
        write(output / "curves.json", curves)
        print(args.architecture, fold_id, epoch, round(row["training"][0], 4), round(v_loss, 4), updates, flush=True)
        scheduler.step()
        if epoch - best_epoch >= args.patience:
            break
    state = torch.load(checkpoint, map_location=device, weights_only=True)
    model.load_state_dict(state["state_dict"])
    del bank
    held = {}
    (args.out / "held").mkdir(exist_ok=True)
    for case in fold["test"]:
        actor = load_actor(args.cache, case, manifest)
        prediction = predict(model, actor, device)
        file = args.out / "held" / f"{case}.npz"
        np.savez_compressed(file, **prediction)
        held[case] = digest(file)
    receipt = {
        "architecture": args.architecture, "fold": fold, "seed": seed, "best_epoch": best_epoch,
        "best_validation_loss": best, "epochs": len(curves), "updates": updates, "selected_updates": state["updates"],
        "checkpoint_sha256": digest(checkpoint), "held": held, "smoke": smoke, "lr": LR, "weight_decay": WD,
        "batch_cases": 1, "parameter_count": sum(p.numel() for p in model.parameters()),
        "seconds": time.perf_counter() - started, "device": str(device), "torch": torch.__version__,
        "source_hashes": {name: digest(Path(__file__).with_name(name)) for name in ("train.py", "model.py", "cache.py")},
    }
    write(output / "receipt.json", receipt)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--architecture", choices=("unet3d", "residual3d"), required=True)
    parser.add_argument("--epochs", type=int, default=MAX_EPOCHS)
    parser.add_argument("--patience", type=int, default=PATIENCE)
    parser.add_argument("--folds", type=int, nargs="+", default=list(range(5)))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((args.cache / "actor_manifest.json").read_text())
    verified(args.cache / "folds.json", manifest["folds_sha256"])
    labels = json.loads((args.cache / "supervision_manifest.json").read_text())
    verified(args.cache / "actor_manifest.json", labels["actor_manifest_sha256"])
    if not torch.cuda.is_available():
        raise RuntimeError("Substantial volume training requires an allocated GPU")
    device = torch.device("cuda")
    torch.set_num_threads(2)
    torch.backends.cudnn.allow_tf32 = True
    for fold in json.loads((args.cache / "folds.json").read_text()):
        if fold["fold"] in args.folds:
            train_fold(args, fold, manifest["cases"], labels["cases"], device)


if __name__ == "__main__":
    main()
