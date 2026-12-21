"""Cross-fit the coronal heatmap, transverse SHN and their consistency variant."""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

from experiments.multi_anatomy.stage1_v39.structure.archives import arrays, digest, verified
from experiments.multi_anatomy.stage1_v40.global_vertebra.cache import write
from .model import CoronalHeatmap, StackedTransverse, heatmap_loss
from .observations import ROLE_NAMES, actor_views, targets, volume_path

SEED = 41121
LR = 3e-4
WEIGHT_DECAY = 1e-4
PLANES_PER_SCENE = 8
CONSISTENCY_WEIGHTS = (0., .10)
EPOCHS = 50
PATIENCE = 10


def scene(cache, case, manifest, sup=None):
    actor, coronal, trans, planes = actor_views(volume_path(cache, case), manifest[case]["actor_sha256"])
    label = None
    if sup is not None:
        path = cache / "supervision" / f"{case}.npz"
        verified(path, sup[case]["supervision_sha256"])
        label = targets(actor, arrays(path), coronal, trans, planes)
    return coronal, trans, planes, label


def tensor(value, device):
    return torch.as_tensor(value, device=device)


def plane_batch(target, rng):
    supported = np.flatnonzero(target["transverse_mask"].any(axis=(1, 2, 3)))
    positive = np.array([i for i, row in enumerate(target["landmark_points"]) if len(row)], dtype=np.int64)
    if not len(supported) or not len(positive):
        raise ValueError("Fitting scene lacks qualified transverse observations")
    half = PLANES_PER_SCENE // 2
    a = rng.choice(positive, half, replace=len(positive) < half)
    b = rng.choice(supported, half, replace=len(supported) < half)
    return np.concatenate((a, b))


def losses(models, data, rng, device, fitting, weight):
    coronal, transverse, planes, target = data
    select = plane_batch(target, rng)
    c = tensor(coronal, device).float()[None]
    t = tensor(transverse[select], device).float()
    yc = tensor(target["coronal"], device).float()[None, None]
    mc = tensor(target["coronal_mask"], device)[None, None]
    yt = tensor(target["transverse"][select], device).float()
    mt = tensor(target["transverse_mask"][select], device)
    cross_x = tensor(planes[select], device)
    gate = tensor(target["aligned"][select], device)
    if fitting:
        gain = float(rng.uniform(.9, 1.1))
        bias = float(rng.uniform(-.02, .02))
        for batch in (c, t):
            batch[:, :2] = (gain * batch[:, :2] + bias).clamp(0, 1) * batch[:, 4:5]
        if rng.random() < .5:
            c, yc, mc = (z.flip(-1) for z in (c, yc, mc))
            t, yt, mt = (z.flip(-2) for z in (t, yt, mt))
    with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
        coronal_logits = models[0](c)
        stage_one, stage_two = models[1](t)
    loss_c = heatmap_loss(coronal_logits, yc, mc)
    loss_t = (heatmap_loss(stage_two, yt, mt) + .5 * heatmap_loss(stage_one, yt, mt)) / 1.5
    rel_coronal = coronal_logits.float().sigmoid()[0, 0, cross_x].amax(dim=-1)
    rel_trans = stage_two.float().sigmoid().masked_fill(~mt, 0.).amax(dim=(1, 2, 3))
    gate &= (rel_coronal.detach() >= .2) & (rel_trans.detach() >= .2)
    per_plane = F.smooth_l1_loss(rel_coronal, rel_trans, reduction="none")
    cross = (per_plane * gate).sum() / gate.sum().clamp_min(1)
    total = loss_c + loss_t + weight * cross
    components = [float(v.detach()) for v in (loss_c, loss_t, cross)]
    return total, components, int(gate.sum())


def smoke(models, data, device, seed, weight):
    candidates = tuple(__import__("copy").deepcopy(model) for model in models)
    parameters = [p for model in candidates for p in model.parameters()]
    opt = torch.optim.AdamW(parameters, lr=.001)
    for i in range(10):
        opt.zero_grad(set_to_none=True)
        loss, _, _ = losses(candidates, data, np.random.default_rng(seed), device, False, weight)
        if i == 0:
            initial = float(loss.detach())
        loss.backward()
        if i == 0 and any(p.grad is None or not torch.isfinite(p.grad).all() for p in parameters):
            raise ValueError("Invalid fitting-scene gradient in landmark model")
        opt.step()
    final, _, _ = losses(candidates, data, np.random.default_rng(seed), device, False, weight)
    if not float(final.detach()) < initial:
        raise ValueError("Landmark fitting witness failed")
    return {"initial_loss": initial, "loss_after_10_updates": float(final.detach())}


def fit_fold(args, bank, fold, output, weight, device):
    output.mkdir(parents=True, exist_ok=True)
    checkpoint = output / "best.pt"
    if checkpoint.exists():
        raise FileExistsError(f"Choose another fit directory: {output}")
    start = time.perf_counter()
    seed = SEED + fold["fold"]
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    models = CoronalHeatmap(7).to(device), StackedTransverse(7, len(ROLE_NAMES)).to(device)
    parameters = [p for model in models for p in model.parameters()]
    witness = smoke(models, bank[fold["fit"][0]], device, seed, weight)
    optimizer = torch.optim.AdamW(parameters, lr=LR, weight_decay=WEIGHT_DECAY)
    lr = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=3e-5)
    best, best_epoch, updates = float("inf"), 0, 0
    curves = []
    for epoch in range(1, args.epochs + 1):
        for model in models:
            model.train()
        train, val = [], []
        gates = 0
        for case in rng.permutation(fold["fit"]):
            optimizer.zero_grad(set_to_none=True)
            objective, components, n = losses(models, bank[case], rng, device, True, weight)
            objective.backward()
            torch.nn.utils.clip_grad_norm_(parameters, 5., error_if_nonfinite=True)
            optimizer.step()
            updates += 1
            train.append(components)
            gates += n
        for model in models:
            model.eval()
        with torch.no_grad():
            for j, case in enumerate(fold["validation"]):
                _, components, _ = losses(models, bank[case], np.random.default_rng(seed+j), device, False, weight)
                val.append(components)
        scores = np.mean(val, axis=0)
        # Shared validation criterion excludes the intervention's own consistency loss.
        cost = float(scores[:2].sum())
        if cost < best - .0001:
            best, best_epoch = cost, epoch
            torch.save({"coronal": models[0].state_dict(), "transverse": models[1].state_dict(),
                        "epoch": epoch, "updates": updates, "fold": fold["fold"], "seed": seed, "weight": weight}, checkpoint)
        curves.append({"epoch": epoch, "training_losses": np.mean(train, axis=0).tolist(),
                       "validation_losses": scores.tolist(), "lr": optimizer.param_groups[0]["lr"],
                       "cross_view_qualified_planes": gates, "updates": updates})
        write(output / "curves.json", curves)
        print("B5", fold["fold"], weight, epoch, round(cost, 5), updates, gates, flush=True)
        lr.step()
        if epoch - best_epoch >= args.patience:
            break
    state = torch.load(checkpoint, weights_only=True, map_location=device)
    for model, key in zip(models, ("coronal", "transverse"), strict=True):
        model.load_state_dict(state[key])
        model.eval()
    receipt = {"fold": fold, "seed": seed, "weight": weight, "epochs": len(curves), "best_epoch": best_epoch,
               "checkpoint_sha256": digest(checkpoint), "updates": updates, "selected_updates": state["updates"],
               "lr": LR, "weight_decay": WEIGHT_DECAY, "B5_components_parameters": [sum(p.numel() for p in m.parameters()) for m in models],
               "seconds_training": time.perf_counter() - start, "smoke": witness, "inner_validation_loss": best,
               "source_hashes": {name: digest(Path(__file__).with_name(name)) for name in ("train.py", "model.py", "observations.py")}}
    return models, receipt


@torch.no_grad()
def held_maps(models, data, device):
    coronal, transverse, planes, _ = data
    with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
        central = models[0](tensor(coronal, device).float()[None]).float().sigmoid().cpu().numpy()[0, 0]
        transverse_scores = np.concatenate([
            models[1](tensor(transverse[i:i+16], device).float())[1].float().sigmoid().cpu().numpy()
            for i in range(0, len(planes), 16)
        ])
    return {"coronal": np.where(coronal[4] > 0, central, 0).astype(np.float16),
            "transverse": np.where(transverse[:, 4:5] > 0, transverse_scores, 0).astype(np.float16), "planes": planes}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--patience", type=int, default=PATIENCE)
    parser.add_argument("--folds", type=int, nargs="+", default=list(range(5)))
    args = parser.parse_args()
    manifest = json.loads((args.cache / "actor_manifest.json").read_text())
    verified(args.cache / "folds.json", manifest["folds_sha256"])
    labels = json.loads((args.cache / "supervision_manifest.json").read_text())
    verified(args.cache / "actor_manifest.json", labels["actor_manifest_sha256"])
    actors, references = manifest["cases"], labels["cases"]
    if not torch.cuda.is_available():
        raise RuntimeError("V41-B5 training requires an allocated GPU")
    torch.set_num_threads(2)
    torch.backends.cudnn.allow_tf32 = True
    device = torch.device("cuda")
    for fold in json.loads((args.cache / "folds.json").read_text()):
        if fold["fold"] not in args.folds:
            continue
        bank = {case: scene(args.cache, case, actors, references) for case in fold["fit"] + fold["validation"]}
        for weight in CONSISTENCY_WEIGHTS:
            output = args.out / f"consistency-{weight:.2f}"
            fitted = output / f"fold-{fold['fold']}"
            models, receipt = fit_fold(args, bank, fold, fitted, weight, device)
            held = output / "held"
            held.mkdir(parents=True, exist_ok=True)
            receipt["held"] = {}
            for case in fold["test"]:
                data = scene(args.cache, case, actors)
                outputs = held_maps(models, data, device)
                path = held / f"{case}.npz"
                np.savez_compressed(path, **outputs)
                receipt["held"][case] = digest(path)
            write(fitted / "receipt.json", receipt)


if __name__ == "__main__":
    main()
