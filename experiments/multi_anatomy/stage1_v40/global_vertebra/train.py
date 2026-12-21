"""Train and evaluate anatomical heatmaps on completely held anatomy folds."""
import argparse
import csv
import json
from pathlib import Path
import time

import numpy as np
from scipy.signal import find_peaks
from scipy.optimize import linear_sum_assignment
import torch
from torch.nn import functional as F

from experiments.multi_anatomy.stage1_v39.structure.archives import digest
from .model import GlobalModel

TOLERANCES = (8., 8.)
MIN_DISTANCE_MM = (14., 14.)
THRESHOLDS = (.20, .30, .40, .50, .60)
SEED = 40108


def read_actor(root, case, views):
    with np.load(root / "actor" / f"{case}.npz", allow_pickle=False) as af:
        items = ("coronal", "sagittal")[:views]
        data = np.stack([af[name] for name in items]).astype(np.float32)
        spacing = float(af["spacing"])
        observed = af["longitudinal_observed"]
        positions = float(af["lower"][0]) + spacing * np.arange(len(observed))
    return data, positions, spacing, observed


def read_target(root, case):
    with np.load(root / "supervision" / f"{case}.npz", allow_pickle=False) as labels:
        return labels["centers_mm"], labels["boundary_mm"], labels["foreground"]


def target(positions, observed, centers, boundaries, foreground):
    bands = []
    finite = np.isfinite(centers)
    if finite.sum() < 2:
        mask = np.zeros_like(observed)
    else:
        # Unknown anatomy outside qualified visible support is not treated as background.
        low, high = np.nanmin(centers) - 10., np.nanmax(centers) + 10.
        mask = observed & (positions >= low) & (positions <= high)
        for center in centers[np.flatnonzero(~finite)]:
            assert np.isnan(center)
        known = np.flatnonzero(finite)
        for left, right in zip(known[:-1], known[1:], strict=True):
            if right-left > 1:
                mask &= ~((positions > centers[left]+8.) & (positions < centers[right]-8.))
    for targets, sigma in ((centers, 4.), (boundaries, 3.)):
        valid = targets[np.isfinite(targets)]
        if len(valid):
            band = np.exp(-.5 * ((positions[:, None] - valid[None, :]) / sigma)**2).max(axis=1)
        else:
            band = np.zeros_like(positions)
        bands.append(band)
    bands.append(foreground)
    eligible = np.stack((mask, mask & np.isfinite(boundaries).any(), mask))
    return np.array(bands, np.float32), eligible


def augmentation(inputs, values, masks, seed):
    """Shift all physically aligned representations together without wrapping."""
    generator = np.random.default_rng(seed)
    for k in range(len(inputs)):
        shift = int(generator.integers(-10, 11))
        if shift:
            inputs[k] = np.roll(inputs[k], shift, axis=-2)
            values[k] = np.roll(values[k], shift, axis=-1)
            masks[k] = np.roll(masks[k], shift, axis=-1)
            padding = slice(None, shift) if shift > 0 else slice(shift, None)
            inputs[k, :, :, padding, :] = 0
            masks[k, :, padding] = False
        inputs[k, :, :6] *= float(generator.uniform(.92, 1.08))
    return inputs, values, masks


def masked_loss(logits, target_, eligible):
    objective = F.binary_cross_entropy_with_logits(logits, target_, reduction="none")
    objective *= 1 + 3 * target_
    weight = logits.new_tensor([1., 1., .5])[None, :, None]
    return (objective * eligible * weight).sum() / (eligible * weight).sum().clamp_min(1)


def decode(probabilities, axis, spacing, observed, thresholds):
    results = []
    for channel, (threshold, gap) in enumerate(zip(thresholds, MIN_DISTANCE_MM, strict=True)):
        evidence = np.where(observed, probabilities[channel], 0)
        rows, _ = find_peaks(evidence, height=threshold, distance=max(1, int(round(gap / spacing))))
        results.extend((axis[rows], evidence[rows]))
    return results


def match(prediction, truth, tolerance):
    truth = truth[np.isfinite(truth)]
    if not len(prediction) or not len(truth):
        return [], len(prediction), len(truth)
    delta = np.abs(prediction[:, None] - truth[None])
    rows, columns = linear_sum_assignment(np.where(delta <= tolerance, delta, 10000.))
    return [float(delta[i, j]) for i, j in zip(rows, columns, strict=True) if delta[i, j] <= tolerance], len(prediction), len(truth)


def forward(model, bank, cases, device):
    batch = torch.from_numpy(np.stack([bank[case][0] for case in cases])).to(device)
    return model(batch)


def validate(model, bank, cases, device):
    model.eval()
    with torch.no_grad():
        p = forward(model, bank, cases, device).sigmoid().cpu().numpy()
    best = []
    for channel in range(2):
        ranks = []
        for threshold in THRESHOLDS:
            matched, count = [], []
            for case, result in zip(cases, p, strict=True):
                _, axis, spacing, observed, refs, _, _ = bank[case]
                points = decode(result, axis, spacing, observed, (threshold, threshold))[2*channel]
                errors, predictions, reference = match(points, refs[channel], TOLERANCES[channel])
                count.append(predictions + reference)
                matched.append(len(errors))
            f1 = 2 * sum(matched) / max(1, sum(count))
            ranks.append((f1, threshold))
        best.append(max(ranks))
    return best[0][0] + best[1][0], (best[0][1], best[1][1]), best


def minibatch(bank, cases, device, seed=None):
    buffer = [bank[case] for case in cases]
    x = np.stack([row[0] for row in buffer])
    y = np.stack([row[-2] for row in buffer])
    m = np.stack([row[-1] for row in buffer])
    if seed is not None:
        x, y, m = augmentation(x, y, m, seed)
    return [torch.from_numpy(item).to(device) for item in (x, y, m)]


def overfit(bank, cases, views, device):
    model = GlobalModel(views).to(device)
    optim = torch.optim.AdamW(model.parameters(), lr=.003)
    x, y, mask = minibatch(bank, cases[:2], device)
    initial, reached, last = None, set(), float("inf")
    for _ in range(25):
        optim.zero_grad(set_to_none=True)
        objective = masked_loss(model(x), y, mask)
        objective.backward()
        for name, param in model.named_parameters():
            if param.grad is not None and torch.isfinite(param.grad).all() and param.grad.abs().max() > 0:
                reached.add(name)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2., error_if_nonfinite=True)
        optim.step()
        loss = float(objective.detach())
        if initial is None:
            initial = loss
        last = loss
    if last >= .85 * initial or len(reached) != len(tuple(model.parameters())):
        raise RuntimeError(f"Failed fitting-only gradient/small-overfit check {initial=:.4f} {last=:.4f} {len(reached)=}")
    return {"initial_loss": initial, "final_loss": last, "parameter_tensors_with_gradient": len(reached),
            "two_fitting_anatomies": cases[:2]}


def fit_fold(fold, bank, args, device, manifest_shas):
    seed = SEED + fold["fold"]
    torch.manual_seed(seed)
    np_rng = np.random.default_rng(seed)
    fit = fold["fit"]
    validation = fold["validation"]
    model = GlobalModel(args.views).to(device)
    if fold["fold"] == 0:
        check = overfit(bank, fit, args.views, device)
        (args.output / "optimization_smoke.json").write_text(json.dumps(check, indent=2) + "\n")
    optim = torch.optim.AdamW(model.parameters(), lr=.0003, weight_decay=.0001)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optim, args.epochs, eta_min=.00003)
    best, curves, stale, updates = -1., [], 0, 0
    path = args.output / f"fold-{fold['fold']}.pt"
    start = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        model.train()
        shuffled = np_rng.permutation(fit).tolist()
        losses, grad_norms = [], []
        for index in range(0, len(fit), args.batch):
            x, y, eligible = minibatch(bank, shuffled[index:index + args.batch], device, int(np_rng.integers(1 << 32)))
            optim.zero_grad(set_to_none=True)
            objective = masked_loss(model(x), y, eligible)
            objective.backward()
            grad = torch.nn.utils.clip_grad_norm_(model.parameters(), 2., error_if_nonfinite=True)
            optim.step()
            updates += 1
            losses.append(float(objective.detach()))
            grad_norms.append(float(grad))
        score, thresholds, val = validate(model, bank, validation, device)
        curves.append({"epoch": epoch, "train_loss": float(np.mean(losses)), "validation_center_f1": val[0][0],
                       "validation_boundary_f1": val[1][0], "lr": optim.param_groups[0]["lr"],
                       "gradient_norm_mean": float(np.mean(grad_norms)), "updates": updates})
        schedule.step()
        if score > best + 1e-7:
            best, chosen, stale = score, epoch, 0
            torch.save({"state": model.state_dict(), "chosen_epoch": epoch, "thresholds": thresholds,
                        "fold": fold, "views": args.views, "seed": seed, "manifests": manifest_shas}, path)
        else:
            stale += 1
        if epoch % 10 == 0:
            print(f"views={args.views} fold={fold['fold']} epoch={epoch} validation={score:.3f} best={best:.3f}", flush=True)
        if epoch >= 24 and stale >= 15:
            break
    with (args.output / f"fold-{fold['fold']}_curve.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=curves[0].keys())
        writer.writeheader()
        writer.writerows(curves)
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["state"])
    model.eval()
    held = []
    elapsed = time.perf_counter() - start
    for case in fold["test"]:
        x, axis, spacing, observed = read_actor(args.cache, case, args.views)
        with torch.no_grad():
            probability = model(torch.from_numpy(x[None]).to(device)).sigmoid().cpu().numpy()[0]
        centers, cs, bounds, bs = decode(probability, axis, spacing, observed, checkpoint["thresholds"])
        target_path = args.output / "held" / f"{case}.npz"
        np.savez_compressed(target_path, centers_mm=centers, center_scores=cs, boundary_mm=bounds, boundary_scores=bs,
                            foreground_probability=probability[2], heatmap=probability, longitudinal_axis_mm=axis,
                            thresholds=checkpoint["thresholds"], fold=fold["fold"])
        held.append({"case": case, "sha256": digest(target_path)})
    return {"fold": fold, "epoch": chosen, "epochs": epoch, "optimizer_updates": updates,
            "train_anatomies": len(fit), "val_anatomies": len(validation), "parameters": sum(p.numel() for p in model.parameters()),
            "thresholds": checkpoint["thresholds"], "seconds": elapsed, "checkpoint": path.name,
            "checkpoint_sha256": digest(path), "held": held}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--views", type=int, choices=(1, 2), required=True)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch", type=int, default=6)
    args = parser.parse_args()
    torch.set_num_threads(2)
    if not torch.cuda.is_available():
        raise RuntimeError("The full fitting run expects the scheduled CUDA GPU")
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    device = torch.device("cuda")
    (args.output / "held").mkdir(parents=True, exist_ok=True)
    split = json.loads((args.cache / "folds.json").read_text())
    manifests = {key: digest(args.cache / key)
                 for key in ("folds.json", "actor_manifest.json", "supervision_manifest.json")}
    for fold in split:
        # Open only the fitting and inner validation labels here. Held inference
        # reads only the actor cache, which was sealed before reference assembly.
        bank = {}
        for case in fold["fit"] + fold["validation"]:
            x, axis, spacing, observed = read_actor(args.cache, case, args.views)
            centers, boundary, fg = read_target(args.cache, case)
            refs = (centers, boundary)
            values, valid = target(axis, observed, centers, boundary, fg)
            bank[case] = x, axis, spacing, observed, refs, values, valid
        result = fit_fold(fold, bank, args, device, manifests)
        (args.output / f"fold-{fold['fold']}_receipt.json").write_text(json.dumps(result, indent=2) + "\n")
        print(f"completed views={args.views} fold={fold['fold']} selected={result['epoch']}", flush=True)


if __name__ == "__main__":
    main()
