"""Cross-fit global Sacrum and relative transition models on registered ultrasound."""

import argparse
import csv
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

from experiments.multi_anatomy.stage1_v39.structure.archives import digest
from .data import Observations, collate, prepare, read_observation
from .model import AnchorNet, MODES, objective


def json_out(path, data):
    path.write_text(json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + "\n")


def csv_out(path, rows):
    with path.open("w", newline="") as stream:
        fields = list(rows[0])
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def canonical_folds(path):
    doc = json.loads(path.read_text())
    if "folds" in doc:
        doc = doc["folds"]
    if isinstance(doc, dict):
        doc = [dict(row, name=str(name)) for name, row in doc.items()]
    folds = []
    for i, fold in enumerate(doc):
        fit = fold.get("train", fold.get("fit", fold.get("fitting")))
        validation = fold.get("validation", fold.get("val"))
        testing = fold.get("test", fold.get("held"))
        if not all((fit, validation, testing)):
            raise ValueError(f"Missing folds from registered cache for {fold.keys()}")
        parts = [set(v) for v in (fit, validation, testing)]
        if any(parts[i] & parts[j] for i, j in ((0, 1), (0, 2), (1, 2))):
            raise ValueError("Cross-fitting partitions overlap")
        folds.append(dict(name=fold.get("name", fold.get("fold", str(i))),
                          train=sorted(fit), validation=sorted(validation), test=sorted(testing)))
    held = [case for fold in folds for case in fold["test"]]
    union = {case for fold in folds for k in ("train", "validation", "test") for case in fold[k]}
    if len(set(held)) != len(held) or set(held) != union:
        raise ValueError("Expected exactly one held prediction for each pooled anatomy")
    return folds


def deliver(batch, device):
    ids, views, valid, x, label, events = batch
    views = tuple(a.to(device) for a in views)
    return ids, views, valid.to(device), x, label.to(device) if label is not None else None, events


def prob_for(model, batch, device):
    ids, views, valid, x, _, events = deliver(batch, device)
    return ids, model(views, valid).sigmoid().cpu().numpy(), valid.cpu().numpy(), x, events


def measured_support(obs, edge):
    caudal = obs["xyz"][:, 0] - edge
    # Coordinates increase caudally in the registered SonoGym raster.
    surface = (caudal >= -2.0) & (caudal <= 14.0)
    return int(surface.sum()), int(np.unique(np.rint(obs["xyz"][surface, 0] / 1.5)).size)


def decode(prob, valid, x, obs, threshold, prior_gap):
    """Read each event from registered evidence, keeping uncertainty explicit."""
    valid = valid[:len(x)].copy()
    edge_likelihood = prob[1, :len(x)].copy()
    edge_likelihood[~valid] = -1
    peak = int(np.argmax(edge_likelihood))
    confidence = float(edge_likelihood[peak])
    edge = float(x[peak])
    returns, support_sites = measured_support(obs, edge)
    if confidence < threshold or returns < 12 or support_sites < 3:
        return dict(edge=None, edge_score=max(0., confidence), adjacent=None, transition=None,
                    extent=None, returns=returns, support_sites=support_sites, reason="anchor_abstained")
    extent = (prob[0, :len(x)] >= threshold) & valid
    evt = {"edge": edge, "edge_score": confidence, "adjacent": None, "transition": None,
           "extent": [float(x[extent].min()), float(x[extent].max())] if extent.any() else None,
           "returns": returns, "support_sites": support_sites, "reason": "anchor_only"}
    if len(prob) == 2:
        if prior_gap is not None:
            evt["adjacent"] = edge - prior_gap
            evt["reason"] = "training_median_gap"
        return evt
    plausible = valid & (x < edge - 3) & (x >= edge - 65)
    if not plausible.any():
        return evt
    next_likelihood = np.where(plausible, prob[2, :len(x)], -1.0)
    j = int(next_likelihood.argmax())
    if next_likelihood[j] < threshold:
        return evt
    between = valid & (x > x[j]) & (x < edge)
    midpoint = np.where(between, prob[3, :len(x)], -1.0)
    if not between.any() or midpoint.max() < threshold:
        return evt
    evt.update(adjacent=float(x[j]), transition=float(x[np.argmax(midpoint)]), reason="paired_events")
    return evt


def penalty(pred, true, cap=30.0):
    if not np.isfinite(true):
        return cap if pred is not None else 0.
    return cap if pred is None else min(cap, abs(pred - true))


def prior_gap(train):
    gaps = [float(center[0] - center[1]) for *_, center in train.items
            if np.isfinite(center[:2]).all()]
    return float(np.median(gaps)) if gaps else None


@torch.no_grad()
def validation(model, loader, device, val_observations, gap):
    model.eval()
    losses, records = [], []
    for batch in loader:
        _, views, valid, _, label, _ = deliver(batch, device)
        losses.append(float(objective(model(views, valid), label)))
        ids, probabilities, masks, x, landmarks = prob_for(model, batch, device)
        for name, prob, mask, coords, expected in zip(ids, probabilities, masks, x, landmarks, strict=True):
            records.append((prob, mask, coords, expected, val_observations[name]))
    best = None
    for threshold in (0.3, 0.45, 0.6):
        edge = []
        adjacency = []
        for prob, mask, coords, expected, obs in records:
            result = decode(prob, mask, coords, obs, threshold, gap)
            edge.append(penalty(result["edge"], expected[0]))
            adjacency.append(penalty(result["adjacent"], expected[1]))
        score = float(np.mean(edge) + 0.25 * np.mean(adjacency))
        candidate = (score, threshold)
        if best is None or candidate < best:
            best = candidate
    return float(np.mean(losses)), best[0], best[1]


def backward_smoke(train, model_args, device):
    # Pick a training anatomy with qualified targets for each trained head.
    heads = MODES[model_args[1]]
    chosen = next(record for record in train.items if all(torch.any(record[4][i] >= 0) for i in range(heads)))
    fit = AnchorNet(*model_args).to(device)
    batch = deliver(collate([chosen]), device)
    _, views, support, _, label, _ = batch
    optim = torch.optim.AdamW(fit.parameters(), lr=0.003)
    initial = float(objective(fit(views, support), label).detach())
    recent = initial
    active = 0
    for _ in range(24):
        optim.zero_grad(set_to_none=True)
        loss = objective(fit(views, support), label)
        loss.backward()
        for param in fit.parameters():
            if param.grad is None or not torch.isfinite(param.grad).all():
                raise ValueError("Smoke check found absent or nonfinite gradients")
        active = sum(int(p.grad.abs().sum() > 0) for p in fit.parameters())
        optim.step()
        recent = float(loss.detach())
    if active != sum(1 for _ in fit.parameters()) or recent >= initial:
        raise ValueError(f"Training sample overfit check failed {initial} -> {recent}, active={active}")
    return dict(initial_loss=initial, final_loss=recent, trainable_tensors_with_grad=active, updates=24)


def run(args):
    target_dir = args.output / "supervision"
    args.output.mkdir(parents=True, exist_ok=True)
    if args.phase == "prepare":
        nodes = prepare(args.cache, args.reference, target_dir)
        json_out(args.output / "supervision_manifest.json", nodes)
        print("Prepared", len(nodes), "anatomies;", sum(r["edge_qualified"] for r in nodes.values()), "qualified edges",
              flush=True)
        return
    folds = canonical_folds(args.folds)
    device = torch.device(args.device)
    torch.set_num_threads(1)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("Sacrum training job lacks its requested GPU")
    for k, fold in enumerate(folds):
        if args.only_fold is not None and k != args.only_fold:
            continue
        run_dir = args.output / args.mode / str(fold["name"])
        run_dir.mkdir(parents=True, exist_ok=True)
        checkpoint = run_dir / "checkpoint.pt"
        if args.phase == "train":
            if checkpoint.exists():
                raise FileExistsError(checkpoint)
            seed = args.seed + k
            torch.manual_seed(seed)
            np.random.seed(seed)
            train = Observations(args.cache, fold["train"], target_dir, augment=True)
            val = Observations(args.cache, fold["validation"], target_dir)
            train_loader = DataLoader(train, batch_size=4, shuffle=True, collate_fn=collate)
            val_loader = DataLoader(val, batch_size=4, collate_fn=collate)
            val_observations = {case: read_observation(args.cache, case) for case in fold["validation"]}

            channels = [a.shape[0] for a in train.items[0][1]]
            model_args = (channels, args.mode)
            gap = prior_gap(train)
            smoke = backward_smoke(train, model_args, device)
            torch.manual_seed(seed)
            model = AnchorNet(*model_args).to(device)
            opt = torch.optim.AdamW(model.parameters(), lr=0.0003, weight_decay=0.0001)
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=3e-5)
            learning = []
            best_state, best_key, best_epoch, updates = None, (np.inf, np.inf), 0, 0
            start = time.perf_counter()
            for epoch in range(1, args.epochs + 1):
                model.train()
                log, gradients = [], []
                current_lr = float(opt.param_groups[0]["lr"])
                for batch in train_loader:
                    _, views, valid, _, label, _ = deliver(batch, device)
                    opt.zero_grad(set_to_none=True)
                    loss = objective(model(views, valid), label)
                    loss.backward()
                    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0, error_if_nonfinite=True)
                    opt.step()
                    gradients.append(float(norm))
                    log.append(float(loss.detach()))
                    updates += 1
                val_loss, val_metric, threshold = validation(model, val_loader, device, val_observations, gap)
                row = dict(epoch=epoch, train_loss=float(np.mean(log)), val_loss=val_loss,
                           val_event_penalty_mm=val_metric, threshold=threshold, lr=current_lr,
                           updates=updates, gradient_norm_max=max(gradients))
                learning.append(row)
                if (val_metric, val_loss) < best_key:
                    best_key, best_epoch = (val_metric, val_loss), epoch
                    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                    best_threshold = threshold
                scheduler.step()
                if epoch - best_epoch >= args.patience:
                    break
            meta = dict(architecture="Registered AnchorNet", channels=channels, mode=args.mode,
                        pretrained=False, seed=seed, selected_epoch=best_epoch, threshold=best_threshold,
                        requested_epochs=args.epochs, completed_epochs=epoch, patience=args.patience,
                        parameters=sum(p.numel() for p in model.parameters()), updates=updates,
                        train_anatomies=len(train), validation_anatomies=len(val), split=fold,
                        prior_gap_mm=gap, smoke=smoke, wall_seconds=time.perf_counter() - start,
                        fold_sha256=digest(args.folds), supervision_sha256=digest(args.output / "supervision_manifest.json"),
                        optimizer="AdamW", batch_size=4, initial_lr=0.0003, minimum_lr=3e-5, weight_decay=0.0001)
            torch.save(dict(state=best_state, meta=meta), checkpoint)
            csv_out(run_dir / "curves.csv", learning)
            json_out(run_dir / "fit.json", dict(meta, checkpoint_sha256=digest(checkpoint)))
            print("FIT", args.mode, fold["name"], "epoch", best_epoch, "updates", updates,
                  "val", best_key, "seconds", meta["wall_seconds"], flush=True)
        else:
            ckpt = torch.load(checkpoint, map_location="cpu", weights_only=True)
            meta = ckpt["meta"]
            if meta["split"] != fold or digest(args.folds) != meta["fold_sha256"]:
                raise ValueError("Prediction split differs from training split")
            test = Observations(args.cache, fold["test"])
            model = AnchorNet(meta["channels"], args.mode).to(device)
            model.load_state_dict(ckpt["state"])
            model.eval()
            actor_path = run_dir / "actor.json"
            if actor_path.exists():
                raise FileExistsError(actor_path)
            outputs = {}
            with torch.no_grad():
                for batch in DataLoader(test, batch_size=4, collate_fn=collate):
                    ids, probs, masks, xs, _ = prob_for(model, batch, device)
                    for case, proba, mask, x in zip(ids, probs, masks, xs, strict=True):
                        data = read_observation(args.cache, case)
                        outputs[case] = decode(proba, mask, x, data, meta["threshold"], meta["prior_gap_mm"])
                        outputs[case]["input_sha256"] = digest(args.cache / "actor" / f"{case}.npz")
                        np.savez_compressed(run_dir / f"{case}_inference.npz", probabilities=proba[:, :len(x)],
                                            valid=mask[:len(x)], world_x_mm=x)
            json_out(actor_path, dict(fold=fold, checkpoint_sha256=digest(checkpoint), outputs=outputs))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=("prepare", "train", "infer"))
    for name in ("cache", "folds", "reference", "output"):
        p.add_argument(f"--{name}", type=Path, required=True)
    p.add_argument("--mode", choices=tuple(MODES), default="transition")
    p.add_argument("--device", default="cuda")
    p.add_argument("--epochs", type=int, default=80)
    p.add_argument("--patience", type=int, default=12)
    p.add_argument("--seed", type=int, default=40093)
    p.add_argument("--only-fold", type=int)
    run(p.parse_args())


if __name__ == "__main__":
    main()
