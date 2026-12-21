"""Cross-fit a sub-grid correction to a measured Sacrum anchor."""

import argparse
from pathlib import Path

import numpy as np
import torch
from torch import nn

from experiments.multi_anatomy.stage1_v39.structure.archives import digest, index_for, score, sealed, verified_arrays
from .data import axis, read_observation
from .evaluate import associate, author_groups, old_position, optional_error, summarize
from .train import canonical_folds, csv_out, json_out


def observe(cache, path, case):
    data = read_observation(cache, case)
    base, card = verified_arrays(Path(path).with_suffix(".npz"))
    edge = old_position(card)
    if edge is None:
        return None
    x = axis(data)
    center = int(np.argmin(abs(x - edge)))
    indexes = np.arange(center - 36, center + 13)
    mask = (indexes >= 0) & (indexes < len(x))
    channels = []
    for name in ("coronal", "sagittal"):
        window = data[name][:, indexes.clip(0, len(x) - 1)]
        channels.extend((window.mean(-1), window.max(-1)))
    group = (base["levels"][0] == 5) & (base["part"] < 3)
    adjacent = float(np.median(data["xyz"][group, 0])) if group.any() else None
    return torch.as_tensor(np.concatenate(channels) * mask, dtype=torch.float32), edge, adjacent


class Residual(nn.Module):
    def __init__(self, count):
        super().__init__()
        self.net = nn.Sequential(nn.Conv1d(count, 24, 7, padding=3), nn.SiLU(),
            nn.Conv1d(24, 24, 7, padding=3), nn.SiLU(), nn.AdaptiveAvgPool1d(4), nn.Flatten(), nn.Linear(96, 2))

    def forward(self, x):
        value = self.net(x).tanh()
        return torch.stack((12 * value[:, 0], 34 + 26 * value[:, 1]), dim=1)


def samples(root, partition, observations):
    good = []
    for case in partition:
        if case not in observations:
            continue
        with np.load(root / f"{case}.npz", allow_pickle=False) as f:
            y = f["landmarks"][:2]
        if np.isfinite(y).all():
            good.append((observations[case][0], observations[case][1], y))
    x, old, y = zip(*good, strict=True)
    return torch.stack(x), np.asarray(old), np.asarray(y)


def fit(args, fold, data, k):
    seed = 40111 + k
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    train, old, target = samples(args.anchor_run / "supervision", fold["train"], data)
    validation, val_old, val = samples(args.anchor_run / "supervision", fold["validation"], data)
    train, validation = train.to(args.device), validation.to(args.device)
    labels = torch.as_tensor(np.column_stack((np.clip(target[:, 0]-old, -12., 12.), target[:, 0]-target[:, 1])),
                             dtype=torch.float32, device=args.device)
    model = Residual(train.shape[1]).to(args.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.0003, weight_decay=.0001)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, 65)
    histories, updates, best = [], 0, (np.inf, np.inf)
    for epoch in range(1, 66):
        model.train()
        costs, gradients = [], []
        for idx in np.array_split(rng.permutation(len(train)), int(np.ceil(len(train)/4))):
            optimizer.zero_grad(set_to_none=True)
            guess = model(train[idx])
            loss = nn.functional.smooth_l1_loss(guess, labels[idx], beta=3.)
            loss.backward()
            if updates == 0 and any(p.grad is None for p in model.parameters()):
                raise ValueError("Disconnected residual model gradient")
            gradients.append(float(nn.utils.clip_grad_norm_(model.parameters(), 8., error_if_nonfinite=True)))
            optimizer.step()
            costs.append(float(loss.detach()))
            updates += 1
        model.eval()
        with torch.no_grad():
            prediction = model(validation).cpu().numpy()
        full_error = float(np.abs(val_old + prediction[:, 0] - val[:, 0]).mean())
        penalty, weight = min(
            (float(np.abs(val_old + w * prediction[:, 0] - val[:, 0]).mean()), w)
            for w in (0., .25, .5, .75, 1.)
        )
        histories.append(dict(epoch=epoch, train_loss=float(np.mean(costs)), val_mae_mm=penalty,
                              unshrunk_mae_mm=full_error, weight=weight, gradient_max=max(gradients),
                              updates=updates, lr=float(optimizer.param_groups[0]["lr"])))
        if (penalty, full_error) < best:
            best = (penalty, full_error)
            selected, selected_weight = epoch, weight
            state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
        schedule.step()
        if epoch - selected >= 12:
            break
    parent = args.output / f"fold-{k}"
    parent.mkdir(parents=True, exist_ok=True)
    checkpoint = parent / "checkpoint.pt"
    if checkpoint.exists():
        raise FileExistsError(checkpoint)
    torch.save(state, checkpoint)
    sha = digest(checkpoint)
    csv_out(parent / "curves.csv", histories)
    json_out(parent / "fit.json", dict(split=fold, seed=seed, selected_epoch=selected, completed_epochs=epoch,
             updates=updates, checkpoint_sha256=sha, blend=selected_weight, qualified_train=len(train),
             qualified_validation=len(validation), optimizer="AdamW", lr=.0003, weight_decay=.0001,
             parameters=sum(p.numel() for p in model.parameters())))
    model.load_state_dict(state)
    predictions = {}
    with torch.no_grad():
        for case in fold["test"]:
            if case not in data:
                predictions[case] = dict(edge=None, adjacent=None, checkpoint_sha256=sha)
                continue
            sample, old_anchor, old_adjacent = data[case]
            correction, gap = map(float, model(sample[None].to(args.device))[0].cpu().numpy())
            edge = old_anchor + selected_weight * correction
            neighbor = edge-gap if selected_weight > 0. else old_adjacent
            predictions[case] = dict(edge=edge, adjacent=neighbor, weight=selected_weight, checkpoint_sha256=sha)
    print("RESIDUAL FIT", k, selected, updates, selected_weight, flush=True)
    return predictions


def evaluate(args, paths, events):
    if set(events) != set(paths):
        raise ValueError("Residual held predictions are incomplete")
    rows = []
    for case, event in sorted(events.items()):
        base, info = verified_arrays(Path(paths[case]).with_suffix(".npz"))
        reference, _ = verified_arrays(args.reference / f"{case}.npz", "reference_sha256")
        index = index_for(base["xyz_mm"], reference)
        np.testing.assert_array_equal(index, reference["E0_fixed_index"])
        lumbar = reference["part"] < 3
        with np.load(args.anchor_run / "supervision" / f"{case}.npz", allow_pickle=False) as z:
            edge, adjacent, _ = z["landmarks"]
        incumbent = base["levels"][0]
        seen, _, old = score(base, incumbent, index, reference)
        group, order = author_groups(base)
        proposed, _, status = associate(base["xyz_mm"], group, order, event)
        positions = base["xyz_mm"][group == 5, 0]
        old_next = float(np.median(positions)) if len(positions) else None
        maps = {"V34": (incumbent, old_position(info), old_next),
                "residual_edge_only": (incumbent, event["edge"], old_next),
                "residual_reassociate": (proposed if status.startswith("numbered") else incumbent,
                                         event["edge"], event["adjacent"])}
        native_part, native_owner = reference["E0_reference_part"], reference["E0_reference_level"]
        native = np.isin(native_part, (0, 1, 2)) & np.isin(native_owner, (1, 2, 3, 4, 5))
        for name, (level, x, next_) in maps.items():
            _, _, good = score(base, level, index, reference)
            rows.append(dict(anatomy=case, mode=name, joint=int((good & lumbar).sum()), den=int(lumbar.sum()),
                matched=int((seen & lumbar).sum()), full=int(good.sum()), gained=int((~old & good & lumbar).sum()),
                damaged=int((old & ~good & lumbar).sum()), abstention_bins=int((seen & lumbar & (level[index.clip(min=0)] <= 0)).sum()),
                native_level_correct=int((native & (level == native_owner)).sum()), native_level_den=int(native.sum()),
                anchor_target_qualified=bool(np.isfinite(edge)), anchor_error_mm=optional_error(x, edge),
                adjacent_target_qualified=bool(np.isfinite(adjacent)), adjacent_error_mm=optional_error(next_, adjacent),
                transition_target_qualified=False, transition_error_mm=None))
    csv_out(args.output / "per_anatomy.csv", rows)
    json_out(args.output / "summary.json", summarize(rows, "V34", "mode"))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("cache", "anchor-run", "shared", "reference", "output"):
        p.add_argument("--"+name, type=Path, required=True)
    p.add_argument("--device", default="cuda")
    args = p.parse_args()
    torch.set_num_threads(1)
    args.output.mkdir(parents=True, exist_ok=True)
    maps = sealed(args.shared / "sonogym-v34" / "repair" / "actor_seal.json")["maps"]
    inputs = {case: x for case, path in maps.items() if (x:=observe(args.cache, path, case)) is not None}
    events = {}
    for k, fold in enumerate(canonical_folds(args.cache / "folds.json")):
        events.update(fit(args, fold, inputs, k))
    json_out(args.output / "actor.json", events)
    evaluate(args, maps, events)


if __name__ == "__main__":
    main()
