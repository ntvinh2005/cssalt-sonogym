"""Train and cross-validate three physically registered candidate verifiers."""
import argparse
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path
from time import monotonic

import numpy as np
from scipy.spatial import cKDTree
import torch
from torch import nn

METHODS = ("scalar", "image", "fusion")
THRESHOLDS = np.r_[np.linspace(0, 1, 51), 1.001]
MODELS = ("A", "HISTORICAL")


class Verifier(nn.Module):
    def __init__(self, mode):
        super().__init__()
        self.mode = mode
        if mode != "image":
            self.scalars = nn.Sequential(nn.Linear(9, 24), nn.SiLU(), nn.Linear(24, 16), nn.SiLU())
        if mode != "scalar":
            self.images = nn.Sequential(
                nn.Conv2d(2, 8, 5, stride=2, padding=2), nn.SiLU(),
                nn.Conv2d(8, 16, 3, stride=2, padding=1), nn.SiLU(),
                nn.AdaptiveAvgPool2d((2, 2)), nn.Flatten(), nn.Linear(64, 16), nn.SiLU())
        self.output = nn.Linear(32 if mode == "fusion" else 16, 1)

    def forward(self, scalar, image):
        if self.mode == "scalar":
            features = self.scalars(scalar)
        elif self.mode == "image":
            features = self.images(image)
        else:
            features = torch.cat((self.scalars(scalar), self.images(image)), dim=1)
        return self.output(features).flatten()


def dump(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False)+"\n")


def write_csv(path, rows):
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


class Data:
    def __init__(self, cache, device):
        self.manifest = json.loads((cache/"manifest.json").read_text())
        self.scans = self.manifest["scans"]
        self.device = device
        frames, coords, feat, labels = [], [], [], []
        self.scoring = []
        next_frame, next_candidate = 0, 0
        for meta in self.scans:
            path = cache/meta["scan"]
            with np.load(path/"observations.npz") as arc:
                source = {key: arc[key] for key in arc.files}
            frames.append(source.pop("images"))
            arms = {}
            for arm in MODELS:
                with np.load(path/f"{arm}.npz") as arc:
                    record = {key: arc[key] for key in arc.files}
                count = len(record["label"])
                record["global"] = slice(next_candidate, next_candidate+count)
                next_candidate += count
                coords.append(np.column_stack((record["frame"]+next_frame,
                                                record["row"], record["col"])))
                feat.append(record["features"])
                labels.append(record["label"])
                arms[arm] = record
            self.scoring.append((source, arms))
            next_frame += meta["frames"]
        self.images = torch.from_numpy(np.concatenate(frames)).to(device)
        self.coordinates = torch.from_numpy(np.concatenate(coords).astype(np.int32)).to(device)
        self.features = torch.from_numpy(np.concatenate(feat)).to(device)
        self.labels = np.concatenate(labels)
        axis = torch.arange(-10, 11, device=device)
        self.offset = torch.stack((axis, 2*axis))

    def input(self, indices, mode):
        indices = torch.as_tensor(indices, device=self.device)
        if mode == "scalar":
            return self.features[indices], None
        frame, y, x = self.coordinates[indices].long().T
        row = y[:, None, None, None] + self.offset[None, :, :, None]
        col = x[:, None, None, None] + self.offset[None, :, None, :]
        good = (row >= 0) & (row < self.images.shape[1]) & (col >= 0) & (col < self.images.shape[2])
        local = self.images[frame[:, None, None, None], row.clamp(0, self.images.shape[1]-1),
                            col.clamp(0, self.images.shape[2]-1)]
        return self.features[indices] if mode == "fusion" else None, torch.where(good, local, 0).float()

    def qualified_groups(self, subjects):
        groups = defaultdict(list)
        for meta, (_, arms) in zip(self.scans, self.scoring, strict=True):
            if meta["subject"] in subjects:
                for arm, record in arms.items():
                    for label in (0, 1):
                        index = np.flatnonzero(record["label"] == label)
                        key = (meta["subject"], meta["modality"], arm, label)
                        groups[key].append(index + record["global"].start)
        output = {k: np.concatenate(v) for k, v in groups.items()}
        return {k: v for k, v in output.items() if len(v)}

    def indices(self, subjects):
        result = []
        for meta, (_, arms) in zip(self.scans, self.scoring, strict=True):
            if meta["subject"] in subjects:
                result.extend(np.arange(a["global"].start, a["global"].stop) for a in arms.values())
        return np.concatenate(result)


def sample(groups, total, rng):
    every, extra = divmod(total, len(groups))
    keys = list(groups)
    larger = set(rng.choice(len(groups), size=extra, replace=False))
    output = np.concatenate([rng.choice(groups[k], size=every+(i in larger), replace=True)
                             for i, k in enumerate(keys)])
    rng.shuffle(output)
    return output


def ranking(scores, labels):
    if len(np.unique(labels)) != 2:
        return dict(ap=None, auroc=None, brier=None, ece=None, samples=int(len(labels)))
    order = np.argsort(-scores, kind="stable")
    scores, labels = scores[order], labels[order]
    cutoff = np.r_[np.flatnonzero(scores[1:] != scores[:-1]), len(scores)-1]
    positives = labels.sum()
    true_pos = np.cumsum(labels)[cutoff]
    false_pos = cutoff+1-true_pos
    recall = true_pos/positives
    precision = true_pos/(cutoff+1)
    fpr = false_pos/(len(labels)-positives)
    ap = np.dot(np.diff(np.r_[0, recall]), precision)
    auc = np.trapz(np.r_[0, recall], np.r_[0, fpr])
    ece = 0
    for b in range(10):
        take = np.minimum((10*scores).astype(int), 9) == b
        if take.any():
            ece += abs(scores[take].mean()-labels[take].mean())*take.mean()
    return dict(ap=float(ap), auroc=float(auc), brier=float(np.mean((scores-labels)**2)),
                ece=float(ece), samples=int(len(labels)))


def infer(model, data, indices, batch_size):
    model.eval()
    with torch.inference_mode():
        return np.concatenate([model(*data.input(chunk, model.mode)).sigmoid().cpu().numpy()
                               for chunk in np.array_split(indices, max(1, int(np.ceil(len(indices)/batch_size))))])


def fit(args, data, fold, mode, order, output):
    generator = np.random.default_rng(args.seed + order)
    torch.manual_seed(args.seed + order)
    training = data.qualified_groups(fold["training"])
    validation = data.qualified_groups([fold["validation"]])
    val = sample(validation, args.validation_samples, generator)
    model = Verifier(mode).to(args.device)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    curve, best_ap, stale, updates, selected_epoch, elapsed = [], -1., 0, 0, None, monotonic()
    # The diagnostic initializes independently of the main fit and touches
    # only a tiny repeated, balanced subset of the outer training subjects.
    initial = {key: value.detach().clone() for key, value in model.state_dict().items()}
    mini = sample(training, 64, generator)
    mini_input = data.input(mini, mode)
    mini_target = torch.from_numpy(data.labels[mini].astype(np.float32)).to(args.device)
    mini_optimizer = torch.optim.AdamW(model.parameters(), lr=.003)
    sanity = []
    for _ in range(25):
        mini_optimizer.zero_grad(set_to_none=True)
        sanity_loss = nn.functional.binary_cross_entropy_with_logits(model(*mini_input), mini_target)
        sanity_loss.backward()
        mini_optimizer.step()
        sanity.append(float(sanity_loss.detach().cpu()))
    if not np.isfinite(sanity).all() or sanity[-1] >= sanity[0]:
        raise ValueError(f"Mini overfit diagnostic did not decrease for {mode}: {sanity[0]} to {sanity[-1]}")
    model.load_state_dict(initial)
    dump(output/"overfit_smoke.json", {"samples": len(mini), "optimizer_steps": len(sanity),
                                     "initial_BCE": sanity[0], "final_BCE": sanity[-1]})
    for epoch in range(1, args.epochs+1):
        model.train()
        index = sample(training, args.samples, generator)
        loss_total = torch.zeros((), device=args.device)
        for raw in np.array_split(index, int(np.ceil(len(index)/args.batch_size))):
            opt.zero_grad(set_to_none=True)
            prediction = model(*data.input(raw, mode))
            truth = torch.from_numpy(data.labels[raw].astype(np.float32)).to(args.device)
            loss = nn.functional.binary_cross_entropy_with_logits(prediction, truth)
            loss.backward()
            if updates == 0 and any(p.grad is None or not torch.isfinite(p.grad).all()
                                    or not torch.count_nonzero(p.grad)
                                    for p in model.parameters() if p.requires_grad):
                raise ValueError("Failed initial trainable gradient integrity")
            opt.step()
            loss_total += loss.detach()*len(raw)
            updates += 1
        value = float(loss_total.cpu())/len(index)
        if not np.isfinite(value):
            raise ValueError("Nonfinite training loss")
        val_ap = ranking(infer(model, data, val, args.batch_size*4), data.labels[val])["ap"]
        curve.append(dict(epoch=epoch, learning_rate=opt.param_groups[0]["lr"], update_count=updates,
                          train_BCE=value, validation_AP=val_ap, training_sample_count=len(index),
                          validation_sample_count=len(val)))
        if val_ap > best_ap + 1e-5:
            best_ap, stale, selected_epoch = val_ap, 0, epoch
            torch.save(model.state_dict(), output/"checkpoint.pt")
        else:
            stale += 1
            if stale >= args.patience:
                break
    write_csv(output/"curve.csv", curve)
    model.load_state_dict(torch.load(output/"checkpoint.pt", map_location=args.device, weights_only=True))
    duration = monotonic() - elapsed
    dump(output/"fit_receipt.json", dict(
        mode=mode, fold=fold, seed=args.seed+order, parameters=sum(p.numel() for p in model.parameters()),
        validation_qualified_unique=sum(len(v) for v in validation.values()),
        training_qualified_unique=sum(len(v) for v in training.values()),
        selected_epoch=selected_epoch, elapsed_seconds=duration, updates=updates, adamw_lr=3e-4,
        adamw_weight_decay=1e-4, selected_validation_ap=best_ap,
        checkpoint_sha256=hashlib.sha256((output/"checkpoint.pt").read_bytes()).hexdigest()))
    print("fit", order, mode, selected_epoch, len(curve), f"{best_ap:.4f}", f"{duration:.1f}s", flush=True)
    return model


def choose(candidate, scores):
    """Keep one candidate per frame/column, with deterministic first-rank ties."""
    key = candidate["frame"]*150 + candidate["col"]
    ordering = np.lexsort((-scores, key))
    _, first = np.unique(key[ordering], return_index=True)
    return ordering[first]


def add_scores(totals, prediction_score, pred_hits, ref_score, area):
    pred = np.searchsorted(np.sort(prediction_score), THRESHOLDS, side="left")
    hit = np.searchsorted(np.sort(prediction_score[pred_hits]), THRESHOLDS, side="left")
    ref = np.searchsorted(np.sort(ref_score), THRESHOLDS, side="left")
    totals += np.column_stack((len(prediction_score)-pred, pred_hits.sum()-hit,
                               len(ref_score)-ref, np.full(len(pred), len(ref_score)),
                               np.full(len(pred), area), np.ones(len(pred))))


def scan_curves(source, candidate, scores_by_method):
    """Compute exact bidirectional physical trace agreement at all thresholds."""
    result = {mode: np.zeros((len(THRESHOLDS), 6)) for mode in scores_by_method}
    origin, scale = source["origin"], float(source["scale"])
    xyz = np.column_stack((candidate["row"], candidate["col"]))*scale + origin
    for frame, (a, b) in enumerate(zip(source["offsets"][:-1], source["offsets"][1:], strict=True)):
        if a == b:
            continue
        start, stop = candidate["bounds"][frame:frame+2]
        reference = source["reference"][a:b]
        nearby = cKDTree(reference).sparse_distance_matrix(cKDTree(xyz[start:stop]), 1, output_type="ndarray")
        matches = np.zeros(stop-start, bool)
        matches[nearby["j"]] = True
        for mode, scores in scores_by_method.items():
            if mode == "operational":
                visible = np.where(candidate["rank"][start:stop] == 0, 1., -np.inf)
            else:
                local = {k: candidate[k][start:stop] for k in ("frame", "col")}
                raw = scores[start:stop]
                visible = np.full(len(raw), -np.inf)
                chosen = choose(local, raw)
                visible[chosen] = raw[chosen]
            ref_scores = np.full(len(reference), -np.inf)
            np.maximum.at(ref_scores, nearby["i"], visible[nearby["j"]])
            add_scores(result[mode], visible, matches, ref_scores, float(source["area"]))
    return result


def metric(counts):
    n, hits, recovered, refs, area, frames = counts.T
    precision = np.divide(hits, np.maximum(n, 1))
    recall = np.divide(recovered, np.maximum(refs, 1))
    f1 = np.divide(2*precision*recall, np.maximum(precision+recall, 1e-15))
    density = (n-hits)*100/np.maximum(area, 1)
    return np.column_stack((precision, recall, f1, density, n, refs, (n-hits)/np.maximum(frames, 1)))


def decode_validation_index(metrics):
    # Highest threshold on ties, uniformly across approaches.
    scores = metrics[:, 2]
    return len(scores)-1-int(np.argmax(scores[::-1]))


def protocol_group(record):
    if record["modality"] == "handheld":
        return "handheld"
    group = record["protocol"]
    return "robot_perpendicular" if group.casefold() == "perpendicular" else "robot_other"


def evaluate_fold(args, data, fold, order, output):
    val_indices = data.indices([fold["validation"]])
    test_indices = data.indices([fold["test"]])
    all_indices = np.sort(np.r_[val_indices, test_indices])
    scores = {"confidence": np.empty(len(data.labels), np.float32)}
    scores["confidence"][all_indices] = data.features[all_indices, 1].detach().cpu().numpy()
    for mode in METHODS:
        directory = output/mode
        directory.mkdir(exist_ok=True)
        model = fit(args, data, fold, mode, order, directory)
        scores[mode] = np.empty(len(data.labels), np.float32)
        scores[mode][all_indices] = infer(model, data, all_indices, args.batch_size*8)
        del model
    candidate_rows = []
    depth_bands = ((0, 100, "all"), (0, 10, "0–10"), (10, 20, "10–20"),
                   (20, 40, "20–40"), (40, 100, "40+"))
    for meta, (_, arms) in zip(data.scans, data.scoring, strict=True):
        if meta["subject"] == fold["test"]:
            for arm, entry in arms.items():
                labels = entry["label"]
                depth = entry["features"][:, 4]*100
                for lo, hi, band in depth_bands:
                    keep = (labels >= 0) & (depth >= lo) & (depth < hi)
                    for mode in scores:
                        values = scores[mode][entry["global"]][keep]
                        candidate_rows.append(dict(subject=meta["subject"], scan=meta["scan"],
                                                   protocol=protocol_group(meta), depth_mm=band,
                                                   arm=arm, mode=mode, **ranking(values, labels[keep])))
    write_csv(output/"candidate_metrics_private.csv", candidate_rows)

    evaluation = defaultdict(lambda: np.zeros((len(THRESHOLDS), 6)))
    for meta, (source, arms) in zip(data.scans, data.scoring, strict=True):
        if meta["subject"] in (fold["test"], fold["validation"]):
            candidate = arms["A"]
            by_mode = {k: v[candidate["global"]] for k, v in scores.items()}
            by_mode["operational"] = None
            counts = scan_curves(source, candidate, by_mode)
            if meta["subject"] == fold["test"]:
                prediction_directory = output/"predictions_private"
                prediction_directory.mkdir(exist_ok=True)
                np.savez_compressed(prediction_directory/(meta["scan"]+".npz"),
                                    row=candidate["row"], col=candidate["col"], frame=candidate["frame"],
                                    rank=candidate["rank"],
                                    **{key: value for key, value in by_mode.items() if value is not None})
            for mode, values in counts.items():
                evaluation[meta["subject"], "all", mode] += values
                evaluation[meta["subject"], protocol_group(meta), mode] += values
    result, curves = [], []
    metric_names = ("precision", "recall", "f1", "unmatched_per_cm2", "predicted_points", "reference_points", "unmatched_per_frame")
    for subject, protocol, mode in evaluation:
        if subject != fold["test"]:
            continue
        val = metric(evaluation[fold["validation"], "all", mode])
        scores_at = metric(evaluation[subject, protocol, mode])
        if mode == "operational":
            i = np.searchsorted(THRESHOLDS, .45, side="left")
        else:
            i = decode_validation_index(val)
        base = metric(evaluation[subject, protocol, "operational"])[0]
        p = scores_at[scores_at[:, 1] >= base[1], 0]
        r = scores_at[scores_at[:, 0] >= base[0], 1]
        result.append(dict(protocol=protocol, subject=subject, mode=mode, threshold=float(THRESHOLDS[i]),
                           **dict(zip(metric_names, map(float, scores_at[i]), strict=True)),
                           curve_precision_at_operating_recall=float(p.max()) if len(p) else None,
                           curve_recall_at_operating_precision=float(r.max()) if len(r) else None))
        for threshold, row in zip(THRESHOLDS, scores_at, strict=True):
            curves.append(dict(protocol=protocol, subject=subject, mode=mode, threshold=float(threshold),
                               **dict(zip(metric_names, map(float, row), strict=True))))
    write_csv(output/"surface_metrics_private.csv", result)
    write_csv(output/"surface_curves_private.csv", curves)
    return result


def summary(rows, output, seed):
    by_group = defaultdict(dict)
    for row in rows:
        by_group[row["protocol"], row["mode"]][row["subject"]] = row
    table = []
    rng = np.random.default_rng(seed)
    for (protocol, mode), subjects in sorted(by_group.items()):
        order = sorted(subjects)
        base = by_group[protocol, "operational"]
        deltas = np.array([subjects[s]["f1"]-base[s]["f1"] for s in order])
        intervals = np.quantile(rng.choice(deltas, size=(10_000, len(order)), replace=True).mean(axis=1),
                               [.025, .975])
        table.append(dict(protocol=protocol, mode=mode, subjects=len(order),
                          **{key: float(np.mean([subjects[s][key] for s in order]))
                             for key in ("precision", "recall", "f1", "unmatched_per_cm2", "unmatched_per_frame")},
                          delta_f1=float(deltas.mean()), ci95_low=float(intervals[0]),
                          ci95_high=float(intervals[1]),
                          leave_one_out_min=float(np.min((deltas.sum()-deltas)/(len(order)-1))) if len(order)>1 else None,
                          leave_one_out_max=float(np.max((deltas.sum()-deltas)/(len(order)-1))) if len(order)>1 else None))
    write_csv(output/"aggregate.csv", table)


def run(args):
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    data = Data(args.cache, args.device)
    config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items() if k != "folds"}
    location = output/"configuration.json"
    if location.exists() and json.loads(location.read_text()) != config:
        raise ValueError("Verifier resume configuration changed; use a separate run label")
    dump(location, config)
    folds = data.manifest["folds"]
    held = {}
    for path in sorted(output.glob("fold_*/surface_metrics_private.csv")):
        order = int(path.parent.name.split("_")[-1])
        with path.open(newline="") as file:
            held[order] = [
                {key: (item if key in ("protocol", "subject", "mode") else float(item) if item else None)
                 for key, item in row.items()} for row in csv.DictReader(file)]
    for i in args.folds if args.folds is not None else range(len(folds)):
        if i in held:
            print("preserving evaluated fold", i, flush=True)
            continue
        fold_output = output/f"fold_{i:02d}"
        fold_output.mkdir(exist_ok=True)
        held[i] = evaluate_fold(args, data, folds[i], i, fold_output)
        rows = [row for order in sorted(held) for row in held[order]]
        write_csv(output/"subject_metrics_private.csv", rows)
        summary(rows, output, args.seed)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--samples", type=int, default=8192)
    parser.add_argument("--validation-samples", type=int, default=4096)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--seed", type=int, default=4027)
    parser.add_argument("--folds", type=int, nargs="+")
    run(parser.parse_args())
