"""Nested subject-separated adaptation of the frozen Model A architecture."""

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
from time import monotonic

import numpy as np
from scipy.spatial import cKDTree
import torch
import torch.nn.functional as F

from data import common_args, digest, evaluator_for
from depth_candidates import acc, distances, fresh_totals, point_array, summarize, true_peaks, write_csv, write_json
from score import checkpoint as resolve_checkpoint
from workflows.multi_anatomy.stage1_landmark_v6_data import sealed
from workflows.multi_anatomy.stage1_learned_surface import decode
from workflows.multi_anatomy.stage1_model_a_v2 import WideSurfaceUNet
from within_image import predictions


THRESHOLDS = (.03, .06, .1, .2, .3, .45, .6, .75, .9)
OPERATIONAL = .45
SEED = 40025
METHODS = {
    "scratch": dict(epochs=50, patience=8, encoder_lr=.001, head_lr=.001),
    "finetune": dict(epochs=30, patience=6, encoder_lr=.00003, head_lr=.0003),
    "gradual": dict(epochs=30, patience=6, encoder_lr=.00003, head_lr=.0003, warmup=3),
    "replay025": dict(epochs=30, patience=6, encoder_lr=.00003, head_lr=.0003, simulation=.25),
    "replay100": dict(epochs=30, patience=6, encoder_lr=.00003, head_lr=.0003, simulation=1.0),
    "dense": dict(epochs=40, patience=8, encoder_lr=.0003, head_lr=.0003, dense=True),
}


class Scan:
    def __init__(self, location, entry, raster):
        self.entry, self.raster = entry, raster
        case = location / entry["scan"]
        self.images = np.load(case / "images.npy", mmap_mode="r")
        self.positives = np.load(case / "positive.npy", mmap_mode="r")
        with np.load(case / "reference.npz") as z:
            self.ref = z["points"]
            self.offsets = z["offsets"]
            self.frames = z["frames"]
        self.indices = np.flatnonzero(np.diff(self.offsets) > 0)
        self.train_indices = np.flatnonzero(self.positives.any(axis=(1, 2)))
        if len(self.images) != entry["frames"] or len(self.indices) != entry["counts"]["positive_frames"]:
            raise ValueError("scan cache disagrees with manifest")
        self.trees = {}

    def example(self, i):
        positive = np.unpackbits(self.positives[i], axis=0, count=200).astype(bool)
        return self.images[i], positive, self.raster.valid

    def reference(self, i):
        return self.ref[self.offsets[i]:self.offsets[i + 1]]

    def tree(self, i):
        if i not in self.trees:
            self.trees[i] = cKDTree(self.reference(i))
        return self.trees[i]


def batch(rng, people, scans_by_person, count, device):
    images, labels, masks = [], [], []
    # Subject uniform, then modality uniform within subject, then sweep and frame uniform.
    for person in rng.choice(people, count, replace=True):
        scans = scans_by_person[person]
        group = scans[rng.choice(sorted(scans))]
        scan = group[rng.integers(len(group))]
        frame = int(rng.choice(scan.train_indices))
        image, label, mask = scan.example(frame)
        images.append(image)
        labels.append(label)
        masks.append(mask)
    return (torch.as_tensor(np.stack(images), device=device, dtype=torch.float32)[:, None],
            torch.as_tensor(np.stack(labels), device=device),
            torch.as_tensor(np.stack(masks), device=device))


def observed_loss(logits, positive, valid, dense=False):
    depth = logits[:, :-1].float()
    if dense:
        # Marked trace against a two-mm local band in the same ray. The rest is unknown.
        support = (F.max_pool2d(positive[:, None].float(), (9, 1), 1, (4, 0))[:, 0] > 0) & valid
        weights = torch.where(positive, 1., .5) * support
        target = positive.float()
        bce = (F.binary_cross_entropy_with_logits(depth, target, reduction="none") * weights).sum()
        p = depth.sigmoid() * support
        dice = 1 - (2 * (p * target).sum() + 1) / (p.sum() + target.sum() + 1)
        return bce / weights.sum().clamp_min(1) + dice
    qualified = positive.any(dim=1)
    all_mass = torch.logsumexp(torch.cat((depth.masked_fill(~valid, -1e4), logits[:, -1:].float()), dim=1), dim=1)
    marked_mass = torch.logsumexp(depth.masked_fill(~positive, -1e4), dim=1)
    return ((all_mass - marked_mass) * qualified).sum() / qualified.sum().clamp_min(1)


def replay_sampler(args, rng):
    v4 = args.v4 / "artifacts/model-a-v4"
    cohort = sealed(v4 / "cohort.json")
    cases = sorted(cohort["fit_28"])
    banks = []
    for case in cases:
        path = v4 / "banks/fit" / case
        if not path.exists():
            path = v4 / "banks/fit56" / case
        images = np.load(path / "original.npy", mmap_mode="r")
        labels = np.load(path / "targets_original.npy", mmap_mode="r")
        banks.append((images, labels))

    def draw(count, device):
        x, y = [], []
        for k in rng.integers(len(cases), size=count):
            images, labels = banks[k]
            i = rng.integers(len(images))
            x.append(np.asarray(images[i]).reshape(1, 200, 150))
            y.append(labels[i])
        return (torch.as_tensor(np.stack(x), device=device, dtype=torch.float32),
                torch.as_tensor(np.stack(y), device=device, dtype=torch.long))
    return draw


def infer(model, scan, indices, device, dense, frozen=False, probability=False):
    model.eval()
    valid = torch.as_tensor(scan.raster.valid, device=device)
    rows, masses, nones, distributions = [], [], [], []
    for group in np.array_split(indices, max(1, math.ceil(len(indices) / 32))):
        x = torch.as_tensor(np.asarray(scan.images[group]), device=device, dtype=torch.float32)[:, None]
        with torch.inference_mode():
            output = model(x)
            if dense:
                p = output[:, :-1].sigmoid().masked_fill(~valid, -1)
                confidence, row = p.max(dim=1)
                none = torch.zeros_like(confidence)
            else:
                if not frozen:
                    output[:, :-1] = output[:, :-1].masked_fill(~valid, -1e4)
                p = output.softmax(dim=1)
                row, confidence, none = decode(p, 2)
            if probability:
                distributions.append(p.to(torch.float16).cpu().numpy())
        rows.append(row.to(torch.int16).cpu().numpy())
        masses.append(confidence.cpu().numpy())
        nones.append(none.cpu().numpy())
    arrays = tuple(np.concatenate(stream) for stream in (rows, masses, nones))
    return arrays + (np.concatenate(distributions) if probability else None,)


def merge(items):
    total = fresh_totals()
    for i in items:
        for k, value in i.items():
            total[k] += value
    return total


def measure(scan, indices, rows, confidence, none, thresholds, continuity=False):
    result = {threshold: fresh_totals() for threshold in thresholds}
    valid = scan.raster.valid
    area = float(valid.sum() * scan.raster.scale**2)
    for pos, index in enumerate(indices):
        raw_row = rows[pos]
        qualified = raw_row >= 0
        qualified &= valid[np.maximum(raw_row, 0), np.arange(len(raw_row))]
        if not continuity:
            qualified &= confidence[pos] > none[pos]
        keep_geometry = np.where(qualified, raw_row, -1)
        ref = scan.reference(index)
        ref_tree = scan.tree(index)
        for threshold in thresholds:
            take = qualified & (confidence[pos] >= threshold)
            if not take.any():
                a, b, points = np.empty(0), np.full(len(ref), np.inf), np.empty((0, 2))
            else:
                points = point_array(scan.raster, np.where(take, keep_geometry, -1)[None])
                a, b = distances(points, ref, ref_tree)
            acc(result[threshold], a, b, points, area)
    return result


def validate(model, scans, device, dense, stride, limits=THRESHOLDS):
    measured = []
    for scan in scans:
        indices = scan.indices[::stride]
        row, confidence, none, _ = infer(model, scan, indices, device, dense)
        measured.append(measure(scan, indices, row, confidence, none, limits))
    # Macro across each modality represented by the single inner subject.
    result = {}
    for threshold in limits:
        modalities = defaultdict(list)
        for scan, sums in zip(scans, measured, strict=True):
            modalities[scan.entry["modality"]].append(sums[threshold])
        result[threshold] = float(np.mean([summarize(merge(items))["f1_1mm"] for items in modalities.values()]))
    best = max(result, key=lambda t: (result[t], -abs(t - OPERATIONAL), t))
    return best, result


def load_model(path, device):
    model = WideSurfaceUNet().to(device)
    if path:
        model.load_state_dict(torch.load(path, map_location=device, weights_only=True))
    return model


def make_curves(path, history):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    fig, ax = plt.subplots(1, 2, figsize=(8, 3))
    x = [r["epoch"] for r in history]
    ax[0].plot(x, [r["loss"] for r in history])
    ax[0].set(xlabel="Epoch", ylabel="Training objective")
    ax[1].plot(x, [r["validation_f1"] for r in history])
    ax[1].set(xlabel="Epoch", ylabel="Inner validation F1 at 1 mm")
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def train(args, fold, scans, scans_by_person, init, device):
    spec = METHODS[args.method]
    named_method = args.method
    if args.training_subject_limit is not None:
        named_method = f"{args.method}_n{args.training_subject_limit}_r{args.subset_repeat}"
    method_dir = args.output / "fits" / named_method / f"fold_{fold['fold']:02d}"
    method_dir.mkdir(parents=True, exist_ok=True)
    if (method_dir / "complete.json").exists():
        print(f"Fold {fold['fold']} already sealed", flush=True)
        return
    train_people = fold["train"]
    validation = [s for s in scans if s.entry["subject"] == fold["validation"]]
    test = [s for s in scans if s.entry["subject"] == fold["test"]]
    seed = SEED + 100 * fold["fold"]
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    if args.training_subject_limit is not None:
        selector = np.random.default_rng(seed + 1000 + args.subset_repeat)
        order = selector.permutation(train_people).tolist()
        first = next((s for s in order if len(scans_by_person[s]) == 2), order[0])
        train_people = ([first] + [s for s in order if s != first])[:args.training_subject_limit]
    model = load_model(init, device)
    dense = spec.get("dense", False)
    if dense:
        model.none.requires_grad_(False)
    groups = [
        {"params": list(model.encoder0.parameters()) + list(model.encoder1.parameters()) + list(model.middle.parameters()),
         "lr": spec["encoder_lr"]},
        {"params": list(model.decoder0.parameters()) + list(model.decoder1.parameters()) +
         list(model.depth.parameters()) + list(model.none.parameters()), "lr": spec["head_lr"]},
    ]
    optimizer = torch.optim.AdamW(groups, weight_decay=.0001)
    planned_epochs = min(args.max_epochs or spec["epochs"], spec["epochs"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, planned_epochs)
    replay = replay_sampler(args, np.random.default_rng(seed + 1)) if "simulation" in spec else None
    expected_real_exposure = None
    max_epochs = planned_epochs
    if replay:
        baseline = args.output / "fits/finetune" / f"fold_{fold['fold']:02d}/complete.json"
        prior_fit = json.loads(baseline.read_text())
        expected_real_exposure = prior_fit["real_exposures"]
        max_epochs, remainder = divmod(expected_real_exposure, args.exposure)
        if remainder or max_epochs > planned_epochs or prior_fit["seed"] != seed:
            raise ValueError("Replay must match realized A3 per-fold training-side real exposures")
    best, best_epoch, history, updates, real_seen, sim_seen = -1., -1, [], 0, 0, 0
    half = args.device == "cuda"
    start = monotonic()
    for epoch in range(1, max_epochs + 1):
        model.train()
        warm = spec.get("warmup", 0)
        model.encoder0.requires_grad_(epoch > 2 * warm)
        model.encoder1.requires_grad_(epoch > warm)
        loss_sum, grad_sum = 0., 0.
        for _ in range(args.exposure // args.batch_size):
            x, target, valid = batch(rng, train_people, scans_by_person, args.batch_size, device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=half):
                if replay:
                    sim_x, sim_y = replay(len(x), device)
                    logits, sim_logits = model(torch.cat((x, sim_x))).chunk(2)
                    lsim = F.cross_entropy(sim_logits.float(), sim_y, ignore_index=-100)
                else:
                    logits = model(x)
                loss = observed_loss(logits, target, valid, dense=dense)
                if replay:
                    loss = loss + spec["simulation"] * lsim
            if not torch.isfinite(loss):
                raise FloatingPointError("nonfinite adaptation loss")
            loss.backward()
            if updates == 0:
                missing = [name for name, value in model.named_parameters() if value.requires_grad and value.grad is None]
                if missing:
                    raise RuntimeError(f"Trainable parameters disconnected: {missing}")
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 10, error_if_nonfinite=True)
            optimizer.step()
            updates += 1
            loss_sum += float(loss.detach())
            grad_sum += float(norm.detach())
            real_seen += len(x)
            if replay:
                sim_seen += len(x)
        rate0, rate1 = scheduler.get_last_lr()
        scheduler.step()
        threshold, scores = validate(model, validation, device, dense, args.validation_stride)
        score = scores[threshold]
        history.append({"epoch": epoch, "loss": loss_sum / (args.exposure // args.batch_size),
                        "mean_preclip_gradient": grad_sum / (args.exposure // args.batch_size),
                        "encoder_lr": rate0, "head_lr": rate1, "validation_f1": score,
                        "validation_threshold": threshold, "updates_cumulative": updates,
                        "real_exposures": real_seen, "simulation_exposures": sim_seen})
        write_csv(method_dir / "history.csv", history)
        if score > best + 1e-6:
            best, best_epoch = score, epoch
            torch.save(model.state_dict(), method_dir / "best.pt")
        print(f"{args.method} fold={fold['fold']} epoch={epoch} val={score:.4f} best={best:.4f} updates={updates}", flush=True)
        if not replay and epoch - best_epoch >= spec["patience"]:
            break
    if replay and real_seen != expected_real_exposure:
        raise ValueError("Replay real exposure does not match the trained A3 execution")
    model = load_model(method_dir / "best.pt", device)
    threshold, scores = validate(model, validation, device, dense, 1)
    records = []
    predictions_start = monotonic()
    for scan in test:
        row, conf, none, probs = infer(model, scan, scan.indices, device, dense,
                                      probability=args.save_distribution)
        output = {"frame": scan.frames[scan.indices], "row": row, "confidence": conf, "none": none,
                  "threshold": threshold}
        if probs is not None:
            output["probability"] = probs
            if not dense:
                output["ranked_peaks"] = true_peaks(probs, scan.raster.valid, scan.raster.scale)
        np.savez_compressed(method_dir / f"{scan.entry['scan']}.predictions.npz", **output)
        # Test curves describe the fixed selected checkpoint. They are never read by fitting.
        metrics = measure(scan, scan.indices, row, conf, none, THRESHOLDS)
        for t, sums in metrics.items():
            records.append({"method": named_method, "fold": fold["fold"], "subject": fold["test"],
                            "scan": scan.entry["scan"], "protocol": scan.entry["protocol"], "threshold": t,
                            "operating": t == threshold, "frozen_operating": t == OPERATIONAL, **summarize(sums)})
    write_csv(method_dir / "per_scan_private.csv", records)
    make_curves(method_dir / "training_private.png", history)
    write_json(method_dir / "complete.json",
               {"method": named_method, "fold": fold, "selected_epoch": best_epoch,
                "fit_train_subjects": train_people,
                "validation_f1": scores[threshold], "threshold": threshold, "inner_validation_stride": args.validation_stride,
                "optimizer_updates": updates, "real_exposures": real_seen, "simulation_exposures": sim_seen,
                "successful_updates": updates, "optimizer_attempts": updates, "amp_overflow_skips": 0,
                "matched_a3_real_exposures": expected_real_exposure,
                "training_and_validation_seconds": predictions_start - start, "test_seconds": monotonic() - predictions_start,
                "training_manifest_sha256": digest(args.output / "cache/manifest.json"),
                "checkpoint_sha256": digest(method_dir / "best.pt"), "initialization_sha256": digest(init) if init else None,
                "parameters": sum(p.numel() for p in model.parameters()), "spec": spec, "seed": seed,
                "training_frames": sum(len(s.train_indices) for s in scans if s.entry["subject"] in train_people),
                "inner_validation_frames": sum(len(s.indices) for s in validation),
                "test_frames": sum(len(s.indices) for s in test), "got_full_fold_evaluation": True,
                "account": "anest-dept", "job": args.job})


def controls(args, scans, folds, device):
    baseline = args.output / "controls"
    baseline.mkdir(exist_ok=True)
    result = []
    paths = {arm: resolve_checkpoint(args.root, args.prior, args.v4 / "artifacts/model-a-v4", arm)[0]
             for arm in ("HISTORICAL", "A")}
    models = {key: load_model(path, device) for key, path in paths.items()}
    for scan in scans:
        entry, idx = scan.entry, scan.indices
        fold = next(f["fold"] for f in folds if f["test"] == entry["subject"])
        for arm, model in models.items():
            label = "V4_A" if arm == "A" else "A2_historical"
            cache = args.v39 / "artifacts/stage1-v39/model_a/probabilities" / entry["scan"]
            saved = cache / f"{arm}.candidates.npz"
            if saved.exists():
                with np.load(saved) as data:
                    np.testing.assert_array_equal(data["frame"], scan.frames)
                    row, conf, none = (data[k][idx] for k in ("op_row", "op_confidence", "none"))
                probs = np.load(cache / f"{arm}.probability.npy", mmap_mode="r")[idx] if arm == "A" else None
            else:
                row, conf, none, probs = infer(model, scan, idx, device, False, frozen=True, probability=arm == "A")
            curves = measure(scan, idx, row, conf, none, THRESHOLDS)
            for threshold, totals in curves.items():
                result.append(dict(method=label, fold=fold, subject=entry["subject"], scan=entry["scan"],
                                   protocol=entry["protocol"], threshold=threshold, operating=threshold == OPERATIONAL,
                                   **summarize(totals)))
            if arm == "A":
                valid = scan.raster.valid[np.maximum(row, 0), np.arange(row.shape[1])]
                op = np.where(valid & (conf >= OPERATIONAL) & (conf > none), row, -1)
                continuity = []
                for start in range(0, len(idx), 16):
                    frag = slice(start, start + 16)
                    p = predictions(probs[frag], {"operational": op[frag], "op_confidence": conf[frag]},
                                    np.asarray(scan.images[idx[frag]], dtype=np.float32), scan.raster.valid,
                                    scan.raster.scale)
                    continuity.append(p["continuity"])
                decision = np.concatenate(continuity)
                total = measure(scan, idx, decision, np.ones_like(decision), np.zeros_like(decision),
                                [OPERATIONAL], continuity=True)[OPERATIONAL]
                result.append(dict(method="V39_continuity", fold=fold, subject=entry["subject"], scan=entry["scan"],
                                   protocol=entry["protocol"], threshold=OPERATIONAL, operating=True, **summarize(total)))
        print(f"Frozen controls evaluated on bundle {len({r['scan'] for r in result})}/{len(scans)}", flush=True)
    write_csv(baseline / "per_scan_private.csv", result)
    write_json(baseline / "checkpoint_hashes.json", {k: digest(p) for k, p in paths.items()})


def main():
    parser = common_args(argparse.ArgumentParser(description=__doc__))
    parser.add_argument("--method", choices=tuple(METHODS) + ("controls", "smoke"), required=True)
    parser.add_argument("--fold", type=int, action="append")
    parser.add_argument("--exposure", default=1024, type=int)
    parser.add_argument("--batch-size", default=16, type=int)
    parser.add_argument("--validation-stride", default=4, type=int)
    parser.add_argument("--max-epochs", type=int)
    parser.add_argument("--max-folds", type=int)
    parser.add_argument("--allocation-wall-seconds", type=float)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--job")
    parser.add_argument("--save-distribution", action="store_true")
    parser.add_argument("--training-subject-limit", type=int, choices=(1, 2, 4))
    parser.add_argument("--subset-repeat", type=int, default=0)
    args = parser.parse_args()
    if args.exposure % args.batch_size:
        raise ValueError("real exposure must be a multiple of batch size")
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    device = torch.device(args.device)
    if args.method == "smoke":
        torch.manual_seed(SEED)
        model = WideSurfaceUNet().to(device)
        x = torch.rand((2, 1, 200, 150), device=device)
        valid = torch.ones((2, 200, 150), device=device, dtype=torch.bool)
        target = torch.zeros_like(valid)
        target[:, 37, 48:80] = True
        target[:, 53, 61:70] = True
        values = []
        optimizer = torch.optim.AdamW(model.parameters(), lr=.003)
        for _ in range(16):
            optimizer.zero_grad(set_to_none=True)
            loss = observed_loss(model(x), target, valid)
            loss.backward()
            assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
            optimizer.step()
            values.append(float(loss.detach()))
        assert values[-1] < values[0] * .9
        print("Smoke finite gradients and decreasing loss", values[0], values[-1], flush=True)
        return
    processed = args.output / "cache"
    manifest = json.loads((processed / "manifest.json").read_text())
    evaluator = evaluator_for(args)
    rasters = {typ: evaluator.Raster(typ) for typ in ("robotic", "handheld")}
    scans = [Scan(processed, row, rasters[row["modality"]]) for row in manifest["scans"]]
    split = manifest["folds"]
    if args.method == "controls":
        controls(args, scans, split, device)
        return
    scans_by_person = defaultdict(lambda: defaultdict(list))
    for scan in scans:
        scans_by_person[scan.entry["subject"]][scan.entry["modality"]].append(scan)
    init = None
    if args.method not in ("scratch", "dense"):
        init = resolve_checkpoint(args.root, args.prior, args.v4 / "artifacts/model-a-v4", "A")[0]
    eligible = [f for f in split if args.fold is None or f["fold"] in args.fold]
    allocation_start = monotonic()
    for count, fold in enumerate(eligible):
        if args.max_folds is not None and count >= args.max_folds:
            break
        if args.allocation_wall_seconds is not None and monotonic() - allocation_start > args.allocation_wall_seconds:
            break
        train(args, fold, scans, scans_by_person, init, device)


if __name__ == "__main__":
    main()
