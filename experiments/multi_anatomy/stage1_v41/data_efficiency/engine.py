"""Matched categorical adaptation and physical trace scoring on the sealed V40 bank."""

import argparse
from collections import defaultdict
import json
import runpy
from pathlib import Path
from time import monotonic

import numpy as np
import torch
import torch.nn.functional as F

from data import common_args, digest, evaluator_for
from score import checkpoint
from workflows.multi_anatomy.stage1_landmark_v6_data import sealed
from workflows.multi_anatomy.stage1_learned_surface import decode
from workflows.multi_anatomy.stage1_model_a_v2 import WideSurfaceUNet


SEED = 41017
ARCHIVE_HASH = "7a213f3ee6f16c05a551a7c98068168c8d25a3cfc61dbcb3392afb0deeafda8d"
ARMS = ("scratch", "pretrained", "replay100")
LADDER = (1, 2, 4, 7)
THRESHOLDS = (.03, .06, .1, .2, .3, .45, .6, .75, .9)


def write_json(path, values):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(values, sort_keys=True, indent=2) + "\n")
    temporary.replace(path)


def subset_split(fold, scan_rows):
    """Three distinct nested orders, balanced for modality access at one subject."""
    multimodal = {
        s for s in fold["train"]
        if len({r["modality"] for r in scan_rows if r["subject"] == s}) > 1
    }
    if len(multimodal) < 3:
        raise ValueError("The frozen design expects at least three multimodal fitting subjects")
    rng = np.random.default_rng(SEED + fold["fold"])
    first_subjects = rng.permutation(sorted(multimodal))[:3]
    seen_pairs, seen_quartets, orders = set(), set(), []
    for first in first_subjects:
        remaining = [s for s in fold["train"] if s != first]
        for _ in range(100):
            order = [str(first), *rng.permutation(remaining).tolist()]
            pair, quartet = frozenset(order[:2]), frozenset(order[:4])
            if pair not in seen_pairs and quartet not in seen_quartets:
                seen_pairs.add(pair)
                seen_quartets.add(quartet)
                orders.append(order)
                break
        else:
            raise ValueError("Unable to freeze distinct nested subsets")
    return orders


class TraceGeometry:
    """Exact 1-mm matching using each native reference pixel and neighboring model columns."""

    def __init__(self, raster, points, offsets, device):
        counts = np.diff(offsets)
        refs = np.asarray(points, np.float64)
        row_shift, col_shift = raster.offset * raster.spacing
        drow = (refs[:, 0] - row_shift) / raster.scale
        col = np.rint((refs[:, 1] - col_shift) / raster.scale).astype(np.int16)
        col = col[:, None] + np.arange(-2, 3, dtype=np.int16)
        dist_col = refs[:, 1, None] - (col * raster.scale + col_shift)
        span = np.sqrt(np.maximum(1 - dist_col**2, 0)) / raster.scale
        lower = np.ceil(drow[:, None] - span).astype(np.int16)
        upper = np.floor(drow[:, None] + span).astype(np.int16)
        invalid = (np.abs(dist_col) > 1) | (col < 0) | (col >= 150)
        lower[invalid], upper[invalid] = 32767, -1
        i_ref = np.repeat(np.arange(len(counts), dtype=np.int32), counts)
        ray = i_ref[:, None] * 150 + np.clip(col, 0, 149)
        self.ray = torch.as_tensor(ray, device=device, dtype=torch.long)
        self.lower = torch.as_tensor(lower, device=device)
        self.upper = torch.as_tensor(upper, device=device)
        self.ref_frames = len(counts)
        self.counts = counts
        self.valid = torch.as_tensor(raster.valid, device=device)
        self.thresholds = torch.tensor(THRESHOLDS, device=device)

    def evaluate(self, indices, depth, mass, none):
        cols = torch.arange(150, device=depth.device)
        accepted = self.valid[depth.long().clamp(min=0), cols] & (mass > none)
        inactive = torch.full((self.ref_frames, 150), -1., device=depth.device)
        inactive[indices] = torch.where(accepted, mass, -1.)
        depth_bank = torch.full_like(inactive, -1, dtype=torch.int16)
        depth_bank[indices] = depth.to(torch.int16)
        hit_depth = depth_bank.flatten()[self.ray]
        matches = (hit_depth >= self.lower) & (hit_depth <= self.upper)
        gathered = inactive.flatten()[self.ray]
        ref_mass = torch.where(matches, gathered, -1.).amax(dim=1)
        pred_hit = torch.zeros_like(inactive, dtype=torch.uint8).flatten()
        pred_hit.scatter_reduce_(0, self.ray.flatten(), matches.flatten().to(torch.uint8), reduce="amax")
        masses = inactive[indices].flatten()
        hits = pred_hit.reshape(-1, 150)[indices].flatten().bool()
        return torch.stack(
            [(masses[:, None] >= self.thresholds).sum(dim=0),
             ((masses[:, None] >= self.thresholds) & hits[:, None]).sum(dim=0),
             (ref_mass[:, None] >= self.thresholds).sum(dim=0),
             torch.full_like(self.thresholds, int(self.counts[indices].sum()), dtype=torch.int64)]
        ).T.cpu().numpy()


def read_scans(args, device):
    work = args.v40 / "artifacts/stage1-v40/model_a_adaptation/cache"
    manifest_path = work / "manifest.json"
    if digest(manifest_path) != ARCHIVE_HASH:
        raise ValueError("V40 dataset digest changed")
    manifest = json.loads(manifest_path.read_text())
    evaluator = evaluator_for(args)
    rasters = {m: evaluator.Raster(m) for m in ("robotic", "handheld")}
    scans = []
    for r in manifest["scans"]:
        scan = work / r["scan"]
        for name, expected in r["cache_sha256"].items():
            if digest(scan / name) != expected:
                raise ValueError("V40 data file digest changed")
        raster = rasters[r["modality"]]
        images = torch.as_tensor(np.load(scan / "images.npy"), device=device)
        positive = np.unpackbits(np.load(scan / "positive.npy"), axis=1, count=200).astype(bool)
        with np.load(scan / "reference.npz") as z:
            trace = TraceGeometry(raster, z["points"], z["offsets"], device)
            native_frames = z["frames"]
        indices = np.flatnonzero(trace.counts)
        scans.append({"entry": r, "images": images, "positive": torch.as_tensor(positive, device=device),
                      "indices": indices, "native_frames": native_frames, "train_indices": np.flatnonzero(positive.any(axis=(1, 2))), "trace": trace})
    return manifest, scans


def prepare_real(scans):
    return (
        torch.cat([s["images"] for s in scans]),
        torch.cat([s["positive"] for s in scans]),
        torch.stack([s["trace"].valid for s in scans]),
        np.concatenate([np.full(len(s["images"]), i, dtype=np.int16) for i, s in enumerate(scans)]),
        np.cumsum([0] + [len(s["images"]) for s in scans]),
    )


def real_sampling(scans, real, subjects, count, seed):
    _, _, _, _, at = real
    groups = defaultdict(lambda: defaultdict(list))
    for i, s in enumerate(scans):
        r = s["entry"]
        if r["subject"] in subjects:
            groups[r["subject"]][r["modality"]].append(i)
    if set(groups) != set(subjects):
        raise ValueError("fit subjects absent")
    locations, probabilities = [], []
    for per_mode in groups.values():
        for sweeps in per_mode.values():
            for i in sweeps:
                loc = scans[i]["train_indices"] + at[i]
                locations.extend(loc)
                probabilities.extend([1 / (len(subjects) * len(per_mode) * len(sweeps) * len(loc))] * len(loc))
    probability = np.asarray(probabilities)
    return np.random.default_rng(seed).choice(locations, size=count, p=probability / probability.sum())


def prepare_sim(args, device):
    root = args.v4 / "artifacts/model-a-v4"
    fit = sorted(sealed(root / "cohort.json")["fit_28"])
    images, labels = [], []
    for s in fit:
        path = root / "banks/fit" / s
        if not path.is_dir():
            path = root / "banks/fit56" / s
        images.append(torch.as_tensor(np.load(path / "original.npy"), device=device).reshape(-1, 1, 200, 150))
        labels.append(torch.as_tensor(np.load(path / "targets_original.npy"), device=device))
    return torch.cat(images).to(torch.float16), torch.cat(labels), np.cumsum([0] + [len(x) for x in images])


def sim_sampling(sim, count, seed):
    rng = np.random.default_rng(seed)
    endpoints = sim[2]
    groups = rng.integers(len(endpoints) - 1, size=count)
    return rng.integers(endpoints[groups], endpoints[groups + 1])


def categorical_loss(logits, positive, valid):

    if isinstance(logits, tuple):
        initial, final = logits
        return categorical_loss(final, positive, valid) + .5 * categorical_loss(initial, positive, valid)
    depth = logits[:, :-1].float()
    support = positive.any(dim=1)
    all_mass = torch.logsumexp(torch.cat((depth.masked_fill(~valid, -1e4), logits[:, -1:].float()), dim=1), dim=1)
    marked = torch.logsumexp(depth.masked_fill(~positive, -1e4), dim=1)
    return ((all_mass - marked) * support).sum() / support.sum().clamp_min(1)


def metric_counts(model, sweep, stride=1):
    model.eval()
    indices = sweep["indices"][::stride]
    decoded = []
    with torch.inference_mode():
        for group in np.array_split(indices, max(1, (len(indices) + 31) // 32)):
            logits = model(sweep["images"][group].float()[:, None])
            if isinstance(logits, tuple):
                logits = logits[-1]
            depth = logits[:, :-1].masked_fill(~sweep["trace"].valid, -1e4)
            decoded.append(decode(torch.cat((depth, logits[:, -1:]), dim=1).softmax(dim=1), 2))
        depth, mass, none = (torch.cat(values) for values in zip(*decoded, strict=True))
        return sweep["trace"].evaluate(indices, depth, mass, none)


def ratios(counts):
    pred, pred_hits, ref_hits, ref = np.asarray(counts, dtype=float).T
    precision = pred_hits / np.maximum(pred, 1)
    recall = ref_hits / np.maximum(ref, 1)
    return np.stack((precision, recall, 2 * precision * recall / np.maximum(precision + recall, 1e-12)), axis=-1)


def validation(model, sweeps, stride):
    totals = defaultdict(lambda: np.zeros((len(THRESHOLDS), 4), dtype=int))
    for s in sweeps:
        totals[s["entry"]["modality"]] += metric_counts(model, s, stride)
    mean_f1 = np.mean([ratios(v)[:, 2] for v in totals.values()], axis=0)
    selected = max(range(len(THRESHOLDS)), key=lambda i: (mean_f1[i], -abs(THRESHOLDS[i] - .45)))
    return selected, float(mean_f1[selected])


def make_optimizer(model, arm, schedule):
    kwargs = {"weight_decay": .0001, "fused": True}
    if schedule == "common":
        return torch.optim.AdamW(model.parameters(), lr=.0003, **kwargs)
    if arm == "scratch":
        return torch.optim.AdamW(model.parameters(), lr=.001, **kwargs)
    encoder = list(model.encoder0.parameters()) + list(model.encoder1.parameters()) + list(model.middle.parameters())
    skip = {id(p) for p in encoder}
    head = [p for p in model.parameters() if id(p) not in skip]
    return torch.optim.AdamW([{"params": encoder, "lr": .00003}, {"params": head, "lr": .0003}], **kwargs)


def fit(args, condition, data, init, device, factory=WideSurfaceUNet):
    fold, n_people, repeat, arm = [condition[k] for k in ("fold", "size", "repeat", "arm")]
    _, scans, real, sim = data
    role = condition["split"]
    torch.manual_seed(SEED + fold)
    # Re-create after the fold seed to match random initialization across subset sizes.
    model = factory().to(device)
    if arm != "scratch":
        model.load_state_dict(torch.load(init, map_location=device, weights_only=True))
    layout = args.output / "fits" / args.schedule / condition.get("architecture", "wide")
    dest = layout / f"fold{fold:02d}_n{n_people}_r{repeat}_{arm}"
    dest.mkdir(parents=True, exist_ok=True)
    if (dest / "complete.json").exists():
        return
    start = monotonic()
    fixed_final = condition.get("fixed_final", False)
    validation_sweeps = [] if fixed_final else [x for x in scans if x["entry"]["subject"] == role["validation"]]
    held = [x for x in scans if x["entry"]["subject"] == role["test"]]
    if set(role["train"]) & {role["validation"], role["test"]} or role["test"] == role["validation"]:
        raise ValueError("subject leakage")
    model_trace = real_sampling(scans, real, role["train"], args.exposure * args.epochs, SEED + fold)
    sample = torch.as_tensor(model_trace, device=device)
    modality = torch.as_tensor(real[3][model_trace], device=device, dtype=torch.long)
    sim_sample = None
    if arm == "replay100":
        sim_sample = torch.as_tensor(sim_sampling(sim, len(model_trace), SEED + fold + 10000), device=device)
    optimizer = make_optimizer(model, arm, args.schedule)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs)
    best, best_epoch, curve, updates = -1., -1, [], 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        meter = torch.zeros(2, device=device)
        stop = epoch * args.exposure
        for i in range(stop - args.exposure, stop, args.batch_size):
            k = slice(i, i + args.batch_size)
            photo = real[0][sample[k]].float()[:, None]
            label, valid = real[1][sample[k]], real[2][modality[k]]
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                if sim_sample is None:
                    prediction = model(photo)
                    loss = categorical_loss(prediction, label, valid)
                else:
                    simulation = sim[0][sim_sample[k]].float()
                    prediction, synth = model(torch.cat((photo, simulation))).chunk(2)
                    loss = categorical_loss(prediction, label, valid) + F.cross_entropy(
                        synth.float(), sim[1][sim_sample[k]].long(), ignore_index=-100
                    )
            loss.backward()
            if updates == 0:
                absent = [k for k, v in model.named_parameters() if v.requires_grad and v.grad is None]
                if absent:
                    raise RuntimeError(f"disconnected model gradients: {absent}")
            grad = torch.nn.utils.clip_grad_norm_(model.parameters(), 10)
            optimizer.step()
            meter += torch.stack((loss.detach(), grad.detach()))
            updates += 1
        if not torch.isfinite(meter).all():
            raise FloatingPointError("non-finite loss or gradient")
        current = {"epoch": epoch, "loss": float(meter[0]) * args.batch_size / args.exposure,
                   "mean_grad_norm": float(meter[1]) * args.batch_size / args.exposure,
                   "learning_rates": scheduler.get_last_lr()}
        if not fixed_final and epoch in args.validate_epochs:
            _, inner = validation(model, validation_sweeps, 4)
            current["validation_f1"] = inner
            if inner > best:
                best, best_epoch = inner, epoch
                torch.save(model.state_dict(), dest / "best.pt")
        curve.append(current)
        scheduler.step()
    if fixed_final:
        best_epoch = args.epochs
        threshold, score = THRESHOLDS.index(.45), None
        torch.save(model.state_dict(), dest / "best.pt")
    else:
        model.load_state_dict(torch.load(dest / "best.pt", map_location=device, weights_only=True))
        threshold, score = validation(model, validation_sweeps, 1)
    timing = monotonic() - start
    rows = []
    for s in ([] if condition.get('validation_only') else held):
        counts = metric_counts(model, s)
        curves = ratios(counts)
        rows.append({"scan": s["entry"]["scan"], "protocol": s["entry"]["protocol"],
                     "counts": counts.tolist(), "curve": curves.tolist(),
                     "frames": len(s["indices"])})
    write_json(dest / "history.json", curve)
    write_json(dest / "complete.json", {"arm": arm, "architecture": condition.get("architecture", "wide"),
               "schedule": args.schedule, "fold": fold, "size": n_people, "repeat": repeat, "split": role,
               "seed": SEED + fold, "selected_epoch": best_epoch, "threshold": THRESHOLDS[threshold],
               "threshold_index": threshold, "validation_f1": score, "outer": rows,
               **({"checkpoint_rule": "final fixed epoch", "uses_validation_annotation": False} if fixed_final else {}),
               "real_exposures": len(model_trace), "simulation_exposures": len(model_trace) if arm == "replay100" else 0,
               "updates": updates, "parameters": sum(p.numel() for p in model.parameters()),
               "labeled_fit_frames": sum(len(s["train_indices"]) for s in scans if s["entry"]["subject"] in role["train"]),
               "labeled_validation_frames": sum(len(s["train_indices"]) for s in validation_sweeps),
               "fit_seconds": timing, "outer_seconds": monotonic() - start - timing,
               "checkpoint_sha256": digest(dest / "best.pt"), "init_sha256": digest(init) if arm != "scratch" else None,
               "cache_sha256": ARCHIVE_HASH, "job": args.job})
    print(f"fit {arm} {args.schedule} fold={fold} n={n_people} repeat={repeat} best={best_epoch} "
          f"inner={score if fixed_final else format(score,'.4f')} update={updates} wall={monotonic()-start:.2f}", flush=True)



def geometry_smoke(args, scans, device):
    """Require exact count parity against the V40 physical cKD scorer."""
    code = args.v40 / "experiments/multi_anatomy/stage1_v40/model_a_adaptation/train.py"
    legacy = runpy.run_path(str(code))
    evaluator = evaluator_for(args)
    checked = set()
    for sweep in scans:
        entry = sweep["entry"]
        mod = entry["modality"]
        if mod in checked:
            continue
        archive = args.v40 / "artifacts/stage1-v40/model_a_adaptation/cache"
        archive_scan = legacy["Scan"](archive, entry, evaluator.Raster(mod))
        indices = sweep["indices"][::max(1,len(sweep["indices"])//6)][:6]
        rng = np.random.default_rng(SEED)
        row = rng.integers(1, 140, size=(len(indices), 150), dtype=np.int16)
        mass = rng.uniform(.05, .95, row.shape).astype(np.float32)
        none = rng.uniform(.05, .25, row.shape).astype(np.float32)
        for sample, frame in enumerate(indices):
            points = archive_scan.reference(frame)
            cells = np.rint((points-archive_scan.raster.offset*archive_scan.raster.spacing)/.5).astype(int)
            keep = ((cells[:,0]>=0)&(cells[:,0]<200)&(cells[:,1]>=0)&(cells[:,1]<150))
            row[sample,cells[keep,1]]=cells[keep,0]
        fast = sweep["trace"].evaluate(indices, *(torch.as_tensor(x, device=device) for x in (row,mass,none)))
        reference = legacy["measure"](archive_scan, indices, row, mass, none, THRESHOLDS)
        expected = [[d[k] for k in ("prediction_points","pred_hits_1mm","ref_hits_1mm","reference_points")]
                    for d in reference.values()]
        np.testing.assert_array_equal(fast, expected)
        checked.add(mod)
    if len(checked) != 2:
        raise ValueError("Geometry parity requires both modalities")
    print("Exact fast-scorer cKD parity across 12 genuine frames and 9 cutoffs", flush=True)


def load_inputs(args, device, use_sim):
    manifest, scans = read_scans(args, device)
    real = prepare_real(scans)
    sim = prepare_sim(args, device) if use_sim else None
    path, checksum = checkpoint(args.root, args.prior, args.v4 / "artifacts/model-a-v4", "A")
    if digest(path) != checksum:
        raise ValueError("V4 A checkpoint digest changed")
    return (manifest, scans, real, sim), path


def main():
    parser = common_args(argparse.ArgumentParser(description=__doc__))
    parser.add_argument("--v40", type=Path, required=True)
    parser.add_argument("--schedule", choices=("common", "role_specific"), default="common")
    parser.add_argument("--exposure", type=int, default=768)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--job")
    parser.add_argument("--only-fold", type=int, action="append")
    parser.add_argument("--without-small-sizes", action="store_true")
    args = parser.parse_args()
    if args.exposure % args.batch_size:
        raise ValueError("exposures must be batch aligned")
    args.validate_epochs = {min(x,args.epochs) for x in (2,4,6,8,args.epochs)}
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    device = torch.device("cuda")
    loaded, init = load_inputs(args, device, use_sim=True)
    manifest = loaded[0]
    geometry_smoke(args, loaded[1], device)
    plan = []
    for fold in manifest["folds"]:
        subsets = subset_split(fold, manifest["scans"])
        for n in (7,1,2,4):
            if n != 7 and args.without_small_sizes:
                continue
            for repeat, people in enumerate(subsets[:1] if n==7 else subsets):
                for arm in ARMS:
                    record = {"fold": fold["fold"], "repeat": repeat, "size": n, "arm": arm,
                              "split": dict(fold, train=sorted(people[:n]))}
                    plan.append(record)
    write_json(args.output / f"plan_{args.schedule}_private.json", plan)
    for c in sorted(plan, key=lambda x: (x["size"] != 7, x["fold"], x["repeat"], x["size"])):
        if args.only_fold and c["fold"] not in args.only_fold:
            continue
        fit(args, c, loaded, init, device)


if __name__ == "__main__":
    main()
