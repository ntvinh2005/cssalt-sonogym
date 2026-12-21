"""Fit matched dense segmentation baselines and score physical bone surfaces."""

import importlib.util
import json
import os
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from data import common_args, digest, evaluator_for
from source import SOURCE_MEAN, SOURCE_STD, fpn, imagenet_state, native_cache, source_state

V40 = Path(__file__).resolve().parents[2] / "stage1_v40/model_a_adaptation/train.py"
MODULE = importlib.util.spec_from_file_location("v40_adaptation", V40)
ADAPT = importlib.util.module_from_spec(MODULE)
MODULE.loader.exec_module(ADAPT)
BATCH = 8
STEPS = 24
EPOCHS = 8
THRESHOLDS = (.05, .1, .2, .35, .5, .65, .8)


def source_paths(args):
    return (
        args.sources / "UltraBones100k/AI_ultrasound_segmentation/models/train_on_1_3_4_5_6_9_10_11_12_13_14/epoch_100.pth",
        args.sources / "resnet34-b627a593.pth",
    )


def output(model, x):
    normalized = (x - SOURCE_MEAN) / SOURCE_STD
    input_ = F.interpolate(normalized, size=(256, 256), mode="bilinear", align_corners=False)
    return F.interpolate(model(input_), size=(200, 150), mode="bilinear", align_corners=False)[:, 0].float()


def surface_loss(pred, target, support, weights):
    mass = pred.sigmoid() * support
    bce = F.binary_cross_entropy_with_logits(pred, target, reduction="none")
    dice = 1 - (2 * (mass * target).sum() + 1) / (mass.sum() + target.sum() + 1)
    return (bce * weights).sum() / weights.sum().clamp_min(1) + dice


def real_loss(pred, positive, valid):
    support = (F.max_pool2d(positive[:, None].float(), (9, 1), 1, (4, 0))[:, 0] > 0) & valid
    weights = support * torch.where(positive, 1., .5)
    return surface_loss(pred, positive.float(), support, weights)


def simulation_loss(pred, columns):
    positive = (columns >= 0) & (columns < 200)
    rays = torch.arange(200, device=columns.device)[None, :, None]
    target = ((columns[:, None] == rays) & positive[:, None]).float()
    support = (columns[:, None] == 200) | (positive[:, None] & ((columns[:, None] - rays).abs() <= 4))
    weights = support * torch.where(target > 0, 1., .5)
    return surface_loss(pred, target, support, weights)


def init_model(args, mode):
    if mode == "van_assche_unet":
        from bcdu import LumbarBCDU

        return LumbarBCDU(), None
    model = fpn()
    official, imagenet = source_paths(args)
    state_file = args.output / "official_resnet34_fpn_state.pt"
    where = None
    if mode in {"official", "ultrabones"}:
        where = state_file
        model.load_state_dict(torch.load(where, map_location="cpu", weights_only=True))
    elif mode == "imagenet":
        where = imagenet
        model.encoder.load_state_dict(imagenet_state(where), strict=True)
    elif mode == "sonogym":
        where = args.output / "sonogym_pretraining.pt"
        model.load_state_dict(torch.load(where, map_location="cpu", weights_only=True))
    return model, digest(where) if where is not None else None


def scans_for(args):
    evaluator = evaluator_for(args)
    roster = json.loads((args.archived / "cache/manifest.json").read_text())
    native = json.loads((args.output / "native_manifest.json").read_text())
    assert digest(args.archived / "cache/manifest.json") == native["adaptation_manifest_sha256"]
    records = {r["scan"]: r for r in native["native"]}
    scans, populations = [], defaultdict(lambda: defaultdict(list))
    rasters = {modality: evaluator.Raster(modality) for modality in ("robotic", "handheld")}
    for item in roster["scans"]:
        scan = ADAPT.Scan(args.archived / "cache", item, rasters[item["modality"]])
        path = args.output / "native" / (item["scan"] + ".npy")
        if digest(path) != records[item["scan"]]["array_sha256"]:
            raise ValueError("Raw raster mismatch")
        scan.images = np.load(path, mmap_mode="r")
        scans.append(scan)
        populations[item["subject"]][item["modality"]].append(scan)
    return scans, populations, roster["folds"]


@torch.inference_mode()
def assess(model, scans, device, stride, limits):
    model.eval()
    measured = []
    for scan in scans:
        idx = scan.indices[::stride]
        sizes = max(1, (len(idx) + BATCH - 1) // BATCH)
        valid = torch.from_numpy(scan.raster.valid).to(device)
        rows, confidence, latencies = [], [], []
        for block in np.array_split(idx, sizes):
            x = torch.from_numpy(np.asarray(scan.images[block], dtype=np.float32))[:, None].to(device)
            t = time.perf_counter()
            prediction = output(model, x).sigmoid().masked_fill(~valid, -1)
            peak, row = prediction.max(dim=1)
            rows.append(row.cpu().numpy())
            confidence.append(peak.cpu().numpy())
            latencies.append((time.perf_counter()-t)/len(block))
        row, mass = np.concatenate(rows), np.concatenate(confidence)
        scores = ADAPT.measure(scan, idx, row, mass, np.zeros_like(mass), limits)
        measured.append((scan, scores, float(np.median(latencies)), len(idx)))
    return measured


def optimizer_step(model, opt, scaler, loss, updates):
    if not torch.isfinite(loss):
        raise ValueError("Nonfinite dense segmentation objective")
    before = scaler.get_scale()
    scaler.scale(loss).backward()
    scaler.unscale_(opt)
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 5.)
    if updates == 0 and any(p.grad is None for p in model.parameters() if p.requires_grad):
        raise ValueError("A dense output parameter received no gradient")
    scaler.step(opt)
    scaler.update()
    return int(scaler.get_scale() >= before), float(norm)


def fit(args, model, train_step, validate, epochs, lr):
    model = model.to(args.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=.0001)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs, eta_min=.1 * lr)
    scaler = torch.amp.GradScaler("cuda", enabled=args.device == "cuda")
    rows, updates, best, checkpoint, clock = [], 0, -np.inf, None, time.perf_counter()
    for epoch in range(1, epochs+1):
        model.train()
        losses, norms = [], []
        for _ in range(STEPS):
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", enabled=args.device == "cuda"):
                loss = train_step(model)
            updated, norm = optimizer_step(model, optimizer, scaler, loss, updates)
            updates += updated
            losses.append(float(loss.detach()))
            norms.append(norm)
        values = validate(model) if validate else {.5: -float(np.mean(losses))}
        threshold = max(values, key=lambda t: (values[t], -abs(t-.5)))
        rows.append({"epoch": epoch, "lr": schedule.get_last_lr()[0], "loss": float(np.mean(losses)),
                     "selection_score": values[threshold], "threshold": threshold,
                     "optimizer_attempts": epoch*STEPS, "optimizer_updates": updates,
                     "maximum_finite_gradient": max((x for x in norms if np.isfinite(x)), default=None)})
        if values[threshold] > best:
            best = values[threshold]
            checkpoint = dict(
                state={k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
                selected_epoch=epoch, threshold=threshold, inner_score=best)
        schedule.step()
    assert checkpoint is not None and updates > 0
    checkpoint.update(history=rows, seconds=time.perf_counter()-clock, optimizer_updates=updates,
                      exposures=epochs*STEPS*BATCH, parameters=sum(p.numel() for p in model.parameters()))
    return checkpoint


def fit_sim(args):
    torch.manual_seed(41103)
    sample = ADAPT.replay_sampler(args, np.random.default_rng(41103))

    def step(model):
        image, columns = sample(BATCH, args.device)
        return simulation_loss(output(model, image), columns)

    metadata = fit(args, fpn(), step, None, 10, .0003)
    selected = args.output / "sonogym_pretraining.pt"
    torch.save(metadata.pop("state"), selected)
    metadata.update(checkpoint_sha256=digest(selected), fit_source="V4 fitting 28 original rendering banks",
                    seed=41103, cohort_sha256=digest(args.v4 / "artifacts/model-a-v4/cohort.json"))
    ADAPT.write_json(args.output / "sonogym_pretraining.json", metadata)


def run_fold(args, mode, fold, scans, by_person):
    folder = args.output / ("fits" if args.fit_dose is None else f"dose_{args.fit_dose}/fits") / mode / f"fold_{fold['fold']:02d}"
    folder.mkdir(parents=True, exist_ok=True)
    if (folder / "fit.json").exists():
        return
    torch.manual_seed(41200+fold["fold"])
    rng = np.random.default_rng(41200+fold["fold"])
    model, initialization = init_model(args, mode)
    fitted = mode != "official"
    if fitted:
        def step(net):
            image, label, valid = ADAPT.batch(rng, fold["train"], by_person, BATCH, args.device)
            return real_loss(output(net, image), label, valid)

        def val(net):
            cases = [scan for scan in scans if scan.entry["subject"] == fold["validation"]]
            rows = assess(net, cases, args.device, 6, THRESHOLDS)
            return {t: float(np.mean([ADAPT.summarize(s[t])["f1_1mm"] for _, s, _, _ in rows]))
                    for t in THRESHOLDS}

        metadata = fit(args, model, step, val, EPOCHS, .0003)
        state = metadata.pop("state")
        model.load_state_dict(state)
        checkpoint = folder / "selected.pt"
        torch.save(state, checkpoint)
        metadata["checkpoint_sha256"] = digest(checkpoint)
    else:
        metadata = dict(threshold=.5, seconds=0, exposures=0, optimizer_updates=0, checkpoint_sha256=initialization,
                        parameters=sum(p.numel() for p in model.parameters()))
    model = model.to(args.device)
    test = [scan for scan in scans if scan.entry["subject"] == fold["test"]]
    measured = assess(model, test, args.device, 1, (metadata["threshold"],))
    rowdata = []
    for scan, sums, latency, n in measured:
        totals = sums[metadata["threshold"]]
        rowdata.append(dict(scan=scan.entry["scan"], subject=fold["test"], modality=scan.entry["modality"],
                            protocol=scan.entry["protocol"], seconds_per_frame=latency,
                            **ADAPT.summarize(totals)))
    ADAPT.write_csv(folder / "held.csv", rowdata)
    metadata.update(architecture="ResNet34-FPN" if mode != "van_assche_unet" else "Compact BCDU-Net lumbar adaptation",
                    fold=fold, seed=41200+fold["fold"], scheduler_job=os.environ.get("SLURM_JOB_ID"),
                    initialization_sha256=initialization, phase=mode, held_positive_frames=sum(r["frames"] for r in rowdata))
    ADAPT.write_json(folder / "fit.json", metadata)
    print("EXTERNAL", mode, fold["fold"], metadata["exposures"], metadata["optimizer_updates"], flush=True)


def main():
    import argparse

    parser = common_args(argparse.ArgumentParser(description=__doc__))
    parser.add_argument("phase", choices=("prepare", "check", "sim", "fit"))
    parser.add_argument("--archived", type=Path, required=True)
    parser.add_argument("--fit-dose", type=int, choices=(1, 4))
    parser.add_argument("--a1", type=Path)
    parser.add_argument("--sources", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--folds", nargs="+", type=int, default=list(range(9)))
    parser.add_argument("--methods", nargs="+", default=["official", "scratch", "imagenet", "ultrabones", "sonogym", "van_assche_unet"])
    args = parser.parse_args()
    torch.set_num_threads(1)
    args.output.mkdir(parents=True, exist_ok=True)
    if args.phase == "check":
        official, imagenet = source_paths(args)
        state = source_state(official)
        path = args.output / "official_resnet34_fpn_state.pt"
        torch.save(state, path)
        model = fpn()
        model.encoder.load_state_dict(imagenet_state(imagenet), strict=True)
        ADAPT.write_json(args.output / "weight-provenance.json", dict(
            official_checkpoint_sha256=digest(official), state_dict_sha256=digest(path),
            imagenet_sha256=digest(imagenet), source_revision="9d29d6c0e8bb71feeee10e806037009ec778caff",
            source_weights_only_loader=True, original_and_extracted_forward_match=True))
        print("Validated portable official FPN", flush=True)
    elif args.phase == "prepare":
        native_cache(args)
    elif args.phase == "sim":
        fit_sim(args)
    else:
        scans, by_person, folds = scans_for(args)
        for method in args.methods:
            for fold in folds:
                if fold["fold"] in args.folds:
                    if args.fit_dose is None:
                        qualified = fold
                    else:
                        if args.a1 is None or method not in ("scratch","imagenet","ultrabones","sonogym"):
                            raise ValueError("Use a sealed A1 subset with one of the matched FPN sources")
                        match = args.a1 / "fits/common/wide" / f"fold{fold['fold']:02d}_n{args.fit_dose}_r0_scratch"
                        receipt = json.loads((match/"complete.json").read_text())
                        selected = receipt["split"]
                        if (receipt["fold"] != fold["fold"] or receipt["size"] != args.fit_dose or
                            selected["test"] != fold["test"] or selected["validation"] != fold["validation"] or
                            not set(selected["train"]) <= set(fold["train"]) or
                            len(set(selected["train"])) != args.fit_dose):
                            raise ValueError("Low-data FPN split differs from its prespecified categorical roster")
                        qualified = {**fold,"train":selected["train"], "a1_subset_sha256":digest(match/"complete.json")}
                    run_fold(args, method, qualified, scans, by_person)


if __name__ == "__main__":
    main()
