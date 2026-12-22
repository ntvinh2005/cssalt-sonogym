"""Fit matched simulator arms without opening outer labels."""
import argparse
import inspect
import json
import math
import os
from pathlib import Path
import time

import numpy as np
import torch

from experiments.multi_anatomy.stage1_v39.structure.archives import digest, verified
from ..hybrid import losses, model
from ..simulation_data import bank as data

TERMS = ("surface", "part", "relation", "anchor")


def plan(bank, fold, seed, epochs, steps, windows, pilot):
    rng = np.random.default_rng(seed + 1009 * fold)
    cases = bank.roster(fold, "fit")
    if pilot:
        sample = [(cases[0], bank.frame_count(cases[0]) // 2)]
        return [[sample] * steps], sample
    n = epochs * steps * windows
    cases = [c for _ in range(math.ceil(n / len(cases))) for c in rng.permutation(cases).tolist()]
    items = iter((c, int(rng.integers(bank.frame_count(c)))) for c in cases[:n])
    fit = [[[next(items) for _ in range(windows)] for _ in range(steps)] for _ in range(epochs)]
    val = [(c, bank.frame_count(c) // 2) for c in bank.roster(fold, "validation")]
    return fit, val


def objective(net, bank, cfg, fold, item, role, device):
    case, center = item
    indices = bank.context_indices(case, center, cfg["local_frames"], cfg["overview_frames"])
    sample = bank.window(fold, case, indices, role)
    image, origin, basis, lane, target, part, owner = (
        torch.as_tensor(sample[key], device=device)
        for key in ("image", "origin", "basis", "lane", "target", "part", "owner")
    )
    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
        out = net(image, origin.float(), basis.float(), view_id=lane)
    return losses.simulation_losses(out, target, part, owner)


def write(path, value):
    temp = path.with_suffix(".tmp")
    if path.suffix == ".pt":
        torch.save(value, temp)
    else:
        temp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def means(rows):
    return {key: float(np.mean([row[key] for row in rows])) for key in rows[0]}


@torch.inference_mode()
def validate(net, bank, cfg, fold, items, role, device):
    net.eval()
    return means([{k: float(v) for k, v in objective(net,bank,cfg,fold,item,role,device).items()} for item in items])


def best_epoch(rows, warmup, patience):
    best = 0
    for i, row in enumerate(rows):
        if row["validation_total"] < rows[best]["validation_total"]:
            best = i
        if row["updates"] >= warmup and i - best >= patience:
            break
    return best


def fit(args, protocol, bank, fold, seed, arm, device):
    cfg, mc = protocol["simulation"], protocol["model"]
    epochs = 1 if args.pilot else cfg["epochs"]
    steps = args.pilot_steps if args.pilot else cfg["steps_per_epoch_initial"]
    windows = 1 if args.pilot else cfg["windows_per_step"]
    root = args.output / ("pilot" if args.pilot else "") / f"seed-{seed}" / f"fold-{fold}" / arm
    root.mkdir(parents=True, exist_ok=True)
    training, validation = plan(bank, fold, seed, epochs, steps, windows, args.pilot)
    torch.manual_seed(seed + 1009 * fold)
    net = model.SonoFormer(arm, width=mc["width"], voxel_mm=mc["voxel_mm"],
                           max_regions=mc["regional_tokens"]).to(device)
    net.wide.load_state_dict(torch.load(args.initial, map_location="cpu", weights_only=True))
    new = [p for name, p in net.named_parameters() if p.requires_grad and not name.startswith("wide.")]
    wide = [p for p in net.wide.parameters() if p.requires_grad]
    groups = [{"params": new, "lr": mc["new_lr"]}]
    if wide:
        groups.append({"params": wide, "lr": mc["cnn_lr"]})
    optim = torch.optim.AdamW(groups, weight_decay=mc["weight_decay"])
    warmup = max(1, round(epochs * steps * mc["warmup"]))

    def rate(i):
        if i < warmup:
            return (i + 1) / warmup
        u = min(1., (i - warmup) / max(1, epochs*steps-warmup-1))
        return .5 * (1 + math.cos(math.pi*u))

    schedule = torch.optim.lr_scheduler.LambdaLR(optim, rate)
    roles = dict(fit_ids=list(bank.roster(fold, "fit")), validation_ids=list(bank.roster(fold, "validation")))
    code = {name: {"file": inspect.getfile(m), "sha256": digest(Path(inspect.getfile(m)))}
            for name, m in (("train", fit), ("model", model), ("losses", losses), ("bank", data))}
    receipt = dict(arm=arm, width=mc["width"], fold=fold, seed=seed, **roles,
                   scratch_sha256=digest(args.initial), protocol_sha256=digest(args.protocol),
                   folds_sha256=digest(args.folds), code=code, epochs=epochs, steps=steps, windows=windows)
    write(root/"runtime.json", {**receipt, "job": os.getenv("SLURM_JOB_ID"), "training": training,
                               "validation": validation, "torch": torch.__version__, "device": str(device)})
    resume = root / "resume.pt"
    rows, elapsed = [], 0.
    if not args.pilot and resume.is_file():
        state = torch.load(resume, map_location=device, weights_only=True)
        if any(state[key] != value for key, value in receipt.items()):
            raise ValueError("Resume changed inputs or recipe")
        net.load_state_dict(state["model"])
        optim.load_state_dict(state["optim"])
        schedule.load_state_dict(state["schedule"])
        rows = state["rows"]
        elapsed = rows[-1]["seconds"]
    first = validate(net,bank,cfg,fold,validation,"fit",device) if args.pilot else None
    if first:
        print("pilot before", first, flush=True)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    start = time.monotonic()
    for i in range(len(rows),epochs):
        net.train()
        records, gradients, rates = [], [], []
        for step in training[i]:
            optim.zero_grad(set_to_none=True)
            for item in step:
                terms = objective(net,bank,cfg,fold,item,"fit",device)
                total = sum(terms[k] for k in TERMS)
                if not torch.isfinite(total):
                    raise FloatingPointError("Nonfinite training loss")
                (total / len(step)).backward()
                records.append({k: float(v.detach()) for k,v in terms.items()})
            grad = float(torch.nn.utils.clip_grad_norm_(new+wide, mc["clip_norm"], error_if_nonfinite=True))
            if grad <= 0:
                raise FloatingPointError("No trainable gradient")
            gradients.append(grad)
            rates.append([float(group["lr"]) for group in optim.param_groups])
            optim.step()
            schedule.step()
        val = validate(net,bank,cfg,fold,validation,"fit" if args.pilot else "validation",device)
        row = dict(epoch=i+1, updates=(i+1)*steps, attempts=(i+1)*steps,
                   frames=steps*windows*(cfg["local_frames"]+cfg["overview_frames"]),
                   rates=rates, mean_gradient=float(np.mean(gradients)), training=means(records),
                   validation=val, validation_total=sum(val[key] for key in TERMS),
                   seconds=elapsed+time.monotonic()-start,
                   peak_bytes=torch.cuda.max_memory_allocated(device) if device.type == "cuda" else 0)
        rows.append(row)
        selected = best_epoch(rows,warmup,cfg["patience"])
        payload = {**receipt, "model": net.state_dict(), "selection": rows[selected]}
        if selected == i:
            write(root/"selected.pt", payload)
        if not args.pilot:
            write(resume,{**payload,"optim":optim.state_dict(),"schedule":schedule.state_dict(),"rows":rows})
        print(f"{seed}/{fold}/{arm} epoch {i+1} updates {row['updates']} validation "
              f"{row['validation_total']:.6f} wall {row['seconds']:.1f}s", flush=True)
        write(root/"curve.json", {"epochs":rows,"selection_epoch":selected+1,"pilot_before":first})
    write(root/"completed.json", {"selected_sha256":digest(root/"selected.pt"),"epochs":len(rows),
                                  "updates":rows[-1]["updates"],"attempts":rows[-1]["attempts"],
                                  "amp_skips":0,"seconds":rows[-1]["seconds"]})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("historical","folds","artifact-labels","initial","protocol","output"):
        parser.add_argument("--"+field, type=Path, required=True)
    parser.add_argument("--fold-list", nargs="+", type=int, default=list(range(5)))
    parser.add_argument("--seeds", nargs="+", type=int)
    parser.add_argument("--arms", nargs="+", choices=list("BCDEFG"))
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--pilot-steps", type=int, default=8)
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()
    protocol = json.loads(args.protocol.read_text())
    verified(args.initial, protocol["inputs"]["scratch_weight"])
    bank = data.Bank(args.historical,args.folds,args.artifact_labels)
    device = torch.device("cpu" if args.cpu else "cuda")
    torch.set_num_threads(int(os.getenv("SLURM_CPUS_PER_TASK","2")))
    if not args.cpu and not torch.cuda.is_available():
        raise RuntimeError("Expected an authorized L4 allocation")
    cfg = protocol["simulation"]
    for seed in args.seeds or cfg["seeds"]:
        if seed not in cfg["seeds"]:
            raise ValueError("Seed differs from the locked comparison")
        for fold in args.fold_list:
            arms = args.arms or (cfg["all_arms_first_seed"] if seed == cfg["seeds"][0] else cfg["repeat_arms"])
            for arm in arms:
                fit(args,protocol,bank,fold,seed,arm,device)


if __name__ == "__main__":
    main()
