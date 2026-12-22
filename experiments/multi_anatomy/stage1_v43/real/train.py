"""Train paired mixed SonoFormer and Wide replay controls on sealed human roles."""

from collections import Counter, defaultdict
from hashlib import sha256
import inspect
import json
from pathlib import Path
from time import monotonic

import numpy as np
import torch
from torch.nn import functional as F

from engine import ARCHIVE_HASH, categorical_loss, ratios, read_scans, write_json
from lane import PROTOCOLS, role_key
from workflows.multi_anatomy.stage1_learned_surface import decode
from workflows.multi_anatomy.stage1_model_a_v2 import WideSurfaceUNet

from ..hybrid import model as hybrid
from ..hybrid.losses import simulation_losses
from .cohort import CONTEXT_HASH, digest, load
from .sweep import events, select


ARMS = ("wide_replay", "mixed_f")
INIT_HASH = "1494891bb7258afddb5d641c7c4462ed1cbd845d1c155faca6212e048b6b0b92"


def normalized_role(row):
    return (row["fold"], *role_key(row))


def matching_roles(manifest, path):
    roles = json.loads(path.read_text())["folds"]
    if sorted(normalized_role(r) for r in roles) != sorted(normalized_role(r) for r in manifest["folds"]):
        raise ValueError("Private human identity and split roles differ")
    return sorted(roles, key=lambda r: r["fold"])


def real_trace(scans, training, steps, batch, seed):
    """Balanced across protocols and people in each protocol."""
    rng = np.random.default_rng(seed)
    groups = {p: defaultdict(list) for p in PROTOCOLS}
    for i, scan in enumerate(scans):
        record = scan["entry"]
        if record["subject"] in training:
            groups[record["protocol"]][record["subject"]].append(i)
    if {person for g in groups.values() for person in g} != set(training) or not all(groups.values()):
        raise ValueError("A calibration/test role or missing fit protocol entered the schedule")
    draw = []
    for step in range(steps):
        # One slot per protocol. Allocate the spare slot to the primary protocols in rotation.
        protocols = [*PROTOCOLS, PROTOCOLS[step % 2]]
        if batch != len(protocols):
            raise ValueError("Real exposure preset requires four annotated centers per step")
        rng.shuffle(protocols)
        sample = []
        for p in protocols:
            group = groups[p]
            person = rng.choice(sorted(group))
            j = int(rng.choice(group[person]))
            i = int(rng.choice(scans[j]["train_indices"]))
            sample.append((j, i))
        draw.append(sample)
    return draw


def simulated_trace(bank, fold, steps, batch, length, seed):
    rng = np.random.default_rng(seed)
    roster = bank.roster(fold, role="fit")
    lengths = {case: bank.frame_count(case) for case in roster}
    windows = []
    for _ in range(steps):
        sample = []
        for _ in range(batch):
            case = str(rng.choice(roster))
            n = lengths[case]
            if n < length:
                raise ValueError("Qualified simulated sweep is shorter than frozen window")
            center = int(rng.integers(n))
            sample.append((case, center))
        windows.append(sample)
    return windows


def sim_batch(bank, fold, window, length, device):
    case, center = window
    frame_ids = bank.context_indices(case, center, local=length - 4, overview=4)
    if len(np.unique(frame_ids)) != length:
        raise ValueError("Repeated frames cannot fill multiple mixed replay slots")
    array = bank.window(fold, case, frame_ids, role="fit")
    return {key: torch.as_tensor(value, device=device) for key, value in array.items()
            if key in ("image", "target", "part", "owner", "origin", "basis", "lane", "frame")}


def checkpoint(args, bank, sim_fold):
    init = args.initial
    receipt = json.loads(args.initial_receipt.read_text())
    if (receipt["fitted_ancestors"] or digest(init) != INIT_HASH or
            receipt["checkpoint_sha256"] != INIT_HASH):
        raise ValueError("Wide simulator initialization lost its verified provenance")
    forbidden = set(bank.roster(sim_fold, role="test")) | set(bank.roster(sim_fold, role="validation"))
    if forbidden.intersection(receipt["fitting"]):
        raise ValueError("Wide initialization saw a held simulator anatomy")
    return torch.load(init, map_location="cpu", weights_only=True), receipt["checkpoint_sha256"]


def model_for(arm, init, device):
    if arm == "mixed_f":
        model = hybrid.SonoFormer("F")
        model.wide.load_state_dict(init)
    else:
        model = WideSurfaceUNet()
        model.load_state_dict(init)
    return model.to(device)


def optimizer(model, arm):
    if arm == "mixed_f":
        ids = {id(p) for p in model.wide.parameters()}
        spatial = [p for p in model.parameters() if id(p) not in ids]
        groups = [dict(params=list(model.wide.parameters()), lr=3e-5), dict(params=spatial, lr=3e-4)]
    else:
        groups = [dict(params=list(model.parameters()), lr=3e-5)]
    return torch.optim.AdamW(groups, weight_decay=1e-4)


def rate(step, count):
    warmup = max(1, round(count * .05))
    if step < warmup:
        return (step + 1) / warmup
    return float(.5 * (1. + np.cos(np.pi * (step - warmup) / max(1, count - warmup))))


def sim_loss(model, arm, sample):
    target = sample["target"].long()
    image = sample["image"].float()
    if arm == "wide_replay":
        output = model(image)
        support = target != -100
        return {"surface": F.cross_entropy(output.float(), target, ignore_index=-100, reduction="sum") /
                support.sum().clamp_min(1)}
    output = model(image, origin=sample["origin"].float(), basis=sample["basis"].float(),
                   view_id=sample["lane"].long())
    terms = simulation_losses(output, target, sample["part"].long(), sample["owner"].long())
    return {key: terms[key] for key in ("surface", "part", "relation", "anchor")}


def real_loss(model, arm, scans, batch):
    photos = torch.stack([scans[scan]["images"][frame] for scan, frame in batch]).float()[:, None]
    positive = torch.stack([scans[scan]["positive"][frame] for scan, frame in batch])
    valid = torch.stack([scans[scan]["trace"].valid for scan, _ in batch])
    # Exact same label opportunities for both arms. Anatomy supervision is simulator only.
    logits = model(photos, valid=valid, context=False)["logits"] if arm == "mixed_f" else model(photos)
    return categorical_loss(logits, positive, valid)


@torch.inference_mode()
def predict(model, arm, scan, indices, context):
    model.eval()
    valid = scan["trace"].valid
    device = scan["images"].device
    eligible = scan["context"].eligible[indices] & context & (arm == "mixed_f")
    blocks = []
    for is_context in (False, True):
        slots = np.flatnonzero(eligible == is_context)
        if not len(slots):
            continue
        if is_context:
            for j in slots:
                features = scan["context"].inputs(scan, indices[j], device)
                with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                    result = model(**features)
                row, mass, none = hybrid.readout(result)
                blocks.append((np.asarray([j]), (row[:1], mass[:1], none[:1])))
        else:
            for group in np.array_split(slots, (len(slots) + 31) // 32):
                image = scan["images"][indices[group]].float()[:, None]
                with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                    if arm == "mixed_f":
                        prediction = model(image, valid=valid.expand(len(image), -1, -1), context=False)["logits"]
                    else:
                        prediction = model(image)
                cropped = prediction[:, :-1].masked_fill(~valid, -1e4)
                probability = torch.cat((cropped, prediction[:, -1:]), dim=1).float().softmax(dim=1)
                blocks.append((group, decode(probability, 2)))
    slot = np.concatenate([g for g, _ in blocks])
    order = np.argsort(slot)
    if not np.array_equal(slot[order], np.arange(len(indices))):
        raise ValueError("Real inference did not produce exactly one output per center")
    return tuple(torch.cat(part)[order] for part in zip(*(z for _, z in blocks), strict=True))


def calibrate(model, arm, scans, stride):
    tables = []
    for scan in scans:
        indices = scan["indices"][::stride]
        if len(indices):
            output = predict(model, arm, scan, indices, context=True)
            tables.append((scan["entry"]["protocol"], events(scan["trace"], indices, *output)))
    per_protocol = {p: select([entry for entry in tables if entry[0] == p])[0]
                    for p in sorted({p for p, _ in tables})}
    return select(tables), select(tables, exact=False), per_protocol


def train_fold(args, options, arm, row, bank, scans, device):
    fold = row["fold"]
    sim_fold = fold % 5
    seed = int(options["seed"]) + 1009 * fold
    name = args.output / "fits" / arm / f"fold_{fold:02d}"
    name.mkdir(parents=True, exist_ok=True)
    init, initial_sha = checkpoint(args, bank, sim_fold)
    receipt_path = name / "fit.json"
    checkpoint_path = name / "best.pt"
    if receipt_path.exists():
        receipt = json.loads(receipt_path.read_text())
        if (normalized_role(receipt["roles"]) != normalized_role(row) or
                receipt["checkpoint_sha256"] != digest(checkpoint_path) or
                receipt["initial_sha256"] != initial_sha or receipt["policy"] != options):
            raise ValueError("Existing real fit receipt differs from the frozen protocol")
        return
    torch.manual_seed(seed)
    model = model_for(arm, init, device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    count = int(options["epochs"]) * int(options["steps_per_epoch"])
    step_batch = int(options["real_centers_per_step"])
    sim_count = int(options["simulator_windows_per_step"])
    frames = int(options["simulator_frames_per_window"])
    real_samples = real_trace(scans, row["train"], count, step_batch, seed)
    sim_samples = simulated_trace(bank, sim_fold, count, sim_count, frames, seed + 10000)
    real_exposure = Counter((str(scans[s]["entry"]["subject"]), str(scans[s]["entry"]["protocol"]))
                            for batch in real_samples for s, _ in batch)
    simulation_cases = Counter(c for batch in sim_samples for c, _ in batch)
    trace_hash = sha256(json.dumps([real_samples, sim_samples], separators=(",", ":")).encode()).hexdigest()
    validation = [s for s in scans if s["entry"]["subject"] == row["validation"]]
    opt = optimizer(model, arm)
    schedule = torch.optim.lr_scheduler.LambdaLR(opt, lambda step: rate(step, count))
    history = []
    best = (-1., 0)
    best_state = None
    gradient_checks = {}
    updated = 0
    started = monotonic()
    elapsed = 0.
    resume_path = name / "epoch_state.pt"
    if resume_path.exists():
        state = torch.load(resume_path, map_location="cpu", weights_only=True)
        if (state["trace_sha256"] != trace_hash or state["policy"] != options or state["initial_sha256"] != initial_sha):
            raise ValueError("Mixed fit cannot resume with a changed policy, observations or checkpoint")
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        schedule.load_state_dict(state["schedule"])
        history = state["history"]
        best = tuple(state["best"])
        best_state = state["best_model"]
        gradient_checks = state["gradient_checks"]
        updated = history[-1]["optimizer_updates"]
        elapsed = state["elapsed"]
        torch.set_rng_state(state["torch_rng"])
        if device.type == "cuda":
            torch.cuda.set_rng_state(state["cuda_rng"])
        print("REAL_RESUME", arm, fold, len(history), updated, flush=True)
    for epoch in range(len(history) + 1, int(options["epochs"]) + 1):
        model.train()
        epoch_start = monotonic()
        sums = defaultdict(float)
        for _ in range(int(options["steps_per_epoch"])):
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                supervised = real_loss(model, arm, scans, real_samples[updated])
            supervised.backward()
            sums["real_surface"] += float(supervised.detach())
            for position, selected in enumerate(sim_samples[updated]):
                packet = sim_batch(bank, sim_fold, selected, frames, device)
                with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                    terms = sim_loss(model, arm, packet)
                    objective = sum(terms.values()) / sim_count
                if arm == "mixed_f" and updated == position == 0:
                    observed = (model.wide.depth.weight, next(model.wide.decoder0.parameters()))
                    for key, value in terms.items():
                        gradients = torch.autograd.grad(value, observed, allow_unused=True, retain_graph=True)
                        gradient_checks[key] = [float(g.norm()) if g is not None else 0. for g in gradients]
                objective.backward()
                for key, value in terms.items():
                    sums["sim_" + key] += float(value.detach()) / sim_count
            grad = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            sums["gradient"] += float(grad)
            opt.step()
            schedule.step()
            updated += 1
        training_seconds = monotonic() - epoch_start
        exact, legacy, calibration_cutoffs = calibrate(model, arm, validation, int(options["calibration_stride"]))
        entry = dict(epoch=epoch, optimizer_updates=updated, learning_rates=schedule.get_last_lr(),
                     exact=exact, legacy=legacy, protocol_cutoffs=calibration_cutoffs,
                     training_seconds=training_seconds,
                     calibration_seconds=monotonic()-epoch_start-training_seconds,
                     losses={k: v / int(options["steps_per_epoch"]) for k, v in sums.items()})
        history.append(entry)
        key = exact[1], -epoch
        if key > best:
            best = key
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        epoch_trial = resume_path.with_suffix(".tmp")
        torch.save(dict(model=model.state_dict(), optimizer=opt.state_dict(), schedule=schedule.state_dict(),
                        history=history, best=best, best_model=best_state,
                        gradient_checks=gradient_checks, trace_sha256=trace_hash, policy=options,
                        initial_sha256=initial_sha, elapsed=elapsed+monotonic()-started,
                        torch_rng=torch.get_rng_state(),
                        cuda_rng=torch.cuda.get_rng_state() if device.type == "cuda" else None), epoch_trial)
        epoch_trial.replace(resume_path)
        print("REAL_EPOCH", arm, fold, epoch, updated, round(exact[1], 6), flush=True)
    model.load_state_dict(best_state)
    best_trial = checkpoint_path.with_suffix(".tmp")
    torch.save(best_state, best_trial)
    best_trial.replace(checkpoint_path)
    exact, legacy, calibration_cutoffs = calibrate(model, arm, validation,
                                                   int(options["calibration_stride"]) if args.pilot else 1)
    write_json(receipt_path, dict(arm=arm, roles=row, simulator_fold=sim_fold, seed=seed,
                                policy=options, manifest_sha256=ARCHIVE_HASH, context_manifest_sha256=CONTEXT_HASH,
                                history=history, selected_epoch=-best[1], exact=exact, legacy=legacy,
                                protocol_cutoffs=calibration_cutoffs,
                                seconds=elapsed+monotonic()-started, checkpoint_sha256=digest(checkpoint_path),
                                peak_allocated_bytes=torch.cuda.max_memory_allocated() if device.type == "cuda" else None,
                                gradient_checks_first_window=gradient_checks,
                                initial_sha256=initial_sha, updates=updated,
                                parameters=sum(p.numel() for p in model.parameters()),
                                trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
                                real_centers=updated*step_batch, simulator_frames=updated*sim_count*frames,
                                fitting_counts=[[p, protocol, n] for (p, protocol), n in sorted(real_exposure.items())],
                                simulator_windows=dict(simulation_cases), trace_sha256=trace_hash))


def evaluate_fold(args, arm, row, scans, device):
    """Evaluate the untouched outer subject with the frozen complete-policy cutoff."""
    fold = row["fold"]
    name = args.output / "fits" / arm / f"fold_{fold:02d}"
    fit = json.loads((name / "fit.json").read_text())
    if normalized_role(fit["roles"]) != normalized_role(row):
        raise ValueError("Held participant, calibration, or fitting roles changed")
    weights = name / "best.pt"
    if digest(weights) != fit["checkpoint_sha256"]:
        raise ValueError("Real evaluation checkpoint hash changed")
    model = hybrid.SonoFormer("F") if arm == "mixed_f" else WideSurfaceUNet()
    model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    model = model.to(device).eval()
    rows = []
    arrays = {}
    for scan in scans:
        record = scan["entry"]
        if record["subject"] != row["test"]:
            continue
        indices = scan["indices"]
        tracked = scan["context"].eligible[indices]
        complete = predict(model, arm, scan, indices, context=True)
        for mode in ("complete", "paired_tracked", "paired_tracked_2d", "fallback"):
            use = np.arange(len(indices))
            if mode in ("paired_tracked", "paired_tracked_2d"):
                use = np.flatnonzero(tracked)
            if mode == "fallback":
                use = np.flatnonzero(~tracked)
            if not len(use):
                continue
            output = (predict(model, arm, scan, indices[use], context=False)
                      if mode == "paired_tracked_2d" and arm == "mixed_f" else
                      tuple(v[use] for v in complete))
            table = events(scan["trace"], indices[use], *output)
            counts = table.counts(fit["exact"][0])
            protocol_cutoff = fit["protocol_cutoffs"].get(record["protocol"], fit["exact"][0])
            rows.append(dict(arm=arm, fold=fold, seed=fit["seed"], subject=row["test"],
                             scan=record["scan"], frames=len(use), protocol=record["protocol"], mode=mode,
                             cutoff=fit["exact"][0], counts=counts.tolist(),
                             protocol_cutoff=protocol_cutoff,
                             protocol_fallback=record["protocol"] not in fit["protocol_cutoffs"],
                             protocol_counts=table.counts(protocol_cutoff).tolist(),
                             scores=ratios(counts).tolist()))
            label = record["scan"] + "__" + mode
            for dimension, tensor in zip(("depth", "mass", "none"), output, strict=True):
                arrays[label + "__" + dimension] = tensor.cpu().numpy()
            arrays[label + "__frame"] = scan["native_frames"][indices[use]]
    pred_path = name / "predictions.npz"
    np.savez_compressed(pred_path, **arrays)
    write_json(name / "evaluation.json", dict(rows=rows, checkpoint_sha256=fit["checkpoint_sha256"],
                                              predictions_sha256=digest(pred_path)))


def run(args):
    options = json.loads(args.protocol.read_text())["real"] if args.action == "fit" else None
    if args.pilot:
        if args.action != "fit" or args.folds != [0]:
            raise ValueError("Pilot is a single training-only fit role")
        args.train_only = True
        args.output = args.output / "pilot"
        options = dict(options, epochs=1, steps_per_epoch=4, calibration_stride=32)
    if args.action == "fit" and not args.train_only and not options.get("outer_scoring_frozen", False):
        raise ValueError("Outer scoring requires the committed frozen protocol")
    device = torch.device("cuda" if args.action == "fit" else "cpu")
    torch.set_num_threads(2)
    manifest, scans, inventory, tracking = load(args, device)
    roles = matching_roles(manifest, args.roles)
    args.output.mkdir(parents=True, exist_ok=True)
    active = [hybrid, *(inspect.getmodule(x) for x in (WideSurfaceUNet, load, read_scans, events, simulation_losses, run))]
    if args.action == "fit":
        from ..simulation_data.bank import Bank

        active.append(inspect.getmodule(Bank))
    receipts = {m.__name__: dict(path=str(inspect.getfile(m)), sha256=digest(Path(inspect.getfile(m)))) for m in active}
    write_json(args.output / "input_receipt_private.json", dict(tracking=tracking, inventory=inventory,
                                                                active_code=receipts,
                                                                protocol_sha256=digest(args.protocol) if options else None))
    if args.action != "fit":
        print(json.dumps(inventory, indent=2, sort_keys=True))
        return
    bank = Bank(args.historical, args.anatomy_folds, args.simulator_artifacts)
    for row in roles:
        if args.folds and row["fold"] not in args.folds:
            continue
        for arm in ARMS:
            train_fold(args, options, arm, row, bank, scans, device)
        if not args.train_only:
            for arm in ARMS:
                evaluate_fold(args, arm, row, scans, device)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("inventory", "fit"))
    parser.add_argument("--train-only", action="store_true")
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--folds", nargs="*", type=int)
    for key in ("v4", "v40", "external", "data", "historical", "anatomy-folds", "simulator-artifacts",
                "initial", "initial-receipt", "roles", "protocol", "output", "context"):
        parser.add_argument("--" + key, required=True, type=Path)
    run(parser.parse_args())
