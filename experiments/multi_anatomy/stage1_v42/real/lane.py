"""Identity-joined V42 real lane, with simulation replay on its original raster."""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
import os
from pathlib import Path
from time import monotonic

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from bcdu import LumbarBCDU
from engine import (
    ARCHIVE_HASH, THRESHOLDS, categorical_loss, geometry_smoke, prepare_real,
    ratios, read_scans, sim_sampling, write_json,
)
from data import common_args, digest
from score import checkpoint
from workflows.multi_anatomy.stage1_landmark_v6_data import check, sealed
from workflows.multi_anatomy.stage1_learned_surface import decode
from workflows.multi_anatomy.stage1_model_a_v2 import WideSurfaceUNet

PROTOCOLS = ("robot_perpendicular", "handheld", "robot_other")
SEEDS = (41017, 42017, 43017)
QUOTAS = (6, 6, 4)
ARMS = ("single_balanced", "dual_role", "dual_equal", "replay", "replay_kl", "bcdu")
EPOCHS = 8
BATCH = 16
STEPS_PER_EPOCH = 48
EXPOSURES = EPOCHS * BATCH * STEPS_PER_EPOCH
NONE = 200
UNKNOWN = -100


def route(protocol):
    if protocol not in PROTOCOLS:
        raise ValueError(f"An acquisition protocol is required: {protocol!r}")
    return int(protocol == "handheld")


class DualWide(WideSurfaceUNet):
    """Share the trunk and duplicate the two-part categorical readout."""

    def __init__(self):
        super().__init__()
        self.handheld_depth = nn.Conv2d(8, 1, 1)
        self.handheld_none = nn.Conv1d(16, 1, 1)
        self.handheld_depth.load_state_dict(self.depth.state_dict())
        self.handheld_none.load_state_dict(self.none.state_dict())

    def forward(self, image, protocol):
        width = image.shape[-1]
        enc0 = self.encoder0(F.pad(image, (0, (-width) % 4, 0, 0), mode="replicate"))
        enc1 = self.encoder1(F.max_pool2d(enc0, 2))
        middle = self.middle(F.max_pool2d(enc1, 2))
        dec1 = self.decoder1(torch.cat((enc1, F.interpolate(middle, scale_factor=2)), dim=1))
        features = self.decoder0(torch.cat((enc0, F.interpolate(dec1, scale_factor=2)), dim=1))[..., :width]
        pooled = torch.cat((features.mean(dim=2), features.amax(dim=2)), dim=1)
        if isinstance(protocol, str):
            h = route(protocol)
            depth, none = (self.handheld_depth, self.handheld_none) if h else (self.depth, self.none)
            return torch.cat((depth(features).squeeze(1), none(pooled) + math.log(image.shape[-2])), dim=1)
        robotic = torch.cat((self.depth(features).squeeze(1), self.none(pooled) + math.log(image.shape[-2])), dim=1)
        handheld = torch.cat((self.handheld_depth(features).squeeze(1),
                              self.handheld_none(pooled) + math.log(image.shape[-2])), dim=1)
        return torch.where(protocol[:, None, None].bool(), handheld, robotic)


def model_for(arm):
    if arm.startswith("dual_"):
        return DualWide()
    return LumbarBCDU() if arm == "bcdu" else WideSurfaceUNet()


def load_checkpoint(path, arm, device):
    model = model_for(arm)
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return model.to(device).eval()


def role_key(fold):
    return fold["test"], fold["validation"], tuple(sorted(fold["train"]))


def roster_check(manifest, scans):
    reviews = manifest["folds"]
    protocols = Counter(r["protocol"] for r in manifest["scans"])
    if protocols != Counter(dict(zip(PROTOCOLS, (7, 6, 4), strict=True))):
        raise ValueError("Protocol eligibility has changed")
    if sum(len(item["indices"]) for item in scans) != 5707 or len(reviews) != 9:
        raise ValueError("Valid frame or held-person counts changed")
    people = {s["entry"]["subject"] for s in scans}
    for s in scans:
        protocol = s["entry"]["protocol"]
        if (route(protocol) == 1) != (s["entry"]["modality"] == "handheld"):
            raise ValueError("Protocol/modality identity disagreement")
    if (len({role_key(f) for f in reviews}) != 9 or
        {f["test"] for f in reviews} != people or {f["validation"] for f in reviews} != people):
        raise ValueError("Held role identities changed")
    for row in reviews:
        if len(set(row["train"])) != 7 or len(set(row["train"]) | {row["validation"], row["test"]}) != 9:
            raise ValueError("Fit, calibration and test roles overlap")


def real_trace(scans, real, fit_people, seed):
    rng = np.random.default_rng(seed)
    offsets = real[4]
    pool = {p: defaultdict(list) for p in PROTOCOLS}
    for i, sweep in enumerate(scans):
        r = sweep["entry"]
        if r["subject"] in fit_people:
            pool[r["protocol"]][r["subject"]].append(i)
    streams = []
    for protocol, quota in zip(PROTOCOLS, QUOTAS, strict=True):
        people = pool[protocol]
        if not people:
            raise ValueError(f"Missing fitting protocol {protocol}")
        indices, w = [], []
        for _, scan_list in sorted(people.items()):
            for i in scan_list:
                frames = scans[i]["train_indices"]
                indices.extend(frames + offsets[i])
                w.extend([1. / (len(people) * len(scan_list) * len(frames))] * len(frames))
        streams.append(rng.choice(indices, size=(EPOCHS * STEPS_PER_EPOCH, quota), p=np.array(w) / sum(w)))
    sample = np.concatenate(streams, axis=1)
    perm = rng.random(sample.shape).argsort(axis=1)
    return np.take_along_axis(sample, perm, axis=1).reshape(-1)


def prepare_synth(args, device):
    root = args.v4 / "artifacts/model-a-v4"
    cohort = root / "cohort.json"
    cases = sorted(sealed(cohort)["fit_28"])
    passed_path = root / "fit_pass.json"
    certified = sealed(passed_path)["cases"]
    images, labels, receipts = [], [], {}
    for case in cases:
        path = root / "banks/fit" / case
        check(path / "seal.json", certified[case])
        record = sealed(path / "seal.json")
        names = ("original.npy", "targets_original.npy")
        sha = {name: record["files"][name] for name in names}
        for name in names:
            check(path / name, sha[name])
        image, label = (np.load(path / name) for name in names)
        image = image.reshape(-1,1,200,150)
        if image.shape[0] != label.shape[0] or label.shape[-1] != 150 or not np.isfinite(image).all():
            raise ValueError("Synth image/label raster mismatch")
        if not np.all((label == UNKNOWN) | ((label >= 0) & (label <= NONE))):
            raise ValueError("Invalid synthetic target")
        images.append(torch.as_tensor(image, device=device).to(torch.float16))
        labels.append(torch.as_tensor(label, device=device))
        receipts[case] = sha
    receipt = {"cohort_sha256": digest(cohort), "fit_pass_sha256": digest(passed_path), "files": receipts}
    return (torch.cat(images), torch.cat(labels), np.cumsum([0] + [len(x) for x in images])), receipt


def masked_kl(student, teacher, label, temperature=2.):
    include = label != UNKNOWN
    logp = F.log_softmax(student.float() / temperature, dim=1)
    q = F.softmax(teacher.float() / temperature, dim=1)
    losses = F.kl_div(logp, q, reduction="none").sum(dim=1)
    return temperature**2 * (losses * include).sum() / include.sum().clamp_min(1)


def dense_loss(pred, positive, valid):
    support = (F.max_pool2d(positive[:, None].float(), (9, 1), 1, (4, 0))[:,0] > 0) & valid
    weight = support * torch.where(positive, 1., .5)
    p = pred.sigmoid() * support
    y = positive.float()
    bce = F.binary_cross_entropy_with_logits(pred, y, reduction="none")
    dice = 1. - (2. * (p*y).sum() + 1.) / (p.sum() + y.sum() + 1.)
    return (bce * weight).sum() / weight.sum().clamp_min(1.) + dice


def predict(model, photo, arm, routing=None):
    if arm.startswith("dual_"):
        return model(photo, routing)
    if arm == "bcdu":
        native = (photo - .17475835978984833) / .16475939750671387
        squared = F.interpolate(native, (256,256), mode="bilinear", align_corners=False)
        return F.interpolate(model(squared), (200,150), mode="bilinear", align_corners=False)[:,0].float()
    return model(photo)


@torch.inference_mode()
def infer(model, sweep, arm, stride):
    model.eval()
    idx = sweep["indices"][::stride]
    decoded = []
    valid = sweep["trace"].valid
    for block in np.array_split(idx, max(1, (len(idx)+31)//32)):
        scores = predict(model, sweep["images"][block].float()[:,None], arm, sweep["entry"]["protocol"])
        if arm == "bcdu":
            mass, row = scores.sigmoid().masked_fill(~valid, -1.).max(dim=1)
            decoded.append((row,mass,torch.zeros_like(mass)))
        else:
            depth = scores[:,:-1].masked_fill(~valid, -1e4)
            decoded.append(decode(torch.cat((depth,scores[:,-1:]),dim=1).softmax(dim=1),2))
    return idx, tuple(torch.cat(v) for v in zip(*decoded, strict=True))


def calibrate(model, validation, arm, stride):
    groups = defaultdict(lambda: np.zeros((len(THRESHOLDS),4), dtype=np.int64))
    for sweep in validation:
        idx, pred = infer(model, sweep, arm, stride)
        groups[sweep["entry"]["protocol"]] += sweep["trace"].evaluate(idx, *pred)
    if not groups:
        raise ValueError("No calibration protocol")
    scores = np.stack([ratios(groups[key])[:,2] for key in sorted(groups)]).mean(axis=0)
    choice = max(range(len(scores)), key=lambda i: (scores[i], -abs(THRESHOLDS[i]-.45), -i))
    return choice, float(scores[choice]), sorted(set(PROTOCOLS) - groups.keys())


def optimizer(model, arm):
    kw = dict(weight_decay=.0001, fused=True)
    if arm != "dual_role":
        return torch.optim.AdamW(model.parameters(), lr=.0003, **kw)
    robot = list(model.depth.parameters()) + list(model.none.parameters())
    ids = {id(p) for p in robot}
    shared_and_handheld = [p for p in model.parameters() if id(p) not in ids]
    return torch.optim.AdamW([dict(params=shared_and_handheld, lr=.0003),dict(params=robot,lr=.001)], **kw)


def fit(args, row, arm, seed, scans, real, synth, teacher, initial_sha):
    fold = row["fold"]
    name = args.output / "fits" / arm / f"seed_{seed}" / f"fold_{fold:02d}"
    name.mkdir(parents=True, exist_ok=True)
    if (name/"complete.json").is_file():
        receipt = json.loads((name/"complete.json").read_text())
        if (role_key(receipt["split"]) != role_key(row) or receipt["checkpoint_sha256"] != digest(name/"best.pt")
            or receipt["predictions_sha256"] != digest(name/"predictions.npz")):
            raise ValueError("Existing fold receipt differs from the sealed run")
        return
    fit_seed = seed + fold
    torch.manual_seed(fit_seed)
    model = model_for(arm).cuda()
    is_replay = arm.startswith("replay")
    if is_replay:
        if teacher is None:
            raise ValueError("Missing teacher checkpoint")
        model.load_state_dict(teacher.state_dict())
    trace = real_trace(scans, real, row["train"], fit_seed)
    routing = [route(s["entry"]["protocol"]) for s in scans]
    sample = torch.from_numpy(trace).cuda()
    scan_trace = real[3][trace]
    scan_indexes = torch.as_tensor(scan_trace,device="cuda",dtype=torch.long)
    route_trace = torch.as_tensor(np.asarray(routing)[scan_trace],device="cuda",dtype=torch.long)
    s_trace = sim_sampling(synth, len(trace), fit_seed + 10000) if is_replay else None
    s_index = torch.as_tensor(s_trace,device="cuda") if is_replay else None
    participant_exposures = Counter((scans[i]["entry"]["subject"],scans[i]["entry"]["protocol"]) for i in scan_trace)
    validation = [s for s in scans if s["entry"]["subject"] == row["validation"]]
    outer = [s for s in scans if s["entry"]["subject"] == row["test"]]
    opt = optimizer(model, arm)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, EPOCHS, eta_min=.00003 if arm=="bcdu" else 0.)
    history, best, trained = [], -1., monotonic()
    updates, best_epoch = 0, -1
    train_limit = STEPS_PER_EPOCH * BATCH
    for epoch in range(1,EPOCHS+1):
        model.train()
        totals = torch.zeros(4,device="cuda")
        for start in range((epoch-1)*train_limit, epoch*train_limit, BATCH):
            k = slice(start, start+BATCH)
            picture = real[0][sample[k]].float()[:,None]
            positive = real[1][sample[k]]
            valid = real[2][scan_indexes[k]]
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                if is_replay:
                    sim_picture = synth[0][s_index[k]].float()
                    y = synth[1][s_index[k]].long()
                    outputs, sim_logits = model(torch.cat((picture,sim_picture))).chunk(2)
                    simulation = F.cross_entropy(sim_logits.float(), y, ignore_index=UNKNOWN)
                    with torch.no_grad():
                        frozen = teacher(sim_picture) if arm=="replay_kl" else None
                    kl = masked_kl(sim_logits,frozen,y) if frozen is not None else simulation.new_zeros(())
                    real_loss = categorical_loss(outputs,positive,valid)
                    loss = real_loss + simulation + .25 * kl
                else:
                    logits = predict(model, picture, arm, route_trace[k])
                    loss = dense_loss(logits,positive,valid) if arm=="bcdu" else categorical_loss(logits,positive,valid)
                    real_loss = loss
                    simulation = kl = loss.new_zeros(())
            loss.backward()
            if updates == 0 and any(p.grad is None for p in model.parameters() if p.requires_grad):
                raise RuntimeError("Disconnected gradient on first optimizer step")
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 5 if arm=="bcdu" else 10., error_if_nonfinite=True)
            opt.step()
            updates += 1
            totals += torch.stack((real_loss.detach(),simulation.detach(),kl.detach(),norm.detach()))
        rates = sched.get_last_lr()
        entry = dict(epoch=epoch, learning_rates=rates, terms=(totals/STEPS_PER_EPOCH).tolist())
        if epoch in (2,4,6,8):
            _, f1, missing = calibrate(model,validation,arm,4)
            entry.update(calibration_f1=f1,missing_calibration_protocols=missing)
            if f1 > best:
                best, best_epoch = f1, epoch
                torch.save(model.state_dict(),name/"best.pt")
        history.append(entry)
        sched.step()
    model.load_state_dict(torch.load(name/"best.pt",map_location="cuda",weights_only=True))
    threshold, score, missing = calibrate(model,validation,arm,1)
    fitted_seconds = monotonic() - trained
    raw, rows = {}, []
    outer_started = monotonic()
    for sweep in outer:
        entry = sweep["entry"]
        idx, pred = infer(model,sweep,arm,1)
        scan = entry["scan"]
        for key,value in zip(("depth","mass","none"),pred,strict=True):
            raw[scan+"_"+key] = value.cpu().numpy()
        raw[scan+"_index"] = idx
        raw[scan+"_native_frames"] = sweep["native_frames"][idx]
        rows.append({"scan":scan,"protocol":entry["protocol"],"frames":len(idx),
                     "counts":sweep["trace"].evaluate(idx,*pred).tolist()})
    np.savez_compressed(name/"predictions.npz",**raw)
    write_json(name/"complete.json",dict(arm=arm,fold=fold,split=row,seed=seed,fit_seed=fit_seed,
               threshold=THRESHOLDS[threshold],threshold_index=threshold,selected_epoch=best_epoch,
               missing_calibration_protocols=missing,calibration_f1=score,history=history,
               real_exposures=len(trace),updates=updates,simulation_exposures=len(trace) if is_replay else 0,
               teacher_forward_examples=len(trace) if arm=="replay_kl" else 0,
               student_split_sha256=hashlib.sha256(trace.tobytes()).hexdigest(),
               simulation_trace_sha256=hashlib.sha256(s_trace.tobytes()).hexdigest() if is_replay else None,
               exposures_by_subject_protocol=[(s,p,n) for (s,p),n in sorted(participant_exposures.items())],
               fit_seconds=fitted_seconds,outer_seconds=monotonic()-outer_started,outer=rows,
               checkpoint_sha256=digest(name/"best.pt"),init_sha256=initial_sha if is_replay else None,
               manifest_sha256=ARCHIVE_HASH,predictions_sha256=digest(name/"predictions.npz"),
               scheduler_job=os.getenv("SLURM_JOB_ID")))
    print(f"fit {arm} seed={seed} fold={fold} updates={updates} shape-valid wall={monotonic()-trained:.2f}",flush=True)


def attach_native(args, scans):
    meta = json.loads((args.native/"native_manifest.json").read_text())
    if meta["adaptation_manifest_sha256"] != ARCHIVE_HASH:
        raise ValueError("Dense native input does not match common V40 bank")
    known = {r["scan"]:r for r in meta["native"]}
    for sweep in scans:
        scan = sweep["entry"]["scan"]
        path = args.native/"native"/(scan+".npy")
        if digest(path) != known[scan]["array_sha256"]:
            raise ValueError("Dense native raster hash mismatch")
        native = np.load(path)
        if native.shape != tuple(sweep["images"].shape):
            raise ValueError("Native dense image indexes diverged")
        sweep["images"] = torch.as_tensor(native,device="cuda")


def main():
    parser = common_args(argparse.ArgumentParser(description=__doc__))
    parser.add_argument("--v40",type=Path,required=True)
    parser.add_argument("--native",type=Path,required=True)
    parser.add_argument("--arms",nargs="+",choices=ARMS)
    parser.add_argument("--seeds",nargs="+",type=int,choices=SEEDS)
    parser.add_argument("--smoke-only",action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    manifest, scans = read_scans(args, "cuda")
    roster_check(manifest,scans)
    geometry_smoke(args, scans, "cuda")
    if args.smoke_only:
        return
    if not args.arms or not args.seeds:
        parser.error("Explicit frozen arms and seed list are required")
    replay = any(arm.startswith("replay") for arm in args.arms)
    weights, sha = checkpoint(args.root,args.prior,args.v4/"artifacts/model-a-v4","A")
    teacher = load_checkpoint(weights,"replay","cuda") if replay else None
    if teacher is not None:
        teacher.requires_grad_(False)
    synth = None
    if replay:
        synth, receipt = prepare_synth(args,"cuda")
        write_json(args.output/"simulated_bank_private.json",receipt)
    folds = sorted(manifest["folds"],key=lambda row:role_key(row))
    if "bcdu" in args.arms and len(args.arms) != 1:
        raise ValueError("Dense native raster must run in a separate process")
    if "bcdu" in args.arms:
        attach_native(args, scans)
    real = prepare_real(scans)
    for seed in args.seeds:
        for row in folds:
            for arm in args.arms:
                fit(args,row,arm,seed,scans,real,synth,teacher,sha)


if __name__ == "__main__":
    main()
