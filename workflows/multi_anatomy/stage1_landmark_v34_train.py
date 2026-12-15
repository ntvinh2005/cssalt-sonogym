"""Train and evaluate C3 only on anatomy-separated, qualified event inventories."""

import argparse
import json
import os
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

from run_stage1_confirmation import file_sha256
from .stage1_landmark_v6_data import check, sealed
from .stage1_landmark_v19_evaluate import write_csv
from .stage1_landmark_v81_data import emit, receipt
from .stage1_landmark_v92_evaluate import npz
from .stage1_landmark_v34_c3 import C3, image_input, spatial_context
from .stage1_landmark_v34_counting import GAP, observed_oracles, sequential, spatial

ARMS = ("C3-SLIDE", "C3-Pose", "C3-Spatial")


class Scan:
    def __init__(self, directory, targets=False):
        self.path = directory
        self.card = sealed(directory/"receipt.json")
        check(directory/"observations.npz",self.card["observations"])
        self.scan = npz(directory/"observations.npz")
        self.images = image_input(self.scan["ultrasound"])
        self.index, self.relative, self.mask = spatial_context(
            self.scan["position"], self.scan["rotation"], self.scan["valid"])
        if targets:
            self.target = self.labels()

    def labels(self):
        check(self.path/"supervision.npz",self.card["supervision"])
        return npz(self.path/"supervision.npz")

    def batch(self, idx, shuffle=False):
        ix = np.column_stack([idx,self.index[idx]])
        src = (ix + max(1,len(self.images)//3)) % len(self.images) if shuffle else ix
        return self.images[src][:,:,None], self.relative[idx], self.mask[idx]


def event_sampling(scans, cfg):
    event = {}
    for case, scene in scans.items():
        y = scene.target
        groups = {}
        # Sampling units are physical vertebral or gap events within an anatomy;
        # repeated frames in an event affect variety, rather than its weight.
        for canonical in (0,1,2):
            ids = np.flatnonzero(y["event"] == canonical)
            groups[canonical] = [ids[y["ordinal"][ids] == g] for g in np.unique(y["ordinal"][ids])]
        event[case] = groups
    rng = np.random.default_rng(cfg["seed"])
    anatomies = sorted(scans)
    for _ in range(cfg["updates"]):
        draw = []
        for _ in range(cfg["batch_size"]):
            case = rng.choice(anatomies)
            choices = [label for label,g in event[case].items() if g]
            label = int(rng.choice(choices))
            group = event[case][label][int(rng.integers(len(event[case][label])))]
            draw.append((case,int(rng.choice(group)),label))
        yield draw


def infer(model, scan, device, batch_size, shuffle=False):
    model.eval()
    values = []
    with torch.inference_mode():
        for i in range(0,len(scan.images),batch_size):
            idx = np.arange(i,min(i+batch_size,len(scan.images)))
            images, relative, mask = scan.batch(idx,shuffle)
            p = model(*(torch.as_tensor(x,device=device) for x in (images,relative,mask)))
            values.append(p.softmax(dim=1).cpu().numpy())
    return np.concatenate(values)


def metrics(prob,scan,labels,cfg,sequential_only):
    reference = labels["event"]
    ordinal = labels["ordinal"]
    reg = scan.scan
    events = prob.argmax(1)
    qualified = reference >= 0
    conf = np.zeros((3,3),dtype=int)
    np.add.at(conf,(reference[qualified],events[qualified]),1)
    detected = np.where(prob.max(1) >= cfg["event_confidence"], events, -1)
    if sequential_only:
        number = sequential(detected)
        tracks = []
    else:
        number, tracks = spatial(detected,-reg["position"][:,0], valid=reg["valid"],
                                 merge_mm=cfg["merge_mm"], maximum_gap_mm=cfg["max_sweep_discontinuity_mm"])
    truth_gap = reference == GAP
    predicted_gap = detected == GAP
    used = truth_gap & (ordinal > 0)
    correct = used & (number == ordinal) & predicted_gap
    trace = scan.card["oracle"]
    truth_ids = set(ordinal[used].tolist())
    detected_ids = set(ordinal[used & predicted_gap].tolist())
    per_event = [set(ordinal[np.array(t["frames"],dtype=int)].tolist()) & truth_ids for t in tracks]
    merged = sum(len(x) > 1 for x in per_event)
    duplicates = sum(max(sum(a in group for group in per_event)-1,0) for a in truth_ids) if tracks else None
    partial = bool(used.any() and np.all(correct[used]))
    return dict(confusion=conf.tolist(), frame_correct=int(conf.trace()), frame_qualified=int(qualified.sum()),
                gap_true=int(truth_gap.sum()), gap_true_positive=int((truth_gap & predicted_gap).sum()),
                gap_predictions=int(np.sum(qualified & predicted_gap)), observed_gap_types=len(truth_ids),
                missed_gap_types=len(truth_ids - detected_ids), merged_gap_tracks=merged if tracks else None,
                duplicate_gap_tracks=duplicates, gap_count_correct=int(correct.sum()),
                gap_count_assigned=int((used & (number>0) & predicted_gap).sum()),
                model_abstentions=int((detected<0).sum()), partial_exact=partial,
                complete_eligible=trace["eligible_complete"], complete_exact=bool(trace["eligible_complete"] and partial),
                individual_assignments=number.tolist(), tracks=tracks)


def train_one(arm, fitting, output, cfg, device):
    start = time.monotonic()
    torch.manual_seed(cfg["seed"])
    model = C3(arm).to(device)
    optimizer = torch.optim.AdamW(model.parameters(),lr=cfg["lr"],weight_decay=cfg["weight_decay"])
    trace = []
    findings = set()
    for step,draw in enumerate(event_sampling(fitting,cfg), 1):
        findings.update((k,i,y) for k,i,y in draw)
        batch = [fitting[k].batch(np.array([i])) for k,i,_ in draw]
        images, relative, mask = [torch.from_numpy(np.concatenate(v)).to(device) for v in zip(*batch,strict=True)]
        target = torch.tensor([y for _,_,y in draw],device=device)
        optimizer.zero_grad(set_to_none=True)
        loss = F.cross_entropy(model(images,relative,mask),target)
        loss.backward()
        optimizer.step()
        if step == 1 or step % cfg["receipt_every"] == 0:
            trace.append(dict(update=step,cross_entropy=float(loss.detach()),unique_centers=len(findings)))
    output.mkdir(parents=True,exist_ok=True)
    torch.save(model.state_dict(),output/"checkpoint.pt")
    receipt(output/"training.json",dict(checkpoint=file_sha256(output/"checkpoint.pt"),
                arm=arm, config=cfg, seconds=time.monotonic()-start, job=os.getenv("SLURM_JOB_ID"),
                parameters=sum(p.numel() for p in model.parameters()), training_anatomies=sorted(fitting),
                updates=cfg["updates"], exposure=cfg["updates"]*cfg["batch_size"],
                unique_centers=len(findings), learning_curve=trace,
                fitted_observation_hashes={k:s.card["observations"] for k,s in fitting.items()}))
    write_csv(output/"training_curve.csv",trace)
    return model


def run(data, output, cfg, gate_cfg):
    gate = sealed(data/"gate.json")
    choices = [a for a in ("robot","transverse") if gate["eligible"][a]]
    output.mkdir(parents=True,exist_ok=True)
    if not choices:
        receipt(output/"training_decision.json",dict(status="gate_failed", eligibility=gate["eligible"],
                                                 qualified=gate["qualified"], source=file_sha256(data/"gate.json")))
        return
    route = choices[0]
    # Real sweeps are the primary arm. Virtual observations stay a distinct
    # experiment when robot observations cannot support model development.
    fit_ids = gate["qualified"][route]["fit"]
    inner_ids = gate_cfg["inner"]
    assert not set(fit_ids)&set(inner_ids)
    fitting = {sid:Scan(data/sid/route,targets=True) for sid in fit_ids}
    testing = {sid:Scan(data/sid/route) for sid in inner_ids if (data/sid/route/"receipt.json").exists()}
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(1)
    receipt(output/"training_decision.json",dict(status="activated",route=route,fitting=fit_ids,
                                                validation=inner_ids,config=cfg,device=str(device)))
    per_scene = []
    for arm in ARMS:
        model = train_one(arm,fitting,output/arm,cfg,device)
        available = dict(testing)
        perturbed = {f"{sid}-same-plane":Scan(data/sid/"longitudinal") for sid in inner_ids
                     if (data/sid/"longitudinal/receipt.json").exists()}
        for sid,scan in {**available,**perturbed}.items():
            for control in (False,True) if arm=="C3-Spatial" else (False,):
                start = time.monotonic()
                values = infer(model,scan,device,cfg["batch_size"],control)
                elapsed = time.monotonic()-start
                name = "image-pose-shuffled" if control else "native"
                dest = output / arm / "predictions" / sid / name
                digest = emit(dest.with_suffix(".npz"),probability=values)
                receipt(dest.with_suffix(".json"),dict(probabilities=digest,observation=scan.card["observations"],
                                            checkpoint=file_sha256(output/arm/"checkpoint.pt"),inference_seconds=elapsed))
                detail = metrics(values,scan,scan.labels(),{**gate_cfg,**cfg},arm=="C3-SLIDE")
                receipt(dest.with_name(name+"-evaluator.json"),detail)
                per_scene.append(dict(arm=arm,case=sid,control=name,runtime_s=elapsed,
                                      **{k:v for k,v in detail.items() if k not in ("individual_assignments","tracks")}))
    write_csv(output/"validation.csv",per_scene)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("dataset","out","protocol"):
        parser.add_argument(name,type=Path)
    p = parser.parse_args()
    cfg = json.loads(p.protocol.read_text())
    run(p.dataset,p.out,cfg["c3"],cfg["pilot"])


if __name__ == "__main__":
    main()
