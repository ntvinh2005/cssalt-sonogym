"""Cross-fit observed point-set classification and anonymous center voting."""

import argparse
import csv
from functools import lru_cache
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.optimize import linear_sum_assignment
import torch
from torch.nn import functional as F

from experiments.multi_anatomy.stage1_v39.structure.archives import (
    arrays, digest, index_for, score, verified_arrays,
)
from experiments.multi_anatomy.stage1_v40.global_vertebra.evaluate import legacy_anchor_to_world
from experiments.multi_anatomy.stage1_v40.sacrum_transition.evaluate import associate, summarize
from experiments.multi_anatomy.stage1_v40.sacrum_transition.train import canonical_folds, csv_out, json_out
from .model import MODES, HierarchicalPointNet, PointNet, anonymous_offsets, instances, observed_features

EPOCHS = 45
PATIENCE = 10
POINTS = 3072
SEED = 41036
HIERARCHY = ("hier_xyz", "hier_confidence", "hier_ultrasound")


def features(data, mode, contained=None):
    use = np.ones(len(data["xyz"]),dtype=bool) if contained is None else contained
    xyz = data["xyz"][use]
    base = observed_features(xyz,mode)
    if mode in ("hier_confidence", "hier_ultrasound"):
        columns = [base, data["vertex_confidence"][use,None]]
        if mode == "hier_ultrasound":
            columns.append(data["voxel_context"][use])
        base = np.column_stack(columns).astype(np.float32)
    return base


def factory(mode, width):
    if mode in HIERARCHY:
        return HierarchicalPointNet(width)
    return PointNet(width,5 if direct(mode) else 1)


def cache(args):
    return args.v40 / "global_vertebra" / "cache"


@lru_cache(maxsize=48)
def read_actor(path, vision):
    data = arrays(path)
    if vision is not None:
        with np.load(vision,allow_pickle=False) as fields:
            np.testing.assert_array_equal(fields["xyz"],data["xyz"])
            volume, grid = fields["volume"],fields["point_voxel"]
            valid = (grid>=0).all(1) & (grid<np.array(volume.shape[1:])).all(1)
            ix, iy, iz = grid[valid].T
            context = np.zeros((len(grid),5),dtype=np.float32)
            context[valid] = volume[:5,ix,iy,iz].T
            data.update(voxel_context=context,vertex_confidence=fields["vertex_confidence"])
    return data


def actor(args, case):
    path = cache(args) / "actor" / f"{case}.npz"
    vision = None if args.volume is None else args.volume / "actor" / f"{case}.npz"
    return read_actor(path,vision),path


def qualified(args, case, n):
    r, _ = verified_arrays(args.reference / f"{case}.npz", "reference_sha256")
    np.testing.assert_array_equal(r["E0_vertex_index"], np.arange(n))
    levels = r["E0_reference_level"]
    allowed = (r["E0_reference_part"] < 3) & np.isin(levels,(1,2,3,4,5))
    return levels, allowed


def direct(mode):
    return mode in ("world", "centered")


def examples(args, cases, mode):
    output = {}
    for case in cases:
        data, _ = actor(args, case)
        xyz = data["xyz"]
        label, valid = qualified(args, case, len(xyz))
        if not valid.any():
            continue
        stats = features(data, mode)
        target = label - 1 if direct(mode) else anonymous_offsets(xyz[:,0], label, valid)
        output[case] = (stats, target, valid)
    return output


def loss_for(model, mode, data, idx, device):
    x, y, valid = data
    x = torch.from_numpy(x[idx]).to(device)
    qualify = torch.from_numpy(valid[idx]).to(device)
    if not qualify.any():
        raise ValueError("No labels in fit sample")
    target = torch.from_numpy(y[idx]).to(device)[qualify]
    pred = model(x)[qualify]
    return F.cross_entropy(pred, target.long()) if direct(mode) else F.smooth_l1_loss(pred.ravel(), target.float(), beta=.12)


def train(args, folds):
    device = args.device
    for mode in args.modes:
        for k, fold in enumerate(folds):
            destination = args.output / mode / str(fold["name"])
            destination.mkdir(parents=True, exist_ok=True)
            checkpoint = destination / "best.pt"
            if checkpoint.exists():
                raise FileExistsError(checkpoint)
            training, validation = (examples(args, fold[name], mode) for name in ("train", "validation"))
            if not training or not validation:
                raise ValueError("PointNet lacks qualified anatomies")
            seed = SEED + k
            torch.manual_seed(seed)
            rng = np.random.default_rng(seed)
            width = next(iter(training.values()))[0].shape[1]
            model = factory(mode,width).to(device)
            optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=1e-4)
            lr = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, EPOCHS, eta_min=.00005)
            best, selected, updates, history = float("inf"), None, 0, []
            first = perf_counter()
            for epoch in range(1, EPOCHS + 1):
                model.train()
                costs, norms = [], []
                for case in rng.permutation(sorted(training)):
                    pack = training[case]
                    idx = rng.choice(len(pack[0]), min(POINTS, len(pack[0])), replace=False)
                    opt_label = np.flatnonzero(pack[2])
                    if len(set(idx) & set(opt_label)) == 0:
                        idx[0] = opt_label[0]
                    optimizer.zero_grad(set_to_none=True)
                    loss = loss_for(model, mode, pack, idx, device)
                    loss.backward()
                    if updates == 0 and any(p.grad is None for p in model.parameters()):
                        raise ValueError("PointNet has disconnected gradients")
                    norms.append(float(torch.nn.utils.clip_grad_norm_(model.parameters(), 5., error_if_nonfinite=True)))
                    optimizer.step()
                    updates += 1
                    costs.append(float(loss.detach()))
                model.eval()
                with torch.no_grad():
                    inner = float(np.mean([float(loss_for(model,mode,p,np.arange(len(p[0])),device)) for p in validation.values()]))
                history.append(dict(epoch=epoch, loss=float(np.mean(costs)), inner_loss=inner,
                                    gradient_norm_max=max(norms), updates=updates, lr=optimizer.param_groups[0]["lr"]))
                if inner < best:
                    best, selected = inner, epoch
                    weights = {k: v.detach().cpu().clone() for k,v in model.state_dict().items()}
                lr.step()
                if epoch - selected >= PATIENCE:
                    break
            torch.save(weights, checkpoint)
            csv_out(destination / "curves.csv", history)
            json_out(destination / "fit.json", dict(mode=mode, split=fold, seed=seed, feature_channels=width,
                     parameter_count=sum(p.numel() for p in model.parameters()), selected_epoch=selected,
                     completed_epochs=epoch, updates=updates, checkpoint_sha256=digest(checkpoint),
                     training_anatomies=len(training), validation_anatomies=len(validation),
                     seconds=perf_counter()-first, batch_size_anatomies=1, sampled_points=POINTS,
                     lr=.001, weight_decay=.0001, backbone="hierarchical local abstraction" if mode in HIERARCHY else "PointNet with shared MLP and global max"))
            print("POINTNET",mode,fold["name"],selected,updates,flush=True)


def d_prior(args, fold):
    p = args.v40 / "sacrum_transition" / "transition" / str(fold["name"]) / "fit.json"
    fit = json.loads(p.read_text())
    assert fit["split"] == fold
    return fit["prior_gap_mm"]


@torch.no_grad()
def infer(args, folds):
    result = {}
    for mode in args.modes:
        for fold in folds:
            prefix = args.output / mode / str(fold["name"])
            prefix.mkdir(parents=True, exist_ok=True)
            source = (args.fits or args.output) / mode / str(fold["name"])
            fit = json.loads((source/"fit.json").read_text())
            path = source/"best.pt"
            if digest(path) != fit["checkpoint_sha256"] or fit["split"] != fold:
                raise ValueError("PointNet fit provenance changed")
            model = factory(mode,fit["feature_channels"]).to(args.device).eval()
            model.load_state_dict(torch.load(path,weights_only=True,map_location=args.device))
            gap = d_prior(args,fold)
            for case in fold["test"]:
                data, src = actor(args,case)
                xyz, valid = data["xyz"], np.isin(data["part"],(0,1,2))
                anchor = legacy_anchor_to_world(data["anchor_xyz"].reshape(-1), data["anchor_valid"])
                anchor = anchor if np.isfinite(anchor) else None
                pack, timings = {}, []
                for stress in ("clean", "translate", "partial", "no_sacrum"):
                    if not direct(mode) and stress == "translate":
                        continue
                    shifted = xyz + [35., -20., 18.] if stress == "translate" else xyz
                    considered = np.ones(len(xyz),dtype=bool)
                    if stress == "partial":
                        considered = xyz[:,0] <= np.quantile(xyz[:,0],.78)
                    elif stress == "no_sacrum":
                        considered = data["part"] != 3
                    tick = perf_counter()
                    x = features({**data, "xyz": shifted},mode,considered)
                    values = model(torch.from_numpy(x).to(args.device)).cpu().numpy()
                    timings.append(perf_counter()-tick)
                    levels = np.zeros(len(xyz),dtype=np.int8)
                    group = np.full(len(xyz),-1,dtype=np.int16)
                    if direct(mode):
                        prediction = values.argmax(axis=1) + 1
                        levels[considered & valid] = prediction[valid[considered]]
                        group[considered & valid] = levels[considered & valid]
                    else:
                        active = considered & valid
                        offsets = np.zeros(len(xyz),dtype=np.float32)
                        offsets[considered] = values.ravel()
                        group, order = instances(xyz[:,0],offsets,active)
                        edge = None if stress == "no_sacrum" else anchor
                        if stress == "partial" and edge is not None and edge > xyz[considered,0].max():
                            edge = None
                        if edge is not None and gap is not None:
                            levels,_,_ = associate(xyz,group,order,dict(edge=edge,adjacent=edge-gap))
                    pack[stress] = levels
                    pack[stress+"_group"] = group
                    pack[stress+"_visible"] = considered
                pred_path = prefix/f"{case}_held.npz"
                np.savez_compressed(pred_path,**pack)
                result.setdefault(case,{})[mode] = dict(actor_sha256=digest(src),prediction_sha256=digest(pred_path),
                    path=str(pred_path),checkpoint_sha256=fit["checkpoint_sha256"],forward_seconds=timings[0])
    json_out(args.output/"actor_seal.json",result)


def instance_metrics(group, true, valid):
    a, pred_count = np.unique(group[valid & (group >= 0)],return_counts=True)
    b, ref_count = np.unique(true[valid],return_counts=True)
    if not len(a) or not len(b):
        return dict(iou50=0,iou75=0,possible_instances=len(b),detected_instances=len(a),
                    groups_split=0,groups_merged=0,purity_points=0,grouped_points=0)
    overlap = np.array([[int((valid & (group == p) & (true == t)).sum()) for t in b] for p in a])
    iou = overlap / np.maximum(pred_count[:,None]+ref_count[None,:]-overlap, 1)
    row, col = linear_sum_assignment(-iou)
    split = int(((overlap >= .15 * ref_count[None,:]).sum(axis=0) > 1).sum())
    merged = int(((overlap >= .15 * pred_count[:,None]).sum(axis=1) > 1).sum())
    return dict(iou50=int((iou[row,col] >= .5).sum()), iou75=int((iou[row,col] >= .75).sum()),
                possible_instances=len(b),detected_instances=len(a),groups_split=split,groups_merged=merged,
                purity_points=int(overlap.max(axis=1).sum()),grouped_points=int(overlap.sum()),
                matched_reference_points=int(overlap[row,col].sum()),
                reference_points=int(ref_count.sum()))


def evaluate(args):
    seal = json.loads((args.output/"actor_seal.json").read_text())
    if len(seal) != 44 or any(set(v)!=set(args.modes) for v in seal.values()):
        raise ValueError("PointNet test roster changed")
    results, metrics = [], []
    for case, values in sorted(seal.items()):
        scene, path = actor(args,case)
        ref,_ = verified_arrays(args.reference/f"{case}.npz","reference_sha256")
        index = index_for(scene["xyz"],ref)
        np.testing.assert_array_equal(index,ref["E0_fixed_index"])
        lum = ref["part"]<3
        native_owner,native = qualified(args,case,len(scene["xyz"]))
        seen,old_fields,old = score(scene,scene["levels"],index,ref)
        methods = {"V34": {"clean":scene["levels"],"clean_group":np.where(scene["levels"]>0,scene["levels"],-1),
                            "clean_visible":np.ones(len(scene["xyz"]),dtype=bool)}}
        for mode, info in values.items():
            if digest(path)!=info["actor_sha256"] or digest(info["path"])!=info["prediction_sha256"]:
                raise ValueError("Actor seal mismatch")
            methods[mode] = arrays(info["path"])
        for mode, predicted in methods.items():
            for stress in set(predicted)&{"clean","translate","partial","no_sacrum"}:
                level = predicted[stress]
                group = predicted[stress+"_group"]
                visible = predicted[stress+"_visible"]
                matched = (index>=0) & visible[index.clip(min=0)]
                scope_idx = np.where(matched,index,-1)
                evidence,fields,good = score(scene,level,scope_idx,ref)
                name=mode if stress=="clean" else mode+"_"+stress
                results.append(dict(anatomy=case,mode=name,den=int(lum.sum()),joint=int((lum&good).sum()),
                    matched=int((lum&evidence).sum()),full=int(good.sum()),full_den=len(lum),
                    level_correct=int((lum&fields[1]).sum()),level_denom=int(lum.sum()),
                    native_level_correct=int((native&(native_owner==level)&visible).sum()),native_level_den=int(native.sum()),
                    gained=int((~old&good&lum).sum()),damaged=int((old&~good&lum).sum()),
                    abstention_bins=int((evidence&lum&(level[index.clip(min=0)]<=0)).sum()),
                    anchor_target_qualified=False,anchor_error_mm=None,adjacent_target_qualified=False,
                    adjacent_error_mm=None,transition_target_qualified=False,transition_error_mm=None))
                stats=instance_metrics(group,native_owner,native)
                metrics.append(dict(anatomy=case,mode=name,**stats))
    columns=set().union(*(r.keys() for r in metrics))
    for item in metrics:
        item.update({k:0 for k in columns-item.keys()})
    csv_out(args.output/"per_anatomy.csv",results)
    csv_out(args.output/"instances.csv",metrics)
    joint=summarize(results,"V34","mode")
    aggregate={}
    for mode in joint:
        aggregate[mode]={k:sum(r[k] for r in metrics if r["mode"]==mode) for k in columns-{"anatomy","mode"}}
    output=dict(fixed=joint,instances=aggregate,forward_mean_seconds={
        mode:float(np.mean([a[mode]["forward_seconds"] for a in seal.values()])) for mode in args.modes})
    json_out(args.output/"summary.json",output)
    print({m:r["joint"] for m,r in joint.items()},flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase",choices=("train","infer","score"))
    for name in ("v40","output","reference","shared"):
        p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--device",default="cuda")
    p.add_argument("--volume",type=Path,help="Qualified registered actor cache")
    p.add_argument("--modes",nargs="+",choices=(*MODES,*HIERARCHY),default=MODES)
    p.add_argument("--fits", type=Path, help="Read sealed fits from a separate output tree")
    args=p.parse_args()
    torch.set_num_threads(1)
    args.output.mkdir(parents=True,exist_ok=True)
    folds=canonical_folds(cache(args)/"folds.json")
    if args.phase=="score":
        evaluate(args)
    else:
        {"train":train,"infer":infer}[args.phase](args,folds)


if __name__=="__main__":
    main()
