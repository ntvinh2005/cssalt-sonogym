"""Fit bounded local correction and Sacrum association on the archived measured cloud."""

import argparse
from collections import defaultdict
from dataclasses import dataclass
import json
from pathlib import Path
import sys

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from experiments.multi_anatomy.stage1_v39.structure.archives import (
    arrays, digest, index_for, preservation, score, sealed, verified_arrays,
)
from experiments.multi_anatomy.stage1_v40.global_vertebra.evaluate import legacy_anchor_to_world
from experiments.multi_anatomy.stage1_v40.sacrum_transition.evaluate import (
    BASELINES, anchor_preserved, associate, author_groups, old_position, summarize,
)
from experiments.multi_anatomy.stage1_v40.sacrum_transition.train import canonical_folds, csv_out, json_out

SEED = 41335
OPERATIONS = ("fragment", "split", "merge", "sequence", "anchor", "side")
MODES = ("local_geometry", "local_image", "association", "joint_anchor")


def anchor_task(mode):
    return mode in ("association", "joint_anchor")


@dataclass
class Action:
    kind: str
    mask: np.ndarray
    levels: np.ndarray
    side: np.ndarray
    features: np.ndarray
    candidate: int | None = None


def make_actions(data, new_side):
    xyz, old, side, part = (data[k] for k in ("xyz", "levels", "side", "part"))
    observed = part < 3
    x = xyz[:, 0]
    anchor = legacy_anchor_to_world(data["anchor_xyz"].reshape(-1), data["anchor_valid"])
    lower, spacing = float(data["lower"][0]), float(data["spacing"])
    group_centers = {int(g): float(np.median(x[(old == g) & observed]))
                     for g in np.unique(old[observed]) if g > 0}
    outputs = []
    partition = np.where(observed & (old > 0), old, -1)
    order = {level: -level for level in group_centers}
    membership = data["membership"]
    if membership.ndim != 1 or len(membership) != len(x):
        raise ValueError("Unknown measured fragment archive contract")

    def emit(kind, selected, levels, proposed_side=side, candidate=None):
        change = selected & ((levels != old) | (proposed_side != side))
        if kind == "anchor":
            change = selected & ((levels != old) | (proposed_side != side))
            region = partition == candidate
        else:
            region = change
        if region.sum() < 12:
            return
        center = float(np.median(x[region]))
        span = np.quantile(x[region], [.05, .95])
        left = int(np.rint((center - lower) / spacing))
        window = np.arange(left - 4, left + 5).clip(0, data["coronal"].shape[1]-1)
        cortical = np.concatenate([data[v][[0,1,6,7,8,9,10]][:, window].mean((1,2))
                                   for v in ("coronal", "sagittal")])
        channels = [np.log1p(region.sum())/10., (span[1]-span[0])/45.,
                    np.std(xyz[region, 1])/35., np.std(xyz[region, 2])/25.,
                    np.mean(old[region] == 0), np.mean(levels[region] != old[region]),
                    np.mean(part[region] == 0), np.mean(part[region] == 1), np.mean(part[region] == 2),
                    0. if not np.isfinite(anchor) else (anchor-center)/100.,
                    float(np.isfinite(anchor)), float(data["anchor_uncertainty_mm"])/20.,
                    (center-np.median(x[observed]))/100., min(len(group_centers), 8)/8.,
                    np.median(np.abs(levels[region].astype(float)-old[region]))/5.]
        onehot = np.eye(len(OPERATIONS))[OPERATIONS.index(kind)]
        values = np.asarray([*onehot, *channels, *cortical], dtype=np.float32)
        outputs.append(Action(kind, change, levels, proposed_side, values, candidate))

    if np.isfinite(anchor):
        centers = sorted(group_centers.items(), key=lambda item: item[1])
        for level, center in centers:
            if 3 <= anchor-center <= 65:
                levels, chosen, reason = associate(xyz, partition, order, dict(edge=float(anchor), adjacent=center))
                if reason.startswith("numbered") and chosen == level:
                    emit("anchor", observed, levels, candidate=level)
        for group in np.unique(membership[observed & (membership >= 0)]):
            region = observed & (membership == group)
            if not 12 <= region.sum() <= 3500:
                continue
            center = np.median(x[region])
            nearest = sorted((abs(center-other), tag) for tag, other in centers)
            for distance, tag in nearest[:2]:
                if distance <= 22:
                    emit("fragment", region, np.where(region, tag, old))
        for (tag, center), (next_tag, next_center) in zip(centers, centers[1:]):
            if next_center - center < 43:
                mid = (center + next_center)/2
                change = (partition == tag) & (x > mid)
                emit("split", change, np.where(change, next_tag, old))
                change = (partition == next_tag) & (x < mid)
                emit("split", change, np.where(change, tag, old))
            if next_center - center <= 23:
                group = partition == next_tag
                emit("merge", group, np.where(group, tag, old))
        for start in range(1, 6):
            for stop in range(start + 1, 6):
                region = observed & (old >= start) & (old <= stop)
                if not region.any() or not 3 <= anchor - np.max(x[region]) <= 155:
                    continue
                for displacement in (-1, 1):
                    if start + displacement >= 1 and stop + displacement <= 5:
                        emit("sequence", region, np.where(region, old + displacement, old))
    for g in group_centers:
        region = observed & (old == g)
        emit("side", region, old, np.where(region, new_side, side))
    return outputs


def scene(args, case, actor_only):
    root = args.v40 / "global_vertebra/cache/actor"
    path = root / f"{case}.npz"
    data = arrays(path)
    laterality = args.v39 / "coordinator/laterality"
    actor_path = laterality / "actors" / f"{case}.npz"
    if digest(actor_path) != args.side_seal[case]["sha256"]:
        raise ValueError("V39 side hash mismatch")
    side = arrays(actor_path)
    np.testing.assert_array_equal(side["base"], data["side"])
    actions = make_actions(data, side["bilateral_replace"])
    if not actor_only:
        reference, _ = verified_arrays(args.reference / f"{case}.npz", "reference_sha256")
        index = index_for(data["xyz"], reference)
        np.testing.assert_array_equal(index, reference["E0_fixed_index"])
        lumbar = reference["part"] < 3
        _, _, old = score(data, data["levels"], index, reference)
        labels = []
        observed_edge = legacy_anchor_to_world(data["anchor_xyz"].reshape(-1), data["anchor_valid"])
        with np.load(args.v40 / "sacrum_transition/supervision" / f"{case}.npz") as supervision:
            true_edge = float(supervision["landmarks"][0])
        edge_target = float(np.clip((true_edge - observed_edge) / 12., -1., 1.))
        native = reference["E0_reference_level"]
        ownership = np.isin(reference["E0_reference_part"], (0, 1, 2)) & np.isin(native, (1, 2, 3, 4, 5))
        for action in actions:
            _, _, candidate = score(data, action.levels, index, reference, action.side)
            gained = int((lumbar & candidate & ~old).sum())
            damaged = int((lumbar & old & ~candidate).sum())
            adjacent_group = ownership & (data["levels"] == action.candidate)
            association_qualified = adjacent_group.sum() >= 25 and (ownership & (native == 5)).sum() >= 25
            correct_association = (adjacent_group & (native == 5)).sum() > .5 * adjacent_group.sum()
            labels.append((gained, damaged, int(correct_association), association_qualified, edge_target))
        return data, actions, np.asarray(labels), digest(path)
    return data, actions, digest(path)


class Predictor(nn.Module):
    def __init__(self, size, task):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(size, 48), nn.LayerNorm(48), nn.SiLU(),
                                 nn.Linear(48, 24), nn.SiLU(), nn.Linear(24, 2 if task != "association" else 1))

    def forward(self, x):
        return self.net(x)


def batch(packs, mode):
    features, labels = [], []
    for actions, target in packs:
        for action, t in zip(actions, target, strict=True):
            select = action.kind == "anchor" and t[3] if anchor_task(mode) else action.kind != "anchor"
            if select:
                features.append(action.features[:21] if mode == "local_geometry" else action.features)
                labels.append(t)
    if not features:
        raise ValueError("No qualified training or inner-validation examples")
    return torch.from_numpy(np.stack(features)), torch.from_numpy(np.stack(labels)).float()


def estimate(model, x, mode):
    value = model(x)
    if mode == "joint_anchor":
        return torch.stack((value[:,0].sigmoid(),12.*value[:,1].tanh()),dim=1)
    return value.ravel().sigmoid() if mode == "association" else F.softplus(value).expm1()


def fit_model(args, fold, cases, mode):
    seed = SEED + int(fold["name"])
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    x, y = batch([cases[k] for k in fold["train"]], mode)
    xv, yv = batch([cases[k] for k in fold["validation"]], mode)
    model = Predictor(x.shape[1], mode)
    center, scale = x.mean(0), x.std(0).clamp_min(.05)
    x, xv = (x-center)/scale, (xv-center)/scale
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.0001)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, 70, eta_min=.0001)

    def objective(value, target):
        if anchor_task(mode):
            weights = torch.where(target[:, 2] > 0, float((y[:, 2] == 0).sum() / max(1, (y[:, 2] == 1).sum())), 1.)
            bce = F.binary_cross_entropy_with_logits(value[:,0], target[:,2], weight=weights)
            if mode == "association":
                return bce
            qualified = torch.isfinite(target[:,4])
            residual = F.smooth_l1_loss(value[qualified,1].tanh(),target[qualified,4],reduction="sum")
            return bce + .35*residual/qualified.sum().clamp_min(1)
        return F.smooth_l1_loss(F.softplus(value), torch.log1p(target[:, :2]), beta=.5)

    history, updates, best = [], 0, float("inf")
    for epoch in range(1, 71):
        model.train()
        losses, gradients = [], []
        for block in np.array_split(rng.permutation(len(x)), max(1, (len(x)+127)//128)):
            optimizer.zero_grad(set_to_none=True)
            loss = objective(model(x[block]), y[block])
            loss.backward()
            if updates == 0 and any(p.grad is None for p in model.parameters()):
                raise ValueError("Gradient disconnect in learned anatomical correction")
            gradients.append(float(nn.utils.clip_grad_norm_(model.parameters(), 5., error_if_nonfinite=True)))
            optimizer.step()
            losses.append(float(loss.detach()))
            updates += 1
        model.eval()
        with torch.no_grad():
            error = float(objective(model(xv), yv))
        history.append(dict(epoch=epoch, training_loss=float(np.mean(losses)), validation_loss=error,
                            lr=schedule.get_last_lr()[0], gradient_max=max(gradients), updates=updates))
        if error < best:
            best, selected = error, epoch
            state = {k: v.detach().clone() for k,v in model.state_dict().items()}
        schedule.step()
        if epoch-selected >= 12:
            break
    model.load_state_dict(state)
    out = args.output / mode / str(fold["name"])
    out.mkdir(parents=True, exist_ok=True)
    model_file = out / "fit.pt"
    torch.save(dict(state=state, center=center, scale=scale), model_file)
    csv_out(out / "curves.csv", history)
    json_out(out / "fit.json", dict(split=fold, seed=seed, selected_epoch=selected,
             updates=updates, checkpoint_sha256=digest(model_file), train_rows=len(x), validation_rows=len(xv),
             training_positive=int(y[:,2].sum()) if anchor_task(mode) else None,
             validation_positive=int(yv[:,2].sum()) if anchor_task(mode) else None,
             parameter_count=sum(p.numel() for p in model.parameters()), lr=.001, weight_decay=.0001))
    print("ANATOMICAL",mode,fold["name"],len(x),len(xv),selected,updates,flush=True)
    return model.eval(), center, scale


@torch.no_grad()
def choose(data, actions, fitted, mode):
    model, center, scale = fitted
    current, side = data["levels"].copy(), data["side"].copy()
    eligible = [a for a in actions if (a.kind == "anchor") == anchor_task(mode)]
    edge = legacy_anchor_to_world(data["anchor_xyz"].reshape(-1), data["anchor_valid"])
    edge = float(edge) if np.isfinite(edge) else None
    if not eligible:
        return current, side, None, 0, edge
    features = torch.from_numpy(np.stack([a.features[:21] if mode=="local_geometry" else a.features for a in eligible]))
    p = estimate(model, (features-center)/scale, mode).numpy()
    if anchor_task(mode):
        confidence = p if mode == "association" else p[:,0]
        top = int(confidence.argmax())
        a = eligible[top]
        if confidence[top] < .5:
            return current, side, None, 0, edge
        if mode == "joint_anchor":
            shifted = edge + float(p[top,1])
            group = np.where((data["part"]<3) & (current>0), current, -1)
            order = {int(k):-int(k) for k in np.unique(group[group>=0])}
            center = float(np.median(data["xyz"][group==a.candidate,0]))
            levels, found, status = associate(data["xyz"],group,order,dict(edge=shifted,adjacent=center))
            if found != a.candidate or not status.startswith("numbered"):
                return current, side, None, 0, edge
            return levels, side, found, int((current!=levels).any()), shifted
        return a.levels, side, a.candidate, int(a.mask.any()), edge
    used = np.zeros(len(current), dtype=bool)
    utility = p[:, 0] - 2*p[:, 1]
    count = 0
    for idx in np.argsort(-utility, kind="stable"):
        a = eligible[idx]
        if utility[idx] < 1. or np.any(a.mask & used):
            continue
        current[a.mask] = a.levels[a.mask]
        side[a.mask] = a.side[a.mask]
        used |= a.mask
        count += 1
    return current, side, None, count, edge


def score_fold(args):
    folds = canonical_folds(args.v40 / "global_vertebra/cache/folds.json")
    all_cases = sorted({c for f in folds for c in f["test"]})
    test = {}
    for fold in folds:
        training = {}
        for case in fold["train"] + fold["validation"]:
            _, actions, y, _ = scene(args, case, actor_only=False)
            training[case] = actions, y
        fitted = {mode:fit_model(args, fold, training, mode)
                  for mode in MODES}
        for case in fold["test"]:
            data, actions, sha = scene(args, case, actor_only=True)
            archive, receipt = {}, {}
            for mode, model in fitted.items():
                level, side, selected, operations, edge = choose(data, actions, model, mode)
                archive[mode+"_level"] = level
                archive[mode+"_side"] = side
                receipt[mode] = dict(selected_group=selected, operations=operations, measured_anchor=edge,
                                     checkpoint_sha256=digest(args.output / mode / str(fold["name"]) / "fit.pt"))
            path = args.output / "held" / f"{case}.npz"
            path.parent.mkdir(exist_ok=True)
            np.savez_compressed(path, **archive)
            test[case] = dict(actor_sha256=sha, path=str(path), prediction_sha256=digest(path), modes=receipt)
    assert sorted(test) == all_cases
    json_out(args.output / "actor.json", test)


def historical(args, case, data, reference, index):
    # Evaluate prior proposals against identical masks and exactly reproduce their historical corrections.
    revision_path = args.v40 / "integration_revision"
    c2r_path = revision_path / "actor" / f"{case}.npz"
    if args.v40_seal[case]["output_sha256"] != digest(c2r_path):
        raise ValueError("Prior C2R actor output changed")
    v40 = arrays(c2r_path)["E4_c2r_centers_fallback"]
    prior = dict(v40_c2r=score(data,v40,index,reference)[2])
    group, order = author_groups(dict(levels=data["levels"][None], part=data["part"]))
    residual, _, status = associate(data["xyz"],group,order,args.residual[case])
    prior["v40_residual"] = score(data,residual if status.startswith("numbered") else data["levels"],index,reference)[2]
    src = args.v39 / "coordinator/laterality/actors" / f"{case}.npz"
    side = arrays(src)["bilateral_replace"]
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "stage1_v39/reconstruction"))
    from integration import local_overlay

    added_dir = args.archive / "pipeline/E4" / case
    added_path = added_dir / "prediction.npz"
    if digest(added_path) != sealed(added_dir / "actor.json")["sha256"]:
        raise ValueError("E4 prior archive changed")
    added = arrays(added_path)["xyz_mm"]
    n = len(data["xyz"])
    np.testing.assert_array_equal(added[:n],data["xyz"])
    overlay,_ = local_overlay(dict(xyz_mm=data["xyz"], semantic=data["part"], level=data["levels"], side=side),added[n:])
    prior["v39"] = score({"part":overlay["semantic"], "side":overlay["side"]}, overlay["level"],
                          index_for(overlay["xyz_mm"],reference),reference)[2]
    return prior


def evaluate(args):
    test = json.loads((args.output / "actor.json").read_text())
    args.v40_seal = json.loads((args.v40 / "integration_revision/actor_seal.json").read_text())
    args.residual = json.loads((args.v40 / "sacrum_transition/residual/actor.json").read_text())
    paths = sealed(args.shared / "sonogym-v34/repair/actor_seal.json")["maps"]
    rows, safeguards = [], []
    intersections = defaultdict(int)
    for case, receipt in sorted(test.items()):
        data, _, got = scene(args, case, actor_only=True)
        if receipt["actor_sha256"] != got or digest(receipt["path"]) != receipt["prediction_sha256"]:
            raise ValueError("Held predictions are unsealed")
        refs, meta = verified_arrays(args.reference / f"{case}.npz", "reference_sha256")
        index = index_for(data["xyz"], refs)
        np.testing.assert_array_equal(index, refs["E0_fixed_index"])
        lv = data["levels"]
        lum = refs["part"] < 3
        seen, _, old = score(data,lv,index,refs)
        history = historical(args, case, data, refs, index)
        gains = {name: (mask & lum & ~old) for name,mask in history.items()}
        pair = list(gains)
        for i, name in enumerate(pair):
            intersections[name] += int(gains[name].sum())
            for other in pair[i+1:]:
                intersections[name+" & "+other] += int((gains[name]&gains[other]).sum())
        intersections["triple"] += int(np.logical_and.reduce(list(gains.values())).sum())
        intersections["union"] += int(np.logical_or.reduce(list(gains.values())).sum())
        predictions = arrays(receipt["path"])
        native_level = refs["E0_reference_level"]
        native = (refs["E0_reference_part"] < 3) & np.isin(native_level,(1,2,3,4,5))
        with np.load(args.v40 / "sacrum_transition/supervision" / f"{case}.npz") as labels:
            edge = labels["landmarks"][0]
        folder = Path(paths[case]).parents[1].name
        comparators = []
        for baseline in BASELINES:
            prev, card = verified_arrays(args.shared / "sonogym-v32" / "inventory" / folder / case / f"{baseline}.npz")
            support, _, correct = score(prev, prev["levels"][0], index_for(prev["xyz_mm"], refs), refs)
            comparators.append((baseline, support, correct, old_position(card)))
        old_edge = legacy_anchor_to_world(data["anchor_xyz"].reshape(-1),data["anchor_valid"])
        old_edge = old_edge if np.isfinite(old_edge) else None
        for mode in ("V34", *receipt["modes"]):
            current = lv if mode == "V34" else predictions[mode+"_level"]
            side = data["side"] if mode == "V34" else predictions[mode+"_side"]
            info = receipt["modes"].get(mode,{})
            selected = 5 if mode == "V34" else info.get("selected_group")
            native_group = (lv == selected) & native if selected is not None else np.zeros(len(lv),bool)
            _, fields, good = score(data,current,index,refs,side)
            rows.append(dict(anatomy=case,mode=mode,den=int(lum.sum()),full_den=len(lum),full=int(good.sum()),
                joint=int((good&lum).sum()),matched=int((seen&lum).sum()),level_correct=int((fields[1]&lum).sum()),
                gained=int((~old&good&lum).sum()),damaged=int((old&~good&lum).sum()),
                native_level_correct=int((native & (current == native_level)).sum()),native_level_den=int(native.sum()),
                abstention_bins=int((lum & seen & (current[index.clip(min=0)]<=0)).sum()),
                operations=info.get("operations",0), selected_group=selected,
                qualified_adjacency=int((native & (native_level==5)).sum()>=25),
                correct_adjacency=int(native_group.sum()>=25 and (native_group & (native_level==5)).sum()>.5*native_group.sum()),
                anchor_target_qualified=False, anchor_error_mm=None, adjacent_target_qualified=False,
                adjacent_error_mm=None, transition_target_qualified=False, transition_error_mm=None))
            for name, support, correctness, legacy in comparators:
                record = preservation(good, seen, correctness, support, lum, anchor_preserved(info.get("measured_anchor",old_edge), legacy, edge))
                for scope in ("lumbar","full"):
                    safeguards.append(dict(anatomy=case, cohort=meta["cohort"], mode=mode, comparator=name,
                                           domain=scope, anchor_ok=record["anchor_ok"], **record[scope]))
    csv_out(args.output/"per_anatomy.csv",rows)
    csv_out(args.output/"preservation.csv",safeguards)
    json_out(args.output/"historical_overlap.json",intersections)
    joint=summarize(rows,"V34","mode")
    json_out(args.output/"summary.json",joint)
    print({k:v["joint"] for k,v in joint.items()},dict(intersections),flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase",choices=("fit","score"))
    for argument in ("v40","v39","shared","reference","archive","output"):
        parser.add_argument("--"+argument,type=Path,required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    args.output.mkdir(parents=True,exist_ok=True)
    args.side_seal = sealed(args.v39 / "coordinator/laterality/actor_seal.json")
    {"fit":score_fold,"score":evaluate}[args.phase](args)


if __name__ == "__main__":
    main()
