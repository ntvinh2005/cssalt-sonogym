"""One split-compatible pilot of compact hierarchy heads on frozen E3 features."""

import argparse
from collections import defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np
import torch
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import adjusted_rand_score
from torch import nn
from torch.nn import functional as F

from run_stage1_confirmation import file_sha256, read_json
from .stage1_landmark_v6_data import check, sealed
from .stage1_landmark_v11_model import geometry
from .stage1_landmark_v17_data import paths
from .stage1_landmark_v19_evaluate import write_csv
from .stage1_landmark_v26 import network, targets
from .stage1_landmark_v29_evaluate import reference
from .stage1_landmark_v29_metrics import compare_fixed, fields
from .stage1_landmark_v30_graph import qualified_nodes
from .stage1_landmark_v31_evaluate import fixed_index
from .stage1_landmark_v31_train import initialization
from .stage1_landmark_v32_oracle import scores_against
from .stage1_landmark_v34_repair import read_map
from .stage1_landmark_v37_audit import (SPEC, apply_levels, component_slots, decode, e2_routes,
                                          pairing_summary)
from .stage1_landmark_v81_data import receipt
from .stage1_landmark_v92_evaluate import npz
from .stage1_landmark_v151 import load_stage
from .stage1_model_c_v35_evaluate import load_benchmark


DIMS = {"B2": 8, "B3": 1, "B4": 3, "B3_geometry": 1, "B4_geometry": 3}
SCALE_MM = 24.


class Head(nn.Sequential):
    def __init__(self, width, dimension):
        super().__init__(nn.Linear(width, 32), nn.GELU(), nn.Linear(32, dimension))


def coordinate(xyz):
    result = xyz.copy()
    result[:, 0] *= -1
    return result


def centers(xyz, owner, part, family_balanced):
    result = {}
    for group in np.unique(owner[(owner >= 1) & (owner <= 5)]):
        ids = owner == group
        families = [np.median(xyz[ids & (part == p)], axis=0) for p in (0, 1, 2) if np.any(ids & (part == p))]
        result[int(group)] = np.median(families, axis=0) if family_balanced and families else np.median(xyz[ids], axis=0)
    return result


def prepare(root, parent, v17, fold, sid, role, encoder, device):
    cloud = paths(root, v17, fold, sid, "D1")
    check(cloud / "A_fused.npz", sealed(cloud / "actor.json")["files"]["A_fused.npz"])
    xyz = npz(cloud / "A_fused.npz")["xyz_mm"]
    coord = coordinate(xyz).astype(np.float32)
    inp = geometry(xyz, device)
    with torch.inference_mode():
        shared = encoder.r2.features(*inp).cpu().numpy()
    relative = (coord - np.median(coord, axis=0)) / SCALE_MM
    x = np.concatenate((shared, relative), axis=1)
    item = {"xyz": xyz, "coord": coord, "features": torch.as_tensor(x, device=device),
            "geometry": torch.as_tensor(relative, device=device)}
    if role == "fit":
        label, _ = targets(v17, fold, sid, "D1", cloud)
        item.update(target=label, valid=np.flatnonzero(np.isin(label["owner"], range(1, 6))))
        return item
    path = parent / "sonogym-v31" / "actors" / role / fold / sid / "B0-12.npz"
    stamp = sealed(path.with_suffix(".json"))
    check(path, stamp["arrays"])
    stage = npz(path)
    src = Path(stamp["actor_source"])
    check(src / "actor.json", stamp["actor_sha256"])
    card = sealed(src / "actor.json")
    check(src / "prediction.npz", card["sha256"])
    pred = npz(src / "prediction.npz")
    np.testing.assert_array_equal(pred["xyz_mm"], xyz)
    np.testing.assert_array_equal(stage["member"], pred["membership"])
    np.testing.assert_array_equal(stage["vertex_index"], pred["vertex_index"])
    item.update(pred=pred, side=stage["S1"], card=card, lineage={"s1": stamp["arrays"],
                "actor": stamp["actor_sha256"], "upstream_prediction": card["sha256"]})
    return item


def evaluation_target(root, v17, fold, sid, role, scene):
    pred = scene["pred"]
    if role == "inner":
        target, _ = targets(v17, fold, sid, "D1", Path(scene["card"]["reconstruction_dir"]))
    else:
        fixed, _ = reference(v17, sid)
        target = {key: fixed[f"E3_reference_{field}"] for key, field in
                  (("owner", "level"), ("part", "part"), ("side", "side"))}
        target["vertex_index"] = fixed["E3_vertex_index"]
    np.testing.assert_array_equal(pred["vertex_index"], target["vertex_index"])
    return target


def draw(scene, rng, max_points):
    owner, part = (scene["target"][k] for k in ("owner", "part"))
    groups = np.unique(owner[scene["valid"]])
    blocks = []
    for g in groups:
        candidates = scene["valid"][owner[scene["valid"]] == g]
        labels = np.unique(part[candidates])
        quota = max(1, max_points // (len(groups) * len(labels)))
        for family in labels:
            ids = candidates[part[candidates] == family]
            blocks.append(rng.choice(ids, size=min(quota, len(ids)), replace=False))
    return rng.permutation(np.concatenate(blocks))


def embedding_loss(v, owner, part, points, rng, cfg):
    group = torch.as_tensor(owner, device=v.device)
    values = np.unique(owner)
    proto = torch.stack([v[group == g].mean(dim=0) for g in values])
    pull = torch.stack([((v[group == g] - p)**2).sum(dim=1).mean() for g, p in zip(values, proto)]).mean()
    d = torch.pdist(proto)
    push = F.relu(cfg["embedding_margin"] - d).square().mean() if len(d) else pull * 0
    positives, negatives = [], []
    for i in range(len(points)):
        same = (owner == owner[i]) & (part != part[i]) & np.isin(part, (0, 1, 2))
        adjacent = (np.abs(owner.astype(int) - int(owner[i])) == 1) & np.isin(part, (0, 1, 2))
        pos = np.flatnonzero(same & (np.linalg.norm(points - points[i], axis=1) >= cfg["component_radius_mm"]))
        neg = np.flatnonzero(adjacent)
        if len(pos) and 0 <= int(part[i]) <= 2:
            positives.append((i, int(rng.choice(pos))))
        if len(neg) and 0 <= int(part[i]) <= 2:
            nearest = neg[np.argsort(np.linalg.norm(points[neg] - points[i], axis=1))[:4]]
            negatives.append((i, int(rng.choice(nearest))))

    def distances(pairs):
        a, b = np.asarray(pairs).T
        return torch.linalg.vector_norm(v[a] - v[b], dim=1)

    cross = distances(positives).square().mean() if positives else pull * 0
    hard = F.relu(cfg["embedding_margin"] - distances(negatives)).square().mean() if negatives else pull * 0
    return pull + push + .5 * (cross + hard), positives, negatives


def train_head(arm, scenes, cfg, seed, steps, device):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    source = "geometry" if arm.endswith("_geometry") else "features"
    width = next(iter(scenes.values()))[source].shape[1]
    model = Head(width, DIMS[arm]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["learning_rate"])
    exposure, seen_pairs = defaultdict(set), set()
    logs = []
    fit = list(scenes)
    for step in range(1, steps + 1):
        case = fit[(step - 1) % len(fit)]
        scene = scenes[case]
        idx = draw(scene, rng, cfg["points_per_update"])
        pred = model(scene[source][idx])
        owner, part = (scene["target"][k][idx] for k in ("owner", "part"))
        exposure[case].update(idx.tolist())
        observed_pairs = []
        positives = negatives = []
        if arm == "B2":
            loss, positives, negatives = embedding_loss(pred, owner, part, scene["coord"][idx], rng, cfg)
            for sign, pairs in ((1, positives), (0, negatives)):
                observed_pairs.extend((case, int(idx[i]), int(idx[j]), sign) for i, j in pairs)
            seen_pairs.update(observed_pairs)
        else:
            target = np.asarray([scene["center"][int(g)] for g in owner]) - scene["coord"][idx]
            values = F.smooth_l1_loss(pred, torch.as_tensor(target[:, :DIMS[arm]] / SCALE_MM,
                                                          dtype=pred.dtype, device=device), reduction="none").mean(dim=1)
            loss = torch.stack([values[owner == g].mean() for g in np.unique(owner)]).mean()
        if not torch.isfinite(loss):
            raise RuntimeError("Nonfinite hierarchical loss")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        grad = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 5))
        if not np.isfinite(grad) or step == 1 and grad == 0:
            raise RuntimeError("Invalid first update or nonfinite model gradient")
        optimizer.step()
        logs.append({"arm": arm, "step": step, "loss": float(loss.detach()), "gradient": grad,
                     "points": len(idx), "positive_draws": len(positives), "negative_draws": len(negatives),
                     "anatomy": case})
        if step in (steps // 2, steps):
            yield step, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}, list(logs), {
                "unique_observations": sum(map(len, exposure.values())), "anatomies": len(exposure),
                "independent_owner_events": sum(len(set(scenes[i]["target"]["owner"][list(v)])) for i, v in exposure.items()),
                "unique_directed_positive_pairs": sum(pair[-1] == 1 for pair in seen_pairs),
                "unique_directed_negative_pairs": sum(pair[-1] == 0 for pair in seen_pairs)}


def instance_quality(predicted, true, threshold_mask):
    ids = threshold_mask & np.isin(true, range(1, 6))
    pred = predicted[ids]
    true = true[ids]
    pv = np.unique(pred[pred >= 0])
    tv = np.unique(true)
    counts = np.asarray([[(np.count_nonzero((pred == p) & (true == t))) for t in tv] for p in pv],
                        dtype=int).reshape(len(pv), len(tv))
    union = np.asarray([(pred == p).sum() for p in pv])[:, None] + np.asarray([(true == t).sum() for t in tv])[None, :] - counts
    iou = np.divide(counts, union, out=np.zeros_like(counts, dtype=float), where=union > 0)
    x, y = linear_sum_assignment(iou, maximize=True)
    vals = iou[x, y]
    good = vals >= .50
    return {"predicted": len(pv), "truth": len(tv), "iou50": int(good.sum()), "iou75": int((vals >= .75).sum()),
            "mean_matched_iou": float(vals.mean()) if len(vals) else 0.,
            "precision50": float(good.sum() / len(pv)) if len(pv) else 0.,
            "recall50": float(good.sum() / len(tv)) if len(tv) else 0.,
            "f1_50": float(2 * good.sum() / max(len(tv) + len(pv), 1)),
            "pq50": float(2 * vals[good].sum() / max(len(tv) + len(pv), 1)),
            "ari": adjusted_rand_score(true, pred) if len(true) else None,
            "unassigned": int((pred < 0).sum()), "qualified": len(pred),
            "merges": int(((counts >= 6).sum(axis=1) > 1).sum()),
            "fragments": int(((counts >= 6).sum(axis=0) > 1).sum())}


def descriptor(arm, scene, state, offsets):
    if arm == "B1":
        return scene["coord"][:, :1] + np.asarray([offsets.get(int(p), 0.) for p in scene["pred"]["semantic"]])[:, None]
    src = scene["geometry" if arm.endswith("_geometry") else "features"]
    head = Head(src.shape[1], DIMS[arm]).to(src.device)
    head.load_state_dict(state)
    with torch.inference_mode():
        v = head(src).cpu().numpy()
    return v if arm == "B2" else scene["coord"][:, :v.shape[1]] + SCALE_MM * v


def partition(scene, arm, vector, threshold):
    card, p = scene["card"], scene["pred"]
    nodes = {r["id"]: r for r in card["nodes"]}
    ids = list(nodes)
    levels = p["level"]
    if arm == "B0":
        grouping, _ = e2_routes(card, ids)
        remap, counter = {}, 0
        for component in grouping:
            slots = {}
            for key, value in sorted(component.items()):
                if value not in slots:
                    slots[value] = counter
                    counter += 1
                remap[key] = slots[value]
        return remap, levels, {}
    med = {i: np.median(vector[nodes[i]["vertices"]], axis=0) for i in ids}
    if len(ids) == 1:
        remap = dict.fromkeys(ids, 0)
    elif len(ids) > 1:
        grouping = fcluster(linkage(np.array([med[i] for i in ids]), method="complete"), threshold, criterion="distance")
        remap = {i: int(g) for i, g in zip(ids, grouping)}
    else:
        remap = {}
    if arm == "B2":
        ordered_nodes = nodes
    else:
        ordered_nodes = {i: {**nodes[i], "s_common": float(med[i][0])} for i in ids}
    prior = scene["prior"]
    slots = component_slots(ordered_nodes, remap, prior["prior"]["spacing"])
    absolute, _ = decode([slots], ordered_nodes, prior, card["numbering"]["anchor"], scene["cfg"]["graph"])
    level = apply_levels(levels, {i: nodes[i]["vertices"] for i in ids}, absolute)
    return remap, level, absolute


def eval_arm(arm, scene, target, vector, threshold, sid, role):
    memberships, level, absolute = partition(scene, arm, vector, threshold)
    xyz, pred, card = (scene[k] for k in ("xyz", "pred", "card"))
    for_group = np.full(len(xyz), -1, dtype=np.int32)
    for group, label in memberships.items():
        for_group[pred["membership"] == group] = label
    result = instance_quality(for_group, target["owner"], np.ones(len(xyz), bool))
    result["sacrum_contamination"] = int(((for_group >= 0) & (target["part"] == 3)).sum())
    result.update(arm=arm, anatomy=sid, scope=role, threshold=threshold, absolute_clusters=len(absolute))
    owner, _ = qualified_nodes(card, target["part"], target["owner"], target["side"], scene["cfg"]["qualification"])
    node = {r["id"]: r for r in card["nodes"]}
    med = {i: np.median(vector[node[i]["vertices"]], axis=0) for i in owner}
    points = {i: np.median(xyz[node[i]["vertices"]], axis=0) for i in owner}
    probability = card["probabilities"].get("E2_only", card["probabilities"].get("learned"))
    edges = {tuple(sorted(e)): v[4] for e, v in zip(card["edges"], probability, strict=True)}
    rows = []
    for i, j in combinations(sorted(owner), 2):
        p, q = sorted((node[i]["part"], node[j]["part"]))
        if p == q or abs(owner[i] - owner[j]) > 1:
            continue
        distance = float(np.linalg.norm(points[i] - points[j]))
        rows.append({"anatomy": sid, "representation": f"{arm}_{role}", "a": i, "b": j, "part_pair": f"{p}-{q}",
                     "same": int(owner[i] == owner[j]), "distance_mm": distance,
                     "longitudinal_mm": abs(float(node[i]["s_common"] - node[j]["s_common"])),
                     "embedding_distance": float(np.linalg.norm(med[i] - med[j])),
                     "e2_same": edges.get((i, j)), "group_association": int(i in memberships and j in memberships and
                                                                          memberships[i] == memberships[j])})
    if arm.startswith(("B3", "B4")):
        center = centers(scene["coord"], target["owner"], target["part"], scene["center_family_balanced"])
        j = np.flatnonzero(np.isin(target["owner"], list(center)))
        q = vector[j]
        truth = np.array([center[int(o)] for o in target["owner"][j]])[:, :vector.shape[1]]
        error = np.linalg.norm(q - truth, axis=1)
        result["center_median_error_mm"] = float(np.median(error)) if len(error) else None
        result["center_mean_error_mm"] = float(np.mean(error)) if len(error) else None
        dispersion = {g: np.median(np.linalg.norm(points - np.median(points, axis=0), axis=1))
                      for g in center if len(points := q[target["owner"][j] == g])}
        result["vote_dispersion_mm"] = float(np.mean(list(dispersion.values()))) if dispersion else None
    return result, rows, for_group, level


def fixed_score(scene, level, fixed, baselines):
    pred, side = scene["pred"], scene["side"]
    index = fixed_index(scene["xyz"], fixed)
    seen, _, _, fields_ok, lum, joint = compare_fixed(index, fields(pred["semantic"], level, side), fixed)
    result = {"lumbar_den": int(lum.sum()), "full_den": len(lum), "joint": int((joint & lum).sum()),
              "full_joint": int(joint.sum()), "level": int((fields_ok[:, 1] & lum).sum())}
    for name, (mask, coverage) in baselines.items():
        for k, values in scores_against(joint, seen, mask, coverage, lum).items():
            result.update({f"{name}_{k}_{key}": val for key, val in values.items()})
    return result


def threshold_candidates(arm, cfg):
    return cfg["embedding_thresholds"] if arm == "B2" else cfg["longitudinal_thresholds"] if arm.startswith(("B1", "B3")) else cfg["vote_3d_thresholds"]


def choose_device(encoder, device):
    return encoder.eval().to(device).requires_grad_(False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("archive", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    cfg = read_json(SPEC)
    out, parent = args.out, args.out.parent
    out.mkdir(parents=True, exist_ok=True)
    gate = sealed(out / "audit" / "gate.json")
    if not gate["grouping_screen"]:
        raise RuntimeError("Measured-anchor grouping screen did not pass")
    device = "cuda"
    torch.set_num_threads(4)
    v17 = args.root / cfg["v17"]
    fold = cfg["pilot_fold"]
    split = sealed(v17 / "plan.json")["splits"][fold]
    info = initialization(out, fold)
    encoder = choose_device(network(info["path"], info["sha256"], device), device)
    fit = {sid: prepare(args.root, parent, v17, fold, sid, "fit", encoder, device) for sid in split["fit"]}
    import csv

    stability = list(csv.DictReader((out / "audit" / "target_stability.csv").open()))
    stable = sorted((float(np.median([float(r[k]) for r in stability])), k) for k in ("robust_median_mm", "family_balanced_mm"))[0]
    family_balanced = stable[1] == "family_balanced_mm"
    bias = defaultdict(list)
    for scene in fit.values():
        y = scene["target"]
        scene["center"] = centers(scene["coord"], y["owner"], y["part"], family_balanced)
        for group, center in scene["center"].items():
            for part in range(3):
                ids = (y["owner"] == group) & (y["part"] == part)
                if ids.sum() >= cfg["minimum_family_points"]:
                    bias[part].append(float(center[0] - np.median(scene["coord"][ids, 0])))
    offsets = {p: float(np.median(v)) for p, v in bias.items()}
    prior = load_stage(args.root, fold)[4]["prior"]

    def load_roles(role):
        return {sid: {**prepare(args.root, parent, v17, fold, sid, role, encoder, device),
                      "prior": prior, "cfg": cfg, "center_family_balanced": family_balanced} for sid in split[role]}

    inner = load_roles("inner")
    inner_targets = {sid: evaluation_target(args.root, v17, fold, sid, "inner", s) for sid, s in inner.items()}
    pilot = out / "pilot"
    (pilot / "checkpoints").mkdir(parents=True, exist_ok=True)
    (pilot / "predictions").mkdir(exist_ok=True)
    trace, tuning, receipts, overfit, picks = [], [], {}, {}, {}
    for arm in ("B0", "B1", *DIMS):
        if arm in DIMS:
            one = {next(iter(fit)): next(iter(fit.values()))}
            _, _, debug, rec = list(train_head(arm, one, cfg, cfg["seed"], 32, device))[-1]
            overfit[arm] = {"first_8_mean": float(np.mean([r["loss"] for r in debug[:8]])),
                            "last_8_mean": float(np.mean([r["loss"] for r in debug[-8:]])), **rec}
            candidates = list(train_head(arm, fit, cfg, cfg["seed"], cfg["updates"], device))
            trace.extend(candidates[-1][2])
        else:
            candidates = [(0, None, [], {})]
        schemes = []
        for step, state, _, exposure in candidates:
            vectors = {}
            for sid, scene in inner.items():
                vectors[sid] = scene["pred"]["embedding"] if arm == "B0" else descriptor(arm, scene, state, offsets)
            for cut in [0.] if arm == "B0" else threshold_candidates(arm, cfg):
                values = []
                for sid, scene in inner.items():
                    row, _, _, _ = eval_arm(arm, scene, inner_targets[sid], vectors[sid], cut, sid, "inner")
                    tuning.append({**row, "step": step})
                    values.append(row)
                rank = (np.mean([v["f1_50"] for v in values]), np.mean([v["pq50"] for v in values]), -step, -cut)
                schemes.append((rank, state, cut, step, exposure))
        rank, saved, cut, step, exposure = max(schemes, key=lambda x: x[0])
        checksum = None
        if saved is not None:
            path = pilot / "checkpoints" / f"{arm}.pt"
            torch.save(saved, path)
            checksum = file_sha256(path)
        picks[arm] = (saved, cut)
        receipts[arm] = {"updates": cfg["updates"] if arm in DIMS else 0, "selected_step": step, "threshold": cut,
                         "checkpoint_sha256": checksum, "inner_mean_f1": float(rank[0]),
                         "inner_mean_pq": float(rank[1]), "selected_exposure": exposure,
                         "executed_exposure": candidates[-1][3]}
    release = max(receipts, key=lambda a: (receipts[a]["inner_mean_f1"], receipts[a]["inner_mean_pq"]))
    # Exact V34 is an alternate representation. E3 pilot changes stay in the research output.
    receipt(pilot / "selection_lock.json", {"selected": release, "arms": receipts, "center": stable, "fixed_offsets_mm": offsets,
            "E3": info, "split": split, "overfit": overfit, "safeguarded_emission": "Exact V34",
            "reason": "E3 output uses different measured geometry, part, side and instance labels from V34. "
                      "The pilot freezes those fields on E3 and does not authorize cross-reconstruction map transfer."})
    write_csv(pilot / "inner_grid.csv", tuning)
    write_csv(pilot / "training_trace.csv", trace)
    held = load_roles("held")
    records, differences, pairs, seals = [], [], [], {}
    for scope, cohort, truth in (("inner", inner, inner_targets), ("held", held, None)):
        for sid, scene in cohort.items():
            emissions = {}
            for arm, (state, cut) in picks.items():
                vector = scene["pred"]["embedding"] if arm == "B0" else descriptor(arm, scene, state, offsets)
                remap, level, _ = partition(scene, arm, vector, cut)
                emissions[f"{arm}_vector"] = vector
                emissions[f"{arm}_level"] = level
                emissions[f"{arm}_groups"] = np.array([remap.get(int(i), -1) for i in scene["pred"]["membership"]])
            path = pilot / "predictions" / f"{scope}-{sid}.npz"
            np.savez_compressed(path, xyz_mm=scene["xyz"], part=scene["pred"]["semantic"],
                                side=scene["side"], vertex=scene["pred"]["vertex_index"],
                                membership=scene["pred"]["membership"], **emissions)
            seals[sid] = {"prediction": file_sha256(path), **scene["lineage"]}
    receipt(pilot / "predictions_lock.json", seals)
    for scope, cohort, truth in (("inner", inner, inner_targets), ("held", held, None)):
        for sid, scene in cohort.items():
            target = truth[sid] if truth is not None else evaluation_target(args.root, v17, fold, sid, scope, scene)
            fixed, _ = reference(v17, sid)
            emissions = npz(pilot / "predictions" / f"{scope}-{sid}.npz")
            b = scene["pred"]
            base_ix = fixed_index(scene["xyz"], fixed)
            seen, _, _, _, _, mask = compare_fixed(base_ix, fields(b["semantic"], b["level"], scene["side"]), fixed)
            baselines = {"B0": (mask, seen)}
            original, incumbent, _ = load_benchmark(args.archive, sid)
            legacy, _ = read_map(next((parent / "sonogym-v32" / "inventory").glob(f"*/{sid}/E0-original.npz")))
            official, _ = read_map(next((parent / "sonogym-v32" / "inventory").glob(f"*/{sid}/Official-original.npz")))
            for name, data in (("V34", incumbent), ("E0_S1", original), ("E0", legacy), ("R2_G0", official)):
                ix = fixed_index(data["xyz_mm"], fixed)
                seen, _, _, _, lum, mask = compare_fixed(ix, fields(data["part"], data["levels"][0], data["side"]), fixed)
                baselines[name] = (mask, seen)
            for arm, (_, cut) in picks.items():
                row, pp, groups, level = eval_arm(arm, scene, target, emissions[f"{arm}_vector"], cut, sid, scope)
                np.testing.assert_array_equal(level, emissions[f"{arm}_level"])
                np.testing.assert_array_equal(groups, emissions[f"{arm}_groups"])
                records.append(row)
                pairs.extend(pp)
                differences.append({"scope": scope, "anatomy": sid, "arm": arm,
                                    **fixed_score(scene, level, fixed, baselines)})
            differences.append({"scope": scope, "anatomy": sid, "arm": "V34",
                                "lumbar_den": int(lum.sum()), "full_den": len(lum),
                                "joint": int((baselines["V34"][0] & lum).sum()), "full_joint": int(baselines["V34"][0].sum())})
    write_csv(pilot / "grouping.csv", records)
    write_csv(pilot / "pair_predictions.csv", pairs)
    write_csv(pilot / "pairs_summary.csv", pairing_summary(pairs))
    write_csv(pilot / "fixed_output.csv", differences)


if __name__ == "__main__":
    main()
