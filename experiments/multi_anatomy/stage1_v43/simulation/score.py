"""Produce label-isolated SonoFormer observations and score the frozen V34 domain."""

import argparse
from collections import defaultdict
import inspect
import os
import csv
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
import torch

from experiments.multi_anatomy.stage1_v39.structure.archives import (
    arrays, digest, index_for, preservation, score, sealed, verified, verified_arrays,
)
from experiments.multi_anatomy.stage1_v42.lineage.reconstruct import write
from workflows.multi_anatomy.stage1_multilane_clouds import fuse

from ..hybrid import losses, model as hybrid_model, pool
from ..hybrid.model import SonoFormer, WideSurfaceUNet, readout
from ..simulation_data.bank import Bank, FOLD_SHA256, SCRATCH_SHA256


PROTOCOL = Path("experiments/multi_anatomy/stage1_v43/coordinator/protocol.json")
V34_SEAL = "ce6dedebd4a4ff5e1df8b8eaf9e22375d0a281147c325bf109a6d1c45b46bfaa"
HISTORY = ("E0-S1", "E0-original", "Official-original")
VOXEL_MM = 1.5
THRESHOLD = .45
NO_SURFACE = 255
BAND_MM = 3.
STEP_MM = 28.
MIN_GROUP = 12


def cover(bank, case):
    """Emit each acquired frame exactly once while retaining 12+4 input context."""
    done = np.zeros(bank.frame_count(case), dtype=bool)
    while not done.all():
        center = np.flatnonzero(~done)[0]
        local = bank.context_indices(case, center, local=12, overview=0)
        window = bank.context_indices(case, center, local=12, overview=4)
        if center not in local:
            # Identical recorded poses can tie. Give the current observed frame
            # its local slot without constructing a fabricated displacement.
            spare = local[-1]
            local = np.sort(np.r_[local[:-1], center])
            if center not in window:
                window = np.sort(np.r_[window[window != spare], center])
        emitted = local[~done[local]]
        done[emitted] = True
        yield window, np.searchsorted(window, emitted), emitted


def unit(vector):
    length = np.linalg.norm(vector)
    if not np.isfinite(length) or length < 1e-8:
        raise ValueError("Measured probe basis is degenerate")
    return vector / length


def measured_frame(pose):
    """Use the oriented simulator probe axes and aggregate only observed poses."""
    origin = np.median(pose["origin"], axis=0)
    average = np.mean(pose["basis"], axis=0)
    cranial = unit(average[:, 0])
    right = unit(average[:, 1] - cranial * np.dot(cranial, average[:, 1]))
    posterior = -np.cross(cranial, right)
    if np.dot(posterior, -average[:, 2]) <= 0:
        posterior = -posterior
    return origin, np.column_stack((cranial, right, posterior))


def connected_labels(xyz, radius):
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import connected_components

    tree = cKDTree(xyz)
    graph = tree.query_ball_tree(tree, radius)
    counts = np.array([len(row) for row in graph])
    edge = csr_matrix(
        (np.ones(counts.sum()), np.concatenate(graph), np.r_[0, counts.cumsum()]),
        shape=(len(xyz), len(xyz)),
    )
    return connected_components(edge, directed=False)


def sacrum(local, predicted, anchor_score, lane):
    """Choose a measured connected component with independent pass support."""
    ids = np.flatnonzero((predicted == 3) & (anchor_score >= .5))
    if len(ids) < 20:
        return np.empty(0, dtype=int)
    # The graph is bounded by the 1.5 mm fused lattice; only the connected
    # measured vertices qualify as Sacrum evidence.
    number, membership = connected_labels(local[ids], 4.5)
    components = []
    for group in range(number):
        subset = ids[membership == group]
        if len(subset) >= 20 and len(np.unique(lane[subset])) >= 2:
            components.append((float(anchor_score[subset].sum()), subset))
    if not components:
        return np.empty(0, dtype=int)
    components.sort(key=lambda row: (-row[0], int(row[1][0])))
    first = components[0][1]
    if len(components) > 1:
        weight, second = components[1]
        separated = abs(np.median(local[first, 0]) - np.median(local[second, 0])) > 15.
        if separated and weight >= .8 * components[0][0]:
            return np.empty(0, dtype=int)
    return first


def ordered_groups(local, part, embeddings, confidence):
    """Partition occupied axial bands into variable-count anonymous groups."""
    valid = (part >= 0) & (part < 3)
    if not valid.any():
        return np.full(len(part), -1, dtype=np.int32)
    ids = np.flatnonzero(valid)
    s = local[ids, 0]
    bands, inverse = np.unique(np.floor((s - s.min()) / BAND_MM).astype(int), return_inverse=True)
    n = len(bands)
    members = [ids[inverse == j] for j in range(n)]
    centers = np.array([np.median(local[group, 0]) for group in members])
    weights = np.array([len(group) for group in members])
    vectors = np.stack([np.average(embeddings[group], weights=confidence[group], axis=0)
                        for group in members])
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True).clip(1e-8)
    relation = 6 * vectors @ vectors.T - 1.5
    output = np.full(len(part), -1, dtype=np.int32)
    utility = np.full(n + 1, -np.inf)
    previous = np.full(n + 1, -1)
    utility[0] = 0.
    cut = np.zeros(n)
    if n > 1:
        close = (np.diff(centers) <= 12.)
        cut[1:] = np.where(close, -np.logaddexp(0., np.diag(relation, k=1)), 0.)
    for end in range(1, n + 1):
        for start in range(end - 1, -1, -1):
            span = centers[end - 1] - centers[start]
            if span > 34.:
                break
            k = end - start
            # Pair likelihood on adjacent exact bands and a weaker consistency
            # term across the full group. Both leave disconnected fragments legal.
            if k > 1:
                sub = relation[start:end, start:end]
                links = np.diag(sub, k=1)
                across = sub[np.triu_indices(k, k=2)]
                join = -np.logaddexp(0., -links).sum()
                if len(across):
                    join -= .25 * float(np.logaddexp(0., -across).mean())
            else:
                join = 0.
            size = int(weights[start:end].sum())
            # Penalize unsupported groups, maximum axial span and implausible cuts.
            shape = -.35 * ((span - 20.) / 12.) ** 2
            value = utility[start] + cut[start] + join + shape - .8 - (1. if size < MIN_GROUP else 0.)
            if value > utility[end]:
                utility[end], previous[end] = value, start
    spans = []
    end = n
    while end:
        start = previous[end]
        if start < 0:
            raise ValueError("Unreachable observed axial partition")
        spans.append((start, end))
        end = int(start)
    for group, (start, end) in enumerate(reversed(spans)):
        if weights[start:end].sum() >= MIN_GROUP:
            output[np.concatenate(members[start:end])] = group
    return output


def laterality(local, part, sacrum_ids):
    """Infer the midline from measured SP and qualified Sacrum support."""
    side = np.full(len(part), -1, dtype=np.int8)
    side[part == 2] = 2
    sp = local[part == 2, :2]
    support = []
    for band in np.unique(np.floor(sp[:, 0] / 12.)):
        piece = sp[np.floor(sp[:, 0] / 12.) == band]
        if len(piece) >= 5:
            support.append(np.median(piece, axis=0))
    if len(sacrum_ids) >= 20:
        support.append(np.median(local[sacrum_ids, :2], axis=0))
    if not support:
        return side
    axial, right = np.asarray(sorted(support, key=lambda point: point[0])).T
    offset = local[:, 1] - np.interp(local[:, 0], axial, right)
    distance = np.abs(local[:, 0, None] - axial).min(axis=1)
    usable = np.isin(part, (0, 1)) & (np.abs(offset) > 2. + np.minimum(distance * .06, 6.))
    side[usable] = (offset[usable] > 0.).astype(np.int8)
    return side


def exclusive_sap(local, part, side, group):
    """Emit at most one assignment per coherent measured SAP component."""
    result = group.copy()
    for s in (-1, 0, 1):
        ids = np.flatnonzero((part == 1) & (side == s))
        if not len(ids):
            continue
        number, labels = connected_labels(local[ids], 3.8)
        for k in range(number):
            component = ids[labels == k]
            candidates, counts = np.unique(group[component], return_counts=True)
            judged = candidates >= 0
            if judged.sum() < 2:
                continue
            qualified = candidates[judged]
            support = counts[judged]
            best = support.argmax()
            result[component] = qualified[best] if support[best] >= .70 * len(component) else -1
    return result


def number_groups(local, part, group, sacrum_ids, adjacent, confidence):
    """Attach at most one first lumbar group to measured Sacrum, then order."""
    levels = np.zeros(len(part), dtype=np.int8)
    if not len(sacrum_ids):
        return levels
    items = []
    for label in np.unique(group[group >= 0]):
        ids = np.flatnonzero(group == label)
        sp = ids[part[ids] == 2]
        center = np.median(local[sp if len(sp) >= 5 else ids, 0])
        items.append((float(center), int(label), float(np.average(adjacent[ids], weights=confidence[ids]))))
    items.sort()
    edge = np.quantile(local[sacrum_ids, 0], .90)
    possible = []
    for j, (center, label, evidence) in enumerate(items):
        gap = center - edge
        if 2. <= gap <= 38. and evidence >= .45:
            possible.append((evidence - abs(gap - 15.) / 44., -j, label))
    if not possible:
        return levels
    possible.sort(reverse=True)
    if len(possible) > 1 and possible[0][0] - possible[1][0] < .10:
        return levels
    start = -possible[0][1]
    cranial = items[start:]
    level = 5
    levels[group == cranial[0][1]] = level
    for (old, _, _), (center, label, _) in zip(cranial, cranial[1:]):
        delta = center - old
        step = max(1, round(delta / STEP_MM))
        if delta < 12. or abs(delta - step * STEP_MM) > 16.:
            break
        level -= step
        if level <= 0:
            break
        levels[group == label] = level
    return levels


def decode(raw, pose):
    cloud = fuse(raw, VOXEL_MM)
    xyz = cloud["xyz_mm"]
    origin, basis = measured_frame(pose)
    local = (xyz - origin) @ basis
    part = cloud["part_probability"].argmax(axis=1).astype(np.int8)
    measured_sacrum = sacrum(local, part, cloud["anchor"][:, 0], cloud["lane"])
    group = ordered_groups(local, part, cloud["relation"], cloud["score"])
    side = laterality(local, part, measured_sacrum)
    group = exclusive_sap(local, part, side, group)
    level = number_groups(local, part, group, measured_sacrum, cloud["anchor"][:, 1], cloud["score"])
    anchor = np.median(xyz[measured_sacrum], axis=0) if len(measured_sacrum) else np.full(3, np.nan)
    return {**cloud, "xyz": xyz, "part": part, "side": side, "levels": level, "group": group,
            "measured_sacrum": measured_sacrum, "anchor_xyz_world": anchor,
            "anchor_valid": np.array(bool(len(measured_sacrum)))}


@torch.inference_mode()
def infer(bank, case, model, device):
    pieces = defaultdict(list)
    windows = 0
    # Compact private per-ray receipt. No per-pixel probabilities or targets.
    surface = np.full((bank.frame_count(case), 150, 3), NO_SURFACE, dtype=np.uint8)
    for window, emitted, frames in cover(bank, case):
        windows += 1
        data = bank.actor(case, window)
        to = lambda x: torch.as_tensor(x, device=device)
        with torch.autocast(device, dtype=torch.bfloat16, enabled=device == "cuda"):
            out = model(to(data["image"]), to(data["origin"]), to(data["basis"]), view_id=to(data["lane"]))
        row, confidence, none = readout(out)
        emitted = to(emitted)
        keep = (confidence[emitted] >= THRESHOLD) & (confidence[emitted] > none[emitted])
        base_row, base_score, base_none = readout({**out, "context": False})
        base_keep = (base_score[emitted] >= THRESHOLD) & (base_score[emitted] > base_none[emitted])
        surface[frames, :, 0] = torch.where(base_keep, base_row[emitted], NO_SURFACE).byte().cpu().numpy()
        surface[frames, :, 1] = torch.where(keep, row[emitted], NO_SURFACE).byte().cpu().numpy()
        rank = out["mass"][emitted].argmax(-1)
        surface[frames, :, 2] = torch.where(keep, rank + 1, NO_SURFACE).byte().cpu().numpy()
        pair, col = keep.nonzero(as_tuple=True)
        frame = emitted[pair]
        pick = out["mass"][frame, col].argmax(-1)
        m = frame, col, pick
        result = {
            "xyz_mm": out["xyz"][m], "frame": to(data["frame"])[frame],
            "lane": to(data["lane"])[frame], "pixel_row": row[frame, col], "pixel_col": col,
            "score": confidence[frame, col], "part_probability": out["part"][m].float().softmax(-1),
            "relation": out["same"][m], "anchor": out["anchor"][m].float().sigmoid(),
        }
        for key, value in result.items():
            pieces[key].append(value.cpu().numpy())
    raw = {key: np.concatenate(value) for key, value in pieces.items()}
    order = np.lexsort((raw["pixel_col"], raw["frame"]))
    raw = {key: value[order] for key, value in raw.items()}
    actor = decode(raw, bank.public(case)[1])
    actor.update(raw_count=np.array(len(raw["frame"])), windows=np.array(windows),
                 surface=surface, surface_frame=bank.public(case)[1]["frame"])
    return actor


def arm_path(root, seed, fold, arm):
    return root / f"seed-{seed}" / f"fold-{fold}" / arm


def save_arrays(path, data):
    temp = path.with_suffix(".writing")
    with temp.open("wb") as stream:
        np.savez_compressed(stream, **data)
    temp.replace(path)


def actor_recipe():
    root = Path(__file__).resolve().parents[4]
    sources = {
        "decoder": Path(__file__),
        "model": Path(inspect.getfile(hybrid_model)),
        "losses": Path(inspect.getfile(losses)),
        "pool": Path(inspect.getfile(pool)),
        "wide": Path(inspect.getfile(WideSurfaceUNet)),
        "bank": Path(inspect.getfile(Bank)),
        "fusion": Path(inspect.getfile(fuse)),
    }
    return {key: {"file": path.resolve().relative_to(root).as_posix(), "sha256": digest(path)}
            for key, path in sources.items()}


def predict(args, bank=None):
    if bank is None:
        bank = Bank(args.historical, args.folds, args.data)
    folder = arm_path(args.models, args.seed, args.fold, args.arm)
    checkpoint = folder / "selected.pt"
    card_path = folder / "completed.json"
    completed = json.loads(card_path.read_text())
    checksum = verified(checkpoint, completed["selected_sha256"])
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if (state["arm"], state["fold"], state["seed"]) != (args.arm, args.fold, args.seed):
        raise ValueError("Checkpoint and inference roles disagree")
    protocol = digest(PROTOCOL)
    if (set(state["fit_ids"]) != set(bank.roster(args.fold, "fit"))
            or set(state["validation_ids"]) != set(bank.roster(args.fold, "validation"))):
        raise ValueError("Checkpoint fitting and validation lack verified actor lineage")
    if (state["scratch_sha256"], state["protocol_sha256"], state["folds_sha256"]) != (
            SCRATCH_SHA256, protocol, FOLD_SHA256):
        raise ValueError("Checkpoint does not use the frozen protocol and encoder ancestry")
    recipe = actor_recipe()
    for key in ("model", "losses", "bank"):
        if state["code"][key]["sha256"] != recipe[key]["sha256"]:
            raise ValueError("Checkpoint fitting code differs from the imported actor")
    if not 1 <= state["selection"]["epoch"] <= completed["epochs"]:
        raise ValueError("Selected epoch is not covered by fit completion")
    config = json.loads(PROTOCOL.read_text())["model"]
    if state["width"] != config["width"]:
        raise ValueError("Checkpoint width differs from the frozen recipe")
    model = SonoFormer(args.arm, width=state["width"], voxel_mm=config["voxel_mm"],
                      max_regions=config["regional_tokens"]).to(args.device).eval()
    model.load_state_dict(state["model"], strict=True)
    target = arm_path(args.output, args.seed, args.fold, args.arm) / "actors"
    target.mkdir(parents=True, exist_ok=True)
    for case in bank.roster(args.fold, "test"):
        files = bank.cases[case]["files"]
        inputs = {key: files[key] for key in ("images.npy", "rays.npz")}
        record = dict(fold=args.fold, seed=args.seed, arm=args.arm, checkpoint_sha256=checksum,
                      protocol_sha256=protocol, actor_recipe=recipe, inputs=inputs,
                      fit_completion_sha256=digest(card_path), selected_epoch=state["selection"]["epoch"],
                      fold_sha256=FOLD_SHA256, threshold=THRESHOLD, fusion_mm=VOXEL_MM)
        path = target / f"{case}.npz"
        receipt = path.with_suffix(".json")
        if receipt.exists():
            saved = json.loads(receipt.read_text())
            if any(saved[key] != value for key, value in record.items()):
                raise ValueError("Sealed held actor comparison changed")
            verified(path, saved["actor_sha256"])
            continue
        data = infer(bank, case, model, args.device)
        save_arrays(path, data)
        write(receipt, dict(record, actor_sha256=digest(path), frames=bank.frame_count(case),
                            windows=int(data["windows"]), raw=int(data["raw_count"]),
                            fused=len(data["xyz"]), torch=str(torch.__version__),
                            job=os.environ.get("SLURM_JOB_ID")))
        print("V43 SIM ACTOR", args.arm, args.seed, args.fold, len(data["xyz"]), flush=True)


def predict_available(args):
    bank = Bank(args.historical, args.folds, args.data)
    frozen = json.loads(PROTOCOL.read_text())["simulation"]
    rows = []
    if set(args.seeds) - set(frozen["seeds"]) or set(args.fold_list) - set(bank.folds):
        raise ValueError("Requested prediction role is outside the frozen plan")
    for seed in args.seeds:
        planned = frozen["all_arms_first_seed"] if seed == frozen["seeds"][0] else frozen["repeat_arms"]
        for fold in args.fold_list:
            for arm in planned:
                if arm not in args.arms:
                    continue
                card = arm_path(args.models, seed, fold, arm) / "completed.json"
                row = {"seed": seed, "fold": fold, "arm": arm}
                if not card.is_file():
                    rows.append(dict(row, status="fit_not_completed"))
                    continue
                single = argparse.Namespace(**{**vars(args), **row})
                try:
                    predict(single, bank=bank)
                except (ValueError, RuntimeError, OSError, KeyError) as error:
                    rows.append(dict(row, status="prediction_error", reason=str(error)))
                    if args.device == "cuda":
                        torch.cuda.empty_cache()
                    print("V43 SIM ACTOR ERROR", seed, fold, arm, str(error), flush=True)
                    continue
                rows.append(dict(row, status="complete"))
    job = os.environ.get("SLURM_JOB_ID", "manual")
    write(args.output / "prediction_ledger" / f"job-{job}.json",
          dict(job=job, protocol_sha256=digest(PROTOCOL), fits=rows, actor_recipe=actor_recipe()))
    failures = sum(row["status"] == "prediction_error" for row in rows)
    print("V43 SIM PREDICTION LEDGER", len(rows), failures, flush=True)
    if failures:
        raise RuntimeError(f"{failures} individual prediction errors; completed actors retained")


def evidence(actor, levels, reference):
    if not len(actor["xyz"]):
        zero = np.zeros(len(reference["xyz"]), dtype=bool)
        return zero, (zero, zero, zero), zero, np.full(len(zero), -1, dtype=int)
    matched = index_for(actor["xyz"], reference)
    return (*score(actor, levels, matched, reference), matched)


def tally(current, levels, ref, older):
    seen, (part, owner, side), correct, matched = evidence(current, levels, ref)
    old_seen, _, old, _ = older
    rows = {}
    lumbar = ref["part"] < 3
    unnumbered = (seen & (levels[matched.clip(min=0)] <= 0)) if len(levels) else np.zeros_like(seen)
    for region, domain in (("lumbar", lumbar), ("full", np.ones_like(lumbar))):
        local = domain & correct
        prior = domain & old
        retained = local & prior
        qualified_side = part & (side | ~lumbar)
        qualified_ownership = qualified_side & (owner | ~lumbar)
        failure_number = domain & lumbar & qualified_side & unnumbered
        count = dict(den=int(domain.sum()), measured=int((domain & seen).sum()),
                     missing=int((domain & ~seen).sum()), part_correct=int((domain & part).sum()),
                     side_correct_after_part=int((domain & qualified_side).sum()),
                     numbering_correct_after_side=int((domain & qualified_ownership).sum()),
                     measured_unnumbered=int((domain & lumbar & unnumbered).sum()),
                     unnumbered_after_part_side=int(failure_number.sum()),
                     joint=int(local.sum()), old=int(prior.sum()), retained=int(retained.sum()),
                     gained=int((local & ~prior).sum()), damaged=int((prior & ~local).sum()),
                     common_support=int((domain & seen & old_seen).sum()),
                     damage_off_support=int((prior & ~seen).sum()),
                     damage_on_shared_support=int((prior & seen & ~local).sum()))
        count.update(part_error=count["measured"] - count["part_correct"],
                     side_error=count["part_correct"] - count["side_correct_after_part"],
                     wrong_level=count["side_correct_after_part"] - count["joint"] - count["unnumbered_after_part_side"])
        assert count["joint"] - count["old"] == count["gained"] - count["damaged"]
        assert count["den"] == sum(count[k] for k in
                                   ("joint", "missing", "part_error", "side_error", "wrong_level", "unnumbered_after_part_side"))
        rows[region] = count
    return rows, seen, correct


def archived_a(root, case, fold, blocked, inputs, frames):
    folder = root / f"fold-{fold}" / "outer"
    origin = json.loads((root / "measured" / case / "actor.json").read_text())
    allowed = ("images.npy", "rays.npz")
    if {key: origin["frame_input_sha256"][key] for key in allowed} != inputs or origin["frames"] != frames:
        raise ValueError("A benchmark observed a different measured image or pose input")
    if origin["checkpoint_sha256"] != SCRATCH_SHA256:
        raise ValueError("A benchmark used a different detector parent")
    stamp = json.loads((folder / "ancestry.json").read_text())
    signed = stamp["cases"][case]
    if set(signed["upstream_fit"]) & blocked or signed["measured_sha256"] != origin["observations_sha256"]:
        raise ValueError("A benchmark ancestry or measured identity differs")
    path = folder / "actor" / f"{case}.npz"
    verified(path, signed["actor_sha256"])
    data = arrays(path)
    return data, data["incumbent_levels"]


def historical_masks(args, case, base_path, reference):
    folder = base_path.parents[1].name
    published = sealed(args.official / "actual_preservation.json")[case]
    result = {}
    for key in HISTORY:
        path = args.legacy / folder / case / f"{key}.npz"
        data, _ = verified_arrays(path)
        seen, _, correct, _ = evidence({**data, "xyz": data["xyz_mm"]}, data["levels"][0], reference)
        result[key] = seen, correct, bool(published[key]["anchor_ok"])
    return result


def surface_target(bank, case, actor):
    """Evaluator-only labels. Join the actual scanner frame identifiers."""
    folder = bank.artifacts / "labels"
    path = folder / f"{case}.npz"
    signed = sealed(path.with_suffix(".json"))
    if signed["sources"] != bank.cases[case]["files"]:
        raise ValueError("Surface annotations describe different observations")
    verified(path, signed["labels_sha256"])
    with np.load(path, allow_pickle=False) as labels:
        np.testing.assert_array_equal(labels["frame"], actor["surface_frame"])
        target = labels["target"]
    return target


def surface_outcomes(target, surface):
    """Apply V41's physical directional scorer on positive-reference frames."""
    if surface.shape != (*target.shape, 3):
        raise ValueError("Private surface receipt and reference raster differ")
    counts = defaultdict(int)
    for truth, measured in zip(target, surface, strict=True):
        ref_columns = np.flatnonzero((truth >= 0) & (truth < 200))
        if not len(ref_columns):
            continue
        points = np.column_stack((ref_columns, truth[ref_columns])) * .5
        truth_tree = cKDTree(points)
        hits = {}
        counts["positive_frames"] += 1
        counts["references"] += len(points)
        counts["known_none_rays"] += int((truth == 200).sum())
        for mode, channel in (("legacy", 0), ("context", 1)):
            row = measured[:, channel]
            accepted = row != NO_SURFACE
            counts[f"{mode}_accepted_unknown"] += int((accepted & (truth < 0)).sum())
            cols = np.flatnonzero(accepted & (truth >= 0))
            emitted = np.column_stack((cols, row[cols])) * .5
            match = (truth_tree.query(emitted)[0] <= 1.) if len(cols) else np.empty(0, bool)
            counts[f"{mode}_qualified_accepted"] += len(cols)
            counts[f"{mode}_accepted_within_1mm"] += int(match.sum())
            counts[f"{mode}_false_accepted_1mm"] += len(cols) - int(match.sum())
            counts[f"{mode}_accepted_none"] += int((truth[cols] == 200).sum())
            reached = (cKDTree(emitted).query(points)[0] <= 1.) if len(cols) else np.zeros(len(points), bool)
            hits[mode] = reached
            counts[f"{mode}_references_within_1mm"] += int(reached.sum())
            if mode == "context":
                lower = measured[cols, 2] > 1
                counts["lower_rank_qualified_accepted"] += int(lower.sum())
                counts["lower_rank_false_accepted_1mm"] += int((lower & ~match).sum())
                counts["lower_rank_accepted_within_1mm"] += int((lower & match).sum())
                lower_reached = cKDTree(emitted[lower]).query(points)[0] <= 1. if lower.any() else np.zeros(len(points), bool)
                hits["lower"] = lower_reached
                simple = np.abs(row[cols].astype(int) - truth[cols]) <= 2
                old = measured[cols, 0].astype(int)
                old_simple = (old != NO_SURFACE) & (np.abs(old - truth[cols]) <= 2)
                counts["lower_rank_same_ray_recovered_1mm"] += int((lower & simple & ~old_simple & (truth[cols] < 200)).sum())
        counts["references_recovered_1mm"] += int((hits["context"] & ~hits["legacy"]).sum())
        counts["references_lost_1mm"] += int((hits["legacy"] & ~hits["context"]).sum())
        counts["references_recovered_with_lower_rank_1mm"] += int((hits["lower"] & ~hits["legacy"]).sum())
    assert counts["context_references_within_1mm"] - counts["legacy_references_within_1mm"] == (
        counts["references_recovered_1mm"] - counts["references_lost_1mm"])
    return dict(counts)


def surface_aggregate(rows):
    scopes = defaultdict(lambda: defaultdict(int))
    for row in rows:
        for key, count in row["counts"].items():
            scopes[row["arm"], row["seed"], row["fold"]][key] += count
    output = {}
    for (arm, seed, fold), counts in scopes.items():
        for mode in ("legacy", "context"):
            precision = counts[f"{mode}_accepted_within_1mm"] / max(1, counts[f"{mode}_qualified_accepted"])
            recall = counts[f"{mode}_references_within_1mm"] / max(1, counts["references"])
            counts.update({f"{mode}_precision_1mm": precision, f"{mode}_recall_1mm": recall,
                           f"{mode}_f1_1mm": 2 * precision * recall / max(1e-12, precision + recall)})
        output[f"{arm}:{seed}:{fold}"] = dict(counts)
    return output


def paired(values):
    """Bootstrap cluster-level paired differences and report sign flips."""
    values = np.asarray(values, dtype=float)
    if not len(values):
        return None
    rng = np.random.default_rng(43801)
    draws = rng.integers(len(values), size=(10000, len(values)))
    ci = np.quantile(values[draws].mean(axis=1), [.025, .975])
    mean = float(values.mean())
    signs = rng.choice((-1., 1.), size=(10000, len(values)))
    flips = float((1 + (np.abs((values * signs).mean(axis=1)) >= abs(mean) - 1e-12).sum()) / 10001)
    leave_one = (values.sum() - values) / (len(values) - 1) if len(values) > 1 else values
    return {"macro_delta": mean, "paired_ci": ci.tolist(), "sign_flip_p": flips,
            "loo_range": [float(leave_one.min()), float(leave_one.max())], "n": len(values),
            "improved": int((values > 0).sum()), "deteriorated": int((values < 0).sum())}


def aggregates(rows):
    summary = {}
    for name in sorted({r["arm"] for r in rows}):
        for region, expected, prior_expected in (("lumbar", 28138, 23272), ("full", 82788, 75975)):
            keys = defaultdict(list)
            for row in rows:
                if (row["arm"], row["region"]) == (name, region):
                    keys[row["case"]].append(row)
            if not keys:
                continue
            complete = len(keys) == 44
            fields = [key for key in next(iter(keys.values()))[0]
                      if key not in ("case", "arm", "region", "seed", "fold")]
            averaged = [{k: np.mean([r[k] for r in data]) for k in fields} for data in keys.values()]
            totals = {k: float(sum(r[k] for r in averaged)) for k in fields}
            if complete and (totals["den"] != expected or totals["old"] != prior_expected):
                raise ValueError("Fixed domain denominators changed")
            if not np.isclose(totals["joint"] - totals["old"], totals["gained"] - totals["damaged"]):
                raise ValueError("Averaging violated paired count accounting")
            accuracy = np.asarray([r["joint"] / r["den"] for r in averaged])
            lowest = max(1, len(accuracy) // 4)
            summary.setdefault(name, {})[region] = dict(
                **totals, complete=complete, anatomies=len(accuracy),
                per_case_fits=sorted({len(x) for x in keys.values()}),
                pooled=totals["joint"] / totals["den"], macro=float(accuracy.mean()),
                median=float(np.median(accuracy)), lower_quartile=float(np.quantile(accuracy, .25)),
                weakest_quartile=float(np.sort(accuracy)[:lowest].mean()),
                worst=float(accuracy.min()), below_20=int((accuracy < .20).sum()),
                v34_retention=totals["retained"] / max(1., totals["old"]),
                reaches_85=complete and region == "lumbar" and totals["joint"] >= 23918,
                reaches_90=complete and region == "lumbar" and totals["joint"] >= 25325,
                passes_v34_retention=complete and region == "lumbar" and totals["damaged"] <= 232,
                vs_v34=paired([(r["joint"] - r["old"]) / r["den"] for r in averaged]),
            )
    return summary


def contrast(rows, method, baseline):
    case_methods = defaultdict(dict)
    for row in rows:
        if row["region"] == "lumbar" and row["arm"] in (method, baseline):
            case_methods[row["case"]][row["arm"], row["seed"]] = row
    deltas, counts = [], []
    for records in case_methods.values():
        left = {seed: row for (name, seed), row in records.items() if name == method}
        right = {seed: row for (name, seed), row in records.items() if name == baseline}
        common = sorted(left) if baseline == "A" and 0 in right else sorted(set(left) & set(right))
        terms, joints = [], []
        for seed in common:
            a, b = left[seed], right.get(seed, right.get(0))
            if a["den"] != b["den"]:
                raise ValueError("Comparison denominators differ")
            joints.append(a["joint"] - b["joint"])
            terms.append(joints[-1] / a["den"])
        if terms:
            deltas.append(float(np.mean(terms)))
            counts.append(float(np.mean(joints)))
    result = paired(deltas)
    if result is not None:
        result["count_delta"] = sum(counts)
    return result


def clean_retention(new, base, ref):
    """Direct paired retention against A on its own measured support."""
    current, levels = new
    prior, prior_levels = base
    older = evidence(prior, prior_levels, ref)
    stats, _, _ = tally(current, levels, ref, older)
    return stats


def evaluate(args):
    from experiments.multi_anatomy.stage1_v42.anatomy.train import historical_gate

    bank = Bank(args.historical, args.folds, args.data)
    verify = args.official / "actor_seal.json"
    verified(verify, V34_SEAL)
    official = sealed(verify)["maps"]
    protocol = digest(PROTOCOL)
    frozen = json.loads(PROTOCOL.read_text())["simulation"]
    if set(args.seeds) - set(frozen["seeds"]):
        raise ValueError("Requested scoring seed is outside the frozen plan")
    recipe = actor_recipe()
    folder = args.output
    folder.mkdir(parents=True, exist_ok=True)
    rows, guards, missing, clean, surface_rows = [], defaultdict(list), [], [], []
    surface_limitations = 0
    for fold in sorted(bank.folds):
        blocked = set(bank.roster(fold, "test")) | set(bank.roster(fold, "validation"))
        for case in bank.roster(fold, "test"):
            ref, reference_card = verified_arrays(args.reference / f"{case}.npz", "reference_sha256")
            baseline_path = Path(official[case]).with_suffix(".npz")
            old, old_card = verified_arrays(baseline_path)
            old_actor = {**old, "xyz": old["xyz_mm"]}
            incumbent = evidence(old_actor, old["levels"][0], ref)
            np.testing.assert_array_equal(incumbent[-1], ref["E0_fixed_index"])
            frames = bank.cases[case]["frames"]
            files = bank.cases[case]["files"]
            inputs = {key: files[key] for key in ("images.npy", "rays.npz")}
            scratch = None
            try:
                scratch = archived_a(args.archive_a, case, fold, blocked, inputs, frames)
            except (FileNotFoundError, ValueError, KeyError) as err:
                missing.append(dict(case=case, fold=fold, arm="A", reason=str(err)))
            try:
                legacy = historical_masks(args, case, baseline_path, ref)
            except FileNotFoundError:
                legacy = {}
            variants = [("V34", 0, old_actor, old["levels"][0])]
            if scratch is not None:
                variants.append(("A", 0, *scratch))
            for arm in args.arms:
                for seed in args.seeds:
                    if seed != frozen["seeds"][0] and arm not in frozen["repeat_arms"]:
                        continue
                    p = arm_path(args.predictions, seed, fold, arm) / "actors" / f"{case}.npz"
                    if not p.is_file() or not p.with_suffix(".json").is_file():
                        missing.append(dict(case=case, fold=fold, arm=arm, seed=seed, reason="Unsealed actor"))
                        continue
                    card = json.loads(p.with_suffix(".json").read_text())
                    expected = dict(arm=arm, seed=seed, fold=fold, protocol_sha256=protocol, inputs=inputs,
                                    frames=frames, threshold=THRESHOLD, fusion_mm=VOXEL_MM, fold_sha256=FOLD_SHA256,
                                    actor_recipe=recipe)
                    if any(card.get(k) != v for k, v in expected.items()):
                        raise ValueError("Scored a different model or observation policy than its sealed provenance")
                    verified(p, card["actor_sha256"])
                    a = arrays(p)
                    variants.append((arm, seed, a, a["levels"]))
                    try:
                        target = surface_target(bank, case, a)
                        surface_rows.append(dict(case=case, arm=arm, seed=seed, fold=fold,
                                                 counts=surface_outcomes(target, a["surface"])))
                    except (FileNotFoundError, KeyError, ValueError, AssertionError):
                        # Invalid surface receipts cannot change the eligible 3D domain.
                        surface_limitations += 1
            for arm, seed, actor, levels in variants:
                result, seen, correct = tally(actor, levels, ref, incumbent)
                rows.extend(dict(case=case, fold=fold, arm=arm, seed=seed, region=region, **data)
                            for region, data in result.items())
                if scratch is not None and arm not in ("A", "V34"):
                    clean.extend(dict(case=case, fold=fold, arm=arm, seed=seed, region=region, **data)
                                 for region, data in clean_retention((actor, levels), scratch, ref).items())
                if legacy:
                    anchor = old_card["records"][0].get("anchor") or {}
                    expected_xyz = np.asarray(anchor.get("anchor_xyz") or [np.nan] * 3) * np.array([-1., 1., 1.])
                    exact = arm == "V34" or (
                        bool(actor["anchor_valid"]) and bool(anchor.get("valid")) and
                        np.array_equal(actor["anchor_xyz_world"], expected_xyz) and
                        np.array_equal(actor["xyz"], old_actor["xyz"])
                    )
                    masks = {key: preservation(correct, seen, good, measured, ref["part"] < 3, exact and qualified)
                             for key, (measured, good, qualified) in legacy.items()}
                    lumbar = result["lumbar"]
                    guards[arm, seed].append((dict(cohort=reference_card["cohort"], joint=lumbar["joint"],
                                                   den=lumbar["den"]), masks))
    report = aggregates(rows)
    if report["V34"]["lumbar"]["joint"] != 23272:
        raise ValueError("Historical V34 replay differs from frozen count")
    a_report = report.get("A", {}).get("lumbar", {})
    a_verified = a_report.get("complete", False) and a_report.get("joint") == 12343
    guard_results = {f"{arm}:{seed}": dict(cases=len(records),
                      exact_anchor_cases=sum(all(x["anchor_ok"] for x in flags.values()) for _, flags in records),
                      passes=len(records) == 44 and historical_gate(records))
                     for (arm, seed), records in sorted(guards.items())}
    paired_rows = {f"{a}_vs_{b}": contrast(rows, a, b)
                   for a, b in (("F", "A"), ("F", "B"), ("C", "B"), ("C", "D"), ("C", "E"), ("F", "G"))}
    if not a_verified:
        paired_rows["F_vs_A"] = None
    retention = {}
    for arm in sorted({row["arm"] for row in clean}):
        views = defaultdict(list)
        for row in clean:
            if row["arm"] == arm:
                views[row["region"], row["case"]].append(row)
        retention[arm] = {}
        for region in ("lumbar", "full"):
            fields = defaultdict(float)
            for (kind, _), group in views.items():
                if kind == region:
                    for key in ("joint", "old", "retained", "gained", "damaged", "common_support"):
                        fields[key] += float(np.mean([row[key] for row in group]))
            if fields:
                retention[arm][region] = dict(fields, retention=fields["retained"] / max(1., fields["old"]))
    for filename, content in (("fixed_cases_private.csv", rows), ("matched_a_cases_private.csv", clean)):
        if content:
            with (folder / filename).open("w", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(content[0]))
                writer.writeheader()
                writer.writerows(content)
    write(folder / "missing_private.json", missing)
    write(folder / "surface_private.json", surface_rows)
    write(folder / "surface.json", dict(folds=surface_aggregate(surface_rows),
                                      missing_anatomy_fits=surface_limitations,
                                      scope="V41 positive-reference frames, qualified rays, directional 1 mm distances"))
    write(folder / "summary.json", dict(arms=report, comparisons=paired_rows, clean_retention=retention,
                                       legacy_guards=guard_results, missing_actor_rows=len(missing),
                                       exact_matched_a_replay=a_verified,
                                       protocol_sha256=protocol, evaluator_sha256=digest(__file__),
                                       input_match="calibrated image and pose SHA-256 and frame count"))
    print("V43 SIM EVALUATED", {arm: item["lumbar"]["joint"] for arm, item in report.items()}, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=("predict", "predict-all", "score"))
    for field in ("historical", "folds", "data", "output"):
        p.add_argument("--" + field, type=Path, required=True)
    for field in ("models", "predictions", "reference", "official", "legacy", "archive-a"):
        p.add_argument("--" + field, type=Path)
    p.add_argument("--arms", nargs="*", choices=tuple("BCDEFG"), default=list("BCDEFG"))
    p.add_argument("--arm", choices=tuple("BCDEFG"))
    p.add_argument("--seeds", nargs="+", type=int, default=[43043, 43143, 43243])
    p.add_argument("--seed", type=int)
    p.add_argument("--fold", type=int)
    p.add_argument("--fold-list", nargs="+", type=int, default=list(range(5)))
    p.add_argument("--device", default="cuda", choices=("cpu", "cuda"))
    args = p.parse_args()
    torch.set_num_threads(1)
    if args.phase == "predict":
        if any(getattr(args, field) is None for field in ("models", "arm", "seed", "fold")):
            p.error("predict requires --models, --arm, --seed and --fold")
        predict(args)
    elif args.phase == "predict-all":
        if args.models is None:
            p.error("predict-all requires --models")
        predict_available(args)
    else:
        if any(getattr(args, field) is None for field in ("predictions", "reference", "official", "legacy", "archive_a")):
            p.error("score requires --predictions, --reference, --official, --legacy and --archive-a")
        evaluate(args)


if __name__ == "__main__":
    main()

