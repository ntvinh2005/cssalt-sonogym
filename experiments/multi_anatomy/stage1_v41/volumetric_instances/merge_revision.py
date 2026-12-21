"""Inner-validation calibration of complementary fragment merging, with frozen B2 fits."""
import argparse
import csv
import json
from pathlib import Path
import time

import numpy as np
from scipy.spatial import cKDTree
import torch

from experiments.multi_anatomy.stage1_v39.structure.archives import arrays, score, verified, verified_arrays
from experiments.multi_anatomy.stage1_v40.global_vertebra.cache import write
from experiments.multi_anatomy.stage1_v40.global_vertebra.evaluate import bootstrap, geometry_metrics, measured_numbering, write_csv
from workflows.multi_anatomy.v36_surface import V17
from .cache import CHANNELS
from .evaluate import actor_metadata, decode, fit_prior, metric_row
from .model import VolumetricInstances
from .train import load_actor, predict

# Locked before outer evaluation, including the unaltered graph.
GRID = ((0., 1.), (.20, .60), (.20, .78), (.30, .60), (.30, .78))
MAX_BRIDGE_MM = 35.


def merge_fragments(actor, prediction, decoded, prior, setting):
    fraction, threshold = setting
    if fraction == 0 or len(decoded["centers_mm"]) < 2:
        return decoded
    count = len(decoded["centers_mm"])
    group = decoded["instance"]
    members = [np.flatnonzero(group == index) for index in range(count)]
    part = actor["part"]
    xyz = actor["xyz"]
    corrected = xyz[:, 0] - np.r_[prior["part_offset"], 0.][part.clip(0, 3)]
    middle = np.array([np.median(corrected[m]) for m in members])
    prototypes = np.stack([prediction["embedding"][m].mean(axis=0) for m in members])
    prototypes = prototypes / np.maximum(np.linalg.norm(prototypes, axis=-1, keepdims=True), 1e-6)
    limited = fraction * prior["spacing"]
    trees = [cKDTree(xyz[m]) for m in members]
    edges = []
    for a in range(count):
        for b in range(a+1, count):
            separation = abs(middle[a] - middle[b])
            cohesion = float(prototypes[a] @ prototypes[b])
            if separation > limited or cohesion < threshold:
                continue
            distance = np.min(trees[a].query(xyz[members[b]], k=1, distance_upper_bound=MAX_BRIDGE_MM)[0])
            if distance <= MAX_BRIDGE_MM:
                edges.append((cohesion - separation / (4 * prior["spacing"]), a, b))
    parent = list(range(count))
    xmin = [float(corrected[m].min()) for m in members]
    xmax = [float(corrected[m].max()) for m in members]
    med_min, med_max = middle.copy(), middle.copy()
    def root(node):
        while parent[node] != node:
            node = parent[node]
        return node
    for _, a, b in sorted(edges, reverse=True):
        i, j = root(a), root(b)
        if i == j:
            continue
        low, high = min(xmin[i], xmin[j]), max(xmax[i], xmax[j])
        left, right = min(med_min[i], med_min[j]), max(med_max[i], med_max[j])
        if high - low > prior["max_x_span"] or right - left > limited:
            continue
        parent[j] = i
        xmin[i], xmax[i], med_min[i], med_max[i] = low, high, left, right
    roots = np.array([root(j) for j in range(count)])
    grouped = [np.flatnonzero(np.isin(group, np.flatnonzero(roots == j))) for j in np.unique(roots)]
    middle = np.array([float(np.median(corrected[g])) for g in grouped])
    order = np.argsort(middle)
    new_group = np.full_like(group, -1)
    for j, k in enumerate(order):
        new_group[grouped[k]] = j
    center = middle[order]
    anchor = float(actor["anchor_xyz_world"][0]) if bool(actor["anchor_valid"]) else np.nan
    numbering = measured_numbering(center, anchor, float(actor["anchor_uncertainty_mm"]), prior)
    return {**decoded, "instance": new_group, "level": np.r_[numbering, 0][new_group],
            "centers_mm": center, "absolute_levels": numbering}


def validation_choice(cache, fold, manifest, supervision, checkpoint, architecture, prior, device):
    model = VolumetricInstances(architecture, len(CHANNELS)).to(device)
    state = torch.load(checkpoint, map_location=device, weights_only=True)
    assert state["fold"] == fold["fold"] and state["arch"] == architecture
    model.load_state_dict(state["state_dict"])
    validation = {k: np.zeros(4, dtype=int) for k in GRID}
    for case in fold["validation"]:
        actor = load_actor(cache, case, manifest)
        pred = predict(model, actor, device)
        base = decode(actor, pred, prior)
        path = cache / "supervision" / f"{case}.npz"
        verified(path, supervision[case]["supervision_sha256"])
        label = arrays(path)
        qualified = label["target"] > 0
        for setting in GRID:
            revised = merge_fragments(actor, pred, base, prior, setting)
            grouped = geometry_metrics(revised["instance"][qualified], label["target"][qualified])
            correct = int((revised["level"][qualified] == label["target"][qualified]).sum())
            validation[setting] += [grouped["iou_50"]+grouped["iou_75"], grouped["iou_75"], correct, -grouped["split"]]
    # Fixed lexicographic criterion keeps the original decoder on an exact tie.
    choice = max(GRID, key=lambda setting: tuple(validation[setting]))
    return choice, {str(key): val.tolist() for key, val in validation.items()}


def paired_original(current, previous, fallback):
    arm = "3D_instances_with_incumbent_fallback" if fallback else "3D_instances"
    published = {r["case"]: r for r in previous if r["arm"] == arm}
    d = np.array([r["lumbar_joint"] - int(published[r["case"]]["lumbar_joint"]) for r in current])
    n = np.array([r["lumbar_den"] for r in current])
    rng = np.random.default_rng(41091)
    i = rng.integers(len(n), size=(10000, len(n)))
    sampled = 100*d[i].sum(1)/n[i].sum(1)
    return {"delta_bins": int(d.sum()), "ci95_pp": np.quantile(sampled, [.025, .975]).tolist(),
            "improved": int((d > 0).sum()), "deteriorated": int((d < 0).sum())}


def run(cache, fit_root, historical, output, architecture):
    output.mkdir(parents=True, exist_ok=True)
    (output / "maps").mkdir(exist_ok=True)
    manifest = json.loads((cache / "actor_manifest.json").read_text())["cases"]
    supervision = json.loads((cache / "supervision_manifest.json").read_text())["cases"]
    folds = json.loads((cache / "folds.json").read_text())
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(2)
    rows, selections = [], {}
    prior_scores = fit_root / "scored" / "per_anatomy.csv"
    with prior_scores.open() as stream:
        previous = list(csv.DictReader(stream))
    for fold in folds:
        fit = fit_root / f"fold-{fold['fold']}"
        receipt = json.loads((fit / "receipt.json").read_text())
        if receipt["fold"] != fold:
            raise ValueError("Fold validation and checkpoint receipts disagree")
        checkpoint = fit / "best.pt"
        verified(checkpoint, receipt["checkpoint_sha256"])
        prior = fit_prior(cache, fold["fit"])
        setting, validation = validation_choice(cache, fold, manifest, supervision, checkpoint, architecture, prior, device)
        selections[str(fold["fold"])] = {"selected": list(setting), "grid": validation}
        for case in fold["test"]:
            start = time.perf_counter()
            actor_path = cache / "actor" / f"{case}.npz"
            verified(actor_path, manifest[case]["actor_sha256"])
            actor = actor_metadata(actor_path)
            prediction_path = fit_root / "held" / f"{case}.npz"
            verified(prediction_path, receipt["held"][case])
            pred = arrays(prediction_path)
            base = decode(actor, pred, prior)
            revised = merge_fragments(actor, pred, base, prior, setting)
            np.savez_compressed(output / "maps" / f"{case}.npz", **revised)
            label_path = cache / "supervision" / f"{case}.npz"
            verified(label_path, supervision[case]["supervision_sha256"])
            label = arrays(label_path)
            reference, _ = verified_arrays(historical / V17 / "evaluation" / f"{case}.npz", "reference_sha256")
            fixed = label["fixed_index"]
            np.testing.assert_array_equal(fixed, reference["E0_fixed_index"])
            np.testing.assert_array_equal(actor["vertex"], reference["E0_vertex_index"])
            incumbent = actor["incumbent_levels"]
            seen, _, baseline = score(actor, incumbent, fixed, reference)
            for arm, levels in (("revision", revised["level"]),
                                ("revision_fallback", np.where(revised["level"] > 0, revised["level"], incumbent))):
                rows.append(metric_row(case, fold["fold"], manifest[case]["cohort"], arm, actor, revised["instance"],
                                       levels, reference, fixed, baseline, time.perf_counter()-start))
            print("B2 merge", architecture, fold["fold"], case, setting,
                  len(base["centers_mm"]), len(revised["centers_mm"]), rows[-2]["lumbar_joint"], flush=True)
    summaries = {}
    for arm in ("revision", "revision_fallback"):
        part = [row for row in rows if row["arm"] == arm]
        summary = bootstrap(part)
        assert len(part) == 44 and summary["denominator"] == 28138
        summary["paired_vs_original_same_architecture"] = paired_original(part, previous, arm.endswith("fallback"))
        for key in ("iou_50", "iou_75", "split", "merge", "full_joint", "full_den", "native_joint", "native_den",
                    "matched_lumbar_abstained", "instance_predicted", "instance_reference", "v34_lumbar",
                    "measured_fixed_seen_lumbar"):
            summary[key] = sum(row[key] for row in part)
        summary["V34_lumbar_preserved_fraction"] = 1 - summary["damaged"] / summary["v34_lumbar"]
        summaries[arm] = summary
    write_csv(output / "per_anatomy.csv", rows)
    write(output / "summary.json", {"architecture": architecture, "fixed_domain": summaries, "selection": selections,
                                   "no_model_refitting": True, "device": str(device)})
    print(json.dumps(summaries, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("cache", "fits", "historical", "out"):
        parser.add_argument("--" + key, required=True, type=Path)
    parser.add_argument("--architecture", choices=("unet3d", "residual3d"), required=True)
    args = parser.parse_args()
    run(args.cache, args.fits, args.historical, args.out, args.architecture)
