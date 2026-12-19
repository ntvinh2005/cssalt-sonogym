"""Fit A2 with paired exposures and evaluate clean and held-acoustics simulation."""

import argparse
import csv
import hashlib
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from scipy.spatial import cKDTree
import torch

from run_stage1_confirmation import file_sha256
from workflows.multi_anatomy import stage1_model_a_v3 as v3
from workflows.multi_anatomy.stage1_landmark_v6_data import check, sealed
from workflows.multi_anatomy.stage1_landmark_v81_data import receipt
from workflows.multi_anatomy.stage1_learned_labels import IGNORE
from workflows.multi_anatomy.stage1_model_a_v2 import Sample, columns, model_for, project, reconstruct
from workflows.multi_anatomy.stage1_multilane_clouds import fuse, read_cloud

from campaign import HISTORICAL_CHECKPOINT, SOURCE, count_labels, load_freeze, write_once
from replay import ARMS, stable_seed

TOLERANCES = (.5, 1., 2., 3., 5.)


class Mixed:
    def __init__(self, original, generated, choices):
        self.original = original
        self.generated = generated
        self.choices = choices

    def __len__(self):
        return len(self.original)

    def __getitem__(self, index):
        variant = self.choices[index]
        return self.original[index] if variant < 0 else self.generated[variant, index]


def generated(out, arm, group, sid, original, row):
    path = out / "data" / arm / group / sid
    if sealed(path / "receipt.json") != row:
        raise ValueError(f"{sid}: generation receipt differs")
    for name, digest in row["files"].items():
        check(path / name, digest)
    images = np.load(path / "images.npy", mmap_mode="r")
    targets = np.load(path / "targets.npy", mmap_mode="r")
    shape = (row["unique_variants"], len(original.images))
    if images.shape != (*shape, 1, 200, 150) or targets.shape != (*shape, 150):
        raise ValueError(f"{sid}: generated image/target geometry differs")
    if images.dtype != np.float16 or targets.dtype != np.int16:
        raise ValueError(f"{sid}: generated input or supervision dtype differs")
    return images, targets


def bank(out, frozen, arm, mode):
    path = out / "data" / arm / f"{mode}_pass.json"
    ready = sealed(path)
    check(out / "frozen.json", ready["frozen_sha256"])
    check(out / "pilot_pass.json", ready["pilot_sha256"])
    expected = frozen["fit" if mode == "generate" else "held"]
    if ready["arm"] != arm or [row["anatomy"] for row in ready["cases"]] != expected:
        raise ValueError(f"{arm}: generation manifest differs from fixed split")
    return path, {row["anatomy"]: row for row in ready["cases"]}


def train(root, out, arm):
    frozen = load_freeze(root, out)
    path, cases = bank(out, frozen, arm, "generate")
    dataset = sealed(root / SOURCE / "dataset.json")
    samples = {}
    for sid, row in cases.items():
        original = Sample(root / SOURCE, sid, dataset)
        samples[sid] = (original, *generated(out, arm, "fit", sid, original, row))
    labels = {}
    old_batches = v3.full_batches
    cfg = v3.configuration()

    def mixed_batches(records, batch_size, epoch_seed):
        n = frozen["fit_original_frames"]
        rng = np.random.default_rng(stable_seed("A2-exposure-v1", epoch_seed))
        chosen = rng.permutation(n)[:n//2]
        selection = np.full(n, -1, dtype=np.int8)
        selection[chosen] = rng.integers(0, 2, size=len(chosen))
        start = 0
        mixed = {}
        seen = np.zeros(3, dtype=np.int64)
        supervision = dict.fromkeys(("positive", "none", "ignore"), 0)
        for sid in sorted(records):
            old, images, targets = samples[sid]
            end = start+len(old.images)
            choices = selection[start:end].copy()
            if len(images) == 1:
                choices[choices == 1] = 0
            seen += np.bincount(choices+1, minlength=3)
            exposure = old.rays["target"].copy()
            chosen_local = np.flatnonzero(choices >= 0)
            exposure[chosen_local] = targets[choices[chosen_local], chosen_local]
            for name, count in count_labels(exposure).items():
                supervision[name] += count
            mixed[sid] = SimpleNamespace(
                images=Mixed(old.images, images, choices),
                rays={"target": Mixed(old.rays["target"], targets, choices)},
            )
            start = end
        assert start == n and seen[0] == n//2 and seen[1:].sum() == n//2
        labels[str(epoch_seed-cfg["seed"])] = {
            "original": int(seen[0]), "variant_0": int(seen[1]), "variant_1": int(seen[2]),
            "target_counts": supervision,
        }
        yield from old_batches(mixed, batch_size, epoch_seed)

    dest = out / "training" / arm
    dest.mkdir(parents=True, exist_ok=True)
    write_once(dest / "plan.json", {
        "dataset": file_sha256(path), "frozen": file_sha256(out / "frozen.json"),
        "original_fraction": .5, "rerendered_fraction": .5, "arm": arm,
        "epochs": 18, "seed": 164025, "batch_size": 16, "expected_attempts": 26946,
    })
    split = {"fit": frozen["fit"], "held": frozen["held"], "selection": [], "calibration": [], "transfer": None}
    historical = {sid: group[0] for sid, group in samples.items()}
    with patch.object(v3, "full_batches", mixed_batches):
        result = v3.fit(root, dest, dataset, {}, "final", "A2", historical, split, schedule=18, threshold=.45)
    if result["parameters"] != 46382 or result["updates"]+result["overflow_skips"] != 26946:
        raise ValueError("The architecture or optimizer-attempt budget drifted")
    if labels:
        assert len(labels) == 18
        receipt(dest / "realized_exposures.json", {
            "epochs": labels, "effective_updates": result["updates"],
            "overflow_skips": result["overflow_skips"], "checkpoint": result["checkpoint"],
        })


def fraction(numerator, denominator):
    return float(numerator/denominator) if denominator else None


def distances(source, reference):
    if not len(source):
        return np.empty(0)
    return cKDTree(reference).query(source)[0] if len(reference) else np.full(len(source), np.inf)


def summarize_distance(output, name, values):
    finite = values[np.isfinite(values)]
    output[f"{name}_finite_count"] = int(len(finite))
    output[f"{name}_missed_count"] = int(len(values)-len(finite))
    output[f"{name}_median_mm"] = float(np.median(finite)) if len(finite) else None
    output[f"{name}_p95_mm"] = float(np.percentile(finite, 95)) if len(finite) else None


def surface_metrics(sample, decoded, threshold):
    gt = sample.rays["target"]
    row, score, none = decoded
    positive = (gt >= 0) & (gt < 200)
    candidate = (score >= threshold) & (score > none)
    accepted = candidate & (gt != IGNORE)
    pred_dist, ref_dist = [], []
    for frame in range(len(row)):
        p, g = np.flatnonzero(accepted[frame]), np.flatnonzero(positive[frame])
        prediction = .5*np.column_stack([p, row[frame, p]])
        reference = .5*np.column_stack([g, gt[frame, g]])
        pred_dist.extend(distances(prediction, reference))
        ref_dist.extend(distances(reference, prediction))
    pred, ref = np.asarray(pred_dist), np.asarray(ref_dist)
    result = {
        "frames": len(row), "predicted_points": len(pred), "reference_points": len(ref),
        "none_columns": int((gt == 200).sum()),
        "none_column_fpr": fraction((accepted & (gt == 200)).sum(), (gt == 200).sum()),
        "ignored_columns": int((gt == IGNORE).sum()), "accepted_on_ignore": int((candidate & (gt == IGNORE)).sum()),
    }
    for t in TOLERANCES:
        p, r = fraction((pred <= t).sum(), len(pred)), fraction((ref <= t).sum(), len(ref))
        f1 = 2*p*r/(p+r) if p and r else (0. if len(ref) else None)
        result.update({f"precision_{t:g}mm": p, f"recall_{t:g}mm": r, f"f1_{t:g}mm": f1})
    summarize_distance(result, "pred_to_reference", pred)
    summarize_distance(result, "reference_to_pred", ref)
    return result


def cloud_metrics(dest, sid, profile, sample, decoded, threshold, cfg, row):
    reconstruct(dest, sid, profile, sample, decoded, threshold, cfg)
    xyz = read_cloud(dest / "reconstruction" / profile / sid / "A_fused.npz")["xyz_mm"]
    gt = sample.rays["target"]
    frame, col = np.where((gt >= 0) & (gt < 200))
    reference = fuse({
        "xyz_mm": project(sample.rays, gt[frame, col], col, frame), "frame": frame,
        "lane": sample.rays["lane"][frame], "score": np.ones(len(frame)),
    }, cfg["voxel_mm"])["xyz_mm"]
    rd, pd = distances(reference, xyz), distances(xyz, reference)
    row["3d_predicted_points"], row["3d_reference_points"] = len(xyz), len(reference)
    for t in TOLERANCES:
        row[f"3d_echo_coverage_{t:g}mm"] = fraction((rd <= t).sum(), len(reference))
        row[f"3d_echo_precision_{t:g}mm"] = fraction((pd <= t).sum(), len(xyz))
    summarize_distance(row, "3d_reference_to_pred", rd)
    summarize_distance(row, "3d_pred_to_reference", pd)


def evaluate(root, out, arm):
    frozen = load_freeze(root, out)
    dataset = sealed(root / SOURCE / "dataset.json")
    if arm == "HISTORICAL":
        weights, expected = root / SOURCE / "fits/final/A2/checkpoint.pt", HISTORICAL_CHECKPOINT
    else:
        fit = out / "training" / arm / "fits/final/A2"
        weights, expected = fit / "checkpoint.pt", sealed(fit / "seal.json")["checkpoint"]
    check(weights, expected)
    cfg = v3.configuration()
    model = model_for("MA3").cuda().eval()
    model.load_state_dict(torch.load(weights, map_location="cuda", weights_only=True))
    rows = []
    dest = out / "evaluation" / arm
    dest.mkdir(parents=True, exist_ok=True)
    profiles = {profile: bank(out, frozen, profile, "robust")[1] for profile in ARMS}
    for sid in frozen["held"]:
        source = Sample(root / SOURCE, sid, dataset)
        for profile in ("CLEAN", *ARMS):
            sample = source
            if profile != "CLEAN":
                images, targets = generated(out, profile, "robust", sid, source, profiles[profile][sid])
                image_bank, target_bank = images[0], targets[0]
                sample = SimpleNamespace(
                    images=image_bank,
                    rays={**source.rays, "target": target_bank, "image_sha256": np.array([
                        hashlib.sha256(image.tobytes()).hexdigest() for image in image_bank
                    ])},
                    batch=lambda ix: (
                        torch.from_numpy(np.asarray(image_bank[ix], dtype=np.float32)).cuda(),
                        torch.from_numpy(target_bank[ix].astype(np.int64)).cuda(),
                    ),
                )
            with torch.inference_mode():
                decoded = columns(model, sample, np.arange(len(sample.images)), cfg)
            row = {"anatomy": sid, "profile": profile, **surface_metrics(sample, decoded, frozen["threshold"])}
            cloud_metrics(dest, sid, profile, sample, decoded, frozen["threshold"], cfg, row)
            rows.append(row)
    with (dest / "per_anatomy.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = {}
    for profile in ("CLEAN", *ARMS):
        case_rows = [row for row in rows if row["profile"] == profile]
        statistics = {"anatomies": len(case_rows)}
        for key in set(rows[0])-{"anatomy", "profile"}:
            values = [row[key] for row in case_rows if row[key] is not None]
            if values:
                statistics[key] = {"mean": float(np.mean(values)), "median": float(np.median(values)),
                                   "sd": float(np.std(values, ddof=1)) if len(values) > 1 else None,
                                   "anatomies": len(values)}
        summary[profile] = statistics
    receipt(dest / "summary.json", {"checkpoint": expected, "profile_macro": summary})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("mode", choices=("train", "evaluate"))
    parser.add_argument("arm", choices=(*ARMS, "HISTORICAL"))
    args = parser.parse_args()
    if args.mode == "train":
        train(args.root, args.out, args.arm)
    else:
        evaluate(args.root, args.out, args.arm)


if __name__ == "__main__":
    main()
