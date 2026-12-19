"""Read sealed A2/CONTROL evidence and compare images only on fitting and pilot data."""

import argparse
from collections import Counter
import csv
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from workflows.multi_anatomy.stage1_landmark_v6_data import sealed
from workflows.multi_anatomy.stage1_landmark_v81_data import receipt
from campaign import SOURCE
from replay_v4 import sound_metrics


def columns_statistics(path, halfway):
    with np.load(path, allow_pickle=False) as data:
        scores, none, depth = (data[k] for k in ("confidence", "none", "row"))
    accepted = (scores >= .45) & (scores > none)
    return {
        "p50_max_bone_confidence": float(np.median(scores)),
        "p90_max_bone_confidence": float(np.quantile(scores, .90)),
        "p50_none_confidence": float(np.median(none)),
        "acceptance_per_column": float(accepted.mean()),
        "median_accepted_model_depth_mm": float(np.median(depth[accepted])*.5) if accepted.any() else None,
        "fraction_accepted_shallow_half": float((depth[accepted] < halfway).mean()) if accepted.any() else None,
    }


def mean_dict(rows):
    return {key: np.mean([row[key] for row in rows if key in row and row[key] is not None], axis=0).tolist()
            for key in sorted(set.union(*(set(row) for row in rows)))}


def audit(root, prior, old_external, pilot_data, out):
    cohort = sealed(prior / "frozen.json")
    old = root / SOURCE
    training = {}
    seen = Counter()
    for arm in ("HISTORICAL", "CONTROL"):
        path = old / "fits/final/A2" if arm == "HISTORICAL" else prior / "training/CONTROL/fits/final/A2"
        card = sealed(path / "seal.json")
        history = sealed(path / "history.json")
        training[arm] = {k: card[k] for k in ("checkpoint", "parameters", "examples_processed", "updates",
                                             "overflow_skips", "selected_epoch", "threshold")}
        training[arm]["final_loss"] = history[-1]["loss"]
        training[arm]["learning_rates"] = sorted({row["lr"] for row in history})
    archive_metrics, replay_metrics, image_delta = [], [], []
    crossing, birth, disappearing, common_errors = 0, 0, 0, []
    for sid in cohort["fit"]:
        source = old / "supervision" / sid
        draw = prior / "data/CONTROL/fit" / sid
        original = np.load(source / "images.npy", mmap_mode="r")
        generated = np.load(draw / "images.npy", mmap_mode="r")[0]
        targets = np.load(draw / "targets.npy", mmap_mode="r")[0]
        with np.load(source / "rays.npz", allow_pickle=False) as rays:
            expected, interface = rays["target"], rays["interface"]
        np.testing.assert_array_equal(expected == 200, targets == 200)
        op, rp = ((x >= 0) & (x < 200) for x in (expected, targets))
        birth += int((rp & ~op).sum())
        disappearing += int((op & ~rp).sum())
        crossing += int((op & rp).sum())
        common_errors.extend(np.abs(expected[op & rp] - targets[op & rp])*.5)
        for i in np.linspace(0, len(original)-1, 24, dtype=int):
            archive_metrics.append(sound_metrics(original[i], expected[i], interface[i]))
            replay_metrics.append(sound_metrics(generated[i], targets[i], interface[i]))
            image_delta.append(float(np.abs(original[i].astype(np.float32)-generated[i]).mean()))
        seen["poses"] += len(original)
    real_results = sealed(prior / "post_training_report/paired_results.json")["cavalcanti_exploratory"]["E1"]
    real_confidence = {}
    compared = prior / "cavalcanti_exploratory"
    with (old_external / "cohort_manifest.csv").open() as stream:
        manifest = list(csv.DictReader(stream))
    for arm in ("HISTORICAL", "CONTROL"):
        per_group = {}
        for group in ("robotic_primary", "handheld"):
            subset = [r for r in manifest if r["selection"] == group]
            samples = [columns_statistics(compared / arm / "visualizations" / r["scan_id"] / "actor_columns.npz", 100)
                       for r in subset]
            per_group[group] = mean_dict(samples)
            for metric in ("f1_1mm", "recall_1mm", "precision_1mm"):
                per_group[group][metric] = real_results[group][metric][arm]["estimate"]["mean"]
            per_group[group]["scan_median_pred_to_ref_mm"] = float(np.mean([
                float(sealed_case(compared / arm / "visualizations" / r["scan_id"] / "scan.json")["prediction_median_mm"])
                for r in subset]))
            per_group[group]["scan_median_ref_to_pred_mm"] = float(np.mean([
                float(sealed_case(compared / arm / "visualizations" / r["scan_id"] / "scan.json")["reference_median_mm"])
                for r in subset]))
        real_confidence[arm] = per_group
    # The previous pilot is the sole real image-distribution source. Actor scores above were already sealed.
    import importlib.util
    import sys
    sys.path.insert(0, str(old_external))
    expected = dict((name, digest) for digest, name in
                    (line.split() for line in (old_external / "reproducibility.sha256").read_text().splitlines()))
    from run_stage1_confirmation import file_sha256
    assert file_sha256(old_external / "evaluate.py") == expected["evaluate.py"]
    spec = importlib.util.spec_from_file_location("_v4_cavalcanti_audit", old_external / "evaluate.py")
    evaluator = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(evaluator)
    evaluator.DATA = pilot_data
    pilot = next(r for r in manifest if r["selection"] == "pilot")
    frame_path = pilot_data / f"{pilot['scan_id']}.labels.zip"
    evaluator.verify(frame_path, pilot["labels_md5"])
    raster = evaluator.Raster(pilot["modality"])
    pilot_features = []
    with ZipFile(frame_path) as archive:
        entries = evaluator.file_map(archive)
        for i in np.linspace(0, len(entries)-1, 24, dtype=int):
            image = raster.image(evaluator.metaimage(archive, entries[i][1]))
            normalized = evaluator.Batch([image]).images[0, 0].astype(np.float32)
            row = sound_metrics(normalized, np.full(150, -100), np.full(150, -1))
            del row["positive"]
            pilot_features.append(row)
    receipt(out / "discrepancy.json", {
        "source_poses": seen["poses"], "image_pairs": len(image_delta), "checkpoint_training": training,
        "normalized_original_baseline_replay_mean_abs_delta": float(np.mean(image_delta)),
        "original_sampled_image_metrics": mean_dict(archive_metrics),
        "baseline_replay_sampled_image_metrics": mean_dict(replay_metrics),
        "real_image_metrics_engineering_pilot_only": mean_dict(pilot_features),
        "fixed_none_masks_identical": True, "positive_births_in_replay": birth, "positive_removed_in_replay": disappearing,
        "positive_on_both": crossing, "common_positive_depth_delta_mm_median": float(np.median(common_errors)),
        "common_positive_depth_delta_mm_p95": float(np.quantile(common_errors, .95)),
        "archived_exploratory_model_outputs": real_confidence,
        "causal_limit": "Image/label distribution and operating-point shifts can coexist. No independent intervention isolates the collapse.",
    })
    print("Sealed A2 audit", seen["poses"], len(image_delta), flush=True)


def sealed_case(path):
    import json
    return json.loads(path.read_text())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("root", "prior", "old_external", "pilot_data", "out"):
        parser.add_argument(flag, type=Path)
    args = parser.parse_args()
    audit(args.root, args.prior, args.old_external, args.pilot_data, args.out)
