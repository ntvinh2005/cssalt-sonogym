"""Read frozen campaign receipts and print a redacted reproducibility manifest."""

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from ruamel.yaml import YAML

from replay import ARMS, BASE, profile, stable_seed



def hash_file(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def read_sealed(path):
    expected, name = path.with_suffix(".sha256").read_text().split()
    assert Path(name).name == path.name
    assert hash_file(path) == expected, path
    return json.loads(path.read_text())


def aggregate_label_counts(values):
    counts = {
        "positive": int(((values >= 0) & (values < 200)).sum()),
        "none": int((values == 200).sum()),
        "ignore": int((values == -100).sum()),
    }
    assert sum(counts.values()) == values.size
    return counts


def record_pilot(out):
    pilot = read_sealed(out / "pilot_pass.json")
    totals = {arm: Counter() for arm in ARMS}
    max_error = 0.
    for case in pilot["cases"]:
        folder = out / "pilot" / case["anatomy"]
        assert case == read_sealed(folder / "receipt.json")
        for name, digest in case["files"].items():
            assert hash_file(folder / name) == digest
        max_error = max(max_error, case["max_lattice_error_mm"])
        targets = np.load(folder / "targets.npy")
        for arm in ARMS:
            actual = aggregate_label_counts(targets[case["profile_order"].index(arm)])
            assert actual == case["new_counts"][arm]
            totals[arm].update(actual)
    assert len({counts["none"] for counts in totals.values()}) == 1
    return {
        "poses": pilot["poses"], "anatomies": len(pilot["anatomies"]),
        "model_input_images": sum(case["generated_images"] for case in pilot["cases"]),
        "job": pilot["job"], "receipt_sha256": hash_file(out / "pilot_pass.json"),
        "max_lattice_error_mm": max_error, "label_counts": totals,
        "intervention_mean_abs_differences": {
            name: {"raw": raw/pilot["poses"], "normalized": normalized/pilot["poses"],
                   "poses_with_normalized_effect": int(poses)}
            for name, (raw, normalized, poses) in pilot["each_intervention"].items()
        },
    }


def record_generation(out, arm, fit, baseline, archived):
    banks = {}
    counts = Counter()
    fingerprints = set()
    fit_dir = out / "data" / arm / "fit"
    variants = 1 if arm == "CONTROL" else 2
    for stamp in sorted(fit_dir.glob("*/receipt.sha256")):
        sid = stamp.parent.name
        case = read_sealed(stamp.with_suffix(".json"))
        assert sid in fit and case["anatomy"] == sid and case["group"] == "fit"
        assert case["unique_variants"] == variants
        folder = stamp.parent
        for name in ("targets.npy", "profiles.json"):
            assert hash_file(folder / name) == case["files"][name], name
        targets = np.load(folder / "targets.npy")
        images = np.load(folder / "images.npy", mmap_mode="r")
        assert targets.shape == (variants, fit[sid], 150) and targets.dtype == np.int16
        assert images.shape == (variants, fit[sid], 1, 200, 150) and images.dtype == np.float16
        for target in targets:
            assert np.array_equal(target == 200, archived[sid] == 200)
        profiles = json.loads((folder / "profiles.json").read_text())
        for i, name in enumerate(case["profile_order"]):
            actual_profile = profiles[name].copy()
            expected = json.loads(json.dumps(profile(baseline, arm, ("fit", sid, name, arm))))
            if arm == "E1":
                # NumPy exp can differ by one ULP between login and compute CPUs.
                assert math.isclose(actual_profile.pop("E_S_ratio"), expected.pop("E_S_ratio"), rel_tol=1e-14)
            assert actual_profile == expected
            fingerprints.add(json.dumps(profiles[name], sort_keys=True))
            actual = aggregate_label_counts(targets[i])
            assert actual == case["new_counts"][name]
            counts.update(actual)
        banks[sid] = targets
    full = out / "data" / arm / "generate_pass.json"
    complete = full.with_suffix(".sha256").is_file()
    if complete:
        card = read_sealed(full)
        assert set(banks) == set(fit) == {case["anatomy"] for case in card["cases"]}
        assert all(read_sealed(fit_dir / row["anatomy"] / "receipt.json") == row for row in card["cases"])
        assert card["frozen_sha256"] == hash_file(out / "frozen.json")
        assert card["pilot_sha256"] == hash_file(out / "pilot_pass.json")
    if arm != "CONTROL":
        assert len(fingerprints) == variants*len(banks)
    return {
        "source_pose_count": sum(fit.values()),
        "planned_replay_images": variants*sum(fit.values()),
        "profiles_per_replayed_pose": variants,
        "planned_independent_random_draws": 0 if arm == "CONTROL" else variants*len(fit),
        "sealed_anatomies": len(banks), "available_unique_profiles": len(fingerprints),
        "sealed_replay_images": variants*sum(fit[sid] for sid in banks),
        "replay_target_counts": counts if banks else None,
        "generation_complete": complete,
        "none_mask_equal_to_archive": True if banks else None,
        "generation_receipt_sha256": hash_file(full) if complete else None,
    }, banks


def audit_control_overlap(out, source, archived_root):
    matching = 0
    archive_delta = []
    for sid in source["pilot"]:
        path = out / "pilot" / sid
        card = read_sealed(path / "receipt.json")
        pilot = np.load(path / "images.npy", mmap_mode="r")[card["profile_order"].index("CONTROL")]
        control = np.load(out / "data/CONTROL/fit" / sid / "images.npy", mmap_mode="r")[0]
        original = np.load(archived_root / "supervision" / sid / "images.npy", mmap_mode="r")
        positions = np.linspace(0, len(control)-1, len(pilot), dtype=int)
        assert np.array_equal(pilot, control[positions])
        matching += len(pilot)
        delta = np.abs(pilot.astype(np.float32)-original[positions].astype(np.float32))
        archive_delta.extend(delta.mean(axis=(1, 2, 3)).tolist())
    return {
        "bit_identical_pilot_control_vs_fitting_control_poses": matching,
        "mean_absolute_normalized_difference_between_original_and_replayed_control": float(np.mean(archive_delta)),
    }


def pairing(fit):
    n = sum(fit.values())
    selections = []
    occurrence = np.zeros((n, 3), dtype=np.int16)
    for epoch in range(1, 19):
        rng = np.random.default_rng(stable_seed("A2-exposure-v1", 164021+epoch))
        chosen = rng.permutation(n)[:n//2]
        choice = np.full(n, -1, dtype=np.int8)
        choice[chosen] = rng.integers(0, 2, size=len(chosen))
        occurrence[np.arange(n), choice+1] += 1
        selections.append(choice)
    return selections, {
        "archived_exposures_per_epoch": n//2, "replayed_exposures_per_epoch": n//2,
        "total_exposures_per_arm": n*18,
        "poses_that_see_both_randomized_profiles": int((occurrence[:, 1:] > 0).all(1).sum()),
        "poses_that_see_exactly_one_randomized_profile": int(((occurrence[:, 1:] > 0).sum(1) == 1).sum()),
        "poses_that_never_see_a_randomized_profile": int((occurrence[:, 1:] == 0).all(1).sum()),
    }


def record_training(out, arm, source, archived, banks, choices):
    arm_dir = out / "training" / arm
    fit_dir = arm_dir / "fits/final/A2"
    path = fit_dir / "seal.json"
    if not path.with_suffix(".sha256").is_file() or not (arm_dir / "realized_exposures.sha256").is_file():
        return None
    seal = read_sealed(path)
    history = read_sealed(fit_dir / "history.json")
    realized = read_sealed(arm_dir / "realized_exposures.json")
    plan = read_sealed(arm_dir / "plan.json")
    assert plan["dataset"] == hash_file(out / "data" / arm / "generate_pass.json")
    assert plan["frozen"] == hash_file(out / "frozen.json")
    assert seal["plan"] == hash_file(arm_dir / "plan.json")
    assert seal["history"] == hash_file(fit_dir / "history.json")
    assert set(seal["split"]["fit"]) == set(banks) == set(archived)
    assert set(seal["split"]["held"]) == set(source["held"])
    assert not seal["split"]["selection"] and not seal["split"]["calibration"]
    assert seal["initialization"] is None and seal["ancestry"] is None
    assert seal["selected_epoch"] == seal["epochs"] == len(history) == 18
    assert seal["parameters"] == 46382 and seal["threshold"] == .45
    assert seal["validation_best"] is None
    assert seal["checkpoint"] == realized["checkpoint"] == hash_file(fit_dir / "checkpoint.pt")
    assert seal["updates"] == realized["effective_updates"] == history[-1]["updates"]
    assert seal["overflow_skips"] == realized["overflow_skips"] == 26946-seal["updates"]
    assert seal["examples_processed"] == 430956
    rows = []
    totals = Counter()
    prev_updates = 0
    for epoch, (history_row, full_choice) in enumerate(zip(history, choices), 1):
        lr = .001 if epoch <= 12 else .0005
        assert history_row["epoch"] == epoch and history_row["lr"] == lr
        assert history_row["validation"] is None
        updates = history_row["updates"]-prev_updates
        assert 0 < updates <= 1497
        prev_updates = history_row["updates"]
        counts = Counter()
        exposures = np.zeros(3, dtype=np.int64)
        offset = 0
        for sid, target in archived.items():
            values = target.copy()
            picked = full_choice[offset:offset+len(target)].copy()
            offset += len(target)
            if len(banks[sid]) == 1:
                picked[picked == 1] = 0
            ix = np.flatnonzero(picked >= 0)
            values[ix] = banks[sid][picked[ix], ix]
            counts.update(aggregate_label_counts(values))
            exposures += np.bincount(picked+1, minlength=3)
        assert offset == len(full_choice)
        assert counts == realized["epochs"][str(epoch)]["target_counts"]
        originals, first, second = map(int, exposures)
        assert [originals, first, second] == [
            realized["epochs"][str(epoch)][name] for name in ("original", "variant_0", "variant_1")
        ]
        assert originals == first+second == 11971
        totals.update(counts)
        rows.append({"epoch": epoch, "lr": lr, "successful_updates": updates, "overflow_skips": 1497-updates,
                     "archived": originals, "variant_0": first, "variant_1": second, "target_counts": counts})
    return {
        "job": seal["job"], "selected_epoch": seal["selected_epoch"], "attempts": 26946,
        "successful_updates": seal["updates"], "overflow_skips": seal["overflow_skips"],
        "checkpoint_sha256": seal["checkpoint"], "realized_target_counts": totals, "epochs": rows,
        "history_sha256": hash_file(fit_dir / "history.json"), "seal_sha256": hash_file(path),
        "exposure_receipt_sha256": hash_file(arm_dir / "realized_exposures.json"),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Historical A2 artifact directory")
    parser.add_argument("out", type=Path, help="Campaign artifact directory")
    args = parser.parse_args()
    source = read_sealed(args.out / "frozen.json")
    dataset = read_sealed(args.source / "dataset.json")
    assert hash_file(args.source / "dataset.json") == source["source_dataset_sha256"]
    official = read_sealed(args.source / "fits/final/A2/seal.json")
    assert official["checkpoint"] == source["historical_a2_sha256"]
    for path, digest in source["hashes"].items():
        assert hash_file(Path(path)) == digest, path
    fit = {sid: source["cases"][sid]["frames"] for sid in sorted(source["fit"])}
    held = source["held"]
    assert set(fit).isdisjoint(held) and set(source["pilot"]) <= set(fit)
    assert set(fit) == set(official["split"]["fit"]) and set(held) == set(official["split"]["held"])
    assert set(fit) | set(held) == set(dataset["cases"])
    archived = {}
    orig_labels = Counter()
    for sid, frames in fit.items():
        path = args.source / "supervision" / sid / "rays.npz"
        assert hash_file(path) == dataset["cases"][sid]["files"]["rays.npz"]
        with np.load(path) as rays:
            archived[sid] = rays["target"]
        assert archived[sid].shape == (frames, 150)
        orig_labels.update(aggregate_label_counts(archived[sid]))
    selections, exposure = pairing(fit)
    baseline = YAML(typ="safe").load(BASE.read_text())
    data = {}
    for arm in ARMS:
        generated, banks = record_generation(args.out, arm, fit, baseline, archived)
        fit_result = record_training(args.out, arm, source, archived, banks, selections)
        data[arm] = {"generation": generated, "training": fit_result}
    result = {
        "date_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "source_commit": source["source_commit"],
        "frozen_sha256": hash_file(args.out / "frozen.json"),
        "source_dataset_sha256": source["source_dataset_sha256"],
        "historical_a2_sha256": source["historical_a2_sha256"],
        "historical_fit_receipt_sha256": hash_file(args.source / "fits/final/A2/seal.json"),
        "source_file_hashes": source["hashes"],
        "split_counts": {"fitting_anatomies": len(fit), "fitting_poses": sum(fit.values()),
                         "held_anatomies": len(held), "held_poses": sum(source["cases"][sid]["frames"] for sid in held)},
        "archived_target_counts": orig_labels,
        "exposure_schedule": exposure, "pilot": record_pilot(args.out), "arms": data,
        "control_replay": audit_control_overlap(args.out, source, args.source),
        "publication_note": "Hashes and aggregate evidence only. Full input and job receipts remain in campaign storage.",
    }
    print(json.dumps(result, sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
