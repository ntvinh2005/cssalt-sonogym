"""Fit the V3 A2 trainer on matched-budget V4 factorial arms."""

import argparse
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from run_stage1_confirmation import file_sha256
from workflows.multi_anatomy import stage1_model_a_v3 as v3
from workflows.multi_anatomy.stage1_landmark_v6_data import check, sealed
from workflows.multi_anatomy.stage1_landmark_v81_data import receipt
from campaign import count_labels, write_once
from replay import stable_seed

ARMS = {"A": ("fit_28", "BASE"), "B": ("fit_56", "BASE"),
        "C": ("fit_28", "ENHANCED"), "D": ("fit_56", "ENHANCED"),
        "MIXED": ("fit_56", "LEARNED")}
MATCHED = 23942


class Exposures:
    def __init__(self, original, variations, indices, choice):
        self.original = original
        self.variations = variations
        self.indices = indices
        self.choice = choice

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, n):
        index, profile = self.indices[n], self.choice[n]
        return self.original[index] if profile < 0 else self.variations[profile, index]


def per_anatomy_plan(frames, n, seed, full):
    """Retain the anatomy balance while rotating remainder samples by epoch."""
    ids = sorted(frames)
    if full:
        return {sid: np.arange(frames[sid]) for sid in ids}
    average, remainder = divmod(n, len(ids))
    rng = np.random.default_rng(stable_seed("v4-quota", seed))
    chosen = set(rng.choice(ids, size=remainder, replace=False))
    mapping = {}
    for sid in ids:
        count = average+int(sid in chosen)
        local = np.random.default_rng(stable_seed("v4-frame-sampling", seed, sid))
        n_poses = frames[sid]
        repeats = (count+n_poses-1)//n_poses
        mapping[sid] = np.concatenate([local.permutation(n_poses) for _ in range(repeats)])[:count]
    assert sum(map(len, mapping.values())) == n
    return mapping


def train(out, arm, full):
    cohort = sealed(out/"cohort.json")
    bank = sealed(out/"fit_pass.json")
    check(out/"cohort.json", bank["cohort_sha256"])
    if full:
        selected = sealed(out/"selection.json")
        if arm != "SELECTED":
            raise ValueError("Full expanded fit requires the frozen selection")
        arm = selected["expanded_arm"]
        if arm is None:
            print("Full expanded fit blocked by the frozen clean-simulation guard", flush=True)
            return
    split_name, condition = ARMS[arm]
    if full and split_name != "fit_56":
        raise ValueError("Full fit must span all 56 anatomies")
    if condition not in bank["conditions"]:
        raise ValueError(f"Condition {condition} did not pass the image and supervision gate")
    frames, samples = {}, {}
    for sid in sorted(cohort[split_name]):
        path = out / "banks/fit" / sid
        check(path/"seal.json", bank["cases"][sid])
        row = sealed(path/"seal.json")
        names = ["original.npy", "targets_original.npy", f"{condition}.npy", f"targets_{condition}.npy"]
        for name in names:
            check(path/name, row["files"][name])
        frames[sid] = row["frames"]
        samples[sid] = [np.load(path/name, mmap_mode="r") for name in names]
    n = sum(frames.values()) if full else MATCHED
    attempts = (n+15)//16*18
    expected = 26946 if not full else attempts
    assert attempts == expected
    stage = "full" if full else "matched"
    dest = out/"training"/stage/arm
    dest.mkdir(parents=True, exist_ok=True)
    split = {"fit": sorted(frames), "held": cohort["historical_held"]+cohort["independent_held"],
             "selection": [], "calibration": [], "transfer": None}
    plan = {"arm": arm, "stage": stage, "condition": condition, "fit_anatomies": len(frames),
            "original_unique_poses": sum(frames.values()), "epoch_exposures": n, "planned_exposures": n*18,
            "attempts": attempts, "batch_size": 16, "epochs": 18, "seed": 164025,
            "effective_updates": "successful AdamW steps as counted by V3 GradScaler",
            "cohort_sha256": file_sha256(out/"cohort.json"), "bank_sha256": file_sha256(out/"fit_pass.json")}
    write_once(dest/"plan.json", plan)
    exposures = {}
    historical_batch = v3.full_batches
    original_totals = v3.totals

    def paired_batches(records, batch_size, seed):
        epoch = seed-164021
        mapping = per_anatomy_plan(frames, n, seed, full)
        rng = np.random.default_rng(stable_seed("v4-original-replay", seed))
        # With an odd full epoch size, alternate which source receives the odd exposure.
        replay_count = n//2+int(n%2 and epoch%2 == 0)
        replay_idx = rng.permutation(n)[:replay_count]
        choices = np.full(n, -1, dtype=np.int8)
        choices[replay_idx] = rng.integers(0, 2, size=replay_count)
        offset = 0
        rows, total = {}, {"archived": 0, "variant_0": 0, "variant_1": 0}
        label_counts = {}
        for sid, indices in mapping.items():
            original, original_y, replays, replay_y = samples[sid]
            width = len(indices)
            choice = choices[offset:offset+width].copy()
            offset += width
            if len(replays) == 1:
                choice[choice == 1] = 0
            total["archived"] += int((choice < 0).sum())
            total["variant_0"] += int((choice == 0).sum())
            total["variant_1"] += int((choice == 1).sum())
            observed = original_y[indices].copy()
            replaced = np.flatnonzero(choice >= 0)
            observed[replaced] = replay_y[choice[replaced], indices[replaced]]
            label_counts[sid] = count_labels(observed)
            rows[sid] = SimpleNamespace(images=Exposures(original, replays, indices, choice),
                                       rays={"target": Exposures(original_y, replay_y, indices, choice)})
        assert offset == n and total["variant_0"]+total["variant_1"] == replay_count
        exposures[str(epoch)] = {**total, "labels_by_anatomy": label_counts}
        yield from historical_batch(rows, batch_size, seed)

    def dataset_totals(dataset, ids):
        if not exposures:
            return original_totals(dataset, ids)
        return {"frames": n, **{
            key: sum(row[key] for row in exposures["18"]["labels_by_anatomy"].values())
            for key in ("positive", "none", "ignore")
        }}

    source_cards = {"cases": {sid: {"frames": frames[sid], "positive": 0, "none": 0, "ignore": 0} for sid in frames}}
    with patch.object(v3, "full_batches", paired_batches), patch.object(v3, "totals", dataset_totals):
        result = v3.fit(out, dest, source_cards, {}, "final", "A2", samples, split, schedule=18, threshold=.45)
    assert result["updates"]+result["overflow_skips"] == expected
    assert result["epochs"] == 18 and result["parameters"] == 46382
    if exposures:
        assert sorted(map(int, exposures)) == list(range(1,19))
        actual = sum(epoch["archived"]+epoch["variant_0"]+epoch["variant_1"] for epoch in exposures.values())
        replayed = sum(epoch["variant_0"]+epoch["variant_1"] for epoch in exposures.values())
        assert actual == 18*n and replayed == actual//2
        receipt(dest/"realized_exposures.json", {
            "epochs": exposures, "archived": actual-replayed, "replayed": replayed, "all": actual,
            "attempts": expected, "updates": result["updates"], "overflow_skips": result["overflow_skips"],
            "checkpoint": result["checkpoint"],
        })
    else:
        previous = sealed(dest/"realized_exposures.json")
        assert previous["checkpoint"] == result["checkpoint"] and previous["all"] == 18*n
    print(stage, arm, fit_state(result), flush=True)


def fit_state(result):
    return {name: result[name] for name in ("epochs", "parameters", "updates", "overflow_skips", "checkpoint")}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("arm", choices=(*ARMS, "SELECTED"))
    parser.add_argument("--full", action="store_true")
    args = parser.parse_args()
    train(args.out, args.arm, args.full)
