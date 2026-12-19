"""Generate pose-paired Model A V4 banks from sealed acquisitions."""

import argparse
from collections import Counter
from hashlib import sha256
from pathlib import Path
import os

import numpy as np
import torch

from run_stage1_confirmation import file_sha256
from workflows.multi_anatomy.stage1_landmark_v6_data import check, sealed
from workflows.multi_anatomy.stage1_landmark_v81_data import receipt
from workflows.multi_anatomy.stage1_learned_surface import normalize
from campaign import SOURCE, count_labels
from replay_v4 import Geometry, VariedReplay, configuration, ct_generator, knobs, learned, schedule, sound_metrics, source_data


def lock(root, out):
    parent = sealed(root / SOURCE / "fits/final/A2/seal.json")
    parts = sealed(out / "partitions.json")
    pilot = sealed(out / "pilot/receipt.json")
    observed, rejected = {}, {}
    for role in ("fitting", "held"):
        for sid in parts[role]:
            location = out / "cases" / sid / "capture.json"
            if not location.with_suffix(".sha256").is_file():
                rejected[sid] = "missing verified raster capture"
                continue
            case = sealed(location)
            row = case["sessions"]["raster"]
            if row["valid_raster_samples"] < 480 or row["lanes_with_observations"] < 12:
                rejected[sid] = "below frozen raster coverage"
                continue
            observed[sid] = {"frames": row["valid_raster_samples"], "lanes": row["lanes_with_observations"],
                             "capture_sha256": file_sha256(location)}
    fit_existing = sorted(parent["split"]["fit"])
    fit_new = [sid for sid in parts["fitting"] if sid in observed][:28]
    protected = sorted(parent["split"]["held"])
    independent = [sid for sid in parts["held"] if sid in observed]
    if len(fit_existing) != 28 or len(fit_new) != 28 or len(protected) != 16:
        raise ValueError(f"V4 does not have 56 valid fitting anatomies: original {len(fit_existing)}, new {len(fit_new)}")
    if len(set(fit_existing+fit_new+protected+independent)) != 72+len(independent):
        raise ValueError("Anatomy partitions overlap")
    conditions = ["BASE"]
    if all(pilot["grades"].get(k, {}).get("passed") for k in ("TGC", "PSF", "ENHANCED")):
        conditions.append("ENHANCED")
    if pilot["grades"].get("LEARNED", {}).get("passed"):
        conditions.append("LEARNED")
    card = {
        "fit_28": fit_existing, "fit_56": sorted(fit_existing+fit_new), "new_training": fit_new,
        "historical_held": protected, "independent_held": independent, "capture_receipts": observed,
        "rejected_captures": rejected, "conditions": conditions, "pilot_sha256": file_sha256(out/"pilot/receipt.json"),
        "source_dataset_sha256": file_sha256(root/SOURCE/"dataset.json"),
        "source_partitions_sha256": file_sha256(out/"partitions.json"),
    }
    path = out / "cohort.json"
    if path.is_file():
        assert sealed(path) == card
    else:
        receipt(path, card)
    print("Locked cohort", len(fit_existing), len(fit_new), len(protected), len(independent), conditions, flush=True)


def save_image_map(path, shape, dtype):
    return np.lib.format.open_memmap(path, mode="w+", dtype=dtype, shape=shape)


def generate(root, out, runtime, role, index):
    definition = sealed(out / "cohort.json")
    check(root / SOURCE / "dataset.json", definition["source_dataset_sha256"])
    check(out / "pilot/receipt.json", definition["pilot_sha256"])
    held = role == "held"
    collection = definition["historical_held"]+definition["independent_held"] if held else definition["fit_56"]
    if index >= len(collection):
        if held:
            print("Reserved but unavailable independent anatomy slot", index, flush=True)
            return
        raise ValueError("Training case outside cohort")
    sid = collection[index]
    folder = out / "banks" / role / sid
    stamp = folder / "seal.json"
    if stamp.with_suffix(".sha256").is_file():
        case = sealed(stamp)
        check(out / "cohort.json", case["cohort_sha256"])
        for name, digest in case["files"].items():
            check(folder / name, digest)
        return
    folder.mkdir(parents=True, exist_ok=True)
    anatomy = Geometry(root, out, sid, source_data(root))
    frames = len(anatomy.frames)
    profile, allocation = schedule(sid, [meta["lane_id"] for meta, *_ in anatomy.frames], held)
    conditions = definition["conditions"]
    base = configuration()
    replay_conditions = [k for k in conditions if k != "LEARNED"]
    profile_configs = {kind: [knobs(base, kind, values) for values in profile] for kind in replay_conditions}
    enhanced = VariedReplay(runtime, base, "cuda")
    enhanced.attach(sid, anatomy.scan, anatomy.volume, anatomy.ct)
    generator = lineage = None
    if "LEARNED" in conditions:
        generator, lineage = ct_generator(runtime)
        expected = sealed(out/"pilot/receipt.json")["generator"]
        if lineage != expected:
            raise ValueError("Generator source or training reference samples changed after the pilot")
    old = anatomy.old is not None
    if old:
        src = root / SOURCE / "supervision" / sid / "images.npy"
        if not (folder/"original.npy").exists():
            (folder/"original.npy").symlink_to(src)
        original = np.load(folder/"original.npy", mmap_mode="r")
        assert frames == len(original)
    else:
        original = save_image_map(folder/"original.npy", (frames, 1, 200, 150), np.float16)
    target_original = save_image_map(folder/"targets_original.npy", (frames, 150), np.int16)
    banks = {}
    for kind in conditions:
        n = 1 if kind == "LEARNED" else 2
        banks[kind] = (
            save_image_map(folder/f"{kind}.npy", (n, frames, 1, 200, 150), np.float16),
            save_image_map(folder/f"targets_{kind}.npy", (n, frames, 150), np.int16),
        )
    hashes = {kind: set() for kind in ("ORIGINAL", *conditions)}
    spectral = {kind: [] for kind in ("ORIGINAL", *conditions)}
    sample_indices = set(np.linspace(0, frames-1, 12, dtype=int).tolist())
    poses = []
    worst = 0.
    for variant in range(2):
        for idx in range(frames):
            meta, image, observation, *_ = item = anatomy.case(idx)
            pid = int(allocation[idx, variant])
            # Four coherent scan segments x two variant fields. BASE and ENHANCED
            # share each sampled field down to the exact renderer inputs.
            enhanced.select_field(pid)
            planes, drift = anatomy.view(enhanced, item)
            worst = max(worst, drift)
            if variant == 0:
                if not old:
                    original[idx] = normalize(image[None]).numpy()[0].astype(np.float16)
                target_original[idx] = item[8]
                poses.append((meta["frame_sequence"], meta["lane_id"],
                              observation.image_origin_mm, observation.rotation, meta["frame_sha256"]))
                hashes["ORIGINAL"].add(sha256(original[idx].tobytes()).digest())
                if idx in sample_indices:
                    spectral["ORIGINAL"].append(sound_metrics(original[idx], item[8], item[9]))
            for kind in conditions:
                if kind == "LEARNED" and variant:
                    continue
                image = (learned(generator, planes) if kind == "LEARNED" else
                         enhanced.render(planes, profile_configs[kind][pid]))
                normal, target = anatomy.label(image, item)
                bank, labels = banks[kind]
                bank[variant, idx], labels[variant, idx] = normal, target
                hashes[kind].add(sha256(normal.tobytes()).digest())
                if idx in sample_indices:
                    spectral[kind].append(sound_metrics(normal, target, item[9]))
    if not old:
        original.flush()
    target_original.flush()
    counts = {"ORIGINAL": count_labels(target_original)}
    for kind, (bank, labels) in banks.items():
        bank.flush()
        labels.flush()
        counts[kind] = count_labels(labels)
        if not counts[kind]["positive"] or not counts[kind]["ignore"]:
            raise ValueError(f"{sid}: no usable positive/IGNORE supervision for {kind}")
    frame, lane, origin, basis, image_keys = zip(*poses, strict=True)
    assert len(set(frame)) == frames and len(set(image_keys)) == frames
    np.savez_compressed(folder/"rays.npz", frame=frame, lane=lane, origin=origin, basis=basis,
                        image_sha256=image_keys, profile=allocation)
    receipt(folder/"profile.json", {"role": role, "sampling": "LHS" if not held else "held LHS endpoints",
            "fields": 8, "parameters": profile.tolist(), "profile_counts": np.bincount(allocation.ravel()).tolist()})
    assert set(allocation.ravel()) == set(range(8))
    files = sorted(p for p in folder.iterdir() if p.is_file())
    ward = {
        "anatomy": sid, "frames": frames, "role": role, "lane_count": len(set(lane)), "cohort_sha256": file_sha256(out/"cohort.json"),
        "unique_images": {kind: len(checks) for kind, checks in hashes.items()},
        "variants": {kind: int(banks[kind][0].shape[0]) for kind in banks}, "supervision": counts,
        "lattice_max_mm": worst, "provenance": anatomy.provenance, "acoustic_samples": spectral,
        "files": {path.name: file_sha256(path) for path in files},
    }
    receipt(stamp, ward)
    print(sid, role, frames, len(set(lane)), ward["unique_images"], counts, flush=True)


def integrity(out, role):
    cohort = sealed(out / "cohort.json")
    ids = cohort["fit_56"] if role == "fit" else cohort["historical_held"]+cohort["independent_held"]
    hashes, counts, unique, frames = {}, {}, Counter(), 0
    coverage = []
    for sid in ids:
        directory = out / "banks" / role / sid
        stamp = directory / "seal.json"
        record = sealed(stamp)
        check(out/"cohort.json", record["cohort_sha256"])
        hashes[sid] = file_sha256(stamp)
        assert record["anatomy"] == sid and record["role"] == role and record["lattice_max_mm"] <= .005
        for name, digest in record["files"].items():
            check(directory / name, digest)
        original = record["supervision"]["ORIGINAL"]
        coverage.append(record["lane_count"])
        for kind, label in record["supervision"].items():
            variants = record["variants"].get(kind, 1)
            assert variants in (1, 2)
            assert label["none"] == variants*original["none"]
            assert sum(label.values()) == variants*150*record["frames"]
            counts.setdefault(kind, Counter()).update(label)
        unique.update(record["unique_images"])
        frames += record["frames"]
    receipt(out / f"{role}_pass.json", {"frame_count": frames, "anatomies": len(ids), "cases": hashes,
                "conditions": cohort["conditions"], "supervision": counts, "per_case_unique_images_sum": unique,
                "median_lanes": float(np.median(coverage)), "minimum_lanes": min(coverage),
                "cohort_sha256": file_sha256(out/"cohort.json")})
    print(role, "integrity", len(ids), frames, counts, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("runtime", type=Path)
    parser.add_argument("mode", choices=("lock", "fit", "held", "fit-integrity", "held-integrity"))
    args = parser.parse_args()
    if args.mode == "lock":
        lock(args.root, args.out)
    elif args.mode.endswith("-integrity"):
        integrity(args.out, args.mode.split("-")[0])
    else:
        with torch.inference_mode():
            generate(args.root, args.out, args.runtime, args.mode, int(os.environ["SLURM_ARRAY_TASK_ID"]))


if __name__ == "__main__":
    main()
