"""Build the V40 real supervision cache without changing the historical evaluator."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from contracts import raster_round_trip
from real import evaluation_module


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(2**20), b""):
            h.update(chunk)
    return h.hexdigest()


def evaluator_for(args):
    vendor = args.v4 / "experiments/multi_anatomy/stage1_model_a_v4/vendor/cavalcanti_v3.py"
    _, evaluator, _, _ = evaluation_module(vendor, args.external)
    evaluator.DATA = args.data
    return evaluator


def folds_for(roster):
    subjects = sorted({r["subject_id"] for r in roster})
    return [
        {"fold": i, "test": test, "validation": subjects[(i + 1) % len(subjects)],
         "train": sorted(set(subjects) - {test, subjects[(i + 1) % len(subjects)]})}
        for i, test in enumerate(subjects)
    ]


def positive_set(reference, raster):
    """Nearest physical ray cells and the union of every marked axial interface."""
    positive = np.zeros_like(raster.valid)
    model_ref = (reference - raster.offset * raster.spacing) / raster.scale
    grid = np.rint(model_ref).astype(int)
    for row_delta in (-1, 0, 1):
        rows, cols = (grid + np.array([row_delta, 0])).T
        good = ((rows >= 0) & (rows < positive.shape[0]) &
                (cols >= 0) & (cols < positive.shape[1]))
        good &= np.abs(rows - model_ref[:, 0]) * raster.scale <= .5 + 1e-8
        positive[rows[good], cols[good]] = True
    return positive & raster.valid


def region(evaluator, row):
    return ("handheld" if row["modality"] == "handheld" else
            "robot_perpendicular" if row["protocol"].lower() == "perpendicular" else
            "robot_other")


def prepare(args):
    out = args.output / "cache"
    out.mkdir(parents=True, exist_ok=True)
    evaluator = evaluator_for(args)
    roster = list(evaluator.manifest().values())
    assert len(roster) == 18 and len({r["subject_id"] for r in roster}) == 9
    rows = []
    missing = []
    report = Counter()
    for record in roster:
        scan = record["scan_id"]
        path = args.data / f"{scan}.labels.zip"
        if not path.exists():
            path = args.output / "source" / path.name
        if not path.exists() or (path.parent != args.data and path.stat().st_size != int(record["labels_bytes"])):
            missing.append({"scan": scan, "expected_bytes": int(record["labels_bytes"]),
                            "observed_bytes": path.stat().st_size if path.exists() else 0,
                            "reason": "no checksum-eligible archive"})
            continue
        evaluator.verify(path, record["labels_md5"])
        raster = evaluator.Raster(record["modality"])
        raster_round_trip(raster)
        case = out / scan
        case.mkdir(exist_ok=True)
        with ZipFile(path) as archive:
            entries = evaluator.file_map(archive)
            n = len(entries)
            images = np.lib.format.open_memmap(case / "images.npy", mode="w+", dtype=np.float16, shape=(n, 200, 150))
            target = np.lib.format.open_memmap(case / "positive.npy", mode="w+", dtype=np.uint8, shape=(n, 25, 150))
            references, offsets = [], [0]
            counts = Counter()
            for start in range(0, n, 16):
                chunk = entries[start:start + 16]
                native = [raster.image(evaluator.metaimage(archive, entry[1])) for entry in chunk]
                images[start:start + len(chunk)] = evaluator.Batch(native).images[:, 0]
                for i, entry in enumerate(chunk, start):
                    mask = evaluator.metaimage(archive, entry[2])
                    if mask.shape != (1080, 1920):
                        raise ValueError("unexpected annotation raster")
                    ref, outside = raster.mask(mask)
                    refs = ref.astype(np.float32)
                    references.append(refs)
                    offsets.append(offsets[-1] + len(refs))
                    pos = positive_set(ref, raster)
                    target[i] = np.packbits(pos, axis=0)
                    for value in np.unique(mask):
                        counts[f"mask_code_{int(value)}_frames"] += 1
                    components = pos[:1].sum(axis=0) + (pos[1:] & ~pos[:-1]).sum(axis=0)
                    counts.update(positive_frames=int(bool(len(ref))), trainable_frames=int(pos.any()),
                                  positive_columns=int(pos.any(axis=0).sum()), multi_interfaces=int((components > 1).sum()),
                                  target_depth_cells=int(pos.sum()), outside_ref=outside, reference_points=len(ref))
        images.flush()
        target.flush()
        del images, target
        np.savez(case / "reference.npz", frames=[e[0] for e in entries], points=np.concatenate(references),
                 offsets=np.asarray(offsets), valid=raster.valid)
        rows.append({"scan": scan, "subject": record["subject_id"], "modality": record["modality"],
                     "protocol": region(evaluator, record), "historical_selection": record["selection"],
                     "gel_pad": record["gel_pad"], "frames": n, "source_md5": record["labels_md5"],
                     "source_bytes": path.stat().st_size, "spacing_native_yx_mm": raster.spacing.tolist(),
                     "counts": dict(counts), "cache_sha256": {p.name: digest(p) for p in sorted(case.iterdir()) if p.is_file()}})
        counts["frames"] = n
        report.update(counts)
        print(f"Prepared annotation bundle {len(rows)}/{len(roster)} ({n} frames)", flush=True)
    if {r["subject"] for r in rows} != {r["subject_id"] for r in roster}:
        raise ValueError("A complete subject is missing from the archived adaptation cohort")
    manifest = {"scans": rows, "missing": missing, "folds": folds_for(roster), "aggregate": dict(report),
                "confirmed_negative_real_ray_count": 0,
                "target": "positive trace ray alternatives within 0.5 axial mm; all rays without trace unknown",
                "actor_input": "200x150 at 0.5 mm, V39 scanner viewport and per-image normalization"}
    (out / "manifest.json").write_text(json.dumps(manifest, sort_keys=True, indent=2) + "\n")
    print("Prepared real manifest", digest(out / "manifest.json"), dict(report), flush=True)


def common_args(parser):
    for name in ("v4", "external", "data", "output", "root", "prior", "v39"):
        parser.add_argument("--" + name, type=Path, required=True)
    return parser


if __name__ == "__main__":
    prepare(common_args(argparse.ArgumentParser(description=__doc__)).parse_args())
