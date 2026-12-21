"""Cache physical candidate features and trace-qualified labels for V40 B."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from scipy.spatial import cKDTree
import torch

from depth_candidates import candidates, true_peaks
from real import evaluation_module
from score import checkpoint
from workflows.multi_anatomy.stage1_model_a_v2 import WideSurfaceUNet
from workflows.multi_anatomy.stage1_model_a_v3 import configuration

ARMS = ("A", "HISTORICAL")
FEATURES = ("posterior", "mass_1mm", "none", "peak_margin", "depth_scaled",
            "lateral_scaled", "is_operating", "neighbor_mass", "source_A2")


def split_subjects(subjects):
    ordered = sorted(set(subjects))
    if len(ordered) != 9:
        raise ValueError(f"Expected nine annotated subjects, found {len(ordered)}")
    return [{"test": name, "validation": ordered[(i + 1) % len(ordered)],
             "training": [person for person in ordered if person not in
                          (name, ordered[(i + 1) % len(ordered)])]}
            for i, name in enumerate(ordered)]


def candidate_labels(row, col, ref, raster):
    """Train mark agreement only where a model ray contains an expert trace."""
    if len(ref) == 0:
        return np.full(len(row), -1, np.int8)
    points = raster.prediction(row, col)
    lateral = np.rint((ref[:, 1] - raster.offset[1] * raster.spacing[1]) / raster.scale).astype(int)
    traced = np.isin(col, lateral)
    distance = cKDTree(ref).query(points)[0]
    target = np.full(len(row), -1, np.int8)
    target[traced & (distance <= 1)] = 1
    target[traced & (distance >= 3)] = 0
    return target


def feature_pack(probabilities, decoded, raster, refs, arm):
    peak_rows = true_peaks(probabilities, raster.valid, raster.scale)[:, :3].transpose(0, 2, 1)
    bank = np.concatenate((decoded["operational"][..., None], peak_rows), axis=-1)
    for j in range(1, bank.shape[-1]):
        bank[..., j] = np.where(np.any(bank[..., :j] == bank[..., j:j+1], axis=-1), -1, bank[..., j])
    frame, col, rank = np.nonzero(bank >= 0)
    row = bank[frame, col, rank]
    posterior = np.asarray(probabilities[frame, row, col], np.float32)
    radius = round(1 / raster.scale)
    mass = np.zeros(len(row), np.float32)
    neighbor = np.zeros(len(row), np.float32)
    for delta in range(-radius, radius+1):
        h = np.clip(row+delta, 0, raster.valid.shape[0]-1)
        inside = (row+delta == h)
        mass += probabilities[frame, h, col] * inside
        for dc in (-1, 1):
            c = np.clip(col+dc, 0, raster.valid.shape[1]-1)
            neighbor += probabilities[frame, h, c] * inside / 2
    direct = np.asarray(decoded["op_confidence"][frame, col], np.float32)
    none = np.asarray(decoded["none"][frame, col], np.float32)
    depth = raster.prediction(row, col)[:, 0]
    features = np.column_stack((posterior, mass, none, mass-direct, depth/100,
                                (col-75)/75, rank == 0, neighbor,
                                np.full(len(row), arm == "HISTORICAL"))).astype(np.float32)
    sizes = np.bincount(frame, minlength=len(refs))
    bounds = np.r_[0, np.cumsum(sizes)]
    labels = np.concatenate([candidate_labels(row[a:b], col[a:b], ref, raster)
                             for a, b, ref in zip(bounds[:-1], bounds[1:], refs, strict=True)])
    return dict(frame=frame.astype(np.int32), col=col.astype(np.int16), row=row.astype(np.int16),
                rank=rank.astype(np.int8), label=labels, features=features, bounds=bounds)


def frozen(args, arm):
    source, digest = checkpoint(args.root, args.prior, args.v4/"artifacts/model-a-v4", arm)
    model = WideSurfaceUNet().to(args.device).eval()
    model.load_state_dict(torch.load(source, map_location=args.device, weights_only=True))
    return model, digest


def source_archive(args, record):
    for root in (args.data, args.extra):
        path = root / (record["scan_id"] + ".labels.zip")
        if path.is_file() and path.stat().st_size == int(record["labels_bytes"]):
            return path
    return None


def existing_artifact(args, evaluator, record):
    scan = record["scan_id"]
    path = source_archive(args, record)
    if path is None:
        raise FileNotFoundError("Verified source bundle not available")
    raster = evaluator.Raster(record["modality"])
    adaptation = args.extra.parent / "cache"
    manifest_path = adaptation / "manifest.json"
    if manifest_path.is_file():
        roster = json.loads(manifest_path.read_text())["scans"]
        matched = next((row for row in roster if row["scan"] == scan), None)
        if matched is not None:
            if matched["source_md5"] != record["labels_md5"]:
                raise ValueError("Adaptation cache reference provenance mismatch")
            case = adaptation / scan
            for name in ("images.npy", "reference.npz"):
                content = case / name
                with content.open("rb") as stream:
                    digest = sha256()
                    for piece in iter(lambda: stream.read(1024*1024), b""):
                        digest.update(piece)
                if digest.hexdigest() != matched["cache_sha256"][name]:
                    raise ValueError("Adaptation cache checksum mismatch")
            images = np.load(case / "images.npy", mmap_mode="r")
            with np.load(case / "reference.npz") as native:
                np.testing.assert_array_equal(native["valid"], raster.valid)
                coords, offsets = native["points"], native["offsets"]
                entries = [(i,) for i in native["frames"]]
                refs = [coords[a:b] for a, b in zip(offsets[:-1], offsets[1:], strict=True)]
            return raster, entries, refs, images, offsets
    evaluator.verify(path, record["labels_md5"])
    with ZipFile(path) as archive:
        entries = evaluator.file_map(archive)
        refs = [raster.mask(evaluator.metaimage(archive, e[2]))[0] for e in entries]
        raw = [raster.image(evaluator.metaimage(archive, e[1])) for e in entries]
    images = evaluator.Batch(raw).images.reshape(len(entries), *raster.valid.shape)
    offsets = np.r_[0, np.cumsum([len(r) for r in refs])]
    return raster, entries, refs, images, offsets


def compute_detector_cache(args, models, raster, images, arm):
    if arm not in models:
        models[arm] = frozen(args, arm)
    model, digest = models[arm]
    cfg = configuration()
    probability, decoded = [], []
    with torch.inference_mode():
        for start in range(0, len(images), cfg["batch_size"]):
            batch = torch.from_numpy(images[start:start+cfg["batch_size"], None].astype(np.float32)).to(args.device)
            p = model(batch).softmax(1)
            decoded.append(candidates(p, torch.from_numpy(raster.valid).to(args.device), raster.scale,
                                      round(cfg["neighborhood_mm"]/raster.scale)))
            probability.append(p.to(torch.float16).cpu().numpy())
    return digest, np.concatenate(probability), {
        key: np.concatenate([record[key] for record in decoded]) for key in decoded[0]}


def run(args):
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    args.output.mkdir(parents=True, exist_ok=True)
    _, evaluator, _, _ = evaluation_module(
        args.v4/"experiments/multi_anatomy/stage1_model_a_v4/vendor/cavalcanti_v3.py", args.external)
    evaluator.DATA = args.data
    roster = sorted([r for r in evaluator.manifest().values() if r["labels_md5"]],
                    key=lambda r: r["scan_id"])
    if len(roster) != 18:
        raise ValueError(f"Expected 18 label bundles in manifest, found {len(roster)}")
    folds = split_subjects(r["subject_id"] for r in roster)
    manifest = {"folds": folds, "scans": [], "missing": [], "features": FEATURES,
                "negative_class": "qualified traced ray, 3 mm or farther from a marked cortical trace"}
    loaded = {}
    for record in roster:
        scan = record["scan_id"]
        if source_archive(args, record) is None:
            manifest["missing"].append(scan)
            continue
        raster, entries, refs, images, offsets = existing_artifact(args, evaluator, record)
        hashes = {}
        cache = args.v39/"artifacts/stage1-v39/model_a/probabilities"/scan
        out = args.output/scan
        out.mkdir(exist_ok=True)
        np.savez(out/"observations.npz", images=images, reference=np.concatenate(refs).astype(np.float32),
                 offsets=offsets, origin=raster.offset*raster.spacing, scale=raster.scale,
                 area=float(raster.valid.sum()*raster.scale**2), valid=raster.valid)
        for arm in ARMS:
            if (cache/"seal.json").is_file():
                seal = json.loads((cache/"seal.json").read_text())
                if seal["annotation_archive_md5"] != record["labels_md5"]:
                    raise ValueError("Frozen cache annotation hash changed")
                if sha256(images.tobytes()).hexdigest() != seal["normalized_fp16_sha256"]:
                    raise ValueError("Detector cache did not use the same normalized image bytes")
                hashes[arm] = seal["checkpoint_hashes"][arm]
                with np.load(cache/f"{arm}.candidates.npz") as data:
                    np.testing.assert_array_equal(data["frame"], [e[0] for e in entries])
                    decoded = {k: data[k] for k in ("operational", "op_confidence", "none")}
                probability = np.load(cache/f"{arm}.probability.npy", mmap_mode="r")
            else:
                hashes[arm], probability, decoded = compute_detector_cache(args, loaded, raster, images, arm)
            np.savez(out/f"{arm}.npz", **feature_pack(probability, decoded, raster, refs, arm))
        manifest["scans"].append({"scan": scan, "subject": record["subject_id"], "modality": record["modality"],
                                  "protocol": record["protocol"], "historical_selection": record["selection"], "labels_md5": record["labels_md5"],
                                  "frames": len(entries), "checkpoints": hashes,
                                  "positive_frames": sum(bool(len(r)) for r in refs)})
        print("prepared", len(manifest["scans"]), len(entries), flush=True)
    if {r["subject"] for r in manifest["scans"]} != set(f["test"] for f in folds):
        raise ValueError("Missing an entire outer subject")
    (args.output/"manifest.json").write_text(json.dumps(manifest, indent=2)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("v39", "v4", "root", "prior", "external", "data", "extra", "output"):
        parser.add_argument("--"+key, type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    run(parser.parse_args())
