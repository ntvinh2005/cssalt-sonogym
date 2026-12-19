"""Rescore the locked Cavalcanti cohort for every frozen detector on identical inputs."""

import argparse
from functools import lru_cache
import importlib.util
from io import BytesIO
import json
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np
from PIL import Image
import torch

from run_stage1_confirmation import file_sha256
from workflows.multi_anatomy.stage1_landmark_v6_data import check, sealed
from workflows.multi_anatomy.stage1_landmark_v81_data import receipt
from workflows.multi_anatomy.stage1_model_a_v2 import WideSurfaceUNet, columns
from workflows.multi_anatomy.stage1_model_a_v3 import configuration

ARMS = ("HISTORICAL", "CONTROL", "E1", "E2", "E3a", "E3b")
TRACKED_GROUPS = ("robotic_primary", "robotic_alternative_no_annotated_perpendicular", "handheld")
SOURCE = "stage1-model-a-v3-20261211"


def load_module(name, directory):
    spec = importlib.util.spec_from_file_location(name, directory / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def import_frozen_evaluator(previous):
    expected = {
        "evaluate.py": "a945ef231f4eec017467c13035e92040577f7b12c2bd12dfc332f532f2276638",
        "tracking.py": "6edab5f5c8166d70923317ed5f88dcda90630d26a1d8703f0becb58561d9bd2d",
        "summarize.py": "ef7952827552522bc2019a32afa357fcb94cc2bc1eb4703fd5be51bbe0282d5b",
        "freeze.py": "d9b3022c2f3b72816185217bbefc2fd803953cc38dd623c4858251c64a7f3824",
        "protocol.json": "069dabdafc797d5d6bc59e01cb11e4cc8da64e6b46a33a7c0d351c0098bff90f",
        "cohort_manifest.csv": "31b40722b4046145f8604060edccbb2e1580cefb44195cb25cb441a62f8437dd",
    }
    for file, digest in expected.items():
        check(previous / file, digest)
    load_module("freeze", previous)
    return tuple(load_module(name, previous) for name in ("evaluate", "tracking", "summarize"))


def checkpoints(root, out, threshold):
    old_dir = root / SOURCE / "fits/final/A2"
    frozen = sealed(out / "frozen.json")
    assert frozen["threshold"] == threshold == .45
    models, hashes = {}, {}
    for arm in ARMS:
        folder = old_dir if arm == "HISTORICAL" else out / "training" / arm / "fits/final/A2"
        info = sealed(folder / "seal.json")
        check(folder / "checkpoint.pt", info["checkpoint"])
        assert info["selected_epoch"] == 18 and info["threshold"] == threshold
        if arm == "HISTORICAL":
            assert info["checkpoint"] == frozen["historical_a2_sha256"]
        else:
            assert set(info["split"]["fit"]) == set(frozen["fit"]) and not info["split"]["selection"]
            assert set(info["split"]["held"]) == set(frozen["held"]) and not info["split"]["calibration"]
        model = WideSurfaceUNet().cuda().eval()
        model.load_state_dict(torch.load(folder / "checkpoint.pt", map_location="cuda", weights_only=True))
        models[arm] = model
        hashes[arm] = info["checkpoint"]
    return models, hashes


class DeviceBatch:
    def __init__(self, images):
        self.images = images

    def batch(self, indices):
        return self.images[indices], None


def predict(image_chunks, models, config, evaluator):
    all_columns = {arm: [] for arm in models}
    for chunk in image_chunks:
        # The archived evaluator stages normalized inputs as float16 before FP32 inference.
        image = evaluator.Batch(chunk).images
        batch = DeviceBatch(torch.from_numpy(image.astype(np.float32)).cuda())
        indices = np.arange(len(image))
        for arm, model in models.items():
            all_columns[arm].append(columns(model, batch, indices, config))
    return {arm: [np.concatenate(part) for part in zip(*chunks, strict=True)]
            for arm, chunks in all_columns.items()}


def annotated_chunks(archive, entries, raster, evaluator, size):
    for start in range(0, len(entries), size):
        yield [raster.image(evaluator.metaimage(archive, item[1])) for item in entries[start:start+size]]


def raw_chunks(archive, members, raster, size):
    for start in range(0, len(members), size):
        images = []
        for _, member in members[start:start+size]:
            with Image.open(BytesIO(archive.read(member))) as src:
                images.append(raster.image(np.asarray(src.convert("L"))))
        yield images


def track_all(record, models, config, evaluator, tracker, bases, previous):
    if record["selection"] not in TRACKED_GROUPS:
        return {"status": "outside_original_tracking_scope"}
    identifier = record["scan_id"]
    previous_path = previous / "visualizations" / identifier / "tracking.json"
    previous_status = json.loads(previous_path.read_text())["status"]
    if previous_status != "validated":
        return {"status": previous_status}
    full_columns = None
    projected = None
    plane_images = None
    original_full = tracker.infer_full
    original_projection = tracker.projected_references
    original_planes = tracker.image_plane_samples

    def decode(raw, members, raster, model, cfg):
        nonlocal full_columns
        if full_columns is None:
            full_columns = predict(raw_chunks(raw, members, raster, cfg["batch_size"]), models, cfg, evaluator)
            for rows, score, _ in full_columns.values():
                score[~raster.valid[rows, np.arange(rows.shape[1])]] = 0
        return full_columns[next(arm for arm, candidate in models.items() if candidate is model)]

    def project(path, raster, transform):
        nonlocal projected
        if projected is None:
            projected = original_projection(path, raster, transform)
        return projected

    def textures(raw, members, raster, transform):
        nonlocal plane_images
        if plane_images is None:
            plane_images = original_planes(raw, members, raster, transform)
        return plane_images

    tracker.infer_full = decode
    tracker.projected_references = project
    tracker.image_plane_samples = textures
    try:
        for arm, model in models.items():
            tracker.BASE = bases[arm]
            status = tracker.tracking(record, model, config)
            if status["status"] != previous_status:
                raise ValueError(f"{identifier}: tracking qualification drifted")
            print("3D", arm, identifier, status["raw_png_frames"], flush=True)
    finally:
        tracker.infer_full = original_full
        tracker.projected_references = original_projection
        tracker.image_plane_samples = original_planes
    return {"status": previous_status, "raw_frames": int(len(full_columns["HISTORICAL"][0]))}


def score_scan(record, models, config, evaluator, tracker, bases, previous, output, hashes):
    identifier = record["scan_id"]
    marker = output / "scans" / identifier / "receipt.json"
    if marker.with_suffix(".sha256").is_file():
        result = sealed(marker)
        if result["checkpoints"] != hashes:
            raise ValueError(f"{identifier}: checkpoint receipt differs")
        for path, digest in result["files"].items():
            check(output / path, digest)
        return result
    label_file = evaluator.DATA / f"{identifier}.labels.zip"
    evaluator.verify(label_file, record["labels_md5"])
    raster = evaluator.Raster(record["modality"])
    with ZipFile(label_file) as archive:
        entries = evaluator.file_map(archive)
        predictions = predict(annotated_chunks(archive, entries, raster, evaluator, config["batch_size"]),
                              models, config, evaluator)
    files = []
    for arm, (rows, score, none) in predictions.items():
        target = bases[arm] / "visualizations" / identifier
        target.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(target / "actor_columns.npz", frame=np.array([entry[0] for entry in entries]),
                            row=rows, confidence=score, none=none)
        files.append(target / "actor_columns.npz")
    for arm in models:
        evaluator.BASE = bases[arm]
        result = evaluator.annotations(models[arm], config, record, reuse_actor=True)
        assert result["annotated_frames"] == len(entries) and result["positive_mask_code"] == 2
        files += [bases[arm] / "visualizations" / identifier / name for name in ("scan.json", "frames.csv")]
    status = track_all(record, models, config, evaluator, tracker, bases, previous)
    if status["status"] == "validated":
        for arm in models:
            files.append(bases[arm] / "visualizations" / identifier / "reconstruction_metrics.json")
    marker.parent.mkdir(parents=True, exist_ok=True)
    result = {"scan": identifier, "annotated_frames": len(entries), "tracking": status, "checkpoints": hashes,
              "files": {str(path.relative_to(output)): file_sha256(path) for path in files}}
    receipt(marker, result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("previous", type=Path)
    parser.add_argument("data", type=Path)
    parser.add_argument("sim_artifacts", type=Path)
    parser.add_argument("campaign", type=Path)
    parser.add_argument("shard", type=int)
    parser.add_argument("shards", type=int)
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    evaluator, tracker, _ = import_frozen_evaluator(args.previous)
    roster = [r for r in evaluator.manifest().values() if r["partition"] == "heldout"]
    assert len(roster) == 16 and len({r["subject_id"] for r in roster}) == 8
    assert 0 <= args.shard < args.shards
    evaluator.DATA = tracker.DATA = args.data
    evaluator.verify = tracker.verify = lru_cache(maxsize=64)(evaluator.verify)
    evaluator.digest = tracker.digest = lru_cache(maxsize=64)(evaluator.digest)
    output = args.campaign / "cavalcanti_exploratory"
    models, hashes = checkpoints(args.sim_artifacts, args.campaign, evaluator.CONFIG["threshold"])
    bases = {arm: output / arm for arm in models}
    for base in bases.values():
        viz = base / "visualizations"
        viz.mkdir(parents=True, exist_ok=True)
        plotly = viz / "plotly-2.35.2.min.js"
        if not plotly.exists():
            plotly.symlink_to(args.previous / "visualizations/plotly-2.35.2.min.js")
    config = configuration()
    cases = [score_scan(record, models, config, evaluator, tracker, bases, args.previous, output, hashes)
             for record in roster[args.shard::args.shards]]
    receipt(output / f"shard-{args.shard}.json", {
        "evaluation": "exploratory_on_previously_inspected_cohort", "threshold": evaluator.CONFIG["threshold"],
        "cases": cases, "checkpoint_hashes": hashes,
    })


if __name__ == "__main__":
    main()
