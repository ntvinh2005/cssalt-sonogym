"""Archive the recovery evidence and verify the payload checksums."""

import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np

from two_stage_navigation.contracts import ultrasound_sha256
from workflows.mbb_direct_sonographic.prepare import verify, write_json
from .zero_shot_package import file_hash


def verify_data(study):
    standard = json.loads((study / "results/dataset_manifest.json").read_text())["frames"]
    depth_path = study / "s0058-depth/depth_dataset.json"
    alternative = json.loads(depth_path.read_text())["frames"] if depth_path.is_file() else []
    rows = [*standard, *alternative]
    if (len({r["frame_sha256"] for r in rows}) != len(rows) or
            any(r["partition"] != "development" for r in rows)):
        raise ValueError("Duplicate hashes or out-of-scope partitions in the combined inventory")
    labels, predictions = {}, {}
    for row in rows:
        image = np.load(row["public_bmode_path"], allow_pickle=False)
        expected_shape = tuple(row.get("image_shape", [200, 150]))
        if image.shape != expected_shape or ultrasound_sha256(image) != row["frame_sha256"]:
            raise ValueError("Image geometry or hash differs from the sealed capture ledger")
        label = row["label_archive"]
        checks = labels.setdefault(label, [])
        checks.append(row)
        if "inference_archive" in row:
            predictions.setdefault(row["inference_archive"], []).append(row)
        if not Path(row["native_frame_path"]).is_file():
            raise FileNotFoundError(row["native_frame_path"])
    for path, group in labels.items():
        verify(Path(path), group[0]["label_archive_sha256"])
        with np.load(path, allow_pickle=False) as data:
            valid = data["valid_target_supervision_mask"]
            observed = data["target_visibility_mask"]
            for row in group:
                i = row["label_archive_index"]
                if int(valid[i].sum()) != row["target_valid_pixels"] or int(observed[i].any(axis=0).sum()) != row["image_supported_core_columns"]:
                    raise ValueError("Visibility or loss mask differs from the frame report")
                if row["visibility"] in {"VISIBILITY_UNCERTAIN", "TARGET_OCCLUDED"} and valid[i].any():
                    raise ValueError("Unresolved evidence has supervised pixels")
    for path, group in predictions.items():
        target = Path(path)
        seal = json.loads(target.with_name("prediction_seal.json").read_text())
        verify(target, seal["prediction_sha256"])
        verify(target.with_name("candidates.json"), seal["candidate_sha256"])
        for row in group:
            if seal["frame_sha256"][row["inference_archive_index"]] != row["frame_sha256"]:
                raise ValueError("Prediction belongs to a different captured image")
    write_json(study / "results/data_verification.json",
               {"standard_unique_verified": len(standard), "alternative_unique_verified": len(alternative),
                "verified_label_archives": len(labels), "verified_prediction_archives": len(predictions)})


def selection(study):
    for filename in ("REPORT.md", "FINAL_STATUS.txt", "REPRODUCE.sh", "jobs.txt",
                     "slurm_accounting.psv", "regression.log", "frozen_integrity.json"):
        yield study / filename
    for path in (study / "results").rglob("*"):
        if path.is_file():
            yield path
    for name in ("s1082", "s1365", "s0058-depth"):
        case = study / name
        for filename in ("plan.json", "survey.json", "depth_geometry.json", "depth_geometry_original_count_receipt.json",
                         "depth_dataset.json", "depth_dataset.csv"):
            path = case / filename
            if path.is_file():
                yield path
        for episode in sorted(case.glob("episode-*")):
            for filename in ("protocol.json", "primary_manifest.json", "primary_manifest.sha256",
                             "guidance.yaml", "capture/capture_summary.json", "capture/attempts.jsonl",
                             "inference/prediction_seal.json", "evaluation/results.json"):
                path = episode / filename
                if path.is_file():
                    yield path


def package(study, output):
    verify_data(study)
    checks = {path.relative_to(study).as_posix(): file_hash(path) for path in selection(study)}
    tmp = output.with_suffix(".tmp")
    with ZipFile(tmp, "x", compression=ZIP_DEFLATED, compresslevel=6) as archive:
        for name in sorted(checks):
            archive.write(study / name, name)
        archive.writestr("SHA256SUMS", "".join(f"{checks[name]}  {name}\n" for name in sorted(checks)))
    with ZipFile(tmp) as archive:
        if archive.testzip() is not None or len(archive.namelist()) != len(checks) + 1:
            raise ValueError("Review archive failed CRC or entry-count verification")
        for name, sha in checks.items():
            if hashlib.sha256(archive.read(name)).hexdigest() != sha:
                raise ValueError(f"Review archive payload hash failed: {name}")
    tmp.rename(output)
    print(len(checks), output.stat().st_size, file_hash(output), output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    package(args.study, args.output)
