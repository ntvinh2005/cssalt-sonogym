"""Prepare and verify partition-authorized V10.1 simulator acquisitions."""

import argparse
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter, time_ns

import nibabel as nib
import numpy as np
import torch
import yaml

from run_stage1_confirmation import file_sha256, read_json, validate_seal
from .convert import RES_MM, convert, verify_package
from .source import CASE
from .stage1_landmark_v6_data import check, fusion_membership, sealed
from .stage1_landmark_v81_data import receipt, reconstruct_case
from .stage1_landmark_v81_prepare import RASTER, crop_case
from .stage1_multilane_actor import public_frames
from .stage1_multilane_clouds import read_cloud
from .stage1_multilane_plan import TEMPLATE, grid, setup

ROLES = {
    "fitting": "new_training",
    "calibration": "prospective_calibration",
    "held": "independent_evaluation",
}
SPINE_WEIGHTS = "384b6ead3dd4df2b34d3fc6dc1d72c845dab76807b237a488c91d56758c06938"
SEED = 2026127100


def authorize(partitions, case):
    manifest = sealed(partitions)
    ordered = [key for split in ROLES for key in manifest[split]]
    protected = set(manifest["D8"]) | set(manifest["reserved_metadata_only"])
    historical = manifest["historical"]
    if isinstance(historical, dict):
        historical = [case for values in historical.values()
                      for case in (values if isinstance(values, list) else [values])]
    protected.update(historical)
    if len(ordered) != len(set(ordered)) or set(ordered) & protected:
        raise ValueError("New partitions overlap each other or protected anatomy IDs")
    if not CASE.fullmatch(case) or case not in ordered:
        raise ValueError(f"{case}: outside the frozen new cohorts")
    role = next(role for split, role in ROLES.items() if case in manifest[split])
    return role, ordered


def verify_preparation(data, partitions, case):
    role, _ = authorize(partitions, case)
    receipt_path = data / "preparation.json"
    preparation = sealed(receipt_path)
    check(partitions, preparation["partitions_sha256"])
    if preparation["anatomy"] != case or preparation["role"] != role:
        raise ValueError("Prepared anatomy differs from the frozen partition")
    for name, digest in preparation["files"].items():
        check(data / name, digest)
    verify_package(data / "packages" / case)
    return preparation


def prepare(data, source, partitions, case):
    role, ordered = authorize(partitions, case)
    if data.name != case or source.name != case:
        raise ValueError("Case directories must use the frozen source anatomy ID")
    data.mkdir(parents=True, exist_ok=True)
    if (data / "preparation.json").exists():
        previous = verify_preparation(data, partitions, case)
        native = read_json(source / "provenance.json")
        check(source / "ct.nii.gz", previous["native_ct_sha256"])
        if native["case_id"] != case:
            raise ValueError("Source anatomy differs from completed preparation")
        return previous
    started = perf_counter()
    package = data / "packages" / case
    native = read_json(source / "provenance.json")
    if (native["case_id"] != case or native["version"] != "2.0.1"
            or native["partition_sha256"] != file_sha256(partitions)):
        raise ValueError("Source anatomy or CT release differs from the frozen partition")
    def progress(stage):
        elapsed = perf_counter() - started
        print(f"{case} conversion +{elapsed:.1f}s {stage}", flush=True)

    conversion = convert(source, package, progress=progress)
    observed = {name: digest for name, digest in conversion["source_hashes"].items()
                if name != "provenance.json"}
    if observed != native["files_sha256"]:
        raise ValueError("Converted files differ from the archive extraction receipt")
    convert_seconds = perf_counter() - started
    label = package / "combined_label_map.nii.gz"
    volume = nib.load(label)
    if nib.aff2axcodes(volume.affine) != ("R", "A", "S") or not np.allclose(
            nib.affines.voxel_sizes(volume.affine), RES_MM, atol=.01, rtol=0):
        raise ValueError("Processed geometry must have the canonical 1.5 mm grid")
    if not np.allclose(volume.affine, nib.load(package / "ct.nii.gz").affine, atol=1e-5, rtol=0):
        raise ValueError("Processed CT and acoustic labels do not align")
    counts = np.bincount(np.asarray(volume.dataobj, dtype=np.uint8).ravel(), minlength=121)
    if np.any(counts[[25, 27, 28, 29, 30, 31]] == 0):
        raise ValueError("Processed sacrum or lumbar vertebra missing")
    del volume
    transforms = read_json(package / "transforms.json")
    robot_axes = np.asarray(transforms["index_to_robot_base_m_at_configured_reset"])[:3, :3]
    expected = np.asarray([[0, 0, -1], [1, 0, 0], [0, -1, 0]]) * RES_MM / 1000
    if not np.allclose(robot_axes, expected, atol=1e-5, rtol=0):
        raise ValueError("Unexpected robot-base cranial, lateral or posterior orientation")

    raster_path = data / "raster.json"
    raster = {**read_json(RASTER), "capture_cases": ordered, "development_cases": ordered,
              "first_seed": SEED}
    receipt(raster_path, raster)
    crop_path = data / "privileged" / "ct_inputs" / f"{case}_0000.nii.gz"
    crop_path.parent.mkdir(parents=True, exist_ok=True)
    crop = crop_case(source / "ct.nii.gz", label, crop_path)
    prepared = data / "prepared"
    if prepared.exists():
        prepared.rename(data / f"prepared.interrupted-{time_ns()}")
    prepared.mkdir()
    audit = setup(case, data / "packages", package, raster, prepared, yaml.safe_load(TEMPLATE.read_text()), raster_path)
    receipt(prepared / "boundary_audit.json", {case: audit})
    inventory = {
        "anatomy": case, "role": role, "crop": crop, "processed_labels": str(label),
        "processed_labels_sha256": file_sha256(label), "planned_samples": audit["planned_samples"],
        "preparation_seconds": perf_counter() - started,
    }
    receipt(data / "anatomy_inventory.json", {"anatomies": {case: inventory}})
    files = [raster_path, prepared / "boundary_audit.json", data / "anatomy_inventory.json", crop_path,
             package / "manifest.json"]
    for stage in ("preflight", "raster"):
        schedule = prepared / "schedule" / f"{case}_{stage}"
        validate_seal(schedule / "actor_capture.yaml")
        files.extend(schedule / name for name in ("actor_capture.yaml", "guidance.yaml"))
    report = {
        "anatomy": case, "role": role, "native_ct_sha256": native["ct_sha256"], "processed_shape": conversion["processed_shape"],
        "partitions_sha256": file_sha256(partitions), "source_archive_md5": native["verified_md5"],
        "conversion_seconds": convert_seconds, "preparation_seconds": perf_counter() - started,
        "static_admissible_samples": audit["static_admissible_samples"], "planned_samples": audit["planned_samples"],
        "native_ct_roundtrip_max_mm": transforms["native_ct_roundtrip_max_mm"],
        "processed_owner_counts": {str(code): int(counts[code]) for code in range(25, 32)},
        "files": {str(path.relative_to(data)): file_sha256(path) for path in files},
    }
    receipt(data / "preparation.json", report)
    return report


def verify_capture(data, partitions, case):
    preparation = verify_preparation(data, partitions, case)
    existing = data / "capture.json"
    if existing.is_file():
        capture = sealed(existing)
        check(data / "preparation.json", capture["preparation_sha256"])
        for name, digest in capture["files"].items():
            check(data / name, digest)
        return capture
    raster = sealed(data / "raster.json")
    all_lanes, all_positions = grid(raster)
    counters = {}
    files = {}
    for stage in ("preflight", "raster"):
        session = f"{case}_{stage}"
        destination = data / "acquisitions" / session
        summary_path = destination / "summary.json"
        exit_file = destination / "exit_code.txt"
        exit_status = int(exit_file.read_text()) if exit_file.is_file() else None
        if exit_status != 0 or not summary_path.is_file():
            raise ValueError(f"{case} {stage} did not finish (launcher exit={exit_status}), see {destination}")
        summary = read_json(summary_path)
        protocol = data / "prepared/schedule" / session / "actor_capture.yaml"
        check(protocol, summary["protocol_sha256"])
        if (summary["session_id"] != session or summary["status"] == "FAILED"
                or summary["valid_raster_samples"] < 6 or summary["lanes_with_observations"] < 2
                or summary["raw_to_acoustic_bone_mismatch_pixels"]):
            raise ValueError(f"Unusable synchronized {stage} acquisition for {case}")
        seen = 0
        lanes = set()
        for meta, _, _ in public_frames(destination / "public"):
            seen += 1
            if "lane_id" in meta:
                lanes.add(meta["lane_id"])
        if (seen != summary["valid_raster_samples"] + 1 or len(lanes) != summary["lanes_with_observations"]
                or summary["frame_count"] != seen):
            raise ValueError(f"Public frames differ from the {stage} acquisition receipt")
        if stage == "raster" and (summary["planned_raster_samples"] != len(all_lanes) * len(all_positions)
                                   or summary["planned_lanes"] != len(all_lanes)):
            raise ValueError("Raster differs from the frozen physical footprint")
        for name in ("exit_code.txt", "summary.json", "public/frames.jsonl", "public/ultrasound.npz",
                     "privileged/annotations.jsonl", "privileged/raw_labels.npz"):
            path = destination / name
            files[str(path.relative_to(data))] = file_sha256(path)
        counters[stage] = summary
    report = {
        "anatomy": case, "role": preparation["role"], "preparation_sha256": file_sha256(data / "preparation.json"),
        "sessions": counters, "files": files,
    }
    receipt(existing, report)
    return report


def reconstruct(data, partitions, case, source, prior, v51):
    capture = verify_capture(data, partitions, case)
    dst = data / "actor" / case
    status = data / "reconstruction.json"
    if status.is_file():
        report = sealed(status)
        check(data / "capture.json", report["capture_sha256"])
        for name, digest in report["files"].items():
            check(dst / name, digest)
        return report
    if dst.exists():
        dst.rename(dst.with_name(f"{case}.interrupted-{time_ns()}"))
    reconstruct_case(data, source, prior, v51, case, allowed_cases=(case,))
    actor = sealed(dst / "actor.json")
    timing = sealed(dst / "timing.json")
    for name, digest in actor["files"].items():
        check(dst / name, digest)
    raw, fused = (read_cloud(dst / f"A_{kind}.npz") for kind in ("raw", "fused"))
    if not len(raw["xyz_mm"]) or not len(fused["xyz_mm"]):
        raise ValueError("Frozen Model A produced no measured returns")
    fusion_membership(raw, fused, RES_MM)
    with np.load(dst / "clusters.npz", allow_pickle=False) as predictions:
        np.testing.assert_array_equal(predictions["xyz_mm"], fused["xyz_mm"])
        np.testing.assert_array_equal(predictions["vertex_index"], np.arange(len(fused["xyz_mm"])))
        if not np.isfinite(predictions["probability"]).all():
            raise ValueError("Non-finite frozen R2 probabilities")
    public_root = f"acquisitions/{case}_raster/public"
    for name, asset in (("public_frames_sha256", "frames.jsonl"),
                        ("public_ultrasound_sha256", "ultrasound.npz")):
        if capture["files"][f"{public_root}/{asset}"] != actor[name]:
            raise ValueError("Frozen Model A received different public inputs")
    report = {
        "anatomy": case, "role": capture["role"], "capture_sha256": file_sha256(data / "capture.json"),
        "raw_returns": len(raw["xyz_mm"]), "measured_vertices": len(fused["xyz_mm"]),
        "raw_to_fused_verified": True, "original_indices_verified": True,
        "frozen_model_a_checkpoint_sha256": actor["checkpoint_sha256"],
        "valid_raster_frames": actor["raster_frames"], **timing,
        "files": {name: file_sha256(dst / name) for name in
                  ("actor.json", "A_raw.npz", "A_fused.npz", "clusters.npz", "timing.json")},
    }
    receipt(status, report)
    return report


def verify_spine(data, partitions, case, archive):
    prep = verify_preparation(data, partitions, case)
    check(archive, SPINE_WEIGHTS)
    model_path = data / "privileged/ct_semantic" / f"{case}.nii.gz"
    inventory = sealed(data / "anatomy_inventory.json")["anatomies"][case]
    output = nib.load(model_path)
    crop = inventory["crop"]
    if tuple(output.shape) != tuple(crop["crop_shape"]) or not np.allclose(
            output.affine, crop["crop_affine"], atol=1e-4, rtol=0):
        raise ValueError("Spine Subregions prediction differs from its native crop geometry")
    labels = np.asarray(output.dataobj, dtype=np.uint8)
    if labels.max() > 7:
        raise ValueError("Spine Subregions prediction contains unsupported label codes")
    row = {"anatomy": case, "role": prep["role"], "crop_sha256": crop["crop_sha256"],
           "subregion_sha256": file_sha256(model_path), "weights_archive_sha256": SPINE_WEIGHTS,
           "checkpoint": "Task005/3d_fullres/fold_0/model_final_checkpoint",
           "native_subregion_counts": np.bincount(labels.ravel(), minlength=8).tolist()}
    seal_path = model_path.with_name(f"{case}.json")
    if seal_path.is_file():
        if sealed(seal_path) != row:
            raise ValueError("Sealed Spine Subregions prediction changed")
    else:
        receipt(seal_path, row)
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("prepare", "verify-preparation", "capture", "reconstruct", "spine"))
    parser.add_argument("data", type=Path)
    parser.add_argument("partitions", type=Path)
    parser.add_argument("case")
    parser.add_argument("inputs", nargs="*", type=Path)
    args = parser.parse_args()
    function, count = {
        "prepare": (prepare, 1), "verify-preparation": (verify_preparation, 0),
        "capture": (verify_capture, 0), "reconstruct": (reconstruct, 3), "spine": (verify_spine, 1),
    }[args.phase]
    if len(args.inputs) != count:
        parser.error(f"{args.phase} requires {count} additional paths")
    if args.phase == "prepare":
        report = function(args.data, args.inputs[0], args.partitions, args.case)
    else:
        report = function(args.data, args.partitions, args.case, *args.inputs)
    print(datetime.now(timezone.utc).isoformat(), args.phase, args.case, report, flush=True)


if __name__ == "__main__":
    main()
