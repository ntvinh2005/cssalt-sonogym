"""Label acquired frames and audit anatomical observability without model inference."""

import argparse
from collections import Counter
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy.spatial import cKDTree
import yaml

from workflows.mbb_direct_sonographic.prepare import digest, read_json, verify, write_json
from workflows.mbb_direct_target_learning.label_pilot import NEGATIVE, POSITIVE
from workflows.mbb_target_guided.evaluate import capture_records, ledger, readiness, result_reason
from workflows.mbb_target_guided.survey import CONVERSION, ECHO, HISTORICAL, family
from workflows.mbb_target_training.data import label_record
from .expansion_plan import DEVELOPMENT, VALIDATION
from .recovery_dataset import near_poses
from .zero_shot_labels import label
from .zero_shot_prepare import HISTORICAL_CAPTURE, SPLIT, SPLIT_SHA


def label_case(study, packages, case):
    verify(SPLIT, SPLIT_SHA)
    base = study / case
    package = packages / case
    verify(ECHO, read_json(HISTORICAL_CAPTURE)["echo_rules_sha256"])
    echo, pilot = read_json(ECHO), read_json(HISTORICAL)["pilot"]
    plan = read_json(base / "plan.json")
    protocol = read_json(base / "protocol.json")
    if case not in read_json(SPLIT)[plan["partition"]]:
        raise ValueError("Capture uses an unexpected patient partition")
    reference = base / "reference.npz"
    verify(reference, protocol["reference_sha256"])
    provenance = read_json(base / "reference_and_geometry.json")
    verify(Path(provenance["reference"]["reviewed_file"]), provenance["reference"]["reviewed_sha256"])
    with np.load(reference, allow_pickle=False) as source:
        core, envelope = source["annotation_core"], source["annotation_uncertainty_region"]
    label_file = package / "combined_label_map.nii.gz"
    asset = read_json(package / "manifest.json")
    verify(label_file, provenance["processed_labels_sha256"])
    nii = nib.load(label_file)
    volume = np.asarray(nii.dataobj, dtype=np.uint8)
    bone = [int(k) for k, v in yaml.safe_load(CONVERSION.read_text()).items() if v == 13]
    context = core, envelope, cKDTree(core), bone, echo, pilot
    survey = {row["candidate_id"]: row for row in read_json(base / "survey.json")}

    frames, attempts, seen = [], {}, set()
    for episode in sorted(base.glob("episode-*")):
        schedule_file = episode / "primary_manifest.json"
        sealed_hash = (episode / "primary_manifest.sha256").read_text().split()[0]
        verify(schedule_file, sealed_hash)
        schedule = read_json(schedule_file)
        verify(episode / "protocol.json", schedule["configuration_sha256"])
        verify(episode / "survey.json", schedule["survey_sha256"])
        capture = episode / "capture"
        if not (capture / "capture_summary.json").is_file():
            attempts[episode.name] = {"capture_completed": False,
                                      "attempt_ledger": ledger(capture / "attempts.jsonl"),
                                      "planned": len(schedule["waypoints"])}
            continue
        summary, public, native, dispositions = capture_records(capture, schedule, sealed_hash)
        attempts[episode.name] = {"capture_completed": True, "summary": summary,
                                  "dispositions": dispositions, "schedule_sha256": sealed_hash,
                                  "attempt_ledger": ledger(capture / "attempts.jsonl")}
        rows, arrays = [], []
        for frame, pose in zip(public, native, strict=True):
            if not frame["image_valid"]:
                continue
            i = frame["frame_sequence"]
            image_path = capture / "public" / f"bmode_{i:03d}.npy"
            native_path = capture / "privileged" / f"native_{i:03d}.npz"
            image = np.load(image_path, allow_pickle=False)
            with np.load(native_path, allow_pickle=False) as data:
                evidence, labels, _ = label(image, data["human_img_coords"], nii.affine, volume, frame, pose, context,
                                            include_level_masks=True)
            width = np.asarray(pose["human_to_ee_rotation_columns"])[:, 0]
            angle = np.arctan2(width[2], width[0]) % np.pi
            if angle < np.deg2rad(20):
                angle = np.pi - angle
            difficult = evidence["visibility"] in NEGATIVE and (
                frame["purpose"] in {"competing_l4", "in_plane_near_miss", "geometric_occlusion"}
                or evidence["first_visible_L4_columns"] >= 20)
            ident = frame["frame_sha256"]
            duplicate = ident in seen
            seen.add(ident)
            session = f"{case}-{frame['seed']}"
            rows.append({**frame, **evidence, "anatomy": case, "partition": plan["partition"],
                         "difficult_supervised_negative": difficult, "eligible_for_gate": not duplicate,
                         "executed_plane_family": family(angle), "planned_first_hit_columns":
                             survey[frame["candidate_id"]]["potential_first_hit_columns"],
                         "geometry_echo_disposition": result_reason(evidence),
                         "dataset_session_id": session, "dataset_acquisition_id": f"{session}:{frame['acquisition_id']}",
                         "source_ct_sha256": provenance["native_CT_sha256"],
                         "reviewed_reference_sha256": provenance["reference"]["reviewed_sha256"],
                         "reference_npz_sha256": protocol["reference_sha256"],
                         "patient_package_manifest_sha256": digest(package / "manifest.json"),
                         "simulator_conversion": asset["conversion"], "label_archive_index": len(rows),
                         "processed_segmentation_sha256": provenance["processed_labels_sha256"],
                         "public_bmode_path": str(image_path), "native_frame_path": str(native_path),
                         "capture_directory": str(capture), "historical_role": "expansion_acquisition",
                         "source_manifest": str(schedule_file), "source_manifest_sha256": sealed_hash,
                         "acquisition_configuration": "standard_depth_200x150_at_0.5mm",
                         "acquisition_configuration_sha256": schedule["configuration_sha256"],
                         "eligible_for_future_fit": plan["partition"] == "development" and
                             evidence["visibility"] in POSITIVE | NEGATIVE})
            masks = labels["valid_target_supervision_mask"]
            if (masks & labels["target_uncertainty_mask"] & ~labels["target_visibility_mask"]).any():
                raise ValueError("Unconfirmed uncertainty leaked into target supervision")
            arrays.append(labels)
        if rows:
            merged = {k: np.stack([x[k] for x in arrays]) for k in arrays[0]}
            destination = episode / "labels.npz"
            for i, row in enumerate(rows):
                label_record(row, merged, i, require_semantic=False)
            np.savez_compressed(destination, **merged)
            receipt = digest(destination)
            for row in rows:
                row.update(label_archive=str(destination), label_archive_sha256=receipt)
            frames.extend(rows)
    measures, checks, _, _, verdict = readiness(frames, echo, protocol)
    dispositions = Counter(v for episode in attempts.values() for v in episode.get("dispositions", {}).values())
    status = {"case": case, "partition": plan["partition"], "visibility": dict(Counter(
                  r["visibility"] for r in frames if r["eligible_for_gate"])),
              "valid_frames": len(frames), "unique_valid_frames": sum(r["eligible_for_gate"] for r in frames),
              "hard_negatives": sum(r["eligible_for_gate"] and r["difficult_supervised_negative"] for r in frames),
              "gate": verdict, "gate_measures": measures, "checks": checks,
              "outcomes": dict(dispositions), "attempts": attempts,
              "near_pose_audit": near_poses([r for r in frames if r["eligible_for_gate"]], echo),
              "model_inference_executed": False}
    write_json(base / "labeled_frames.json", frames)
    write_json(base / "labeling_report.json", status)
    print(case, status["visibility"], verdict, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, required=True)
    parser.add_argument("--packages", type=Path, required=True)
    parser.add_argument("--case", choices=DEVELOPMENT + VALIDATION, required=True)
    args = parser.parse_args()
    label_case(args.study, args.packages, args.case)
