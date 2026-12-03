"""Audit Phase 1 reference coverage and freeze assisted physical sweep schedules."""

import argparse
import json
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy.ndimage import label as components
import torch
import yaml

from two_stage_navigation.stage1_pipeline import GROUP_A_LABELS
from run_stage1_confirmation import file_sha256, write_json, write_seal

PROTOCOL = Path("experiments/multi_anatomy/stage1_generalization/protocol.json")
LEGACY = Path("experiments/unity_two_stage_transfer/stage1_group_a_confirmation_actor_protocol_v1.yaml")
CLASSES = ("sacrum", "S1", "L5", "L4", "L3", "L2", "L1")
NATIVE = ("sacrum", *(f"vertebrae_{level}" for level in CLASSES[1:]))


def require_hash(path, expected):
    actual = file_sha256(path)
    if actual != expected:
        raise ValueError(f"checksum mismatch: {path}")
    return actual


def study():
    protocol = json.loads(PROTOCOL.read_text())
    reference = protocol["medical_technical_reference"]
    require_hash(Path(reference["path"]), reference["sha256"])
    split_path = Path(protocol["split"])
    require_hash(split_path, protocol["split_sha256"])
    split = json.loads(split_path.read_text())
    return protocol, split


def audit_case(data, case, identity):
    native = data / "native" / case
    package = data / "sonogym-phase31" / case
    manifest = json.loads((package / "manifest.json").read_text())
    if manifest["case_id"] != case or manifest["source"]["ct_sha256"] != identity["ct_sha256"]:
        raise ValueError(f"package identity does not match locked split: {case}")
    ct_file = native / "ct.nii.gz"
    require_hash(ct_file, identity["ct_sha256"])
    label_file = package / "combined_label_map.nii.gz"
    label_hash = require_hash(label_file, manifest["outputs"][label_file.name])
    ct, lbl = nib.load(ct_file), nib.load(label_file)
    transform = json.loads((package / "transforms.json").read_text())
    native_to_processed = np.linalg.solve(lbl.affine, ct.affine)
    if not (np.allclose(transform["image_to_ct_ras_mm"], lbl.affine, atol=1e-5)
            and np.allclose(transform["native_index_to_processed_index"], native_to_processed, atol=1e-5)
            and tuple(nib.aff2axcodes(lbl.affine)) == ("R", "A", "S")
            and np.allclose(nib.affines.voxel_sizes(lbl.affine), 1.5)):
        raise ValueError(f"coordinate contract failed: {case}")
    raw = np.asarray(lbl.dataobj, dtype=np.uint8)
    records = {}
    for number, name, mask_name in zip(GROUP_A_LABELS, CLASSES, NATIVE):
        mask_rel = f"segmentations/{mask_name}.nii.gz"
        mask_file = native / mask_rel
        item = {"raw_label": number, "native_mask": mask_rel, "status": "MISSING"}
        records[name] = item
        if not mask_file.is_file():
            continue
        mask_hash = require_hash(mask_file, manifest["source_hashes"][mask_rel])
        mask = nib.load(mask_file)
        if mask.shape != ct.shape or not np.allclose(mask.affine, ct.affine, atol=.02, rtol=0):
            raise ValueError(f"native mask lattice mismatch: {case}/{name}")
        source = np.argwhere(np.asanyarray(mask.dataobj) != 0)
        aligned = np.argwhere(raw == number)
        item.update(native_mask_sha256=mask_hash, native_voxels=len(source), processed_voxels=len(aligned))
        if not len(source) or not len(aligned):
            continue
        lo, hi = source.min(0), source.max(0)
        truncation = bool((lo == 0).any() or (hi == np.array(ct.shape) - 1).any())
        centroid = aligned.mean(0)
        in_native = np.rint(nib.affines.apply_affine(np.linalg.inv(native_to_processed), aligned)).astype(int)
        inside = ((in_native >= 0) & (in_native < ct.shape)).all(axis=1)
        upstream = np.asanyarray(mask.dataobj)
        correspondence = np.count_nonzero(upstream[tuple(in_native[inside].T)]) / len(aligned)
        shape_lo, shape_hi = aligned.min(0), aligned.max(0) + 1
        roi = tuple(slice(int(a), int(b)) for a, b in zip(shape_lo, shape_hi))
        regions, total = components(raw[roi] == number)
        main_fraction = np.bincount(regions.ravel())[1:].max() / len(aligned)
        item.update(
            status="USABLE" if not truncation and main_fraction >= .9 and correspondence >= .95 else "REVIEW",
            touches_native_field_boundary=truncation,
            processed_to_native_label_fraction=float(correspondence),
            connected_components=int(total), largest_component_fraction=float(main_fraction),
            centroid_index=centroid.tolist(), centroid_ras_mm=nib.affines.apply_affine(lbl.affine, centroid).tolist(),
            index_bounds=[shape_lo.tolist(), (shape_hi - 1).tolist()],
            posterior_face_depth_index_p20=float(np.quantile(aligned[:, 1], .20)),
        )
    present = [records[name]["centroid_index"][2] for name in CLASSES if "centroid_index" in records[name]]
    order = all(a < b for a, b in zip(present, present[1:]))
    usable = [name for name in CLASSES if records[name]["status"] == "USABLE"]
    floor = torch.load(package / "body_lowest_y_array.pt", weights_only=True, map_location="cpu").numpy()
    return {
        "case": case, "native_ct_sha256": identity["ct_sha256"], "processed_label_sha256": label_hash,
        "package_manifest_sha256": file_sha256(package / "manifest.json"),
        "native_axes": list(nib.aff2axcodes(ct.affine)), "native_shape": list(ct.shape),
        "native_spacing_mm": nib.affines.voxel_sizes(ct.affine).tolist(), "processed_shape": list(lbl.shape),
        "processed_affine_ras_mm": lbl.affine.tolist(), "native_to_processed": native_to_processed.tolist(),
        "classes": records, "usable_levels": usable, "centroid_order_valid": order,
        "reference_category": "FULL_ANATOMY" if order and len(usable) == 7 else
        "LOWER_LUMBAR_ANATOMY" if order and {"S1", "L4", "L5"} <= set(usable) else "PARTIAL_OR_INSUFFICIENT",
    }, package, floor, transform


def freeze_capture(out, package, floor, transform, study_protocol, case_index, partition):
    cfg = yaml.safe_load((package / "guidance.yaml").read_text())
    plan = study_protocol["acquisition"]
    legacy = yaml.safe_load(LEGACY.read_text())
    move = legacy["geometry"]["movement_policy"]
    assert move["maximum_tracking_position_error_mm"] == plan["tracking_position_mm"]
    assert move["maximum_tracking_orientation_error_deg"] == plan["tracking_orientation_deg"]
    x, surface_y, z = map(int, transform["posterior_skin_anchor_index"])
    max_dy = plan["contact_max_height_delta_mm"] / plan["physical_step_mm"]
    session_dir = out / "schedule"
    session_dir.mkdir(parents=True, exist_ok=True)
    requests = []
    for idx, (angle, lateral, shift) in enumerate(zip(plan["angles_rad"], plan["lateral_offsets_index"],
                                                     plan["start_shifts_index"])):
        # The existing placement is assisted. Limits depend solely on a bounded skin corridor.
        lateral_center = x + lateral
        zlo = max(2, z - plan["half_corridor_index"])
        zhi = min(floor.shape[1] - 3, z + plan["half_corridor_index"] + shift)
        contact_strip = floor[min(x, lateral_center)-1:max(x, lateral_center)+2, :]
        support = (contact_strip > 0).all(axis=0)
        support &= (abs(contact_strip - surface_y) <= max_dy).all(axis=0)
        if not support[z]:
            continue
        for site in range(z, zlo-1, -1):
            if not support[site]:
                zlo = site + 1
                break
        for site in range(z, zhi+1):
            if not support[site]:
                zhi = site - 1
                break
        for variant, low, high in (("wide", zlo, zhi),
                                    ("short", max(zlo, z - plan["fallback_half_corridor_index"]),
                                     min(zhi, z + plan["fallback_half_corridor_index"]))):
            if high - low < 18:
                continue
            first, last = high - 1, low + 1
            session_id = f"p1_{case_index:02d}_{idx}_{variant}"
            target = session_dir / session_id
            target.mkdir(exist_ok=True)
            run_cfg = yaml.safe_load(yaml.safe_dump(cfg))
            # Keep the package reset contact and use a dummy central goal independent of vertebral labels.
            run_cfg["sim"]["patient_xz_range"] = [[min(x, lateral_center)-1, low, 0.0],
                                                [max(x, lateral_center)+1, high, 3.15]]
            run_cfg["sim"]["episode_length"] = plan["maximum_action_steps_per_session"] + 1
            run_cfg["motion_planning"].update(use_vertebra_goal=False, patient_xz_goal=[x, z, 1.57])
            guidance = target / "guidance.yaml"
            guidance.write_text(yaml.safe_dump(run_cfg, sort_keys=False))
            scan = {"start_z_index": first, "end_z_index": last, "step_indices": 1,
                    "expected_frames_per_complete_session": 1 + 2 * (first - last),
                    "maximum_action_steps_per_session": plan["maximum_action_steps_per_session"]}
            session = {"session_id": session_id, "split": partition, "seed": plan["seed_base"] + case_index * 16
                       + idx * 2 + int(variant == "short"), "patient_x_index": lateral_center, "angle_rad": angle}
            protocol = {
                **legacy, "protocol_id": "sonogym-stage1-multi-anatomy-capture-v1",
                "geometry": {**legacy["geometry"], "longitudinal_scan": scan},
                "sessions": [session], "guidance_sha256": file_sha256(guidance),
                "acquisition_scope": plan["scope"],
            }
            path = target / "actor_capture.yaml"
            path.write_text(yaml.safe_dump(protocol, sort_keys=False))
            write_seal(path)
            requests.append({"session": session_id, "variant": variant, "slot": idx,
                             "planned_frames": scan["expected_frames_per_complete_session"],
                             "lateral_index": lateral_center, "z_bounds_index": [low, high],
                             "axial_center_index": z, "skin_checked": True})
    return requests


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    protocol, split = study()
    args.output.mkdir(parents=True, exist_ok=True)
    audits = {}
    allowed = split["development"] + split["validation"]
    priority = protocol["acquisition"]["priority"]
    for case in priority + [c for c in allowed if c not in priority]:
        partition = "development" if case in split["development"] else "validation"
        try:
            report, package, floor, transform = audit_case(args.data, case, split["cases"][case])
            requests = freeze_capture(args.output / case, package, floor, transform, protocol, allowed.index(case), partition)
            report.update(partition=partition, planned_sessions=requests)
        except (ValueError, FileNotFoundError, KeyError, IndexError) as error:
            report = {"case": case, "partition": partition, "error": str(error), "planned_sessions": []}
        audits[case] = report
        write_json(args.output / "anatomical_coverage_audit.json", audits)
        print(case, report.get("usable_levels", report.get("error")), len(report["planned_sessions"]), flush=True)
    write_seal(args.output / "anatomical_coverage_audit.json")


if __name__ == "__main__":
    main()
