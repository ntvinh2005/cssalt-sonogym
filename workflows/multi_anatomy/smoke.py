"""Prepare and audit privileged patient-loading smoke acquisitions."""

import argparse
import json
from pathlib import Path

import nibabel as nib
import numpy as np
import yaml

from .source import file_hash, write_json

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "config/guidance_baseline.yaml"
ACOUSTIC = ROOT / "source/spinal_surgery/spinal_surgery/lab/sensors/cfgs/label_conversion.yaml"


def schedule(args):
    if args.package:
        from .convert import verify_package
        asset = verify_package(args.package)
        case = asset["case_id"]
        transforms = json.loads((args.package / "transforms.json").read_text())
        waypoints = transforms["smoke_waypoints"]
        if args.supplement_center:
            x, _, z = transforms["posterior_skin_anchor_index"]
            angles = {w["view"]: w["command_index"][2] for w in waypoints}
            waypoints.extend({"view": view, "command_index": [x, z, angle]}
                             for view, angle in reversed(tuple(angles.items())))
        cfg = args.package / "guidance.yaml"
    else:
        case = "s0010"
        cfg = BASE
        waypoints = [{"view":"longitudinal","command_index":[130,126,1.57]},
                     {"view":"oblique","command_index":[136,127,2.10]},
                     {"view":"transverse","command_index":[135,132,2.95]}]
    output = args.output
    output.mkdir(parents=True, exist_ok=False)
    (output/"guidance.yaml").write_bytes(cfg.read_bytes())
    protocol = {"anatomy":case, "reserved_seeds":[2026121800,2026121801,2026121802,2026121803],
                "infrastructure": {"seed":args.seed, "target_budget":len(waypoints), "control_budget":0},
                "capture":{"task":"Isaac-robot-US-guidance-v0","episode_length_s":240,
                           "maximum_total_action_steps":3600,"maximum_steps_per_move":160,
                           "coarse_position_tolerance_mm":2., "coarse_orientation_tolerance_deg":6.,
                           "maximum_orientation_step_rad":.38, "controller_ratio":[.02,.02,.6]}}
    write_json(output/"protocol.json",protocol)
    write_json(output/"schedule.json", {"cohort":"infrastructure", "seed":args.seed,"anatomy":case,
                 "configuration_sha256":file_hash(output/"protocol.json"),
                 "waypoints":[{"candidate_id":i,"view":w["view"],"command":w["command_index"]}
                              for i,w in enumerate(waypoints)]})


def inspect(args):
    from scipy.spatial.transform import Rotation
    from two_stage_navigation.contracts import ultrasound_sha256
    from two_stage_navigation.ultrasound_plane_geometry import (
        native_local_coordinates, plane_from_full_pose, sample_label_image)
    from two_stage_navigation.simple_landmark_mapping import project_image
    from workflows.mbb_adaptive_cortical.tracker import echo_fields
    from workflows.mbb_direct_sonographic.prepare import read_json

    root = args.output
    capture = root/"capture"
    result = json.loads((capture/"capture_summary.json").read_text())
    frames = [json.loads(r) for r in (capture/"public/frames.jsonl").read_text().splitlines()]
    poses = [json.loads(r) for r in (capture/"privileged/full_pose_replay.jsonl").read_text().splitlines()]
    package = args.package or args.humans/"selected_dataset_stl"/"s0010"
    label_image = nib.load(package/"combined_label_map.nii.gz")
    volume = np.asarray(label_image.dataobj,dtype=np.uint8)
    acmap = yaml.safe_load(ACOUSTIC.read_text())
    bones = [k for k,v in acmap.items() if v == 13]
    direct_rules = read_json(ROOT/"experiments/unity_two_stage_transfer/mbb_direct_sonographic_v2.json")
    shape = (200,150)
    tolerance = .0015
    metrics, images, labels, spatial = [],[],[],[]
    geometry = json.loads((package/"transforms.json").read_text()) if args.package else None
    for i,(f,g) in enumerate(zip(frames,poses,strict=True)):
        bmode = np.load(capture/"public"/f"bmode_{i:03d}.npy",allow_pickle=False)
        with np.load(capture/"privileged"/f"native_{i:03d}.npz",allow_pickle=False) as data:
            native = data["human_img_coords"].reshape(150,200,3).transpose(1,0,2)
        if (bmode.shape != shape or f["frame_sequence"] != i or not np.isfinite(bmode).all()
                or ultrasound_sha256(bmode) != f["frame_sha256"]
                or any(f[k]!=g[k] for k in ("producer_sequence","acquisition_id","frame_sha256"))):
            raise ValueError(f"capture ledger and image differ at {i}")
        hp, hr, bp, br = (np.asarray(v) for v in (g["human_to_ee_position_m"],g["human_to_ee_rotation_columns"],
                                                f["actor_base_to_ee_position_m"],f["actor_base_to_ee_rotation_columns"]))
        local = native_local_coordinates(width=shape[1],depth=shape[0],resolution_m=g["image_resolution_m"])
        target = plane_from_full_pose(end_effector_position_m=hp,rotation_columns=hr,
                    image_origin_height_m=g["image_origin_height_m"],local_coordinates_m=local,
                    label_resolution_m=g["label_resolution_m"],volume_shape=tuple(volume.shape))
        max_error = float((np.linalg.norm(target.coordinates_index-native,axis=2)*1.5).max())
        rot = br @ hr.T
        offset = bp - rot @ hp
        observed_pad = np.all((native>1) & (native<np.asarray(volume.shape)-2),axis=2)
        world_grid_mm = 1000*offset + 1.5*native @ rot.T
        calibration = project_image(f,shape,.5)
        public_error = float(np.linalg.norm(world_grid_mm-calibration,axis=2)[observed_pad].max())
        label_plane = sample_label_image(volume=volume,coordinates_index=native.transpose(1,0,2).reshape(-1,3),
                                         width=shape[1],depth=shape[0])
        ras = nib.affines.apply_affine(label_image.affine,native)
        cols = np.isin(label_plane,bones).any(axis=0)
        first = np.argmax(np.isin(label_plane,bones),axis=0)
        depth, _, _, _, peaks = echo_fields(bmode,direct_rules)
        echo_with_bone = np.any(peaks & (np.abs(depth[:,None]-first)<=4),axis=0) & cols
        offset_error, angle_error = None,None
        if geometry:
            predicted = np.asarray(geometry["index_to_robot_base_m_at_configured_reset"])
            offset_error = float(np.linalg.norm(predicted[:3,3]-offset)*1000)
            delta = Rotation.from_matrix((predicted[:3,:3]/.0015).T@rot)
            angle_error = float(np.rad2deg(delta.magnitude()))
        metrics.append({"frame":i,"view":f["view"],"valid":f["image_valid"],
                        "ct_plane_residual_max_mm":max_error,"robot_base_plane_residual_max_mm":public_error,
                        "placement_translation_residual_mm":offset_error,"placement_rotation_residual_deg":angle_error,
                        "bone_columns":int(cols.sum()),"first_bone_with_qualifying_echo_columns":int(echo_with_bone.sum()),
                        "l4_pixels":int((label_plane==28).sum()),"l5_pixels":int((label_plane==27).sum()),
                        "new_unique_image_hash":f["frame_sha256"] not in {s["frame_sha256"] for s in frames[:i]}})
        images.append(bmode)
        labels.append(label_plane)
        spatial.append(ras)
    valid = [m for m in metrics if m["valid"]]
    passed = (result["stop_reason"] is None and result["exit_stage"]=="finished"
              and len(valid)>=(12 if args.package else 3) and len({m["view"] for m in valid})==3
              and all(m["new_unique_image_hash"] and m["ct_plane_residual_max_mm"] <= tolerance
                      and m["robot_base_plane_residual_max_mm"] <= tolerance for m in valid)
              and len({f["producer_sequence"] for f in frames}) == len(frames)
              and any(m["l4_pixels"] for m in valid) and any(m["l5_pixels"] for m in valid)
              and any(m["first_bone_with_qualifying_echo_columns"] for m in valid))
    if geometry:
        passed = passed and all(m["placement_translation_residual_mm"] <= .5 and
                                 m["placement_rotation_residual_deg"] <= .1 for m in valid)
    write_json(root/"smoke_validation.json", {"case_id":result["anatomy"],"pass":bool(passed),
               "scope":"Privileged geometry infrastructure smoke; no policy, M1, A4 or target annotation.",
               "capture":result,"metrics":metrics,
               "pixels_spacing_mm":.5,"placement_reference":"Configured robot-base origin and rigid patient pose"})
    if images:
        np.savez_compressed(root/"imaging_plane_review.npz",bmode=images,labels=labels,plane_ras_mm=spatial)
    if not passed:
        raise RuntimeError("patient smoke validation did not meet all checks")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode",choices=("schedule","inspect"))
    cli.add_argument("--package",type=Path)
    cli.add_argument("--humans",type=Path)
    cli.add_argument("--output",type=Path,required=True)
    cli.add_argument("--seed",type=int)
    cli.add_argument("--supplement-center", action="store_true",
                     help="append one central waypoint per configured view for a coverage repeat")
    args=cli.parse_args()
    if args.supplement_center and (args.mode != "schedule" or not args.package):
        cli.error("--supplement-center requires schedule mode and a converted package")
    {"schedule":schedule,"inspect":inspect}[args.mode](args)


if __name__ == "__main__":
    main()
