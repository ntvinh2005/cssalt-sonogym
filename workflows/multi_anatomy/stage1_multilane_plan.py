"""Freeze a common raster and audit its footprint using development anatomy."""

import argparse
from collections import Counter
from copy import deepcopy
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy.ndimage import binary_erosion
import torch
import yaml

from run_stage1_confirmation import file_sha256, read_json, write_json, write_seal

PROTOCOL = Path("experiments/multi_anatomy/stage1_multilane/protocol.json")
TEMPLATE = Path("experiments/unity_two_stage_transfer/stage1_group_a_confirmation_actor_protocol_v1.yaml")
LEVELS = {"S1": 26, "L5": 27, "L4": 28}
NATIVE_MM = 1.5


def grid(config):
    x = config["lateral_extent_mm"]
    z = config["longitudinal_extent_mm"]
    return (range(-x, x + 1, config["lane_spacing_mm"]),
            range(-z, z + 1, config["sampling_step_mm"]))


def plan(home, config, masks, *, preflight):
    x_mm, z_mm = grid(config)
    shift = np.zeros(2) if preflight else np.asarray(config.get("raster_center_mm", (0, 0)))
    angle = config["nominal_angle_rad"] + (0 if preflight else config.get("raster_angle_delta_rad", 0))
    reverse = bool(config.get("raster_reverse", False)) and not preflight
    rows = []
    for lane, lateral in enumerate(x_mm):
        forward = (lane % 2 == 0) != reverse
        for z in z_mm if forward else reversed(z_mm):
            x, y = (home + np.rint((np.array([lateral, z]) + shift) / NATIVE_MM).astype(int)).tolist()
            lateral_guard, surface = masks
            if preflight and (abs(lateral) > 6 or abs(z) > 6):
                continue
            reason = None
            if not lateral_guard(x, y):
                reason = "OUTSIDE_MECHANICAL_COMMAND_RANGE"
            elif not surface(x, y):
                reason = "STATIC_POSTERIOR_CONTACT_UNSUPPORTED"
            rows.append({"id": len(rows), "lane": lane, "lateral_mm": lateral,
                         "longitudinal_mm": z, "direction": "CRANIAL" if forward else "CAUDAL",
                         "target": [x, y, angle], "static_skip_reason": reason})
    return rows


def asset_config(patient, packages, historical):
    if patient == "s0010":
        return historical, yaml.safe_load(Path("config/guidance_baseline.yaml").read_text())
    asset = packages / patient
    return asset, yaml.safe_load((asset / "guidance.yaml").read_text())


def setup(patient, packages, historical, config, output, template, protocol_path=PROTOCOL):
    asset, guidance = asset_config(patient, packages, historical)
    home = np.rint(np.asarray(guidance["sim"]["patient_xz_init_range"]).mean(0)[:2]).astype(int)
    f = torch.load(asset / "body_lowest_y_array.pt", map_location="cpu", weights_only=True).numpy()
    n = torch.load(asset / "body_surface_normal_array.pt", map_location="cpu", weights_only=True).numpy()
    assert f.shape == n.shape[:2] and n.shape[2] == 3 and f[tuple(home)] > 0
    ext = np.array([config["lateral_extent_mm"], config["longitudinal_extent_mm"]]) / NATIVE_MM
    margin = config["static_guard_margin_indices"]
    displacement = np.asarray(config.get("raster_center_mm", (0, 0))) / NATIVE_MM
    lower = np.maximum(np.floor(home - ext + np.minimum(displacement, 0)).astype(int) - margin, 1)
    upper = np.minimum(np.ceil(home + ext + np.maximum(displacement, 0)).astype(int) + margin, np.array(f.shape) - 2)
    if patient == "s0010":
        mechanical = np.asarray(guidance["sim"]["patient_xz_range"], dtype=float)
        lower = np.maximum(lower, np.ceil(mechanical[0, :2]).astype(int))
        upper = np.minimum(upper, np.floor(mechanical[1, :2]).astype(int))
    # The historical baserange is retained on s0010. Converted anatomy bounds are
    # proposed geometry, with online convergence and contact checks still required.
    supported = ((f > 0) & np.isfinite(f) & (np.abs(f - f[tuple(home)]) * NATIVE_MM <=
                 config["surface_max_home_height_delta_mm"]) & np.isfinite(n).all(axis=2)
                 & (np.linalg.norm(n, axis=2) > .5))

    def in_range(x, z):
        return lower[0] <= x <= upper[0] and lower[1] <= z <= upper[1]

    def contact(x, z):
        return bool(supported[x, z])

    rows = plan(home, config, (in_range, contact), preflight=False)
    path = asset / "combined_label_map.nii.gz"
    volume = nib.load(path)
    if not np.allclose(nib.affines.voxel_sizes(volume.affine), NATIVE_MM, atol=.01, rtol=0):
        raise ValueError(f"{patient}: unexpected simulator lattice size")
    labels = np.asarray(volume.dataobj, dtype=np.uint8)
    anatomy = {}
    shift = round(config["offset_audit_mm"] / NATIVE_MM)
    for level, label in LEVELS.items():
        segment = labels == label
        points = np.argwhere(segment & ~binary_erosion(segment))
        if not len(points):
            anatomy[level] = {"surface_voxel_count": 0}
            continue
        extent = np.ptp(points, axis=0) * NATIVE_MM
        coverage = {}
        for x, z in ((0, 0), (-shift, 0), (shift, 0), (0, -shift), (0, shift)):
            inside = (np.abs(points[:, (0, 2)] - home - [x, z]) <= ext).all(axis=1)
            coverage[f"{x * NATIVE_MM:+g},{z * NATIVE_MM:+g}"] = float(np.mean(inside))
        anatomy[level] = {"surface_voxel_count": len(points), "xyz_extent_mm": extent.tolist(),
                          "surface_voxel_fraction_in_rectangle_by_home_offset_mm": coverage}
    skips = dict(Counter(r["static_skip_reason"] for r in rows if r["static_skip_reason"]))
    seal = file_sha256(path)
    record = {"patient": patient, "home_xz_index": home.tolist(), "native_label": str(path),
              "native_label_sha256": seal, "planned_samples": len(rows),
              "static_admissible_samples": len(rows)-sum(skips.values()), "static_skips": skips,
              "guard_lower_xz": lower.tolist(), "guard_upper_xz": upper.tolist(), "offline_anatomy": anatomy}
    if patient not in config["capture_cases"]:
        return record
    guidance["sim"]["patient_xz_range"] = [[*lower.tolist(), 0.0], [*upper.tolist(), 3.15]]
    target = [*home.tolist(), config["nominal_angle_rad"]]
    guidance["sim"]["patient_xz_init_range"] = [target, target]
    guidance["sim"]["episode_length"] = config["total_action_limit"] + 1
    guidance["motion_planning"].update(use_vertebra_goal=False, patient_xz_goal=target)
    # Retain a public record of the accepted contact locations for deterministic transit.
    block = supported[lower[0]:upper[0] + 1, lower[1]:upper[1] + 1]
    contacts = ["".join("1" if v else "0" for v in line) for line in block]
    for preflight in (True, False):
        name = f"{patient}_{'preflight' if preflight else 'raster'}"
        schedule = output / "schedule" / name
        schedule.mkdir(parents=True, exist_ok=False)
        cfg = schedule / "guidance.yaml"
        cfg.write_text(yaml.safe_dump(guidance))
        spec = deepcopy(template)
        spec["protocol_id"] = "sonogym-stage1-multilane-capture-v1"
        spec["guidance_sha256"] = file_sha256(cfg)
        spec["raw_label_sha256"] = seal
        spec["acquisition_scope"] = "ANATOMY_ASSISTED_SIMULATOR_SETUP_FIXED_HOME_RELATIVE_RASTER"
        spec["sessions"] = [{"session_id": name, "split": "historical_reference" if patient == "s0010" else "development",
                             "seed": config["first_seed"] + config["capture_cases"].index(patient) * 4 + int(preflight),
                             "patient_x_index": int(home[0]), "angle_rad": config["nominal_angle_rad"]}]
        spec["raster"] = {"protocol_sha256": file_sha256(protocol_path), "home_target": target, "guard_origin_xz": lower.tolist(),
                          "contact_mask": contacts, "waypoints": plan(home, config, (in_range, contact), preflight=preflight),
                          "preflight": preflight, "waypoint_action_limit": config["waypoint_action_limit"],
                          "lane_consecutive_failure_cap": config["lane_consecutive_failure_cap"]}
        if config.get("recovery_extra_indices"):
            spec["raster"]["recovery_extra_indices"] = config["recovery_extra_indices"]
            if patient in config.get("defer_guard_edge_cases", []) and not preflight:
                limits = np.stack((lower, upper))
                # Retain the complete rectangle and attempt fragile guard-edge samples last.
                spec["raster"]["waypoints"].sort(key=lambda p: bool(
                    np.min(np.abs(limits-p["target"][:2])) <= 4
                ))
        spec["geometry"]["longitudinal_scan"]["maximum_action_steps_per_session"] = config["total_action_limit"]
        target_spec = schedule / "actor_capture.yaml"
        target_spec.write_text(yaml.safe_dump(spec))
        write_seal(target_spec)
    return record


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("packages", type=Path)
    p.add_argument("historical", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--protocol", type=Path, default=PROTOCOL)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    config = read_json(args.protocol)
    template = yaml.safe_load(TEMPLATE.read_text())
    audit = {}
    for case in config["development_cases"] + ["s0010"]:
        audit[case] = setup(case, args.packages, args.historical, config, args.output, template, args.protocol)
        row = audit[case]
        print(f"{case} {row['static_admissible_samples']}/{row['planned_samples']} static samples "
              f"Home {row['home_xz_index']}", flush=True)
    path = args.output / "boundary_audit.json"
    write_json(path, audit)
    write_seal(path)


if __name__ == "__main__":
    main()
