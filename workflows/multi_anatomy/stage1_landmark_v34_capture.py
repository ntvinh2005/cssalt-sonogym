"""Plan measured SP/Sacrum-centred transverse sweeps on the public contact grid."""

import argparse
import json
import math
from pathlib import Path

import numpy as np
import yaml

from run_stage1_confirmation import file_sha256
from .stage1_landmark_v33_capture import jsonl
from .stage1_landmark_v6_data import sealed
from .stage1_landmark_v81_data import receipt
from .stage1_multilane_motion import supported


def planned_path(raster, points, part, calibration):
    """Convert measured actor coordinates to the native workspace discretization."""
    reference = np.array([row["target"][:2] for row in calibration if row["valid"]])
    contacts = np.array([row["contact_mm"][:2] for row in calibration if row["valid"]])
    # Native contact x decreases with workspace z; contact y increases with workspace x.
    origins = np.median(contacts - 1.5 * reference[:, [1, 0]] * [-1, 1], axis=0)
    spine = points[part == 2]
    sacrum = points[part == 3]
    if len(spine) < 8 or len(sacrum) < 8:
        raise ValueError("Insufficient measured SP or Sacrum support for the planned pilot")
    center_y = np.median(spine[:, 1])
    cover_x = [np.percentile(sacrum[:, 0], 65), np.percentile(spine[:, 0], 5) - 6]
    x = int(np.rint((center_y - origins[1]) / 1.5))
    start, stop = map(int, np.rint((origins[0] - cover_x) / 1.5))
    origin = raster["guard_origin_xz"]
    mask = raster["contact_mask"]
    start = max(start, origin[1])
    stop = min(stop, origin[1] + len(mask[0]) - 1)
    if stop - start < 24:
        raise ValueError("Actor-visible longitudinal interval is too short for pilot")
    return x, start, stop, origins.tolist()


def path_targets(raster, x, start, stop, cfg, role):
    origin = raster["guard_origin_xz"]
    mask = raster["contact_mask"]
    forward = list(range(start, stop + 1, round(cfg["primary_spacing_mm"] / 1.5)))
    offset = round(cfg["reverse_offset_mm"] / 1.5)
    reverse = list(reversed(forward[len(forward)//4:3*len(forward)//4]))[::2]
    robot, direct = [], []
    for lane, lateral, z_values in ((0, x, forward), (1, x + offset, reverse)):
        for z in z_values:
            xyz = [lateral, z, math.pi]
            allowed = supported(xyz, origin, mask)
            robot.append(dict(id=len(robot), lane=lane, direction="CRANIAL" if lane == 0 else "CAUDAL",
                              static_skip_reason=None if allowed else "STATIC_CONTACT_UNSUPPORTED",
                              lateral_mm=(lateral-x)*1.5, longitudinal_mm=(z-start)*1.5, target=xyz))
            if allowed:
                for arm, yaw in (("same-plane", math.pi/2), ("complementary", math.pi)):
                    direct.append(dict(pair=len(robot)-1, arm=arm, view="transverse_sweep",
                                       sweep=lane, target=[lateral, z, yaw]))
    if role == "fit":
        dense_step = round(cfg["fit_virtual_spacing_mm"] / 1.5)
        for z in sorted(set(range(start, stop + 1, dense_step)) - set(forward)):
            if supported([x, z, 0], origin, mask):
                direct.append(dict(pair=z-start, arm="dense-transverse", view="transverse_sweep",
                                   sweep=2, target=[x, z, math.pi]))
    return robot, direct


def prepare(v32, v33, out, cfg):
    summary = sealed(v33 / "acquisition/capture_plan.json")
    entries = []
    for original in summary["entries"]:
        if original["arm"] != "rotation":
            continue
        case, role = original["case"], original["role"]
        if case not in cfg[role]:
            continue
        base = v32 / "pilot/plans" / case / "raster"
        protocol = base / "protocol.yaml"
        source = sealed(base / "plan.json")
        if file_sha256(protocol) != source["protocol"]:
            raise ValueError(f"Changed source raster for {case}")
        arrays = list((v32 / "inventory").glob(f"*/{case}/E0-S1.npz"))
        if len(arrays) != 1:
            raise ValueError(f"Missing unique E0-S1 map for {case}")
        actor = sealed(arrays[0].with_suffix(".json"))
        if actor["sha256"] != file_sha256(arrays[0]):
            raise ValueError(f"Changed actor map for {case}")
        path = v33 / "acquisition/full" / case / "direct/public/direct_poses.jsonl"
        data = np.load(arrays[0], allow_pickle=False)
        spec = yaml.safe_load(protocol.read_text())
        x, start, stop, basis_origins = planned_path(spec["raster"], data["xyz_mm"], data["part"], jsonl(path))
        robot, direct = path_targets(spec["raster"], x, start, stop, cfg, role)
        for arm, targets in (("direct", direct), ("sweep", robot)):
            spec = yaml.safe_load(protocol.read_text())
            raster = spec["raster"]
            if arm == "direct":
                raster.update(waypoints=[], direct_pose_targets=targets)
            else:
                raster.update(waypoints=targets, guarded_rotation_step_deg=cfg["rotation_step_deg"],
                              rotation_action_limit=cfg["max_rotation_actions_per_step"],
                              hold_transverse_orientation=True)
            spec["sessions"][0]["session_id"] = f"{case}-{arm}"
            dest = out / "plans" / case / arm / "protocol.yaml"
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text(yaml.safe_dump(spec, sort_keys=False))
            sha = file_sha256(dest)
            dest.with_suffix(".sha256").write_text(f"{sha}  protocol.yaml\n")
            entries.append(dict(case=case, arm=arm, role=role, package=original["package"],
                                guidance=original["guidance"], protocol=sha, requests=len(targets),
                                actor_map=actor["sha256"], calibration_sha256=file_sha256(path),
                                workspace_origin_mm=basis_origins, workspace_interval=[start, stop]))
    receipt(out / "capture_plan.json", dict(entries=entries, preflight_cases=cfg["preflight"],
        preparation="Actor E0-S1 SP and Sacrum geometry, public contact mask and measured V33 calibration.",
        pilot=cfg))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("v32", "v33", "out", "protocol"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    prepare(args.v32, args.v33, args.out, json.loads(args.protocol.read_text())["pilot"])


if __name__ == "__main__":
    main()
