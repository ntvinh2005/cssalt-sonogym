"""Lock the V33 fixed-position engineering and matched direct-pose pilots."""

import argparse
import ast
from collections import Counter
import csv
import json
from pathlib import Path

import numpy as np
import yaml

from run_stage1_confirmation import file_sha256
from .stage1_landmark_v81_data import receipt
from .stage1_landmark_v6_data import sealed


def jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def audit_previous(previous, out):
    rows = []
    for path in sorted((previous / "pilot/captures").glob("*/complementary/raster_commands.jsonl")):
        for row in jsonl(path):
            if row["lane"] != 1:
                continue
            fail = row.get("failure")
            final = {}
            if fail == "MOTION_NOT_CONVERGED":
                final = ast.literal_eval(row["detail"].split(": ", 1)[1])
            category = fail
            if final:
                bad_position = final["waypoint_position_error_mm"] > 5
                bad_angle = final["waypoint_orientation_error_deg"] > 5
                category = ("POSITION_AND_ORIENTATION" if bad_position and bad_angle
                            else "ORIENTATION" if bad_angle else "POSITION")
            rows.append({
                "anatomy": path.parents[1].name, "waypoint": row["id"],
                "reason": fail, "classification": category, "attempted": "dispatch_action_index" in row,
                "actions": row.get("end_action_index", 0) - row.get("dispatch_action_index", 0),
                "requested_yaw_deg": np.degrees(row["target"][2]),
                "achieved_yaw_deg": np.degrees(row["achieved_workspace_pose_index"][2])
                if "achieved_workspace_pose_index" in row else None,
                **{k: final.get(k) for k in ("waypoint_position_error_mm", "waypoint_orientation_error_deg",
                                             "command_clamped", "command_mapping_valid", "native_no_collide",
                                             "surface_proxy_ok", "terminated", "truncated")},
            })
    if len(rows) != 128 or sum(x["attempted"] for x in rows) != 32:
        raise ValueError("V32 transverse ledger differs from the expected population")
    with (out / "v32_transverse.csv").open("w") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return dict(Counter(x["classification"] for x in rows))


def direct_targets(control, alternate):
    """Take four fixed, evenly spaced planned samples in each original lane."""
    if len(control) != 48 or len(alternate) != 48:
        raise ValueError("Expected 48 source targets per arm")
    targets = []
    for start in (0, 16, 32):
        for idx in range(start + 1, start + 16, 4):
            plain, changed = control[idx], alternate[idx]
            if plain["target"][:2] != changed["target"][:2] or plain["view"] != changed["view"]:
                raise ValueError("Unmatched direct pose targets")
            for arm, record in (("same-plane", plain), ("complementary", changed)):
                targets.append(dict(pair=idx, arm=arm, **record))
    return targets


def motion_targets(waypoints, paired_poses):
    """Hold a previously successful physical waypoint through yaw and return."""
    positions = (19, 27)
    targets = []
    for lane, idx in enumerate(positions):
        original = waypoints[idx]
        start = original["target"][2]
        end = paired_poses[idx]["target"][2]
        if abs(abs(end - start) - np.pi / 2) > .001:
            raise ValueError("Expected a matched right-angle command")
        for step in (0, 1, 2, 3, 2, 1, 0):
            targets.append({**original, "id": len(targets), "lane": lane,
                            "target": original["target"][:2] + [float(start + (end-start)*step/3)],
                            "relative_yaw_deg": 30 * step,
                            "rotation_sample": step == 3})
    return targets


def prepare(previous, out):
    out.mkdir(parents=True, exist_ok=True)
    audit = audit_previous(previous, out)
    original = sealed(previous / "pilot/plan.json")
    entries = []
    for row in original["roles"]:
        if row["arm"] != "raster":
            continue
        case = row["case"]
        base = previous / "pilot/plans" / case
        actors = {key: sealed(base / key / "plan.json") for key in ("raster", "complementary")}
        roles = {"direct": direct_targets(*(x["physical_targets"] for x in actors.values()))}
        for arm, targets in roles.items():
            protocol_path = base / "raster/protocol.yaml"
            if file_sha256(protocol_path) != actors["raster"]["protocol"]:
                raise ValueError("Source protocol changed")
            spec = yaml.safe_load(protocol_path.read_text())
            r = spec["raster"]
            if arm == "direct":
                r.update(waypoints=[], direct_pose_targets=targets)
            else:
                raise AssertionError(arm)
            spec["sessions"][0]["session_id"] = f"{case}-{arm}"
            dest = out / "plans" / case / arm
            dest.mkdir(parents=True, exist_ok=True)
            path = dest / "protocol.yaml"
            path.write_text(yaml.safe_dump(spec, sort_keys=False))
            path.with_suffix(".sha256").write_text(file_sha256(path) + "  protocol.yaml\n")
            entries.append(dict(case=case, arm=arm, role=row["role"], protocol=file_sha256(path),
                                package=actors["raster"]["package"], guidance=actors["raster"]["guidance"]))
        measured = base / "raster/protocol.yaml"
        spec = yaml.safe_load(measured.read_text())
        r = spec["raster"]
        plan = motion_targets(r["waypoints"], actors["complementary"]["physical_targets"])
        for wp in plan:
            if wp["target"][:2] != r["waypoints"][(19, 27)[wp["lane"]]]["target"][:2]:
                raise AssertionError("Rotation protocol translates inside a block")
        r.update(waypoints=plan, guarded_rotation_step_deg=12, rotation_action_limit=16,
                 lane_consecutive_failure_cap=3)
        spec["sessions"][0]["session_id"] = f"{case}-rotation"
        dest = out / "plans" / case / "rotation"
        dest.mkdir(parents=True, exist_ok=True)
        path = dest / "protocol.yaml"
        path.write_text(yaml.safe_dump(spec, sort_keys=False))
        path.with_suffix(".sha256").write_text(file_sha256(path) + "  protocol.yaml\n")
        entries.append(dict(case=case, arm="rotation", role=row["role"], protocol=file_sha256(path),
                            package=actors["raster"]["package"], guidance=actors["raster"]["guidance"]))
    receipt(out / "capture_plan.json", {
        "entries": entries, "preflight_cases": [entries[0]["case"]],
        "v32_transverse_failures": audit, "nominal_transverse_min_plane_angle_deg": 80,
        "engineering_acceptance_fraction": .8,
        "source_plan_sha256": file_sha256(previous / "pilot/plan.json"),
        "purpose": "Anatomy-assisted contact setup. Virtual observations and executed robot motion are separate.",
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("previous", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    prepare(args.previous, args.out)


if __name__ == "__main__":
    main()
