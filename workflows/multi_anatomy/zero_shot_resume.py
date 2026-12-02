"""Resume only unattempted, interior commands after a verified workspace clamp."""

import argparse
from pathlib import Path

import numpy as np
import yaml

from workflows.mbb_direct_sonographic.prepare import digest, read_json, verify, write_json
from workflows.mbb_target_guided.evaluate import capture_records
from workflows.mbb_target_guided.survey import route
from .zero_shot_prepare import CASES


def resume(root, conservative=False):
    schedule_file = root / "primary_manifest.json"
    verify(schedule_file, (root / "primary_manifest.sha256").read_text().split()[0])
    schedule = read_json(schedule_file)
    protocol = read_json(root / "protocol.json")
    verify(root / "protocol.json", schedule["configuration_sha256"])
    summary, _, _, outcomes = capture_records(root / "capture", schedule, digest(schedule_file))
    prior = root / "continuation"
    previously_attempted = {slot["candidate_id"] for i, slot in enumerate(schedule["waypoints"])
                            if outcomes[i] != "not_attempted"}
    trigger = summary
    if conservative:
        if protocol["anatomy"] != "s1082" or not (prior / "capture/capture_summary.json").exists():
            return
        previous_schedule_file = prior / "primary_manifest.json"
        previous_schedule = read_json(previous_schedule_file)
        trigger, _, _, previous = capture_records(prior / "capture", previous_schedule,
                                                   digest(previous_schedule_file))
        previously_attempted.update(slot["candidate_id"] for i, slot in enumerate(previous_schedule["waypoints"])
                                    if previous[i] != "not_attempted")
    reason = trigger.get("stop_reason") or ""
    signatures = ("'command_clamped': True", "'surface_proxy_ok': True",
                  "'native_no_collide': False", "'command_mapping_valid': True")
    if not reason.startswith("coupled physical movement failed:") or not all(x in reason for x in signatures):
        return
    lower, upper = np.asarray(protocol["workspace"])
    # Preserve the calibrated thresholds. Give the planned setpoint room for
    # controller tracking and settling before the existing motion guard trips.
    clearance = (np.array([8., 5., np.deg2rad(7.)]) if conservative
                 else np.array([2., 2., np.deg2rad(3.)]))
    remain, dropped = [], []
    for slot in schedule["waypoints"]:
        if slot["candidate_id"] in previously_attempted:
            continue
        command = np.asarray(slot["command"])
        if np.all((command - lower >= clearance) & (upper - command >= clearance)):
            remain.append(slot)
        else:
            dropped.append(slot["candidate_id"])
    if len(previously_attempted) + len(remain) > 160:
        raise ValueError("Continuation exceeds the original frame budget")
    if not remain:
        return
    if conservative:
        guidance = yaml.safe_load((root / "guidance.yaml").read_text())
        remain = route(remain, initial=guidance["sim"]["patient_xz_init_range"][0])
    out = root / ("conservative" if conservative else "continuation")
    out.mkdir(exist_ok=False)
    for fname in ("guidance.yaml", "survey.json"):
        (out / fname).symlink_to(Path("..") / fname)
    verify(out / "guidance.yaml", protocol["guidance_sha256"])
    seed = CASES[protocol["anatomy"]][2] + (20 if conservative else 10)
    if seed in protocol["reserved_seeds"]:
        raise ValueError("Continuation seed is reserved")
    write_json(out / "protocol.json", {**protocol, "primary": {
        **protocol["primary"], "seed": seed,
    }})
    out_path = out / "primary_manifest.json"
    write_json(out_path, {**schedule, "seed": seed,
                         "configuration_sha256": digest(out / "protocol.json"), "waypoints": remain})
    _ = (out / "primary_manifest.sha256").write_text(f"{digest(out_path)}  {out_path.name}\n")
    write_json(out / "recovery.json", {"trigger": reason, "original_attempted": len(previously_attempted),
                                      "original_schedule_sha256": digest(schedule_file), "replayed_attempts": 0,
                                      "safety_clearance_index_and_rad": clearance.tolist(),
                                      "omitted_unattempted_boundary_candidates": dropped,
                                      "remaining_unattempted_interior_count": len(remain),
                                      "model_predictions_accessed": False})
    print(protocol["anatomy"], len(remain), "previously unattempted interior commands")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("study", type=Path)
    p.add_argument("--conservative", action="store_true")
    args = p.parse_args()
    for case in CASES:
        root = args.study / case
        if (root / "capture/capture_summary.json").exists():
            resume(root, args.conservative)
