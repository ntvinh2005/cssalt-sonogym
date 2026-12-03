"""Freeze three shortened anatomy-assisted development sweeps."""

import argparse
from pathlib import Path

import yaml

from run_stage1_confirmation import file_sha256, read_json, validate_seal, write_json, write_seal

SLOTS = {"s1365": 0, "s1082": 2, "s1336": 2}


def prepare(previous, output):
    old = previous / "anatomical_coverage_audit.json"
    validate_seal(old)
    audit = read_json(old)
    selected = {}
    for index, (patient, slot) in enumerate(SLOTS.items()):
        record = audit[patient]
        assert record["partition"] == "development" and record["centroid_order_valid"]
        plan = next(p for p in record["planned_sessions"] if p["slot"] == slot and p["variant"] == "wide")
        source = previous / patient / "schedule" / plan["session"]
        old_protocol = source / "actor_capture.yaml"
        validate_seal(old_protocol)
        protocol = yaml.safe_load(old_protocol.read_text())
        old_guidance = source / "guidance.yaml"
        assert file_sha256(old_guidance) == protocol["guidance_sha256"]
        guidance = yaml.safe_load(old_guidance.read_text())
        lower, upper = plan["z_bounds_index"]
        # Stop past the landmark centroids inside the original validated corridor.
        low = max(lower + 1, round(record["classes"]["S1"]["centroid_index"][2]) - 7)
        high = min(upper - 1, round(record["classes"]["L4"]["centroid_index"][2]) + 7)
        assert high - low >= 20
        name = f"recovery_{patient}"
        destination = output / patient / "schedule" / name
        destination.mkdir(parents=True, exist_ok=False)
        spec = destination / "guidance.yaml"
        spec.write_text(yaml.safe_dump(guidance))
        scan = protocol["geometry"]["longitudinal_scan"]
        scan.update(start_z_index=high, end_z_index=low, expected_frames_per_complete_session=1 + 2 * (high - low))
        protocol["sessions"][0].update(session_id=name, seed=2026120390 + index)
        protocol["guidance_sha256"] = file_sha256(spec)
        protocol["acquisition_scope"] = "ANATOMY_ASSISTED_LOWER_LUMBAR_CORRIDOR"
        target = destination / "actor_capture.yaml"
        target.write_text(yaml.safe_dump(protocol))
        write_seal(target)
        record["planned_sessions"] = [dict(plan, session=name, slot=0, planned_frames=scan["expected_frames_per_complete_session"])]
        selected[patient] = record
    target = output / "anatomical_coverage_audit.json"
    write_json(target, selected)
    write_seal(target)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("previous", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    prepare(a.previous, a.output)
