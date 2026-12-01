"""Inventory the unique historical frames outside the frozen 160-image pilot."""

import argparse
from collections import Counter
from pathlib import Path

from two_stage_navigation.contracts import ultrasound_sha256
from workflows.mbb_direct_sonographic.prepare import digest, read_json, verify, write_json
from workflows.mbb_direct_sonographic.replay import load_inputs


def run(opts):
    old = read_json(opts.pilot)
    verify(opts.protocol, old["config_sha256"])
    manifest_file = opts.prior / "inputs/manifest.json"
    verify(manifest_file, old["source_manifest_sha256"])
    verify(opts.prior / "replay/prediction_seal.json", old["source_prediction_seal_sha256"])
    manifest = read_json(manifest_file)
    seen = {r["frame_sha256"] for r in old["frames"]}
    counts, rows = Counter(), []
    for session, source in old["recordings"].items():
        if int(session.split("-")[0]) in old["reserved_seeds"]:
            raise ValueError("reserved seed in source recordings")
        frames, images = load_inputs(opts.prior / "inputs", session, manifest["recordings"][session])
        if [r["frame_sha256"] for r in frames] != source["full_image_hashes"]:
            raise ValueError("source hashes changed after the archived pilot freeze")
        for i, (frame, image) in enumerate(zip(frames, images)):
            key = ultrasound_sha256(image)
            if key != frame["frame_sha256"]:
                raise ValueError("source image and pose ledger disagree")
            if key in seen or not frame["image_valid"]:
                continue
            seen.add(key)
            group = session.removesuffix("-126")
            counts[group] += 1
            rows.append({
                "session": session, "frame_sequence": i, "frame_sha256": key, "anatomy": "s0010",
                "development_group": group, "phase": frame["phase"],
                "actor_base_to_ee_position_m": frame["actor_base_to_ee_position_m"],
                "actor_base_to_ee_rotation_columns": frame["actor_base_to_ee_rotation_columns"],
            })
    write_json(opts.output, {**old, "status": "ARCHIVED_DEVELOPMENT_REMAINDER_ONLY", "frames": rows,
                             "record_count": len(rows), "unique_image_count": len(rows),
                             "recording_group_counts": dict(counts),
                             "phase_counts": dict(Counter(r["phase"] for r in rows)),
                             "excluded_pilot_inventory_sha256": digest(opts.pilot)})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("pilot", "protocol", "prior", "output"):
        cli.add_argument(f"--{key}", type=Path, required=True)
    run(cli.parse_args())
