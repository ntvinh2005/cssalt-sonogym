"""Freeze the unlabeled pilot inventory without opening target-label geometry."""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from two_stage_navigation.contracts import ultrasound_sha256
from workflows.mbb_direct_sonographic.prepare import digest, read_json, verify, write_json
from workflows.mbb_direct_sonographic.replay import load_inputs


def inventory(prior, protocol, output):
    config = read_json(protocol)
    pilot = config["pilot"]
    manifest_path = prior / "inputs/manifest.json"
    seal = read_json(prior / "replay/prediction_seal.json")
    verify(manifest_path, seal["public_input_manifest_sha256"])
    manifest = read_json(manifest_path)
    records = []
    chosen = {}
    for session in [*pilot["recordings"], "2026121700-126"]:
        if int(session.split("-")[0]) in config["reserved_seeds"]:
            raise ValueError("reserved confirmation seed in pilot")
        specification = manifest["recordings"][session]
        source = Path(specification["source_receipt"])
        verify(source, specification["source_receipt_sha256"])
        receipt = read_json(source)
        root = Path(receipt["actor_pose_source"]["path"]).parent.parent
        for name in ("full_pose_replay.jsonl", "raw_labels.npz", "pixel_to_volume_coordinates.npz"):
            if not (root / "privileged" / name).is_file():
                raise ValueError(f"geometry provenance is incomplete: {root}/{name}")
        frames, images = load_inputs(prior / "inputs", session, specification)
        if len(frames) != specification["frame_count"]:
            raise ValueError("source capture frame count changed")
        if session.endswith("-126"):
            indices = list(range(102, len(frames)))
            if len(indices) != pilot["existing_oblique_extension_frames"]:
                raise ValueError("oblique suffix differs from the frozen inventory")
            if [p["frame_sha256"] for p in frames[:102]] != chosen["2026121700"]["full_image_hashes"]:
                raise ValueError("the declared shared prefix changed")
        else:
            n = pilot["sequences_per_recording"]
            indices = np.round(np.linspace(0, len(frames) - 1, n)).astype(int).tolist()
        source_files = {
            "staged_bmode": str(prior / "inputs" / session / "bmode.npz"),
            "staged_pose": str(prior / "inputs" / session / "public_poses.json"),
            "raw_underlying_capture": str(root),
            "source_receipt_sha256": specification["source_receipt_sha256"],
        }
        chosen[session] = {**source_files, "full_image_hashes": [p["frame_sha256"] for p in frames]}
        for i in indices:
            frame = frames[i]
            actual = ultrasound_sha256(images[i])
            if actual != frame["frame_sha256"] or not frame["image_valid"]:
                raise ValueError("staged ultrasound is invalid or differs from its ledger")
            records.append({
                "session": session, "frame_sequence": i, "frame_sha256": actual, "anatomy": config["anatomy"],
                "development_group": session.removesuffix("-126"), "phase": frame["phase"],
                "actor_base_to_ee_position_m": frame["actor_base_to_ee_position_m"],
                "actor_base_to_ee_rotation_columns": frame["actor_base_to_ee_rotation_columns"],
            })
        for level, model in receipt["model_receipt"]["models"].items():
            if manifest["checkpoint_sha256"][level] != model["sha256"]:
                raise ValueError("model provenance disagrees with frozen checkpoints")
            verify(Path(model["path"]), model["sha256"])
    hashes = Counter(r["frame_sha256"] for r in records)
    if max(hashes.values()) > 1:
        raise ValueError("the preselected pilot contains duplicate image hashes")
    write_json(output, {
        "status": "DEVELOPMENT_INVENTORY_ONLY",
        "config_sha256": digest(protocol), "source_manifest_sha256": digest(manifest_path),
        "source_prediction_seal_sha256": digest(prior / "replay/prediction_seal.json"),
        "record_count": len(records), "unique_image_count": len(hashes),
        "recording_group_counts": dict(Counter(r["development_group"] for r in records)),
        "phase_counts": dict(Counter(r["phase"] for r in records)),
        "recordings": chosen, "frames": records, "reserved_seeds": config["reserved_seeds"],
        "target_supervision_generated": False, "frozen_test_created_or_opened": False,
    })


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("prior", "protocol", "output"):
        cli.add_argument(f"--{name}", type=Path, required=True)
    inventory(*vars(cli.parse_args()).values())
