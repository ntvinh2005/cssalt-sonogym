"""Seal ultrasound-only cortical evidence before opening evaluator inputs."""

import argparse
from pathlib import Path

import numpy as np

from run_stage1_confirmation import file_sha256, read_json, read_jsonl, write_json, write_seal
from .stage1_multilane_clouds import cortical_peaks, fuse, image_points, stack, subset, write_cloud
from .stage1_synchronization import SnapshotSequence


def public_frames(path):
    if path.name != "public":
        raise ValueError("actor accepts the public acquisition directory")
    metadata = read_jsonl(path / "frames.jsonl")
    with np.load(path / "ultrasound.npz", allow_pickle=False) as source:
        images = source["ultrasound"]
    if len(images) != len(metadata) or not metadata or metadata[0]["phase"] != "HOME_BASELINE":
        raise ValueError("no synchronized Home or mismatched public arrays")
    guard = SnapshotSequence(metadata[0]["session_id"])
    sequences = set()
    for i, (meta, image) in enumerate(zip(metadata, images)):
        snapshot = guard.accept(meta, image)
        if (snapshot.identity != tuple(meta["snapshot_identity"]) or meta["frame_sequence"] != i
                or meta["image_archive_index"] != i
                or not np.allclose(snapshot.image_origin_mm, meta["calibrated_image_origin_robot_base_mm"], rtol=0, atol=1e-7)
                or not np.allclose(snapshot.contact_mm, meta["calibrated_contact_robot_base_mm"], rtol=0, atol=1e-7)):
            raise ValueError("unaligned public pose or image")
        if i:
            point = meta["raster_waypoint_id"]
            if point in sequences:
                raise ValueError("duplicate raster waypoint")
            sequences.add(point)
        yield meta, image, snapshot


def ultrasound_cloud(source, output, config):
    rules_path = Path(config["echo_rule_source"])
    rules = read_json(rules_path)
    output.mkdir(parents=True, exist_ok=False)
    pieces, poses, lanes = [], [], {}
    for meta, image, snapshot in public_frames(source):
        poses.append({"frame": meta["frame_sequence"], "phase": meta["phase"], "lane": meta.get("lane_id"),
                      "timestamp_s": meta["simulation_time_s"], "identity": list(snapshot.identity),
                      "image_sha256": snapshot.frame_hash, "contact_mm": snapshot.contact_mm, "ee_mm": snapshot.position_mm,
                      "planned_home_offset_mm": meta.get("planned_home_offset_mm")})
        if "lane_id" not in meta:
            continue
        depth, score, qualified = cortical_peaks(image, rules)
        columns = np.flatnonzero(qualified.any(axis=0))
        best = np.argmax(np.where(qualified[:, columns], score[:, columns], -np.inf), axis=0)
        pieces.append(image_points(snapshot, depth[best], columns, score[best, columns], meta))
        lanes[meta["lane_id"]] = meta["planned_home_offset_mm"][0]
    raw = stack(pieces)
    central = min(lanes, key=lambda lane: (abs(lanes[lane]), lanes[lane])) if lanes else None
    central_raw = subset(raw, raw["lane"] == central) if central is not None else raw
    for name, cloud in (("R3", raw), ("R0", central_raw)):
        write_cloud(output / f"{name}_raw", cloud)
        write_cloud(output / f"{name}_fused", fuse(cloud, config["voxel_mm"]))
    write_json(output / "trajectory.json", poses)
    receipt = {
        "source_public": str(source.resolve()), "central_available_lane": central, "lane_offsets_mm": lanes,
        "snapshot_count_including_home": len(poses), "raster_frames": len(poses) - 1,
        "actor_peak_rule": "Strongest qualified observed echo per column with the frozen contrast thresholds",
        "echo_rule_source_sha256": file_sha256(rules_path),
        "public_frames_sha256": file_sha256(source / "frames.jsonl"),
        "public_ultrasound_sha256": file_sha256(source / "ultrasound.npz"),
        "files": {p.name: file_sha256(p) for p in sorted(output.iterdir()) if p.is_file()},
    }
    file = output / "seal.json"
    write_json(file, receipt)
    write_seal(file)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("public", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("config", type=Path)
    a = p.parse_args()
    ultrasound_cloud(a.public, a.output, read_json(a.config))


if __name__ == "__main__":
    main()
