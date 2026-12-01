"""Count usable supervised development images and retain pose/sweep provenance."""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from workflows.mbb_direct_sonographic.prepare import read_json, verify, write_json
from workflows.mbb_direct_target_learning.label_pilot import POSITIVE
from .evaluate import assign_groups
from .survey import frozen_inputs


def run(opts):
    config, _, echo = frozen_inputs(opts.protocol, opts.reference)
    records, seen = [], set()
    sources = {}
    duplicates = 0
    orientations = config["ranking"]["orientation_min_separation_deg"]
    for folder in opts.dataset:
        meta = read_json(folder / "manifest.json")
        array_path = folder / "labels.npz"
        verify(array_path, meta["labels_sha256"])
        sources[folder.name] = {"labels_file": str(array_path.resolve()), "labels_sha256": meta["labels_sha256"],
                                "input_frames": len(meta["frames"])}
        with np.load(array_path, allow_pickle=False) as data:
            heat = (data["target_heatmap"] > 0).any(axis=(1, 2))
            labeled = data["valid_target_supervision_mask"].any(axis=(1, 2))
        if len(meta["frames"]) != len(heat):
            raise ValueError(f"archive and manifest rows disagree in {folder}")
        for i, row in enumerate(meta["frames"]):
            sha = row["frame_sha256"]
            if sha in seen:
                duplicates += 1
                continue
            seen.add(sha)
            sweep = row.get("dataset_session_id", row.get("development_group"))
            seed = row["seed"] if "seed" in row else int(row["development_group"])
            if seed in config["reserved_seeds"] or row["anatomy"] != config["anatomy"]:
                raise ValueError("unexpected anatomy or reserved seed in the development pool")
            if bool(heat[i]) != (row["visibility"] in POSITIVE):
                raise ValueError(f"target mask status disagrees with the verified source label for {sha}")
            status = "supported_positive" if heat[i] else "supervised_negative" if labeled[i] else "excluded_from_target_loss"
            records.append({
                "image_sha256": sha, "frame_sha256": sha, "anatomy": row["anatomy"], "sweep": sweep,
                "source": folder.name, "label_archive_index": i, "seed": seed, "visibility": row["visibility"],
                "target_loss_supervision": status, "speckle_seed": row.get("speckle_seed"),
                "actor_base_to_ee_position_m": row["actor_base_to_ee_position_m"],
                "actor_base_to_ee_rotation_columns": row["actor_base_to_ee_rotation_columns"],
                "acquisition_integrity": "verified", "partition": "development_unassigned",
            })
    all_groups = assign_groups(records, range(len(records)), echo, orientations)
    positive_indices = [i for i, r in enumerate(records) if r["target_loss_supervision"] == "supported_positive"]
    positive_groups = assign_groups(records, positive_indices, echo, orientations)
    for i, (pose, plane) in all_groups.items():
        records[i].update(pose_group=pose, orientation_neighborhood=plane)
    for i, (pose, plane) in positive_groups.items():
        records[i].update(positive_pose_group=pose, positive_orientation_neighborhood=plane)
    counts = Counter(r["target_loss_supervision"] for r in records)
    report = {
        "status": "LABEL_AUDIT_DEVELOPMENT_ONLY",
        "anatomy": config["anatomy"], "unique_images": len(records), "exact_duplicates_removed": duplicates,
        "positive_pose_groups": len({group[0] for group in positive_groups.values()}),
        "positive_orientation_neighborhoods": len({group[1] for group in positive_groups.values()}),
        "target_loss_supervision": dict(counts), "visibility": dict(Counter(r["visibility"] for r in records)),
        "positive_by_sweep": dict(Counter(records[i]["sweep"] for i in positive_indices)),
        "sources": {name: dict(Counter(r["target_loss_supervision"] for r in records if r["source"] == name))
                    for name in sources},
    }
    opts.output.mkdir(parents=True, exist_ok=False)
    write_json(opts.output / "results.json", report)
    write_json(opts.output / "manifest.json", {
        "status": report["status"], "sources": sources, "frames": records,
        "partition_rule": "Keep acquisition sweeps and cross-sweep near duplicate pose groups intact; reserve new held-out groups.",
        "target_arrays": ["ultrasound", "target_heatmap", "target_visibility_mask", "target_uncertainty_mask",
                          "valid_target_supervision_mask", "anatomical_labels", "target_projection_robot_base_mm"],
    })
    print(report)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("protocol", "reference", "output"):
        cli.add_argument(f"--{key}", type=Path, required=True)
    cli.add_argument("--dataset", type=Path, nargs="+", required=True)
    run(cli.parse_args())
