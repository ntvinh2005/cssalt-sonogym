"""Audit earlier L5 checkpoint exposure in native pose coordinates."""

import argparse
from collections import Counter
import csv
import json
from pathlib import Path

import numpy as np

from two_stage_navigation.ultrasound_plane_geometry import rotation_columns_from_quaternion_wxyz
from workflows.mbb_direct_sonographic.prepare import digest, read_json, verify, write_json
from .evaluate import ARMS, pretraining_audit, read_ledger
from .data import near
from .metrics import average_precision


def audit(opts):
    checkpoint = opts.parent / "s0010_l5_sonoanatomy_unet_v1.pt"
    t4_provenance = read_json(opts.t4_manifest.with_name("result.json"))["provenance"]
    verify(checkpoint, t4_provenance["initial_sha256"])
    csv_path = opts.parent / "l5_split_manifest.csv"
    with csv_path.open(newline="") as stream:
        included = [row for row in csv.DictReader(stream) if row["included"] == "True"]
    parent = []
    for f in included:
        if f["split_pose_source"] != "privileged_full_pose_replay_not_model_input":
            raise ValueError("ancestor split includes an unverified pose frame")
        parent.append({
            "position_m": json.loads(f["split_pose_position_m"]),
            "rotation": rotation_columns_from_quaternion_wxyz(json.loads(f["split_pose_quaternion_wxyz"])).tolist(),
            "image_sha256": f["frame_sha256"], "training_image_sha256": f["frame_sha256"],
            "source_acquisition": f["acquisition_id"], "split": f["split"],
        })
    config = read_json(opts.config)
    t4_rows = read_json(opts.t4_manifest)
    result = {
        "parent_checkpoint_sha256": digest(checkpoint), "parent_manifest_sha256": digest(csv_path),
        "parent_roles_with_verified_pose": dict(Counter(r["split"] for r in parent)), "cohorts": {},
    }
    for cohort, capture in (("retrospective", opts.retro_capture), ("prospective", opts.prospective_capture)):
        if not (opts.evaluation / cohort).is_dir():
            continue
        manifest = read_json(opts.evaluation / cohort / "B0_original.json")["frames"]
        pose = {r["acquisition_id"]: r for r in read_ledger(capture / "privileged/full_pose_replay.jsonl")}
        native = [pose[f["acquisition_id"]] for f in manifest]
        if any(f["frame_sha256"] != pose["frame_sha256"] for f, pose in zip(manifest, native)):
            raise ValueError("native pose disagrees with evaluation frame")
        reports = {}
        for name, records in (("parent_forward_fitting", [r for r in parent if r["split"] == "train"]),
                              ("parent_all_included_roles", parent)):
            row = pretraining_audit(manifest, native, records, config)
            row.pop("parent_checkpoint_coverage")
            row["provenance_rows_audited"] = row.pop("training_rows_audited")
            reports[name] = row
        ancestry = [*t4_rows, *(r for r in parent if r["split"] == "train")]
        ancestors = (1000 * np.asarray([r["position_m"] for r in ancestry]), np.asarray([r["rotation"] for r in ancestry]))
        latest = (1000 * np.asarray([r["human_to_ee_position_m"] for r in native]),
                  np.asarray([r["human_to_ee_rotation_columns"] for r in native]))
        with np.load(opts.evaluation / cohort / "review_data.npz", allow_pickle=False) as archive:
            kind = archive["kind"]
        masks = {}
        for (mm, degrees) in ((2., 1.), (5., 10.)):
            excluded = near(latest, ancestors, mm, degrees).any(axis=1)
            valid = (kind <= 3) & ~excluded
            labels = np.isin(kind[valid], [2, 3])
            values = {}
            for arm in ARMS:
                with np.load(opts.evaluation / cohort / f"{arm}_original.npz", allow_pickle=False) as prediction:
                    values[arm] = average_precision(prediction["score"][valid], labels)
            masks[f"{mm:g}mm_{degrees:g}deg"] = {
                "excluded_frames": int(excluded.sum()), "positive_count": int(labels.sum()),
                "negative_count": int((~labels).sum()), "ap": values,
                "effect_on_readiness": "Supplementary check, frozen primary gate retained",
            }
        result["cohorts"][cohort] = {**reports, "without_ancestor_and_t4_neighbors": masks}
    write_json(opts.output, result)
    print(result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("config", "parent", "t4-manifest", "retro-capture", "prospective-capture", "evaluation", "output"):
        p.add_argument(f"--{name}", type=Path, required=True)
    audit(p.parse_args())
