"""Reserve a test schedule from existing geometric candidates without image outcomes."""

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from workflows.mbb_direct_sonographic.prepare import digest, read_json, write_json
from workflows.mbb_target_guided.survey import balanced, route, write_schedule
from .data import near, pose_arrays


def patient_to_base(public, native):
    rotation = (np.asarray(public["actor_base_to_ee_rotation_columns"])
                @ np.asarray(native["human_to_ee_rotation_columns"]).T)
    offset = 1000 * (np.asarray(public["actor_base_to_ee_position_m"])
                     - rotation @ np.asarray(native["human_to_ee_position_m"]))
    return rotation, offset


def run(opts):
    training_config = read_json(opts.config)
    if training_config["evaluation_seed"] in training_config["reserved_seeds"]:
        raise ValueError("evaluation seed collides with reserved seeds")
    previous_protocol = Path("experiments/unity_two_stage_transfer/mbb_target_guided_acquisition_v1.json")
    config = read_json(previous_protocol)
    config["prospective"] = {"seed": training_config["evaluation_seed"], "target_budget": 32, "control_budget": 24}
    capture = opts.study / "capture-53619481/session"
    with (capture / "public/frames.jsonl").open() as file:
        public = json.loads(file.readline())
    with (capture / "privileged/full_pose_replay.jsonl").open() as file:
        native = json.loads(file.readline())
    if public["frame_sha256"] != native["frame_sha256"]:
        raise ValueError("planning transform provenance differs")
    rotation, origin = patient_to_base(public, native)
    survey = opts.study / "reproduction_plan_sealed/poses.json"
    candidates = [r for r in read_json(survey) if r["static_feasible"]]
    used = {p["candidate_id"] for f in ("survey/primary_manifest.json", "reproduction_plan_sealed/reproduction_manifest.json")
            for p in read_json(opts.study / f)["waypoints"]}
    all_source = read_json(opts.study / "training_pool/manifest.json")["frames"]
    poses = (np.asarray([r["nominal_ee_index_frame_mm"] for r in candidates]) @ rotation.T + origin,
             rotation @ np.asarray([r["nominal_rotation"] for r in candidates]))
    # Controller tolerances motivate a conservative margin at planning. A second check uses achieved poses.
    overlap = near(poses, pose_arrays(all_source), 3.2, 2.2).any(axis=1)
    eligible = [p for p, clash in zip(candidates, overlap) if p["candidate_id"] not in used and not clash]
    targets = sorted((r for r in eligible if r["potential_first_hit_columns"] >= 3),
                     key=lambda r: (-r["score"], r["candidate_id"]))
    ranking = config["ranking"]
    target = balanced(targets, 32, [], ranking, "geometric_target")
    if not target:
        raise ValueError("no reserved target candidates")
    centers = np.asarray([r["command"] for r in target])

    def proximity(p):
        return np.linalg.norm((centers - p["command"]) * [1.5, 1.5, 25.], axis=1).min()

    absent = sorted((r for r in eligible if r["core_samples_in_plane"] == 0),
                    key=lambda r: (proximity(r), -r["predicted_l4_first_hit"], r["candidate_id"]))
    hard = sorted((r for r in eligible if 0 < r["core_columns"] and r["potential_first_hit_columns"] < 3),
                  key=lambda r: (-r["proximal_bone_columns"], proximity(r), r["candidate_id"]))
    negatives = balanced(absent, 16, target, ranking, "matched_out_of_plane")
    difficult = balanced(hard, 8, [*target, *negatives], ranking, "matched_in_plane_control")
    chosen = route([*target, *negatives, *difficult])
    opts.output.mkdir(parents=True, exist_ok=False)
    protocol = opts.output / "capture_protocol.json"
    write_json(protocol, config)
    manifest = write_schedule(opts.output, "prospective", chosen, config, protocol, survey)
    write_json(opts.output / "planning_receipt.json", {
        "split_sha256": digest(opts.split), "training_config_sha256": digest(opts.config),
        "survey_sha256": digest(survey), "source_candidates": len(candidates),
        "out_of_nominal_overlap_candidates": len(eligible), "planning_margin_mm_deg": [3.2, 2.2],
        "by_purpose": dict(Counter(r["purpose"] for r in chosen)), "planned": len(manifest["waypoints"]),
        "held_out_source_images": len(all_source), "input": "previous geometry records, no ultrasound/model predictions",
    })
    print(len(chosen), Counter(r["purpose"] for r in chosen), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("config", "study", "split", "output"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    run(parser.parse_args())
