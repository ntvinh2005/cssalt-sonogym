"""Freeze recovery episodes from the existing geometry and capture ledgers."""

import argparse
import ast
from collections import Counter
from itertools import product
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy.spatial import cKDTree
import torch
import yaml

from workflows.mbb_direct_sonographic.prepare import digest, read_json, verify, write_json
from workflows.mbb_target_guided.evaluate import capture_records, ledger
from workflows.mbb_target_guided.survey import (
    CONVERSION, HISTORICAL, balanced, control_kind, evaluate_pose, route, write_schedule,
)
from .zero_shot_prepare import SPLIT, SPLIT_SHA

SETTINGS = {
    "s1365": {"seed": 2026123401, "margin": [2, 2, np.deg2rad(3)], "episode_size": 40},
    "s1082": {"seed": 2026123411, "margin": [4, 3, np.deg2rad(5)], "episode_size": 24,
              "translation_stage_mm": 8.0, "orientation_stage_rad": 0.15},
}


def previous_attempts(root, lower, upper):
    attempts, episodes = [], []
    for capture in sorted(root.glob("**/capture/capture_summary.json")):
        folder = capture.parent.parent
        schedule_file = folder / "primary_manifest.json"
        verify(schedule_file, (folder / "primary_manifest.sha256").read_text().split()[0])
        schedule = read_json(schedule_file)
        summary, frames, _, outcomes = capture_records(capture.parent, schedule, digest(schedule_file))
        actual = {r["waypoint_index"]: r for r in frames}
        terminal = {r["waypoint_index"]: r for r in ledger(capture.parent / "attempts.jsonl")
                    if r["status"] != "attempt_started"}
        reset = yaml.safe_load((folder / "guidance.yaml").read_text())["sim"]["patient_xz_init_range"][0]
        prior = np.asarray(reset)
        for i, waypoint in enumerate(schedule["waypoints"]):
            if outcomes[i] == "not_attempted":
                continue
            row = terminal.get(i, {})
            desired = np.asarray(waypoint["command"])
            reason = row.get("reason", "")
            guard = {}
            if reason.startswith("coupled physical movement failed: "):
                guard = ast.literal_eval(reason.split(": ", 1)[1])
            achieved = actual.get(i, {}).get("executed_reduced_command", row.get("executed_reduced_command"))
            if achieved is None:
                achieved = guard.get("after_realized_pose")
            attempts.append({**waypoint, "episode": str(folder), "waypoint_index": i, "status": outcomes[i],
                             "prior_achieved": prior.tolist(), "achieved": achieved, "reason": reason,
                             "controller_target": guard.get("controller_target"),
                             "guard": guard, "command_boundary_margin": np.minimum(desired - lower, upper - desired).tolist(),
                             "transition_mm": float(1.5 * np.linalg.norm(desired[:2] - prior[:2])),
                             "transition_deg": float(abs(np.rad2deg(desired[2] - prior[2])))})
            if achieved is not None:
                prior = np.asarray(achieved)
        episodes.append({"root": str(folder), "protocol_sha256": summary["protocol_sha256"],
                         "schedule_sha256": summary["schedule_sha256"], "dispositions": dict(Counter(outcomes.values()))})
    return attempts, episodes


def ranked_views(rows, previous, protocol, budget):
    ranking = protocol["ranking"]
    target_candidates = [r for r in rows if r["potential_first_hit_columns"] >= 3]
    order = sorted(target_candidates, key=lambda r: (-r["score"], -r["potential_first_hit_columns"], r["candidate_id"]))
    targets = balanced(order, budget - min(36, budget // 3), previous, ranking, "geometry_target")
    # Allocate controls around existing target candidates, including nominal L4 competitors.
    target_commands = np.array([r["command"] for r in targets or order]) if order else None
    controls = [r for r in rows if r["potential_first_hit_columns"] < 3]
    grouped = {}
    for row in controls:
        grouped.setdefault(control_kind(row), []).append(row)
    selected = list(targets)
    control_budget = budget - len(selected)
    for kind, subset in sorted(grouped.items()):
        def key(r):
            delta = 0 if target_commands is None else np.linalg.norm((target_commands - r["command"]) * [1.5, 1.5, 25], axis=1).min()
            return (delta, -r["predicted_l4_first_hit"], r["candidate_id"])
        allocation = min(control_budget, 18 if kind == "competing_l4" else 12)
        found = balanced(sorted(subset, key=key), allocation, [*previous, *selected], ranking, kind)
        selected.extend(found)
        control_budget -= len(found)
    if control_budget:
        extra = balanced(sorted(controls, key=lambda r: (-r["predicted_l4_first_hit"], r["candidate_id"])),
                         control_budget, [*previous, *selected], ranking, "nearby_control")
        selected.extend({**r, "purpose": control_kind(r)} for r in extra)
    return selected


def refine_survey(survey, package, reference, protocol, margin, *, maximum=2500, centers=None):
    low, high = np.asarray(protocol["workspace"])
    if centers is None:
        centers = [r["command"] for r in survey if r["potential_first_hit_columns"] >= 3]
    seen = {tuple(np.round(r["command"], 6)) for r in survey}
    configurations = []
    for dx, dz, yaw in product((-1, 0, 1), (-1, 0, 1), (-.12, -.06, 0, .06, .12)):
        for r in centers:
            pose = (float(r[0] + dx), float(r[1] + dz), round(r[2] + yaw, 6))
            if pose not in seen and (np.minimum(pose - low, high - pose) >= margin).all():
                seen.add(pose)
                configurations.append(pose)
    asset = read_json(package / "manifest.json")
    names = ("combined_label_map.nii.gz", "body_lowest_y_array.pt", "body_surface_normal_array.pt")
    for name in names:
        verify(package / name, asset["outputs"][name])
    nii = nib.load(package / names[0])
    volume = np.asarray(nii.dataobj, dtype=np.uint8)
    surface = [torch.load(package / f, map_location="cpu", weights_only=True).numpy() for f in names[1:]]
    with np.load(reference, allow_pickle=False) as data:
        tree = cKDTree(data["annotation_core"])
    bone = [int(k) for k, v in yaml.safe_load(CONVERSION.read_text()).items() if v == 13]
    rules = read_json(HISTORICAL)["pilot"]
    start = max(10000, max((p["candidate_id"] for p in survey), default=-1) + 1)
    return [evaluate_pose(i + start, p, volume, nii.affine, surface, tree, bone, None, protocol, rules)
            for i, p in enumerate(configurations[:maximum])]


def make_episodes(out, source, protocol, survey, selected, settings):
    out.mkdir(parents=True, exist_ok=False)
    for filename in ("reference.npz", "reference_and_geometry.json", "protocol.json"):
        (out / filename).symlink_to(source / filename)
    write_json(out / "survey.json", survey)
    guidance = yaml.safe_load((source / "guidance.yaml").read_text())
    initial = guidance["sim"]["patient_xz_init_range"][0]
    # Divide the pose list into bounded connected routes and start each from the proven reset.
    selected = sorted(selected, key=lambda p: (p["command"][2], p["command"][0], p["command"][1]))
    groups = np.array_split(np.array(selected, dtype=object),
                            max(1, int(np.ceil(len(selected) / settings["episode_size"]))))
    planned = []
    for i, group in enumerate(groups):
        if not len(group):
            continue
        destination = out / f"episode-{i+1:02d}"
        destination.mkdir()
        (destination / "survey.json").symlink_to(Path("..") / "survey.json")
        (destination / "guidance.yaml").symlink_to(source / "guidance.yaml")
        verify(destination / "guidance.yaml", protocol["guidance_sha256"])
        motion = protocol["capture"].copy()
        for name in ("translation_stage_mm", "orientation_stage_rad"):
            if name in settings:
                motion[name] = settings[name]
        frozen = {**protocol, "capture": motion, "primary": {"seed": settings["seed"] + i,
                  "target_budget": len(group), "control_budget": 0}}
        write_json(destination / "protocol.json", frozen)
        ordered = route(group.tolist(), initial=initial)
        schedule = write_schedule(destination, "primary", ordered, frozen, destination / "protocol.json",
                                  destination / "survey.json")
        planned.append({"episode": destination.name, "seed": schedule["seed"],
                        "waypoints": len(ordered), "kinds": dict(Counter(p["purpose"] for p in ordered))})
    return planned


def prepare(previous, study, case, packages):
    verify(SPLIT, SPLIT_SHA)
    if case not in read_json(SPLIT)["pilot_development"]:
        raise ValueError("Patient is outside the frozen development pilot")
    source = previous / case
    protocol = read_json(source / "protocol.json")
    base_schedule = read_json(source / "primary_manifest.json")
    verify(source / "protocol.json", base_schedule["configuration_sha256"])
    verify(source / "survey.json", base_schedule["survey_sha256"])
    verify(source / "reference.npz", protocol["reference_sha256"])
    survey = read_json(source / "survey.json")
    lower, upper = np.asarray(protocol["workspace"])
    attempts, episodes = previous_attempts(source, lower, upper)
    attempted_ids = {r["candidate_id"] for r in attempts}
    acquired = {r["candidate_id"] for r in attempts if r["status"] == "valid_frame"}
    settings = SETTINGS[case]
    margin = np.asarray(settings["margin"])
    original = len(survey)
    survey.extend(refine_survey(survey, packages / case, source / "reference.npz", protocol, margin))
    eligible = [r for r in survey if r["static_feasible"] and r["candidate_id"] not in attempted_ids
                and (np.minimum(r["command"] - lower, upper - r["command"]) >= margin).all()]
    selected = ranked_views(eligible, [r for r in survey if r["candidate_id"] in acquired], protocol, 120)
    out = study / case
    planned = make_episodes(out, source, protocol, survey, selected, settings)
    write_json(out / "plan.json", {"settings": settings, "previous_episodes": episodes,
                                 "previous_attempts": attempts, "eligible_new_commands": len(eligible),
                                 "eligible_target_commands": sum(r["potential_first_hit_columns"] >= 3 for r in eligible),
                                 "original_geometry_count": original, "refined_geometry_count": len(survey) - original,
                                 "planned_episodes": planned, "used_predictions": False})
    print(case, planned)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--previous", type=Path, required=True)
    parser.add_argument("--study", type=Path, required=True)
    parser.add_argument("--packages", type=Path, required=True)
    parser.add_argument("--case", choices=SETTINGS, required=True)
    args = parser.parse_args()
    prepare(args.previous, args.study, args.case, args.packages)
