"""Freeze a prospective boundary-pose survey using the existing simulator geometry."""

import argparse
from collections import Counter
from itertools import combinations
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy.spatial import cKDTree
import torch
import yaml

from two_stage_navigation.sonoanatomy_labels import right_level_masks
from workflows.mbb_direct_sonographic.prepare import digest, read_json, verify, write_json
from workflows.mbb_target_guided.survey import (
    CONVERSION, evaluate_pose, frozen_inputs, route, separated, write_schedule,
)
from workflows.mbb_target_training.data import pose_distances
from .match import match


def get_geometry(args, protocol):
    config, historical, _ = frozen_inputs(protocol, args.reference)
    verify(args.labels, historical["label_map_sha256"])
    assets = args.labels.parent
    paths = (assets / "body_lowest_y_array.pt", assets / "body_surface_normal_array.pt")
    for path, key in zip(paths, ("surface_y_sha256", "surface_normal_sha256")):
        verify(path, config[key])
    surf = tuple(torch.load(p, map_location="cpu", weights_only=True).numpy() for p in paths)
    labels, semantics = nib.load(args.labels), nib.load(args.semantics)
    if labels.shape != semantics.shape or not np.allclose(labels.affine, semantics.affine):
        raise ValueError("semantic and native label grids differ")
    volume = np.asarray(labels.dataobj)
    masks = right_level_masks(np.asarray(semantics.dataobj), volume, labels.affine, "L5")
    bone = {int(src) for src, acoustic in yaml.safe_load(CONVERSION.read_text()).items() if acoustic == 13}
    with np.load(args.reference / "reference.npz", allow_pickle=False) as source:
        tree = cKDTree(source["annotation_core"])
    return config, (volume, labels.affine, surf, tree, bone, masks, config, historical["pilot"])


def design(args, work):
    config, geom = get_geometry(args, args.previous / "checkout/experiments/unity_two_stage_transfer/mbb_target_guided_acquisition_v1.json")
    used = [read_json(args.previous / p) for p in ("survey/primary_manifest.json", "reproduction_plan_sealed/reproduction_manifest.json")]
    old_ids = {r["candidate_id"] for file in used for r in file["waypoints"]}
    old_ids.update(r["candidate_id"] for r in read_json(args.training / "prospective/prospective_manifest.json")["waypoints"])
    original = read_json(args.previous / "reproduction_plan_sealed/poses.json")
    anchors = [r for r in original if r["core_columns"] and 1.06 < r["command"][2] < 2.97]
    workspace = np.asarray(config["workspace"])
    candidates, cache = [], {}
    for anchor in anchors:
        normal = np.array(anchor["nominal_rotation"])[:, 1][[0, 2]]
        normal /= np.linalg.norm(normal)
        mini = {}
        # Offset the plane laterally near the naturally occurring first-interface transition.
        for offset in (-2, -1.5, -1., -.65, -.33, 0., .33, .65, 1., 1.5, 2.):
            command = np.asarray(anchor["command"], dtype=float).copy()
            command[:2] += offset * normal
            if np.any(command < workspace[0]) or np.any(command > workspace[1]):
                continue
            key = tuple(map(float, np.round(command, 6)))
            if key not in cache:
                cache[key] = evaluate_pose(2000 + len(cache), key, *geom)
            mini[offset] = cache[key]
        for a, b in combinations(mini, 2):
            if abs(a - b) > 1.3:
                continue
            left, right = sorted((mini[a], mini[b]), key=lambda p: p.get("potential_first_hit_columns", 0), reverse=True)
            if not left["static_feasible"] or not right["static_feasible"]:
                continue
            support, ambiguous = left["potential_first_hit_columns"], right["potential_first_hit_columns"]
            if support < 3 or ambiguous >= 2:
                continue
            distance = np.linalg.norm(np.subtract(left["nominal_ee_index_frame_mm"], right["nominal_ee_index_frame_mm"]))
            cosine = (np.sum(np.asarray(left["nominal_rotation"]) * np.asarray(right["nominal_rotation"])) - 1) / 2
            angle = np.rad2deg(np.arccos(np.clip(cosine, -1, 1)))
            if distance > 1.85 or angle > .85:
                continue
            in_plane = right["core_samples_in_plane"] > 0
            occluded = right["core_columns"] > 0 and right["proximal_bone_columns"] == right["core_columns"]
            typ = "diagnostic_occlusion" if occluded else "diagnostic_in_plane" if in_plane else "out_of_plane_boundary"
            merit = (support, -ambiguous, -abs(distance - 1.25), -angle, anchor["candidate_id"] not in old_ids)
            candidates.append((typ, merit, left, right))
    chosen = []
    # Favor supervised discrimination and retain separate occlusion / uncertain comparisons.
    for typ, budget in (("out_of_plane_boundary", 18), ("diagnostic_occlusion", 4), ("diagnostic_in_plane", 2)):
        ranked = sorted((p for p in candidates if p[0] == typ), key=lambda r: r[1], reverse=True)
        count = 0
        for pair in ranked:
            if count == budget:
                break
            if all(separated(v, [q for p in chosen for q in p[2:]], config["ranking"]) for v in pair[2:]):
                chosen.append(pair)
                count += 1
    if len(chosen) < 24:
        for pair in sorted(candidates, key=lambda r: r[1], reverse=True):
            if len(chosen) == 24:
                break
            if all(separated(v, [q for p in chosen for q in p[2:]], config["ranking"]) for v in pair[2:]):
                chosen.append(pair)
    if len(chosen) < 16:
        raise ValueError("fewer than 16 feasible paired command neighborhoods")
    config["capture"].update(work["offline_motion"])
    for i, seed in enumerate(work["acquisition_seeds"]):
        config[f"pass{i+1}"] = {"seed": seed, "target_budget": len(chosen), "control_budget": 0}
    config["reserved_seeds"] = work["reserved_seeds"]
    args.output.mkdir(parents=True, exist_ok=False)
    protocol = args.output / "capture_protocol.json"
    write_json(protocol, config)
    survey = args.output / "poses.json"
    used_candidates = {p["candidate_id"]: p for pair in chosen for p in pair[2:]}
    write_json(survey, list(used_candidates.values()))
    counts = []
    budget_total = 0
    for i, seed in enumerate(work["acquisition_seeds"]):
        rows = [{**pair[2+i % 2], "purpose": f"pair{j:02d}_{pair[0]}_{'supported' if i%2==0 else 'comparison'}"}
                for j, pair in enumerate(chosen)]
        manifest = write_schedule(args.output, f"pass{i+1}", route(rows), config, protocol, survey)
        budget_total += len(manifest["waypoints"])
        counts.append(len(manifest["waypoints"]))
    if budget_total > work["max_acquisitions"]:
        raise ValueError("manifest exceeds the frozen frame budget")
    write_json(args.output / "planning_receipt.json", {
        "base_survey_sha256": digest(args.previous / "reproduction_plan_sealed/poses.json"),
        "config_sha256": digest(args.config), "anchors_examined": len(anchors), "offset_candidates": len(cache),
        "eligible_pair_counts": dict(Counter(p[0] for p in candidates)),
        "selected_neighborhoods": dict(Counter(p[0] for p in chosen)), "planned": budget_total, "pass_sizes": counts,
        "remaining_inputs": "nominal volume geometry only; no earlier or new predictions",
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("config", "previous", "training", "reference", "labels", "semantics", "output"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    args = parser.parse_args()
    work = read_json(args.config)
    previous = read_json(args.previous / "training_pool/manifest.json")["frames"]
    prospective = read_json(args.training / "evaluation_verified/prospective/B0_original.json")["frames"]
    # Retain public pose and label fields only for the feasibility check.
    old = [{k: row[k] for k in ("visibility", "actor_base_to_ee_position_m", "actor_base_to_ee_rotation_columns",
                                "frame_sha256")} for row in [*previous, *prospective]]
    history = match(old, work["matching"])
    design(args, work)
    write_json(args.output / "historical_feasibility.json",
               {k: {"count": len(pairs), "strict": sum(p["strict"] for p in pairs),
                    "effectively_identical": sum(p["effectively_identical"] for p in pairs),
                    "pairs": [{**p, "positive_sha256": old[p["positive_index"]]["frame_sha256"],
                              "comparison_sha256": old[p["comparison_index"]]["frame_sha256"]} for p in pairs]}
                for k, pairs in history.items()})
    print(read_json(args.output / "planning_receipt.json"), flush=True)


if __name__ == "__main__":
    main()
