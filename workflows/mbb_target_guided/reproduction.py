"""Prepare new reproduction commands using geometry and the unchanged ranking."""

import argparse
from collections import Counter
from itertools import product
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy.spatial import cKDTree
import torch
import yaml

from two_stage_navigation.sonoanatomy_labels import right_level_masks
from workflows.mbb_direct_sonographic.prepare import digest, read_json, verify, write_json
from .survey import CONVERSION, evaluate_pose, frozen_inputs, select, write_schedule


def additional_commands(surface, center, config, existing):
    """Pair each additional skin contact with the native plane through the core center."""
    minimum, maximum = np.asarray(config["workspace"])
    command_id = set(tuple(row["command"]) for row in existing)
    commands = []
    # This independent skin-contact grid samples narrow plane directions between the primary yaw bins.
    contacts = [*product(range(135, 160, 3), np.arange(112.83, 131., 3.)),
                *product((162,), np.arange(112.83, 128., 3.))]
    for x, z in contacts:
        ix, iz = int(x), int(z)
        y = surface[0][ix, iz]
        normal = surface[1][ix, iz]
        if not np.isfinite(normal).all() or abs(normal[1]) < 1e-8 or not np.isfinite(y):
            continue
        delta = center - np.array([x, y, z])
        in_plane = delta - normal * (delta[1] / normal[1])
        yaw = float(np.arctan2(in_plane[2], in_plane[0]) % np.pi)
        command = (x, float(z), yaw)
        if np.all(command >= minimum) and np.all(command <= maximum) and command not in command_id:
            commands.append(command)
    if len(existing) + len(commands) > config["max_geometric_poses"]:
        raise ValueError("reproduction commands exceed the original geometry budget")
    return commands


def run(opts):
    config, historical, _ = frozen_inputs(opts.protocol, opts.reference)
    verify(opts.labels, historical["label_map_sha256"])
    verify(opts.surface_y, config["surface_y_sha256"])
    verify(opts.surface_normal, config["surface_normal_sha256"])
    primary = read_json(opts.primary)
    verify(opts.survey, primary["survey_sha256"])
    verify(opts.protocol, primary["configuration_sha256"])
    if primary["cohort"] != "primary":
        raise ValueError("reproduction must exclude the primary acquisition schedule")
    rows = read_json(opts.survey)
    by_id = {r["candidate_id"]: r for r in rows}
    original = [by_id[r["candidate_id"]] for r in primary["waypoints"]]
    surface = tuple(torch.load(path, map_location="cpu", weights_only=True).numpy()
                    for path in (opts.surface_y, opts.surface_normal))
    nii, semantics = nib.load(opts.labels), nib.load(opts.semantics)
    if nii.shape != semantics.shape or not np.allclose(nii.affine, semantics.affine):
        raise ValueError("segmentation grids differ")
    volume = np.asarray(nii.dataobj)
    masks = right_level_masks(np.asarray(semantics.dataobj), volume, nii.affine, "L5")
    bone = {int(src) for src, acoustic in yaml.safe_load(CONVERSION.read_text()).items() if acoustic == 13}
    with np.load(opts.reference / "reference.npz", allow_pickle=False) as data:
        tree = cKDTree(data["annotation_core"])
    center = nib.affines.apply_affine(np.linalg.inv(nii.affine), tree.data.mean(axis=0))
    extra = additional_commands(surface, center, config, rows)
    rows.extend(evaluate_pose(len(by_id) + i, p, volume, nii.affine, surface, tree, bone, masks, config, historical["pilot"])
                for i, p in enumerate(extra))
    chosen = select(rows, config, "reproduction", excluded=original)
    opts.output.mkdir(parents=True, exist_ok=False)
    survey = opts.output / "poses.json"
    write_json(survey, rows)
    result = write_schedule(opts.output, "reproduction", chosen, config, opts.protocol, survey)
    write_json(opts.output / "summary.json", {
        "additional_geometric_poses": len(extra), "total_geometric_poses": len(rows),
        "selected_poses": len(chosen), "primary_schedule_sha256": digest(opts.primary),
        "by_purpose": dict(Counter(p["purpose"] for p in result["waypoints"])),
    })


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("protocol", "reference", "labels", "semantics", "surface-y", "surface-normal", "primary", "survey", "output"):
        cli.add_argument(f"--{key}", required=True, type=Path)
    run(cli.parse_args())
