"""Load and verify the historical inputs for the offline failure analysis."""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from workflows.mbb_direct_sonographic.prepare import read_json, verify
from workflows.mbb_target_training.data import label_record
from workflows.mbb_target_verification.live import M1_SHA, THRESHOLD

ARMS = ("M1", "S1_1", "S1_2", "S1_3", "S2_1", "S2_2", "S2_3")
CONFIG = Path("experiments/unity_two_stage_transfer/mbb_direct_target_training_v1.json")
SPLIT = Path("experiments/multi_anatomy/phase31_v201_split.json")


def arguments(description):
    parser = argparse.ArgumentParser(description=description)
    for name in ("project", "expansion", "scaling", "original", "packages", "t4", "output"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--historical-label-volume", type=Path)
    return parser.parse_args()


def npz(path, keys=None):
    with np.load(path, allow_pickle=False) as archive:
        return {k: archive[k] for k in (archive.files if keys is None else keys) if k in archive}


def model_path(args, arm):
    if arm == "M1":
        return args.original / "run-53623441/models/M1.pt"
    return args.scaling / "models" / arm / "M1.pt"


def input_protocol(args):
    protocol = read_json(args.scaling / "models/frozen_protocol.json")
    registry = args.expansion / "results/dataset_registry.json"
    for path, key in ((registry, "registry_sha256"), (CONFIG, "config_sha256"),
                      (SPLIT, "split_sha256"),
                      (args.expansion / "results/scaling_manifests.json", "scaling_sha256")):
        verify(path, protocol[key])
    old_split = read_json(args.original / "split/split.json")
    frozen = read_json(model_path(args, "M1").with_name("frozen.json"))
    verify(args.original / "split/split.json", frozen["split_sha256"])
    if (frozen["arms"]["M1"]["threshold"] != THRESHOLD
            or frozen["arms"]["M1"]["checkpoint_sha256"] != M1_SHA
            or protocol["checkpoint_source_sha256"] != M1_SHA):
        raise ValueError("Frozen M1 checkpoint or threshold changed")
    verify(args.t4, old_split["t4_sha256"])
    split = read_json(SPLIT)
    allowed = {*split["development"], "s0010"}
    table = {r["frame_sha256"]: r for r in read_json(registry)["frames"]
             if r["dataset"] == "standard" and r["anatomy"] in allowed}
    calibration = [table[h] for h in protocol["calibration"]["image_hashes"]]
    assessment = [table[h] for h in protocol["assessment"]["image_hashes"]]
    fit = {"M1": [table[r["frame_sha256"]] for r in old_split["partitions"]["train"]]}
    fit.update({arm: [table[h] for h in block["image_hashes"]] for arm, block in protocol["arms"].items()})
    if (len(assessment), len(calibration), len(table)) != (343, 204, 1479):
        raise ValueError("Unexpected sealed inventory")
    if [r["frame_sha256"] for r in calibration] != [r["frame_sha256"] for r in old_split["partitions"]["validation"]]:
        # The scaling protocol may order the same original calibration membership differently.
        if {r["frame_sha256"] for r in calibration} != {
            r["frame_sha256"] for r in old_split["partitions"]["validation"]
        }:
            raise ValueError("Original calibration membership differs")
    reserved = set(read_json(CONFIG)["reserved_seeds"])
    for cohort in [assessment, calibration, *fit.values()]:
        if any(r["partition"] != "development" or r.get("seed") in reserved for r in cohort):
            raise ValueError("Out-of-scope data")
        if len({r["frame_sha256"] for r in cohort}) != len(cohort):
            raise ValueError("Duplicate images within a cohort")
    checkpoints = {}
    for arm in ARMS:
        path = model_path(args, arm)
        selected = read_json(path.with_name("M1_validation.json"))
        verify(path, M1_SHA if arm == "M1" else selected["checkpoint_sha256"])
        checkpoints[arm] = selected
    return fit, calibration, assessment, checkpoints


def load_records(rows):
    groups = defaultdict(dict)
    for row in rows:
        groups[row["label_archive"]][row["frame_sha256"]] = row
    records = {}
    keys = ("ultrasound", "target_heatmap", "target_visibility_mask", "target_uncertainty_mask",
            "valid_target_supervision_mask", "target_projection_robot_base_mm", "first_bone_mask",
            "first_visible_L4_mask", "raw_simulator_labels", "plane_row_column_basis_ras_mm")
    for path, group in groups.items():
        hashes = {r["label_archive_sha256"] for r in group.values()}
        if len(hashes) != 1:
            raise ValueError("Conflicting label archive digests")
        verify(Path(path), hashes.pop())
        arrays = npz(path, keys)
        for sha, row in group.items():
            i = row["label_archive_index"]
            record = label_record(row, arrays, i, require_semantic=False)
            if "plane_row_column_basis_ras_mm" in arrays:
                record["ras_grid"] = arrays["plane_row_column_basis_ras_mm"][i]
            if "first_bone_mask" in arrays:
                record["first_bone"] = arrays["first_bone_mask"][i].astype(bool)
            if "first_visible_L4_mask" in arrays:
                record["l4"] = arrays["first_visible_L4_mask"][i].astype(bool)
            elif "raw_simulator_labels" in arrays:
                record["l4"] = (arrays["raw_simulator_labels"][i] == 28) & arrays["first_bone_mask"][i]
            records[sha] = record
    return records


def reference_paths(args, case):
    if case == "s0010":
        return args.project / "artifacts/mbb-direct-target-learning-050148/reference/reference.npz"
    for root in (args.project / "artifacts/multi-anatomy-zero-shot-180745",
                 args.expansion / "development/geometry"):
        path = root / case / "reference.npz"
        if path.is_file():
            return path
    raise FileNotFoundError(case)


def references(args, rows):
    trees = {}
    for row in rows:
        case = row["anatomy"]
        if case not in trees:
            path = reference_paths(args, case)
            verify(path, row["reference_npz_sha256"])
            data = npz(path, ("annotation_core", "annotation_uncertainty_region"))
            trees[case] = {k: cKDTree(v) for k, v in data.items()}
    return trees


def physical_point(row, record, rc):
    key = "ras_grid" if "ras_grid" in record else "grid_frame"
    grid = record[key]
    depth, column = (grid[2] - grid[0], grid[1] - grid[0]) if key == "grid_frame" else grid[1:]
    return grid[0] + rc[0] * depth + rc[1] * column


def core_distance(row, record, rc, trees):
    return float(trees[row["anatomy"]]["annotation_core"].query(physical_point(row, record, rc))[0])
