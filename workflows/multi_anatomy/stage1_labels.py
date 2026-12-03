"""Assign Stage 1 supervision with synchronized first-bone and bright-track evidence."""

from collections import Counter
from pathlib import Path

import numpy as np
import yaml

from run_stage1_confirmation import file_sha256, read_json, read_jsonl
from two_stage_navigation.sonoanatomy_labels import first_bone_surface
from two_stage_navigation.stage1_pipeline import GROUP_A_LABELS, annotate_group_a_patch_candidate
from .stage1_actor import FULL

ACOUSTIC = Path("source/spinal_surgery/spinal_surgery/lab/sensors/cfgs/label_conversion.yaml")


def candidate_label(raw, hit_rows, hit_labels, candidate, patch, options, usable):
    annotation = annotate_group_a_patch_candidate(raw, candidate, patch, options["minimum_patch_anatomy_fraction"])
    col = int(round(candidate.column))
    rad = options["first_bone_neighboring_columns"]
    start, stop = max(0, col - rad), min(raw.shape[1], col + rad + 1)
    nearby = np.abs(hit_rows[start:stop] - candidate.interface_row) <= options["first_bone_echo_distance_px"]
    matches = hit_labels[start:stop][nearby]
    if annotation.primary_label == 0 and not np.isin(matches, GROUP_A_LABELS).any():
        return 0, -1
    if annotation.anatomy_class is None:
        return -1, -1
    index = annotation.anatomy_class
    number = GROUP_A_LABELS[index]
    if (FULL[index] in usable and np.count_nonzero(matches == number) >= options["minimum_consistent_columns"]
            and np.all(matches == number)):
        return 1, index
    return -1, -1


def label_session(sweep, bundle, options, *, historical=False):
    source = sweep["source"]
    archive = source / "privileged/raw_labels.npz"
    private = read_jsonl(source / "privileged/annotations.jsonl")
    with np.load(archive, allow_pickle=False) as saved:
        raw = saved["raw_labels"]
    rows, images, candidates = (sweep[key] for key in ("rows", "images", "candidates"))
    if raw.shape != images.shape or len(rows) != len(private):
        raise ValueError(f"native geometry and ultrasound shape differ: {source}")
    acoustic = yaml.safe_load(ACOUSTIC.read_text())
    bone_ids = {int(label) for label, target in acoustic.items() if int(target) == 13}
    if not set(GROUP_A_LABELS) <= bone_ids:
        raise ValueError("vertebral acoustic ontology mismatch")
    for image_labels, public, protected in zip(raw, rows, private):
        for field in ("session_id", "frame_sequence", "frame_sha256"):
            if protected[field] != public[field]:
                raise ValueError(f"actor and evaluator frame identities differ: {source}")
        if not historical and (not np.isclose(protected["image_resolution_m"], bundle["pixel_resolution_mm"] / 1000.0)
                               or not np.isclose(protected["label_resolution_m"], .0015)):
            raise ValueError(f"live calibration differs from frozen protocol: {source}")
        if any(np.count_nonzero(image_labels == value) != protected["raw_label_pixel_counts"][str(value)]
               for value in GROUP_A_LABELS):
            raise ValueError(f"stored raw labels differ from synchronized counts: {source}")
    usable = sweep["audit"]["usable_levels"]
    first = np.zeros((len(rows), raw.shape[2]), dtype=np.int16)
    depths = np.full(first.shape, -999, dtype=np.int16)
    for i, image in enumerate(raw):
        r, c = np.nonzero(first_bone_surface(image, bone_ids))
        first[i, c], depths[i, c] = image[r, c], r
    primary, anatomy = [], []
    for candidate in candidates:
        i = candidate.frame_sequence
        if historical:
            annotation = annotate_group_a_patch_candidate(
                raw[i], candidate, bundle["patch_spec"], options["minimum_patch_anatomy_fraction"])
            p, a = annotation.primary_label, annotation.anatomy_class
            a = -1 if a is None else a
        else:
            p, a = candidate_label(raw[i], depths[i], first[i], candidate, bundle["patch_spec"], options, usable)
        primary.append(p)
        anatomy.append(a)
    home_z = float(private[0]["realized_pose_index"][1])
    home_receipt = source / "privileged/home_return.json"
    if home_receipt.is_file() and abs(home_z - float(read_json(home_receipt)["home_realized_pose"][1])) > 1e-5:
        raise ValueError(f"Home coordinate differs between acquisition records: {source}")
    references = {}
    ranges = {}
    if not historical:
        affine = np.asarray(sweep["audit"]["processed_affine_ras_mm"])
        for level in usable:
            record = sweep["audit"]["classes"][level]
            z = record["centroid_index"][2]
            references[level] = (z - home_z) * 1.5
            ranges[level] = [(bound[2] - home_z) * 1.5 for bound in record["index_bounds"]]
            assert abs(references[level] - (record["centroid_ras_mm"][2] - (affine[2, 3] + home_z * affine[2, 2]))) < 1e-6
    per_frame = [Counter() for _ in rows]
    for candidate, p, a in zip(candidates, primary, anatomy):
        key = FULL[a] if a >= 0 else "ambiguous" if p < 0 or p == 1 else "background"
        per_frame[candidate.frame_sequence][key] += 1
    return {
        "labels": np.asarray(anatomy, dtype=np.int8), "primary": np.asarray(primary, dtype=np.int8),
        "archive": str(archive), "archive_sha256": file_sha256(archive), "references": references,
        "reference_bounds_mm": ranges, "per_frame": [dict(counts) for counts in per_frame],
        "first_bone_visible_levels": [sorted({FULL[GROUP_A_LABELS.index(int(label))]
                                            for label in scan if label in GROUP_A_LABELS}) for scan in first],
        "geometric_levels": [[FULL[i] for i, v in enumerate(GROUP_A_LABELS)
                              if row["raw_label_pixel_counts"][str(v)] > 0] for row in private],
        "home_realized_index_evaluator_only": home_z,
    }
