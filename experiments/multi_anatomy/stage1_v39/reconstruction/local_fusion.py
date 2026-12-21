"""Test conservative local label transfer on the archived measured observation layer."""

import argparse
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from audit import (
    FIELDS,
    archived_arrays,
    correspondence,
    fixed_correct,
    prediction,
    report_stats,
    save_csv,
    score_row,
    sealed_json,
)


RADIUS_MM = 1.5
VOTERS = 3


def local_labels(original, additions):
    """Use established original labels only if all three nearby vertices agree."""
    xyz = original["xyz_mm"]
    distance, index = cKDTree(xyz).query(additions, k=VOTERS, distance_upper_bound=RADIUS_MM)
    complete = np.isfinite(distance).all(axis=1)
    index = np.minimum(index, len(xyz) - 1)
    part = original["semantic"][index]
    level = original["level"][index]
    side = original["side"][index]
    level = np.where(part == 3, 0, level)
    side = np.where(np.isin(part, (2, 3)), 2, side)
    agreement = ((part == part[:, :1]) & (level == level[:, :1]) & (side == side[:, :1])).all(axis=1)
    resolved = (part[:, 0] == 3) | ((level[:, 0] > 0) & (side[:, 0] >= 0))
    keep = complete & agreement & resolved & np.isin(part[:, 0], (0, 1, 2, 3))
    return keep, (part[keep, 0], level[keep, 0], side[keep, 0])


def evaluate(root, output):
    rows, admissions = [], []
    for path in sorted((root / "evaluation").glob("s*.json")):
        anatomy = path.stem
        receipt = sealed_json(path)
        _, old = prediction(root, "E0", anatomy)
        _, additive = prediction(root, "E4", anatomy)
        n = len(old["xyz_mm"])
        np.testing.assert_array_equal(old["xyz_mm"], additive["xyz_mm"][:n])
        additions = additive["xyz_mm"][n:]
        keep, labels = local_labels(old, additions)
        xyz = np.concatenate((old["xyz_mm"], additions[keep]))
        pred = {key: np.concatenate((old[key], values))
                for key, values in zip(FIELDS, labels, strict=True)}
        arrays = archived_arrays(path.with_suffix(".npz"), receipt["reference_sha256"])
        old_match = arrays["E0_fixed_index"] >= 0
        old_correct = arrays["E0_fixed_correct"]
        local_index = correspondence(xyz, arrays)
        case = {
            "anatomy": anatomy, "cohort": receipt["cohort"], "original": n,
            "corroborated_additions": len(additions), "locally_labelled": int(keep.sum()),
            "withheld_from_label_map": int((~keep).sum()),
            "changed_original_labels": 0,
        }
        admissions.append(case)
        for arm, match, correct in (
            ("E0", old_match, old_correct),
            ("E4_local_label_map", local_index >= 0, fixed_correct(local_index, pred, arrays)),
        ):
            for domain, mask in (
                ("full", np.ones(len(old_correct), dtype=bool)), ("lumbar", arrays["part"] < 3),
            ):
                rows.append(score_row(anatomy, receipt["cohort"], arm, domain, mask, match,
                                      correct, old_match, old_correct))
    assert len(admissions) == 44
    output.mkdir(parents=True, exist_ok=True)
    save_csv(output / "local_admission.csv", admissions)
    save_csv(output / "local_per_anatomy.csv", rows)
    save_csv(output / "local_summary.csv", report_stats(rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    evaluate(args.archive, args.output)
