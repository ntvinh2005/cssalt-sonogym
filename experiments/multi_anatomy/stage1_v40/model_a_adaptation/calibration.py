"""Measure candidate-to-trace calibration restricted to annotated rays."""

import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path

import numpy as np


def sufficient(scan, coords, cache, prediction):
    ref = cache / scan["scan"] / "reference.npz"
    with np.load(ref) as source, np.load(prediction) as scores:
        frames, all_points, offsets = (source[k] for k in ("frames", "points", "offsets"))
        subset = np.searchsorted(frames, scores["frame"])
        np.testing.assert_array_equal(frames[subset], scores["frame"])
        rows, confidence = (scores[k] for k in ("row", "confidence"))
    result = np.zeros((10, 4), dtype=np.float64)
    for frame, row, prob in zip(subset, rows, confidence, strict=True):
        points = all_points[offsets[frame]:offsets[frame + 1]]
        cols = np.rint((points[:, 1] - coords) / .5).astype(int)
        in_view = (cols >= 0) & (cols < len(row))
        cols, points = cols[in_view], points[in_view]
        target_distance = np.linalg.norm(points - np.column_stack((row[cols] * .5, cols * .5 + coords)), axis=1)
        smallest = np.full(len(row), np.inf)
        np.minimum.at(smallest, cols, target_distance)
        qualified = np.isfinite(smallest)
        p = np.clip(prob[qualified], 0, 1)
        y = smallest[qualified] <= 1.
        bins = np.minimum((p * 10).astype(int), 9)
        result[:, 0] += np.bincount(bins, minlength=10)
        result[:, 1] += np.bincount(bins, weights=p, minlength=10)
        result[:, 2] += np.bincount(bins, weights=y, minlength=10)
        result[:, 3] += np.bincount(bins, weights=(p - y)**2, minlength=10)
    return result


def measure(total):
    count, confidence, correct, squared_error = total.T
    return (abs(confidence - correct).sum() / count.sum(),
            squared_error.sum() / count.sum(),
            confidence.sum() / count.sum(), correct.sum() / count.sum())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--public", type=Path)
    args = parser.parse_args()
    cache = args.out / "cache"
    roster = json.loads((cache / "manifest.json").read_text())["scans"]
    units = defaultdict(lambda: defaultdict(lambda: np.zeros((10, 4), dtype=np.float64)))
    for complete in sorted((args.out / "fits").glob("*/*/complete.json")):
        meta = json.loads(complete.read_text())
        for r in roster:
            if r["subject"] != meta["fold"]["test"]:
                continue
            origin_x = 389 * r["spacing_native_yx_mm"][1] / 2 - 75 * .5
            moments = sufficient(r, origin_x, cache, complete.parent / f"{r['scan']}.predictions.npz")
            for key in ("all_available", "secondary_matched") if meta["fold"]["fold"] in (1, 2, 6) else ("all_available",):
                units[meta["method"], r["protocol"], key][r["subject"]] += moments
    rows = []
    for key, subjects in sorted(units.items()):
        name, protocol, scope = key
        if len(subjects) < 3:
            continue
        values = [measure(moments) for moments in subjects.values()]
        ece, brier, confidence, agreement = np.mean(values, axis=0)
        rows.append(dict(method=name, protocol=protocol, scope=scope, subjects=len(subjects),
                         qualified_rays=int(sum(v[:, 0].sum() for v in subjects.values())),
                         ECE10_macro=ece, brier_macro=brier,
                         confidence_macro=confidence, trace_agreement_macro=agreement))
    out = args.public if args.public else args.out / "candidate_calibration.csv"
    if rows:
        with out.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    main()
