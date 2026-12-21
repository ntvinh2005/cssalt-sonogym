"""Summarize frozen depth-distribution receipts without disclosing subject IDs."""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path

import numpy as np


ORDER = ("HISTORICAL", "V3_CONTROL", "A", "B", "C", "D", "FULL")
METHODS = ("operational", "valid_top1", "window_mass", "top3", "top5")


def table(path):
    with path.open() as handle:
        return list(csv.DictReader(handle))


def report(output, destination):
    summary = {(r["selection"], r["arm"], r["method"]): r for r in table(output/"a1_summary.csv")}
    subject = defaultdict(list)
    for row in table(output/"a1_subjects.csv"):
        subject[row["selection"], row["arm"], row["method"]].append(row["f1_1mm"])
    paired = {(r["selection"], r["arm"], r["method"]): r for r in table(output/"a1_paired.csv")
              if r["control"] == "same_checkpoint_operational"}
    data = []
    for group in ("robotic_primary", "handheld"):
        for arm in ORDER:
            for method in METHODS:
                key = group, arm, method
                r = summary[key]
                ci = paired[key]
                scores = np.array(subject[key], np.float64)
                details = {k: float(r[k]) for k in r if k.endswith("_macro") and r[k]}
                details.update({"f1_1mm_median": float(np.median(scores)),
                                "f1_1mm_lower_quartile": float(np.quantile(scores, .25)),
                                "f1_1mm_weakest_quartile_mean": float(np.sort(scores)[:int(np.ceil(len(scores)*.25))].mean()),
                                "f1_1mm_worst": float(scores.min()),
                                "paired_f1_1mm_change": float(ci["f1_change_1mm"]),
                                "paired_f1_1mm_ci_low": float(ci["ci_low"]),
                                "paired_f1_1mm_ci_high": float(ci["ci_high"])})
                data.append({"group": group, "arm": arm, "method": method, "subjects": int(r["subjects"]),
                             "scans": int(r["scans"]), "frames": int(r["frames"]), **details})
    destination.write_text(json.dumps(data, indent=2, sort_keys=True, allow_nan=False)+"\n")

    for group in ("robotic_primary", "handheld"):
        print(group)
        print("Arm / Method / F1 / P / R / Ref. median/P95 / Superficial unmatched / Deletion ceiling")
        for r in data:
            if r["group"] == group:
                print(r["arm"], r["method"], *(f"{r[k]:.3f}" for k in (
                    "f1_1mm_macro", "precision_1mm_macro", "recall_1mm_macro",
                    "reference_median_mm_macro", "reference_p95_mm_macro",
                    "superficial_unmatched_1mm_le10mm_macro", "optimistic_f1_deletion_ceiling_1mm_macro")), sep=" | ")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("artifact_dir", type=Path)
    p.add_argument("aggregate_destination", type=Path)
    args = p.parse_args()
    report(args.artifact_dir, args.aggregate_destination)
