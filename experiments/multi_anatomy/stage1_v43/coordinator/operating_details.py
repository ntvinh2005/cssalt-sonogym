"""Aggregate scan variation and observed sweep throughput without identity records."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np


def quantiles(numbers):
    return dict(n=len(numbers), min=float(np.min(numbers)), median=float(np.median(numbers)),
                max=float(np.max(numbers)), p95=float(np.quantile(numbers, .95)))


def f1(counts):
    predicted, tp_pred, tp_ref, reference = counts
    precision = tp_pred/max(1,predicted)
    recall = tp_ref/max(1,reference)
    return 2*precision*recall/max(1e-12, precision+recall)


def scan_variation(study):
    rows = defaultdict(dict)
    for filename in (study/"real"/"fits").glob("*/*/evaluation.json"):
        for row in json.loads(filename.read_text())["rows"]:
            if row["mode"] != "complete":
                continue
            key = tuple(row[k] for k in ("subject","scan","protocol"))
            if row["arm"] in rows[key]:
                raise ValueError("Duplicate real scan policy")
            rows[key][row["arm"]] = row
    protocols = defaultdict(list)
    for (_, _, protocol), pair in rows.items():
        base, candidate = pair["wide_replay"], pair["mixed_f"]
        if base["frames"] != candidate["frames"] or base["counts"][-1] != candidate["counts"][-1]:
            raise ValueError("Paired scans have incompatible scored support")
        protocols[protocol].append(f1(candidate["counts"])-f1(base["counts"]))
    return {name: quantiles(values) for name, values in protocols.items()}


def sweep_times(study):
    seconds, frames, counts = defaultdict(list), defaultdict(int), defaultdict(int)
    for folder in (study/"simulation").glob("seed-*/*/*/actors"):
        arm = folder.parent.name
        sealed = sorted(folder.glob("*.json"), key=lambda path: path.stat().st_mtime)
        if len(sealed) < 2:
            continue
        prior = None
        for path in sealed:
            receipt = json.loads(path.read_text())
            stamp = path.stat().st_mtime
            frames[arm] += receipt["frames"]
            counts[arm] += 1
            if prior and receipt["job"] == prior[0] and stamp > prior[1]:
                seconds[arm].append(stamp-prior[1])
            prior = (receipt["job"],stamp)
    return {arm: dict(seal_to_seal_seconds=quantiles(values), sweeps=counts[arm], frames=frames[arm])
            for arm, values in seconds.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    args = parser.parse_args()
    result = dict(real_scan_f1_delta=scan_variation(args.study), simulated_actor=sweep_times(args.study),
                  timing_scope="Time between consecutive checksum receipts in one arm/fold/job, includes IO")
    args.output.write_text(json.dumps(result,indent=2,sort_keys=True,allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
