"""Stress-test TP/SAP complementarity on fitting and calibration clouds."""

import argparse
from pathlib import Path

from workflows.multi_anatomy.stage1_landmark_v81_data import receipt
from workflows.multi_anatomy.stage1_landmark_v131_data import scenes
from workflows.multi_anatomy.stage1_landmark_v131_run import frozen, prepare, stress_case


def diagnose(root, out):
    lock, cfg, original, train = frozen(out)
    results = {}
    for role in ("fitting", "calibration"):
        results[role] = {}
        for item in scenes(root, out, role):
            settings = {**lock, "family": "TP-SAP"}
            if role == "fitting" and settings["arm"] == "R2":
                settings["arm"] = "J0"
            prepared = prepare(item, original, train, cfg)
            results[role][item[0]] = {
                **stress_case(item, prepared, settings, cfg, original, train),
                "cluster_input": settings["arm"],
            }
            print("TP/SAP robustness", role, item[0], flush=True)
    receipt(out/"robustness_TP_SAP.json", results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    diagnose(args.root, args.out)
