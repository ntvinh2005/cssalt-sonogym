"""Bound the fitted partitions under evaluator-only reassignment."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment


def evaluate(root):
    output = {}
    for arm in ("c2", "c3", "c2r"):
        count = []
        for path in sorted((root / arm / "evaluation/point_maps").glob("*.npz")):
            with np.load(path) as prediction, np.load(root/"cache/actor"/path.name) as actor, \
                    np.load(root/"cache/supervision"/path.name) as truth:
                index = truth["fixed_index"]
                keep = (index >= 0) & (truth["part"] < 3)
                held = index[keep]
                observed_part = actor["part"][held]
                observed_side = np.where(observed_part == 2, 2, actor["side"][held])
                part_side = (observed_part == truth["part"][keep]) & (observed_side == truth["side"][keep])
                owner = truth["owner"][keep]
                group = prediction["semantics"][held]
            groups = np.unique(group[group >= 0])
            vote = np.array([[((owner == level) & part_side & (group == g)).sum()
                              for level in range(1,6)] for g in groups], dtype=int).reshape(-1,5)
            r,c = linear_sum_assignment(-vote)
            count.append((int(vote[r,c].sum()), int(vote.max(axis=1,initial=0).sum()), int(part_side.sum())))
        output[arm] = dict(zip(("unique_name_ceiling","repeat_name_ceiling","part_side_measured_ceiling"),
                               np.array(count).sum(axis=0).tolist(), strict=True),
                          anatomies=len(count))
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    print(json.dumps(evaluate(args.root), indent=2))
