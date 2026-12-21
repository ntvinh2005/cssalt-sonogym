"""Audit the observability of V38 alternatives and archived lane independence."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from archives import arrays, digest, sealed, verified_arrays
from workflows.multi_anatomy.v36_surface import A3, existing, public_pose


def read_csv(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def labels_only(shared):
    root = shared / "sonogym-v34" / "repair"
    rows = []
    for case, relative in sorted(sealed(root / "actor_seal.json")["maps"].items()):
        cloud, _ = verified_arrays(Path(relative).with_suffix(".npz"))
        lumbar = cloud["part"] < 3
        incumbent = cloud["levels"][0][lumbar]
        for index, candidate in enumerate(cloud["levels"][1:], 1):
            other = candidate[lumbar]
            previous_mask = incumbent > 0
            new_mask = other > 0
            if not previous_mask.any() or not np.array_equal(previous_mask, new_mask):
                continue
            difference = np.unique(other[previous_mask] - incumbent[previous_mask])
            if len(difference) == 1 and difference[0] != 0:
                rows.append({"anatomy": case, "candidate_index": index, "offset": int(difference[0]),
                             "renamed_vertices": int(new_mask.sum())})
    return rows


def independent_lanes(pose):
    """Alternate whole executed lanes, checking physical trajectory separation."""
    lanes = np.sort(np.unique(pose["lane"]))
    if len(lanes) < 2:
        return None
    membership = np.searchsorted(lanes, pose["lane"]) % 2
    summaries = []
    for lane in lanes:
        selected = pose["lane"] == lane
        origin = np.median(pose["origin"][selected], axis=0)
        axis = np.mean(pose["basis"][selected, :, 2], axis=0)
        summaries.append((origin, axis / np.linalg.norm(axis)))
    separation = []
    for i in range(0, len(lanes), 2):
        for j in range(1, len(lanes), 2):
            origin, axis = summaries[i]
            other, other_axis = summaries[j]
            angle = np.degrees(np.arccos(np.clip(axis @ other_axis, -1, 1)))
            separation.append((float(np.linalg.norm(origin - other)), float(angle)))
    # These constraints detect duplicated lane labels on repeated geometry.
    if any(distance < 2.0 and angle < 5.0 for distance, angle in separation):
        return None
    return membership, lanes, separation


def lane_support(shared, historical_root):
    endpoints_file = shared / "sonogym-v38" / "matched" / "endpoints.json"
    endpoints = sealed(endpoints_file)["endpoint_ids"]
    actor = sealed(shared / "sonogym-v38" / "matched" / "actor.json")
    dataset = sealed(historical_root / A3 / "dataset.json")["cases"]
    cases = defaultdict(list)
    for case, i, j in endpoints:
        cases[case].append((i, j))
    rows = []
    lane_details = {}
    for case, pairs in sorted(cases.items()):
        pose, pins = public_pose(historical_root, case, {"cases": dataset})
        _, _, _, (raw, _, mapping, frame, error, owner), source_pins = existing(historical_root, shared, case, pose)
        observed = np.where(mapping >= 0, owner[mapping.clip(0)], -1)
        split = independent_lanes(pose)
        if split is not None:
            take, lanes, distances = split
            lane_details[case] = {
                "lanes_a": lanes[::2].tolist(), "lanes_b": lanes[1::2].tolist(),
                "min_cross_lane_offset_mm": min(row[0] for row in distances),
                "min_cross_lane_angle_deg": min(row[1] for row in distances),
                "registration_error_mm": error, "inputs": {"pose": pins, **source_pins},
            }
        for i, j in pairs:
            row = {"anatomy": case, "pair": f"{case}/{i}-{j}", "registered": True, "physical_split": split is not None}
            for j_, endpoint in enumerate((i, j)):
                for partition in range(2):
                    mask = (observed == endpoint) & (raw["score"] >= 0.50)
                    frames = set(frame[mask & (split[0][frame] == partition)]) if split is not None else set()
                    row[f"endpoint_{j_}_frames_{partition}"] = len(frames)
            row["bidirectional_qualified"] = all(row[f"endpoint_{j_}_frames_{part}"] >= 4
                                                 for j_ in range(2) for part in range(2))
            rows.append(row)
    return rows, lane_details, {"endpoints_sha256": digest(endpoints_file), "historical_endpoints": len(actor["pairs"])}


def historical_shape_controls(shared):
    root = shared / "sonogym-v38"
    shapes = read_csv(root / "stage1" / "shape.csv")
    pairs = {(row["anatomy"], row["i"], row["j"]): row for row in shapes}
    matched = read_csv(root / "matched" / "pairs.csv")
    return {
        "initial_pairs": len(pairs),
        "initial_pairs_missing_e2": sum(not row["E2"] for row in pairs.values()),
        "initial_pairs_qualified": sum(bool(row["reference"]) for row in pairs.values()),
        "matched_pairs": len(matched),
        "matched_pairs_e2_supported": sum(bool(row["G1_E2_score"]) for row in matched),
        "matched_anatomies": len({row["case"] for row in matched}),
    }


def save_csv(path, rows, columns):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shared", required=True, type=Path)
    parser.add_argument("--historical-root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--controls-only", action="store_true")
    options = parser.parse_args()
    result = historical_shape_controls(options.shared)
    pure = labels_only(options.shared)
    result.update({"pure_renamings": len(pure), "pure_renaming_anatomies": len({r["anatomy"] for r in pure})})
    save_csv(options.output / "pure_numbering_renamings.csv", pure,
             ("anatomy", "candidate_index", "offset", "renamed_vertices"))
    if not options.controls_only:
        support, detail, pins = lane_support(options.shared, options.historical_root)
        save_csv(options.output / "lane_support.csv", support, list(support[0]))
        result.update(pins)
        result["both_lanes_qualified"] = sum(row["bidirectional_qualified"] for row in support)
        result["both_lanes_anatomies"] = len({row["anatomy"] for row in support if row["bidirectional_qualified"]})
        result["details"] = detail
    (options.output / ("shape_controls.json" if options.controls_only else "view_support.json")).write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n"
    )
    print({key: value for key, value in result.items() if key != "details"}, flush=True)
