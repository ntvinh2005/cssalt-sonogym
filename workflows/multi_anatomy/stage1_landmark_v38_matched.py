"""Evaluate frozen V38 shape fits on the existing V36 matched E0 pair inventory."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

from run_stage1_confirmation import file_sha256, read_json
from .stage1_landmark_v6_data import sealed
from .stage1_landmark_v19_evaluate import write_csv
from .stage1_landmark_v38 import SPEC
from .stage1_landmark_v38_shape import fit_pair, library, samples
from .stage1_landmark_v81_data import receipt
from .stage1_landmark_v151 import load_stage
from .v36_surface import A3, existing, nodes, public_pose


def read(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def pair_ids(matches, cases):
    """Freeze existing case and endpoint IDs, without passing match classes to the fitter."""
    pairs = set()
    for row in matches:
        case = row["case"]
        if row["route"] != "E0" or row["scope"] != "matched" or case not in cases:
            continue
        for key in ("same", "adjacent"):
            subject, ids = row[key].split("/")
            if subject != case:
                raise ValueError("Cross-anatomy pair in V36 manifest")
            pairs.add((case, *sorted(map(int, ids.split("-")))))
    return sorted(pairs)


def fit_case(pairs, root, work, case, dataset, templates, cfg):
    pose, pose_pins = public_pose(root, case, {"cases": dataset})
    base, pred, actor, (raw, xyz, mapping, frame, error, member), pins = existing(root, work, case, pose)
    groups = nodes(base, pred)
    observed = np.where(mapping >= 0, member[mapping.clip(0)], -1)
    spacing = load_stage(root, actor["stage"])[4]["prior"]["prior"]["spacing"]
    output = []
    for i, j in pairs:
        row = {"case": case, "pair": f"{case}/{i}-{j}", "i": i, "j": j, "models": {}}
        if i in groups and j in groups:
            arguments = []
            rays = []
            for k in (i, j):
                item = groups[k]
                index = item["indices"]
                index = index[np.linspace(0, len(index) - 1, min(len(index), 48), dtype=int)]
                arguments.append({"xyz": xyz[index], "part": item["part"]})
                rays.append(samples(raw, pose, frame, observed, k))
            row["models"] = fit_pair(*arguments, templates, spacing, rays, cfg)
        output.append(row)
    return output, {**pins, "pose": pose_pins, "registered_error_mm": error}


def value(models, name):
    hypothesis = models.get(name, {})
    if "same" not in hypothesis or "adjacent" not in hypothesis:
        return None
    return hypothesis["adjacent"]["cost"] - hypothesis["same"]["cost"]


def compare(matched, controls):
    outputs = []
    measures = ("centroid_extent", "surface", "semantic_surface", "visible_surface",
                "G0_score", "G1_E2_score", "Embedding_score", "B1_score", "longitudinal_distance")
    comparisons = []
    for measure in measures:
        for scope, group in controls.items():
            take = [row for row in group if row[measure] is not None]
            classes = np.array([row["reference"] for row in take], dtype=int)
            scores = [row[measure] for row in take]
            outputs.append({"scope": scope, "measure": measure, "pairs": len(take), "same": int(classes.sum()),
                            "adjacent": int((classes == 0).sum()), "anatomies": len({r["case"] for r in take}),
                            "auc": roc_auc_score(classes, scores) if len(set(classes)) == 2 else None,
                            "ap": average_precision_score(classes, scores) if len(set(classes)) == 2 else None})
        if measure == "visible_surface":
            for key in ("centroid_extent", "surface", "semantic_surface", "G0_score", "G1_E2_score",
                        "Embedding_score", "B1_score", "longitudinal_distance"):
                rows_by_case = defaultdict(list)
                for a, b in matched:
                    if all(row[k] is not None for row in (a, b) for k in (measure, key)):
                        differences = []
                        for k in (measure, key):
                            differences.append(float(a[k] > b[k]) + .5 * float(a[k] == b[k]))
                        rows_by_case[a["case"]].append(differences[0] - differences[1])
                deltas = np.array([np.mean(v) for v in rows_by_case.values()])
                rng = np.random.default_rng(38)
                bounds = np.quantile(rng.choice(deltas, (5000, len(deltas)), replace=True).mean(axis=1), (.025, .975)) if len(deltas) > 1 else (None, None)
                comparisons.append({"measure": measure, "comparator": key, "anatomies": len(deltas),
                                    "matched_sets": sum(map(len, rows_by_case.values())),
                                    "macro_matched_concordance_delta": float(deltas.mean()) if len(deltas) else None,
                                    "ci_low": bounds[0], "ci_high": bounds[1]})
    return outputs, comparisons


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "work", "out"):
        p.add_argument(name, type=Path)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    cfg = read_json(SPEC)
    cases = set(cfg["development_priority"] + cfg["shape_controls"])
    if cases & set(cfg["template_anatomies"]):
        raise ValueError("Shape donors intersect the comparison set")
    published = args.work / "sonogym-v36-surface" / "final"
    match_path = published / "MATCHES.csv"
    manifest = read(match_path)
    pairs = pair_ids(manifest, cases)
    receipt(args.out / "endpoints.json", {"match_source": file_sha256(match_path), "config": file_sha256(SPEC),
                                         "endpoint_ids": pairs})
    dataset = sealed(args.root / A3 / "dataset.json")["cases"]
    templates, template_pins = library(args.root, dataset, cfg["template_anatomies"], cfg)
    actor = []
    pins = {}
    for case in sorted({pair[0] for pair in pairs}):
        rows, pins[case] = fit_case([(i, j) for sid, i, j in pairs if sid == case], args.root, args.work,
                                   case, dataset, templates, cfg)
        actor.extend(rows)
    receipt(args.out / "actor.json", {"pairs": actor, "inputs": pins, "templates": template_pins,
                                    "endpoint_seal": file_sha256(args.out / "endpoints.json")})
    # Open V36 target classes only after the frozen fit scores have been sealed.
    measurement_path = published / "PAIR_MEASUREMENTS.csv"
    reference = {r["pair"]: r for r in read(measurement_path) if r["route"] == "E0"}
    control_names = ("G0_score", "G1_E2_score", "Embedding_score", "B1_score")
    rows = {}
    for r in actor:
        source = reference[r["pair"]]
        if source["category"] not in ("same", "adjacent"):
            raise ValueError("V36 hard matched sample has unqualified labels")
        row = {k: r[k] for k in ("case", "pair", "i", "j")}
        row["reference"] = int(source["category"] == "same")
        row["category"] = source["part_pair"]
        row["longitudinal_distance"] = -float(source["longitudinal_mm"])
        row.update({key: float(source[key]) if source[key] else None for key in control_names})
        row.update({key: value(r["models"], key) for key in ("centroid_extent", "surface", "semantic_surface", "visible_surface")})
        rows[r["pair"]] = row
    matches = [(rows[r["same"]], rows[r["adjacent"]]) for r in manifest if r["route"] == "E0" and r["scope"] == "matched"
               and r["same"] in rows and r["adjacent"] in rows]
    complete = {r["pair"]: r for a, b in matches if a["visible_surface"] is not None and b["visible_surface"] is not None for r in (a, b)}
    controls = {"all_matched": list(rows.values()), "common_shape_visibility": list(complete.values()),
                "E2_and_shape_visibility": [row for row in complete.values() if row["G1_E2_score"] is not None]}
    summary, paired = compare(matches, controls)
    write_csv(args.out / "pairs.csv", list(rows.values()))
    write_csv(args.out / "summary.csv", summary)
    write_csv(args.out / "paired.csv", paired)
    receipt(args.out / "evaluation.json", {"actor": file_sha256(args.out / "actor.json"),
                                          "reference": file_sha256(measurement_path), "matches": len(matches),
                                          "cases": sorted(pins), "pairs": len(rows),
                                          "visibility_complete_pairs": len(complete)})
    print(f"{len(rows)} pairs in {len(matches)} matched sets across {len(pins)} cases. {len(complete)} visibility-complete pair rows.", flush=True)


if __name__ == "__main__":
    main()
