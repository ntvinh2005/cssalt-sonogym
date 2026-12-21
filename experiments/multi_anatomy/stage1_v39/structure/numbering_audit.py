"""Evaluator-only decomposition of the C1 structural and translation failures."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from archives import arrays, score, sealed, verified, verified_arrays
from workflows.multi_anatomy.stage1_landmark_v134a_rules import anchor_error
from workflows.multi_anatomy.stage1_landmark_v141 import directories
from workflows.multi_anatomy.stage1_landmark_v151 import cohort


def evaluate(shared, reference_dir, output):
    repair = sealed(shared / "sonogym-v34" / "repair" / "actor_seal.json")
    receipt = json.loads((output / "actor" / "actor_receipt.json").read_text())
    historical = reference_dir.parents[1]
    cfg = json.loads(Path("experiments/multi_anatomy/stage1_model_b_v37/protocol.json").read_text())
    rows = []
    for case, digest_info in receipt.items():
        data, _ = verified_arrays(Path(repair["maps"][case]).with_suffix(".npz"))
        reference, _ = verified_arrays(reference_dir / f"{case}.npz", "reference_sha256")
        path = output / "actor" / f"{case}.npz"
        verified(path, digest_info["predictions_sha256"])
        predicted = arrays(path)
        inv = sealed(shared / "sonogym-v32" / "inventory" / digest_info["fold"] / case / "E0-S1.json")
        actor_path = Path(inv["source"]["source"]) / "actor.json"
        verified(actor_path, digest_info["actor_sha256"])
        actor = json.loads(actor_path.read_text())
        role, stage = cohort(actor["stage"])
        prior = sealed(directories(historical, role, stage)[1] / "S2/configuration.json")["prior"]
        nodes = {node["id"]: node for node in actor["nodes"]}
        before = data["levels"][0]
        index = reference["E0_fixed_index"]
        lumbar = reference["part"] < 3
        anchor = actor["numbering"]["anchor"]

        def joint(levels):
            return int((score(data, levels, index, reference)[2] & lumbar).sum())

        for name, result in digest_info["methods"].items():
            groups = predicted[f"{name}_groups"]
            possible = np.unique(groups[groups >= 0])
            alternatives = []
            if len(possible):
                ids = result["anonymous_membership"][str(possible[0])]
                first = np.average([nodes[i]["s_common"] for i in ids],
                                   weights=[max(0.1, nodes[i]["reliability"]) for i in ids])
                for first_level in range(int(possible[-1]) + 1, 6):
                    levels = np.where(groups >= 0, first_level - groups, before)
                    error = abs(anchor_error(first, first_level, anchor, prior["prior"], prior)) if anchor.get("valid") else None
                    alternatives.append((joint(levels), first_level, error))
            row = {
                "anatomy": case, "method": name, "historical": joint(before),
                "deployed_fallback": joint(predicted[f"{name}_incumbent_fallback"]),
                "actor_status": result["reason"], "positions": len(possible), "den": int(lumbar.sum()),
                "possible_translations": len(alternatives), "admissible_translations": 0,
                "best_translation": None, "best_anchor_admissible": None,
            }
            if alternatives:
                admissible = [item for item in alternatives if item[2] is not None and item[2] <= cfg["graph"]["absolute_anchor_limit"]]
                row["best_translation"] = max(item[0] for item in alternatives)
                row["admissible_translations"] = len(admissible)
                row["best_anchor_admissible"] = max(item[0] for item in admissible) if admissible else None
            rows.append(row)
    with (output / "grouping_numbering_oracle.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for name in sorted({row["method"] for row in rows}):
        subset = [row for row in rows if row["method"] == name]
        summary = {
            "cases": len(subset), "qualified": sum(row["actor_status"] == "numbered" for row in subset),
            "full_five_positions": sum(row["positions"] == 5 for row in subset),
            "no_anchor_admissible": sum(row["admissible_translations"] == 0 for row in subset),
            "fallback_oracle_translation": sum(max(row["historical"], row["best_translation"] or 0) for row in subset),
            "fallback_oracle_anchor": sum(max(row["historical"], row["best_anchor_admissible"] or 0) for row in subset),
            "cases_with_hidden_translation_improvement": sum((row["best_translation"] or 0) >
                                                             row["deployed_fallback"] for row in subset),
        }
        print(name, summary, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shared", required=True, type=Path)
    parser.add_argument("--reference", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    evaluate(args.shared, args.reference, args.output)
