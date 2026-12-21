"""Seal reference-free grouping predictions, then score separately."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from archives import arrays, digest, index_for, score, sealed, verified, verified_arrays
from grouping import anonymous_chain, explicit_e2, number_chain
from workflows.multi_anatomy.stage1_landmark_v141 import directories
from workflows.multi_anatomy.stage1_landmark_v151 import cohort


def produce(shared, historical_root, output):
    repair_root = shared / "sonogym-v34" / "repair"
    summary = {}
    cfg = json.loads(Path("experiments/multi_anatomy/stage1_model_b_v37/protocol.json").read_text())
    for case, path in sorted(sealed(repair_root / "actor_seal.json")["maps"].items()):
        data, r_card = verified_arrays(Path(path).with_suffix(".npz"))
        fold = Path(path).parents[1].name
        inventory = shared / "sonogym-v32" / "inventory" / fold / case / "E0-S1.json"
        inv = sealed(inventory)
        actor_path = Path(inv["source"]["source"]) / "actor.json"
        verified(actor_path, inv["source"]["actor_hash"])
        card = json.loads(actor_path.read_text())
        role, index = cohort(card["stage"])
        _, prior_dir, _ = directories(historical_root, role, index)
        prior_source = prior_dir / "S2" / "configuration.json"
        prior = sealed(prior_source)["prior"]
        original = data["levels"][0]
        nodes = card["nodes"]
        for node in nodes:
            if not np.all(data["membership"][node["vertices"]] == node["id"]):
                raise ValueError(f"Actor membership mismatch for {case}")
        results, receipt = {"vertex": data["vertex"], "V34": original}, {}
        for name, e2 in (("longitudinal", {}), ("longitudinal_e2", explicit_e2(card))):
            chain = anonymous_chain(nodes, prior["prior"]["spacing"], e2)
            levels, reason = number_chain(
                chain, card["numbering"]["anchor"], prior,
                anchor_limit=cfg["graph"]["absolute_anchor_limit"], anchor_margin=cfg["graph"]["anchor_margin"],
            )
            # Emit levels for accepted fragments and preserve the frozen map as a
            # separately named fallback comparator. A valid physical point can abstain.
            predicted = np.zeros_like(original)
            patched = original.copy()
            group_id = np.full(len(original), -1, dtype=int)
            for slot, group in chain:
                members = np.isin(data["membership"], group.nodes)
                group_id[members] = slot
            for key, label in levels.items():
                members = data["membership"] == key
                predicted[members] = label
                patched[members] = label
            results[name] = predicted
            results[f"{name}_incumbent_fallback"] = patched
            results[f"{name}_groups"] = group_id
            receipt[name] = {
                "positions": len(chain), "nodes": len(nodes), "numbered": len(levels), "reason": reason,
                "absolute_levels": levels,
                "anonymous_membership": {slot: group.nodes for slot, group in chain},
            }
        target = output / f"{case}.npz"
        np.savez_compressed(target, **results)
        summary[case] = {
            "actor_sha256": digest(actor_path), "prior_sha256": digest(prior_source),
            "v34_sha256": r_card["sha256"], "predictions_sha256": digest(target),
            "fold": fold, "cohort": inv["cohort"], "methods": receipt,
        }
    (output / "actor_receipt.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")


def evaluate(shared, reference_dir, output):
    repair_root = shared / "sonogym-v34" / "repair"
    repair = sealed(repair_root / "actor_seal.json")
    actor_receipt = json.loads((output / "actor_receipt.json").read_text())
    rows = []
    for case, meta in actor_receipt.items():
        data, _ = verified_arrays(Path(repair["maps"][case]).with_suffix(".npz"))
        reference, _ = verified_arrays(reference_dir / f"{case}.npz", "reference_sha256")
        target = output / f"{case}.npz"
        verified(target, meta["predictions_sha256"])
        predictions = arrays(target)
        index = index_for(data["xyz_mm"], reference)
        np.testing.assert_array_equal(index, reference["E0_fixed_index"])
        np.testing.assert_array_equal(predictions["vertex"], data["vertex"])
        lumbar = reference["part"] < 3
        _, _, historical = score(data, predictions["V34"], index, reference)
        conditional = reference["part"][index >= 0] < 3
        nearest = index[index >= 0][conditional]
        owner = reference["owner"][index >= 0][conditional]
        for name in ("V34", "longitudinal", "longitudinal_incumbent_fallback",
                     "longitudinal_e2", "longitudinal_e2_incumbent_fallback"):
            levels = predictions[name]
            _, fields, correct = score(data, levels, index, reference)
            group = predictions.get(name.removesuffix("_incumbent_fallback") + "_groups")
            qualified = 0
            consistent = 0
            if group is not None:
                for slot in np.unique(group[nearest]):
                    if slot >= 0:
                        subset = owner[group[nearest] == slot]
                        qualified += len(subset)
                        consistent += int(np.bincount(subset).max())
            rows.append({
                "anatomy": case, "cohort": meta["cohort"], "method": name, "lumbar": int((correct & lumbar).sum()),
                "den": int(lumbar.sum()), "full": int(correct.sum()), "full_den": len(lumbar),
                "level": int((fields[1] & lumbar).sum()), "gained": int((correct & ~historical & lumbar).sum()),
                "damaged": int((historical & ~correct & lumbar).sum()),
                "unresolved_matched": int((levels[nearest] == 0).sum()), "grouped_bins": qualified,
                "group_purity_numerator": consistent,
            })
    with (output / "grouping_per_anatomy.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for arm in sorted({row["method"] for row in rows}):
        selected = [row for row in rows if row["method"] == arm]
        print(arm, {key: sum(row[key] for row in selected) for key in selected[0]
                    if key not in {"anatomy", "cohort", "method"}}, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("actor", "evaluate"))
    parser.add_argument("--shared", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--historical-root", type=Path)
    parser.add_argument("--reference", type=Path)
    args = parser.parse_args()
    if args.mode == "actor":
        produce(args.shared, args.historical_root, args.output)
    else:
        evaluate(args.shared, args.reference, args.output)
