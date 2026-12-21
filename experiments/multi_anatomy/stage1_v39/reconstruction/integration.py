"""Cross the measured V34 incumbent, geometric laterality and local E4 evidence."""

import argparse
import csv
from pathlib import Path

import numpy as np

from audit import archived_arrays, correspondence, fixed_correct, report_stats
from audit import save_csv, score_row, sealed_json
from local_fusion import local_labels


BASELINES = ("E0-S1", "E0-original", "Official-original")


def load_map(path):
    receipt = sealed_json(path.with_suffix(".json"))
    data = archived_arrays(path, receipt["sha256"])
    return {
        "xyz_mm": data["xyz_mm"], "semantic": data["part"], "level": data["levels"][0],
        "side": data["side"], "vertex": data["vertex"],
    }, receipt


def local_overlay(base, added):
    use, labels = local_labels(base, added)
    part, level, side = labels
    return {
        "xyz_mm": np.concatenate((base["xyz_mm"], added[use])),
        "semantic": np.concatenate((base["semantic"], part)),
        "level": np.concatenate((base["level"], level)),
        "side": np.concatenate((base["side"], side)),
    }, int(use.sum())


def preservation_row(case, cohort, domain, arm, comparator, mask, current, old, anchor_ok):
    matched, correct = current
    shared = matched & old[0] & mask
    prior = old[1] & mask
    gain = correct & ~old[1] & mask
    damage = prior & ~correct
    return {
        "anatomy": case, "cohort": cohort, "domain": domain, "arm": arm,
        "comparator": comparator, "anchor_ok": int(anchor_ok),
        "shared_prior_correct": int((prior & shared).sum()),
        "shared_damage": int((damage & shared).sum()),
        "all_prior_correct": int(prior.sum()), "all_damage": int(damage.sum()),
        "off_support_damage": int((damage & ~matched).sum()), "gain": int(gain.sum()),
        "old_supported": int((old[0] & mask).sum()), "new_supported": int((matched & mask).sum()),
    }


def preservation_summary(rows):
    groups = {}
    for row in rows:
        key = row["cohort"], row["domain"], row["arm"], row["comparator"]
        groups.setdefault(key, []).append(row)
    output = []
    for (cohort, domain, arm, comparator), items in sorted(groups.items()):
        prior = sum(item["shared_prior_correct"] for item in items)
        damage = sum(item["shared_damage"] for item in items)
        support = sum(item["new_supported"] for item in items)
        old_support = sum(item["old_supported"] for item in items)
        off = sum(item["off_support_damage"] for item in items)
        anchors = sum(item["anchor_ok"] for item in items)
        shared_pass = 100 * (prior - damage) >= 99 * prior
        output.append({
            "cohort": cohort, "domain": domain, "arm": arm, "comparator": comparator,
            "anatomies": len(items), "shared_prior_correct": prior, "shared_damage": damage,
            "off_support_damage": off, "gain": sum(item["gain"] for item in items),
            "shared_preservation_pct": 100. * (prior - damage) / prior if prior else None,
            "anchor_ok_cases": anchors, "old_supported": old_support, "new_supported": support,
            "shared_99pct_pass": shared_pass, "support_and_anchor_pass": (
                off == 0 and support >= old_support and anchors == len(items)),
        })
    return output


def evaluate(shared, archive, laterality, output):
    repair = shared / "sonogym-v34" / "repair"
    v34 = sealed_json(repair / "actor_seal.json")["maps"]
    prior_preservation = sealed_json(repair / "actual_preservation.json")
    c4 = sealed_json(laterality / "actor_seal.json")
    assert set(v34) == set(c4)
    with (repair / "per_anatomy.csv").open(newline="") as stream:
        expected = {row["case"]: row for row in csv.DictReader(stream)}

    rows, preservation, admission, side_comparison = [], [], [], []
    for case, source in sorted(v34.items()):
        source = Path(source)
        fold = source.parent.parent.name
        original, card = load_map(repair / "actors" / fold / case / "Repair.npz")
        pin = c4[case]
        if pin["fold"] != fold or pin["v34"] != card["sha256"]:
            raise ValueError(f"Laterality geometry source mismatch for {case}")
        side = archived_arrays(laterality / "actors" / f"{case}.npz", pin["sha256"])
        np.testing.assert_array_equal(side["base"], original["side"])
        geometric = {**original, "side": side["bilateral_replace"]}
        e4_dir = archive / "pipeline" / "E4" / case
        e4 = sealed_json(e4_dir / "actor.json")
        additive = archived_arrays(e4_dir / "prediction.npz", e4["sha256"])
        n = len(original["xyz_mm"])
        np.testing.assert_array_equal(additive["xyz_mm"][:n], original["xyz_mm"])
        np.testing.assert_array_equal(additive["vertex_index"][:n], original["vertex"])
        local, local_count = local_overlay(original, additive["xyz_mm"][n:])
        combined, combined_count = local_overlay(geometric, additive["xyz_mm"][n:])
        candidates = {"E0": original, "I3_geometric_side": geometric,
                      "V34_plus_local_E4": local, "I3_plus_local_E4": combined}

        # Only the evaluator uses qualified reference coordinates or historical comparator labels.
        evaluation = archive / "evaluation" / f"{case}.json"
        receipt = sealed_json(evaluation)
        reference = archived_arrays(evaluation.with_suffix(".npz"), receipt["reference_sha256"])
        domains = {"full": np.ones(len(reference["part"]), bool), "lumbar": reference["part"] < 3}
        fixed_index = correspondence(original["xyz_mm"], reference)
        np.testing.assert_array_equal(fixed_index, reference["E0_fixed_index"])
        np.testing.assert_array_equal(original["vertex"], reference["E0_vertex_index"])
        baseline = fixed_index >= 0, fixed_correct(fixed_index, original, reference)
        actual = expected[case]
        assert int((baseline[1] & domains["lumbar"]).sum()) == int(actual["actual"])
        assert int(baseline[1].sum()) == int(actual["full"])

        inventory = shared / "sonogym-v32" / "inventory" / fold / case
        comparators = {}
        for comparator in BASELINES:
            old, _ = load_map(inventory / f"{comparator}.npz")
            index = correspondence(old["xyz_mm"], reference)
            comparators[comparator] = index >= 0, fixed_correct(index, old, reference)

        scored = {}
        for arm, pred in candidates.items():
            index = correspondence(pred["xyz_mm"], reference)
            scored[arm] = index >= 0, fixed_correct(index, pred, reference)
            for domain, mask in domains.items():
                rows.append(score_row(case, receipt["cohort"], arm, domain, mask, *scored[arm],
                                      *baseline))
                for comparator, old in comparators.items():
                    anchor_ok = prior_preservation[case][comparator]["anchor_ok"]
                    preservation.append(preservation_row(case, receipt["cohort"], domain, arm,
                                                         comparator, mask, scored[arm], old, anchor_ok))
        for domain, mask in domains.items():
            side_base = scored["I3_geometric_side"]
            for arm, result in (("E0", side_base), ("local_E4_increment_after_I3", scored["I3_plus_local_E4"])):
                side_comparison.append(score_row(case, receipt["cohort"], arm, domain, mask,
                                                 *result, *side_base))
        admission.append({
            "anatomy": case, "cohort": receipt["cohort"], "v34_original_vertices": n,
            "e4_added_vertices": len(additive["xyz_mm"]) - n, "admitted_v34": local_count,
            "admitted_v34_c4": combined_count, "changed_original_side": int(
                (original["side"] != geometric["side"]).sum()),
            "v34_sha256": card["sha256"], "c4_sha256": pin["sha256"], "e4_sha256": e4["sha256"],
            "reference_sha256": receipt["reference_sha256"],
        })
    output.mkdir(parents=True, exist_ok=True)
    summary = report_stats(rows)
    summary.extend(r for r in report_stats(side_comparison) if r["arm"] != "E0")
    for list_ in (rows, preservation, summary):
        for row in list_:
            if row["arm"] == "E0":
                row["arm"] = "I0_V34"
    save_csv(output / "integration_per_anatomy.csv", rows)
    save_csv(output / "integration_summary.csv", summary)
    save_csv(output / "integration_preservation.csv", preservation_summary(preservation))
    save_csv(output / "integration_admission.csv", admission)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("shared", "archive", "laterality", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    evaluate(args.shared, args.archive, args.laterality, args.output)
