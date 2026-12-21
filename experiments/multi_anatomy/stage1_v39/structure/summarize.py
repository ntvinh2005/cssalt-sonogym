"""Build compact V39 cohort statistics and reproducible control summaries."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from archives import score, sealed, verified_arrays


def read(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def save(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def comparison(name, correct, incumbent, den, boot):
    ratio = correct / den
    delta = correct - incumbent
    q = int(np.ceil(len(ratio) / 4))
    macro_boot = (delta / den)[boot].mean(axis=1)
    pooled_boot = delta[boot].sum(axis=1) / den[boot].sum(axis=1)
    macro_ci = np.quantile(macro_boot, (0.025, 0.975))
    pooled_ci = np.quantile(pooled_boot, (0.025, 0.975))
    return {
        "method": name, "anatomies": len(den), "correct": int(correct.sum()), "den": int(den.sum()),
        "pooled_accuracy": float(correct.sum() / den.sum()), "macro_accuracy": float(ratio.mean()),
        "median": float(np.median(ratio)), "q25": float(np.quantile(ratio, 0.25)),
        "weakest_quartile": float(np.sort(ratio)[:q].mean()), "worst": float(ratio.min()),
        "above_90_percent": int((ratio > .9).sum()), "below_20_percent": int((ratio < .2).sum()),
        "improved": int((delta > 0).sum()), "deteriorated": int((delta < 0).sum()),
        "pooled_delta": float(delta.sum() / den.sum()), "macro_delta": float((delta / den).mean()),
        "pooled_paired_CI_low": float(pooled_ci[0]), "pooled_paired_CI_high": float(pooled_ci[1]),
        "macro_paired_CI_low": float(macro_ci[0]), "macro_paired_CI_high": float(macro_ci[1]),
    }


def historical_v38(shared, reference_dir, cases, output):
    source = shared / "sonogym-v38" / "stage1" / "evaluation"
    repair = sealed(shared / "sonogym-v34" / "repair" / "actor_seal.json")
    results = []
    for case in sorted(cases):
        data, _ = verified_arrays(Path(repair["maps"][case]).with_suffix(".npz"))
        reference, ref_card = verified_arrays(reference_dir / f"{case}.npz", "reference_sha256")
        maps, card = verified_arrays(source / f"{case}.npz", "arrays")
        if card["reference"] != ref_card["reference_sha256"]:
            raise ValueError(f"Unexpected V38 reference for {case}")
        np.testing.assert_array_equal(maps["vertex"], data["vertex"])
        np.testing.assert_array_equal(maps["Safeguarded_V34"], data["levels"][0])
        index = reference["E0_fixed_index"]
        lumbar = reference["part"] < 3
        incumbent_good = score(data, data["levels"][0], index, reference)[2]
        for arm, labels in maps.items():
            if arm in {"vertex", "graded_region_ids"}:
                continue
            seen, fields, good = score(data, labels, index, reference)
            results.append({
                "anatomy": case, "arm": arm, "lumbar_correct": int((good & lumbar).sum()),
                "lumbar_total": int(lumbar.sum()), "full_correct": int(good.sum()), "full_total": len(lumbar),
                "gained": int((good & ~incumbent_good & lumbar).sum()),
                "damaged": int((incumbent_good & ~good & lumbar).sum()),
            })
    save(output / "v38_replay_per_anatomy.csv", results)
    return results


def historical_v29(shared, reference_dir, cases, output):
    source = shared / "sonogym-v29" / "evaluator"
    results = []
    for model in ("Selected", "JLong"):
        for case in sorted(cases):
            path, = (source / model).glob(f"*/{case}.npz")
            reference, ref_card = verified_arrays(reference_dir / f"{case}.npz", "reference_sha256")
            maps, card = verified_arrays(path, "arrays_sha256")
            if card["reference_sha256"] != ref_card["reference_sha256"]:
                raise ValueError(f"Unexpected V29 reference for {case}")
            np.testing.assert_array_equal(maps["fixed_part"], reference["part"])
            lumbar = reference["part"] < 3
            for arm in ("A0", "A3", "A4", "A4G"):
                good = maps[f"{arm}_correct"]
                recorded = card["scores"][arm]
                outcome = int((good & lumbar).sum()), int(good.sum())
                if outcome != (recorded["lumbar"], recorded["full"]):
                    raise ValueError(f"V29 fixed correctness mismatch for {model} {case} {arm}")
                results.append({"model": model, "arm": arm, "anatomy": case, "lumbar_correct": outcome[0],
                                "lumbar_total": int(lumbar.sum()), "full_correct": outcome[1], "full_total": len(lumbar)})
    save(output / "v29_replay_per_anatomy.csv", results)
    return results


def summarize(shared, reference, output):
    rows = read(output / "replay_per_anatomy.csv")
    cases = [row["anatomy"] for row in rows]
    observed = np.asarray([int(row["V34_lumbar"]) for row in rows])
    denominators = np.asarray([int(row["lumbar_bins"]) for row in rows])
    boot = np.random.default_rng(39001).integers(0, len(rows), (10_000, len(rows)))
    v38 = historical_v38(shared, reference, cases, output)
    v29 = historical_v29(shared, reference, cases, output)
    methods = {
        name: np.asarray([int(row[name]) for row in rows])
        for name in ("V34_lumbar", "E0_archived", "R2_G0", "V30_E0_S1", "O1", "O2_exact_relative", "O4")
    }
    for method in sorted({row["arm"] for row in v38}):
        values = {row["anatomy"]: row["lumbar_correct"] for row in v38 if row["arm"] == method}
        methods[f"V38_{method}"] = np.asarray([values[case] for case in cases])
    for model, arm in sorted({(row["model"], row["arm"]) for row in v29}):
        values = {row["anatomy"]: row["lumbar_correct"] for row in v29 if (row["model"], row["arm"]) == (model, arm)}
        methods[f"V29_{model}_{arm}"] = np.asarray([values[case] for case in cases])
    source = output / "actor" / "grouping_per_anatomy.csv"
    if source.exists():
        grouped = read(source)
        for method in ("longitudinal", "longitudinal_incumbent_fallback",
                       "longitudinal_e2", "longitudinal_e2_incumbent_fallback"):
            values = {row["anatomy"]: int(row["lumbar"]) for row in grouped if row["method"] == method}
            methods[f"C1_{method}"] = np.asarray([values[case] for case in cases])
    result = [comparison(method, correct, observed, denominators, boot) for method, correct in methods.items()]
    save(output / "statistical_summary.csv", result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shared", required=True, type=Path)
    parser.add_argument("--reference", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    summarize(args.shared, args.reference, args.output)
