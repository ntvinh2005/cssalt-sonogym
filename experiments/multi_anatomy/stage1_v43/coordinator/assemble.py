"""Apply the frozen three-endpoint multiplicity correction to aggregate reports."""
import argparse
import json
from pathlib import Path

from experiments.multi_anatomy.stage1_v42.coordinator.statistics import holm


def assemble(protocol, real, sim):
    rows, pvalues = {}, {}
    real_ledger = real.get("ledger", {})
    rescored = (real_ledger.get("fresh_physical_rescoring") and
                real_ledger.get("paired_evaluated_folds") == protocol["real"]["human_roles"])
    for name, target in protocol["real"]["target_f1"].items():
        row = real.get("pairs", {}).get(name, {}).get("complete")
        eligible = bool(rescored and row and row["pairs"] == protocol["real"]["protocol_people"][name])
        pvalues[name] = row["raw_sign_flip_p"] if eligible else None
        rows[name] = dict(target=target, matched=eligible, observed=row,
                          point_target_pass=bool(eligible and row["candidate"][2] >= target))
    cfg = protocol["simulation"]
    f = sim.get("arms", {}).get("F", {}).get("lumbar", {})
    comparison = sim.get("comparisons", {}).get("F_vs_A")
    eligible = bool(comparison and comparison["n"] == cfg["anatomies"] and
                    f.get("complete") and f.get("per_case_fits") == [len(cfg["seeds"])] and
                    sim.get("exact_matched_a_replay"))
    pvalues["lumbar_joint"] = comparison["sign_flip_p"] if eligible else None
    guards = [entry["passes"] for key, entry in sim.get("legacy_guards", {}).items() if key.startswith("F:")]
    joint = f.get("joint")
    rows["lumbar_joint"] = dict(target=cfg["target"], matched=eligible, observed=comparison,
                               fixed_count=joint, point_target_pass=bool(eligible and joint >= cfg["target"]),
                               historical_retention=f.get("v34_retention"),
                               historical_correct_bins_lost=f.get("damaged"),
                               guards_pass=len(guards) == len(cfg["seeds"]) and all(guards))
    if set(pvalues) != set(protocol["statistics"]["holm"]):
        raise ValueError("Primary family differs from frozen protocol")
    adjusted = holm(pvalues)
    for name, row in rows.items():
        row["holm_adjusted_p"] = adjusted[name]
        row["raw_sign_flip_p"] = pvalues[name]
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("protocol", "real", "simulation", "output"):
        parser.add_argument("--"+option, type=Path, required=True)
    args = parser.parse_args()
    inputs = [json.loads(path.read_text()) for path in (args.protocol, args.real, args.simulation)]
    args.output.write_text(json.dumps(assemble(*inputs), indent=2, sort_keys=True, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
