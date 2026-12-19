"""Summarize locked V4 screening outcomes with paired subject-level intervals."""

import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path

import numpy as np

from workflows.multi_anatomy.stage1_landmark_v6_data import check, sealed
from workflows.multi_anatomy.stage1_landmark_v81_data import receipt
from real import evaluation_module

GROUPS = ("robotic_primary", "handheld", "robotic_alternative_no_annotated_perpendicular", "robotic_secondary")
TOLERANCES = (.5, 1., 2., 3., 5.)


def metrics(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def interval(values):
    a = np.asarray(values)
    rng = np.random.default_rng(20261220)
    boot = rng.choice(a, (5000,len(a)), replace=True).mean(1)
    return {"mean": float(a.mean()), "ci_95": np.quantile(boot, [.025, .975]).tolist(), "units": len(a)}


def factorial(measures):
    ids = set(measures["A"])
    assert all(set(measures[arm]) == ids for arm in ("B", "C", "D"))
    anatomy, acoustics, interaction = [], [], []
    for key in sorted(ids):
        a, b, c, d = (measures[arm][key] for arm in ("A", "B", "C", "D"))
        anatomy.append(.5*((b-a)+(d-c)))
        acoustics.append(.5*((c-a)+(d-b)))
        interaction.append((d-b)-(c-a))
    return {"more_anatomy": interval(anatomy), "enhanced_acoustics": interval(acoustics),
            "interaction": interval(interaction)}


def aggregate_real(out, external, previous_code):
    evaluator, _, _, score = evaluation_module(previous_code, external)
    cohort = {r["scan_id"]: r for r in evaluator.manifest().values() if r["partition"] == "heldout"}
    base = out/"cavalcanti_exploratory"
    scans = []
    hashes = None
    for shard in range(2):
        part = sealed(base/f"shard-{shard}.json")
        check(out/"selection.json", part["selection_sha256"])
        if hashes is None:
            hashes = part["checkpoint_hashes"]
        assert hashes == part["checkpoint_hashes"]
        for case in part["scans"]:
            for name, digest in case["files"].items():
                check(base/name, digest)
            scans.append(case["scan"])
    assert len(scans) == 16 and set(scans) == set(cohort)
    values, subjects, rows = {}, [], []
    for arm in hashes:
        values[arm] = {}
        bank = []
        for sid in scans:
            path = base/arm/"visualizations"/sid
            view = json.loads((path/"scan.json").read_text())
            reconstructed = path/"reconstruction_metrics.json"
            if reconstructed.is_file():
                view.update({"e2_"+k:v for k,v in json.loads(reconstructed.read_text()).items()})
            bank.append(view)
            rows.append({"arm": arm, **view})
        for stage in ("E1", "E2-fused"):
            for group in GROUPS:
                case, _ = score.aggregate([r for r in bank if r["selection"] == group], stage, group)
                subjects.extend({"arm": arm, **r} for r in case)
                values[arm][f"{stage}/{group}"] = {r["subject_id"]:r for r in case if r.get("f1_1mm") is not None}
    paired = {}
    for arm, by_group in values.items():
        paired[arm] = {}
        for group, by_subject in by_group.items():
            if not by_subject:
                continue
            base = values["HISTORICAL"][group]
            control = values["V3_CONTROL"][group]
            matched = values["A"][group]
            assert set(base) == set(control) == set(matched) == set(by_subject)
            paired[arm][group] = {
                metric: {"score": interval([r[metric] for r in by_subject.values()]),
                         "vs_historical": interval([r[metric]-base[unit][metric] for unit,r in by_subject.items()]),
                         "vs_v3_control": interval([r[metric]-control[unit][metric] for unit,r in by_subject.items()]),
                         "vs_matched_A": interval([r[metric]-matched[unit][metric] for unit,r in by_subject.items()])}
                for metric in ("f1_1mm", "precision_1mm", "recall_1mm")
            }
    effects = {}
    for stage in ("E1", "E2-fused"):
        for group in GROUPS:
            key = f"{stage}/{group}"
            measures = {arm: {sid:r["f1_1mm"] for sid,r in values[arm][key].items()} for arm in ("A","B","C","D")}
            if measures["A"]:
                effects[key] = factorial(measures)
    return paired, subjects, rows, effects


def write_csv(path, rows):
    if not rows:
        return
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", newline="") as out:
        writer = csv.DictWriter(out, fields)
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("out", "external", "previous_code"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    out = args.out
    cohort = sealed(out/"cohort.json")
    selection = sealed(out/"selection.json")
    arms = ["HISTORICAL", "V3_CONTROL", "A", "B", "C", "D"] + (["FULL"] if selection["expanded_arm"] else [])
    real, subjects, scans, real_effects = aggregate_real(out, args.external, args.previous_code)
    simulated = []
    for arm in arms:
        scopes = ("all",) if arm in ("FULL", "V3_CONTROL") else ("historical", "independent")
        for scope in scopes:
            folder = out/"evaluation"/scope/arm
            record = sealed(folder/"summary.json")
            if record["evaluated"]:
                check(folder/"per_anatomy.csv", record["score_file_sha256"])
                simulated.extend({"arm": arm, **r} for r in metrics(folder/"per_anatomy.csv"))
    sims = defaultdict(dict)
    for row in simulated:
        sims[(row["arm"],row["scope"],row["profile"])][row["anatomy"]] = float(row["f1_1mm"])
    # Preserve paired anatomy IDs within each report calculation.
    sim_comparisons = {}
    for (arm, domain, profile), values in sims.items():
        reference = sims[("HISTORICAL",domain,profile)]
        assert set(values) == set(reference)
        sim_comparisons.setdefault(arm, {}).setdefault(domain, {})[profile] = {
            "score": interval(list(values.values())),
            "vs_historical": interval([value-reference[sid] for sid,value in values.items()]),
        }
    simulation_effects = {}
    for domain in ("historical", "independent"):
        if ("A",domain,"CLEAN") not in sims:
            continue
        simulation_effects[domain] = {}
        for profile in ("CLEAN", "COMBINED"):
            participants = {}
            for arm in ("A", "B", "C", "D"):
                if profile == "CLEAN":
                    participants[arm] = sims[(arm,domain,profile)]
                else:
                    v0,v1 = (sims[(arm,domain,f"COMBINED_{variant}")] for variant in range(2))
                    participants[arm] = {sid:.5*(value+v1[sid]) for sid,value in v0.items()}
            simulation_effects[domain][profile] = factorial(participants)
    target = {}
    for arm in arms:
        clean = sim_comparisons[arm]["historical"]["CLEAN"]["vs_historical"]["mean"]
        real_gain = real[arm]["E1/robotic_primary"]["f1_1mm"]["vs_historical"]["mean"]
        target[arm] = {"robotic_primary_f1_delta": real_gain, "clean_f1_delta": clean,
                       "point_estimate_meets_target": bool(real_gain >= .05 and clean >= -.01)}
    dst = out/"results"
    dst.mkdir(exist_ok=True)
    write_csv(dst/"simulation_per_anatomy.csv", simulated)
    write_csv(dst/"cavalcanti_per_subject.csv", subjects)
    write_csv(dst/"cavalcanti_per_scan.csv", scans)
    receipts = {"selection":selection, "simulation":sim_comparisons, "cavalcanti_exploratory":real,
                "factorial_effects":{"simulation":simulation_effects, "cavalcanti_exploratory":real_effects},
                "candidate_target": {"min_real_F1_change": .05, "max_clean_sim_F1_degradation": .01, "by_arm": target}}
    receipt(dst/"comparison.json", receipts)
    text = [
        "# Model A V4 review", "",
        "Model selection and full-fit authorization use only the historical simulation cohort.",
        "Cavalcanti comparisons use a previously inspected cohort. Independent synthetic anatomies remain separate.", "",
        f"Fitting anatomies 28 / 56. Historical held anatomies {len(cohort['historical_held'])}.",
        f"Independent held anatomies {len(cohort['independent_held'])}. Full expanded fit selection {selection['expanded_arm']}.", "",
        "| Checkpoint | Historical clean F1 % | Independent clean F1 % | Robot perpendicular F1 % | Handheld F1 % | Robot 3D F1 % |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for arm in arms:
        measured = sim_comparisons[arm]
        hist = measured["historical"]["CLEAN"]["score"]["mean"]
        independent = measured.get("independent",{}).get("CLEAN",{}).get("score",{}).get("mean")
        metrics_ = real[arm]
        p = [metrics_[group]["f1_1mm"]["score"]["mean"]
             for group in ("E1/robotic_primary", "E1/handheld", "E2-fused/robotic_primary")]
        values = [hist, independent, *p]
        text.append("| "+" | ".join([arm]+[f"{100*v:.2f}" if v is not None else "—" for v in values])+" |")
    text += ["", "## Factorial effects", "",
             "Effects are paired percentage-point differences. Anatomy averages B minus A and D minus C. Acoustics averages C minus A and D minus B. Interaction is D minus B minus C plus A.", "",
             "| Domain | Anatomy | Acoustics | Interaction |", "| --- | --- | --- | --- |"]
    panels = {f"{domain} {profile}": values for domain, by_profile in simulation_effects.items()
              for profile,values in by_profile.items()}
    panels.update({name: real_effects[name] for name in ("E1/robotic_primary","E1/handheld")})
    for name, effects in panels.items():
        values = []
        for kind in ("more_anatomy", "enhanced_acoustics", "interaction"):
            v = effects[kind]
            lo, hi = (100*x for x in v["ci_95"])
            values.append(f"{100*v['mean']:+.2f} [{lo:+.2f}, {hi:+.2f}]")
        text.append("| " + " | ".join([name, *values]) + " |")
    winners = [arm for arm,v in target.items() if v["point_estimate_meets_target"]]
    text += ["", f"Screening point-estimate target met by {', '.join(winners) if winners else 'no checkpoint'}.",
             "", "Tables use fixed 1 mm tolerance. The full metrics and paired intervals are in the CSVs and comparison JSON.", ""]
    (dst/"REPORT.md").write_text("\n".join(text))
    print((dst/"REPORT.md").read_text(), flush=True)


if __name__ == "__main__":
    main()
