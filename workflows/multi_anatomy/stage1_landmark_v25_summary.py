"""Export cohort comparisons, routing attribution, and the locked representation decision."""

import argparse
import csv
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from run_stage1_confirmation import file_sha256, read_json
from .stage1_landmark_v6_data import check, sealed
from .stage1_landmark_v19_evaluate import write_csv
from .stage1_landmark_v24_summary import flatten_fixed, mean, quality_summary
from .stage1_landmark_v25 import PROTOCOL, V24_DIR, lock
from .stage1_landmark_v25_evaluate import paired_oracle
from .stage1_landmark_v81_data import receipt

SCOPES = ("D28", "calibration", "retrospective", "all44")
PARTS = ("TP", "SAP", "SP", "Sacrum")
COUNTS = ("qualified", "oracle", "gain", "damage", "unclustered", "mixed", "mixed_clusters",
          "new_admission", "added_members", "added_true_lumbar", "added_correct_part",
          "sacrum_consumed", "added_sacrum_members", "lumbar_still_sacrum")


def ratio(hit, total):
    return hit / total if total else None


def semantic_metrics(r):
    tp, fp, fn = (r[k] for k in ("tp", "fp", "fn"))
    return {"precision": ratio(tp, tp + fp), "recall": ratio(tp, tp + fn),
            "f1": ratio(2 * tp, 2 * tp + fp + fn), "iou": ratio(tp, tp + fp + fn)}


def norm_or_null(x, y):
    return float(np.linalg.norm(np.asarray(x) - y)) if x is not None and y is not None else None


def summarize(out, cfg):
    rows = [sealed(p) for p in sorted((out/"evaluator").glob("s*.json"))]
    if len(rows) != 44 or len({r["sid"] for r in rows}) != 44:
        raise ValueError("Missing anatomy evaluator outcomes")
    selection = sealed(out/"selection.json")
    expected = {"D28": (28, 35401, 33955, 1201, 245, 736, 360),
                "calibration": (4, 6519, 6187, 297, 35, 242, 31),
                "retrospective": (12, 14797, 13898, 614, 285, 431, 121)}
    by_scope = {k: [r for r in rows if r["cohort"] == k or k == "all44"] for k in SCOPES}
    anat, cohorts, semantic, anchors, prob, binary, routes = [], [], [], [], [], [], []
    arms = tuple(rows[0]["scores"])
    for r in rows:
        if set(r["scores"]) != set(arms):
            raise ValueError("Unequal cohort denominators")
        for arm, s in r["scores"].items():
            base = r["scores"]["S0"]
            common = {"sid": r["sid"], "cohort": r["cohort"], "fold": r["stage"], "arm": arm,
                      "configured_rule": r["choices"][arm]}
            anchors.append({**common, **s["anchor"], **s["sacrum_geometry"],
                            "centroid_displacement_mm": norm_or_null(s["sacrum_geometry"]["centroid_mm"],
                                                                     base["sacrum_geometry"]["centroid_mm"])})
            binary.append({**common, **s["binary"], **semantic_metrics(s["binary"])})
            anat.append({**common, **{k: s[k] for k in COUNTS}, "delta": s["oracle"] - base["oracle"],
                         **flatten_fixed(s["fixed"]),
                         **{f"instance_{k}": val for k, val in quality_summary([s["quality"]]).items()}})
            routes.extend({**common, "terminal_reason": k, "count": v} for k, v in s["reasons"].items())
            semantic.extend({**common, "part": p, **s["semantic"]["parts"][i],
                             "confusion_TP_SAP_SP_Sacrum_Other": s["semantic"]["confusion"][i]}
                            for i, p in enumerate(PARTS))
        for name, a in r["probability_audit"].items():
            prob.extend({"sid": r["sid"], "cohort": r["cohort"], "population": name,
                         "count": a["count"], "lumbar_majority": a["strict_lumbar_majority"],
                         "strata_sacrum_le_050_le_055_le_075_above": a["strata"], "quantity": k,
                         "valid": v["n"], "quantiles_0_10_25_50_75_90_100": v["q"]}
                        for k, v in a["distributions"].items())
    sac_scoped, sem_scoped, audit_scoped = [], [], []
    for cohort, scene in by_scope.items():
        for arm in arms:
            scored = [r["scores"][arm] for r in scene]
            base = [r["scores"]["S0"] for r in scene]
            totals = {k: sum(s[k] for s in scored) for k in COUNTS}
            terminal = Counter()
            for s in scored:
                terminal.update(s["reasons"])
            if arm == "S0" and cohort in expected:
                keys = ("qualified", "oracle", "unclustered", "mixed")
                actual = (len(scene), *[totals[k] for k in keys], terminal["Sacrum route"], terminal["below confidence"])
                if actual != expected[cohort]:
                    raise ValueError(f"Exact V24 reconciliation differs for {cohort}: {actual}")
            ap = [r["anchor"] for r in scored]
            old = [r["anchor"] for r in base]
            error = [abs(a["reference_signed_error_mm"]) for a in ap if a["reference_signed_error_mm"] is not None]
            error_before = [abs(b["reference_signed_error_mm"]) for a, b in zip(ap, old, strict=True)
                            if a["reference_signed_error_mm"] is not None and b["reference_signed_error_mm"] is not None]
            error_paired = [abs(a["reference_signed_error_mm"]) for a, b in zip(ap, old, strict=True)
                            if a["reference_signed_error_mm"] is not None and b["reference_signed_error_mm"] is not None]
            delta = [abs(a["edge_change_mm"]) for a in ap if a["edge_change_mm"] is not None]
            anchor_rollup = {
                "cohort": cohort, "arm": arm, "valid_anchors": sum(a["valid"] for a in ap),
                "valid_anchors_lost": sum(b["valid"] and not a["valid"] for a, b in zip(ap, old, strict=True)),
                "reference_anchors": sum(a["reference_edge_mm"] is not None for a in ap),
                "comparable": len(error), "abs_error_median_mm": float(np.median(error)) if error else None,
                "abs_error_p90_mm": float(np.quantile(error, .9)) if error else None,
                "abs_error_max_mm": max(error, default=None), "worst_edge_displacement_mm": max(delta, default=0.),
                "paired_p90_error_delta_mm": float(np.quantile(error_paired, .9) - np.quantile(error_before, .9)) if error_before else None,
                "region_hypotheses": sum(a["region_hypotheses"] for a in ap),
                "eligible_region_hypotheses": sum(a["eligible_region_hypotheses"] for a in ap),
            }
            sac_scoped.append(anchor_rollup)
            for p, part in enumerate(PARTS):
                per = [s["semantic"]["parts"][p] for s in scored]
                data = {k: sum(v[k] for v in per) for k in ("tp", "fp", "fn", "qualified")}
                macro = {f"macro_{k}": mean([v[k] for v in per if v["qualified"] > 0])
                         for k in ("precision", "recall", "f1", "iou")}
                sem_scoped.append({"cohort": cohort, "arm": arm, "part": part, **data,
                                   **semantic_metrics(data), **macro})
            metrics = quality_summary([s["quality"] for s in scored])
            fixed = [flatten_fixed(s["fixed"]) for s in scored]
            cohorts.append({"cohort": cohort, "arm": arm, "anatomies": len(scene), **totals,
                            **{f"route_{k}": v for k, v in terminal.items()},
                            "delta": totals["gain"] - totals["damage"],
                            "accuracy": ratio(totals["oracle"], totals["qualified"]),
                            "paired_ci": paired_oracle(scene, arm, cfg),
                            "positive_anatomies": sum(a["oracle"] > b["oracle"] for a, b in zip(scored, base, strict=True)),
                            "negative_anatomies": sum(a["oracle"] < b["oracle"] for a, b in zip(scored, base, strict=True)),
                            **{f"instance_{k}": v for k, v in metrics.items()},
                            **{k: sum(r[k] for r in fixed) for k in fixed[0]}})
        for pop in scene[0]["probability_audit"]:
            values = [r["probability_audit"][pop] for r in scene]
            audit_scoped.append({"cohort": cohort, "population": pop, "count": sum(r["count"] for r in values),
                                "lumbar_majority": sum(r["strict_lumbar_majority"] for r in values),
                                "strata_sacrum_le_050_le_055_le_075_above": np.sum([r["strata"] for r in values], axis=0)})

    events = []
    recovery = defaultdict(Counter)
    for path in sorted((out/"evaluator").glob("*-events.csv")):
        with path.open(newline="") as stream:
            events.extend(csv.DictReader(stream))
    for row in events:
        if row["new_membership"] != "True" and row["new_admission"] != "True":
            continue
        for cohort in (row["cohort"], "all44"):
            counts = recovery[(cohort, row["arm"], row["baseline_reason"])]
            counts["new_admission"] += row["new_admission"] == "True"
            counts["new_membership"] += row["new_membership"] == "True"
            counts["new_qualified_lumbar_members"] += row["new_membership"] == "True" and int(row["true_level"]) > 0 and int(row["true_part"]) in (0, 1, 2)
            counts["new_member_correct_part"] += row["new_membership"] == "True" and row["correct_new_part"] == "True"
            counts["new_member_correct_instance"] += row["new_membership"] == "True" and row["correct_new_instance"] == "True"
            counts["new_member_instance_qualified"] += row["new_membership"] == "True" and row["correct_new_instance"] != ""
            counts["new_sacrum_members"] += row["new_membership"] == "True" and row["true_part"] == "3"
            counts["oracle_gain"] += row["oracle_gain"] == "True"
            counts["oracle_damage"] += row["oracle_damage"] == "True"
    rfolds = [{"fold": f, "arm": arm, **stats, "emitted": arm in data["arms"].values(),
               "anatomies": data["fit_anatomies"]}
              for f, data in selection["routes"].items() for arm, stats in data["fit_statistics"].items()]
    names = {
        "per_anatomy": anat, "cohort": cohorts, "semantic": semantic, "semantic_cohort": sem_scoped,
        "sacrum": anchors, "sacrum_cohort": sac_scoped, "probability": prob, "probability_cohort": audit_scoped,
        "binary": binary, "routing": routes, "recovery_events": events, "fit": rfolds,
        "recovery_attribution": [{"cohort": c, "arm": a, "original_reason": r, **v}
                                 for (c, a, r), v in sorted(recovery.items())],
    }
    (out/"results").mkdir(exist_ok=True)
    for name, content in names.items():
        if content:
            write_csv(out/"results"/f"{name}.csv", content)
    decision = representation_gate(cohorts, sac_scoped, sem_scoped, cfg)
    receipt(out/"results"/"representation_gate.json", {**decision,
            "selection_sha256": file_sha256(out/"selection.json")})
    print(decision, flush=True)


def representation_gate(cohorts, anchors, semantic, cfg):
    by = {(r["cohort"], r["arm"]): r for r in cohorts}
    edges = {(r["cohort"], r["arm"]): r for r in anchors}
    f1 = {(r["cohort"], r["arm"]): r for r in semantic if r["part"] == "Sacrum"}
    rules = cfg["gate"]
    checks = {}
    for arm in sorted({a for _, a in by} - {"S0", "S3E"}):
        d = by["D28", arm]
        problems = []
        if d["delta"] < rules["d28_net_minimum"] or d["positive_anatomies"] < rules["d28_improved_anatomies_minimum"]:
            problems.append("D28 size or multi-anatomy criterion")
        if d["paired_ci"][0] <= rules["min_ci_lower"]:
            problems.append("D28 lower paired 95% bound")
        if by["retrospective", arm]["delta"] <= 0:
            problems.append("retrospective ceiling")
        for scope in SCOPES[:-1]:
            a, b = by[scope, arm], by[scope, "S0"]
            sac, old_sac = f1[scope, arm], f1[scope, "S0"]
            e = edges[scope, arm]
            if a["delta"] < 0:
                problems.append(f"{scope} oracle regression")
            if any(old_sac[f"macro_{k}"] - sac[f"macro_{k}"] > rules["sacrum_macro_drop_max"]
                   for k in ("precision", "recall", "f1")):
                problems.append(f"{scope} Sacrum semantics")
            if (e["valid_anchors_lost"] or e["worst_edge_displacement_mm"] > rules["max_anchor_displacement_mm"]
                    or (e["paired_p90_error_delta_mm"] or 0) > rules["max_boundary_p90_regression_mm"]):
                problems.append(f"{scope} cranial boundary")
            if (a["instance_matched_50"] < b["instance_matched_50"] - rules["maximum_strict_recovery_loss"]
                    or a["instance_matched_75"] < b["instance_matched_75"]
                    or a["instance_fragmented"] > b["instance_fragmented"] * (1 + rules["maximum_fragmentation_increase_fraction"])
                    or a["instance_clusters"] > b["instance_clusters"] * (1 + rules["maximum_cluster_count_growth_fraction"])
                    or a["instance_tiny"] > b["instance_tiny"] + rules["maximum_tiny_cluster_increase"]
                    or a["instance_singletons"] > b["instance_singletons"]):
                problems.append(f"{scope} instance quality")
            if any(a[f"fixed_optimal_level_{k}"] < b[f"fixed_optimal_level_{k}"] for k in ("full", "lumbar")):
                problems.append(f"{scope} fixed-domain potential")
        checks[arm] = {"pass": not problems, "failures": problems}
    passing = [arm for arm, row in checks.items() if row["pass"]]
    best = max(passing, key=lambda k: by["D28", k]["delta"]) if passing else "S0"
    return {"arms": checks, "selected": best, "downstream_eligible": best != "S0"}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    lock(args.out, args.root/V24_DIR)
    check(args.out/"protocol_lock.json", sealed(args.out/"selection.json")["lock"])
    summarize(args.out, read_json(PROTOCOL))
