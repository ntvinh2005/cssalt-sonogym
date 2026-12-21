"""Summarize completed adaptation folds with paired participant resampling."""

import argparse
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path

import numpy as np


TOLS = (.5, 1., 2., 3., 5.)
SEED = 40914


def read(path):
    with path.open() as file:
        return list(csv.DictReader(file))


def write(path, rows):
    cols = list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=cols)
        writer.writeheader()
        writer.writerows(rows)


def combine(rows):
    counts = {}
    for name in ("frames", "prediction_points", "reference_points", "valid_raster_mm2"):
        counts[name] = sum(float(r[name]) for r in rows)
    for tol in TOLS:
        suffix = f"{tol:g}mm"
        hits = []
        for mode, count in (("pred", "prediction"), ("ref", "reference")):
            key = f"{mode}_hits_{suffix}"
            counts[key] = sum(int(r[key]) for r in rows)
            hits.append(counts[key] / max(counts[count+"_points"], 1))
        p, r = hits
        counts.update({
            f"precision_{suffix}": p, f"recall_{suffix}": r,
            f"f1_{suffix}": 2 * p * r / (p + r) if p + r else 0.,
        })
    counts["unmatched_per_cm2_1mm"] = (counts["prediction_points"] - counts["pred_hits_1mm"]) * 100 / counts["valid_raster_mm2"]
    return counts


def subject_rows(records, scan_map, operating):
    grouped = defaultdict(list)
    for row in records:
        if operating and row["operating"] != "True":
            continue
        protocol = row["protocol"]
        scopes = ["all_available"]
        if scan_map[row["scan"]]["historical_selection"] != "pilot":
            scopes.append("historical_16")
        for scope in scopes:
            threshold = "selected" if operating else row["threshold"]
            grouped[(row["method"], scope, protocol, row["subject"], threshold)].append(row)
    result = []
    for (model, scope, protocol, subject, threshold), rows in grouped.items():
        result.append(dict(method=model, scope=scope, protocol=protocol, subject=subject, threshold=threshold,
                           scans=len(rows), **combine(rows)))
    return result


def summarize(records, by_threshold=False):
    groups = defaultdict(list)
    for row in records:
        key = (row["method"], row["scope"], row["protocol"], row["threshold"] if by_threshold else "selected")
        groups[key].append(row)
    output = []
    for (model, scope, protocol, threshold), rows in sorted(groups.items()):
        means = {k: float(np.mean([x[k] for x in rows])) for k in rows[0]
                 if k.startswith(("precision_", "recall_", "f1_", "unmatched_"))}
        values = sorted(r["f1_1mm"] for r in rows)
        pooled = combine(rows)
        output.append({"method": model, "scope": scope, "protocol": protocol, "threshold": threshold,
                       "subjects": len(rows), "scans": sum(r["scans"] for r in rows),
                       "frames": int(pooled["frames"]), "predictions": int(pooled["prediction_points"]),
                       "references": int(pooled["reference_points"]), "pooled_f1_1mm": pooled["f1_1mm"],
                       "median_subject_f1_1mm": float(np.median(values)),
                       "lower_quartile_subject_f1_1mm": float(np.quantile(values, .25)),
                       "weakest_quartile_mean_subject_f1_1mm": float(np.mean(values[:(len(values)+3)//4])),
                       "worst_subject_f1_1mm": values[0], **means})
    return output


def paired(selected):
    cells = defaultdict(dict)
    for r in selected:
        cells[(r["scope"], r["protocol"], r["method"])][r["subject"]] = r
    out, private = [], []
    for (scope, protocol, method), rows in sorted(cells.items()):
        for cmp in ("V4_A", "A2_historical", "V39_continuity", "scratch", "finetune"):
            if cmp == method or not (control := cells.get((scope, protocol, cmp))):
                continue
            overlap = sorted(rows.keys() & control.keys())
            if not overlap:
                continue
            for subj in overlap:
                private.append({"scope": scope, "protocol": protocol, "contrast": f"{method} vs {cmp}",
                                "subject": subj, "f1_delta": rows[subj]["f1_1mm"] - control[subj]["f1_1mm"]})
            values = np.array([rows[s]["f1_1mm"] - control[s]["f1_1mm"] for s in overlap])
            boot = np.random.default_rng(SEED).integers(len(overlap), size=(10000, len(overlap)))
            exclusions = [(values.sum() - i) / (len(values) - 1) for i in values] if len(values) > 1 else [None]
            lb, ub = np.quantile(values[boot].mean(axis=1), [.025, .975])
            out.append(dict(scope=scope, protocol=protocol, method=method, control=cmp,
                            subjects=len(overlap), f1_delta=float(values.mean()), ci_low=float(lb), ci_high=float(ub),
                            improved=int((values > 0).sum()), deteriorated=int((values < 0).sum()),
                            leave_one_out_min=min(exclusions), leave_one_out_max=max(exclusions)))
    return out, private


def precision_recall_comparators(summary, curve, selected, threshold_rows):
    subject_control = {(r["scope"], r["protocol"], r["subject"]): r for r in selected if r["method"] == "V4_A"}
    subject_curves = defaultdict(lambda: defaultdict(list))
    for r in threshold_rows:
        subject_curves[r["scope"], r["protocol"], r["method"]][r["subject"]].append(r)
    historical = {(i["scope"], i["protocol"]): i for i in summary if i["method"] == "V4_A"}
    by_model = defaultdict(list)
    for p in curve:
        scope = p["scope"], p["protocol"]
        if scope in historical and historical[scope]["subjects"] == p["subjects"]:
            by_model[(*scope, p["method"])].append(p)
    out = []
    for (scope, protocol, method), sweep in sorted(by_model.items()):
        control = historical[(scope, protocol)]
        p = [point for point in sweep if point["recall_1mm"] >= control["recall_1mm"]]
        r = [point for point in sweep if point["precision_1mm"] >= control["precision_1mm"]]
        reached_p, reached_r = [], []
        for person, entries in subject_curves[scope, protocol, method].items():
            baseline = subject_control.get((scope, protocol, person))
            if baseline is None:
                continue
            values_p = [x["precision_1mm"] for x in entries if x["recall_1mm"] >= baseline["recall_1mm"]]
            values_r = [x["recall_1mm"] for x in entries if x["precision_1mm"] >= baseline["precision_1mm"]]
            if values_p:
                reached_p.append(max(values_p))
            if values_r:
                reached_r.append(max(values_r))
        out.append(dict(scope=scope, protocol=protocol, method=method, subjects=control["subjects"],
                        target_recall=control["recall_1mm"], threshold_grid_precision_at_least_target_recall=
                        max((point["precision_1mm"] for point in p), default=None),
                        target_precision=control["precision_1mm"], threshold_grid_recall_at_least_target_precision=
                        max((point["recall_1mm"] for point in r), default=None),
                        subjects_reaching_individual_baseline_recall=len(reached_p),
                        subjects_reaching_individual_baseline_precision=len(reached_r)))
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--public", type=Path)
    args = parser.parse_args()
    work = args.output
    m = json.loads((work / "cache/manifest.json").read_text())
    scans = {x["scan"]: x for x in m["scans"]}
    raw = []
    if (work / "controls/per_scan_private.csv").exists():
        raw += read(work / "controls/per_scan_private.csv")
    ledger = []
    for completed in sorted((work / "fits").glob("*/*/complete.json")):
        card = json.loads(completed.read_text())
        records = read(completed.parent / "per_scan_private.csv")
        subject = card["fold"]["test"]
        if any(r["subject"] != subject for r in records) or subject in card["fold"]["train"]:
            raise ValueError("Holdout consistency failure")
        raw += records
        ledger.append({"method": card["method"], "fold": card["fold"]["fold"], "seed": card["seed"],
                       **{k: v for k, v in card.items() if k not in ("method", "fold", "fit_train_subjects", "spec", "seed")}})
    if not raw:
        raise ValueError("No completed fits or frozen control evaluations")
    selected = subject_rows(raw, scans, operating=True)
    paired_results, paired_private = paired(selected)
    summary = summarize(selected)
    threshold_rows = subject_rows(raw, scans, operating=False)
    curves = summarize(threshold_rows, by_threshold=True)
    matched = precision_recall_comparators(summary, curves, selected, threshold_rows)
    write(work / "per_subject_private.csv", selected)
    if paired_private:
        write(work / "paired_subject_deltas_private.csv", paired_private)
    by_arm = defaultdict(list)
    for fit in ledger:
        by_arm[fit["method"]].append(fit)
    budget = []
    for method, fits in sorted(by_arm.items()):
        budget.append({"method": method, "fits": len(fits), "evaluated_folds": len(fits),
                       "real_exposures": sum(f["real_exposures"] for f in fits),
                       "simulation_exposures": sum(f["simulation_exposures"] for f in fits),
                       "optimizer_updates": sum(f["optimizer_updates"] for f in fits),
                       "fit_and_inner_validation_seconds": sum(f["training_and_validation_seconds"] for f in fits),
                       "held_evaluation_and_artifact_seconds": sum(f["test_seconds"] for f in fits),
                       "median_selected_epoch": float(np.median([f["selected_epoch"] for f in fits])),
                       "min_fit_frame_pool": min(f["training_frames"] for f in fits),
                       "max_fit_frame_pool": max(f["training_frames"] for f in fits),
                       "parameter_count": fits[0]["parameters"]})
    files = {"real_operating.csv": summary, "real_paired.csv": paired_results, "real_threshold_curves.csv": curves,
             "fit_ledger.csv": ledger, "real_matched_pr.csv": matched, "training_budget.csv": budget}
    for path in [work] + ([args.public] if args.public else []):
        path.mkdir(parents=True, exist_ok=True)
        for name, contents in files.items():
            if path == args.public:
                if name == "fit_ledger.csv":
                    cols = ("method", "fold", "checkpoint_sha256", "training_manifest_sha256",
                            "initialization_sha256", "job", "parameters")
                    contents = [{k: item[k] for k in cols} for item in contents]
                elif name == "training_budget.csv":
                    contents = [item for item in contents if item["fits"] >= 3]
                else:
                    contents = [item for item in contents if item.get("subjects", 0) >= 3]
            if contents:
                write(path / name, contents)
        cache = work / "cache/manifest.json"
        audit = {k: v for k, v in m.items() if k in ("aggregate", "target", "actor_input", "confirmed_negative_real_ray_count")}
        audit.update({"manifest_sha256": hashlib.sha256(cache.read_bytes()).hexdigest(),
                      "eligible_scans": len(scans), "missing_bundles": len(m["missing"]),
                      "subjects": len({row["subject"] for row in scans.values()}),
                      "loso": "Sorted nine subject IDs; held fold i test, (i+1)%9 validation; other seven fit"})
        (path / "data_aggregate.json").write_text(json.dumps(audit, indent=2) + "\n")
    print(f"Summarized {len(ledger)} fitted/evaluated folds with {len(raw)} scan/threshold rows", flush=True)


if __name__ == "__main__":
    main()
