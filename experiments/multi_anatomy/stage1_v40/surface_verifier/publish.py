"""Extract aggregate results from the private verifier run."""
import argparse
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path

import numpy as np


def csv_rows(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def save_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def mean(rows, key):
    values = [float(r[key]) for r in rows if r[key] not in ("", None)]
    return float(np.mean(values)) if values else None


def collect(args):
    args.publish.mkdir(exist_ok=True, parents=True)
    source = json.loads((args.cache/"manifest.json").read_text())
    fits, samples, annotation_curves, folds_receipts = defaultdict(list), defaultdict(list), [], []
    for fold in sorted(args.run.glob("fold_*")):
        for receipt in fold.glob("*/fit_receipt.json"):
            data = json.loads(receipt.read_text())
            fits[data["mode"]].append(data)
        path = fold/"candidate_metrics_private.csv"
        if path.is_file():
            for row in csv_rows(path):
                samples[row["protocol"], row["depth_mm"], row["arm"], row["mode"], row["subject"]].append(row)
        path = fold/"surface_curves_private.csv"
        if path.is_file():
            annotation_curves.extend(csv_rows(path))
    surface = csv_rows(args.run/"subject_metrics_private.csv")
    for row in csv_rows(args.run/"aggregate.csv"):
        key = row["protocol"], row["mode"]
        selected = [r for r in surface if (r["protocol"], r["mode"]) == key]
        row.update(curve_precision_at_operating_recall=mean(selected, "curve_precision_at_operating_recall"),
                   curve_recall_at_operating_precision=mean(selected, "curve_recall_at_operating_precision"),
                   subjects_reaching_operating_recall=sum(bool(r["curve_precision_at_operating_recall"]) for r in selected),
                   subjects_reaching_operating_precision=sum(bool(r["curve_recall_at_operating_precision"]) for r in selected))
        folds_receipts.append(row)
    save_csv(args.publish/"surface_aggregate.csv", folds_receipts)
    per_subject = defaultdict(list)
    for (*key, _), rows in samples.items():
        per_subject[tuple(key)].append({metric: mean(rows, metric) for metric in ("ap", "auroc", "brier", "ece")})
    save_csv(args.publish/"candidate_aggregate.csv", [
        dict(protocol=key[0], depth_mm=key[1], arm=key[2], mode=key[3], subjects=len(rows),
             **{metric: mean(rows, metric) for metric in ("ap", "auroc", "brier", "ece")})
        for key, rows in sorted(per_subject.items())])
    study = dict(
        available_bundles=len(source["scans"]), unavailable_bundles=len(source["missing"]), folds=len(source["folds"]),
        frames=sum(r["frames"] for r in source["scans"]), positive_frames=sum(r["positive_frames"] for r in source["scans"]),
        dataset_sha256=hashlib.sha256((args.cache/"manifest.json").read_bytes()).hexdigest(),
        frozen_detector_sha256={k: sorted({r["checkpoints"][k] for r in source["scans"]}) for k in ("A","HISTORICAL")},
        completed_fits={mode: {name: [r[name] for r in rows]
                               for name in ("checkpoint_sha256", "updates", "selected_epoch", "elapsed_seconds",
                                            "training_qualified_unique", "validation_qualified_unique")}
                        | {"fits": len(rows), "parameters": rows[0]["parameters"]}
                        for mode, rows in sorted(fits.items())})
    (args.publish/"training_provenance.json").write_text(json.dumps(study, indent=2)+"\n")
    lines = []
    for (protocol, mode, threshold), rows in sorted(group_curves(annotation_curves).items()):
        lines.append(dict(protocol=protocol, mode=mode, threshold=threshold, subjects=len(rows),
                          precision=mean(rows, "precision"), recall=mean(rows, "recall"), f1=mean(rows, "f1")))
    save_csv(args.publish/"surface_curve_aggregate.csv", lines)


def group_curves(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row["protocol"], row["mode"], float(row["threshold"])].append(row)
    return groups


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("cache", "run", "publish"):
        parser.add_argument("--"+key, type=Path, required=True)
    collect(parser.parse_args())
