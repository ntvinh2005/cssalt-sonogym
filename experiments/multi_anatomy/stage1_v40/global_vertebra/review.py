"""Export aggregate and simulated-anatomy study results from corrected scores."""
import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
import shutil

import numpy as np

from experiments.multi_anatomy.stage1_v39.structure.archives import digest


def rows(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def endpoints(outcomes, key):
    result = {}
    for row in outcomes:
        if row["head"] == key:
            tp, detected, qualified = (int(row[field]) for field in ("correct", "predicted", "qualified"))
            result[row["case"]] = np.array([tp, detected, qualified], dtype=float)
    return result


def rates(summed):
    hit, pred, ref = summed.T
    return np.column_stack((hit/np.maximum(1,pred), hit/np.maximum(1,ref), 2*hit/np.maximum(1,pred+ref)))


def paired(new, old):
    if set(new) != set(old):
        raise ValueError("Held case inventory changed")
    ordered = sorted(new)
    new = np.stack([new[k] for k in ordered])
    old = np.stack([old[k] for k in ordered])
    if not np.array_equal(new[:,2], old[:,2]):
        raise ValueError("Evaluation qualification changed")
    rng = np.random.default_rng(40342)
    draws = rng.integers(len(new), size=(10000,len(new)))
    estimates = (rates(new[draws].sum(1)) - rates(old[draws].sum(1)))*100.
    change = (rates(new.sum(0, keepdims=True)) - rates(old.sum(0, keepdims=True)))[0]*100.
    ci = np.quantile(estimates, [.025,.975], axis=0)
    return {k: {"absolute_change_pp": float(change[i]),
                "paired_95ci_pp": ci[:,i].tolist()} for i,k in enumerate(("precision","recall","f1"))}


def import_value(path):
    return json.loads(path.read_text())


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    checkpoints, benchmark, training = {}, {}, {}
    dataset = {}
    for name in ("actor_manifest.json", "supervision_manifest.json", "folds.json"):
        dataset[name] = digest(args.root / "cache" / name)
    for arm in ("c2","c3","c2r"):
        run = args.root / arm
        out = args.output / arm
        out.mkdir(exist_ok=True)
        checkpoints[arm] = []
        for receipt in sorted(run.glob("fold-*_receipt.json")):
            item = import_value(receipt)
            point = run / item["checkpoint"]
            if digest(point) != item["checkpoint_sha256"]:
                raise ValueError("Checkpoint digest changed")
            number = item["fold"]["fold"]
            shutil.copyfile(run / f"fold-{number}_curve.csv", out / f"fold-{number}_curve.csv")
            key = ("checkpoint", "checkpoint_sha256", "epoch", "epochs", "optimizer_updates", "parameters",
                   "seconds", "thresholds", "train_anatomies", "val_anatomies")
            public = {field: item[field] for field in key}
            public.update(fold=number, held_anatomies=len(item["held"]),
                          split_sha256=sha256(json.dumps(item["fold"], sort_keys=True).encode()).hexdigest(),
                          held_outputs_sha256=sha256(json.dumps(item["held"], sort_keys=True).encode()).hexdigest())
            checkpoints[arm].append(public)
        if len(checkpoints[arm]) != 5:
            raise ValueError("Expected five completed fits")
        training[arm] = {"fit_seconds": sum(r["seconds"] for r in checkpoints[arm]),
                         "optimizer_updates": sum(r["optimizer_updates"] for r in checkpoints[arm])}
        shutil.copyfile(run / "evaluation_world" / "summary.json", out / "summary.json")
        benchmark[arm] = rows(run / "evaluation_world" / "detection_per_anatomy.csv")
    comparison = {arm: {key: paired(endpoints(benchmark[arm],key), endpoints(benchmark["c2"],key))
                        for key in ("center","boundary")} for arm in ("c3","c2r")}
    diagnostics = []
    for path in sorted((args.root / "c2r").glob("fold-*_hard_negatives.json")):
        diagnostic = import_value(path)
        validation = diagnostic["baseline_validation"]
        quantities = ("negative_positions","predicted","qualified","matched","center_peaks_in_qualified_sacrum")
        diagnostics.append({"fold": diagnostic["fold"], "inner_validation_anatomies": len(validation),
                            "fit_negative_positions": diagnostic["fit_negative_positions"],
                            **{k: sum(row[k] for row in validation) for k in quantities}})
    no_pretrain = {"initialization":"Random full-model initialization with matched fitting seeds",
                   "fits":checkpoints, "data_manifests":dataset, "training":training}
    for name, value in (("checkpoint_index.json", no_pretrain), ("geometry_paired_bootstrap.json", comparison),
                        ("sacral_negative_qualification.json", diagnostics)):
        (args.output / name).write_text(json.dumps(value, indent=2) + "\n")
    shutil.copyfile(args.root / "figures/learning_curves.png", args.output / "learning_curves.png")


if __name__ == "__main__":
    main()
