"""Score every V4 checkpoint using the archived rendering evaluator and fixed threshold."""

import argparse
from collections import defaultdict
import csv
import hashlib
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from run_stage1_confirmation import file_sha256
from workflows.multi_anatomy.stage1_landmark_v6_data import check, sealed
from workflows.multi_anatomy.stage1_landmark_v81_data import receipt
from workflows.multi_anatomy.stage1_model_a_v2 import columns, model_for
from workflows.multi_anatomy.stage1_model_a_v3 import configuration
from campaign import SOURCE
from fit_eval import cloud_metrics, surface_metrics
from train import ARMS


def checkpoint(root, prior, out, arm):
    if arm == "HISTORICAL":
        folder = root/SOURCE/"fits/final/A2"
    elif arm == "V3_CONTROL":
        folder = prior/"training/CONTROL/fits/final/A2"
    elif arm == "FULL":
        selected = sealed(out/"selection.json")
        folder = out/"training/full"/selected["expanded_arm"]/"fits/final/A2"
    else:
        folder = out/"training/matched"/arm/"fits/final/A2"
    card = sealed(folder/"seal.json")
    assert card["epochs"] == 18 and card["selected_epoch"] == 18 and card["threshold"] == .45
    check(folder/"checkpoint.pt", card["checkpoint"])
    return folder/"checkpoint.pt", card["checkpoint"]


def sample(images, targets, rays):
    def batch(ix):
        return torch.from_numpy(np.array(images[ix], dtype=np.float32)).cuda(), None
    hashes = np.array([hashlib.sha256(x.tobytes()).hexdigest() for x in images])
    return SimpleNamespace(images=images, rays={**rays, "target": targets, "image_sha256": hashes}, batch=batch)


def bank_variations(out, prior, anatomy, cohorts):
    p = out/"banks/held"/anatomy
    case = sealed(p/"seal.json")
    for name, expected in case["files"].items():
        check(p/name, expected)
    with np.load(p/"rays.npz") as f:
        rays = {k: f[k] for k in f.files}
    yield "CLEAN", sample(np.load(p/"original.npy", mmap_mode="r"), np.load(p/"targets_original.npy", mmap_mode="r"), rays)
    for condition, profile in (("BASE", "BASELINE_REPLAY"), ("ENHANCED", "COMBINED"), ("LEARNED", "LEARNED")):
        if condition not in case["variants"]:
            continue
        images = np.load(p/f"{condition}.npy", mmap_mode="r")
        labels = np.load(p/f"targets_{condition}.npy", mmap_mode="r")
        for i in range(len(images)):
            yield f"{profile}_{i}", sample(images[i], labels[i], rays)
    if anatomy in cohorts["historical_held"]:
        for arm in ("E1", "E2", "E3a", "E3b"):
            legacy_case = prior/"data"/arm/"robust"/anatomy
            legacy = sealed(legacy_case/"receipt.json")
            for name, digest in legacy["files"].items():
                check(legacy_case/name, digest)
            assert legacy["frames"] == case["frames"]
            images = np.load(legacy_case/"images.npy", mmap_mode="r")[0]
            labels = np.load(legacy_case/"targets.npy", mmap_mode="r")[0]
            yield f"LEGACY_{arm}", sample(images, labels, rays)


def evaluate(root, prior, out, mode, arm):
    cohort = sealed(out/"cohort.json")
    ready = sealed(out/"held_pass.json")
    check(out/"cohort.json", ready["cohort_sha256"])
    if mode != "historical":
        sealed(out/"selection.json")
    anatomies = (cohort["historical_held"] if mode == "historical" else cohort["independent_held"]
                 if mode == "independent" else cohort["historical_held"]+cohort["independent_held"])
    dest = out/"evaluation"/mode/arm
    dest.mkdir(parents=True, exist_ok=True)
    weights, expected = checkpoint(root, prior, out, arm)
    model = model_for("MA3").cuda().eval()
    model.load_state_dict(torch.load(weights, map_location="cuda", weights_only=True))
    cfg = configuration()
    entries = []
    for sid in anatomies:
        check(out/"banks/held"/sid/"seal.json", ready["cases"][sid])
        for profile, data in bank_variations(out, prior, sid, cohort):
            with torch.inference_mode():
                decoded = columns(model, data, np.arange(len(data.images)), cfg)
            row = {"anatomy": sid, "scope": "historical" if sid in cohort["historical_held"] else "independent",
                   "profile": profile, **surface_metrics(data, decoded, .45)}
            cloud_metrics(dest, sid, profile, data, decoded, .45, cfg, row)
            entries.append(row)
        print(mode, arm, sid, len(entries), flush=True)
    if not entries:
        receipt(dest/"summary.json", {"checkpoint": expected, "evaluated": 0, "results": {}})
        return
    data_path = dest/"per_anatomy.csv"
    with data_path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(entries[0]))
        writer.writeheader()
        writer.writerows(entries)
    groups = defaultdict(list)
    for row in entries:
        groups[(row["scope"], row["profile"])].append(row)
    result = {}
    for (domain, profile), group in sorted(groups.items()):
        metrics = {}
        for key in group[0]:
            if key not in ("anatomy", "scope", "profile"):
                observed = [row[key] for row in group if row[key] is not None]
                if observed:
                    metrics[key] = {"macro": float(np.mean(observed)), "median": float(np.median(observed)), "n": len(observed)}
        result.setdefault(domain, {})[profile] = metrics
    receipt(dest/"summary.json", {"checkpoint": expected, "evaluated": len(anatomies), "results": result,
                                  "score_file_sha256": file_sha256(data_path)})


def selection(root, prior, out):
    images = {arm: sealed(out/"evaluation/historical"/arm/"summary.json") for arm in ("HISTORICAL", "A", "B", "C", "D")}
    clean_reference = images["HISTORICAL"]["results"]["historical"]["CLEAN"]["f1_1mm"]["macro"]
    grades = {}
    for arm in ARMS:
        if arm not in images:
            continue
        cases = images[arm]["results"]["historical"]
        clean = cases["CLEAN"]["f1_1mm"]["macro"]
        combined = np.mean([cases[p]["f1_1mm"]["macro"] for p in ("COMBINED_0", "COMBINED_1")])
        grades[arm] = {"clean_f1": clean, "combined_f1": float(combined),
                       "clean_delta_vs_historical": clean-clean_reference,
                       "eligible_for_full_expanded": arm in ("B", "D") and clean >= clean_reference-.01}
    eligible = [arm for arm in ("B", "D") if grades[arm]["eligible_for_full_expanded"]]
    payload = {"expanded_arm": max(eligible, key=lambda arm: (grades[arm]["combined_f1"], arm=="B")) if eligible else None,
               "reason": "Old simulation evaluation anatomies reused for screening. Independent anatomy and Cavalcanti outcomes excluded.",
               "clean_reference": clean_reference, "gate": .01, "metrics": grades,
               "inputs": {arm: file_sha256(out/"evaluation/historical"/arm/"summary.json") for arm in images}}
    receipt(out/"selection.json", payload)
    print(payload, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "prior", "out"):
        parser.add_argument(name, type=Path)
    parser.add_argument("mode", choices=("historical", "independent", "all", "select"))
    parser.add_argument("arm", nargs="?", choices=(*ARMS, "FULL", "HISTORICAL", "V3_CONTROL"))
    args = parser.parse_args()
    if args.mode == "select":
        selection(args.root, args.prior, args.out)
    elif args.mode == "all" and args.arm == "FULL" and sealed(args.out/"selection.json")["expanded_arm"] is None:
        print("Full model not eligible under frozen clean gate", flush=True)
    else:
        evaluate(args.root, args.prior, args.out, args.mode, args.arm)


if __name__ == "__main__":
    main()
