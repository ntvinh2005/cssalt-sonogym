"""Verify historical V4 receipts, directly reproduce metrics and enumerate fit exposures."""
import argparse
from collections import defaultdict
import csv
from hashlib import sha256
import json
from pathlib import Path
import subprocess

import numpy as np

from contracts import full_label_exposures
from depth_candidates import ARMS, opened, write_csv, write_json
from real import evaluation_module
from score import checkpoint
from workflows.multi_anatomy.stage1_landmark_v6_data import check, sealed


def digest(file):
    return sha256(file.read_bytes()).hexdigest()


def interval(values, reference=None):
    points = np.asarray(values)
    if reference is not None:
        points = points-np.asarray(reference)
    r = np.random.default_rng(39012026)
    means = r.choice(points, size=(10000, len(points)), replace=True).mean(axis=1)
    return {"mean": float(points.mean()), "median": float(np.median(points)),
            "weakest_quartile_mean": float(np.sort(points)[:max(1, int(np.ceil(.25*len(points))))].mean()),
            "ci_low": float(np.quantile(means, .025)), "ci_high": float(np.quantile(means, .975)),
            "n": len(points)}


def f1_by_subject(scans):
    counts = defaultdict(lambda: np.zeros(4))
    for scan in scans:
        counts[scan["subject_id"]] += [scan[key] for key in (
            "prediction_points", "prediction_hits_1mm", "reference_points", "reference_hits_1mm")]
    f1 = {}
    for subject, (p, tp, r, tr) in counts.items():
        p1, r1 = tp/p if p else 0, tr/r if r else 0
        f1[subject] = 2*p1*r1/(p1+r1) if p1+r1 else 0
    return f1


def expose(folder, out, arm):
    fit = sealed(folder/"fits/final/A2/seal.json")
    check(folder/"fits/final/A2/history.json", fit["history"])
    history = json.loads((folder/"fits/final/A2/history.json").read_text())
    exact = sealed(folder/"realized_exposures.json")
    labels = full_label_exposures(exact)
    assert exact["all"]*150 == sum(labels.values()) == fit["examples_processed"]*150
    assert exact["archived"]+exact["replayed"] == exact["all"]
    assert fit["updates"] == exact["updates"] == exact["attempts"]-exact["overflow_skips"]
    assert fit["overflow_skips"] == exact["overflow_skips"] and len(exact["epochs"]) == 18
    assert fit["checkpoint"] == exact["checkpoint"]
    rows = []
    for epoch, info in sorted(exact["epochs"].items(), key=lambda x: int(x[0])):
        label = full_label_exposures({"epochs": {epoch: info}})
        h = history[int(epoch)-1]
        rows.append({"arm": arm, "epoch": int(epoch), "archived": info["archived"],
                     "variant_0": info["variant_0"], "variant_1": info["variant_1"], **label, **h})
    difference = {k: fit["column_exposures"][k]-v for k, v in labels.items()}
    assert sum(difference.values()) == 0
    write_csv(out/f"v4_training_{arm}_per_epoch.csv", rows)
    return {"arm": arm, "poses": exact["all"], "optimizer_attempts": exact["attempts"],
            "effective_optimizer_updates": exact["updates"], "amp_overflow_skips": exact["overflow_skips"],
            "split_anatomy_counts": {k: len(v) for k, v in fit["split"].items() if isinstance(v, list)},
            "job": fit["job"], **{f"exact_{k}": v for k, v in labels.items()},
            **{f"reported_minus_exact_{k}": v for k, v in difference.items()}}


def run(args):
    out = args.output
    v4 = args.v4/"artifacts/model-a-v4"
    vendor = args.v4/"experiments/multi_anatomy/stage1_model_a_v4/vendor/cavalcanti_v3.py"
    legacy, manifest_owner, _, _ = evaluation_module(vendor, args.external)
    if hasattr(legacy, "manifest") or not callable(getattr(manifest_owner, "manifest", None)):
        raise ValueError("The historical regression contract must distinguish wrapper and evaluator")
    direct_roster = manifest_owner.manifest()
    _, roster = opened(args)
    assert {r["scan_id"] for r in roster} <= set(direct_roster)
    selected = sealed(v4/"selection.json")
    cohorts = sealed(v4/"cohort.json")
    fit = sealed(v4/"fit_pass.json")
    hold = sealed(v4/"held_pass.json")
    result = sealed(v4/"results/comparison.json")
    receipt_base = v4/"cavalcanti_exploratory"
    scans, checkpoint_hashes = {}, {}
    for shard_index in range(2):
        shard = sealed(receipt_base/f"shard-{shard_index}.json")
        check(v4/"selection.json", shard["selection_sha256"])
        if checkpoint_hashes:
            assert checkpoint_hashes == shard["checkpoint_hashes"]
        checkpoint_hashes = shard["checkpoint_hashes"]
        scans.update({row["scan"]: row for row in shard["scans"]})
    assert set(scans) == {r["scan_id"] for r in roster}
    provenance = {}
    exposures = []
    estimates = {}
    for arm in ARMS:
        path, digest_pt = checkpoint(args.root, args.prior, v4, arm)
        assert checkpoint_hashes[arm] == digest_pt
        fit_card = sealed(path.parent/"seal.json")
        provenance[arm] = {"checkpoint_sha256": digest_pt, "checkpoint_file": str(path),
                           "fit_seal_sha256": digest(path.parent/"seal.json"), "fit_job": fit_card["job"],
                           "threshold": fit_card["threshold"], "fit_plan_sha256": fit_card["plan"]}
        if arm in ("A", "B", "C", "D", "FULL"):
            exposures.append(expose(path.parents[3], out, arm))
        estimates[arm] = {}
        cases = []
        for scan, rec in scans.items():
            rel = f"{arm}/visualizations/{scan}/scan.json"
            path = receipt_base/rel
            check(path, rec["files"][rel])
            case = json.loads(path.read_text())
            assert case["annotated_frames"] == rec["annotated_frames"]
            cases.append(case)
        for group in ("robotic_primary", "handheld", "robotic_alternative_no_annotated_perpendicular",
                      "robotic_secondary"):
            chosen = [r for r in cases if r["selection"] == group]
            by_subject = f1_by_subject(chosen)
            group_meta = {"group": group, "scans": len(chosen),
                          "positive_frames": sum(x["positive_frames"] for x in chosen)}
            if by_subject:
                macro = float(np.mean(list(by_subject.values())))
                assert abs(result["cavalcanti_exploratory"][arm][f"E1/{group}"]["f1_1mm"]["score"]["mean"]-macro) < 1e-12
                estimates[arm][group] = (group_meta, by_subject)
        sim_folder = v4/"evaluation"/("all" if arm in ("FULL", "V3_CONTROL") else "independent")/arm
        sim_prov = sealed(sim_folder/"summary.json")
        check(sim_folder/"per_anatomy.csv", sim_prov["score_file_sha256"])
        with (sim_folder/"per_anatomy.csv").open() as handle:
            clean = {row["anatomy"]: float(row["f1_1mm"]) for row in csv.DictReader(handle)
                     if row["scope"] == "independent" and row["profile"] == "CLEAN"}
        assert len(clean) == 8 and abs(np.mean(list(clean.values()))-
                                      result["simulation"][arm]["independent"]["CLEAN"]["score"]["mean"]) < 1e-12
        estimates[arm]["clean_independent"] = ({"group": "clean_independent"}, clean)

    field = "experiments/multi_anatomy/stage1_model_a_v4/results.py"
    published = subprocess.check_output(["git", "-C", str(args.v4), "show",
        "55db57845ff916d18aafaca0ae8df5246f287401:"+field])
    repaired = (args.v4/field).read_bytes()
    bad = b"evaluator, _, _, score = evaluation_module(previous_code, external)"
    good = b"_, evaluator, _, score = evaluation_module(previous_code, external)"
    if published.replace(bad, good) != repaired:
        raise ValueError("Live V4 differences exceed the reviewed one-line repair")
    write_json(out/"v4_provenance.json", {
        "git_v4": "55db57845ff916d18aafaca0ae8df5246f287401",
        "published_aggregation_sha256": sha256(published).hexdigest(),
        "repaired_aggregation_sha256": sha256(repaired).hexdigest(),
        "real_inference_sha256": digest(args.v4/field.replace("results.py", "real.py")),
        "training_source_sha256": digest(args.v4/field.replace("results.py", "train.py")),
        "v3_inherited_training_sha256": digest(args.v4/"workflows/multi_anatomy/stage1_model_a_v3.py"),
        "selection_sha256": digest(v4/"selection.json"), "selection": selected,
        "cohort_sha256": digest(v4/"cohort.json"),
        "cohort_sizes": {k: len(v) for k, v in cohorts.items() if isinstance(v, list)},
        "fitting_integrity_sha256": digest(v4/"fit_pass.json"), "fitting_poses": fit["frame_count"],
        "held_integrity_sha256": digest(v4/"held_pass.json"), "held_poses": hold["frame_count"],
        "results_sha256": digest(v4/"results/comparison.json"), "checkpoint_provenance": provenance,
        "original_aggregator_job": 55999756, "report_recovery_job": 56129360,
    })
    write_csv(out/"v4_exposure_exact.csv", exposures)
    rows = []
    for arm, groups in estimates.items():
        for group, (meta, data) in groups.items():
            reference = estimates["HISTORICAL"][group][1]
            assert set(data) == set(reference)
            values = [data[sid] for sid in sorted(data)]
            base = [reference[sid] for sid in sorted(data)]
            rows.append({"arm": arm, **meta, **interval(values),
                         **{f"vs_a2_{name}": value for name, value in interval(values, base).items()}})
    write_csv(out/"v4_frozen_reproduced.csv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("output", "root", "v4", "prior", "external", "data"):
        parser.add_argument("--"+key, type=Path, required=True)
    run(parser.parse_args())
