"""Reproduce V9 baselines and freeze the anatomical center decoder."""

from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path

import numpy as np

from run_stage1_confirmation import file_sha256, read_json
from .stage1_landmark_v6_data import check, sealed
from .stage1_landmark_v81_data import emit, receipt
from .stage1_landmark_v8_evaluation import PARTS
from .stage1_landmark_v9_data import FIT, CALIBRATION, VALIDATION, RETROSPECTIVE, load_scene
from .stage1_landmark_v9_evaluate import score_prediction
from .stage1_landmark_v9_features import PROTOCOL as V9_PROTOCOL
from .stage1_landmark_v9_model import decode as complete_link
from .stage1_landmark_v91_decoder import decode

PROTOCOL = Path("experiments/multi_anatomy/stage1_model_b_v9_1/protocol.json")
DEVELOPMENT = {"fitting": FIT, "calibration": CALIBRATION}
COHORTS = {**DEVELOPMENT, "validation": VALIDATION, "retrospective": RETROSPECTIVE}
ARMS = ("D1-XYZ", "D1-M1", "D2")
EXPECTED = {"fitting": (118, 135, 129), "calibration": (13, 13, 14)}


def verified_sources(release, old):
    manifest = sealed(release / "actor_manifest.json")
    active = set(sum(COHORTS.values(), ()))
    if set(manifest["sessions"]) != active:
        raise ValueError("The release does not match the authorized V9.1 sessions")
    freeze = sealed(old / "freeze.json")
    selection = sealed(old / "selection.json")
    check(old / "selection.json", freeze["selection_sha256"])
    check(release / "dataset.json", freeze["dataset_sha256"])
    check(V9_PROTOCOL, selection["protocol_sha256"])
    m1 = selection["arms"]["M1"]
    check(Path(m1["path"]), m1["sha256"])
    return manifest, freeze, selection


def load_inputs(release, old, manifest, freeze, sid):
    scene = load_scene(release, sid)
    out = {"xyz_mm": scene["xyz"], "vertex_index": scene["vertex_index"],
           "probability": scene["probability"], "semantic": scene["semantic"]}
    baseline = {}
    for arm in ("M1", "XYZ"):
        p = old / "predictions" / arm / f"{sid}.npz"
        check(p, freeze["predictions"][arm][sid])
        with np.load(p, allow_pickle=False) as data:
            for field, values in out.items():
                np.testing.assert_array_equal(data[field], values)
            baseline[arm] = (data["membership"], data["embedding"])
    source = Path(manifest["sessions"][sid]["frozen_clusters"])
    with np.load(source, allow_pickle=False) as z:
        baseline["C1"] = (z["C1__membership"], z["C1__side"])
    return out, baseline


def score(data, output, reference, side=None):
    return score_prediction(output, data["semantic"], reference["truth"], reference["references"], side=side)["groups"]


def replay(release, old, out):
    manifest, freeze, selection = verified_sources(release, old)
    original = read_json(V9_PROTOCOL)
    scores = defaultdict(dict)
    for cohort, cases in DEVELOPMENT.items():
        for sid in cases:
            data, baseline = load_inputs(release, old, manifest, freeze, sid)
            reference = load_scene(release, sid, targets=True)
            for arm, (membership, auxiliary) in baseline.items():
                if arm != "C1":
                    factor = selection["arms"][arm]["distance"]
                    recomputed = complete_link(auxiliary, data["probability"], original, [factor])[factor]
                    np.testing.assert_array_equal(recomputed, membership)
                scores[cohort].setdefault(sid, {})[arm] = score(
                    data, membership, reference, side=auxiliary if arm == "C1" else None)
        result = [sum(r[a][p]["matched_50"] for p in PARTS for r in scores[cohort].values())
                  for a in ("C1", "M1", "XYZ")]
        if tuple(result) != EXPECTED[cohort]:
            raise ValueError(f"D0 did not reproduce {cohort}: {result}")
        print("D0", cohort, result, flush=True)
    receipt(out / "d0_reproduction.json", {"scores": dict(scores),
            "dataset_sha256": freeze["dataset_sha256"], "v9_freeze_sha256": file_sha256(old / "freeze.json")})


def summarize(items):
    result = {}
    for p in PARTS:
        rows = [r[p] for r in items]
        keys = ("reference", "matched_50", "matched_75", "fragmented", "merged", "duplicate_pure_predictions",
                "reference_points", "best_cluster_points", "unsupported", "unassigned_measured", "predicted")
        result[p] = {k: sum(row[k] for row in rows) for k in keys}
    return result


def balanced_score(result, cfg, measured):
    terms = cfg["selection_terms"]
    values = []
    for p in PARTS:
        row = result[p]
        n = row["reference"]
        values.append(
            (terms["strict"] * row["matched_50"] + terms["at_75"] * row["matched_75"]
             + terms["fragmented"] * row["fragmented"] + terms["merged"] * row["merged"]
             + terms["duplicate"] * row["duplicate_pure_predictions"]) / n
            + terms["largest_coverage"] * row["best_cluster_points"] / row["reference_points"]
            + terms["unassigned"] * row["unassigned_measured"] / measured
        )
    return float(np.mean(values))


def metric_order(rows, baseline, cfg, measured, factor):
    cal, fit = (rows[c] for c in ("calibration", "fitting"))
    old_sp = baseline["SP"]
    new_sp = cal["SP"]
    coverage = lambda row: row["best_cluster_points"] / row["reference_points"]
    burden = lambda row: row["fragmented"] + row["duplicate_pure_predictions"]
    guard = (coverage(new_sp) + cfg["sp_worsening_coverage_points"] >= coverage(old_sp)
             and burden(new_sp) <= burden(old_sp) + cfg["sp_worsening_fragment_duplicate_count"])
    a = balanced_score(cal, cfg, measured["calibration"])
    b = balanced_score(fit, cfg, measured["fitting"])
    w = cfg["selection_calibration_weight"]
    return [int(guard), w * a + (1 - w) * b, a, -abs(factor - 1)]


def run_decode(arm, data, baseline, cfg, factor, votes=None):
    return decode(data["xyz_mm"], data["probability"], cfg, factor,
                  embedding=baseline["M1"][1] if arm == "D1-M1" else None, votes=votes)


def search(release, old, out, arms):
    cfg = read_json(PROTOCOL)
    manifest, freeze, _ = verified_sources(release, old)
    reproduction = sealed(out / "d0_reproduction.json")
    check(old / "freeze.json", reproduction["v9_freeze_sha256"])
    check(release / "dataset.json", reproduction["dataset_sha256"])
    model = None
    if "D2" in arms:
        from .stage1_landmark_v91_votes import load_vote_head
        path = out / "center_votes/checkpoint.pt"
        model = load_vote_head(path)
    measured = {}
    staged = defaultdict(dict)
    for cohort, cases in DEVELOPMENT.items():
        measured[cohort] = 0
        for sid in cases:
            data, baseline = load_inputs(release, old, manifest, freeze, sid)
            ref = load_scene(release, sid, targets=True)
            np.testing.assert_array_equal(ref["xyz"], data["xyz_mm"])
            measured[cohort] += len(data["xyz_mm"])
            votes = None
            if model is not None:
                from .stage1_landmark_v91_votes import predict_votes
                votes = predict_votes(model, old, sid)
            for arm in arms:
                for f in cfg["bandwidth_factors"]:
                    result = run_decode(arm, data, baseline, cfg, f, votes if arm == "D2" else None)
                    evaluated = score(data, result["membership"], ref)
                    staged[arm].setdefault(f, {}).setdefault(cohort, {})[sid] = evaluated
            print("development", sid, arms, flush=True)
    base_cal = summarize([r["C1"] for r in reproduction["scores"]["calibration"].values()])
    variants = {}
    for arm, by_factor in staged.items():
        variants[arm] = []
        for f, details in by_factor.items():
            total = {cohort: summarize(list(cases.values())) for cohort, cases in details.items()}
            variants[arm].append({"factor": f, "rank": metric_order(total, base_cal, cfg, measured, f),
                                  "cohorts": total, "sessions": details})
    selected = {arm: max(rows, key=lambda r: r["rank"]) for arm, rows in variants.items()}
    receipt(out / ("d2_development.json" if model is not None else "d1_development.json"), {
        "variants": variants, "selected": selected, "baseline_calibration_C1": base_cal,
        "protocol_sha256": file_sha256(PROTOCOL), "selection_cohorts": list(DEVELOPMENT)})
    for arm, v in selected.items():
        print("selected development", arm, v["factor"], v["rank"],
              {c: [r["matched_50"] for r in rows.values()] for c, rows in v["cohorts"].items()}, flush=True)


def decide_d2(release, old, out):
    _, source, _ = verified_sources(release, old)
    cfg = read_json(PROTOCOL)
    d1 = sealed(out / "d1_development.json")
    check(PROTOCOL, d1["protocol_sha256"])
    audit = sealed(out / "phase_a.json")
    if (audit["dataset_sha256"] != source["dataset_sha256"]
            or audit["v9_freeze_sha256"] != file_sha256(old / "freeze.json")):
        raise ValueError("Phase A and D1 must use the same source release")
    counts = {}
    for i, part in enumerate(PARTS):
        rows = [[r for r in audit["stability"][sid] if r["part"] == i and r["evaluation_eligible"]]
                for sid in FIT]
        eligible = sum(map(len, rows))
        stable = sum(r["eligible_for_offsets"] for scene in rows for r in scene)
        anatomies = sum(any(r["eligible_for_offsets"] for r in scene) for scene in rows)
        passed = (stable >= cfg["d2_minimum_stable_fraction_each_part"] * eligible
                  and anatomies >= cfg["d2_minimum_anatomies_each_part"])
        counts[part] = {"eligible": eligible, "stable": stable, "anatomies": anatomies, "pass": passed}
    qualifying = any(
        arm["rank"][0] and all(row["matched_50"] >= cfg["strict_target_by_class"] * row["reference"]
                               for cohort in arm["cohorts"].values() for row in cohort.values())
        for arm in d1["selected"].values()
    )
    decision = {"execute": not qualifying and all(row["pass"] for row in counts.values()),
                "d1_meets_readiness": qualifying, "stable_centers": counts,
                "phase_a_sha256": file_sha256(out / "phase_a.json"),
                "d1_sha256": file_sha256(out / "d1_development.json"),
                "protocol_sha256": file_sha256(PROTOCOL)}
    receipt(out / "d2_decision.json", decision)
    print("D2 decision", decision, flush=True)


def choose(release, old, out):
    _, source, _ = verified_sources(release, old)
    d1 = sealed(out / "d1_development.json")
    check(PROTOCOL, d1["protocol_sha256"])
    decision = sealed(out / "d2_decision.json")
    check(PROTOCOL, decision["protocol_sha256"])
    check(out / "phase_a.json", decision["phase_a_sha256"])
    check(out / "d1_development.json", decision["d1_sha256"])
    options = d1["selected"]
    if decision["execute"]:
        d2 = sealed(out / "d2_development.json")
        check(PROTOCOL, d2["protocol_sha256"])
        options.update(d2["selected"])
    settings = {arm: {"factor": obj["factor"], "rank": obj["rank"]} for arm, obj in options.items()}
    if decision["execute"]:
        checkpoint = out / "center_votes/checkpoint.pt"
        settings["D2"]["checkpoint_sha256"] = file_sha256(checkpoint)
    selected = max(settings, key=lambda arm: settings[arm]["rank"])
    receipt(out / "selection.json", {"selected": selected, "arms": settings,
            "protocol_sha256": file_sha256(PROTOCOL), "dataset_sha256": source["dataset_sha256"],
            "v9_freeze_sha256": file_sha256(old / "freeze.json"),
            "d2_decision_sha256": file_sha256(out / "d2_decision.json"), "development_only": True})
    print("Frozen", selected, settings, flush=True)


def predict(release, old, out):
    cfg = read_json(PROTOCOL)
    manifest, old_freeze, _ = verified_sources(release, old)
    selection = sealed(out / "selection.json")
    check(PROTOCOL, selection["protocol_sha256"])
    check(release / "dataset.json", selection["dataset_sha256"])
    check(old / "freeze.json", selection["v9_freeze_sha256"])
    model = None
    if "D2" in selection["arms"]:
        from .stage1_landmark_v91_votes import load_vote_head
        path = out / "center_votes/checkpoint.pt"
        check(path, selection["arms"]["D2"]["checkpoint_sha256"])
        model = load_vote_head(path)
    stamps = {arm: {} for arm in selection["arms"]}
    for sid in sum(COHORTS.values(), ()):
        data, baseline = load_inputs(release, old, manifest, old_freeze, sid)
        votes = None
        if model is not None:
            from .stage1_landmark_v91_votes import predict_votes
            votes = predict_votes(model, old, sid)
        for arm, option in selection["arms"].items():
            result = run_decode(arm, data, baseline, cfg, option["factor"], votes if arm == "D2" else None)
            representation = baseline["M1"][1] if arm == "D1-M1" else result.get("votes_xyz_mm", data["xyz_mm"])
            p = out / "predictions" / arm / f"{sid}.npz"
            stamps[arm][sid] = emit(p, **data, **result, embedding=representation)
        print("actor-only", sid, len(data["xyz_mm"]), flush=True)
    receipt(out / "freeze.json", {"selected": selection["selected"], "dataset_sha256": selection["dataset_sha256"],
            "v9_freeze_sha256": selection["v9_freeze_sha256"], "selection_sha256": file_sha256(out / "selection.json"),
            "predictions": stamps})


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=("replay", "d1", "decide-d2", "d2", "freeze", "predict"))
    for name in ("release", "v9_run", "out"):
        p.add_argument(name, type=Path)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    inputs = (args.release, args.v9_run, args.out)
    if args.phase == "replay":
        replay(*inputs)
    elif args.phase == "d1":
        search(*inputs, ARMS[:2])
    elif args.phase == "decide-d2":
        decide_d2(*inputs)
    elif args.phase == "d2":
        if not sealed(args.out / "d2_decision.json")["execute"]:
            raise ValueError("D2 training did not pass the development evidence gate")
        search(*inputs, ("D2",))
    elif args.phase == "freeze":
        choose(*inputs)
    else:
        predict(*inputs)
