"""Replay and freeze a bounded V9.3 foreground-filtering comparison."""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from run_stage1_confirmation import file_sha256, read_json
from .stage1_landmark_v6_data import check, sealed
from .stage1_landmark_v81_data import emit, receipt
from .stage1_landmark_v9_data import FIT, CALIBRATION, VALIDATION, RETROSPECTIVE, load_scene
from .stage1_landmark_v92_evaluate import (
    EXPECTED_BASELINE, frozen_scene, load_foreground_reference, make_prediction, npz,
    oracle_probability, resources,
)
from .stage1_landmark_v93 import gate, guard_candidate

PROTOCOL = Path("experiments/multi_anatomy/stage1_model_b_v9_3/protocol.json")
DEV = FIT + CALIBRATION
HELD = VALIDATION + RETROSPECTIVE


def verify_sources(release, v9, v91, v92):
    old, v9_freeze, decoder, factor = resources(release, v9, v91)
    version = sealed(v92 / "freeze.json")
    semantic = sealed(v92 / "semantic_freeze.json")
    previous = sealed(v92 / "selection.json")
    for path, digest in ((release / "dataset.json", version["dataset_sha256"]),
                         (v92 / "selection.json", version["selection_sha256"]),
                         (v92 / "selection.json", semantic["selection_sha256"]),
                         (v92 / "semantic_freeze.json", version["semantic_freeze_sha256"]),
                         (v92 / "development_reference_manifest.json",
                          previous["development_reference_manifest_sha256"]),
                         (v91 / "freeze.json", previous["v91_freeze_sha256"]),
                         (v9 / "freeze.json", previous["v9_freeze_sha256"]),
                         (Path(previous["checkpoint"]["path"]), previous["semantic_checkpoint_sha256"])):
        check(path, digest)
    return old, v9_freeze, decoder, factor, version, semantic


def actor_inputs(release, v9, v91, v92, sid, verified):
    old, prior, _, _, frozen92, semantic92 = verified
    scene = load_scene(release, sid)
    original, base = frozen_scene(v9, v91, old, prior, sid, scene)
    path = v92 / "semantic/S2" / f"{sid}.npz"
    check(path, semantic92["predictions"]["S2"][sid])
    s2_semantic = npz(path)
    prev = v92 / "predictions/S2" / f"{sid}.npz"
    check(prev, frozen92["predictions"]["S2"][sid])
    s2 = npz(prev)
    for key in ("xyz_mm", "vertex_index"):
        np.testing.assert_array_equal(s2[key], original[key])
        np.testing.assert_array_equal(s2_semantic[key], original[key])
    for key in ("probability", "semantic"):
        np.testing.assert_array_equal(s2[key], s2_semantic[key])
    np.testing.assert_array_equal(original["embedding"], s2["embedding"])
    return scene, original, base, s2, s2_semantic["probability"][:, 4]


def baseline(base, original, s2_score, decoder, factor):
    result = make_prediction(base, original, decoder, factor, assert_replay=True)
    display = base["semantic"].astype(np.int8, copy=True)
    display[(display < 3) & ~result["decoder_eligible"]] = -1
    return {**result, "original_semantic": base["semantic"], "display_semantic": display,
            "other_score_s2": s2_score}


def filtered(base, original, score, threshold, decoder, factor, report_other=False):
    change = gate(original["probability"], base["semantic"], score, threshold,
                  decoder["semantic_min_probability"], report_other=report_other)
    expected = change.pop("removed")
    actor = make_prediction({**base, **change}, original, decoder, factor)
    np.testing.assert_array_equal(actor["removed"], expected)
    if np.any(actor["part_changed"]):
        raise ValueError("Conservative filtering must preserve every retained anatomical class")
    np.testing.assert_array_equal(actor["decoder_probability"][~expected], original["probability"][~expected])
    return {**actor, "original_semantic": base["semantic"]}


def development(release, v9, v91, v92, out, stage):
    from .stage1_landmark_v93_evaluate import challenge_pairs, score_case, summarize

    cfg = read_json(PROTOCOL)
    verified = verify_sources(release, v9, v91, v92)
    _, _, decoder, factor, v92_seal, _ = verified
    source_manifest = v92 / "development_reference_manifest.json"
    reference_manifest = sealed(source_manifest)
    binary = None
    if stage == "g2":
        first = sealed(out / "g1_development.json")
        check(PROTOCOL, first["protocol_sha256"])
        if not first["run_g2"]:
            raise ValueError("The G1 comparison met development criteria")
        binary = out / "binary_checkpoint.npz"
        training = sealed(out / "binary_training.json")
        check(binary, training["checkpoint_sha256"])
        check(out / "g1_development.json", training["g1_development_sha256"])
        # The trained heads are validated by the actor-only loader for every score call.
        from .stage1_landmark_v93_binary import predict_scores
    if binary:
        policies = {f"G2-{int(cost)}-{t:.2f}": {"cost": cost, "threshold": t}
                    for cost in cfg["binary_costs"] for t in cfg["other_thresholds"]}
    else:
        policies = {f"G1-{t:.2f}": {"threshold": t} for t in cfg["other_thresholds"]}
    sessions = {}
    for sid in DEV:
        scene, original, base, _, q = actor_inputs(release, v9, v91, v92, sid, verified)
        truth = load_scene(release, sid, targets=True)
        ref = load_foreground_reference(v92, reference_manifest, sid, truth)
        truth["challenge_pairs"] = challenge_pairs(truth["xyz"], truth["references"])
        g0 = baseline(base, original, q, decoder, factor)
        outputs = {"G0": g0}
        q_by_cost = predict_scores(binary, v9, sid) if binary else None
        for name, p in policies.items():
            score = q_by_cost[p["cost"]] if binary else q
            outputs[name] = filtered(base, original, score, p["threshold"], decoder, factor)
        case = {"role": scene["role"], "anatomy": scene["anatomy"], "scores": {}, "semantic": {}, "retention": {}}
        for arm, actor in outputs.items():
            for key, value in score_case(truth, ref, actor, g0).items():
                case[key][arm] = value
        sessions[sid] = case
        print("development", stage, sid, flush=True)
    total = summarize(sessions, ("G0", *policies))
    for name, policy in policies.items():
        policy.update(guard_candidate(total, name, cfg))
    selected = max(policies, key=lambda name: policies[name]["rank"])
    report = {"policies": policies, "diagnostic_pick": selected, "qualifying": [k for k,p in policies.items() if p["pass"]],
              "protocol_sha256": file_sha256(PROTOCOL), "dataset_sha256": v92_seal["dataset_sha256"],
              "v92_freeze_sha256": file_sha256(v92 / "freeze.json"),
              "development_reference_manifest_sha256": file_sha256(source_manifest), **total}
    if not binary:
        report["run_g2"] = not report["qualifying"]
    if binary:
        report["binary_checkpoint_sha256"] = file_sha256(binary)
    receipt(out / f"{stage}_development.json", report)
    print("selected trial", selected, policies[selected], flush=True)


def display_policy(report, name, cfg):
    rows = [report["retention"][c][name]["overall"] for c in cfg["selection_cohorts"]]
    # This output label never changes whether a veto enters the decoder.
    return all(row["qualified_other_removed"] >= cfg["minimum_display_other_precision"]
               * row["qualified_vetoes"]
               and row["qualified_vetoes"] >= cfg["minimum_qualified_rejections_for_other_display"]
               for row in rows)


def freeze(release, v9, v91, v92, out):
    verified = verify_sources(release, v9, v91, v92)
    cfg = read_json(PROTOCOL)
    stages = ["g1"]
    g1 = sealed(out / "g1_development.json")
    if g1["run_g2"]:
        stages.append("g2")
    policies, stamps = {}, {}
    for stage in stages:
        path = out / f"{stage}_development.json"
        report = sealed(path)
        check(PROTOCOL, report["protocol_sha256"])
        check(release / "dataset.json", report["dataset_sha256"])
        check(v92 / "freeze.json", report["v92_freeze_sha256"])
        check(v92 / "development_reference_manifest.json", report["development_reference_manifest_sha256"])
        name = report["diagnostic_pick"]
        policy = report["policies"][name]
        arm = stage.upper()
        policies[arm] = {"candidate": name, **policy, "report_other": display_policy(report, name, cfg)}
        stamps[stage] = file_sha256(path)
        if stage == "g2":
            check(out / "binary_checkpoint.npz", report["binary_checkpoint_sha256"])
            policies[arm]["checkpoint_sha256"] = report["binary_checkpoint_sha256"]
    passed = [arm for arm,p in policies.items() if p["pass"]]
    selected = max(passed, key=lambda arm: policies[arm]["rank"]) if passed else "G0"
    receipt(out / "selection.json", {"selected": selected, "policies": policies, "g2_executed": "g2" in stages,
            "source_development_sha256": stamps, "protocol_sha256": file_sha256(PROTOCOL),
            "dataset_sha256": verified[-2]["dataset_sha256"], "v9_freeze_sha256": file_sha256(v9 / "freeze.json"),
            "v91_freeze_sha256": file_sha256(v91 / "freeze.json"), "v92_freeze_sha256": file_sha256(v92 / "freeze.json"),
            "development_reference_manifest_sha256": file_sha256(v92 / "development_reference_manifest.json")})
    print("frozen V9.3 selection", selected, {k:p["candidate"] for k,p in policies.items()}, flush=True)


def final(release, v9, v91, v92, out):
    from .stage1_landmark_v93_evaluate import challenge_pairs, score_case, summarize

    verified = verify_sources(release, v9, v91, v92)
    _, _, decoder, factor, v92_seal, _ = verified
    selection = sealed(out / "selection.json")
    for path, key in ((PROTOCOL, "protocol_sha256"), (release / "dataset.json", "dataset_sha256"),
                      (v9 / "freeze.json", "v9_freeze_sha256"), (v91 / "freeze.json", "v91_freeze_sha256"),
                      (v92 / "freeze.json", "v92_freeze_sha256"),
                      (v92 / "development_reference_manifest.json", "development_reference_manifest_sha256")):
        check(path, selection[key])
    binary = None
    if "G2" in selection["policies"]:
        binary = out / "binary_checkpoint.npz"
        check(binary, selection["policies"]["G2"]["checkpoint_sha256"])
        from .stage1_landmark_v93_binary import predict_scores
    measured_arms = ("G0", "S2", *selection["policies"])
    stamps = {arm: {} for arm in measured_arms}
    for sid in DEV + HELD:
        scene, original, base, s2, q = actor_inputs(release, v9, v91, v92, sid, verified)
        g0 = baseline(base, original, q, decoder, factor)
        maps = {"G0": g0, "S2": {**s2, "original_semantic": base["semantic"],
                                  "display_semantic": s2["semantic"], "other_score_s2": q}}
        q_binary = predict_scores(binary, v9, sid)[selection["policies"]["G2"]["cost"]] if binary else None
        for arm, policy in selection["policies"].items():
            values = q_binary if arm == "G2" else q
            result = filtered(base, original, values, policy["threshold"], decoder, factor, policy["report_other"])
            maps[arm] = {**result, "other_score_s2": q}
        for arm, arr in maps.items():
            if q_binary is not None:
                arr["other_score_binary"] = q_binary
            stamps[arm][sid] = emit(out / "predictions" / arm / f"{sid}.npz", **arr)
        print("actor-only", sid, len(scene["xyz"]), flush=True)
    receipt(out / "freeze.json", {"predictions": stamps, "selected": selection["selected"],
            "dataset_sha256": selection["dataset_sha256"], "selection_sha256": file_sha256(out / "selection.json")})
    for arm, entries in stamps.items():
        for sid, digest in entries.items():
            check(out / "predictions" / arm / f"{sid}.npz", digest)

    refs = {phase: sealed(v92 / f"{phase}_reference_manifest.json") for phase in ("development", "held")}
    if any(q["dataset_sha256"] != selection["dataset_sha256"] for q in refs.values()):
        raise ValueError("Reference release changed")
    check(v92 / "selection.json", refs["held"]["selection_sha256"])
    if refs["held"]["policy"] != refs["development"]["policy"]:
        raise ValueError("Held reference qualification differs from development")
    cases = {}
    for sid in DEV + HELD:
        scene = load_scene(release, sid, targets=True)
        ref = load_foreground_reference(v92, refs["development" if sid in DEV else "held"], sid, scene)
        actors = {a: npz(out / "predictions" / a / f"{sid}.npz") for a in measured_arms}
        g0 = actors["G0"]
        original = npz(v91 / "predictions/D1-M1" / f"{sid}.npz")
        labels = np.where(ref["expanded_target"] == 4, 4, g0["semantic"])
        oracle_actor = {**g0, "semantic": labels, "display_semantic": labels,
                        "decoder_probability": oracle_probability(g0["decoder_probability"], ref["expanded_target"])}
        oracle = make_prediction(oracle_actor, original, decoder, factor)
        scene["challenge_pairs"] = challenge_pairs(scene["xyz"], scene["references"])
        case = {"role": scene["role"], "anatomy": scene["anatomy"], "scores": {}, "semantic": {}, "retention": {}}
        for arm, actor in {**actors, "Oracle": oracle}.items():
            for key, value in score_case(scene, ref, actor, g0).items():
                case[key][arm] = value
        cases[sid] = case
        print("evaluation", sid, flush=True)
    total = summarize(cases, (*measured_arms,"Oracle"))
    archived_oracle = sealed(v92 / "oracle_foreground.json")
    for cohort in ("fitting", "calibration"):
        if total["cohorts"][cohort]["Oracle"] != archived_oracle["cohorts"][cohort]["oracle"]:
            raise ValueError(f"Archived evaluator-only intervention did not reproduce on {cohort}")
    for cohort, arms in total["cohorts"].items():
        matches = sum(q["matched_50"] for q in arms["G0"].values())
        if matches != EXPECTED_BASELINE[cohort]:
            raise ValueError(f"G0 did not reproduce {cohort}")
    receipt(out / "evaluation.json", {"selected": selection["selected"], "sessions": cases, **total,
            "dataset_sha256": selection["dataset_sha256"], "actor_freeze_sha256": file_sha256(out / "freeze.json"),
            "oracle_is_evaluator_only": True})

def plots(out):
    from .stage1_landmark_v93_evaluate import write_binary_plot, write_tradeoff_plot

    selection = sealed(out / "selection.json")
    for stage, digest in selection["source_development_sha256"].items():
        path = out / f"{stage}_development.json"
        check(path, digest)
        data = sealed(path)
        thresholds = {"G0": None, **{name: row["threshold"] for name, row in data["policies"].items()}}
        highlight = selection["policies"][stage.upper()]["candidate"]
        write_tradeoff_plot(data, thresholds, highlight, out / f"{stage}_threshold_tradeoff.png")
    if selection["g2_executed"]:
        training = sealed(out / "binary_training.json")
        write_binary_plot(training, out / "binary_training_curves.png")



if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=("g1", "g2", "freeze", "final", "plots"))
    for name in ("release","v9","v91","v92","out"):
        p.add_argument(name, type=Path)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    inputs = (a.release,a.v9,a.v91,a.v92,a.out)
    if a.phase in ("g1","g2"):
        development(*inputs,a.phase)
    elif a.phase == "freeze":
        freeze(*inputs)
    elif a.phase == "final":
        final(*inputs)
    else:
        plots(a.out)
