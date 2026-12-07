"""Seal calibration selection and evaluate D16 final G0 memberships."""

from argparse import ArgumentParser
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from run_stage1_confirmation import file_sha256, read_json
from .stage1_landmark_v6_data import check, sealed
from .stage1_landmark_v81_data import emit, receipt
from .stage1_landmark_v8_audit import PROTOCOL as V8
from .stage1_landmark_v8_evaluation import PARTS
from .stage1_landmark_v9_evaluate import challenge_pairs
from .stage1_landmark_v91_audit import center_diagnostics, held_reference_queries
from .stage1_landmark_v92_evaluate import npz
from .stage1_landmark_v10_evaluate import changes, evaluate as score_instances
from .stage1_landmark_v101_benchmark import target_scene
from .stage1_landmark_v101_metrics import cohort_metrics
from .stage1_landmark_v11_data import PROTOCOL as V11, V9, V91, actor, other_reference, sources, study, targets
from .stage1_landmark_v11_evaluate import assess_gate, failure_details, semantic_score
from .stage1_landmark_v11_model import JointAnatomicalModel, centered, geometry, initialized
from .stage1_landmark_v11_run import decoded, density_receipt, frozen_actor
from .stage1_landmark_v111_source import PROTOCOL
from .stage1_landmark_v111_train import ARMS, path_for
from .stage1_landmark_v7_study import reference


D12 = ("B2-D12", "J1-D12")
KNOWN = ("training", "calibration", "historical")
BOOTSTRAP = {"bootstrap_draws": 10000, "bootstrap_seed": 111061}


def model_plan(out, previous, split, plan):
    check(PROTOCOL, split["v111_protocol_sha256"])
    check(V91, split["decoder_sha256"])
    check(V11, split["protocol_sha256"])
    check(out / "split.json", sealed(out / "training_inputs.json")["split_sha256"])
    primary = plan["primary_seed"]
    records = {}
    for seed in [primary, *plan["calibration_only_seeds"]]:
        for mode in ("B2", "J1"):
            path = path_for(out, seed) / mode / "training.json"
            card = sealed(path)
            check(out / "split.json", card["split_sha256"])
            check(out / "training_inputs.json", card["input_sha256"])
            check(Path(card["checkpoint"]), card["checkpoint_sha256"])
            if (card["training"] != split["training"] or card["seed"] != seed
                    or card["updates"] != {"R2": 576, "M1": 576}
                    or card["parameters"] != {"R2": 65744, "M1": 8904}):
                raise ValueError("D16 checkpoint does not reflect the fixed matched budgets")
            name = f"{mode}-D16" if seed == primary else f"{mode}-D16-seed-{seed}"
            records[name] = {"checkpoint": card["checkpoint"], "sha256": card["checkpoint_sha256"],
                             "training_receipt_sha256": file_sha256(path), "seed": seed}
    earlier = sealed(previous / "checkpoint_freeze.json")
    for mode in ("B2", "J1"):
        row = earlier["trained"][mode]
        check(Path(row["checkpoint"]), row["checkpoint_sha256"])
        records[f"{mode}-D12"] = {"checkpoint": row["checkpoint"], "sha256": row["checkpoint_sha256"],
                                  "training_receipt_sha256": row["training_json_sha256"], "seed": primary}
    receipt(out / "models.json", {"primary": ARMS, "models": records, "protocol_sha256": file_sha256(PROTOCOL),
            "split_sha256": file_sha256(out / "split.json"), "decoder_sha256": file_sha256(V91),
            "evaluator_protocol_sha256": file_sha256(V8),
            "source_plan_sha256": file_sha256(out / "confirmation_plan.json"),
            "evaluation_code_sha256": file_sha256(Path(__file__)),
            "guard_code_sha256": file_sha256(Path(__file__).with_name("stage1_landmark_v11_evaluate.py"))})


def load_models(out, split, arms):
    latest = sealed(out / "models.json")
    check(PROTOCOL, latest["protocol_sha256"])
    check(V91, latest["decoder_sha256"])
    check(V8, latest["evaluator_protocol_sha256"])
    check(out / "split.json", latest["split_sha256"])
    check(out / "confirmation_plan.json", latest["source_plan_sha256"])
    check(Path(__file__), latest["evaluation_code_sha256"])
    check(Path(__file__).with_name("stage1_landmark_v11_evaluate.py"), latest["guard_code_sha256"])
    models = {}
    for arm in arms[1:]:
        card = latest["models"][arm]
        model = JointAnatomicalModel().eval()
        check(Path(card["checkpoint"]), card["sha256"])
        model.load_state_dict(torch.load(card["checkpoint"], map_location="cpu", weights_only=True))
        models[arm] = model
    return initialized(split, torch.device("cpu")).eval(), models


def verify_fresh_routing(scene, replay, threshold):
    archived = scene["probability"]
    np.testing.assert_allclose(replay, archived, atol=3e-5, rtol=2e-4)
    semantic = np.asarray(scene["semantic"])
    np.testing.assert_array_equal(archived.argmax(1), semantic)
    changed = replay.argmax(1) != semantic
    if np.any(changed):
        if np.any(np.maximum(replay[changed].max(1), archived[changed].max(1)) >= threshold):
            raise ValueError("Frozen R2 replay changed a class within the G0 confidence range")
        print("R2 replay", scene["case"], "near-tie class changes below G0 confidence", int(changed.sum()),
              "maximum confidence", float(np.maximum(replay[changed].max(1), archived[changed].max(1)).max()),
              flush=True)


def measured_baseline(scene, split, model, measured, xyz):
    with torch.inference_mode():
        features = model.r2.features(*measured)
        probability = model.r2.out(features).softmax(-1).numpy()
        verify_fresh_routing(scene, probability, split["decoder"]["semantic_min_probability"])
        embedding = model.m1(xyz, features, torch.from_numpy(scene["probability"])).numpy()
    return decoded(scene, split, scene["probability"], embedding)


def predict_cases(data, out, role, ids, arms, split):
    root = out if role == "fresh" else data
    bundle = sources(data)
    initial, models = load_models(out, split, arms)
    cfg = read_json(V9)
    cached = sealed(out / "training_inputs.json")
    values, cases = {arm: {} for arm in arms}, {}
    for sid in ids:
        row, scene = actor(root, bundle, sid)
        measured = geometry(scene["xyz"], "cpu")
        xyz = torch.from_numpy(centered(scene["xyz"], cfg))
        if role == "fresh":
            base = measured_baseline(scene, split, initial, measured, xyz)
        elif role == "training":
            stored = out / "actor/fitting" / f"{sid}.npz"
            check(stored, cached["cases"][sid]["actor_sha256"])
            base = npz(stored)
            base.pop("features")
        else:
            base, _, _ = frozen_actor(data, bundle, scene, split, initial)
        rows = {"B0": base}
        with torch.inference_mode():
            for arm, model in models.items():
                logits, embedding = model(measured, xyz)
                rows[arm] = decoded(scene, split, logits.softmax(1).numpy(), embedding.numpy())
        for arm, value in rows.items():
            np.testing.assert_array_equal(value["xyz_mm"], scene["xyz"])
            np.testing.assert_array_equal(value["vertex_index"], scene["vertex_index"])
            path = out / "predictions" / arm / f"{sid}.npz"
            values[arm][sid] = emit(path, **value, **density_receipt(value, split))
        cases[sid] = {"cloud_sha256": row["cloud_sha256"], "measured": len(scene["xyz"])}
        print(role, sid, "full G0 memberships sealed", len(scene["xyz"]), flush=True)
    target = out / "benchmark/freeze.json" if role == "fresh" else out / f"{role}_predictions.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    receipt(target, {"role": role, "arms": arms, "predictions": values, "case_receipts": cases,
                     "models_sha256": file_sha256(out / "models.json"),
                     "selection_sha256": file_sha256(out / "selection.json") if role == "fresh" else None,
                     "fresh_references_opened": False})
    return target


def score_targets(root, bundle, scene, split, role, fresh_freeze=None):
    if role == "training":
        return targets(root, bundle, scene, split)
    selected_role = "calibration" if role == "calibration" else "held"
    permission = None if selected_role == "calibration" else (
        fresh_freeze if role == "fresh" else sealed(root / "benchmark/freeze.json"))
    record = target_scene(root, scene["case"], selected_role, {"xyz_mm": scene["xyz"],
                          "vertex_index": scene["vertex_index"]}, held_seal=permission)
    arrays = npz(Path(record["reference_path"]))
    _, part, _, _, _, _ = reference(arrays)
    return {**record, "semantic_target": np.where(np.isin(part, (0, 1, 2, 3)), part, -1).astype(np.int16)}


def score_other(root, bundle, scene, role):
    if role == "training":
        return other_reference(root, bundle, scene)
    ref_role = "calibration" if role == "calibration" else "held"
    src = sealed(root / "privileged" / ref_role / "studies" / f"{scene['case']}.json")["other_reference"]
    path = Path(src["path"])
    check(path, src["sha256"])
    row = npz(path)
    np.testing.assert_array_equal(row["xyz_mm"], scene["xyz"])
    np.testing.assert_array_equal(row["vertex_index"], scene["vertex_index"])
    return row


def merge_types(score, refs, cfg):
    part = {q["identity"]: q["part"] for q in refs}
    records = []
    for row in score["clusters"]:
        if not row["merged"]:
            continue
        minimum = max(cfg["minimum_substantial_vertices"], cfg["substantial_reference_share"] * row["qualified"])
        substantial = {name: n for name, n in row["identities"].items() if n >= minimum}
        membership = Counter(part[q] for q in substantial)
        records.append({"cluster": row["cluster"], "instance_id": row["instance_id"], "predicted_part": PARTS[row["part"]],
                        "substantial_identities": substantial,
                        "cross_semantic": any(code != row["part"] for code in membership),
                        "same_predicted_part_merge": membership[row["part"]] > 1,
                        "purity": row["purity"], "qualified": row["qualified"]})
    return records


def read_prediction(out, freeze, arm, sid):
    path = out / "predictions" / arm / f"{sid}.npz"
    check(path, freeze["predictions"][arm][sid])
    return npz(path)


def score_cases(data, out, split, role, manifest, *, selection=None):
    if role == "fresh" and (selection is None or not selection["fresh_scoring_authorized"]):
        raise PermissionError("The calibration decision preserves fresh reference isolation")
    freeze = sealed(manifest)
    check(out / "models.json", freeze["models_sha256"])
    if role == "fresh":
        check(out / "selection.json", freeze["selection_sha256"])
        if sealed(out / "selection.json") != selection or manifest != out / "benchmark/freeze.json":
            raise PermissionError("Fresh scoring requires the matching sealed calibration decision")
    root, bundle = (out if role == "fresh" else data), sources(data)
    arms = freeze["arms"]
    metrics, semantic_arrays, sessions = {}, {arm: [] for arm in arms}, {}
    for sid in freeze["case_receipts"]:
        _, scene = actor(root, bundle, sid)
        predictions = {arm: read_prediction(out, freeze, arm, sid) for arm in arms}
        for row in predictions.values():
            np.testing.assert_array_equal(row["xyz_mm"], scene["xyz"])
            np.testing.assert_array_equal(row["vertex_index"], scene["vertex_index"])
        ref = score_targets(root, bundle, scene, split, role, freeze if role == "fresh" else None)
        other = score_other(root, bundle, scene, role)
        refs = ref["references"]
        pairs = challenge_pairs(scene["xyz"], refs)
        score, semantic, diagnostics = {}, {}, {}
        for arm, arr in predictions.items():
            score[arm] = score_instances(arr, {**scene, **ref}, pairs)
            measured = (ref["semantic_target"], other["expanded_target"], other["source_native"], arr["semantic"],
                        arr["decoder_eligible"])
            semantic_arrays[arm].append(measured)
            semantic[arm] = semantic_score(*measured)
            if arm not in ARMS:
                continue
            centers = center_diagnostics(scene["xyz"], arr["semantic"], arr["membership"], arr["centers_xyz_mm"],
                      arr["center_part"], arr["center_instance_id"], refs, arr["probability"])
            diagnostics[arm] = {"centers": centers,
                "embedding_prototype": held_reference_queries(arr["embedding"], arr["semantic"], arr["probability"], refs),
                "missed_references": failure_details(score[arm], arr, {**scene, **ref}, centers),
                "substantial_merges": merge_types(score[arm], refs, read_json(V8)),
                "fragmented_identities": [r for r in score[arm]["references"] if r["eligible"] and len(r["fragments"]) > 1]}
        visible = {}
        if sid not in split["training"][:8]:
            dest = "fitting" if role == "training" else "calibration" if role == "calibration" else "held"
            visible = sealed(root / "privileged" / dest / "studies" / f"{sid}.json")["identity_observability_diagnostic"]
        sessions[sid] = {"role": role, "anatomy": sid, "measured": len(scene["xyz"]), "scores": score,
                         "semantics": semantic, "diagnostics": diagnostics, "observability": visible,
                         "changes": {arm: changes(score["B0"], score[arm]) for arm in ARMS[1:]}}
    for arm, rows in semantic_arrays.items():
        metrics[arm] = semantic_score(*(np.concatenate(xs) for xs in zip(*rows)))
    result = {"role": role, "arms": arms, "sessions": sessions, "semantic": metrics,
              "metrics": cohort_metrics(sessions, arms, BOOTSTRAP),
              "prediction_sha256": file_sha256(manifest)}
    receipt(out / f"{role}_evaluation.json", result)
    return result


def calibrate(data, previous, out, split, assignment, cfg):
    model_plan(out, previous, split, cfg)
    replicate = tuple(f"{arm}-seed-{seed}" for seed in cfg["calibration_only_seeds"] for arm in ARMS[1:])
    path = predict_cases(data, out, "calibration", assignment["calibration"], (*ARMS, *D12, *replicate), split)
    result = score_cases(data, out, split, "calibration", path)
    decision = assess_gate(result["metrics"], read_json(V11), ARMS)
    receipt(out / "selection.json", {**decision, "fresh_scoring_authorized": decision["selected"] != "B0",
                "calibration_anatomies": assignment["calibration"], "fresh_references_opened": False,
                "calibration_sha256": file_sha256(out / "calibration_evaluation.json"),
                "models_sha256": file_sha256(out / "models.json"),
                "source_plan_sha256": file_sha256(out / "confirmation_plan.json"),
                "policy_sha256": file_sha256(PROTOCOL)})
    print("calibration selection", decision, flush=True)


def completed_fresh(out, plan):
    choices = list(plan["initial"])
    amendments = out / "replacements.json"
    if amendments.exists():
        for change in sealed(amendments)["substitutions"]:
            left, right = change["original"], change["replacement"]
            if not any(left in band["initial"] and right in band["replacements"] for band in plan["strata"]):
                raise ValueError("Replacement bypasses its frozen source stratum")
            choices[choices.index(left)] = right
    completed = []
    for sid in choices:
        release = out / "cases" / sid / "actor_release.json"
        if release.exists():
            sealed(release)
            completed.append(sid)
    return completed, [sid for sid in choices if sid not in completed]


def final(data, out, split, plan, cfg):
    selection = sealed(out / "selection.json")
    check(out / "models.json", selection["models_sha256"])
    check(out / "calibration_evaluation.json", selection["calibration_sha256"])
    check(out / "confirmation_plan.json", selection["source_plan_sha256"])
    check(PROTOCOL, selection["policy_sha256"])
    for role, ids, arms in (("training", split["training"], ARMS),
                            ("historical", plan["historical_comparison"], (*ARMS, *D12))):
        manifest = predict_cases(data, out, role, ids, arms, split)
        score_cases(data, out, split, role, manifest)
    candidates, missing = completed_fresh(out, plan)
    if len(candidates) != len(set(candidates)):
        raise ValueError("The fresh production cohorts contain repeated cases")
    path = predict_cases(data, out, "fresh", candidates, ARMS, split)
    receipt(out / "fresh_actor_manifest.json", {"cases": sealed(path)["case_receipts"],
             "missing": missing, "selection_sha256": file_sha256(out / "selection.json"),
             "prediction_sha256": file_sha256(path)})
    verdict = {"selected_on_calibration": selection["selected"], "reference": "B0", "passed": False,
               "retained_reference": "B0",
               "fresh_anatomies": candidates, "unprocessed": missing, "references_opened": False,
               "clinical_validation": cfg["clinical_validation"]}
    if selection["fresh_scoring_authorized"] and candidates:
        result = score_cases(data, out, split, "fresh", path, selection=selection)
        groups = result["metrics"]["summary"]
        selected = selection["selected"]
        criteria = assess_gate(result["metrics"], read_json(V11), ARMS, compare_separate=False)["results"][selected]
        failures = list(criteria["failures"])
        allowed = read_json(V11)["strict_target_by_class"]
        for part in PARTS:
            strict = groups[part][selected]["strict"]["micro"]
            if strict is None or strict < allowed:
                failures.append(f"{part}:strict_below_{allowed}")
        for key in ("fragmented", "duplicate_pure_predictions"):
            if groups["TP"][selected]["counts"][key] > groups["TP"]["B0"]["counts"][key]:
                failures.append(f"TP:{key}:higher_than_B0")
        if missing:
            failures.append("incomplete_fresh_cohort")
        verdict.update(references_opened=True, failures=failures, passed=not failures,
                       reference=selected if not failures else "B0",
                       visual_approval="pending" if not failures else None,
                       evaluation_sha256=file_sha256(out / "fresh_evaluation.json"))
    else:
        verdict["failures"] = ["no_qualifying_calibration_candidate" if not selection["fresh_scoring_authorized"]
                               else "no_completed_fresh_anatomies"]
    receipt(out / "confirmation.json", verdict)
    print("confirmation", verdict, flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("calibrate", "final"))
    for name in ("data", "previous", "out"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    k = sealed(args.out / "split.json")
    m = sealed(args.out / "confirmation_plan.json")
    c = read_json(PROTOCOL)
    if args.phase == "calibrate":
        calibrate(args.data, args.previous, args.out, k, m, c)
    else:
        final(args.data, args.out, k, m, c)
