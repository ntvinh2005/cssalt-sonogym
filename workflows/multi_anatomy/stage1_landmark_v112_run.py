"""Freeze conservative graph predictions before retrospective anatomical scoring."""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from run_stage1_confirmation import file_sha256, read_json
from .stage1_landmark_v6_data import check, sealed
from .stage1_landmark_v81_data import emit, receipt
from .stage1_landmark_v8_audit import PROTOCOL as V8
from .stage1_landmark_v8_evaluation import PARTS
from .stage1_landmark_v9_evaluate import challenge_pairs
from .stage1_landmark_v92_evaluate import decode_foreground, npz
from .stage1_landmark_v10_evaluate import action_quality, changes, evaluate
from .stage1_landmark_v10_supervise import load_owner
from .stage1_landmark_v101_metrics import cohort_metrics
from .stage1_landmark_v11_data import V91, actor, sources
from .stage1_landmark_v11_evaluate import semantic_score
from .stage1_landmark_v111_run import merge_types, read_prediction, score_other, score_targets
from .stage1_landmark_v112_graph import build_graph, predict, supervise, train
from .stage1_landmark_v112_partition import refine

PROTOCOL = Path("experiments/multi_anatomy/stage1_model_b_v11_2/protocol.json")
BASELINES = {"A0": "B0", "B0": "B2-D16", "J0": "J1-D16"}
REFINED = {"B1": "B0", "J1": "J0", "B2": "B0", "J2": "J0"}
ARMS = (*BASELINES, *REFINED)
ROLES = ("training", "calibration", "historical", "fresh")
ORACLES = ("Oracle I", "Oracle S", "Oracle SI")
EXPECTED = {
    "training": [(253, 234, 285), (277, 269, 285), (280, 279, 285)],
    "calibration": [(78, 69, 84), (80, 73, 84), (83, 77, 84)],
    "historical": [(221, 191, 241), (226, 200, 241), (226, 210, 241)],
    "fresh": [(196, 179, 239), (206, 189, 239), (213, 197, 239)],
}


def source_freeze(previous, role):
    return sealed(previous / ("benchmark/freeze.json" if role == "fresh" else f"{role}_predictions.json"))


def inputs(data, previous, role):
    split = sealed(previous / "split.json")
    freeze = source_freeze(previous, role)
    archive = sealed(previous / "models.json")
    check(previous / "models.json", freeze["models_sha256"])
    check(V91, archive["decoder_sha256"])
    check(V8, archive["evaluator_protocol_sha256"])
    for upstream in ("B2-D16", "J1-D16"):
        card = archive["models"][upstream]
        check(Path(card["checkpoint"]), card["sha256"])
    root = previous if role == "fresh" else data
    bundle = sources(data)
    for sid in freeze["case_receipts"]:
        row, scene = actor(root, bundle, sid)
        if row["cloud_sha256"] != freeze["case_receipts"][sid]["cloud_sha256"]:
            raise ValueError("Archived G0 points do not identify the same cloud")
        original = {k: read_prediction(previous, freeze, value, sid) for k, value in BASELINES.items()}
        for value in original.values():
            np.testing.assert_array_equal(value["vertex_index"], scene["vertex_index"])
            np.testing.assert_array_equal(value["xyz_mm"], scene["xyz"])
        yield sid, row, scene, original, root, bundle, split, freeze


def qualified(item, role, permission=None):
    sid, _, scene, _, root, bundle, split, freeze = item
    if role in ("historical", "fresh"):
        if permission is None or sid not in permission["cases"] or set(permission["cases"][sid]) != set(REFINED):
            raise PermissionError("All refinement arms require a retrospective prediction seal")
    ref = score_targets(root, bundle, scene, split, role, freeze if role == "fresh" else None)
    other = score_other(root, bundle, scene, role)
    return ref, other


def refined(base, graph, probability, cfg, semantic=False, oracle=None):
    membership, classes, actions = refine(graph, probability, cfg, allow_semantic=semantic, semantic_evidence=oracle)
    labels = base["semantic"].copy()
    eligible = graph["vertex_node"] >= 0
    labels[eligible] = classes[graph["vertex_node"][eligible]]
    if not np.array_equal(eligible, base["decoder_eligible"]):
        raise ValueError("Graph refinement changed the target foreground")
    return {"xyz_mm": base["xyz_mm"], "vertex_index": base["vertex_index"],
            "semantic": labels, "membership": membership, "probability": base["probability"],
            "decoder_eligible": eligible}, actions


def oracle_outputs(base, graph, label, split, config, ref, other):
    affinity = np.where(label["target"] >= 0, np.where(label["target"] == 1, .99, .01), .5)
    q = graph["node_probability"].copy()
    nodes = np.flatnonzero(np.isin(label["node_sem"], (0, 1, 2)))
    q[nodes] = .005
    q[nodes, label["node_sem"][nodes]] = .985
    first, _ = refined(base, graph, affinity, config)
    joint, _ = refined(base, graph, affinity, config, True, q)

    p = base["probability"].copy()
    y = base["semantic"].copy()
    eligible = base["decoder_eligible"]
    labels = np.where(ref["semantic_target"] >= 0, ref["semantic_target"], other["expanded_target"])
    revise = np.flatnonzero(eligible & (labels >= 0))
    y[revise] = labels[revise]
    p[~eligible] = 0
    p[revise] = 0
    target = revise[y[revise] < p.shape[1]]
    p[target, y[target]] = 1
    partition = decode_foreground(base["xyz_mm"], y, p, base["embedding"],
                                  split["decoder"], split["decoder_factor"])
    return {ORACLES[0]: first, ORACLES[1]: {**base, **partition, "semantic": y}, ORACLES[2]: joint}


def score(original, predictions, ref, scene, other, graphs=None, actions=None):
    pairs = challenge_pairs(scene["xyz"], ref["references"])
    scores = {k: evaluate(value, ref, pairs) for k, value in predictions.items()}
    for row in scores.values():
        row["merge_types"] = merge_types(row, ref["references"], read_json(V8))
    semantic = {k: semantic_score(ref["semantic_target"], other["expanded_target"],
        other["source_native"], value["semantic"], value["decoder_eligible"])
        for k, value in predictions.items() if k not in ORACLES}
    report = {"anatomy": scene["anatomy"], "measured": len(scene["xyz"]), "scores": scores,
              "semantics": semantic, "operation_quality": {}, "changes": {}, "semantic_edits": {}}
    for k, initial in REFINED.items():
        if k not in predictions:
            continue
        quality = action_quality(actions[k], graphs[initial], ref)
        for operation, result in zip(actions[k], quality):
            vertex_node = graphs[initial]["vertex_node"]
            at = np.isin(vertex_node, operation["nodes"])
            t = ref["semantic_target"][at]
            final = operation["final_class"]
            node = vertex_node[at]
            old_by_node = dict(zip(operation["nodes"], operation["original_class"]))
            before = np.array([old_by_node[v] for v in node])
            result.update(semantic_corrected=int(((t >= 0) & (t != before) & (t == final)).sum()),
                          semantic_harmed=int(((t >= 0) & (t == before) & (t != final)).sum()),
                          unknown=int(((t < 0) & (other["expanded_target"][at] < 0)).sum()))
            if operation["kind"] in ("reassign", "semantic_reassignment"):
                moved = operation["nodes"]
                target = next(set(g) - set(moved) for g in operation["after"] if set(moved) <= set(g))
                truth = ref["truth"]
                known = truth[np.isin(vertex_node, sorted(target)) & (truth >= 0)]
                values, amounts = np.unique(known, return_counts=True)
                matched = -1
                if len(known) >= 6 and amounts.max() >= .85 * len(known):
                    matched = values[amounts.argmax()]
                moved_truth = truth[at]
                result.update(correct_instance_reassigned=int(((moved_truth == matched) & (matched >= 0)).sum()),
                              incorrect_instance_reassigned=int(((moved_truth >= 0) &
                                  (moved_truth != matched) & (matched >= 0)).sum()),
                              unknown_instance_reassigned=int(((moved_truth < 0) | (matched < 0)).sum()))
        before, after = original[initial]["semantic"], predictions[k]["semantic"]
        truth = np.where(ref["semantic_target"] >= 0, ref["semantic_target"], other["expanded_target"])
        changed = before != after
        matrix = np.zeros((6, 3, 3), dtype=int)
        np.add.at(matrix, (np.where(truth[changed] >= 0, truth[changed], 5), before[changed], after[changed]), 1)
        report["semantic_edits"][k] = {"truth_order": [*PARTS, "Sacrum", "Other", "unknown"],
            "before_after_confusion_by_truth": matrix.tolist(), "points_changed": int(changed.sum()),
            "corrected": int((changed & (truth == after)).sum()),
            "incorrect": int((changed & (truth >= 0) & (truth != after)).sum()),
            "harmed": int((changed & (truth == before)).sum()), "unknown": int((changed & (truth < 0)).sum())}
        report["operation_quality"][k] = quality
        report["changes"][k] = changes(scores[initial], scores[k])
    return report


def summary(role, sessions, arms, config):
    result = cohort_metrics(sessions, arms, config["bootstrap"])
    if all(k in arms for k in BASELINES):
        for arm, expected in zip(BASELINES, EXPECTED[role]):
            row = result["summary"]["overall"][arm]
            actual = row["strict"]["matched"], row["coverage_75"]["matched"], row["strict"]["eligible"]
            if actual != expected:
                raise ValueError(f"Frozen baseline changed: {role} {arm} {actual} != {expected}")
    return {"role": role, "arms": list(arms), "sessions": sessions, "metrics": result}


def output_dir(out, representation, role):
    return out / representation / role


def model_prediction(out, sid, role, initial, base, config, model, graph=None):
    graph = build_graph(base, config["graph"]) if graph is None else graph
    probability = predict(graph, model)
    folder = output_dir(out, initial, role)
    folder.mkdir(parents=True, exist_ok=True)
    result, actions, hashes = {}, {}, {}
    for arm, parent in REFINED.items():
        if parent != initial:
            continue
        prediction, operations = refined(base, graph, probability, config["partition"], arm.endswith("2"))
        p = folder / f"{sid}-{arm}.npz"
        hashes[arm] = emit(p, **prediction)
        result[arm] = prediction
        actions[arm] = operations
    receipt(folder / f"{sid}-operations.json", actions)
    emit(folder / f"{sid}-graph.npz",
         **{k: graph[k] for k in ("vertex_node", "node_xyz", "node_part", "edge", "features")}, affinity=probability)
    return result, actions, graph, hashes


def train_representation(data, previous, out, initial, config):
    training = []
    dev = {}
    for role in ("training", "calibration"):
        for item in inputs(data, previous, role):
            sid, _, scene, original, _, _, split, _ = item
            ref, other = qualified(item, role)
            base = original[initial]
            graph = build_graph(base, config["graph"])
            owner = load_owner({**scene, **ref})
            label = supervise(graph, ref, owner, other["expanded_target"])
            label["audit"]["v111_owner_inventory"] = ref.get("reliable_lumbar_owners")
            rows = oracle_outputs(base, graph, label, split, config["partition"], ref, other)
            audit = score(original, {**original, **rows}, ref, scene, other)
            dev[sid] = role, audit, label["audit"]
            if role == "training":
                training.append({**label, "features": graph["features"]})
            print(initial, role, sid, "qualified graph and Oracle verified", flush=True)
    measured = sum(row[1]["measured"] for row in dev.values() if row[0] == "training")
    if (measured, sum(x["audit"]["qualified_points"] for x in training),
            sum(x["audit"]["v111_owner_inventory"] for x in training)) != (199498, 18328, 68141):
        raise ValueError("The verified D16 supervision inventory changed")
    target = out / initial
    target.mkdir(parents=True, exist_ok=True)
    for role in ("training", "calibration"):
        records = {sid: row[1] for sid, row in dev.items() if row[0] == role}
        report = summary(role, records, (*BASELINES, *ORACLES), config)
        receipt(target / f"{role}-oracle.json", report)
    receipt(target / "supervision.json", {sid: values[2] for sid, values in dev.items()})
    model, audit = train(training, config["training"])
    model_hash = emit(target / "affinity.npz", **model)
    receipt(target / "affinity.json", {**audit, "checkpoint_sha256": model_hash})
    for role in ("training", "calibration"):
        records = {}
        for item in inputs(data, previous, role):
            sid, _, scene, original, _, _, _, _ = item
            ref, other = qualified(item, role)
            rows, actions, graph, _ = model_prediction(out, sid, role, initial, original[initial], config, model)
            records[sid] = score(original, {**original, **rows}, ref, scene, other, {initial: graph}, actions)
        receipt(target / f"{role}-scores.json", summary(role, records, (*BASELINES, *rows), config))
    print(initial, "affinity trained and development predictions verified", flush=True)


def counts(result, part, arm, field):
    row = result["summary"][part][arm]
    if field in ("strict", "coverage_75"):
        return row[field]["matched"]
    return row["counts"][field]


def guards(result, sessions, arm, base, config, *, need_gain, sp_only=False):
    failures, improvements = [], []
    guard_fields = (("SP", "strict"), ("SP", "coverage_75")) if sp_only else (
        ("overall", "strict"), ("overall", "coverage_75"), ("TP", "strict"))
    for part, field in guard_fields:
        if counts(result, part, arm, field) < counts(result, part, base, field):
            failures.append(f"{part}/{field}")
    for part in ("SP",) if sp_only else PARTS:
        before = counts(result, part, base, "unsupported")
        delta = counts(result, part, arm, "unsupported") - before
        slack = max(config["unsupported_absolute_slack"], int(np.ceil(config["unsupported_relative_slack"] * before)))
        if delta > slack:
            failures.append(f"{part}/unsupported")
        if part == "TP":
            continue
        for field in ("merged", "fragmented", "duplicate_pure_predictions", "same_part", "cross_semantic"):
            if field in ("same_part", "cross_semantic"):
                key = "same_predicted_part_merge" if field == "same_part" else field
                deltas = [sum(int(m[key]) for scene in sessions.values()
                              for m in scene["scores"][x]["merge_types"] if m["predicted_part"] == part)
                          for x in (arm, base)]
                delta = deltas[0] - deltas[1]
            else:
                delta = counts(result, part, arm, field) - counts(result, part, base, field)
            if delta > 0:
                failures.append(f"{part}/{field}")
            if delta < 0:
                improvements.append(f"{part}/{field}")
        for field in ("strict", "coverage_75"):
            if counts(result, part, arm, field) > counts(result, part, base, field):
                improvements.append(f"{part}/{field}")
    if need_gain and not improvements:
        failures.append("no_SAP_or_SP_gain")
    return {"failed": failures, "improvements": improvements}


def combine_development(out, role, config):
    sessions = {}
    for initial in ("B0", "J0"):
        reports = sealed(out / initial / f"{role}-scores.json")["sessions"]
        for sid, row in reports.items():
            if sid not in sessions:
                sessions[sid] = row
            else:
                for key in ("scores", "semantics", "operation_quality", "changes", "semantic_edits"):
                    sessions[sid][key].update(row[key])
    return summary(role, sessions, ARMS, config)


def decision_for(result, config):
    metrics, sessions = result["metrics"], result["sessions"]
    reasons = {}
    for arm, parent in REFINED.items():
        verdicts = {base: guards(metrics, sessions, arm, base, config["selection"],
                                need_gain=base == parent, sp_only=base == "J0" and base != parent)
                    for base in dict.fromkeys((parent, "A0", "J0"))}
        reasons[arm] = {"comparisons": verdicts, "passed": all(not row["failed"] for row in verdicts.values())}
    qualified_arms = [k for k, row in reasons.items() if row["passed"]]
    selected = max(qualified_arms, key=lambda a: tuple(counts(metrics, "overall", a, key)
                   for key in ("strict", "coverage_75")), default=None)
    return selected, reasons


def select(out, previous, config):
    fitting = combine_development(out, "training", config)
    calibration = combine_development(out, "calibration", config)
    receipt(out / "training.json", fitting)
    receipt(out / "calibration.json", calibration)
    chosen, reasons = decision_for(calibration, config)
    paths = [PROTOCOL, Path(__file__), *[Path(__file__).with_name(f"stage1_landmark_v112_{k}.py")
            for k in ("graph", "partition")], V8, V91]
    receipt(out / "selection.json", {"selected": chosen, "guards": reasons,
        "config": {str(p.resolve().relative_to(Path.cwd())): file_sha256(p) for p in paths},
        "source_freezes": {role: file_sha256(previous / ("benchmark/freeze.json" if role == "fresh" else
                           f"{role}_predictions.json")) for role in ROLES},
        "models": {k: file_sha256(out / k / "affinity.npz") for k in ("B0", "J0")},
        "calibration_sha256": file_sha256(out / "calibration.json")})
    print("Calibration decision sealed", chosen, flush=True)


def verify_selection(out, previous, role):
    choice = sealed(out / "selection.json")
    for key, value in choice["config"].items():
        check(Path(key), value)
    check(out / "calibration.json", choice["calibration_sha256"])
    src = previous / ("benchmark/freeze.json" if role == "fresh" else f"{role}_predictions.json")
    check(src, choice["source_freezes"][role])
    return choice


def frozen_path(out, role):
    return out / f"{role}-predictions.json"


def predict_retrospective(data, previous, out, role, config):
    choice = verify_selection(out, previous, role)
    models = {}
    for k, stamp in choice["models"].items():
        p = out / k / "affinity.npz"
        check(p, stamp)
        models[k] = npz(p)
    cases = {}
    graphs = {}
    for sid, _, _, original, *_ in inputs(data, previous, role):
        rows = {}
        graphs[sid] = {}
        for initial, model in models.items():
            _, _, _, hashes = model_prediction(out, sid, role, initial, original[initial], config, model)
            rows.update(hashes)
            path = output_dir(out, initial, role)
            graphs[sid][initial] = {name: file_sha256(path / f"{sid}-{name}") for name in ("operations.json", "graph.npz")}
        cases[sid] = rows
        print(role, sid, "all refinement arrays saved before scoring", flush=True)
    receipt(frozen_path(out, role), {"cases": cases, "graphs": graphs, "selection_sha256": file_sha256(out / "selection.json")})


def load_final(out, role, sid, original, lock=None):
    predictions, actions, graphs = dict(original), {}, {}
    for arm, parent in REFINED.items():
        folder = output_dir(out, parent, role)
        path = folder / f"{sid}-{arm}.npz"
        if lock is not None:
            check(path, lock["cases"][sid][arm])
            for name, stamp in lock["graphs"][sid][parent].items():
                check(folder / f"{sid}-{name}", stamp)
        pred = npz(path)
        for k in ("xyz_mm", "vertex_index", "decoder_eligible", "probability"):
            np.testing.assert_array_equal(pred[k], original[parent][k])
        predictions[arm] = pred
        acts = sealed(folder / f"{sid}-operations.json")
        actions[arm] = acts[arm]
        graphs[parent] = npz(folder / f"{sid}-graph.npz")
    return predictions, actions, graphs


def evaluate_retrospective(data, previous, out, role, config):
    verify_selection(out, previous, role)
    seals = {r: sealed(frozen_path(out, r)) for r in ("historical", "fresh")}
    for r, lock in seals.items():
        check(out / "selection.json", lock["selection_sha256"])
        if set(lock["cases"]) != set(source_freeze(previous, r)["case_receipts"]):
            raise ValueError("Retrospective predictions must cover every authorized anatomy")
        for sid, hashes in lock["cases"].items():
            if set(hashes) != set(REFINED):
                raise ValueError("Incomplete retrospective actor arms")
            for arm, digest in hashes.items():
                check(output_dir(out, REFINED[arm], r) / f"{sid}-{arm}.npz", digest)
    sessions = {}
    lock = seals[role]
    for item in inputs(data, previous, role):
        sid, _, scene, original, *_ = item
        ref, other = qualified(item, role, lock)
        predictions, actions, graphs = load_final(out, role, sid, original, lock)
        sessions[sid] = score(original, predictions, ref, scene, other, graphs, actions)
    result = summary(role, sessions, ARMS, config)
    chosen, _ = decision_for(sealed(out / "calibration.json"), config)
    result["prespecified_candidate"] = chosen
    if chosen:
        metrics = result["metrics"]
        result["candidate_guards"] = {base: guards(metrics, sessions, chosen, base, config["selection"],
            need_gain=base == REFINED[chosen], sp_only=base == "J0" and base != REFINED[chosen])
            for base in dict.fromkeys((REFINED[chosen], "A0", "J0"))}
        result["below_strict_target"] = [p for p in PARTS if metrics["summary"][p][chosen]["strict"]["micro"]
                                         < config["selection"]["minimum_part_strict"]]
    result["prediction_sha256"] = file_sha256(frozen_path(out, role))
    receipt(out / f"{role}.json", result)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("develop", "select", "predict", "score"))
    parser.add_argument("data", type=Path)
    parser.add_argument("previous", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--arm", choices=("B0", "J0"))
    parser.add_argument("--role", choices=("historical", "fresh"))
    args = parser.parse_args()
    cfg = read_json(PROTOCOL)
    if args.mode == "develop":
        train_representation(args.data, args.previous, args.out, args.arm, cfg)
    elif args.mode == "select":
        select(args.out, args.previous, cfg)
    elif args.mode == "predict":
        predict_retrospective(args.data, args.previous, args.out, args.role, cfg)
    else:
        evaluate_retrospective(args.data, args.previous, args.out, args.role, cfg)
