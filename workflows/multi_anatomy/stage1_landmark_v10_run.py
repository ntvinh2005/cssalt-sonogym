"""Audit, train, seal and evaluate the bounded V10 graph refinement study."""

from argparse import ArgumentParser
from pathlib import Path
from time import perf_counter

import numpy as np

from run_stage1_confirmation import file_sha256, read_json
from .stage1_landmark_v6_data import check, sealed
from .stage1_landmark_v81_data import emit, receipt
from .stage1_landmark_v9_data import CALIBRATION, FIT, RETROSPECTIVE, VALIDATION, load_scene, load_targets
from .stage1_landmark_v9_evaluate import challenge_pairs
from .stage1_landmark_v92_evaluate import CENTER_KEYS, npz
from .stage1_landmark_v93_run import actor_inputs, baseline, verify_sources
from .stage1_landmark_v10_affinity import ARMS, crosscheck, edge_metrics, geometric, predict
from .stage1_landmark_v10_evaluate import action_quality, aggregate_actions, changes, edge_partition, evaluate, select, summarize
from .stage1_landmark_v10_graph import build_graph
from .stage1_landmark_v10_partition import refine

PROTOCOL = Path("experiments/multi_anatomy/stage1_model_b_v10/protocol.json")
DEV = FIT + CALIBRATION
HELD = VALIDATION + RETROSPECTIVE
ACTOR_ARMS = ("A0", "A1", *ARMS)
FIELDS = ("xyz_mm", "vertex_index", "probability", "semantic", "display_semantic",
          "decoder_eligible", "other_score_s2", "membership")


def verify(paths):
    release, v9, v91, v92, v93 = paths
    actor = sealed(release / "actor_manifest.json")
    dataset = sealed(release / "dataset.json")
    fitting = sealed(release / "privileged/fitting_manifest.json")
    if set(fitting["D8"]) != set(FIT) or set(actor["sessions"]) != set(DEV + HELD):
        raise ValueError("The authorized cohort differs from V8.2")
    stamps = {}
    for name, path in (("dataset", release/"dataset.json"), ("actor", release/"actor_manifest.json"),
                       ("D8", release/"privileged/fitting_manifest.json"), ("v9", v9/"freeze.json"),
                       ("v91", v91/"freeze.json"), ("v92", v92/"freeze.json"), ("v93", v93/"freeze.json")):
        sealed(path)
        stamps[name] = file_sha256(path)
    if set(dataset["sessions"]) != set(actor["sessions"]):
        raise ValueError("Actor and reference session sets disagree")
    old = sealed(v93 / "freeze.json")
    policy = sealed(v93 / "selection.json")
    check(v93 / "selection.json", old["selection_sha256"])
    for name in ("v9", "v91", "v92"):
        if policy[name + "_freeze_sha256"] != stamps[name]:
            raise ValueError(f"V9.3 baseline lineage no longer matches {name}")
    if old["dataset_sha256"] != stamps["dataset"]:
        raise ValueError("V9.3 uses a different measured release")
    return verify_sources(release, v9, v91, v92), old, stamps


def graph_input(paths, sid, verified, cfg):
    release, v9, v91, v92, v93 = paths
    previous, original_freeze, _ = verified
    scene, original, base, _, score = actor_inputs(release, v9, v91, v92, sid, previous)
    replay = baseline(base, original, score, previous[2], previous[3])
    path = v93 / "predictions/G0" / f"{sid}.npz"
    check(path, original_freeze["predictions"]["G0"][sid])
    archived = npz(path)
    for key in (*FIELDS, *CENTER_KEYS, "embedding", "decoder_probability"):
        np.testing.assert_array_equal(replay[key], archived[key])
    graph = build_graph(replay, cfg)
    np.testing.assert_array_equal(graph["xyz_mm"], scene["xyz"])
    np.testing.assert_array_equal(graph["vertex_index"], scene["vertex_index"])
    vertices = graph["vertex_node"]
    at = vertices >= 0
    np.testing.assert_array_equal(at, replay["decoder_eligible"])
    np.testing.assert_array_equal(graph["node_g0"][vertices[at]], replay["membership"][at])
    return {key: replay[key] for key in FIELDS}, graph, scene


def compute(graph, actor, probability, cfg):
    membership, operations = refine(graph, probability, cfg)
    if membership.shape != actor["membership"].shape or np.any((membership >= 0) & ~actor["decoder_eligible"]):
        raise ValueError("Refinement assigned an ineligible or misaligned point")
    return {**actor, "membership": membership, "edge_probability": np.asarray(probability, dtype=np.float32)}, operations


def store_actor(out, sid, arm, actor, operations):
    log = out / "actions" / arm / f"{sid}.json"
    log.parent.mkdir(parents=True, exist_ok=True)
    receipt(log, {"operations": operations})
    digest = emit(out/"predictions"/arm/f"{sid}.npz", **actor)
    return digest, file_sha256(log)


def evaluate_case(scene, graph, outputs, operations, labels):
    pairs = challenge_pairs(scene["xyz"], scene["references"])
    scores = {arm: evaluate(actor, scene, pairs) for arm, actor in outputs.items()}
    return {"scores": scores, "anatomy": scene["anatomy"], "role": scene["role"],
            "partition_edge_audit": {arm: edge_partition(graph, actor, labels) for arm, actor in outputs.items()},
            "changes": {arm: changes(scores["A0"], score) for arm, score in scores.items()},
            "action_quality": {arm: action_quality(log, graph, scene) for arm, log in operations.items()}}


def prepare(paths, out, cfg):
    from .stage1_landmark_v10_supervise import load_owner, supervise

    verified = verify(paths)
    release = paths[0]
    graphs, labels, predictions, actions, audits = {}, {}, {}, {}, {}
    sessions = {}
    for sid in DEV:
        start = perf_counter()
        base, graph, scene = graph_input(paths, sid, verified, cfg)
        graph_sha = emit(out/"graph"/f"{sid}.npz", **graph)
        graphs[sid] = graph_sha
        a1, a1_actions = compute(graph, base, geometric(graph), cfg)
        predictions[sid], actions[sid] = {}, {}
        for arm, actor, log in (("A0", base, []), ("A1", a1, a1_actions)):
            predictions[sid][arm], actions[sid][arm] = store_actor(out, sid, arm, actor, log)
        scene.update(load_targets(release, scene))
        owner = load_owner(scene)
        supervision = supervise(graph, scene, owner)
        targets = supervision["target"]
        oracle_probability = np.where(targets == -1, .5, np.where(targets == 1, .995, .005))
        oracle, oracle_actions = compute(graph, base, oracle_probability, cfg)
        oracle_file = out/"privileged/oracle_actions"/f"{sid}.json"
        oracle_file.parent.mkdir(parents=True, exist_ok=True)
        receipt(oracle_file, {"operations": oracle_actions})
        labels[sid] = emit(out/"privileged/edge_targets"/f"{sid}.npz",
                           **{k: v for k, v in supervision.items() if k != "audit"})
        audits[sid] = {
            "anatomy": scene["anatomy"], "measured": len(scene["xyz"]),
            "qualified_instance_points": int(scene["instance_valid"].sum()),
            "qualified_lumbar_owner": int((owner > 0).sum()), "observed_instances": len(scene["references"]),
            "eligible_instances": sum(r["eligible"] for r in scene["references"]),
            "reference_sha256": scene["reference_sha256"], "seconds": perf_counter() - start,
            "details": supervision["audit"],
        }
        sessions[sid] = evaluate_case(scene, graph, {"A0": base, "A1": a1, "Oracle": oracle},
                                     {"A1": a1_actions, "Oracle": oracle_actions}, supervision)
        print(sid, "nodes", len(graph["node_xyz"]), "edges", len(graph["edge"]),
              "seconds", round(perf_counter() - start, 2), flush=True)
    totals = {key: sum(audits[sid][key] for sid in FIT) for key in (
        "measured", "qualified_instance_points", "qualified_lumbar_owner", "observed_instances", "eligible_instances")}
    expected = (92690, 9427, 32397, 153, 145)
    if tuple(totals.values()) != expected:
        raise ValueError(f"Released D8 supervision differs from the study denominator: {totals}")
    arms = ("A0", "A1", "Oracle")
    report = {"sources": verified[2], "protocol_sha256": file_sha256(PROTOCOL),
              "graphs": graphs, "edge_targets": labels, "predictions": predictions, "actions": actions,
              "fitting_totals": totals, "graph_audit": audits, "sessions": sessions,
              "cohorts": summarize(sessions, arms), "action_totals": aggregate_actions(sessions, arms),
              "oracle_evaluator_only": True}
    receipt(out/"pretraining.json", report)
    for cohort, data in report["cohorts"].items():
        print(cohort, {a: [r["matched_50"] for r in item.values()] for a, item in data.items()}, flush=True)


def training_case(out, sid, pretraining):
    graph = out/"graph"/f"{sid}.npz"
    label = out/"privileged/edge_targets"/f"{sid}.npz"
    check(graph, pretraining["graphs"][sid])
    check(label, pretraining["edge_targets"][sid])
    g = npz(graph)
    return {**npz(label), "features": g["features"], "part": g["node_part"][g["edge"][:, 0]], "case": sid}


def train(out, pretraining, cfg):
    fit = [training_case(out, sid, pretraining) for sid in FIT]
    cal = [training_case(out, sid, pretraining) for sid in CALIBRATION]
    models, records = {}, {}
    for arm in ARMS:
        model, report = crosscheck(fit, arm, cfg["training"])
        models[arm] = emit(out/"checkpoints"/f"{arm}.npz", **model)
        records[arm] = {**report, "calibration": edge_metrics(cal, [predict(data, model) for data in cal])}
        print("trained", arm, models[arm], flush=True)
    receipt(out/"training.json", {"checkpoints": models, "arms": records, "fitting": FIT,
                                  "calibration_for_metrics_only": CALIBRATION, "settings": cfg["training"],
                                  "pretraining_sha256": file_sha256(out/"pretraining.json")})
    manifest = {}
    for name, arms in (("D8-Standard", ("A2", "A3")), ("D8-Hard-Mined", ("A4",))):
        manifest[name] = {"fitting": FIT, "edge_target_sha256": {s: pretraining["edge_targets"][s] for s in FIT},
                          "graph_sha256": {s: pretraining["graphs"][s] for s in FIT},
                          "sampling": {a: records[a]["sampling"] for a in arms}}
    receipt(out/"training_manifests.json", manifest)
    return models


def development(paths, out, cfg):
    verified = verify(paths)
    pre = sealed(out/"pretraining.json")
    check(PROTOCOL, pre["protocol_sha256"])
    if pre["sources"] != verified[2]:
        raise ValueError("The frozen source manifests changed after graph construction")
    models = train(out, pre, cfg)
    sessions = pre["sessions"]
    pred, logs = pre["predictions"], pre["actions"]
    for sid in DEV:
        graph_path = out/"graph"/f"{sid}.npz"
        check(graph_path, pre["graphs"][sid])
        graph = npz(graph_path)
        base = out/"predictions/A0"/f"{sid}.npz"
        check(base, pred[sid]["A0"])
        base = npz(base)
        outputs, operations = {"A0": base}, {}
        for arm, digest in models.items():
            model = out/"checkpoints"/f"{arm}.npz"
            check(model, digest)
            actor, log = compute(graph, base, predict(graph, npz(model)), cfg)
            pred[sid][arm], logs[sid][arm] = store_actor(out, sid, arm, actor, log)
            outputs[arm], operations[arm] = actor, log
        label_path = out/"privileged/edge_targets"/f"{sid}.npz"
        check(label_path, pre["edge_targets"][sid])
        results = evaluate_case(load_scene(paths[0], sid, targets=True), graph, outputs, operations,
                                npz(label_path))
        for key in ("scores", "changes", "action_quality", "partition_edge_audit"):
            sessions[sid].setdefault(key, {})
            sessions[sid][key].update(results[key])
        print("development", sid, flush=True)
    arms = (*ACTOR_ARMS, "Oracle")
    cohorts = summarize(sessions, arms)
    result = select(cohorts, cfg["selection"], ACTOR_ARMS[1:])
    receipt(out/"development.json", {"sources": pre["sources"], "checkpoints": models, "graphs": pre["graphs"],
                                     "predictions": pred, "actions": logs, "sessions": sessions, "cohorts": cohorts,
                                     "action_totals": aggregate_actions(sessions, arms), **result})
    receipt(out/"selection.json", {"sources": verified[2], "protocol_sha256": file_sha256(PROTOCOL),
                                  "development_sha256": file_sha256(out/"development.json"),
                                  "training_sha256": file_sha256(out/"training.json"),
                                  "checkpoints": models, **result})
    print("frozen", result, flush=True)


def held(paths, out, cfg):
    from .stage1_landmark_v10_supervise import load_owner, supervise

    verified = verify(paths)
    chosen = sealed(out/"selection.json")
    check(PROTOCOL, chosen["protocol_sha256"])
    check(out/"development.json", chosen["development_sha256"])
    check(out/"training.json", chosen["training_sha256"])
    if chosen["sources"] != verified[2]:
        raise ValueError("Held release differs from frozen development inputs")
    dev = sealed(out/"development.json")
    graphs = dev["graphs"].copy()
    pred = {a: {sid: dev["predictions"][sid][a] for sid in DEV} for a in ACTOR_ARMS}
    logs = {a: {sid: dev["actions"][sid][a] for sid in DEV} for a in ACTOR_ARMS}
    models = {}
    for arm, digest in chosen["checkpoints"].items():
        path = out/"checkpoints"/f"{arm}.npz"
        check(path, digest)
        models[arm] = npz(path)
    for sid in HELD:
        base, graph, _ = graph_input(paths, sid, verified, cfg)
        graphs[sid] = emit(out/"graph"/f"{sid}.npz", **graph)
        pred["A0"][sid], logs["A0"][sid] = store_actor(out, sid, "A0", base, [])
        affinities = {"A1": geometric(graph), **{a: predict(graph, m) for a, m in models.items()}}
        for arm, affinity in affinities.items():
            actor, operations = compute(graph, base, affinity, cfg)
            pred[arm][sid], logs[arm][sid] = store_actor(out, sid, arm, actor, operations)
        print("sealed actor inputs", sid, flush=True)
    for sid, digest in graphs.items():
        check(out/"graph"/f"{sid}.npz", digest)
    for arm in ACTOR_ARMS:
        for sid in DEV + HELD:
            check(out/"predictions"/arm/f"{sid}.npz", pred[arm][sid])
            check(out/"actions"/arm/f"{sid}.json", logs[arm][sid])
    receipt(out/"freeze.json", {"selection_sha256": file_sha256(out/"selection.json"),
                               "dataset_sha256": chosen["sources"]["dataset"], "selected": chosen["selected"],
                               "graphs": graphs, "predictions": pred, "actions": logs})
    sessions = dev["sessions"]
    for sid in HELD:
        scene = load_scene(paths[0], sid, targets=True)
        graph = npz(out/"graph"/f"{sid}.npz")
        outputs = {a: npz(out/"predictions"/a/f"{sid}.npz") for a in ACTOR_ARMS}
        actions = {a: sealed(out/"actions"/a/f"{sid}.json")["operations"] for a in ACTOR_ARMS}
        labels = supervise(graph, scene, load_owner(scene))
        target = labels["target"]
        affinity = np.where(target == -1, .5, np.where(target == 1, .995, .005))
        outputs["Oracle"], actions["Oracle"] = compute(graph, outputs["A0"], affinity, cfg)
        receipt(out/"privileged/oracle_actions"/f"{sid}.json", {"operations": actions["Oracle"]})
        sessions[sid] = evaluate_case(scene, graph, outputs, actions, labels)
        print("held evaluation", sid, flush=True)
    arms = (*ACTOR_ARMS, "Oracle")
    receipt(out/"evaluation.json", {"sessions": sessions, "cohorts": summarize(sessions, arms),
                                    "action_totals": aggregate_actions(sessions, arms),
                                    "actor_freeze_sha256": file_sha256(out/"freeze.json"),
                                    "dataset_sha256": chosen["sources"]["dataset"],
                                    "selected": chosen["selected"], "diagnostic_arm": chosen["diagnostic_arm"],
                                    "oracle_evaluator_only": True})


def plot(out):
    import matplotlib.pyplot as plt

    ready = sealed(out/"training.json")
    figure, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    for arm, curve in ready["arms"].items():
        line, = axes[0].plot(curve["loss"], label=arm)
        for fold in curve["folds"]:
            axes[0].plot(fold["loss"], "--", color=line.get_color(), alpha=.3)
        for part, style in (("TP", "--"), ("SAP", "-."), ("SP", "-")):
            points = np.asarray(curve["fitting_oof"][part]["full"]["precision_recall"])
            if len(points):
                axes[1].plot(points[:, 1], points[:, 0], style, color=line.get_color(), label=f"{arm} {part}")
    axes[0].set(xlabel="L-BFGS-B iteration", ylabel="Balanced penalized objective")
    axes[1].set(xlabel="Same-instance recall", ylabel="Same-instance precision", title="Fitting anatomy-disjoint folds")
    for panel in axes:
        panel.legend(fontsize=7)
        panel.grid(alpha=.2)
    figure.savefig(out/"training_curves.png", dpi=160)
    plt.close(figure)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("prepare", "development", "held", "plot", "complete"))
    for name in ("release", "v9", "v91", "v92", "v93", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    cfg = read_json(PROTOCOL)
    sources = (args.release, args.v9, args.v91, args.v92, args.v93)
    if args.phase == "complete":
        development(sources, args.output, cfg)
        held(sources, args.output, cfg)
        plot(args.output)
    elif args.phase == "plot":
        plot(args.output)
    else:
        {"prepare": prepare, "development": development, "held": held}[args.phase](sources, args.output, cfg)
