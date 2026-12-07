"""Run frozen V10 actors and nested anatomy-size comparisons."""

import argparse
from pathlib import Path

import numpy as np

from run_stage1_confirmation import file_sha256, read_json
from . import stage1_landmark_v10_run as v10
from .stage1_landmark_v6_data import check, sealed
from .stage1_landmark_v81_data import emit, receipt
from .stage1_landmark_v8_audit import PROTOCOL as V8
from .stage1_landmark_v8_evaluation import PARTS, references
from .stage1_landmark_v9_data import FIT, CALIBRATION, RETROSPECTIVE, VALIDATION, load_scene
from .stage1_landmark_v9_evaluate import challenge_pairs
from .stage1_landmark_v92_evaluate import decode_foreground, npz
from .stage1_landmark_v10_affinity import crosscheck, edge_metrics, fit, predict
from .stage1_landmark_v10_evaluate import evaluate
from .stage1_landmark_v10_graph import build_graph
from .stage1_landmark_v10_supervise import load_owner, supervise
from .stage1_landmark_v101_metrics import calibration_selection, cohort_metrics
from .stage1_multilane_clouds import read_cloud

POLICY = Path("experiments/multi_anatomy/stage1_model_b_v10_1/benchmark.json")
GROUPS = ("D8", "D12", "D16")
LEGACY_EVALUATION = CALIBRATION + VALIDATION + RETROSPECTIVE
FROZEN_ARMS = ("B0", "B1", "B2")
LEGACY_ARM = dict(zip(FROZEN_ARMS, ("A0", "A2", "A4")))


def load_partitions(path):
    """Grant named roles only to sessions recorded in the sealed partition."""
    manifest = sealed(path)
    roles = {k: tuple(manifest[k]) for k in ("fitting", "calibration", "held")}
    new = sum(roles.values(), ())
    if len(new) != len(set(new)) or any(not sid.startswith("s") or not sid[1:].isdigit() for sid in new):
        raise ValueError("Expected unique canonical anatomy IDs across the new cohorts")
    legacy = set(FIT + LEGACY_EVALUATION)
    reserved = set(manifest["reserved_metadata_only"])
    if legacy.intersection(new) or reserved.intersection(new):
        raise ValueError("New anatomy partition overlaps historical or reserved subjects")
    subsets = {k: tuple(manifest[k]) for k in GROUPS if manifest.get(k)}
    if subsets.get("D8") != FIT:
        raise ValueError("D8 must preserve the eight legacy fitting sessions in their original order")
    for name, ids in subsets.items():
        n = int(name[1:])
        if ids != (FIT + roles["fitting"])[:n] or len(ids) != n:
            raise ValueError(f"{name} must be an ordered exact subset of fitting")
    if "D16" in subsets and "D12" not in subsets:
        raise ValueError("The D12 prefix must be present when D16 is authorized")
    return roles, subsets


def archive(root):
    versions = {
        "release": "stage1-model-b-v8-2-20261206/release",
        "v51": "stage1-model-b-v5-1-20261204",
        "v9": "stage1-model-b-v9-20261206/run",
        "v91": "stage1-model-b-v9-1-20261206/run",
        "v92": "stage1-model-b-v9-2-20261206/run",
        "v93": "stage1-model-b-v9-3-20261206/run",
        "v10": "stage1-model-b-v10-20261207/run",
    }
    bundle = {k: root / path for k, path in versions.items()}
    keys = ("release", "v9", "v91", "v92", "v93")
    prior, archived, dependencies = v10.verify(tuple(bundle[k] for k in keys))
    model_selection = sealed(bundle["v10"] / "selection.json")
    freeze = sealed(bundle["v10"] / "freeze.json")
    check(v10.PROTOCOL, model_selection["protocol_sha256"])
    check(bundle["v10"] / "selection.json", freeze["selection_sha256"])
    if model_selection["sources"] != dependencies or freeze["dataset_sha256"] != dependencies["dataset"]:
        raise ValueError("V10 inputs differ from the archived source lineage")
    models = {}
    digests = {}
    for arm in FROZEN_ARMS[1:]:
        original = LEGACY_ARM[arm]
        path = bundle["v10"] / "checkpoints" / f"{original}.npz"
        digests[arm] = check(path, model_selection["checkpoints"][original])
        models[arm] = npz(path)
    for model in ("R2-61", "E1-61"):
        path = bundle["v51"] / "models" / model
        digests[model] = check(path / "checkpoint.pt", sealed(path / "frozen.json")["checkpoint_sha256"])
    m1 = sealed(bundle["v9"] / "selection.json")["arms"]["M1"]
    s2 = sealed(bundle["v92"] / "selection.json")
    digests["M1"] = check(Path(m1["path"]), m1["sha256"])
    digests["S2"] = check(Path(s2["checkpoint"]["path"]), s2["semantic_checkpoint_sha256"])
    dependencies.update({
        "v10_freeze": file_sha256(bundle["v10"] / "freeze.json"),
        "v10_selection": file_sha256(bundle["v10"] / "selection.json"),
        "frozen_checkpoints": digests,
    })
    return bundle, prior, archived, freeze, dependencies, models


def actor_record(data, sid):
    """Read measured actor arrays without opening any reference manifest."""
    expected_path = data / "cases" / sid / "actor" / sid
    record_path = data / "cases" / sid / "actor_release.json"
    row = sealed(record_path)
    directory = Path(row["actor"])
    if directory.resolve() != expected_path.resolve() or row["anatomy"] != sid:
        raise ValueError(f"{sid} actor files leave the case's measured directory")
    cluster_path = Path(row["frozen_clusters"])
    if cluster_path.resolve() != (directory / "clusters.npz").resolve():
        raise ValueError(f"{sid} frozen semantic payload leaves the actor directory")
    fused_path = directory / "A_fused.npz"
    check(fused_path, row["cloud_sha256"])
    check(cluster_path, row["frozen_clusters_sha256"])
    cloud, frozen = read_cloud(fused_path), npz(cluster_path)
    np.testing.assert_array_equal(cloud["xyz_mm"], frozen["xyz_mm"])
    np.testing.assert_array_equal(frozen["vertex_index"], np.arange(row["measured_vertices"]))
    return row, frozen


def new_encoder(bundle):
    import torch

    from .stage1_landmark_v51_experiment import frozen
    from .stage1_landmark_v9_features import PROTOCOL as V9
    from .stage1_landmark_v9_model import PartEmbedding
    from .stage1_landmark_v92_semantic import PROTOCOL as V92, ExpandedSemantics

    encoder, meta = frozen(bundle["v51"] / "models/R2-61", bundle["v51"], "cpu")
    v9 = read_json(V9)
    m1 = PartEmbedding(v9["embedding_dimension"])
    paths = sealed(bundle["v9"] / "selection.json")
    check(V9, paths["protocol_sha256"])
    point = paths["arms"]["M1"]
    checkpoint = Path(point["path"])
    check(checkpoint, point["sha256"])
    m1.load_state_dict(torch.load(checkpoint, weights_only=True, map_location="cpu"))
    prior = read_json(V92)
    s2 = ExpandedSemantics(prior["other_prior_probability"])
    point = sealed(bundle["v92"] / "selection.json")
    check(V92, point["protocol_sha256"])
    checkpoint = Path(point["checkpoint"]["path"])
    check(checkpoint, point["semantic_checkpoint_sha256"])
    s2.load_state_dict(torch.load(checkpoint, weights_only=True, map_location="cpu"))
    return encoder.eval(), meta, m1.eval(), v9["coordinate_scale_mm"], s2.eval(), prior["coordinate_scale_mm"]


def encode(frozen, state, decoder, factor):
    import torch

    from .stage1_landmark_v5_model import CONFIG as V5
    from .stage1_landmark_v51_model import batch_inputs
    from .stage1_landmark_v51_train import CONFIG as V51

    encoder, meta, m1, m1_scale, s2, s2_scale = state
    xyz, p = frozen["xyz_mm"], frozen["probability"]
    retained = []
    handle = encoder.out.register_forward_pre_hook(lambda _layer, args: retained.append(args[0]))
    try:
        with torch.inference_mode():
            logits = encoder(*batch_inputs(meta["arm"], xyz, read_json(V51), read_json(V5), "cpu"))
            checked = logits.softmax(-1).numpy()
            np.testing.assert_allclose(checked, p, rtol=2e-4, atol=3e-5)
            np.testing.assert_array_equal(checked.argmax(axis=1), frozen["semantic"])
            xyz_m1 = xyz.astype(np.float32)
            centered_m1 = (xyz_m1 - xyz_m1.mean(axis=0, dtype=np.float64)) / m1_scale
            centered_s2 = (xyz.astype(np.float64) - xyz.mean(axis=0, dtype=np.float64)) / s2_scale
            prob = torch.from_numpy(p)
            embedding = m1(torch.from_numpy(centered_m1.astype(np.float32)), retained[0], prob).numpy()
            other = s2(torch.from_numpy(centered_s2.astype(np.float32)), retained[0], prob).softmax(1).numpy()[:, 4]
    finally:
        handle.remove()
    sem = frozen["semantic"]
    decoded = decode_foreground(xyz, sem, p, embedding, decoder, factor)
    display = sem.astype(np.int8, copy=True)
    display[(display < 3) & ~decoded["decoder_eligible"]] = -1
    return {"xyz_mm": xyz, "vertex_index": frozen["vertex_index"], "semantic": sem, "display_semantic": display,
            "probability": np.pad(p, ((0, 0), (0, 1))), "decoder_probability": p,
            "other_score_s2": other, "embedding": embedding, **decoded}


def store_predictions(out, sid, base, graph, models, cfg):
    stamps, operations = {}, {}
    for arm, model in models.items():
        if arm == "B0":
            arrays, trace = base, []
        else:
            arrays, trace = v10.compute(graph, base, predict(graph, model), cfg)
        stamps[arm], operations[arm] = v10.store_actor(out, sid, arm, arrays, trace)
    return stamps, operations


def create_base(data, sid, models, runtime, out, cfg, archive_data, partition_path):
    _, prior, _, _, sources, _ = archive_data
    row, frozen = actor_record(data, sid)
    actor = encode(frozen, runtime, prior[2], prior[3])
    graph = build_graph(actor, cfg)
    eligible = graph["vertex_node"] >= 0
    np.testing.assert_array_equal(eligible, actor["decoder_eligible"])
    np.testing.assert_array_equal(graph["node_g0"][graph["vertex_node"][eligible]], actor["membership"][eligible])
    base = {k: actor[k] for k in v10.FIELDS}
    graph_sha = emit(out / "graph" / f"{sid}.npz", **graph)
    predictions, operations = store_predictions(out, sid, base, graph, models, cfg)
    seal(out, sid, {"actor_release_sha256": file_sha256(data / "cases" / sid / "actor_release.json"),
                   "cloud_sha256": row["cloud_sha256"], "graph_sha256": graph_sha,
                   "sources": sources, "source_partition_sha256": file_sha256(partition_path),
                   "predictions": predictions, "actions": operations, "vertices": len(base["vertex_index"])})
    print("frozen actors", sid, len(base["vertex_index"]), flush=True)


def seal(out, sid, payload):
    directory = out / "case_receipts"
    directory.mkdir(parents=True, exist_ok=True)
    receipt(directory / f"{sid}.json", payload)


def get_outputs(out, sid, arms, certified=None):
    path = out / "case_receipts" / f"{sid}.json"
    source = sealed(path)
    if certified is not None:
        check(path, certified)
    graph_path = out / "graph" / f"{sid}.npz"
    check(graph_path, source["graph_sha256"])
    graph = npz(graph_path)
    outputs, operations = {}, {}
    for arm in arms:
        prediction = out / "predictions" / arm / f"{sid}.npz"
        check(prediction, source["predictions"][arm])
        log = out / "actions" / arm / f"{sid}.json"
        check(log, source["actions"][arm])
        operations[arm] = sealed(log)["operations"]
        outputs[arm] = npz(prediction)
        for key in ("xyz_mm", "vertex_index"):
            np.testing.assert_array_equal(outputs[arm][key], graph[key])
    return graph, outputs, operations, source


def legacy_benchmark(artifact_root, out, archive_data, cfg):
    bundle, prior, archived, frozen, sources, models = archive_data
    paths = tuple(bundle[k] for k in ("release", "v9", "v91", "v92", "v93"))
    verified = prior, archived, sources
    old_score = sealed(bundle["v10"] / "evaluation.json")
    check(bundle["v10"] / "freeze.json", old_score["actor_freeze_sha256"])
    output = {}
    for sid in FIT + LEGACY_EVALUATION:
        g0, graph, _ = v10.graph_input(paths, sid, verified, cfg)
        path = bundle["v10"] / "graph" / f"{sid}.npz"
        check(path, frozen["graphs"][sid])
        old_graph = npz(path)
        for key, actual in graph.items():
            np.testing.assert_array_equal(actual, old_graph[key])
        predictions = {"B0": g0}
        for arm, model in models.items():
            predictions[arm], _ = v10.compute(graph, g0, predict(graph, model), cfg)
        scene = load_scene(bundle["release"], sid, targets=True)
        pairs = challenge_pairs(scene["xyz"], scene["references"])
        result = {}
        for arm, actor in predictions.items():
            legacy = LEGACY_ARM[arm]
            path = bundle["v10"] / "predictions" / legacy / f"{sid}.npz"
            check(path, frozen["predictions"][legacy][sid])
            with np.load(path, allow_pickle=False) as z:
                for key in ("xyz_mm", "vertex_index", "membership", "semantic"):
                    np.testing.assert_array_equal(actor[key], z[key])
            result[arm] = evaluate(actor, scene, pairs)
            for part in PARTS:
                row = old_score["sessions"][sid]["scores"][legacy]["groups"][part]
                if result[arm]["groups"][part] != row:
                    raise ValueError(f"Historical anatomical match changed for {sid}/{legacy}/{part}")
        output[sid] = {"anatomy": scene["anatomy"], "scores": result}
        print("historical replay", sid, len(g0["vertex_index"]), flush=True)
    cohorts = {"D8": FIT, "s1365": CALIBRATION,
               "historical_validation": VALIDATION, "historical_retrospective": RETROSPECTIVE}
    summaries = {k: cohort_metrics({sid: output[sid] for sid in ids}, FROZEN_ARMS, read_json(POLICY))
                 for k, ids in cohorts.items()}
    receipt(out / "legacy_reproduction.json", {"archive_root": str(artifact_root), "sources": sources,
                                              "sessions": output, "cohorts": summaries,
                                              "archived_selection": sealed(bundle["v10"] / "selection.json")["selected"]})


def target_scene(data, sid, role, graph, *, held_seal=None):
    """Open qualified references only in fitting, calibration or sealed evaluation."""
    if role == "held":
        if held_seal is None:
            raise PermissionError("Held reference access requires a sealed actor prediction for this session")
        verified = sealed(data / "benchmark" / "freeze.json")
        if held_seal != verified or sid not in verified["case_receipts"]:
            raise PermissionError("Held reference access requires a matching frozen prediction")
    elif role not in ("fitting", "calibration"):
        raise ValueError("Invalid reference role")
    row, _ = actor_record(data, sid)
    src = data / "privileged" / role / "references" / f"{sid}.npz"
    summary = data / "privileged" / role / "studies" / f"{sid}.json"
    source = sealed(summary)
    check(src, source["references_sha256"])
    check(data / "partitions.json", source["partitions_sha256"])
    if (source["role"] != role or source["case"] != sid or row["partition"] != role
            or source["cloud_sha256"] != row["cloud_sha256"]):
        raise ValueError("Reference does not identify the sealed measured cloud")
    record = npz(src)
    np.testing.assert_array_equal(graph["vertex_index"], record["measured_index"])
    raw_file = Path(row["actor"]) / "A_raw.npz"
    check(raw_file, sealed(Path(row["actor"]) / "actor.json")["files"]["A_raw.npz"])
    raw = read_cloud(raw_file)
    mapping = record["raw_to_fused"]
    public_mapping = Path(row["raw_to_fused_path"])
    check(public_mapping, row["raw_to_fused_sha256"])
    with np.load(public_mapping, allow_pickle=False) as aligned:
        np.testing.assert_array_equal(aligned["vertex_index"], graph["vertex_index"])
        np.testing.assert_array_equal(aligned["raw_to_fused"], mapping)
    if mapping.shape != raw["frame"].shape or (mapping < 0).any() or (mapping >= len(graph["xyz_mm"])).any():
        raise ValueError("Reference ray mapping does not match the measured cloud")
    provenance = {"map": mapping, "frame": raw["frame"], "lane": raw["lane"]}
    record["xyz"] = graph["xyz_mm"]
    truth, parts, unknown = references(record, provenance, read_json(V8))
    if "instance_identity_uncertain" in record and np.any(record["instance_identity_uncertain"] & (truth >= 0)):
        raise ValueError("Uncertain reference leaked into a qualified instance")
    return {"case": sid, "anatomy": sid, "role": role, "xyz": graph["xyz_mm"],
            "vertex_index": graph["vertex_index"], "truth": truth, "references": parts, "unknown": unknown,
            "reference_path": str(src), "reference_sha256": source["references_sha256"]}


def training_data(sid, graph, scene):
    owner = load_owner(scene)
    labels = supervise(graph, scene, owner)
    audit = labels["audit"]
    audit.update({"complete_qualified_instance_points": int((scene["truth"] >= 0).sum()),
                  "reliable_vertebral_ownership_points": int((owner > 0).sum()),
                  "reference_sha256": scene["reference_sha256"]})
    return {**labels, "features": graph["features"],
            "part": graph["node_part"][graph["edge"][:, 0]], "case": sid}


def subset_audit(data, ids):
    audits = {sid: data[sid]["audit"] for sid in ids}
    totals = {}
    for part in PARTS:
        rows = [r["by_part"][part] for r in audits.values()]
        counts = {key: sum(row[key] for row in rows) for key, value in rows[0].items() if type(value) is int}
        coverage = {key: sum(row[key] > 0 for row in rows) for key in counts}
        totals[part] = {"counts": counts, "anatomies_contributing": coverage}
    return {"cases": list(ids), "per_case": audits, "by_part": totals,
            **{key: sum(a[key] for a in audits.values()) for key in
               ("complete_qualified_instance_points", "reliable_vertebral_ownership_points")}}


def score_case(scene, graph, outputs, operations):
    shared = challenge_pairs(scene["xyz"], scene["references"])
    scores = {arm: evaluate(actor, scene, shared) for arm, actor in outputs.items()}
    return {"anatomy": scene["anatomy"], "role": scene.get("role"),
            "reference_sha256": scene["reference_sha256"], "scores": scores,
            "changes": {arm: v10.changes(scores["B0"], score) for arm, score in scores.items()},
            "action_quality": {arm: v10.action_quality(trace, graph, scene) for arm, trace in operations.items()}}


def ensure_case_seal(source, partition, sources):
    if source["sources"] != sources or source["source_partition_sha256"] != file_sha256(partition):
        raise ValueError("Actor case receipt does not match frozen dependencies and partitions")


def predict_dev_case(out, sid, graph, base, source, models, cfg):
    predictions, actions = store_predictions(out, sid, base, graph, models, cfg)
    source["predictions"].update(predictions)
    source["actions"].update(actions)
    seal(out, sid, source)


def save_training_data(out, cases, subsets, calibration, cfg, policy):
    output = {}
    models = {}
    archived_budget = cfg["training"]
    for name, ids in subsets.items():
        arm = "T" + name[1:]
        examples = [cases[sid] for sid in ids]
        output[arm] = {"training_cases": ids, "seeds": {}, "settings": archived_budget}
        for seed in policy["training_seeds"]:
            settings = {**archived_budget, "seed": seed}
            if seed == policy["principal_seed"]:
                model, metadata = crosscheck(examples, "A4", settings)
                models[arm] = model
            else:
                model, metadata = fit(examples, "A4", settings)
            result = edge_metrics(calibration, [predict(data, model) for data in calibration])
            path = out / "checkpoints" / f"{arm}-seed{seed}.npz"
            output[arm]["seeds"][str(seed)] = {**metadata, "checkpoint_sha256": emit(path, **model),
                                               "checkpoint": str(path), "calibration_edge_metrics": result}
        print("trained scaling", arm, len(ids), flush=True)
    return models, output


def seed_variability(data, ids, out, training, cfg, policy):
    """Score seed replicates on calibration only, with the principal seed fixed in advance."""
    result = {}
    for arm, row in training.items():
        result[arm] = {}
        for seed, model in row["seeds"].items():
            path = Path(model["checkpoint"])
            check(path, model["checkpoint_sha256"])
            weights = npz(path)
            sums = {}
            for sid in ids:
                graph, outputs, _, _ = get_outputs(out, sid, ("B0",))
                scene = target_scene(data, sid, "calibration", graph)
                pairs = challenge_pairs(scene["xyz"], scene["references"])
                refined, _ = v10.compute(graph, outputs["B0"], predict(graph, weights), cfg)
                report = evaluate(refined, scene, pairs)
                sums[sid] = {p: {k: report["groups"][p][k] for k in ("matched_50", "matched_75", "reference")}
                             for p in PARTS}
            paired = np.array([[sum(q[key] for q in row.values()) for key in ("matched_50", "matched_75", "reference")]
                               for row in sums.values()], dtype=float)
            evaluable = paired[:, 2] > 0
            macro = np.mean(paired[evaluable, :2] / paired[evaluable, 2:3], axis=0) if evaluable.any() else [None, None]
            result[arm][seed] = {"calibration_macro_strict": macro[0], "calibration_macro_75": macro[1],
                                 "per_anatomy": sums, "principal": int(seed) == policy["principal_seed"]}
    return result


def pilot_check(data, out, partition, cases, archive_data, cfg):
    if len(cases) != 2:
        raise ValueError("Both sealed fitting pilot anatomies are required")
    encoder = new_encoder(archive_data[0])
    sessions, audits = {}, {}
    for sid in cases:
        path = out / "case_receipts" / f"{sid}.json"
        if not path.exists():
            create_base(data, sid, {"B0": None, **archive_data[5]}, encoder, out, cfg, archive_data, partition)
        graph, actors, operations, source = get_outputs(out, sid, FROZEN_ARMS)
        ensure_case_seal(source, partition, archive_data[4])
        scene = target_scene(data, sid, "fitting", graph)
        sessions[sid] = score_case(scene, graph, actors, operations)
        audits[sid] = training_data(sid, graph, scene)["audit"]
    receipt(out / "pilot_benchmark.json", {"partitions_sha256": file_sha256(partition),
                                          "cases": cases, "arms": FROZEN_ARMS,
                                          "sessions": sessions, "supervision": audits,
                                          "fit_only_pipeline_check": True})


def development(data, out, partition, roles, subsets, bundle, cfg, policy):
    if not roles["calibration"]:
        raise ValueError("Scaling requires a frozen new calibration cohort")
    if (out / "selection.json").exists():
        raise ValueError("Development selection already exists, use a new benchmark directory for a new run")
    sources = bundle[4]
    reference_freeze = data / "privileged" / "reference_policy.json"
    reference_policy = sealed(reference_freeze)
    check(partition, reference_policy["partitions_sha256"])
    historical_folder = bundle[0]["v10"]
    baseline = sealed(out / "legacy_reproduction.json")
    if baseline["sources"] != sources:
        raise ValueError("Run and seal the exact historical baseline replay before fitting")
    frozen_supervision = sealed(historical_folder / "pretraining.json")
    cases = {sid: v10.training_case(historical_folder, sid, frozen_supervision) for sid in FIT}
    for sid in FIT:
        cases[sid]["audit"] = dict(frozen_supervision["graph_audit"][sid]["details"])
        audit = frozen_supervision["graph_audit"][sid]
        cases[sid]["audit"].update({"complete_qualified_instance_points": audit["qualified_instance_points"],
                                    "reliable_vertebral_ownership_points": audit["qualified_lumbar_owner"],
                                    "reference_sha256": audit["reference_sha256"]})
    calibration = []
    development_cases = roles["fitting"] + roles["calibration"]
    for role in ("fitting", "calibration"):
        for sid in roles[role]:
            graph, _, _, source = get_outputs(out, sid, FROZEN_ARMS)
            ensure_case_seal(source, partition, sources)
            scene = target_scene(data, sid, role, graph)
            labeled = training_data(sid, graph, scene)
            if role == "fitting":
                cases[sid] = labeled
            else:
                calibration.append(labeled)
    audit = {name: subset_audit(cases, ids) for name, ids in subsets.items()}
    receipt(out / "hard_supervision.json", audit)
    models, training = save_training_data(out, cases, subsets, calibration, cfg, policy)
    variability = seed_variability(data, roles["calibration"], out, training, cfg, policy)
    original_a4 = bundle[5]["B2"]
    rerun_a4 = models["T8"]
    comparisons = {key: {"exact": bool(np.array_equal(rerun_a4[key], original_a4[key])),
                         "max_abs_delta": float(np.max(np.abs(rerun_a4[key] - original_a4[key])))}
                   for key in ("mean", "scale", "coefficient")}
    receipt(out / "training.json", {"experiments": training, "seed_variability": variability,
                                     "principal_T8_vs_archived_A4": comparisons,
                                     "principal_seed": policy["principal_seed"], "sources": sources,
                                     "partition_sha256": file_sha256(partition),
                                     "graph_protocol_sha256": file_sha256(v10.PROTOCOL),
                                     "benchmark_policy_sha256": file_sha256(POLICY)})
    for sid in development_cases:
        graph, current, _, source = get_outputs(out, sid, FROZEN_ARMS)
        predict_dev_case(out, sid, graph, current["B0"], source, models, cfg)
    selected_arms = (*FROZEN_ARMS, *models)
    evidence = {}
    for role in ("fitting", "calibration"):
        sessions = {}
        for sid in roles[role]:
            graph, outputs, operations, _ = get_outputs(out, sid, selected_arms)
            scene = target_scene(data, sid, role, graph)
            sessions[sid] = score_case(scene, graph, outputs, operations)
        if sessions:
            report = cohort_metrics(sessions, selected_arms, policy)
            evidence[role] = sessions
            receipt(out / f"{role}.json", {"sessions": sessions, "metrics": report, "arms": selected_arms})
    selection = calibration_selection(evidence["calibration"], selected_arms, policy)
    loo = {sid: calibration_selection({other: row for other, row in evidence["calibration"].items()
                                        if other != sid}, selected_arms, policy)["selected"]
           for sid in roles["calibration"]} if len(roles["calibration"]) > 1 else {}
    frozen_comparison = calibration_selection(evidence["calibration"], FROZEN_ARMS, policy)
    legacy = baseline["sessions"]["s1365"]
    receipt(out / "selection.json", {**selection, "leave_one_anatomy_out": loo,
                                      "frozen_only_selection": frozen_comparison,
                                      "archived_s1365_selected": baseline["archived_selection"],
                                      "archived_s1365_B2_excess_SP_merges":
                                          legacy["scores"]["B2"]["groups"]["SP"]["merged"]
                                          - legacy["scores"]["B0"]["groups"]["SP"]["merged"],
                                      "arms": selected_arms, "sources": sources,
                                      "partition_sha256": file_sha256(partition),
                                      "reference_policy_sha256": file_sha256(reference_freeze),
                                      "calibration_sha256": file_sha256(out / "calibration.json"),
                                      "training_sha256": file_sha256(out / "training.json"),
                                      "benchmark_policy_sha256": file_sha256(POLICY),
                                      "graph_protocol_sha256": file_sha256(v10.PROTOCOL)})
    print("new calibration selected", selection["selected"], flush=True)


def selected_models(out, partition, archive_data):
    plan = sealed(out / "selection.json")
    check(partition, plan["partition_sha256"])
    check(out / "calibration.json", plan["calibration_sha256"])
    check(out / "training.json", plan["training_sha256"])
    check(POLICY, plan["benchmark_policy_sha256"])
    check(v10.PROTOCOL, plan["graph_protocol_sha256"])
    if plan["sources"] != archive_data[4]:
        raise ValueError("Dependencies disagree with the calibration freeze")
    training = sealed(out / "training.json")
    models = {"B0": None, **archive_data[5]}
    for arm, result in training["experiments"].items():
        saved = result["seeds"][str(training["principal_seed"])]
        path = Path(saved["checkpoint"])
        check(path, saved["checkpoint_sha256"])
        models[arm] = npz(path)
    if set(models) != set(plan["arms"]):
        raise ValueError("Actor set differs from the calibration freeze")
    return plan, models


def held_predict(data, out, partition, roles, archive_data, cfg):
    if not roles["held"]:
        raise ValueError("No held anatomies are authorized")
    if (out / "freeze.json").exists():
        raise ValueError("Held actor predictions are already frozen")
    plan, models = selected_models(out, partition, archive_data)
    runtime = new_encoder(archive_data[0])
    predictions, actions = {}, {}
    receipts, graphs = {}, {}
    for sid in roles["held"]:
        create_base(data, sid, models, runtime, out, cfg, archive_data, partition)
        path = out / "case_receipts" / f"{sid}.json"
        _, actors, _, source = get_outputs(out, sid, plan["arms"])
        ensure_case_seal(source, partition, archive_data[4])
        receipts[sid] = file_sha256(path)
        graphs[sid] = source["graph_sha256"]
        for arm in predictions.keys() | actors.keys():
            predictions.setdefault(arm, {})[sid] = source["predictions"][arm]
            actions.setdefault(arm, {})[sid] = source["actions"][arm]
    receipt(out / "freeze.json", {"arms": plan["arms"], "selected": plan["selected"], "predictions": predictions,
                                   "actions": actions, "graphs": graphs, "case_receipts": receipts,
                                   "authorized_held_anatomies": roles["held"],
                                   "partition_sha256": file_sha256(partition),
                                   "selection_sha256": file_sha256(out / "selection.json")})


def held_score(data, out, partition, roles, policy):
    freeze = sealed(out / "freeze.json")
    check(partition, freeze["partition_sha256"])
    check(out / "selection.json", freeze["selection_sha256"])
    selection = sealed(out / "selection.json")
    check(data / "privileged" / "reference_policy.json", selection["reference_policy_sha256"])
    if tuple(freeze["authorized_held_anatomies"]) != roles["held"] or set(freeze["graphs"]) != set(roles["held"]):
        raise ValueError("Held predictions must include the complete sealed cohort")
    if any(set(freeze["predictions"][arm]) != set(roles["held"]) for arm in freeze["arms"]):
        raise ValueError("Each frozen arm must cover the complete held cohort")
    # Validate every prediction before opening even the first held reference.
    for sid in roles["held"]:
        _, _, _, source = get_outputs(out, sid, freeze["arms"], freeze["case_receipts"][sid])
        if source["graph_sha256"] != freeze["graphs"][sid] or any(
                source["predictions"][a] != freeze["predictions"][a][sid] or
                source["actions"][a] != freeze["actions"][a][sid] for a in freeze["arms"]):
            raise ValueError("Actor paths or digests changed after selection")
    sessions = {}
    for sid in roles["held"]:
        graph, actors, operations, source = get_outputs(out, sid, freeze["arms"], freeze["case_receipts"][sid])
        scene = target_scene(data, sid, "held", graph, held_seal=freeze)
        sessions[sid] = score_case(scene, graph, actors, operations)
        sessions[sid]["vertices"] = source["vertices"]
    metrics = cohort_metrics(sessions, tuple(freeze["arms"]), policy)
    receipt(out / "evaluation.json", {"selected": freeze["selected"], "arms": freeze["arms"], "sessions": sessions,
                                       "metrics": metrics, "actor_freeze_sha256": file_sha256(out / "freeze.json"),
                                       "partition_sha256": file_sha256(partition),
                                       "missing_actor_anatomies": [], "missing_reference_anatomies": [],
                                       "anatomy_bootstrap": {"draws": policy["bootstrap_draws"],
                                                             "seed": policy["bootstrap_seed"]}})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("baseline", "base", "pilot", "development", "held", "score"))
    parser.add_argument("artifact_root", type=Path)
    parser.add_argument("data", type=Path)
    parser.add_argument("--case", nargs="+")
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    out = args.data / "benchmark"
    out.mkdir(parents=True, exist_ok=True)
    cfg, policy = read_json(v10.PROTOCOL), read_json(POLICY)
    if args.phase == "baseline":
        legacy_benchmark(args.artifact_root, out, archive(args.artifact_root), cfg)
        return
    partition = args.data / "partitions.json"
    roles, subsets = load_partitions(partition)
    if args.phase == "score":
        held_score(args.data, out, partition, roles, policy)
        return
    import torch

    torch.set_num_threads(args.threads)
    bundle = archive(args.artifact_root)
    if args.phase == "base":
        allowed = roles["fitting"] + roles["calibration"]
        cases = tuple(args.case) if args.case else allowed
        if not set(cases).issubset(allowed):
            raise PermissionError("Development actor inference cannot open a held or reserved case")
        model = new_encoder(bundle[0])
        for sid in cases:
            create_base(args.data, sid, {"B0": None, **bundle[5]}, model, out, cfg, bundle, partition)
    elif args.phase == "pilot":
        pilot_check(args.data, out, partition, roles["fitting"][:2], bundle, cfg)
    elif args.phase == "development":
        development(args.data, out, partition, roles, subsets, bundle, cfg, policy)
    elif args.phase == "held":
        held_predict(args.data, out, partition, roles, bundle, cfg)


if __name__ == "__main__":
    main()
