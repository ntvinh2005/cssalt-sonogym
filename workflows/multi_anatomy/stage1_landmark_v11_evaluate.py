"""Score the fixed G0 partitions and audit what each representation changed."""

from collections import Counter
from math import ceil
from pathlib import Path

import numpy as np

from run_stage1_confirmation import file_sha256, read_json
from .stage1_landmark_v5_model import confusion, metrics
from .stage1_landmark_v6_data import check, sealed
from .stage1_landmark_v81_data import receipt
from .stage1_landmark_v8_evaluation import PARTS
from .stage1_landmark_v9_data import FIT
from .stage1_landmark_v9_evaluate import challenge_pairs
from .stage1_landmark_v91_audit import center_diagnostics, held_reference_queries
from .stage1_landmark_v92_evaluate import npz, semantic_metrics
from .stage1_landmark_v10_evaluate import changes, evaluate as score_instances
from .stage1_landmark_v101_metrics import BURDEN, cohort_metrics
from .stage1_landmark_v11_data import ARMS, PROTOCOL, V91, actor, other_reference, sources, study, targets


def output(out, freeze, arm, sid):
    path = out / "predictions" / arm / f"{sid}.npz"
    check(path, freeze["predictions"][arm][sid])
    return npz(path)


def verified_frozen_predictions(out, split):
    freeze = sealed(out / "prediction_freeze.json")
    check(PROTOCOL, split["protocol_sha256"])
    check(V91, freeze["decoder_sha256"])
    check(out / "checkpoint_freeze.json", freeze["checkpoint_freeze_sha256"])
    check(Path(__file__), sealed(out / "checkpoint_freeze.json")["evaluation_code_sha256"])
    check(out / "split.json", freeze["split_sha256"])
    cases = set(split["training"] + split["internal_test"])
    if (set(freeze["predictions"]) != set(ARMS) or freeze["internal_test_references_loaded"]
            or any(set(freeze["predictions"][arm]) != cases for arm in ARMS)):
        raise ValueError("Complete frozen predictions are required before scoring")
    return freeze


def assess_gate(summary, cfg, arms=ARMS, *, compare_separate=True):
    """Evaluate the protocol guards using only the predeclared internal test."""
    parts = summary["summary"]
    results = {}
    separate, joint = arms[-2:]
    for arm in arms[1:]:
        fails, improved = [], []
        for key in ("strict", "coverage_75"):
            if parts["overall"][arm][key]["matched"] < parts["overall"]["B0"][key]["matched"]:
                fails.append(f"overall:{key}:lower_than_B0")
            if (compare_separate and arm == joint
                    and parts["overall"][arm][key]["matched"] < parts["overall"][separate][key]["matched"]):
                fails.append(f"overall:{key}:lower_than_{separate}")
        if parts["TP"][arm]["strict"]["matched"] < parts["TP"]["B0"]["strict"]["matched"]:
            fails.append("TP:strict:lower_than_B0")
        for part in PARTS:
            base, current = parts[part]["B0"], parts[part][arm]
            before, after = base["counts"], current["counts"]
            slack = max(cfg["unsupported_absolute_slack"], ceil(cfg["unsupported_relative_slack"] * before["unsupported"]))
            if after["unsupported"] - before["unsupported"] > slack:
                fails.append(f"{part}:unsupported_clusters")
            if part == "TP":
                continue
            for key in BURDEN:
                if after[key] > before[key]:
                    fails.append(f"{part}:{key}:higher_than_B0")
                if after[key] < before[key]:
                    improved.append(f"{part}:{key}:lower_than_B0")
            for key in ("strict", "coverage_75"):
                if current[key]["matched"] > base[key]["matched"]:
                    improved.append(f"{part}:{key}:higher_than_B0")
        if not improved:
            fails.append("SAP_SP:no_demonstrated_gain")
        results[arm] = {"passed": not fails, "failures": fails, "documented_improvements": improved}
    safe = [arm for arm in reversed(arms[1:-1]) if results[arm]["passed"]]
    selected = joint if results[joint]["passed"] else max(
        safe, key=lambda arm: (parts["overall"][arm]["strict"]["matched"], parts["overall"][arm]["coverage_75"]["matched"]),
        default="B0")
    return {"results": results, "visualization": selected != "B0", "selected": selected}


def semantic_score(semantic, expanded, native, prediction, eligible):
    rows = semantic_metrics(expanded, prediction, native, eligible)
    original = metrics(confusion(semantic, prediction, 4))
    return {"four_class": original, "with_qualified_other": rows,
            "decoder_routed_measured": int(eligible.sum()), "measured": len(eligible)}


def failure_details(score, predicted, scene, centers):
    center_found = {r["identity"]: r["matched"] for c in centers.values() for r in c["references"]}
    by_identity = []
    for ref, result in zip(scene["references"], score["references"]):
        if not result["eligible"] or result["matched_cluster"] is not None:
            continue
        at, label = ref["vertices"], ref["part"]
        correct = predicted["semantic"][at] == label
        routed = correct & predicted["decoder_eligible"][at]
        merged = any(score["clusters"][r["cluster"]]["merged"] for r in result["fragments"])
        fragmented = len(result["fragments"]) > 1
        if correct.sum() < .5 * len(at):
            reason = "incorrect_semantic_class"
        elif routed.sum() < .5 * len(at):
            reason = "semantic_confidence_rejection"
        elif merged:
            reason = "substantial_merge"
        elif fragmented:
            reason = "substantial_fragmentation"
        elif not center_found[ref["identity"]]:
            reason = "accepted_center_not_matched_in_measured_space"
        else:
            reason = "assignment_or_qualified_purity"
        by_identity.append({"identity": ref["identity"], "reason": reason, "qualified_points": len(at),
                            "correct_semantic_points": int(correct.sum()), "correct_routed_points": int(routed.sum()),
                            "accepted_center_matched": center_found[ref["identity"]],
                            "substantial_merge": merged, "substantial_fragmentation": fragmented,
                            "largest_cluster_points": result["best_cluster_points"]})
    return by_identity


def evaluate(data, out):
    split = sealed(out / "split.json")
    freeze = verified_frozen_predictions(out, split)
    cfg, bundle = read_json(PROTOCOL), sources(data)
    sessions, all_semantic, centers = {}, {}, {}
    for role in ("training", "internal_test"):
        sem_cache = {arm: [] for arm in ARMS}
        for sid in split[role]:
            _, public = actor(data, bundle, sid)
            outputs = {arm: output(out, freeze, arm, sid) for arm in ARMS}
            for arr in outputs.values():
                np.testing.assert_array_equal(arr["xyz_mm"], public["xyz"])
                np.testing.assert_array_equal(arr["vertex_index"], public["vertex_index"])
            ref = targets(data, bundle, public, split, freeze)
            if (int((ref["truth"] >= 0).sum()) != split["cases"][sid]["complete_instances"]
                    or ref["reliable_lumbar_owners"] != split["cases"][sid]["lumbar_owners"]):
                raise ValueError("Decoded reference totals differ from the frozen data")
            reft = other_reference(data, bundle, public)
            cases = ref["references"]
            scene = {**public, **ref}
            pairs = challenge_pairs(public["xyz"], cases)
            scores, diagnostics, semantics, failures = {}, {}, {}, {}
            for arm, arr in outputs.items():
                scores[arm] = score_instances(arr, scene, pairs)
                fields = (ref["semantic_target"], reft["expanded_target"], reft["source_native"],
                          arr["semantic"], arr["decoder_eligible"])
                semantics[arm] = semantic_score(*fields)
                sem_cache[arm].append(fields)
                details = center_diagnostics(public["xyz"], arr["semantic"], arr["membership"], arr["centers_xyz_mm"],
                                             arr["center_part"], arr["center_instance_id"], cases, arr["probability"])
                diagnostic = held_reference_queries(arr["embedding"], arr["semantic"], arr["probability"], cases)
                failures[arm] = failure_details(scores[arm], arr, scene, details)
                diagnostics[arm] = {"measured_center_match": details, "reference_assisted_embedding": diagnostic}
            transitions = {f"{b}-{a}": changes(scores[a], scores[b]) for a, b in
                           (("B0", "B1"), ("B1", "B2"), ("B2", "J1"), ("B0", "J1"), ("B0", "B2"))}
            unavailable = {} if sid in FIT else study(data, sid)["identity_observability_diagnostic"]
            sessions[sid] = {"anatomy": sid, "role": role, "measured_vertices": len(public["xyz"]),
                             "scores": scores, "semantic": semantics, "failures": failures,
                             "changes": transitions, "observability": unavailable}
            centers[sid] = diagnostics
        all_semantic[role] = {arm: semantic_score(*(np.concatenate(x) for x in zip(*rows)))
                              for arm, rows in sem_cache.items()}
    metrics_policy = {"bootstrap_draws": 10000, "bootstrap_seed": cfg["seed"]}
    metrics_ = {role: cohort_metrics({sid: sessions[sid] for sid in split[role]}, ARMS, metrics_policy)
                for role in ("training", "internal_test")}
    decision = assess_gate(metrics_["internal_test"], cfg)
    failure_counts = {arm: dict(Counter(row["reason"] for sid in split["internal_test"]
                                       for row in sessions[sid]["failures"][arm])) for arm in ARMS}
    receipt(out / "evaluation.json", {"arms": ARMS, "sessions": sessions, "metrics": metrics_, "semantics": all_semantic,
            "failure_counts": failure_counts, "gate": decision, "selected": decision["selected"],
            "prediction_freeze_sha256": file_sha256(out / "prediction_freeze.json")})
    receipt(out / "center_diagnostics.json", {"sessions": centers,
            "prediction_freeze_sha256": file_sha256(out / "prediction_freeze.json"), "evaluator_only": True})
    print("selection", decision, flush=True)
