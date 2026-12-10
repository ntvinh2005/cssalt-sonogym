"""Staged relative-level graph study on sealed anatomical inventories."""

import argparse
from pathlib import Path

import numpy as np

from run_stage1_confirmation import file_sha256, read_json
from .stage1_landmark_v6_data import check, sealed
from .stage1_landmark_v81_data import receipt
from .stage1_landmark_v134b_priors import qualified_owners
from .stage1_landmark_v138_graph import cohorts, items
from .stage1_landmark_v151 import EXPECTED, STAGES, load_actor, load_stage, score_case
from .stage1_landmark_v153 import V152, inputs
from .stage1_landmark_v153_evaluate import count, point_counts, replay_detector
from .stage1_landmark_v160_graph import edges, integrate_offsets, oracle_relations, translations
from .stage1_transition_v152_evaluate import AXIS
from .stage1_transition_v155 import hypotheses, source_case

SPEC = Path("experiments/multi_anatomy/stage1_model_b_v16_0/protocol.json")
V155 = "stage1-model-b-v15-5-20261210"
B1 = ("A1", "V15.3/ideal/G2-control")
CASES = {"s1123", "s1372", "s1405", "s1233", "s1391", "s0344", "s0703", "s1379"}


def context(root, stage):
    state = load_stage(root, stage)
    union = root/V155/"anonymous"/stage
    seal = sealed(union/"seal.json")
    check(root/V155/"protocol.json", seal["protocol_sha256"])
    archive, _, _ = cohorts(root)
    return state, union, seal, archive


def c1_region(root, sid, stage):
    if stage != "fold-1":
        return None
    release = root/V152
    seal = sealed(release/"integration_freeze.json")
    p = release/"actor"/f"{sid}.json"
    check(p, seal["cases"][sid])
    center = sealed(p)["arms"]["C1"]["measurement"].get("center_mm")
    if center is None:
        return None
    p = release/"policy.json"
    check(p, sealed(release/"inference_freeze.json")["policy_sha256"])
    return np.asarray(center)*AXIS, np.asarray(sealed(p)["fitting_extent_robot_mm"])


def correct(result):
    return result["score"]["domains"]["target_semantic"]["correct"]


def oracle_stage(root, out, stage, plan):
    state, union, seal, archive = context(root, stage)
    role, _, _, _, setup, ctx, _, _ = state
    prepared = {}
    folder = out/"graph"/stage
    for sid in ctx["validation"]:
        n, _, _, _, _ = inputs(root, sid, state)
        graph = edges(n.by_id, n.prior["spacing"], plan)
        p = folder/f"{sid}.json"
        receipt(p, {"nodes": n.rows, "edges": graph})
        prepared[sid] = file_sha256(p)
        n.clear()
    receipt(folder/"seal.json", {"anatomies": prepared, "protocol": file_sha256(out/"protocol.json")})

    cases = {}
    for sid, _, _, _, args in items(root, archive, role, ctx["validation"]):
        n, pool, _, anchors, _ = inputs(root, sid, state)
        archived = source_case(union, sid, seal)
        rows = hypotheses(archived["candidates"])
        graph = source_case(folder, sid, {"anatomies": prepared})["edges"]
        loaded = load_actor(root, sid, state)
        actor, ref, mask, evaluate = score_case(root, sid, state, loaded, args)
        initial, _ = evaluate(None)
        counts = point_counts(actor, ref, mask)
        owners = qualified_owners(actor, n.rows, ref)
        relations = oracle_relations(graph, owners)
        relative = integrate_offsets(relations)
        ideal = {}
        measured = {}
        detector = {}
        details = []
        landmark = c1_region(root, sid, stage)
        for component in relative:
            i, slot = component[0]
            start = owners[i]-slot
            ideal.update({j: r+start for j, r in component})
            choices, sacrum = translations(component, n, anchors, plan)
            enhanced, c1 = translations(component, n, anchors, plan, landmark, ctx["offsets"])
            for choice in choices:
                if choice["start"] == sacrum:
                    measured.update(choice["labels"])
            for choice in enhanced:
                if choice["start"] == c1:
                    detector.update(choice["labels"])
            details.append({"relative": component, "measured_start": sacrum, "c1_start": c1,
                            "ideal_start": start, "choices": enhanced})
        if any(owners[i] != lev for i, lev in ideal.items()):
            raise ValueError(f"{sid}: oracle relative relations disagree with qualified ownership")
        utilities = [count(row["completed"], counts) for row in rows]
        baseline = max((count(h["completed"], counts) for h in pool), default=0)
        search = max((utilities[i] for src in B1 for i in archived["source_indices"][src]), default=0)
        best = max(utilities, default=0)
        raw = max((count(h["labels"], counts) for h in pool), default=0)
        cases[sid] = {"original": correct(initial), "qualified": int(mask.target.sum()), "raw_a1": raw,
                      "a1_pool": baseline, "expanded_control": search, "union": best,
                      "perfect": int(mask.mask.sum()), "nodes": len(n.rows), "edges": len(graph),
                      "qualified_nodes": len(owners), "qualified_edges": len(relations),
                      "signed_support": np.bincount(np.asarray(list(relations.values()), int)+4, minlength=9),
                      "components": len(relative), "unresolved": len(n.rows)-len(ideal),
                      "measured": count(measured, counts), "c1": count(detector, counts),
                      "c1_available": landmark is not None, "ideal": count(ideal, counts),
                      "relative_gap_from_unavailable": int(mask.mask.sum())-count(ideal, counts),
                      "components_evaluator": details if sid in CASES else None}
        if sid in CASES:
            p = out/"oracle_maps_evaluator"/f"{sid}.npz"
            p.parent.mkdir(parents=True, exist_ok=True)
            def encode(labels):
                return np.asarray([labels.get(i, 0) for i in actor["membership"]], dtype=np.int8)
            np.savez_compressed(p, xyz_mm=actor["xyz_mm"], vertex_index=actor["vertex_index"],
                                membership=actor["membership"], A1=evaluate(None)[1],
                                measured=encode(measured), C1=encode(detector), ideal=encode(ideal))
        n.clear()
        print("Oracle", stage, sid, cases[sid]["ideal"], best, flush=True)
    receipt(out/"oracle_evaluator"/f"{stage}.json", cases)


def oracle_gate(root, out, plan):
    totals = {}
    development = {}
    for role, group in (("D28", STAGES[:4]), ("calibration", STAGES[4:5]), ("retrospective", STAGES[5:])):
        if not all((out/"oracle_evaluator"/f"{stage}.sha256").exists() for stage in group):
            continue
        rows = {sid: r for stage in group for sid, r in sealed(out/"oracle_evaluator"/f"{stage}.json").items()}
        fields = ("original", "qualified", "a1_pool", "perfect", "expanded_control", "union", "ideal", "measured", "c1")
        totals[role] = {k: sum(r[k] for r in rows.values()) for k in fields}
        if tuple(totals[role][k] for k in fields[:4]) != EXPECTED[role]:
            raise ValueError(f"{role}: archived baseline or evaluation domain differs")
        if role == "D28":
            development = rows
    gains = {sid: r["ideal"]-r["union"] for sid, r in development.items()}
    positive = {sid: d for sid, d in gains.items() if d > 0}
    go = sum(positive.values()) >= plan["oracle_minimum_d28_points"] and len(positive) >= plan["minimum_improved_anatomies"]
    result = {"go": go, "additional_points_if_augmented": sum(positive.values()), "positive_cases": positive,
              "totals": totals, "protocol_sha256": file_sha256(out/"protocol.json")}
    receipt(out/"oracle_gate.json", result)
    print(result, flush=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("out", type=Path)
    cli.add_argument("action", choices=("protocol", "oracle", "gate", "replay"))
    cli.add_argument("--stage", choices=STAGES)
    a = cli.parse_args()
    plan = read_json(SPEC)
    if a.action == "protocol":
        receipt(a.out/"protocol.json", plan)
        return
    if sealed(a.out/"protocol.json") != plan:
        raise ValueError("Protocol differs from sealed settings")
    if a.action == "oracle":
        oracle_stage(a.root, a.out, a.stage, plan)
    elif a.action == "gate":
        oracle_gate(a.root, a.out, plan)
    elif a.action == "replay":
        replay_detector(a.root, a.out)


if __name__ == "__main__":
    main()
