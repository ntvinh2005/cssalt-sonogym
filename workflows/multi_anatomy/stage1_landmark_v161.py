"""Run the V16.1 oracle studies on sealed measurement and evaluator archives."""

import argparse
from pathlib import Path

import numpy as np

from run_stage1_confirmation import file_sha256, read_json
from .stage1_landmark_v6_data import check, sealed
from .stage1_landmark_v81_data import receipt
from .stage1_landmark_v134b_priors import qualified_owners
from .stage1_landmark_v138_graph import items
from .stage1_landmark_v151 import STAGES, load_actor, score_case
from .stage1_landmark_v153 import inputs
from .stage1_landmark_v153_evaluate import point_counts, replay_detector
from .stage1_landmark_v160 import CASES, V155, c1_region, context, correct
from .stage1_landmark_v161_graph import ARMS, oracle_maps, oracle_metrics, stats, topology
from .stage1_transition_v155 import source_case

SPEC = Path("experiments/multi_anatomy/stage1_model_b_v16_1/protocol.json")
V160 = "stage1-model-b-v16-0-20261210"
V144 = "stage1-model-b-v14-3-v14-4-20261208"
V145 = "stage1-model-b-v14-5-20261208"
V150 = "stage1-model-b-v15-0-20261209"
REVIEW = CASES | {"s0727", "s1395"}


def graph_stage(root, out, stage, plan):
    baseline = sealed(root/V160/"protocol.json")
    state, _, _, archive = context(root, stage)
    role, _, _, _, _, ctx, _, _ = state
    previous = root/V160/"graph"/stage
    archived = sealed(root/V160/"oracle_evaluator"/f"{stage}.json")
    folder = out/"graph_actor"/stage
    seals = {}
    for sid in ctx["validation"]:
        n, *_ = inputs(root, sid, state)
        graphs = {method: topology(n.by_id, n.prior["spacing"], plan, baseline, method) for method in ARMS}
        reference = source_case(previous, sid, sealed(previous/"seal.json"))
        if [list(e) for e in graphs["E0"]] != reference["edges"]:
            raise ValueError(f"{sid}: E0 changed the actor edge inventory")
        p = folder/f"{sid}.json"
        receipt(p, {"graphs": graphs, "nodes": reference["nodes"]})
        seals[sid] = file_sha256(p)
        n.clear()
    receipt(folder/"seal.json", {"anatomies": seals, "protocol_sha256": file_sha256(out/"protocol.json")})
    results = {}
    originals = sealed(root/V155/"evaluation"/f"{stage}.json")
    for sid, _, _, _, args in items(root, archive, role, ctx["validation"]):
        n, _, _, anchors, _ = inputs(root, sid, state)
        loaded = load_actor(root, sid, state)
        actor, ref, mask, evaluate = score_case(root, sid, state, loaded, args)
        initial, level = evaluate(None)
        counts = point_counts(actor, ref, mask)
        old = archived[sid]
        owners = qualified_owners(actor, n.rows, ref)
        weights = {i: int(counts[i][j]) for i, j in owners.items()}
        mass = {i: row["point_count"] for i, row in n.by_id.items()}
        c1 = c1_region(root, sid, stage)
        card = source_case(folder, sid, {"anatomies": seals})
        qualified = int(mask.target.sum())
        perfect = int(mask.mask.sum())
        if (correct(initial), qualified, perfect, originals[sid]["best_union"]) != (
                old["original"], old["qualified"], old["perfect"], old["union"]):
            raise ValueError(f"{sid}: archive comparison differs")
        schools = {}
        full = {"vertex_index": actor["vertex_index"], "xyz": actor["xyz_mm"], "membership": actor["membership"], "A1": level}
        for method, edges in card["graphs"].items():
            relative, info = stats(n.by_id, [tuple(e) for e in edges], owners, weights, mass)
            maps, diagnostic = oracle_maps(relative, owners, n, anchors, baseline, c1, ctx["offsets"])
            metrics = oracle_metrics(maps, counts, qualified, old["union"], perfect)
            if method == "E0":
                expected = {m: old[k] for m, k in (("ideal","ideal"), ("sacrum","measured"), ("c1","c1"))}
                if {m: r["correct"] for m, r in metrics.items()} != expected:
                    raise ValueError(f"{sid}: E0 numbering oracle differs from V16.0")
            schools[method] = {"connectivity": info, "oracle": metrics, "components": diagnostic}
            if sid in REVIEW:
                for name, labels in maps.items():
                    full[f"{method}_{name}"] = np.array([labels.get(i, 0) for i in actor["membership"]], dtype=np.int8)
        results[sid] = {"cohort": role, "qualified": qualified, "a1": correct(initial), "union": old["union"],
                        "perfect": perfect, "options": schools, "c1_available": c1 is not None}
        if sid in REVIEW:
            p = out/"graph_maps_evaluator"/f"{sid}.npz"
            p.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(p, **full)
        n.clear()
        print("Graph", stage, sid, [v["oracle"]["ideal"]["correct"] for v in schools.values()], flush=True)
    receipt(out/"graph_evaluator"/f"{stage}.json", results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("action", choices=("protocol", "graph", "replay", "geometry", "matched"))
    parser.add_argument("--stage", choices=STAGES)
    a = parser.parse_args()
    plan = read_json(SPEC)
    p = a.out/"protocol.json"
    if a.action == "protocol":
        if not p.exists():
            receipt(p, plan)
    if sealed(p) != plan:
        raise ValueError("Protocol differs from sealed settings")
    if a.action == "graph":
        graph_stage(a.root, a.out, a.stage, plan)
    elif a.action == "replay":
        replay_detector(a.root, a.out)
    elif a.action == "geometry":
        from .stage1_landmark_v161_geometry import geometry_stage
        geometry_stage(a.root, a.out, a.stage, plan)
    elif a.action == "matched":
        from .stage1_landmark_v161_matched import matched_stage
        matched_stage(a.root, a.out, a.stage)


if __name__ == "__main__":
    main()
