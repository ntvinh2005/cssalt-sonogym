"""Reproduce the frozen comparative domain before scoring V16.2."""

import argparse
from pathlib import Path

import numpy as np

from run_stage1_confirmation import file_sha256
from .stage1_landmark_v6_data import check, sealed
from .stage1_landmark_v81_data import receipt
from .stage1_landmark_v92_evaluate import npz
from .stage1_landmark_v134b_priors import qualified_owners
from .stage1_landmark_v138_graph import items
from .stage1_landmark_v151 import STAGES, load_actor, score_case
from .stage1_landmark_v153 import inputs
from .stage1_landmark_v153_evaluate import count, point_counts
from .stage1_landmark_v160 import V155, c1_region, context, correct
from .stage1_landmark_v161 import V160
from .stage1_landmark_v161_graph import oracle_maps, oracle_metrics, stats, topology
from .stage1_transition_v155 import hypotheses, source_case

V161 = "stage1-model-b-v16-1-20261210"
FIT_STAGES = STAGES[:4]
BASE_COUNTS = {"D28": (30353,34023,32438,31530,32779,32692),
               "calibration": (5928,6268,5930,5913,5913,5983),
               "retrospective": (11609,14083,12277,12432,12432,12975)}


def reproduce(root, out, stage):
    graph_plan = sealed(root/V161/"protocol.json")
    prior = sealed(root/V160/"protocol.json")
    state, union, seal, archive = context(root, stage)
    role, _, _, _, _, ctx, _, _ = state
    graph_folder = root/V161/"graph_actor"/stage
    graph_seal = sealed(graph_folder/"seal.json")
    check(root/V161/"protocol.json", graph_seal["protocol_sha256"])
    archived = sealed(root/V161/"graph_evaluator"/f"{stage}.json")
    results = {}
    for sid, _, _, _, args in items(root, archive, role, ctx["validation"]):
        n, _, _, anchors, _ = inputs(root,sid,state)
        freeze = source_case(graph_folder, sid, graph_seal)
        graph = topology(n.by_id, n.prior["spacing"], graph_plan, prior, "E2")
        if [list(x) for x in graph] != freeze["graphs"]["E2"] or set(n.by_id) != {r["id"] for r in freeze["nodes"]}:
            raise ValueError(f"{sid}: measured graph differs")
        loaded = load_actor(root,sid,state)
        actor, ref, mask, evaluate = score_case(root,sid,state,loaded,args)
        initial, level = evaluate(None)
        p = root/V161/"geometry_maps_evaluator"/f"{sid}.npz"
        check(p,sealed(p.with_suffix(".json"))["sha256"])
        previous = npz(p)
        for a,b in ((actor["vertex_index"],previous["vertex_index"]), (level,previous["A1"]),
                    (actor["xyz_mm"],previous["xyz_mm"]), (actor["membership"],previous["membership"]),
                    (mask.target,previous["qualified"])):
            np.testing.assert_array_equal(a,b)
        counts = point_counts(actor,ref,mask)
        rows = hypotheses(source_case(union,sid,seal)["candidates"])
        ceiling = max((count(h["completed"],counts) for h in rows),default=0)
        owners = qualified_owners(actor,n.rows,ref)
        rel, d = stats(n.by_id, graph, owners, {i:int(counts[i][v]) for i,v in owners.items()},
                       {i:r["point_count"] for i,r in n.by_id.items()})
        maps, _ = oracle_maps(rel,owners,n,anchors,prior,c1_region(root,sid,stage),ctx["offsets"])
        metrics = oracle_metrics(maps,counts,int(mask.target.sum()),ceiling,int(mask.mask.sum()))
        previous = archived[sid]
        if (correct(initial),int(mask.target.sum()),ceiling) != (
                previous["a1"],previous["qualified"],previous["union"]) or metrics != previous["options"]["E2"]["oracle"]:
            raise ValueError(f"{sid}: sealed E2 or A1 evaluation differs")
        results[sid] = {"cohort":role, "points": [correct(initial),int(mask.target.sum()),ceiling,
                        metrics["sacrum"]["correct"],metrics["ideal"]["correct"],
                        max(ceiling,metrics["sacrum"]["correct"])], "graph":d,
                        "source_graph_hash":graph_seal["anatomies"][sid],
                        "source_union_hash":seal["anatomies"][sid],
                        "source_measured_hash":file_sha256(p)}
        n.clear()
        print("Reproduced",stage,sid,flush=True)
    receipt(out/"reproduction"/f"{stage}.json",results)


def lock(out):
    rows = {sid:r for stage in STAGES for sid,r in sealed(out/"reproduction"/f"{stage}.json").items()}
    totals = {}
    for role, expected in BASE_COUNTS.items():
        cohort = [r for r in rows.values() if r["cohort"] == role]
        values = tuple(np.sum([r["points"] for r in cohort],axis=0))
        if values != expected:
            raise ValueError(f"{role}: expected {expected}, got {values}")
        totals[role] = values
    checks = ("nodes","edges","same_level","adjacent_level","distant_level","qualified_edges",
              "qualified_components","isolated_qualified_nodes")
    graph = {k:sum(r["graph"][k] for r in rows.values() if r["cohort"]=="D28") for k in checks}
    if tuple(graph.values()) != (1285,3110,568,403,2,973,30,1):
        raise ValueError("Frozen D28 E2 counts differ")
    receipt(out/"reproduction_lock.json",{"totals":totals,"D28_graph":graph,
            "stages":{s:file_sha256(out/"reproduction"/f"{s}.json") for s in STAGES}})
    print("Reproduction verified for",len(rows),"anatomies",flush=True)


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root",type=Path)
    cli.add_argument("out",type=Path)
    cli.add_argument("stage",choices=(*STAGES,"lock"))
    args=cli.parse_args()
    lock(args.out) if args.stage=="lock" else reproduce(args.root,args.out,args.stage)


if __name__=="__main__":
    main()
