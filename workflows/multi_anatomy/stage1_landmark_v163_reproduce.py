"""Replay V16.2 using its archived probability arrays and audit rejected incumbents."""

from collections import deque

import numpy as np

from run_stage1_confirmation import file_sha256
from .stage1_landmark_v6_data import check, sealed
from .stage1_landmark_v81_data import receipt
from .stage1_landmark_v142 import labels_of
from .stage1_landmark_v153 import inputs
from .stage1_landmark_v160 import context
from .stage1_landmark_v160_graph import canonical
from .stage1_landmark_v161 import V160
from .stage1_landmark_v161_graph import topology
from .stage1_landmark_v162_decode import ARMS, absolute, forest, global_decode, integrate, ordered
from .stage1_landmark_v162_relation import LEARNED, design, probability, symmetric_logits
from .stage1_landmark_v162_reproduce import FIT_STAGES, V161, reproduce as reproduce_domain
from .stage1_transition_v155 import source_case

V162 = "stage1-model-b-v16-2-20261211"


def neighbors(nodes, edges):
    result = {i: [] for i in nodes}
    for i, j in edges:
        if i in result and j in result:
            result[i].append(j)
            result[j].append(i)
    return result


def shortest_path(graph, start, finish):
    previous = {start: None}
    queue = deque([start])
    while queue and finish not in previous:
        i = queue.popleft()
        for j in graph[i]:
            if j not in previous:
                previous[j] = i
                queue.append(j)
    if finish not in previous:
        return ()
    path = [finish]
    while previous[path[-1]] is not None:
        path.append(previous[path[-1]])
    return tuple(reversed(path))


def inversion_pairs(rows, spacing):
    return [(i, j) for i, a in sorted(rows.items()) if a["track"]
            for j, b in sorted(rows.items()) if a["track"] == b["track"]
            and b["s_common"] - a["s_common"] >= .65*spacing]


def violations(labels, edges, rows, spacing, probabilities):
    active = neighbors(labels, edges)
    by_edge = dict(zip(edges, probabilities, strict=True))
    result = []
    for cid, component in enumerate(canonical(labels, edges)):
        slots = dict(component)
        for i, j in inversion_pairs({k: rows[k] for k in slots}, spacing):
            if slots[j] <= slots[i]:
                continue
            path = shortest_path(active, i, j)
            direct = by_edge.get((i, j))
            if direct is None and (j, i) in by_edge:
                direct = by_edge[j, i][::-1]
            result.append({"nodes": [i, j], "track": rows[i]["track"],
                           "s_common": [rows[k]["s_common"] for k in (i, j)],
                           "spacing": spacing, "slots": [labels[i], labels[j]],
                           "probabilities_i_to_j": direct, "path": path,
                           "path_probabilities": [by_edge[a,b] if (a,b) in by_edge else by_edge[b,a][::-1]
                                                  for a,b in zip(path,path[1:])],
                           "reliability": [rows[k]["reliability"] for k in (i,j)],
                           "component": cid, "size": len(slots), "span": max(slots.values())})
    return result


def archived(root, stage):
    previous = root/V162
    phase = "development" if stage in FIT_STAGES else "historical"
    folder = previous/"actor"/stage
    check(folder/"seal.json", sealed(previous/f"{phase}_predictions.json")["stages"][stage])
    lock = sealed(folder/"seal.json")
    check(previous/"protocol.json", lock["protocol"])
    check(folder/"fitting.json", lock["fitting"])
    return folder, lock


def replay(root, out, stage):
    reproduce_domain(root, out, stage)
    folder, lock = archived(root, stage)
    fitting = sealed(folder/"fitting.json")
    graph_plan = sealed(root/V161/"protocol.json")
    plan = sealed(root/V160/"protocol.json")
    state, _, _, _ = context(root, stage)
    setup = state[4]
    audit = {}
    for sid in fitting["held"]:
        card = source_case(folder, sid, lock)
        n, pool, baseline, anchors, _ = inputs(root, sid, state)
        old = card["arms"]
        selected = pool[baseline["selected"]]["labels"] if baseline["selected"] is not None else None
        spacing = n.prior["spacing"]
        edges = topology(n.by_id, spacing, graph_plan, plan, "E2")
        if [list(e) for e in edges] != card["edges"] or anchors != card["anchors"]:
            raise ValueError(f"{sid}: E2 ordering or Sacrum anchors differ")
        f, b, _ = design(n.by_id, edges, spacing, n.priors)
        p = np.asarray(card["probabilities"][LEARNED]).reshape((-1, 9))
        np.testing.assert_array_equal(f, card["features"])
        rebuilt = probability(symmetric_logits(fitting["models"][LEARNED], f, b),
                              fitting["parameters"][LEARNED][1])
        np.testing.assert_allclose(rebuilt, p, atol=2e-14, rtol=0)
        np.testing.assert_allclose(probability(symmetric_logits(fitting["models"][LEARNED], b, f),
                                              fitting["parameters"][LEARNED][1]), p[:, ::-1], atol=2e-14, rtol=0)
        base, reasons = forest(n.by_id, edges, p, spacing, card["threshold"])
        groups, solver = global_decode(n.by_id, edges, p, spacing, plan, base, record_principal=True)
        slots = solver.pop("principal_slots")
        audit_rows = violations(slots, edges, n.by_id, spacing, p)
        assert audit_rows and not ordered(canonical(slots, edges), n.by_id, spacing)
        for field in ("value", "bound", "gap"):
            np.testing.assert_allclose(solver.pop(field), card["solver"][field], atol=1e-8, rtol=0)
        solver.pop("seconds")
        assert solver == {k:v for k,v in card["solver"].items() if k not in ("value","bound","gap","seconds")}
        assert reasons == card["diagnostics"][ARMS[2]]["edge_disposition"]
        for arm, relative in ((ARMS[2], [base] if base else []), (ARMS[3], groups)):
            assert [[list(map(list,g)) for g in r] for r in relative] == old[arm]["relative"], (sid,arm)
            decision, candidates, _ = absolute(n, relative, anchors, plan)
            assert labels_of(decision)==labels_of(old[arm]["numbering"]), (sid,arm)
        final, ranked, outcome = integrate(n, pool, candidates, baseline["numbering"], selected, anchors, setup)
        assert labels_of(final)==labels_of(old[ARMS[4]]["numbering"]) and outcome==old[ARMS[4]]["disposition"]
        for key in ("labels", "completed"):
            assert [h[key] for h in ranked] == [{int(i): v for i,v in h[key].items()} for h in old[ARMS[4]]["pool"]]
        audit[sid] = {"violations": audit_rows, "principal_slots": slots, "source_actor_sha256": lock["anatomies"][sid],
                      "solver": card["solver"], "probability_max_replay_error": float(np.max(np.abs(rebuilt-p),initial=0.))}
        n.clear()
        print("Replayed", stage, sid, "inversions", len(audit_rows), flush=True)
    receipt(out/"structural_audit"/f"{stage}.json", audit)
