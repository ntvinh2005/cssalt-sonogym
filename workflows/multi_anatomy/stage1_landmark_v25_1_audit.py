"""Dependency and evaluator-only strict-match audit of immutable V25 representations."""

from collections import Counter

import numpy as np

from run_stage1_confirmation import file_sha256, read_json
from .stage1_landmark_v6_data import check, sealed
from .stage1_landmark_v8_audit import PROTOCOL as V8
from .stage1_landmark_v9_evaluate import score_prediction
from .stage1_landmark_v24_metrics import instance_reference, oracle, quality
from .stage1_landmark_v25 import PROTOCOL as V25, V24, V24_DIR, build, scene_coordinates, track_config
from .stage1_landmark_v81_data import json_value
from .stage1_landmark_v92_evaluate import npz


def source(v25, sid, plan, selection, *, load_prediction=True):
    from pathlib import Path

    path = v25/"actor"/f"{sid}.npz"
    card = sealed(path.with_suffix(".json"))
    check(path, card["sha256"])
    check(v25/"selection.json", card["selection"])
    fold = card["fold"]
    if sid not in plan["splits"][fold]["held"] or card["choices"] != selection["routes"][fold]["arms"]:
        raise ValueError("Original outer-fold route differs")
    source_path = Path(card["source_path"])
    check(source_path, card["source_sha256"])
    parent = sealed(source_path.with_name("actor.json"))
    if (parent["sha256"], parent["model_b"]) != (card["source_sha256"], card["model_b"]):
        raise ValueError("Original neural checkpoint or prediction differs")
    return card, parent, npz(path), npz(source_path) if load_prediction else None


def clusters_by_id(score):
    return {c["instance_id"]: c for c in score["clusters"]}


def describe(pred, membership, selected, ref, truth, j, reference_count):
    at = np.flatnonzero(membership == selected)
    q = at[truth[at] != -1]
    t = at[truth[at] == j]
    pos = pred["xyz_mm"][at]
    labels = Counter(zip(ref["part"][q].tolist(), ref["owner"][q].tolist(), ref["side"][q].tolist()))
    return {"cluster": int(selected), "vertices": at, "matched_vertices": t,
            "qualified": len(q), "count": len(at), "purity": len(t) / len(q) if len(q) else None,
            "coverage": len(t) / reference_count, "center_mm": np.median(pos, axis=0),
            "extent_mm": np.ptp(pos, axis=0),
            "qualified_ownership": [[*k, n] for k, n in sorted(labels.items())]}


def matches_after(before, after, pred, a0, a, ref, truth, refs, cfg):
    old_m, new_m = a0["membership"], a["membership"]
    rows = []
    for j, (old, new) in enumerate(zip(before["references"], after["references"], strict=True)):
        old_ix = old["matched_cluster"]
        new_ix = new["matched_cluster"]
        if (old_ix is None) == (new_ix is None) and old["recovered_75"] == new["recovered_75"]:
            continue
        old_id = before["clusters"][old_ix]["instance_id"] if old_ix is not None else None
        new_id = after["clusters"][new_ix]["instance_id"] if new_ix is not None else None
        t = refs[j]["vertices"]
        matching = []
        for cid, c in clusters_by_id(after).items():
            overlap = int((new_m[t] == cid).sum())
            if not overlap:
                continue
            matching.append({"id": cid, "part": c["part"], "overlap": overlap,
                             "same_part": c["part"] == new["part"],
                             "purity": overlap / c["qualified"], "coverage": overlap / len(t),
                             "merged": c["merged"], "instances": c["identities"]})
        same = [r for r in matching if r["same_part"]]
        best = max(same or matching, key=lambda r: (r["overlap"], r["purity"], -r["id"]), default=None)
        chosen = new_id if new_id is not None else best["id"] if best else None
        b = describe(pred, old_m, old_id, ref, truth, j, len(t)) if old_id is not None else None
        z = describe(pred, new_m, chosen, ref, truth, j, len(t)) if chosen is not None else None
        reason = "strict match recovered" if old_ix is None else "coverage-75 only change"
        if old_ix is not None and new_ix is None:
            if any(r["purity"] >= .85 and r["coverage"] >= .5 for r in same):
                reason = "one-to-one matching competition"
            elif not same:
                reason = "no same-part overlap"
            elif len(new["fragments"]) > 1 and best["coverage"] < .5:
                reason = "fragmented support below coverage"
            elif best["coverage"] < .5:
                reason = ("marginal coverage threshold" if best["coverage"] >= .5 - cfg["marginal_coverage_delta"]
                          else "substantial coverage loss")
            else:
                reason = ("marginal purity threshold" if best["purity"] >= .85 - cfg["marginal_purity_delta"]
                          else "substantial purity loss")
        old_vertices = b["vertices"] if b else []
        new_vertices = z["vertices"] if z else []
        gain = np.setdiff1d(new_vertices, old_vertices)
        loss = np.setdiff1d(old_vertices, new_vertices)
        rows.append({"identity": old["identity"], "reason": reason, "lost_strict": old_ix is not None and new_ix is None,
                     "gained_strict": old_ix is None and new_ix is not None,
                     "old_75": old["recovered_75"], "new_75": new["recovered_75"],
                     "old": b, "new": z, "gain_vertices": gain, "lost_vertices": loss,
                     "gain_ownership": np.column_stack((gain, ref["part"][gain], ref["owner"][gain], ref["side"][gain])),
                     "fragmentation": [old["fragments"], new["fragments"]], "competitors": matching,
                     "contamination": {
                         "old": b["qualified_ownership"] if b else [], "new": z["qualified_ownership"] if z else [],
                     }})
    return rows


def tiny_clusters(pred, a0, a, ref, truth, refs, score, maximum):
    rows = []
    member = a["membership"]
    old = a0["membership"]
    for c in score["clusters"]:
        cid = c["instance_id"]
        if c["measured"] >= maximum:
            continue
        at = np.flatnonzero(member == cid)
        old_ids, counts = np.unique(old[at], return_counts=True)
        # IDs are arm-local. An identical old tiny set is an unchanged cluster.
        unchanged = any(k >= 0 and n == len(at) and np.sum(old == k) == n
                        for k, n in zip(old_ids, counts, strict=True))
        q = at[ref["qualified"][at]]
        histogram = np.bincount(ref["owner"][q], minlength=6)
        rows.append({**c, "vertices": at, "unchanged": unchanged,
                     "center_mm": np.median(pred["xyz_mm"][at], axis=0),
                     "extent_mm": np.ptp(pred["xyz_mm"][at], axis=0),
                     "level_histogram": histogram[1:], "cross_level_minority": int(len(q)-histogram.max()),
                     "previous_membership": dict(zip(old_ids.tolist(), counts.tolist(), strict=True))})
    return rows


def audit_case(root, v25, sid, plan, selection, cfg, decoder=None):
    from pathlib import Path
    from .stage1_landmark_v17_data import measured

    card, parent, saved, pred = source(v25, sid, plan, selection)
    raw, fused, mapping = measured(Path(parent["reconstruction_dir"]))
    for name, expected in (("xyz_mm", fused["xyz_mm"]), ("vertex_index", np.arange(len(fused["xyz_mm"]))),
                           ("raw_to_fused", mapping)):
        np.testing.assert_array_equal(pred[name], expected)
    for name in ("xyz_mm", "vertex_index", "probability", "embedding"):
        np.testing.assert_array_equal(pred[name], saved[name])
    g0, factor, cfg13 = track_config(root) if decoder is None else decoder
    x, visits = scene_coordinates(pred, raw, cfg13)
    options = {arm: card["choices"][arm] for arm in cfg["arms"].values()}
    output = build(pred, read_json(V25), g0, factor, x, visits, cfg13, options)
    arrays = ("membership", "semantic", "admitted", "region", "context", "routing", "center_instance_id",
              "centers_xyz_mm", "center_support", "center_part", "neighbor_embedding", "neighbor_xyz_mm")
    for arm, values in output.items():
        for k in arrays:
            np.testing.assert_array_equal(saved[f"{arm}_{k}"], values[k], err_msg=f"{sid}/{arm}/{k}")
        if json_value(values["anchor"]) != card["anchors"][arm] or card["anchors"][arm] != card["anchors"]["S0"]:
            raise ValueError(f"{sid}/{arm}: Sacrum reconstruction differs")
    ep = v25/"evaluator"/f"{sid}.npz"
    v25_eval = sealed(ep.with_suffix(".json"))
    check(ep, v25_eval["sha256"])
    check(v25/"actor"/f"{sid}.npz", v25_eval["actor_sha256"])
    ev = npz(ep)
    ref = {k: ev[k] for k in ("owner", "side", "part", "qualified")}
    v8 = read_json(V8)
    truth, refs = instance_reference(pred, ref, raw, v8)
    np.testing.assert_array_equal(truth, ev["instance"])
    baseline = output["S0"]
    before = score_prediction(baseline["membership"], baseline["semantic"], truth, refs, v8)
    outcomes = {}
    for d, arm in cfg["arms"].items():
        a = output[arm]
        _, good = oracle(a["membership"], ref["owner"], ref["qualified"])
        unclustered = int((ref["qualified"] & (a["membership"] < 0)).sum())
        mixed = int(ref["qualified"].sum() - good.sum() - unclustered)
        registered = v25_eval["scores"][arm]
        if (int(good.sum()), unclustered, mixed) != tuple(registered[k] for k in ("oracle", "unclustered", "mixed")):
            raise ValueError(f"{sid}/{arm}: original oracle partition differs")
        routed = {**pred, "semantic": a["semantic"]}
        q = quality(routed, a["membership"], ref, truth, refs, read_json(V24), v8)
        if json_value(q) != registered["quality"]:
            raise ValueError(f"{sid}/{arm}: original instance quality differs")
        after = before if arm == "S0" else score_prediction(a["membership"], a["semantic"], truth, refs, v8)
        changes = matches_after(before, after, pred, baseline, a, ref, truth, refs, cfg)
        if q["matched_50"] - v25_eval["scores"]["S0"]["quality"]["matched_50"] != sum(
                c["gained_strict"] - c["lost_strict"] for c in changes):
            raise ValueError("Strict matching differences do not reconcile")
        outcomes[d] = {"quality": q, "strict_events": changes,
                       "tiny": tiny_clusters(pred, baseline, a, ref, truth, refs, after, cfg["small_cluster_vertices"]),
                       "representation": {k: registered[k] for k in ("qualified", "oracle", "unclustered", "mixed",
                                           "fixed", "anchor", "added_sacrum_members", "sacrum_consumed")},
                       "semantic_sacrum": registered["semantic"]["parts"][3]}
    return {"sid": sid, "cohort": v25_eval["cohort"], "fold": card["fold"], "choices": options, "arms": outcomes,
            "v25_actor": file_sha256(v25/"actor"/f"{sid}.json"), "v25_evaluator": file_sha256(ep.with_suffix(".json"))}
