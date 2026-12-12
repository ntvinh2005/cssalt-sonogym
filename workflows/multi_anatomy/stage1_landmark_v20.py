"""Verify the sealed V19 inputs, then emit actor-only V20 assignment decisions."""

import argparse
from itertools import combinations
import os
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.stats import rankdata

from run_stage1_confirmation import file_sha256, read_json
from .stage1_landmark_v6_data import check, sealed
from .stage1_landmark_v138_run import config
from .stage1_landmark_v164_actor import point_labels, point_signature
from .stage1_landmark_v18 import PROTOCOL as V18, inputs, map_from, parameter_source
from .stage1_landmark_v19 import PROTOCOL as V19, conservative
from .stage1_landmark_v19_factors import Factors
from .stage1_landmark_v20_factors import (
    AssignmentEvidence, N_ARMS, quality_signals, quality_weights, selected_margin, support_partition,
)
from .stage1_landmark_v81_data import receipt
from .stage1_landmark_v92_evaluate import npz


PROTOCOL = Path("experiments/multi_anatomy/stage1_model_b_v20/protocol.json")
DEPENDENCIES = PROTOCOL.with_name("evidence_dependencies.json")
RANKED = ("S1-top", "S2-F4", "S4", "S4-3D", *N_ARMS, "S5")
ARMS = ("S0", "S1-top", "S1-accept", "S2-F4", "S2-F5", "S4", "S4-3D", *N_ARMS, "S5", "S6")


def redundancy(signals, vectors):
    names = list(next(iter(signals.values())))
    raw = np.array([[row[k] if row[k] is not None else np.nan for k in names] for row in signals.values()])
    pairs = {}
    for i, j in combinations(range(len(names)), 2):
        mask = np.isfinite(raw[:, [i, j]]).all(1)
        x = rankdata(raw[mask, i])
        y = rankdata(raw[mask, j])
        pairs[f"{names[i]}__{names[j]}"] = {"count": int(mask.sum()),
                                            "spearman": float(np.corrcoef(x, y)[0, 1])
                                            if len(x) > 2 and np.ptp(x) and np.ptp(y) else None}
    centered = vectors - vectors.mean(0)
    values = np.linalg.svd(centered, full_matrices=False, compute_uv=False)**2
    mass = values[values > 0] / values.sum() if values.sum() else np.array([])
    return {"nodes": len(raw), "pairs": pairs, "neural_entropy_rank": float(np.exp(-sum(mass*np.log(mass)))) if
            len(mass) else 0.0, "neural_90_percent_variance_rank": int(np.searchsorted(np.cumsum(mass), .90)+1)
            if len(mass) else 0, "neural_top_component_fraction": float(mass[0]) if len(mass) else None}


def events(evidence, left, right, profiles, support, weights, arm):
    agreed = {i: left[i] for i in support["unchanged"]["nodes"]}
    groups = evidence.regions(agreed)
    out = {}
    for kind in ("added", "reassigned", "removed"):
        for i in support[kind]["nodes"]:
            shared = evidence.node(i, agreed, groups)
            conditional = profiles[i]
            level = left[i] if kind == "removed" else right[i]
            direction = -1 if kind == "removed" else 1
            margin = selected_margin(conditional["q"], level) * direction
            scenarios = [direction * selected_margin(q, level)*weights[i][arm] for q in shared["scenarios"]]
            out[i] = {"kind": kind, "original": left.get(i, 0), "proposed": right.get(i, 0),
                      "conditional_margin": margin * weights[i][arm], "external_margin": scenarios[0],
                      "lower": min(scenarios), "upper": max(scenarios),
                      "context_nodes": len(agreed), "external_neighbors": shared["neighbor_ids"],
                      "external_anchor": shared["anchors"], "external_scores": shared["q"],
                      "factors": {k: float(shared[k][level-1]) for k in ("edge", "group", "anchor")}}
    return out


def acceptance(before, proposed, scores, partition, matched, evidence, sizes, cfg):
    if before == proposed:
        return {"reason": "same archived candidate", "accepted": False, "advantage": 0.0,
                "robust_mean": None, "unsupported_fraction": None}
    arm = cfg["primary_evidence"]
    advantage = scores[before][arm] - scores[proposed][arm]
    change_mass = sum(sizes[i] for i in evidence)
    cutoff = cfg["replacement_event_margin"]
    robust_mean = sum(sizes[i]*row["lower"] for i, row in evidence.items()) / max(1, change_mass)
    unsupported = sum(sizes[i] for i, row in evidence.items() if row["lower"] <= 0) / max(1, change_mass)
    common = matched["advantage"]
    if advantage < cfg["replacement_energy_margin"]:
        reason = "selective energy margin too small"
    elif common is not None and common < -cutoff:
        reason = "matched-support evidence opposes replacement"
    elif robust_mean <= cutoff:
        reason = "external evidence under perturbations is inconclusive"
    elif unsupported > cfg["max_unsupported_changed_mass_fraction"]:
        reason = "unsupported changed vertex mass exceeds limit"
    else:
        reason = "supported replacement"
    return {"reason": reason, "accepted": reason == "supported replacement", "advantage": advantage,
            "robust_mean": robust_mean, "unsupported_fraction": unsupported,
            "node_change_count": sum(partition[k]["count"] for k in ("reassigned", "added", "removed"))}


def run_case(root, out, sid, v17, cfg):
    start = perf_counter()
    archive = root / cfg["archive"]
    a_path = archive / "actor" / f"{sid}.json"
    actor = sealed(a_path)
    check(V19, actor["protocol_sha256"])
    inventory_path = archive / "inventory" / f"{sid}.json"
    inventory = sealed(inventory_path)
    original = inventory["original"]
    if inventory["source"] != actor["input"]["archive_sha256"] or original != actor["ranks"]["F0"][0]:
        raise ValueError(f"Candidate manifest mismatch for {sid}")
    neural_path = archive / "neural" / f"{sid}.json"
    neural = sealed(neural_path)
    prediction = Path(actor["input"]["prediction"])
    check(prediction, actor["input"]["prediction_sha256"])
    pred = npz(prediction)
    if (neural["checkpoint"] != actor["model_b"]["sha256"] or neural["cloud"] != actor["input"]["prediction_sha256"]
            or not neural["check"]["available"] or neural["dimensions"] != 168):
        raise ValueError(f"Unverified neural lineage {sid}")
    card_path = prediction.with_name("actor.json")
    card = sealed(card_path)
    check(prediction, card["sha256"])
    v18_actor = root / "stage1-model-b-v18" / "actor" / "R2" / f"{sid}.json"
    check(v18_actor, inventory["source"])
    check(card_path, sealed(v18_actor)["source_sha256"])
    rows = {r["id"]: r for r in card["nodes"]}
    np.testing.assert_array_equal(pred["vertex_index"], np.arange(len(pred["xyz_mm"])))
    for i, row in rows.items():
        np.testing.assert_array_equal(np.flatnonzero(pred["membership"] == i), row["vertices"])
    np.testing.assert_array_equal([r["nodes"] for r in actor["edges"]], card["edges"])
    np.testing.assert_array_equal([r["probabilities"] for r in actor["edges"]], card["probabilities"]["learned"])
    vectors = {i: np.array(neural["vectors"][str(i)]) for i in rows}
    if set(map(int, neural["vectors"])) != set(rows) or any(v.shape != (168,) for v in vectors.values()):
        raise ValueError(f"V19 descriptor inventory mismatch {sid}")
    stage = actor["stage"] if actor["stage"] != "final" else actor["cohort"]
    setup, _, legacy, _ = parameter_source(root, v17, stage, "R2")
    prior = setup["prior"]
    fit = read_json(V19)
    measured = {int(i): row for i, row in actor["nodes"].items()}
    old = Factors(rows, card["edges"], np.asarray(card["probabilities"]["learned"]), prior, card["anchors"],
                  config()[2]["absolute_anchor_limit"], legacy, fit, measured)
    evidence = AssignmentEvidence(rows, actor["edges"], prior, card["anchors"], cfg)
    ordered = np.stack(list(vectors.values()))
    scale = max(1e-9, float(np.median(np.linalg.norm(ordered[:, :56] - np.median(ordered[:, :56], axis=0), axis=1))))
    signals = {i: quality_signals(measured[i], vectors[i], scale, evidence.spacing) for i in rows}
    weights = {i: quality_weights(signal, cfg) for i, signal in signals.items()}
    pool = {r["identity"]: r for r in inventory["maps"]}
    maps = {k: map_from(p) for k, p in pool.items()}
    if set(pool) != set(map(int, actor["candidate_energies"])):
        raise ValueError("Frozen candidate inventory differs from the V19 score inventory")
    old_energies, scores, profiles, breakdown = {}, {}, {}, {}
    for k, levels in maps.items():
        vertices = point_labels(pred["membership"], levels)
        if point_signature(pred["vertex_index"], vertices) != pool[k]["point_sha256"]:
            raise ValueError(f"Changed assignment vertices {sid} {k}")
        if k == original:
            np.testing.assert_array_equal(vertices, pred["level"])
        archived = actor["candidate_energies"][str(k)]
        replay = old.score(levels)
        for key in ("F1", "F4", "node", "edge", "group", "anchor", "order"):
            np.testing.assert_allclose(replay[key], archived[key], rtol=1e-10, atol=1e-12)
        old_energies[k] = archived
        scores[k], profiles[k], cost = evidence.score(levels, weights)
        scores[k]["S4-3D"] = evidence.score(levels, weights, spatial=True)[0]["N0"]
        breakdown[k] = {i: {"q": p["q"], "edge": p["edge"], "group": p["group"],
                            "anchor": p["anchor"], "group_available": p["group_available"],
                            "neighbor_ids": p["neighbor_ids"], "dominant_track": p["dominant_track"],
                            "assigned": levels.get(i, 0), "best": int(np.argmax(p["q"])+1),
                            "margin": float(np.sort(p["q"])[-1] - np.sort(p["q"])[-2]), "cost": cost[i]}
                        for i, p in profiles[k].items()}
    old_rank = sorted(pool, key=lambda k: (old_energies[k]["F4"], k))
    s2_rank = sorted(pool, key=lambda k: (-(pool[k]["score"] or -np.inf), k))
    if old_rank != actor["ranks"]["F4"] or s2_rank != actor["ranks"]["S2"]:
        raise ValueError("V19 ranking did not reproduce")
    if conservative(original, old_rank, old_energies, fit) != actor["decision"]:
        raise ValueError("V19 exact acceptance replay did not reproduce")
    ranks = {arm: sorted(pool, key=lambda k: (scores[k][arm], k)) for arm in (*N_ARMS, "S4-3D")}
    ranks.update({"S0": [original], "S1-top": s2_rank, "S1-accept": [original],
                  "S2-F4": old_rank, "S2-F5": actor["ranks"]["F5"], "S4": ranks["N0"],
                  "S5": ranks[cfg["primary_evidence"]]})
    comparisons = []
    baseline_pairs = {}
    sides = {i: row["point_count"] for i, row in rows.items()}
    for left, right in combinations(sorted(pool), 2):
        a, b = maps[left], maps[right]
        matched = evidence.matched(a, b)
        common = a.keys() & b.keys()
        shifts = {b[i]-a[i] for i in common}
        comparisons.append({"left": left, "right": right, **matched,
                            "same_support": a.keys() == b.keys(),
                            "exact_shift": a.keys() == b.keys() and len(shifts) == 1 and next(iter(shifts)) != 0,
                            "group_changed": len(shifts) > 1})
        if original in (left, right):
            before, after = (a, b) if original == left else (b, a)
            k = right if original == left else left
            if original != left:
                matched = {**matched, "advantage": -matched["advantage"] if matched["advantage"] is not None else None,
                           "factors": {key: -val for key, val in matched["factors"].items()}}
            partition = support_partition(before, after, rows)
            change = events(evidence, before, after, profiles[k], partition, weights, cfg["primary_evidence"])
            baseline_pairs[k] = {"support": partition, "matched": matched, "changes": change,
                                 "risk": acceptance(original, k, scores, partition, matched, change, sides, cfg)}
    chosen = next((k for k in ranks["S5"] if k in baseline_pairs and baseline_pairs[k]["risk"]["accepted"]), original)
    ranks["S6"] = [chosen]
    proposed = ranks["S5"][0]
    reason = (baseline_pairs[chosen]["risk"]["reason"] if chosen != original else
              baseline_pairs[proposed]["risk"]["reason"] if proposed != original else "original minimum energy")
    receipt(out / "actor" / f"{sid}.json", {
        "sid": sid, "stage": actor["stage"], "cohort": actor["cohort"], "ranks": ranks,
        "original": original, "proposed": proposed, "selected": chosen, "reason": reason,
        "scores": scores, "assignment_evidence": breakdown, "comparisons": comparisons,
        "baseline_comparisons": baseline_pairs, "qualities": weights, "signals": signals,
        "redundancy": redundancy(signals, ordered), "neural_scale": scale,
        "shared_anchors": evidence.anchor_ids, "counts": {"nodes": len(rows), "edges": len(actor["edges"]),
                                                      "neural": len(vectors), "maps": len(pool)},
        "input": {"v19_actor": file_sha256(a_path), "inventory": file_sha256(inventory_path),
                  "neural": file_sha256(neural_path), "prediction": actor["input"]["prediction_sha256"],
                  "protocol": file_sha256(PROTOCOL), "dependency": file_sha256(DEPENDENCIES),
                  "v17_plan": file_sha256(v17 / "plan.json")},
        "seconds": perf_counter() - start, "job": os.getenv("SLURM_JOB_ID")})
    print(sid, len(pool), original, proposed, chosen, reason, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--shard", type=int, default=0)
    cli.add_argument("--workers", type=int, default=1)
    cli.add_argument("--historical", action="store_true")
    args = cli.parse_args()
    settings = read_json(PROTOCOL)
    _, v17, plan = inputs(args.root, V18)
    if args.historical:
        check(PROTOCOL, sealed(args.output / "d28_lock.json")["protocol"])
    cases = [sid for sid, row in sorted(plan["cases"].items()) if args.historical == (row["cohort"] != "D28")]
    for case in cases[args.shard::args.workers]:
        run_case(args.root, args.output, case, v17, settings)
