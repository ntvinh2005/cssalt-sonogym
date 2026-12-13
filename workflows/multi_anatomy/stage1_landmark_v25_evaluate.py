"""Evaluate sealed routing against the original native and fixed reference domains."""

from collections import Counter

import numpy as np
from scipy.spatial import cKDTree

from .stage1_landmark_v131_run import qualified_anchor
from .stage1_landmark_v19_evaluate import boot
from .stage1_landmark_v24_decoder import scaled_embedding, spatial_components
from .stage1_landmark_v24_metrics import auc, fixed_oracles, oracle, quality, semantics
from .stage1_landmark_v25_routing import evidence

REASONS = ("Sacrum route", "below confidence", "final assignment rejection")
ARMS = ("S0", "S1", "S2", "S3", "S3E", "S4")


def raw_reference(part, owner, side):
    return {"part": part, "owner": owner, "side": side,
            "qualified": (owner > 0) & np.isin(part, (0, 1, 2))}


def sacral_geometry(xyz, semantic):
    at = xyz[semantic == 3]
    return {
        "points": len(at), "components_at_4_mm": len(np.unique(spatial_components(at, 4))),
        "centroid_mm": at.mean(axis=0) if len(at) else None,
        "extent_mm": np.ptp(at, axis=0) if len(at) else None,
    }


def anchor_score(anchor, baseline, truth):
    edge = anchor["s"] if anchor["valid"] else None
    old_edge = baseline["s"] if baseline["valid"] else None
    target = truth["s"] if truth["valid"] else None
    ids = np.asarray(anchor["vertices"], dtype=int)
    ref = np.asarray(truth["vertices"], dtype=int)
    return {
        "valid": anchor["valid"], "edge_mm": edge, "original_edge_mm": old_edge,
        "reference_edge_mm": target,
        "edge_change_mm": edge - old_edge if edge is not None and old_edge is not None else None,
        "reference_signed_error_mm": edge - target if edge is not None and target is not None else None,
        "support": len(ids), "reference_support": len(ref),
        "reference_support_recovered": len(np.intersect1d(ids, ref)),
        "profile_interval_mm": anchor.get("interval"),
        "region_hypotheses": len(anchor["regions"]),
        "eligible_region_hypotheses": len(anchor["eligible_regions"]),
    }


def eval_native(pred, arm, base, ref, x, cfg13, reference_anchor=None):
    membership = arm["membership"]
    part, level, qualified = (ref[key] for key in ("part", "owner", "qualified"))
    labels, correct = oracle(membership, level, qualified)
    _, previous = oracle(base["membership"], level, qualified)
    dropped = qualified & (membership < 0)
    mix = qualified & (membership >= 0) & ~correct
    routes = Counter(arm["routing"][dropped].tolist())
    semi = semantics({**pred, "semantic": arm["semantic"]}, ref)
    if int(qualified.sum() - correct.sum()) != int(dropped.sum() + mix.sum()) or sum(routes.values()) != dropped.sum():
        raise ValueError("Native oracle partition does not reconcile")
    if reference_anchor is None:
        reference_anchor = qualified_anchor(x, {"sacrum": part == 3}, cfg13)
    true_sacrum = part == 3
    added = (membership >= 0) & (base["membership"] < 0)
    summary = {
        "qualified": int(qualified.sum()), "oracle": int(correct.sum()), "unclustered": int(dropped.sum()),
        "mixed": int(mix.sum()), "mixed_clusters": len(np.unique(membership[mix])),
        "gain": int((correct & ~previous).sum()), "damage": int((~correct & previous).sum()),
        "reasons": dict(routes), "added_members": int(added.sum()),
        "new_admission": int((arm["admitted"] & ~base["admitted"]).sum()),
        "same_original_admission": int((arm["admitted"] & base["admitted"]).sum()),
        "added_true_lumbar": int((added & qualified).sum()), "added_correct_part": int(
            (added & qualified & (part == arm["semantic"])).sum()
        ),
        "sacrum_consumed": int((true_sacrum & (base["semantic"] == 3) & (arm["semantic"] < 3)).sum()),
        "added_sacrum_members": int((added & true_sacrum).sum()),
        "lumbar_still_sacrum": int((qualified & (arm["semantic"] == 3)).sum()),
        "semantic": semi, "sacrum_geometry": sacral_geometry(x, arm["semantic"]),
        "anchor": anchor_score(arm["anchor"], base["anchor"], reference_anchor),
    }
    known = qualified | true_sacrum
    lumbar, _, _, _ = evidence(pred["probability"])
    decision = arm["semantic"] < 3
    summary["binary"] = {
        "tp": int((qualified & decision).sum()), "fn": int((qualified & ~decision).sum()),
        "fp": int((true_sacrum & decision).sum()), "tn": int((true_sacrum & ~decision).sum()),
        "raw_region_auc": auc(-lumbar[qualified], -lumbar[known & true_sacrum]),
    }
    return summary, labels, correct


def audit_probability(pred, base, ref, g0, factor, cfg, x, reference_anchor):
    p = pred["probability"]
    lumbar, conditional, part, support = evidence(p)
    eligible = ref["qualified"]
    true_sacrum = ref["part"] == 3
    populations = {
        "lumbar_sacrum_route": eligible & (base["routing"] == "Sacrum route"),
        "lumbar_confidence": eligible & (base["routing"] == "below confidence"),
        "true_sacrum": true_sacrum,
        "true_sacrum_routed_lumbar": true_sacrum & (base["semantic"] < 3),
        "true_sacrum_low_confidence": true_sacrum & (p.max(axis=1) < g0["semantic_min_probability"]),
    }
    support_distance = np.full(len(p), np.nan)
    xyz_distance = np.full(len(p), np.nan)
    for k in range(3):
        seed = (base["semantic"] == k) & (base["membership"] >= 0)
        at = part == k
        if seed.any() and at.any():
            embedding = scaled_embedding(pred, g0, factor, k)
            support_distance[at] = cKDTree(embedding[seed]).query(embedding[at])[0]
            xyz_distance[at] = cKDTree(x[seed]).query(x[at])[0]
    measured = p[:, 3] >= cfg["recovery"]["sacrum_core_probability"]
    true_distance = cKDTree(x[true_sacrum]).query(x)[0] if true_sacrum.any() else np.full(len(x), np.nan)
    measured_distance = cKDTree(x[measured]).query(x)[0] if measured.any() else np.full(len(x), np.nan)
    boundary = x[:, 0] - reference_anchor["s"] if reference_anchor["valid"] else np.full(len(x), np.nan)
    l5 = eligible & (ref["owner"] == 5)
    l5_distance = cKDTree(x[l5]).query(x)[0] if l5.any() else np.full(len(x), np.nan)
    populations["true_sacrum_near_reference_boundary"] = true_sacrum & (np.abs(boundary) <= 5.)
    populations["true_sacrum_near_l5"] = true_sacrum & (l5_distance <= 5.)
    quantities = {
        "p_sacrum": p[:, 3], "p_lumbar": lumbar, "original_max": p.max(axis=1),
        "original_lumbar_part": support, "conditional_part_max": conditional.max(axis=1),
        "region_margin": lumbar - p[:, 3],
        "entropy": -np.sum(p * np.log(np.clip(p, 1e-12, 1)), axis=1),
        "nearest_seed_embedding": support_distance, "nearest_seed_mm": xyz_distance,
        "nearest_true_sacrum_mm": true_distance, "nearest_measured_sacrum_core_mm": measured_distance,
        "signed_reference_boundary_mm": boundary, "nearest_true_l5_mm": l5_distance,
    }
    bins = np.digitize(p[:, 3], cfg["evidence_strata_sacrum"], right=True)
    def quantiles(values):
        v = values[np.isfinite(values)]
        return {"n": len(v), "q": np.quantile(v, [0, .1, .25, .5, .75, .9, 1]) if len(v) else []}
    return {
        key: {"count": int(mask.sum()), "strata": np.bincount(bins[mask], minlength=4),
              "strict_lumbar_majority": int((mask & (lumbar > p[:, 3])).sum()),
              "distributions": {k: quantiles(v[mask]) for k, v in quantities.items()}}
        for key, mask in populations.items()
    }, quantities


def event_rows(sid, name, actor, baseline, ref, truth, correct, previous, quantities, pred):
    assigned = actor["membership"] >= 0
    newly = assigned & (baseline["membership"] < 0)
    admitted = actor["admitted"] & ~baseline["admitted"]
    affected = newly | admitted | (baseline["semantic"] != actor["semantic"]) | (correct != previous)
    # Determine instance identity from previously assigned support, excluding all newly assigned points.
    by_cluster = {}
    for k in np.unique(actor["membership"][newly]):
        t = truth[(actor["membership"] == k) & ~newly]
        t = t[t >= 0]
        if len(t):
            by_cluster[k] = np.bincount(t).argmax()
    rows = []
    for i in np.flatnonzero(affected):
        reason = baseline["routing"][i]
        if reason not in REASONS[:2] and baseline["membership"][i] < 0:
            reason = REASONS[2]
        instance = by_cluster.get(actor["membership"][i])
        rows.append({
            "sid": sid, "arm": name, "vertex": int(pred["vertex_index"][i]), "baseline_reason": reason,
            "new_admission": bool(admitted[i]), "new_membership": bool(newly[i]),
            "old_cluster": int(baseline["membership"][i]), "cluster": int(actor["membership"][i]),
            "old_part": int(baseline["semantic"][i]), "part": int(actor["semantic"][i]),
            "true_part": int(ref["part"][i]), "true_level": int(ref["owner"][i]),
            "correct_new_instance": bool(truth[i] == instance) if instance is not None and truth[i] >= 0 else None,
            "correct_new_part": bool(ref["part"][i] == actor["semantic"][i]) if ref["part"][i] >= 0 else None,
            "context": bool(actor["context"][i]), "oracle_gain": bool(correct[i] and not previous[i]),
            "oracle_damage": bool(previous[i] and not correct[i]),
            "neighbor_embedding": float(actor["neighbor_embedding"][i]) if actor["context"][i] else None,
            "neighbor_xyz_mm": float(actor["neighbor_xyz_mm"][i]) if actor["context"][i] else None,
            **{key: float(v[i]) if np.isfinite(v[i]) else None for key, v in quantities.items()},
        })
    return rows


def score_held(sid, pred, outputs, ref, x, cfg13, archive, idx, v8, v24, truth, refs, quantities):
    base = outputs["S0"]
    _, previous = oracle(base["membership"], ref["owner"], ref["qualified"])
    reference_anchor = qualified_anchor(x, {"sacrum": ref["part"] == 3}, cfg13)
    result, events = {}, []
    for name, arm in outputs.items():
        row, labels, correct = eval_native(pred, arm, base, ref, x, cfg13, reference_anchor)
        proposal = {**pred, "semantic": arm["semantic"]}
        row["quality"] = quality(proposal, arm["membership"], ref, truth, refs, v24, v8)
        row["fixed"] = fixed_oracles(proposal, ref, archive, idx, arm["membership"], labels)
        result[name] = row
        if name != "S0":
            events.extend(event_rows(sid, name, arm, base, ref, truth, correct, previous, quantities, pred))
    return result, events


def paired_oracle(rows, arm, cfg):
    return boot([(r["scores"][arm]["oracle"] - r["scores"]["S0"]["oracle"],
                  r["scores"]["S0"]["qualified"]) for r in rows], cfg)
