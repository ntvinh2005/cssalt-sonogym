"""Score frozen routing replays on the original native and shared physical domains."""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from run_stage1_confirmation import file_sha256, read_json
from .stage1_landmark_v6_data import check, sealed
from .stage1_landmark_v18 import PROTOCOL as V18, components, inputs, map_from
from .stage1_landmark_v18_evaluate import counts_for, fixed_correct, measure, reference_counts, relative_metrics
from .stage1_landmark_v19_evaluate import boot, write_csv
from .stage1_landmark_v164_actor import point_labels, point_signature
from .stage1_landmark_v24_summary import flatten_fixed
from .stage1_landmark_v25_1 import PROTOCOL, lock
from .stage1_landmark_v81_data import emit, receipt
from .stage1_landmark_v92_evaluate import npz

COHORTS = ("D28", "calibration", "retrospective")
ACCURACY = ("native", "full", "lumbar")


def selected_map(pred, card):
    candidates = {r["identity"]: r for r in card["inventory"]}
    ranked = {}
    for cid, item in candidates.items():
        labels = map_from(item)
        level = point_labels(pred["membership"], labels)
        if point_signature(pred["vertex_index"], level) != item["point_sha256"]:
            raise ValueError("Candidate points do not match the rebuilt arm")
        ranked[cid] = (item, labels, level)
    item, labels, level = ranked[card["selected_id"]]
    np.testing.assert_array_equal(level, pred["level"])
    return ranked, item, labels


def graph_summary(pred, card, prior):
    ids = {r["id"] for r in card["nodes"]}
    edges = [tuple(e) for e in card["edges"]]
    all_members = set(np.unique(pred["membership"][pred["membership"] >= 0]).tolist())
    probability = np.asarray(card["probabilities"]["learned"])
    if not ids <= all_members or any(not set(e) <= ids for e in edges):
        raise ValueError("Graph endpoints must refer to rebuilt arm clusters")
    if len(edges) and probability.shape != (len(edges), 9):
        raise ValueError("Graph probability rows must align with E2 edges")
    degree = Counter(i for e in edges for i in e)
    old = prior["membership"]
    new = pred["membership"]
    overlap = {}
    for k in sorted(ids):
        idx = (new == k) & (old >= 0)
        if idx.any():
            counts = np.bincount(old[idx])
            overlap[k] = int(counts.argmax())
    mapped = {tuple(sorted((overlap[i], overlap[j]))) for i, j in edges
              if i in overlap and j in overlap and overlap[i] != overlap[j]}
    previous = {tuple(sorted(e)) for e in prior["edges"]}
    return {"nodes": len(ids), "edges": len(edges), "components": len(components(ids, edges)),
            "isolated_nodes": len(ids - degree.keys()), "degree": degree,
            "overlap_nodes": overlap, "aligned_edges_retained": len(previous & mapped),
            "aligned_edges_added": len(mapped - previous), "aligned_edges_removed": len(previous - mapped)}


def candidate_scores(ranked, counts, qualified, owner, reference_nodes, card, protocol):
    available = np.zeros(len(owner), bool)
    candidates = []
    for cid, (item, labels, level) in ranked.items():
        available |= qualified & (level == owner)
        anchors = sorted({p["anchor"] for p in item["provenance"] if p.get("anchor") is not None})
        candidates.append({"id": cid, "rank": item.get("rank"), "score": item.get("score"),
                           "native": counts_for(counts, labels), "anchor_ids": anchors,
                           "origins": sorted({p["family"] for p in item["provenance"]}),
                           **relative_metrics(labels, reference_nodes, card["edges"], counts, protocol)})
    best = max(candidates, key=lambda row: (row["native"], -row["id"]))
    return candidates, best, available


def recovered_rows(sid, arm, pred, old, truth, ref, route, baseline, available, graph, selected, ranked):
    member = pred["membership"]
    new = (member >= 0) & (old < 0)
    selected_level = pred["level"]
    owners = {}
    for k in np.unique(member[new]):
        forest = truth[(member == k) & (old >= 0) & (truth >= 0)]
        owners[int(k)] = int(np.bincount(forest).argmax()) if len(forest) else None
    nodes = {a["id"]: a for a in selected["nodes"]}
    old_nodes = {a["id"]: a for a in baseline["nodes"]}
    rows = []
    for i in np.flatnonzero(new):
        k = int(member[i])
        expected = int(ref["owner"][i]) if ref["qualified"][i] else 0
        m = owners[k]
        side = 2 if pred["semantic"][i] == 2 else pred["side"][i]
        correct_part = bool(pred["semantic"][i] == ref["part"][i])
        prior_node = old_nodes.get(graph["overlap_nodes"].get(k))
        current_node = nodes.get(k)
        shift = (float(np.linalg.norm(np.asarray(current_node["median"]) - prior_node["median"]))
                 if prior_node is not None and current_node is not None else None)
        candidates = [int(cid) for cid, (_, labels, _) in ranked.items() if expected > 0 and labels.get(k) == expected]
        if bool(candidates) != bool(available[i]):
            raise ValueError("Recovered point candidate trace does not reconcile")
        full = bool(expected > 0 and expected == selected_level[i] and correct_part and side == ref["side"][i])
        rows.append({"sid": sid, "arm": arm, "vertex": int(i), "original_terminal": str(route[i]),
                     "true_part": int(ref["part"][i]), "true_level": expected,
                     "predicted_part": int(pred["semantic"][i]), "cluster": k, "qualified": bool(ref["qualified"][i]),
                     "correct_part": correct_part,
                     "correct_instance": bool(m == truth[i] and correct_part) if m is not None and truth[i] >= 0 else None,
                     "graph_node": current_node is not None, "degree": graph["degree"].get(k, 0),
                     "center_displacement_mm": shift, "correct_candidates": candidates,
                     "any_correct_candidate": bool(candidates), "final_level": int(selected_level[i]),
                     "correct_final_level": bool(expected > 0 and expected == selected_level[i]),
                     "correct_full_identity": full})
    return rows


def evaluate_case(root, v25, out, v17, sid, cfg, v18):
    packet = sealed(out/"representation"/f"{sid}.json")
    ev25 = v25/"evaluator"/f"{sid}.npz"
    evcard = sealed(ev25.with_suffix(".json"))
    check(ev25, evcard["sha256"])
    v25_data = npz(ev25)
    oldp = v25/"actor"/f"{sid}.npz"
    oldcard = sealed(oldp.with_suffix(".json"))
    check(oldp, oldcard["sha256"])
    measured = npz(oldp)
    original = v17/"evaluation"/f"{sid}.npz"
    archived = sealed(original.with_suffix(".json"))
    check(original, archived["reference_sha256"])
    archive = npz(original)
    old_v18 = sealed(v18/"evaluator"/f"{sid}.json")
    arm17 = sealed(v18/"actor"/"R2"/f"{sid}.json")["arm"]
    old_metrics = old_v18["arms"]["R2"]["metrics"]
    e0 = old_v18["arms"]["R0"]["metrics"]
    idx = v25_data["fixed_index"]
    np.testing.assert_array_equal(idx, archive[f"{arm17}_fixed_index"])
    np.testing.assert_array_equal(measured["vertex_index"], archive[f"{arm17}_vertex_index"])
    for a, k in (("owner", "level"), ("part", "part"), ("side", "side")):
        np.testing.assert_array_equal(v25_data[a], archive[f"{arm17}_reference_{k}"])
    reference = {k: v25_data[k] for k in ("part", "owner", "side", "qualified")}
    owner, qualified = reference["owner"], reference["qualified"]
    base_fixed = archive[f"{arm17}_fixed_correct"]
    e0_fixed = archive["E0_fixed_correct"]
    lumbar = archive["part"] < 3
    n_lumbar = int(lumbar.sum())
    shared_e0 = archive["E0_fixed_index"] >= 0
    protocol = read_json(V18)
    results, masks, events, strict_rows, tiny_rows = {}, {}, [], [], []
    for arm, variant in cfg["arms"].items():
        folder = out/"actor"/arm/sid
        seal = sealed(folder/"routing_replay.json")
        check(folder/"actor.json", seal["actor"])
        card = sealed(folder/"actor.json")
        check(folder/"prediction.npz", card["sha256"])
        pred = npz(folder/"prediction.npz")
        np.testing.assert_array_equal(pred["vertex_index"], measured["vertex_index"])
        np.testing.assert_array_equal(pred["membership"], measured[f"{variant}_membership"])
        np.testing.assert_array_equal(pred["semantic"], measured[f"{variant}_semantic"])
        ranked, item, labels = selected_map(pred, card)
        if arm == "D0":
            baseline = {**card, "membership": pred["membership"]}
            base_level = pred["level"]
        graph = graph_summary(pred, card, baseline)
        counts = reference_counts(pred["membership"], owner, qualified)
        min_nodes = protocol["minimum_qualified_cluster_vertices"]
        purity = protocol["minimum_cluster_owner_purity"]
        owners = {k: int(c.argmax()) for k, c in counts.items()
                  if int(c.sum()) >= min_nodes and c.max() >= purity*c.sum()}
        candidates, best, available = candidate_scores(ranked, counts, qualified, owner, owners, card, protocol)
        good = qualified & (pred["level"] == owner)
        old_good = qualified & (base_level == owner)
        actual = int(good.sum())
        fixed = fixed_correct(pred, archive, idx, pred["level"])
        own = measure(fixed, base_fixed, e0_fixed, idx >= 0, shared_e0, lumbar)
        rp = packet["arms"][arm]["representation"]
        cap = rp["oracle"]
        candidate = best["native"]
        n = int(qualified.sum())
        if not 0 <= actual <= candidate <= cap <= n:
            raise ValueError("Native oracle decomposition does not reconcile")
        if arm == "D0":
            if (actual, candidate, cap, n, own["full"], own["lumbar"]) != tuple(
                    old_metrics[a] for a in ("actual", "O2", "O1", "qualified", "fixed_full", "fixed_lumbar")):
                raise ValueError(f"{sid}: D0 baseline metrics differ from V18")
            np.testing.assert_array_equal(fixed, base_fixed)
        sq = packet["arms"][arm]["semantic_sacrum"]
        raw = rp["anchor"]
        anchor = card["numbering"]["anchor"]
        selected_edge = anchor["s"] if anchor.get("valid") else None
        ref_edge = raw["reference_edge_mm"]
        anchor_slots = sorted({slot for row in candidates for slot in row["anchor_ids"]})
        graph_starts = {
            family: sorted({(anchor_id, t["start"]) for partition in g["absolute_candidates"]
                            for component in partition for t in component["translations"] for anchor_id in t["passed"]})
            for family, g in card["graph_arms"].items()
        }
        representations = {k: rp[k] for k in ("oracle", "unclustered", "mixed")}
        states = {name: {k: status.get(k) for k in ("incumbent", "incumbent_admissible", "status",
                   "certified", "decoder", "gap")} for name, status in card["solvers"].items()}
        histogram = Counter((pred["level"][qualified & (pred["level"] > 0)] - owner[qualified & (pred["level"] > 0)]).tolist())
        for r in packet["arms"][arm]["strict_events"]:
            new = r["new"]
            k = new["cluster"] if new else None
            strict_rows.append({"sid": sid, "cohort": packet["cohort"], "arm": arm, "identity": r["identity"],
                                "reason": r["reason"], "lost": r["lost_strict"], "gained": r["gained_strict"],
                                "old_75": r["old_75"], "new_75": r["new_75"],
                                "old_purity": r["old"]["purity"] if r["old"] else None,
                                "new_purity": new["purity"] if new else None,
                                "old_coverage": r["old"]["coverage"] if r["old"] else None,
                                "new_coverage": new["coverage"] if new else None,
                                "added": len(r["gain_vertices"]), "removed": len(r["lost_vertices"]),
                                "node": k in graph["degree"] or k in graph["overlap_nodes"],
                                "degree": graph["degree"].get(k, 0), "final_level": labels.get(k),
                                "membership_changes": r["contamination"]})
        for r in packet["arms"][arm]["tiny"]:
            k = r["instance_id"]
            tiny_rows.append({"sid": sid, "cohort": packet["cohort"], "arm": arm,
                              **{a: b for a, b in r.items() if a != "vertices"},
                              "degree": graph["degree"].get(k, 0), "final_level": labels.get(k),
                              "candidate_mentions": sum(k in row[1] for row in ranked.values())})
        event = recovered_rows(sid, arm, pred, baseline["membership"], v25_data["instance"], reference,
                               measured["S0_routing"], baseline, available, graph, card, ranked)
        recovered = [x for x in event if x["qualified"]]
        events.extend(event)
        scope_cat = {}
        for comparator, data in (("vs_same", old_metrics), ("vs_R0", e0)):
            threshold = cfg["promotion"]["catastrophe_threshold"]
            scope_cat[comparator] = bool(data["fixed_lumbar"] >= threshold*n_lumbar > own["lumbar"])
        metrics = {"native": actual, "native_den": n, "full_den": len(idx), "lumbar_den": n_lumbar,
                   **own, **representations, "candidate_oracle": candidate, "candidate_id_best": best["id"],
                   "representation_gap": n-cap, "generation_gap": cap-candidate, "selection_gap": candidate-actual,
                   "candidates": len(candidates), "ranked_candidates": sum(c["rank"] is not None for c in candidates),
                   "selected_id": item["identity"], "selected_rank": item.get("rank"), "best_rank": best["rank"],
                   "selected_fallback": item["identity"] == 0, "p2_reason": card["p2"][str(item["identity"])]["reason"],
                   "native_assigned": int((qualified & (pred["level"] > 0)).sum()),
                   "native_gain": int((~old_good & good).sum()), "native_damage": int((old_good & ~good).sum()),
                   "native_preserved": int((old_good & good).sum()),
                   "assigned_support_change": int((qualified & ((base_level > 0) != (pred["level"] > 0))).sum()),
                   "newly_catastrophic": scope_cat, "shift_histogram": histogram,
                   "graph": {k: v for k, v in graph.items() if k not in ("overlap_nodes", "degree")},
                   **relative_metrics(labels, owners, card["edges"], counts, protocol),
                   "solver_fallbacks": sum(not x["incumbent"] for x in states.values()), "solvers": states,
                   "solver_failures": sum(not x["incumbent"] and x["decoder"] != "confidence forest" for x in states.values()),
                   "valid_sacrum_starts": len({item for values in graph_starts.values() for item in values}),
                   "valid_sacrum_start_pairs": graph_starts, "candidate_anchor_indices": anchor_slots,
                   "selected_edge_mm": selected_edge, "selected_source": anchor.get("source"),
                   "selected_error_mm": abs(selected_edge-ref_edge) if selected_edge is not None and ref_edge is not None else None,
                   "selected_edge_changed": selected_edge != (results["D0"]["selected_edge_mm"] if arm != "D0" else selected_edge),
                   "raw_edge_mm": seal["raw_edge_mm"], "retained_measured_sacrum_regions": seal["region_count"],
                   "sacrum_precision": sq["precision"], "sacrum_recall": sq["recall"], "sacrum_f1": sq["f1"],
                   "added_sacrum_members": rp["added_sacrum_members"],
                   "recovered_lumbar": len(recovered), "recovered_candidate": sum(r["any_correct_candidate"] for r in recovered),
                   "recovered_numbered": sum(r["correct_final_level"] for r in recovered),
                   "recovered_full": sum(r["correct_full_identity"] for r in recovered),
                   "recovered_correct_instance": sum(r["correct_instance"] is True for r in recovered),
                   "recovered_instance_evaluable": sum(r["correct_instance"] is not None for r in recovered),
                   "lost_strict": sum(r["lost_strict"] for r in packet["arms"][arm]["strict_events"]),
                   "gained_strict": sum(r["gained_strict"] for r in packet["arms"][arm]["strict_events"]),
                   "seconds": card["seconds"], "actor_sha256": seal["actor"],
                   **{f"instance_{k}": packet["arms"][arm]["quality"][k] for k in (
                       "matched_50", "matched_75", "fragmented", "tiny", "clusters")},
                   **flatten_fixed(rp["fixed"])}
        results[arm] = metrics
        masks[arm] = {"native": good, "candidate": available, "fixed": fixed,
                      "new_members": (pred["membership"] >= 0) & (baseline["membership"] < 0)}
        receipt(out/"evaluator"/"candidates"/arm/f"{sid}.json", {"best": best, "selected": card["selected_id"],
                "candidates": candidates, "actor": seal["actor"]})
    e0 = {**e0, "native": e0["actual"], "native_den": e0["qualified"], "full": e0["fixed_full"],
          "lumbar": e0["fixed_lumbar"], "full_den": len(idx), "lumbar_den": n_lumbar,
          "oracle": e0["O1"], "candidate_oracle": e0["O2"]}
    package = out/"evaluator"/f"{sid}.npz"
    sha = emit(package, **reference, **{f"{a}_{k}": v for a, d in masks.items() for k, v in d.items()})
    receipt(package.with_suffix(".json"), {"sid": sid, "cohort": packet["cohort"], "scores": results, "E0": e0, "sha256": sha})
    return {"sid": sid, "cohort": packet["cohort"], "scores": results, "E0": e0}, events, strict_rows, tiny_rows


SUM_FIELDS = ("native", "native_den", "full", "full_den", "lumbar", "lumbar_den", "oracle", "candidate_oracle",
              "unclustered", "mixed", "representation_gap", "generation_gap", "selection_gap", "native_assigned",
              "native_gain", "native_damage", "native_preserved", "assigned_support_change",
              "candidates", "ranked_candidates", "valid_sacrum_starts", "selected_fallback", "solver_fallbacks", "solver_failures",
              "relative_edges_correct", "relative_edges_assigned", "relative_edges_qualified",
              "L5_correct_nodes", "L5_predicted_nodes", "L5_true_nodes",
              "selected_edge_changed", "added_sacrum_members", "recovered_lumbar", "recovered_candidate", "recovered_numbered",
              "recovered_full", "recovered_correct_instance", "recovered_instance_evaluable",
              "instance_matched_50", "instance_matched_75", "instance_fragmented", "instance_tiny", "instance_clusters",
              "lost_strict", "gained_strict", "fixed_optimal_level_full", "fixed_optimal_level_lumbar", "seconds")


def summarize(rows, cfg):
    output = []
    for cohort in (*COHORTS, "all44"):
        cases = [r for r in rows if r["cohort"] == cohort or cohort == "all44"]
        for arm in ("E0", *cfg["arms"]):
            detail = [r["E0"] if arm == "E0" else r["scores"][arm] for r in cases]
            r = {"arm": arm, "cohort": cohort, "anatomies": len(cases),
                 **{k: sum(x[k] for x in detail) for k in SUM_FIELDS if k in detail[0]}}
            for k in ACCURACY:
                per = [a[k] / a[f"{k}_den"] for a in detail]
                r[f"{k}_macro"], r[f"{k}_median"], r[f"{k}_worst"] = float(np.mean(per)), float(np.median(per)), min(per)
            if arm != "E0":
                for comparator, ref in (("vs_same", [v["scores"]["D0"] for v in cases]), ("vs_R0", [v["E0"] for v in cases])):
                    p = {"catastrophes": [a["sid"] for a, v in zip(cases, detail, strict=True)
                                          if v["newly_catastrophic"][comparator]]}
                    for scope in ("full", "lumbar"):
                        totals = {key: sum(a[comparator][scope][key] for a in detail)
                                  for key in ("preserved", "gained", "damaged")}
                        n = totals["preserved"] + totals["damaged"]
                        diffs = [(a[scope]-b[scope], a[f"{scope}_den"]) for a,b in zip(detail, ref, strict=True)]
                        p[scope] = {**totals, "rate": totals["preserved"] / n, "delta_ci": boot(diffs, cfg),
                                    "improved_anatomies": sum(x > 0 for x, _ in diffs)}
                    r[comparator] = p
                r["native_ci_vs_D0"] = boot([(a["native"] - b["scores"]["D0"]["native"], a["native_den"])
                                             for a,b in zip(detail, cases, strict=True)], cfg)
                for key in ("precision", "recall", "f1"):
                    r[f"sacrum_macro_{key}"] = float(np.mean([x[f"sacrum_{key}"] for x in detail]))
                paired = [(a["selected_error_mm"], b["scores"]["D0"]["selected_error_mm"])
                          for a,b in zip(detail, cases, strict=True)
                          if a["selected_error_mm"] is not None and b["scores"]["D0"]["selected_error_mm"] is not None]
                r["selected_anchor_lost"] = sum(a["selected_edge_mm"] is None and b["scores"]["D0"]["selected_edge_mm"] is not None
                                               for a,b in zip(detail, cases, strict=True))
                r["selected_anchor_median_error_change_mm"] = float(np.median([a-b for a,b in paired])) if paired else None
                r["raw_anchor_max_shift_mm"] = max((abs(a["raw_edge_mm"] - b["scores"]["D0"]["raw_edge_mm"])
                                                   for a,b in zip(detail, cases, strict=True) if a["raw_edge_mm"] is not None), default=0.)
                r["selected_anchor_max_error_increase_mm"] = max((a-b for a,b in paired), default=0.)
                r["systematic_shifts"] = [a["sid"] for a,v in zip(cases,detail,strict=True) if v["relative_conditioned_shift"]]
            output.append(r)
    return output


def decision(cohorts, cfg):
    by = {(r["cohort"], r["arm"]): r for r in cohorts}
    threshold = cfg["promotion"]
    output = {}
    for arm in ("D1", "D2", "D3"):
        decisions = {}
        for comparator, ref in (("vs_same", "D0"), ("vs_R0", "E0")):
            failures = []
            for cohort in COHORTS:
                a, b = by[cohort, arm], by[cohort, ref]
                measurement = a[comparator]
                if any(a[k] < b[k] for k in ("full", "lumbar")):
                    failures.append(f"{cohort} fixed identity regression")
                if any(measurement[k]["rate"] < threshold["min_preservation"] for k in ("full","lumbar")):
                    failures.append(f"{cohort} shared preservation below 99%")
                if measurement["catastrophes"]:
                    failures.append(f"{cohort} newly catastrophic")
                if comparator == "vs_same" and a["native"] <= b["native"] and cohort == "D28":
                    failures.append("D28 native numbering does not improve")
                if comparator == "vs_same" and a["native"] < b["native"] and cohort != "D28":
                    failures.append(f"{cohort} native regression")
                if cohort == "D28" and (a["lumbar"]-b["lumbar"] < threshold["min_d28_lumbar_gain"]
                        or measurement["lumbar"]["improved_anatomies"] < threshold["min_d28_improved_anatomies"]
                        or measurement["lumbar"]["delta_ci"][0] <= threshold["minimum_d28_lumbar_ci_lower"]):
                    failures.append("D28 fixed lumbar efficacy")
                orig = by[cohort, "D0"]
                if (a["selected_anchor_lost"] or a["raw_anchor_max_shift_mm"] > threshold["max_raw_edge_shift_mm"]
                        or a["selected_anchor_max_error_increase_mm"] > threshold["max_selected_edge_error_increase_mm"]
                        or any(orig[f"sacrum_macro_{k}"] - a[f"sacrum_macro_{k}"] > threshold["max_sacrum_macro_drop"]
                               for k in ("precision", "recall", "f1"))):
                    failures.append(f"{cohort} Sacrum protection")
            decisions[comparator] = {"passes": not failures, "failures": failures}
        output[arm] = {"capacity_improved": all(by[c, arm]["oracle"] > by[c, "D0"]["oracle"] for c in COHORTS),
                       **decisions, "complete_promotion": all(x["passes"] for x in decisions.values())}
    return output


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "v25", "out"):
        p.add_argument(name, type=Path)
    a = p.parse_args()
    cfg = read_json(PROTOCOL)
    digest = lock(a.root,a.v25,a.out)
    baseline_gate = sealed(a.out/"baseline_replay.json")
    if baseline_gate["protocol"] != digest:
        raise ValueError("Baseline replay used a different lock")
    _, v17, plan = inputs(a.root, V18)
    v18 = a.root/"stage1-model-b-v18"
    evaluator = Path(__file__)
    evaluator_path = a.out/"evaluator_lock.json"
    if not evaluator_path.exists():
        receipt(evaluator_path, {"file": file_sha256(evaluator), "protocol": digest})
    evaluator_lock = sealed(evaluator_path)
    check(evaluator, evaluator_lock["file"])
    if evaluator_lock["protocol"] != digest:
        raise ValueError("Evaluator received a different protocol lock")
    rows, events, strict, tiny = [], [], [], []
    for sid in sorted(plan["cases"]):
        row, new, matches, small = evaluate_case(a.root, a.v25, a.out, v17, sid, cfg, v18)
        rows.append(row)
        events.extend(new)
        strict.extend(matches)
        tiny.extend(small)
        print(sid, {arm: (r["native"], r["candidate_oracle"], r["lumbar"]) for arm, r in row["scores"].items()}, flush=True)
    totals = summarize(rows, cfg)
    by = {(r["cohort"], r["arm"]): r for r in totals}
    for cohort, expected in cfg["expected"].items():
        for arm in ("D0", "E0"):
            if [by[cohort, arm][k] for k in ACCURACY] != expected[arm]:
                raise ValueError(f"{cohort} {arm} exact baseline differs")
        if any(by[cohort, "D0"][k] != expected[k] for k in ("native_den", "full_den", "lumbar_den")):
            raise ValueError("Original denominators differ")
    folder = a.out/"results"
    folder.mkdir(exist_ok=True)
    for name, data in (("cohort", totals), ("per_anatomy", [
        {"sid": row["sid"], "cohort": row["cohort"], "arm": arm, **result}
        for row in rows for arm, result in {"E0": row["E0"], **row["scores"]}.items()
    ]), ("recovered_points", events), ("strict_instances", strict), ("tiny_clusters", tiny)):
        if data:
            write_csv(folder/f"{name}.csv", data)
    verdict = decision(totals, cfg)
    receipt(folder/"decision.json", {"arms": verdict, "protocol": digest})
    receipt(folder/"cohort.json", {"rows": totals, "protocol": digest})
    print(verdict, flush=True)


if __name__ == "__main__":
    main()
