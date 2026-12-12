"""Evaluate frozen V20 choices and counterfactual events on the V19 physical domains."""

import argparse
from collections import Counter
import os
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

from run_stage1_confirmation import file_sha256, read_json
from .stage1_landmark_v6_data import check, sealed
from .stage1_landmark_v18 import PROTOCOL as V18, inputs, map_from
from .stage1_landmark_v18_evaluate import reference_counts
from .stage1_landmark_v19_evaluate import (
    COMPARISONS, SCOPES, boot, case_catastrophe, oracle, summarize, write_csv,
)
from .stage1_landmark_v20 import ARMS, DEPENDENCIES, PROTOCOL
from .stage1_landmark_v20_factors import N_ARMS
from .stage1_landmark_v81_data import receipt
from .stage1_landmark_v92_evaluate import npz


PICKS = ("S0", "S1-top", "S1-accept", "S2-F4", "S2-F5", "S4", "S4-3D", "S5", "S6")
DIRECTIONS = ("S2", "F4", "S3", "S4", "S4-3D", *N_ARMS)
DIAGNOSTICS = ("s1379", "s1391", "s0058", "s0344", "s1029", "s1361", "s1123",
               "s1372", "s1233", "s1405", "s0519", "s1403", "s0720")


def measured_changes(actor, counts, maps, pool, prior, cfg):
    original = actor["original"]
    zero = np.zeros(6, dtype=int)
    node_eval = []
    for candidate, comparison in actor["baseline_comparisons"].items():
        k = int(candidate)
        old, new = pool[original].get("score"), pool[k].get("score")
        benchmark = {"S2": float(new - old) if old is not None and new is not None else None,
                     "F4": prior["candidate_energies"][str(original)]["F4"] -
                     prior["candidate_energies"][candidate]["F4"]}
        for n, row in comparison["changes"].items():
            i = int(n)
            bins = counts.get(i, zero)
            qualified = int(bins.sum())
            status = None
            before, after = int(bins[row["original"]]), int(bins[row["proposed"]])
            if qualified >= cfg["minimum_node_evaluator_points"]:
                if row["kind"] == "added":
                    status = after / qualified >= cfg["minimum_node_evaluator_fraction"] and after == int(bins.max())
                elif row["kind"] == "removed":
                    status = before == 0
                elif before != after:
                    status = after > before
            node_eval.append({"candidate": k, "node": i, "event": row["kind"], "success": status,
                              "qualified": qualified, "before_correct": before, "after_correct": after,
                              "conditional": row["conditional_margin"], "external": row["external_margin"],
                              "robust": row["lower"], **benchmark,
                              "emitted": k == actor["selected"], "top": k == actor["proposed"]})
    return node_eval


def pair_receipts(actor, inventory, maps, counts, old, cfg):
    measured = []
    no_ownership = np.zeros(6, dtype=int)
    for row in actor["comparisons"]:
        left, right = row["left"], row["right"]
        a, b = maps[left], maps[right]
        common = a.keys() & b.keys()
        common_delta = sum(int(counts.get(i, no_ownership)[b[i]] - counts.get(i, no_ownership)[a[i]]) for i in common)
        utility = old["candidate_metrics"]
        complete_delta = utility[str(right)]["native"] - utility[str(left)]["native"]
        if max(abs(common_delta), abs(complete_delta)) < cfg["minimum_comparison_points"]:
            continue
        score = actor["scores"]
        al = old["actor_energies"][str(left)]
        bl = old["actor_energies"][str(right)]
        first, second = inventory[left].get("score"), inventory[right].get("score")
        if first is None or second is None:
            continue
        margins = {"S2": second - first, "F4": al["F4"] - bl["F4"], "S3": row["advantage"]}
        margins["S4"] = score[str(left)]["N0"] - score[str(right)]["N0"]
        for name in ("S4-3D", *N_ARMS):
            margins[name] = score[str(left)][name] - score[str(right)][name]
        measured.append({"left": left, "right": right, "common_delta": common_delta, "complete_delta": complete_delta,
                         "same_support": row["same_support"], "exact_shift": row["exact_shift"],
                         "group_changed": row["group_changed"], "margins": margins})
    return measured


def audit_case(root, out, sid, v17, cfg):
    archive = root / cfg["archive"]
    actor_path = out / "actor" / f"{sid}.json"
    actor = sealed(actor_path)
    check(PROTOCOL, actor["input"]["protocol"])
    check(DEPENDENCIES, actor["input"]["dependency"])
    actor19 = archive / "actor" / f"{sid}.json"
    check(actor19, actor["input"]["v19_actor"])
    prior = sealed(actor19)
    inventory = archive / "inventory" / f"{sid}.json"
    check(inventory, actor["input"]["inventory"])
    pool = {c["identity"]: c for c in sealed(inventory)["maps"]}
    maps = {k: map_from(c) for k, c in pool.items()}
    old = sealed(archive / "evaluator" / f"{sid}.json")
    if old["actor_sha256"] != actor["input"]["v19_actor"]:
        raise ValueError("V19 actor and evaluator archives disagree")
    reference = v17 / "evaluation" / f"{sid}.npz"
    check(reference, old["reference_sha256"])
    r = npz(reference)
    src = Path(prior["input"]["prediction"])
    check(src, actor["input"]["prediction"])
    pred = npz(src)
    v18_path = root / "stage1-model-b-v18" / "actor" / "R2" / f"{sid}.json"
    check(v18_path, prior["input"]["archive_sha256"])
    upstream = sealed(v18_path)["arm"]
    np.testing.assert_array_equal(pred["vertex_index"], r[f"{upstream}_vertex_index"])
    owner = r[f"{upstream}_reference_level"]
    part = r[f"{upstream}_reference_part"]
    qualified = (owner > 0) & np.isin(part, (0, 1, 2))
    counts = reference_counts(pred["membership"], owner, qualified)
    bindings = {"S0": "F0", "S1-top": "S2", "S1-accept": "F0", "S2-F4": "F4", "S2-F5": "F5"}
    selection = {}
    cat = cfg["gate"]["catastrophic_lumbar_accuracy"]
    for arm, order in actor["ranks"].items():
        chosen = order[0]
        m = old["candidate_metrics"][str(chosen)]
        top = [old["candidate_metrics"][str(k)]["native"] for k in order]
        if arm in bindings and chosen != old["selection"][bindings[arm]]["id"]:
            raise ValueError(f"Archived comparator failed to reproduce for {sid} {arm}")
        selection[arm] = {"id": chosen, **m, "native_regret": old["pool_oracle"] - m["native"],
                          "rank_best": next((i + 1 for i, n in enumerate(top) if n == old["pool_oracle"]), None),
                          "top3": max(top[:3]), "top5": max(top[:5]),
                          "newly_catastrophic": {
                              c: case_catastrophe(m, {"fixed_lumbar": old["baseline"][c]["lumbar"]},
                                                  old["denominators"]["lumbar"], cat) for c in COMPARISONS}}
    pairs = pair_receipts(actor, pool, maps, counts, {**old, "actor_energies": prior["candidate_energies"]}, cfg)
    changes = measured_changes(actor, counts, maps, pool, prior, cfg)
    same = {k: old[k] for k in ("sid", "cohort", "denominators", "baseline", "comparators", "perfect",
                               "pool_oracle", "shared_same", "candidate_metrics", "structural_oracle", "oracle_id")}
    record = {**same, "selection": selection, "pairs": pairs, "events": changes, "reason": actor["reason"],
              "proposed": actor["proposed"], "original": actor["original"], "selected": actor["selected"],
              "redundancy": actor["redundancy"], "counts": actor["counts"], "seconds": actor["seconds"],
              "actor_sha256": file_sha256(actor_path), "reference_sha256": old["reference_sha256"]}
    receipt(out / "evaluator" / f"{sid}.json", record)
    return record


def pair_tables(rows, cfg):
    table = []
    for target in ("common_delta", "complete_delta"):
        for subset in ("any", "same_support", "group_changed", "exact_shift"):
            by_case = [[p for p in r["pairs"] if abs(p[target]) >= cfg["minimum_comparison_points"]
                        and (subset == "any" or p[subset])] for r in rows]
            for arm in DIRECTIONS:
                n = sum(map(len, by_case))
                used, stats = 0, []
                confident_wrong = ties = 0
                for rr in by_case:
                    chosen = [p for p in rr if p["margins"][arm] is not None]
                    if not chosen:
                        continue
                    delta = np.array([p["margins"][arm] * np.sign(p[target]) for p in chosen])
                    reference = np.array([p["margins"]["S2"] * np.sign(p[target]) for p in chosen])
                    f4 = np.array([p["margins"]["F4"] * np.sign(p[target]) for p in chosen])
                    tol = cfg["tie_tolerance"]
                    score = lambda x: (x > tol) + .5 * (abs(x) <= tol)
                    stats.append((float(score(delta).mean()), float(score(reference).mean()), float(score(delta).sum()),
                                  float(score(f4).mean())))
                    ties += int((abs(delta) <= tol).sum())
                    if arm in ("S3", "S4", "S4-3D", *N_ARMS):
                        confident_wrong += int((delta < -cfg["replacement_energy_margin"]).sum())
                    used += len(chosen)
                if stats:
                    macro, baseline = np.asarray(stats)[:, :2].mean(0)
                    interval = boot([(p-q, 1) for p, q, _, _ in stats], cfg)
                    table.append({"target": target, "subset": subset, "arm": arm, "pairs": n, "used": used,
                                  "cases": len(stats), "macro": macro, "pooled": sum(x[2] for x in stats)/used,
                                  "delta_s2_matched": macro-baseline, "delta_ci": interval, "ties": ties,
                                  "delta_f4_matched": macro-float(np.mean([x[3] for x in stats])),
                                  "delta_f4_ci": boot([(p-f, 1) for p, _, _, f in stats], cfg),
                                  "incorrect_large_margin": confident_wrong if arm not in ("S2", "F4") else None})
    return table


def binary_stats(truth, score, threshold):
    y, score = np.asarray(truth, dtype=bool), np.asarray(score)
    n = int(y.sum())
    m = len(y) - n
    preds = score > threshold
    tp, fp = int((y & preds).sum()), int((~y & preds).sum())
    auc = float((rankdata(score)[y].sum()-n*(n+1)/2)/(n*m)) if n and m else None
    return {"examples": len(y), "positive": n, "tp": tp, "fp": fp,
            "precision": tp/(tp+fp) if tp+fp else None, "recall": tp/n if n else None,
            "balanced_accuracy": .5*(tp/n + (m-fp)/m) if n and m else None, "auc": auc}


def event_tables(rows, cfg):
    table = []
    for kind in ("added", "reassigned", "removed"):
        for source in ("conditional", "external", "robust", "S2", "F4"):
            per_case = []
            used = []
            for q in rows:
                data = [r for r in q["events"] if r["event"] == kind and r["success"] is not None and r[source] is not None]
                if not data:
                    continue
                used.extend(data)
                per_case.append(binary_stats([r["success"] for r in data], [r[source] for r in data],
                                              cfg["replacement_event_margin"] if source not in ("S2", "F4") else 0))
            if not used:
                continue
            aggregate = binary_stats([r["success"] for r in used], [r[source] for r in used],
                                     cfg["replacement_event_margin"] if source not in ("S2", "F4") else 0)
            table.append({"event": kind, "source": source, "anatomies": len(per_case), **aggregate,
                          **{f"macro_{k}": float(np.mean(d)) if len(d := [r[k] for r in per_case if r[k] is not None]) else None
                             for k in ("auc", "balanced_accuracy", "precision", "recall")}})
    for participant in ("top", "emitted"):
        for kind in ("added", "reassigned", "removed"):
            # Scope is the entire eligible native support, including unknown/tied node classification.
            collected = [r for q in rows for r in q["events"] if r[participant] and r["event"] == kind]
            p = sum(r["success"] is True for r in collected)
            n = sum(r["success"] is False for r in collected)
            considered = sum(r["success"] is True for q in rows for r in q["events"] if r["event"] == kind and
                             (participant == "emitted" or r["top"]))
            table.append({"event": kind, "source": participant, "events": len(collected), "correct": p, "incorrect": n,
                          "ambiguous_or_unqualified": len(collected)-p-n, "precision": p/(p+n) if p+n else None,
                          "candidate_event_recall": p/considered if considered else None,
                          "native_gained": sum(max(0, r["after_correct"]-r["before_correct"]) for r in collected),
                          "native_damaged": sum(max(0, r["before_correct"]-r["after_correct"]) for r in collected)})
    return table


def gate(tables, cfg, reference):
    limits = cfg["gate"]
    failures = []
    for cohort, table in tables.items():
        arm = table["S6"]
        base = table["S0" if reference == "vs_same" else "R0"]
        for scope in SCOPES:
            required = limits["minimum_d28_lumbar_gain"] if scope == "lumbar" and cohort == "D28" else 0
            if arm[scope] - base[scope] < required:
                failures.append(f"{cohort} {scope} net improvement")
            if arm[reference][scope]["ratio"] < limits["minimum_preservation"]:
                failures.append(f"{cohort} {scope} preservation")
        if arm[reference]["catastrophes"]:
            failures.append(f"{cohort} catastrophic lumbar cases")
        if cohort == "D28" and arm[reference]["lumbar"]["fixed_improved_cases"] < limits["minimum_improved_d28_anatomies"]:
            failures.append("D28 multiple improved anatomies")
    return {"pass": not failures, "failures": failures}


def frontiers(cohorts, cfg):
    results = []
    for cohort, rows in cohorts.items():
        for ref in COMPARISONS:
            for bps in cfg["preservation_bps"]:
                for scope in SCOPES:
                    results.append({"cohort": cohort, "reference": ref, "bps": bps, "objective": scope,
                                    **oracle(rows, [ref], bps, cfg, scope)})
        results.append({"cohort": cohort, "reference": "both", "bps": 100, "objective": "lumbar",
                        **oracle(rows, COMPARISONS, 100, cfg, "lumbar", promote=True)})
    return results


def emit_tables(out, cohorts, table, pair, event, frontier, cfg):
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / "per_cohort.csv", [{"cohort": c, "arm": k,
              **{n: z for n, z in u.items() if n not in COMPARISONS},
              **{f"{v}_{l}_{t}": z for v in COMPARISONS if v in u for l in SCOPES for t, z in u[v][l].items()}}
              for c, items in table.items() for k, u in items.items()])
    write_csv(out / "per_anatomy.csv", [{"anatomy": r["sid"], "cohort": c, "arm": a, "candidate": q["id"],
              **{k: q[k] for k in ("full", "lumbar", "native", "native_assigned", "native_regret", "rank_best", "top3", "top5")},
              **{f"{k}_den": v for k, v in r["denominators"].items()},
              "candidate_oracle": r["pool_oracle"], "cluster_oracle": r["perfect"], "reason": r["reason"] if a == "S6" else None,
              "catastrophic_vs_same": q["newly_catastrophic"]["vs_same"], "catastrophic_vs_E0": q["newly_catastrophic"]["vs_R0"],
              **{f"{v}_{l}_{k}": z for v in COMPARISONS for l in SCOPES for k, z in q[v][l].items()}}
              for c, rows in cohorts.items() for r in rows for a, q in r["selection"].items()])
    write_csv(out / "matched_pairs.csv", [{"cohort": c, **row} for c, rows in pair.items() for row in rows])
    write_csv(out / "events.csv", [{"cohort": c, **row} for c, rows in event.items() for row in rows])
    write_csv(out / "frontier.csv", frontier)
    write_csv(out / "redundancy.csv", [{"cohort": c, "anatomy": r["sid"], "feature_pair": k,
              "neural_entropy_rank": r["redundancy"]["neural_entropy_rank"],
              "neural_90_percent_variance_rank": r["redundancy"]["neural_90_percent_variance_rank"],
              **stats} for c, rr in cohorts.items() for r in rr for k, stats in r["redundancy"]["pairs"].items()])
    report = {"cohorts": table, "pairs": pair, "events": event, "frontier": frontier,
              "component": gate(table, cfg, "vs_same"), "complete": gate(table, cfg, "vs_R0"),
              "jobs": {"evaluator": os.getenv("SLURM_JOB_ID")},
              "cohort_counts": {c: {"cases": len(rr), "accepted": sum(r["selected"] != r["original"] for r in rr),
                                   "seconds": sum(r["seconds"] for r in rr), "reasons": dict(Counter(r["reason"] for r in rr)),
                                   **{k: sum(r["counts"][k] for r in rr) for k in ("nodes", "edges", "neural", "maps")}}
                                for c, rr in cohorts.items()}}
    receipt(out / "summary.json", report)
    print("V20 gate", report["component"], "versus E0", report["complete"], flush=True)


def evaluate(root, out, historical):
    cfg = read_json(PROTOCOL)
    _, v17, manifest = inputs(root, V18)
    lock = out / "d28_lock.json"
    if historical:
        locked = sealed(lock)
        check(PROTOCOL, locked["protocol"])
        for sid, sha in locked["actor_receipts"].items():
            check(out / "actor" / f"{sid}.json", sha)
    cohorts = dict.fromkeys(("D28", "calibration", "retrospective") if historical else ("D28",))
    cohorts = {k: [] for k in cohorts}
    for sid, case in sorted(manifest["cases"].items()):
        cohort = case["cohort"]
        if cohort in cohorts:
            r = (sealed(out / "evaluator" / f"{sid}.json") if historical and cohort == "D28"
                 else audit_case(root, out, sid, v17, cfg))
            cohorts[cohort].append(r)
    table = {k: summarize(rows, cfg, ARMS) for k, rows in cohorts.items()}
    pair = {k: pair_tables(rows, cfg) for k, rows in cohorts.items()}
    event = {k: event_tables(rows, cfg) for k, rows in cohorts.items()}
    frontier = frontiers(cohorts, cfg)
    baseline = sealed(root / cfg["archive"] / "results" / "summary.json")
    # Oracle choices may have ties. Verify the certified objective and damage metrics.
    archived = {(r["cohort"], r["reference"], r["bps"], r["objective"]): r for r in baseline["frontier"]}
    for r in frontier:
        a = archived[(r["cohort"], r["reference"], r["bps"], r["objective"])]
        if any(a.get(k) != r.get(k) for k in ("status", "full", "lumbar", "budgets", "gap")):
            raise ValueError("Simultaneous preservation frontier did not reproduce")
    d28 = table["D28"]["S0"]
    if (d28["native"], d28["full"], d28["lumbar"]) != (28652, 43920, 11479):
        raise ValueError("Frozen R2 failed to reproduce")
    if historical:
        emit_tables(out / "results", cohorts, table, pair, event, frontier, cfg)
    else:
        receipt(lock, {"protocol": file_sha256(PROTOCOL), "actor_receipts": {
            r["sid"]: r["actor_sha256"] for r in cohorts["D28"]}, "component": gate(table, cfg, "vs_same"),
            "arm": cfg["primary_evidence"], "job": os.getenv("SLURM_JOB_ID")})
        print("V20 D28 locked", gate(table, cfg, "vs_same"), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--historical", action="store_true")
    args = p.parse_args()
    evaluate(args.root, args.output, args.historical)
