"""Evaluate sealed V19 decisions on archived physical and native reference domains."""

import argparse
import csv
from itertools import combinations
import os
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp

from run_stage1_confirmation import file_sha256, read_json
from .stage1_landmark_v6_data import check, sealed
from .stage1_landmark_v164_actor import point_labels, point_signature
from .stage1_landmark_v18 import PROTOCOL as V18, inputs, map_from
from .stage1_landmark_v18_evaluate import fixed_correct, measure
from .stage1_landmark_v19 import PROTOCOL
from .stage1_landmark_v19_factors import ARMS
from .stage1_landmark_v81_data import receipt
from .stage1_landmark_v92_evaluate import npz


SCOPES = ("full", "lumbar")
COMPARISONS = ("vs_same", "vs_R0")


def boot(data, cfg):
    a = np.asarray(data, dtype=float)
    if len(a) == 0:
        return None
    rng = np.random.default_rng(cfg["bootstrap_seed"])
    sample = a[rng.integers(len(a), size=(cfg["bootstrap_draws"], len(a)))].sum(axis=1)
    return np.quantile(np.divide(sample[:, 0], sample[:, 1], where=sample[:, 1] != 0,
                                 out=np.zeros(len(sample))), (.025, .975)).tolist()


def pair_scores(pool, metrics, actor, cfg):
    labels = {k: map_from(row) for k, row in pool.items()}
    score = {a: {int(k): -r[a] for k, r in actor["candidate_energies"].items()}
             for a in ARMS if a not in {"F0", "S2", "F5"}}
    score["S2"] = {k: row.get("score") for k, row in pool.items()}
    receipts = []
    for left, right in combinations(sorted(pool), 2):
        diff = metrics[str(right)]["native"] - metrics[str(left)]["native"]
        if abs(diff) < cfg["minimum_comparison_points"]:
            continue
        if any(score["S2"][k] is None for k in (left, right)):
            continue
        a, b = labels[left], labels[right]
        common = a.keys() & b.keys()
        shifts = {b[i] - a[i] for i in common}
        row = {"left": left, "right": right, "native_difference": diff,
               "lumbar_difference": metrics[str(right)]["lumbar"] - metrics[str(left)]["lumbar"],
               "different_grouping": len(shifts) > 1, "different_support": a.keys() != b.keys(),
               "different_absolute": any(shifts), "exact_shift": a.keys() == b.keys() and len(shifts) == 1,
               "margins": {}}
        row["margins"] = {arm: (scores[right] - scores[left]) * np.sign(diff)
                          for arm, scores in score.items()}
        receipts.append(row)
    return receipts


def summarize_pairs(rows, cfg):
    output = {}
    arms = [a for a in ARMS if a not in {"F0", "F5"}]
    for subset in ("all", "different_grouping", "different_support", "different_absolute", "exact_shift"):
        case_lists = [[r for r in case["pairs"] if subset == "all" or r[subset]] for case in rows]
        case_lists = [r for r in case_lists if r]
        if not case_lists:
            output[subset] = {"count": 0, "cases": 0}
            continue
        output[subset] = {"count": sum(map(len, case_lists)), "cases": len(case_lists)}
        tol = cfg["tie_tolerance"]
        def contribution(pairs, arm):
            scores = np.asarray([p["margins"][arm] for p in pairs])
            return ((scores > tol) + .5 * (abs(scores) <= tol)).mean()
        baseline = [contribution(r, "S2") for r in case_lists]
        for arm in arms:
            wins = [contribution(r, arm) for r in case_lists]
            margins = np.array([p["margins"][arm] for r in case_lists for p in r])
            output[subset][arm] = {
                "macro": float(np.mean(wins)), "pooled": float(np.mean((margins > tol) + .5 * (abs(margins) <= tol))),
                "delta_s2": float(np.mean(np.array(wins) - baseline)),
                "delta_ci": boot([(a - b, 1) for a, b in zip(wins, baseline)], cfg),
                "ties": int((abs(margins) <= tol).sum()),
                "confidently_wrong": int((margins < -cfg["incorrect_confident_factor_margin"]).sum())
                if arm != "S2" else None}
    return output


def audit_case(out, v18, v17, sid, settings):
    actor_path = out / "actor" / f"{sid}.json"
    actor = sealed(actor_path)
    check(PROTOCOL, actor["protocol_sha256"])
    source = v18 / "actor" / "R2" / f"{sid}.json"
    check(source, actor["input"]["archive_sha256"])
    pool = sealed(source)
    prediction = Path(actor["input"]["prediction"])
    check(prediction, actor["input"]["prediction_sha256"])
    pred = npz(prediction)
    archive_path = v17 / "evaluation" / f"{sid}.npz"
    old = sealed(v18 / "evaluator" / f"{sid}.json")
    check(archive_path, old["reference_sha256"])
    ref = npz(archive_path)
    arm = pool["arm"]
    lumbar = ref["part"] < 3
    before, retained = ref[f"{arm}_fixed_correct"], ref["E0_fixed_correct"]
    index = ref[f"{arm}_fixed_index"]
    owner, part = (ref[f"{arm}_reference_{x}"] for x in ("level", "part"))
    qualified = (owner > 0) & np.isin(part, (0, 1, 2))
    np.testing.assert_array_equal(ref[f"{arm}_vertex_index"], pred["vertex_index"])
    cards = {row["identity"]: row for row in pool["candidates"]}
    if set(map(int, actor["candidate_energies"])) != set(cards):
        raise ValueError(f"Actor inventory mismatch {sid}")
    reference = old["arms"]["R2"]
    candidate_metrics = reference["candidate_metrics"]
    for k, row in cards.items():
        level = point_labels(pred["membership"], map_from(row))
        if point_signature(pred["vertex_index"], level) != row["point_sha256"]:
            raise ValueError(f"Archive candidate has wrong vertex identity {sid} {k}")
        good = fixed_correct(pred, ref, index, level)
        record = {"native": int(((level == owner) & qualified).sum()),
                  "native_assigned": int(((level > 0) & qualified).sum()),
                  **measure(good, before, retained, index >= 0, ref["E0_fixed_index"] >= 0, lumbar)}
        if record != candidate_metrics[str(k)]:
            raise ValueError(f"V18 evaluator reproduction mismatch {sid} {k}")
        if k == pool["selected"]:
            np.testing.assert_array_equal(level, pred["level"])
            np.testing.assert_array_equal(good, before)
    m = reference["metrics"]
    if m["O2"] != max(c["native"] for c in candidate_metrics.values()):
        raise ValueError("Archived candidate oracle changed")
    baseline_id = pool["selected"]
    rankings = actor["ranks"]
    chosen = {}
    for name, ranking in rankings.items():
        c = ranking[0]
        record = candidate_metrics[str(c)]
        top = [candidate_metrics[str(i)]["native"] for i in ranking]
        pick = actor["comparison_to_original"][str(c)]
        chosen[name] = {"id": c, **record, "newly_catastrophic": {
            comp: case_catastrophe(record, m if comp == "vs_same" else old["arms"]["R0"]["metrics"],
                                   m["fixed_lumbar_den"], settings["gate"]["catastrophic_lumbar_accuracy"])
            for comp in COMPARISONS},
            "native_regret": m["O2"] - record["native"], "rank_best": next(
                (i + 1 for i, v in enumerate(top) if v == m["O2"]), None),
            "top3": max(top[:3]), "top5": max(top[:5]),
            "changed_clusters": len(pick["changes"]), "energy_delta": pick["delta"]}
    out_record = {"sid": sid, "cohort": actor["cohort"], "denominators": {
        "full": m["fixed_full_den"], "lumbar": m["fixed_lumbar_den"], "native": m["qualified"]},
        "baseline": {"vs_same": {"full": m["fixed_full"], "lumbar": m["fixed_lumbar"]},
                     "vs_R0": {x: old["arms"]["R0"]["metrics"][f"fixed_{x}"] for x in SCOPES}},
        "comparators": {rep: old["arms"][rep]["metrics"] for rep in ("R0", "R1", "R3")},
        "selection": chosen, "perfect": m["O1"], "pool_oracle": m["O2"],
        "oracle_id": m["oracle_selected"], "structural_oracle": m["O5"],
        "candidate_metrics": candidate_metrics, "pairs": pair_scores(cards, candidate_metrics, actor, settings),
        "shared_same": {"full": int((index >= 0).sum()), "lumbar": int(((index >= 0) & lumbar).sum())},
        "original_id": baseline_id, "decision": actor["decision"], "seconds": actor["seconds"],
        "feature_replay": actor["model_b"]["validation"], "nodes": len(actor["nodes"]),
        "edges": len(actor["edges"]), "actor_sha256": file_sha256(actor_path),
        "v18_evaluator_sha256": file_sha256(v18 / "evaluator" / f"{sid}.json"),
        "reference_sha256": old["reference_sha256"]}
    receipt(out / "evaluator" / f"{sid}.json", out_record)
    return out_record


def case_catastrophe(candidate, baseline, n, threshold):
    return baseline["fixed_lumbar"] / max(1, n) >= threshold > candidate["lumbar"] / max(1, n)


def oracle(rows, references, bps, cfg, objective, promote=False):
    """Solve the multiple-choice two-domain damage frontier with exact integer budgets."""
    atoms = []
    for i, row in enumerate(rows):
        den = row["denominators"]["lumbar"]
        for k, c in row["candidate_metrics"].items():
            if any(case_catastrophe(c, {"fixed_lumbar": row["baseline"][ref]["lumbar"]}, den,
                                    cfg["gate"]["catastrophic_lumbar_accuracy"]) for ref in references):
                continue
            atoms.append((i, int(k), c))
    if any(not any(i == atom[0] for atom in atoms) for i in range(len(rows))):
        return {"status": "infeasible", "reason": "no noncatastrophic candidate for a case"}
    matrices = [[i == j for i, _, _ in atoms] for j in range(len(rows))]
    lower, upper = [1] * len(rows), [1] * len(rows)
    budgets = {}
    for ref in references:
        budgets[ref] = {}
        for scope in SCOPES:
            totals = [next(iter(row["candidate_metrics"].values()))[ref][scope] for row in rows]
            den = sum(h["preserved"] + h["damaged"] for h in totals)
            if any(q[ref][scope]["damaged"] + q[ref][scope]["preserved"] !=
                   totals[i]["damaged"] + totals[i]["preserved"] for i, _, q in atoms):
                raise ValueError("Preservation denominator changed within a shared domain")
            budget = den * bps // 10000
            budgets[ref][scope] = {"limit": budget, "baseline": den}
            matrices.append([q[ref][scope]["damaged"] for _, _, q in atoms])
            lower.append(0)
            upper.append(budget)
            if promote:
                matrices.append([q[scope] for _, _, q in atoms])
                lower.append(sum(row["baseline"][ref][scope] for row in rows) + int(scope == "lumbar" and rows[0]["cohort"] == "D28"))
                upper.append(np.inf)
    if promote and rows[0]["cohort"] == "D28":
        matrices.append([q["lumbar"] > rows[i]["baseline"]["vs_same"]["lumbar"] for i, _, q in atoms])
        lower.append(cfg["gate"]["minimum_improved_d28_anatomies"])
        upper.append(np.inf)
    # Lexicographic secondary objective. The largest possible secondary sum is less than scale.
    secondary = next(s for s in SCOPES if s != objective)
    scale = 1 + sum(r["denominators"][secondary] for r in rows)
    result = milp(-np.asarray([scale * q[objective] + q[secondary] for _, _, q in atoms], dtype=float),
                  integrality=np.ones(len(atoms)), bounds=Bounds(0, 1),
                  constraints=LinearConstraint(np.asarray(matrices, dtype=float), lower, upper),
                  options={"mip_rel_gap": 0, "time_limit": 30})
    record = {"status": "optimal" if result.status == 0 else ("infeasible" if result.status == 2 else result.message),
              "budgets": budgets}
    if result.x is not None:
        selected = [(i, k, c) for on, (i, k, c) in zip(result.x, atoms, strict=True) if on > .5]
        if len({i for i, _, _ in selected}) != len(rows):
            raise ValueError("Oracle result must select exactly one candidate per case")
        stats = {ref: {scope: {k: sum(c[ref][scope][k] for _, _, c in selected)
                               for k in ("gained", "damaged", "preserved")} for scope in SCOPES}
                 for ref in references}
        for ref, scopes in stats.items():
            for scope, tally in scopes.items():
                if tally["damaged"] > budgets[ref][scope]["limit"]:
                    raise ValueError("Oracle returned a damage-infeasible incumbent")
        record.update({scope: sum(c[scope] for _, _, c in selected) for scope in SCOPES},
                      native=sum(c["native"] for _, _, c in selected), gap=result.mip_gap,
                      selected={rows[i]["sid"]: k for i, k, _ in selected}, preservation=stats)
    return record


def summarize(rows, settings, arm_names=ARMS):
    names = ("R0", "R1", "R3", *arm_names)
    table = {}
    for arm in names:
        if arm in ("R0", "R1", "R3"):
            records = [{"full": c["comparators"][arm]["fixed_full"], "lumbar": c["comparators"][arm]["fixed_lumbar"],
                        "native": c["comparators"][arm]["actual"]} for c in rows]
        else:
            records = [row["selection"][arm] for row in rows]
        t = {}
        for key in (*SCOPES, "native"):
            n = [r[key] for r in records]
            d = [row["denominators"][key] if arm not in ("R0", "R1", "R3") or key != "native"
                 else row["comparators"][arm]["qualified"] for row in rows]
            t[key] = sum(n)
            t[f"{key}_den"] = sum(d)
            acc = np.asarray(n) / d
            t[f"{key}_macro"] = float(acc.mean())
            t[f"{key}_median"] = float(np.median(acc))
            t[f"{key}_worst"] = float(min(acc))
        for ref in COMPARISONS:
            if arm in ("R0", "R1", "R3"):
                continue
            t[ref] = {}
            for key in SCOPES:
                p = {k: sum(r[ref][key][k] for r in records) for k in ("gained", "damaged", "preserved")}
                den = p["preserved"] + p["damaged"]
                fixed = [(r[key] - a["baseline"][ref][key], a["denominators"][key])
                         for a, r in zip(rows, records, strict=True)]
                matched_key = "shared_vs_R0" if key == "full" else "shared_lumbar_vs_R0"
                matched = [(r[ref][key]["gained"] - r[ref][key]["damaged"],
                            r[matched_key] if ref == "vs_R0" else a["shared_same"][key])
                           for a, r in zip(rows, records, strict=True)]
                t[ref][key] = {**p, "ratio": p["preserved"] / den if den else None,
                               "fixed_ci": boot(fixed, settings), "shared_ci": boot(matched, settings),
                               "fixed_improved_cases": sum(x > 0 for x, _ in fixed),
                               "fixed_worsened_cases": sum(x < 0 for x, _ in fixed)}
            t[ref]["catastrophes"] = [a["sid"] for a, r in zip(rows, records, strict=True)
                                      if r["newly_catastrophic"][ref]]
        if arm in arm_names:
            t["top3"] = sum(r["top3"] for r in records)
            t["top5"] = sum(r["top5"] for r in records)
            t["native_assigned"] = sum(r["native_assigned"] for r in records)
            rank = [r["rank_best"] for r in records if r["rank_best"] is not None]
            t.update(native_regret=sum(r["native_regret"] for r in records),
                     best_rank_cases=len(rank), median_best_rank=float(np.median(rank)) if rank else None,
                     rank_one=sum(n == 1 for n in rank))
        table[arm] = t
    return table


def advancement(stats, pairs, settings, comparator):
    gate = settings["gate"]
    baseline = "F0" if comparator == "vs_same" else "R0"
    failures = []
    for cohort, table in stats.items():
        a, b = table["F5"], table[baseline]
        for key in SCOPES:
            floor = gate["minimum_d28_lumbar_gain"] if cohort == "D28" and key == "lumbar" else 0
            if a[key] - b[key] < floor:
                failures.append(f"{cohort} {key} gain below {floor}")
            if (a[comparator][key]["ratio"] or 0) < gate["minimum_preservation"]:
                failures.append(f"{cohort} {key} preservation")
        if a[comparator]["catastrophes"]:
            failures.append(f"{cohort} newly catastrophic lumbar cases")
        if (cohort == "D28" and
                a[comparator]["lumbar"]["fixed_improved_cases"] < gate["minimum_improved_d28_anatomies"]):
            failures.append(f"{cohort} fewer than two improved lumbar cases")
    if gate["require_positive_d28_macro_pair_gain_ci_lower_bound"] and pairs["all"]["F4"]["delta_ci"][0] <= 0:
        failures.append("D28 lower paired 95% bound for F4 versus S2 is not positive")
    return {"pass": not failures, "failures": failures}


def write_csv(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        writer.writeheader()
        writer.writerows(rows)


def evaluate(root, out, historical):
    cfg = read_json(PROTOCOL)
    v18 = root / cfg["archive"]
    _, v17, plan = inputs(root, V18)
    d28_lock = out / "d28_lock.json"
    if historical:
        locked = sealed(d28_lock)
        check(PROTOCOL, locked["protocol_sha256"])
        for sid, value in locked["actor_receipts"].items():
            check(out / "actor" / f"{sid}.json", value)
    cohorts = {"D28": [], "calibration": [], "retrospective": []} if historical else {"D28": []}
    for sid, case in sorted(plan["cases"].items()):
        if case["cohort"] not in cohorts:
            continue
        if historical and case["cohort"] == "D28":
            row = sealed(out / "evaluator" / f"{sid}.json")
        else:
            row = audit_case(out, v18, v17, sid, cfg)
        cohorts[case["cohort"]].append(row)
    arm_stats = {k: summarize(rows, cfg) for k, rows in cohorts.items()}
    expected = (28652, 43920, 11479, 32040)
    d28 = arm_stats["D28"]["F0"]
    actual = d28["native"], d28["full"], d28["lumbar"], sum(r["pool_oracle"] for r in cohorts["D28"])
    if actual != expected or d28["native_den"] != 35401 or d28["full_den"] != 51113 or d28["lumbar_den"] != 17592:
        raise ValueError(f"R2 baseline reproduction {actual} != {expected}")
    pairs = {k: summarize_pairs(rows, cfg) for k, rows in cohorts.items()}
    component = advancement(arm_stats, pairs["D28"], cfg, "vs_same")
    complete = advancement(arm_stats, pairs["D28"], cfg, "vs_R0")
    frontier = []
    for cohort, rows in cohorts.items():
        for ref in COMPARISONS:
            for bps in cfg["preservation_bps"]:
                for goal in SCOPES:
                    frontier.append({"cohort": cohort, "reference": ref, "bps": bps, "objective": goal,
                                     **oracle(rows, [ref], bps, cfg, goal)})
        frontier.append({"cohort": cohort, "reference": "both", "bps": 100, "objective": "lumbar",
                         **oracle(rows, COMPARISONS, 100, cfg, "lumbar", promote=True)})
    evidence = {"cases": len(cohorts["D28"]), "pairwise": pairs["D28"], "component": component,
                "protocol_sha256": file_sha256(PROTOCOL), "actor_receipts": {
                    r["sid"]: r["actor_sha256"] for r in cohorts["D28"]}, "actor": "F5",
                "evaluator_job": os.getenv("SLURM_JOB_ID")}
    if not historical:
        receipt(d28_lock, evidence)
        print("D28 sealed decision", component, flush=True)
        return
    verified = {}
    for cohort, rows in cohorts.items():
        verified[cohort] = []
        for r in rows:
            probe = sealed(out / "neural" / f'{r["sid"]}.json')
            check(PROTOCOL, probe["protocol_sha256"])
            verified[cohort].append(probe)
    results = out / "results"
    results.mkdir(exist_ok=True)
    summary = {"cohorts": arm_stats, "pairwise": pairs, "component_gate": component, "complete_gate": complete,
               "generation": "eligible" if component["pass"] else "gated off",
               "job": os.getenv("SLURM_JOB_ID"), "protocol_sha256": file_sha256(PROTOCOL),
               "frontier": frontier, "counts": {cohort: {
                   "cases": len(rows), "nodes": sum(r["nodes"] for r in rows), "edges": sum(r["edges"] for r in rows),
                   "neural_verified": sum(bool(p["check"]["available"]) for p in verified[cohort]),
                   "neural_vectors": sum(len(p["vectors"]) for p in verified[cohort]),
                   "neural_seconds": sum(p["seconds"] for p in verified[cohort]),
                   "cpu_neural_verified": sum(r["feature_replay"]["available"] for r in rows),
                   "point_oracle": sum(r["pool_oracle"] for r in rows),
                   "cluster_oracle": sum(r["perfect"] for r in rows),
                   "actor_seconds": sum(r["seconds"] for r in rows),
                   "candidates": sum(len(r["candidate_metrics"]) for r in rows)} for cohort, rows in cohorts.items()}}
    receipt(results / "summary.json", summary)
    pa, pc = [], []
    for cohort, rows in cohorts.items():
        for r in rows:
            for arm, s in r["selection"].items():
                pa.append({"anatomy": r["sid"], "cohort": cohort, "arm": arm, "candidate": s["id"],
                           **{k: s[k] for k in (*SCOPES, "native", "native_assigned", "native_regret",
                                                "rank_best", "top3", "top5", "changed_clusters")},
                           **{f"{k}_den": v for k, v in r["denominators"].items()},
                           "perfect": r["perfect"], "pool_oracle": r["pool_oracle"],
                           "structural_oracle": r["structural_oracle"],
                           "f5_reason": r["decision"]["reason"] if arm == "F5" else "",
                           **{f"{ref}_{scope}_{k}": v for ref in COMPARISONS for scope in SCOPES
                              for k, v in s[ref][scope].items()}})
        for arm, row in arm_stats[cohort].items():
            pc.append({"cohort": cohort, "arm": arm, **{k: v for k, v in row.items() if k not in COMPARISONS},
                       **{f"{ref}_{scope}_{k}": v for ref in COMPARISONS if ref in row for scope in SCOPES
                          for k, v in row[ref][scope].items()}})
    write_csv(results / "per_anatomy.csv", pa)
    write_csv(results / "per_cohort.csv", pc)
    write_csv(results / "frontier.csv", frontier)
    write_csv(results / "pairwise.csv", [
        {"cohort": cohort, "comparison": comparison, "arm": arm, "pairs": p["count"], "cases": p["cases"], **v}
        for cohort, comparisons in pairs.items() for comparison, p in comparisons.items()
        for arm, v in p.items() if isinstance(v, dict)])
    print("V19 decisions", component, complete, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--historical", action="store_true")
    args = cli.parse_args()
    start = perf_counter()
    evaluate(args.root, args.output, args.historical)
    print("V19 evaluation seconds", perf_counter() - start, flush=True)
