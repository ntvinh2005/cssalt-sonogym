"""Calibrate deterministic vertebral numbering, seal actor outputs, and score offline."""

import argparse
import csv
from dataclasses import asdict
from itertools import product
from pathlib import Path

import numpy as np

from run_stage1_confirmation import file_sha256, read_json
from .stage1_landmark_v6_data import check, sealed
from .stage1_landmark_v81_data import receipt
from .stage1_landmark_v9_evaluate import score_prediction
from .stage1_landmark_v9_review import load_geometry
from .stage1_landmark_v13_data import ARMS, reference_data
from .stage1_landmark_v13_evaluate import maps
from .stage1_landmark_v13_rules import PROTOCOL as ORIGINAL, descriptors, label, positions, sacral_support
from .stage1_landmark_v131_anchor import SHAPE, anchor_metrics, anchors, bias_stats
from .stage1_landmark_v131_data import PROTOCOL, previous, scenes
from .stage1_landmark_v131_evaluate import aggregate, audit_v13, measure
from .stage1_landmark_v131_rules import cache, resolve


def case_context(item, original):
    _, row, scene, actors, _ = item
    x = positions(scene["xyz"], original)
    _, visits = load_geometry(row)
    if "R2" in actors:
        for field in ("probability", "decoder_eligible"):
            np.testing.assert_array_equal(actors["R2"][field], actors["J0"][field])
        for semantic_class in (3, 4):
            np.testing.assert_array_equal(actors["R2"]["semantic"] == semantic_class,
                                          actors["J0"]["semantic"] == semantic_class)
    return x, visits


def original_case(x, visits, actor, original, prior, margin):
    probabilities = actor["probability"].copy()
    probabilities[actor["semantic"] == 4] = 0.
    old = sacral_support(x, probabilities, original)
    rows = descriptors(x, actor["semantic"], probabilities, actor["membership"], visits, old, original)
    original_result = label(rows, old, prior, original, "C1", margin)
    return probabilities, old, rows, original_result


def qualified_anchor(x, ref, original):
    p = np.zeros((len(x), 4), dtype=np.float32)
    p[ref["sacrum"], 3] = 1.
    return sacral_support(x, p, original)


def cluster_score(actor, ref):
    return score_prediction(actor["membership"], actor["semantic"], ref["truth"], ref["references"])


def fit(root, out):
    old = previous(root)
    original = read_json(ORIGINAL)
    prior = sealed(old/"fitting_statistics.json")["prior"]
    margin = sealed(old/"selection.json")["margin"]
    records = {arm: [] for arm in ARMS if arm != "R2"}
    audit = {}
    for item in scenes(root, out, "fitting"):
        sid, _, _, actors, args = item
        x, visits = case_context(item, original)
        ref = reference_data(args)
        reference = qualified_anchor(x, ref, original)
        audit[sid] = {}
        for arm, actor in actors.items():
            _, anchor, _, result = original_case(x, visits, actor, original, prior, margin)
            records[arm].append({"anatomy": sid, "predicted": anchor, "reference": reference})
            audit[sid][arm] = audit_v13(x, actor, result, ref, cluster_score(actor, ref), reference)
        print("Fitting audit", sid, flush=True)
    biases = {arm: bias_stats(rows) for arm, rows in records.items()}
    biases["R2"] = {**biases["J0"], "transferred_from": "J0"}
    receipt(out/"fitting_statistics.json", {"bias": biases, "prior": prior, "shape": asdict(SHAPE),
        "source": "V13 anatomical prior plus V13.1 fitting-only predicted edge correction",
        "old_margin": margin})
    receipt(out/"fitting_root_causes.json", audit)


def prepare(item, original, train, cfg, old_actor=None):
    x, visits = case_context(item, original)
    prior = train["prior"]
    result = {}
    for arm, actor in item[3].items():
        p, old, rows, b0 = original_case(x, visits, actor, original, prior, train["old_margin"])
        if old_actor is not None:
            old_c1 = old_actor[arm]["rules"]["C1"]
            for new, previous_map in zip(maps(actor, b0), maps(actor, old_c1), strict=True):
                np.testing.assert_array_equal(new, previous_map)
        hypotheses = {name: anchors(x, p, visits, old, train["bias"][arm], name)
                      for name in ("S0", "S1", "S2", "shape")}
        s2 = hypotheses["S2"][0]
        s1_labels = label(rows, hypotheses["S1"][0], prior, original, "C1", train["old_margin"])
        transferred_prior = {**prior, "gap": prior["gap"] + s2["gap_mean_adjustment"]}
        s2_labels = label(rows, s2, transferred_prior, original, "C1", train["old_margin"])
        for a, b in zip(maps(actor, s1_labels), maps(actor, s2_labels), strict=True):
            np.testing.assert_array_equal(a, b)
        result[arm] = (rows, b0, hypotheses, cache(rows, prior, cfg))
    return result


def b1_result(rows, hypotheses, prior, original, old_margin):
    best = min(hypotheses, key=lambda hypothesis: hypothesis["cost"])
    return {**label(rows, best, prior, original, "C1", old_margin),
            "anchor_candidates": hypotheses}


def offline(item, original):
    ref = reference_data(item[-1])
    x, _ = case_context(item, original)
    return ref, qualified_anchor(x, ref, original)


def totals(rows):
    counts = {}
    for domain in ("owner", "target_semantic", "complete_identity"):
        t = {k: sum(r["domains"][domain][k] for r in rows)
             for k in ("qualified", "correct", "assigned", "part_level_correct")}
        t["accuracy"] = ratio(t["correct"], t["qualified"])
        t["assigned_accuracy"] = ratio(t["correct"], t["assigned"])
        t["coverage"] = ratio(t["assigned"], t["qualified"])
        t["macro_accuracy"] = float(np.mean([ratio(r["domains"][domain]["correct"],
                                                  r["domains"][domain]["qualified"]) for r in rows]))
        counts[domain] = t
    counts.update({k: sum(r[k] for r in rows) for k in (
        "numbered_50", "numbered_75", "eligible_instances", "L5_first_correct", "five_observed",
        "first_identity_correct", "exact_observed_chain", "duplicate_hypotheses")})
    counts.update({"anatomies": len(rows), "shift_anatomies": sum(bool(r["systematic_shift"]) for r in rows),
                   "numbered_anatomies": sum(r["owner"]["assigned"] > 0 for r in rows)})
    counts["anchor"] = anchor_metrics([{"predicted_edge": r["anchor"]["predicted_edge_mm"],
        "reference_edge": r["anchor"]["reference_edge_mm"] if r["anchor"]["reference_valid"] else None,
        "valid": r["anchor"]["valid"],
        "interval": r["anchor"].get("interval_mm")} for r in rows])
    return counts


def ratio(n, d):
    return n/d if d else 0.


def candidates(cfg):
    return product(cfg["anchor_policies"], cfg["margins"], cfg["families"])


def ranking(row, margin, cfg):
    target = row["target_semantic"]
    wrong = target["assigned"] - target["correct"]
    targets = cfg["broad_mask_targets"]
    accuracy_guards = (target["assigned_accuracy"] >= targets["assigned_accuracy"] and
        target["accuracy"] >= targets["overall_accuracy"] and
        ratio(row["L5_first_correct"], row["five_observed"]) >= targets["L5"] and
        ratio(row["shift_anatomies"], row["anatomies"]) <= targets["global_shift"])
    return (accuracy_guards, target["correct"] - wrong - 250*row["shift_anatomies"],
            row["numbered_50"], row["numbered_75"], row["L5_first_correct"], margin)


def freeze_files():
    paths = [ORIGINAL, PROTOCOL, Path(__file__)]
    paths.extend(Path(__file__).with_name(f"stage1_landmark_v131_{stem}.py")
                 for stem in ("data", "rules", "anchor", "evaluate"))
    return {str(p): file_sha256(p) for p in paths}


def select(root, out):
    cfg, original = read_json(PROTOCOL), read_json(ORIGINAL)
    train = sealed(out/"fitting_statistics.json")
    prior = train["prior"]
    old = previous(root)
    lock = sealed(old/"actor_freeze.json")
    audit, records, edges = {}, {}, {}
    for item in scenes(root, out, "calibration"):
        sid = item[0]
        path = old/"actor"/f"{sid}.json"
        check(path, lock["actors"][sid])
        prepared = prepare(item, original, train, cfg, sealed(path))
        ref, reference = offline(item, original)
        x, _ = case_context(item, original)
        records[sid], audit[sid], edges[sid] = {}, {}, {}
        for arm, (rows, b0, hypotheses, cached) in prepared.items():
            actor = item[3][arm]
            base = cluster_score(actor, ref)
            audit[sid][arm] = audit_v13(x, actor, b0, ref, base, reference)
            edges[sid][arm] = {key: [{"predicted": a, "reference": reference} for a in values]
                               for key, values in hypotheses.items()}
            scores = {"B0": measure(actor, b0, ref, base, reference)}
            for policy in cfg["anchor_policies"]:
                only_anchor = b1_result(rows, hypotheses[policy], prior, original, train["old_margin"])
                scores[f"B1/{policy}"] = measure(actor, only_anchor, ref, base, reference)
            for policy, margin, family in candidates(cfg):
                result = resolve(rows, hypotheses[policy], prior, cfg, family, margin, cached=cached)
                scores[f"{policy}/{margin}/{family}"] = measure(actor, result, ref, base, reference)
            records[sid][arm] = scores
        print("Calibration", sid, flush=True)
    grid = {}
    ranked = []
    for arm in ARMS:
        grid[arm] = {"B0": totals([s[arm]["B0"] for s in records.values()])}
        for policy in cfg["anchor_policies"]:
            method = f"B1/{policy}"
            grid[arm][method] = totals([s[arm][method] for s in records.values()])
        for policy, margin, family in candidates(cfg):
            key = f"{policy}/{margin}/{family}"
            row = totals([s[arm][key] for s in records.values()])
            grid[arm][key] = row
            ranked.append((ranking(row, margin, cfg), arm, policy, margin, family))
    _, arm, policy, margin, family = max(ranked)
    receipt(out/"calibration.json", {"grid": grid, "cases": records, "anchor_hypotheses": edges,
                                   "selection_score": "Target guards first, then correct minus wrong minus 250 per global shift"})
    receipt(out/"calibration_root_causes.json", audit)
    names = ("source_manifest", "fitting_actor", "fitting_statistics", "calibration", "v12_reconciled")
    decision = {"arm": arm, "method": "B3", "anchor_policy": policy, "margin": margin, "family": family,
                "frozen_code": freeze_files(), "inputs": {k: file_sha256(out/f"{k}.json") for k in names}}
    receipt(out/"selection.json", decision)
    print("Frozen calibration choice", arm, policy, margin, family, flush=True)


def frozen(out):
    lock = sealed(out/"selection.json")
    for path, digest in lock["frozen_code"].items():
        check(Path(path), digest)
    for name, digest in lock["inputs"].items():
        check(out/f"{name}.json", digest)
    return lock, read_json(PROTOCOL), read_json(ORIGINAL), sealed(out/"fitting_statistics.json")


def numbered(prepared, lock, original, train, cfg):
    prior = train["prior"]
    result = {}
    for arm, (rows, b0, hypotheses, cached) in prepared.items():
        chosen = hypotheses[lock["anchor_policy"]]
        b1 = b1_result(rows, chosen, prior, original, train["old_margin"])
        b2 = resolve(rows, hypotheses["S0"], prior, cfg, "TP", lock["margin"], cached=cached)
        variants = {f"B3/{f}": resolve(rows, chosen, prior, cfg, f, lock["margin"], cached=cached)
                    for f in cfg["families"]}
        result[arm] = {"descriptors": rows, "rules": {"B0": b0, "B1": b1, "B2": b2,
                      "B3": variants["B3/TP"], **variants}}
    return result


def seal_actors(root, out):
    lock, cfg, original, train = frozen(out)
    old = previous(root)
    archived = sealed(old/"actor_freeze.json")
    stamps = {}
    (out/"actor").mkdir(exist_ok=True)
    for role in ("calibration", "retrospective"):
        for item in scenes(root, out, role):
            sid = item[0]
            path = old/"actor"/f"{sid}.json"
            check(path, archived["actors"][sid])
            result = numbered(prepare(item, original, train, cfg, sealed(path)), lock, original, train, cfg)
            dest = out/"actor"/f"{sid}.json"
            receipt(dest, result)
            stamps[sid] = file_sha256(dest)
            print("Sealed", role, sid, flush=True)
    receipt(out/"actor_freeze.json", {"actors": stamps, "selection_sha256": file_sha256(out/"selection.json")})


def oracle(x, actor, visits, ref, reference, lock, original, train, cfg, arm):
    prior = train["prior"]
    p = actor["probability"].copy()
    p[actor["semantic"] == 4] = 0.
    old = sacral_support(x, p, original)
    options = anchors(x, p, visits, old, train["bias"][arm], lock["anchor_policy"])
    qualified = ref["truth"] >= 0
    routed = actor["semantic"].copy()
    routed[qualified] = ref["part"][qualified]
    pp = p.copy()
    pp[qualified] = 0.
    pp[np.flatnonzero(qualified), routed[qualified]] = 1.
    clean = {**actor, "semantic": routed, "probability": pp,
             "membership": np.where(qualified, ref["truth"], -1)}
    oracle_anchor = {**reference, "source": "reference edge", "cost": 0.}
    result = {}
    for key, cloud, possible in (("A", actor, [oracle_anchor]), ("C", clean, options),
                                 ("AC", clean, [oracle_anchor]), ("Start", actor, options),
                                 ("AC_start", clean, [oracle_anchor])):
        rows = descriptors(x, cloud["semantic"], cloud["probability"], cloud["membership"], visits,
                           possible[0], original)
        start = None
        if key in ("Start", "AC_start"):
            for level in range(5, 0, -1):
                support = [r for r in ref["references"] if r["eligible"] and int(r["identity"][1]) == level
                           and r["part"] in (0, 1)]
                if support:
                    position = np.median([np.median(x[r["vertices"], 0])-prior["offset"][r["part"]]
                                          for r in support])
                    start = (float(position), level)
                    break
        inferred = resolve(rows, possible, prior, cfg, lock["family"], lock["margin"], start=start)
        result[key] = {"numbering": inferred, "score": measure(cloud, inferred, ref, cluster_score(cloud,ref), reference),
                       "reference_membership": cloud is clean, "reference_start": start}
    return result


def paired(cases, lock, cfg):
    anatomy = list(cases.values())
    rng = np.random.default_rng(cfg["bootstrap"]["seed"])
    idx = rng.integers(0, len(anatomy), (cfg["bootstrap"]["draws"], len(anatomy)))
    result = {}
    for arm in ARMS:
        for test, control in (("B1", "B0"), ("B2", "B0"), ("B3", "B0"),
                              ("B3/TP-SAP", "B3/TP"), ("B3/TP-SAP", "B3/SAP"),
                              ("B3/TP-SAP-SP", "B3/TP-SAP"), (f"B3/{lock['family']}", "B0")):
            for domain in ("owner", "target_semantic", "complete_identity", "structures"):
                pair = np.array([[(r[arm][rule]["domains"][domain].get("correct",
                                    r[arm][rule]["numbered_50"]),
                                    r[arm][rule]["domains"][domain].get("qualified", r[arm][rule]["eligible_instances"]))
                                   for rule in (test, control)] for r in anatomy])
                values = np.divide(pair[:, :, 0], pair[:, :, 1], out=np.zeros(pair.shape[:2]),
                                   where=pair[:, :, 1] > 0)
                diff = values[:, 0]-values[:, 1]
                result[f"{arm}/{test} minus {control}/{domain}"] = {
                    "macro_difference": float(diff.mean()), "interval_95": np.quantile(diff[idx].mean(1), [.025, .975])}
    return result


def evaluate(root, out):
    lock, cfg, original, train = frozen(out)
    manifest = sealed(out/"actor_freeze.json")
    check(out/"selection.json", manifest["selection_sha256"])
    cases = {"calibration": {}, "retrospective": {}}
    oracles, curves, complement = {}, {}, {}
    for role in cases:
        for item in scenes(root, out, role):
            sid = item[0]
            path = out/"actor"/f"{sid}.json"
            check(path, manifest["actors"][sid])
            numbered_actors = sealed(path)
            ref, reference = offline(item, original)
            x, visits = case_context(item, original)
            scores, oracles[sid], complement[sid] = {}, {}, {}
            for arm, data in numbered_actors.items():
                actor = item[3][arm]
                base = cluster_score(actor, ref)
                scores[arm] = {name: measure(actor, result, ref, base, reference)
                               for name, result in data["rules"].items()}
                oracles[sid][arm] = oracle(x, actor, visits, ref, reference, lock, original, train, cfg, arm)
                t, a, both, sp = [set(scores[arm][f"B3/{f}"]["correct_levels"])
                                  for f in cfg["families"]]
                complement[sid][arm] = {"TP": sorted(t), "SAP": sorted(a), "both_individual": sorted(t&a),
                    "fusion": sorted(both), "fusion_extra_over_both": sorted(both-(t|a)),
                    "fusion_extra_over_TP": sorted(both-t), "fusion_lost": sorted((t|a)-both),
                    "SP_extra": sorted(sp-both), "SP_lost": sorted(both-sp)}
            cases[role][sid] = scores
            prepared = prepare(item, original, train, cfg)
            rows, _, possible, cached = prepared[lock["arm"]]
            actor = item[3][lock["arm"]]
            base = cluster_score(actor, ref)
            curves[sid] = {str(m): measure(actor, resolve(rows, possible[lock["anchor_policy"]], train["prior"],
                                      cfg, lock["family"], m, cached=cached), ref, base, reference)
                           for m in cfg["margins"]}
            print("Scored", role, sid, flush=True)
    result = {"cases": cases, "complementarity": complement, "curves": curves,
              "paired_intervals": paired(cases["retrospective"], lock, cfg)}
    result["aggregates"] = {role: {arm: {rule: aggregate([s[arm][rule] for s in role_cases.values()])
                         for rule in next(iter(role_cases.values()))[arm]} for arm in ARMS}
                         for role, role_cases in cases.items()}
    result["summary"] = {role: {arm: {rule: totals([s[arm][rule] for s in role_cases.values()])
                         for rule in next(iter(role_cases.values()))[arm]} for arm in ARMS}
                         for role, role_cases in cases.items()}
    result["retrospective_oracle_summary"] = {
        arm: {key: aggregate([oracles[sid][arm][key]["score"] for sid in cases["retrospective"]])
              for key in next(iter(oracles.values()))[arm]} for arm in ARMS}
    b0 = result["summary"]["retrospective"]["R2"]["B0"]
    if (b0["owner"]["correct"], b0["owner"]["assigned"], b0["owner"]["qualified"],
            b0["numbered_50"], b0["eligible_instances"], b0["L5_first_correct"]) != (3015, 3396, 48624, 21, 239, 1):
        raise ValueError("B0 did not reproduce the sealed V13 R2/C1 result")
    receipt(out/"retrospective.json", result)
    receipt(out/"evaluator_oracles.json", oracles)
    with (out/"levels_per_anatomy.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("role","anatomy","input","method","owner_correct","owner_assigned","owner_total",
                         "target_correct","target_assigned","target_total","strict_numbered","numbered_75","eligible"))
        for role, cohort in cases.items():
            for sid, by_arm in cohort.items():
                for arm, rules in by_arm.items():
                    for method, r in rules.items():
                        counts = r["domains"]
                        writer.writerow([role,sid,arm,method] + [counts[d][k] for d in ("owner","target_semantic")
                                         for k in ("correct","assigned","qualified")] +
                                        [r[k] for k in ("numbered_50","numbered_75","eligible_instances")])


def changes(before, after):
    before = {c["id"]: c["level"] for c in before["clusters"] if c["level"] is not None}
    after = {c["id"]: c["level"] for c in after["clusters"] if c["level"] is not None}
    compared = before.keys() & after.keys()
    differences = [after[k]-before[k] for k in compared]
    return {"baseline_numbered": len(before), "still_numbered": len(compared),
            "lost": len(before)-len(compared), "changed": sum(d != 0 for d in differences),
            "newly_numbered": len(after.keys()-before.keys()),
            "global_shift": bool(len(differences)>=2 and len(compared)==len(before)
                                 and differences[0]!=0 and len(set(differences))==1),
            "collapse": bool(before and not after),
            "informative": bool(before)}


def stress_case(item, prepared, lock, cfg, original, train):
    arm = lock["arm"]
    rows, _, hypotheses, cached = prepared[arm]
    x, visits = case_context(item, original)
    actor = item[3][arm]
    prior = train["prior"]
    family, margin, policy = (lock[k] for k in ("family", "margin", "anchor_policy"))
    options = hypotheses[policy]
    initial = resolve(rows, options, prior, cfg, family, margin, cached=cached)
    assigned = {r["id"]:r["relative"] for r in initial["clusters"] if r["level"] is not None}
    middle = sorted(set(assigned.values()))[len(set(assigned.values()))//2] if assigned else None
    best = {p: max((r for r in rows if r["part"]==p and r["id"] in assigned),
                   key=lambda r: r["weight"], default=None) for p in (0,1)}
    removals = {f"one_{name}": {best[p]["id"]} if best[p] else set()
                for p,name in enumerate(("TP","SAP"))}
    removals.update({f"one_level_{name}": {r["id"] for r in rows if r["part"] in parts and
                                            r["id"] in assigned and assigned[r["id"]]==middle}
                     for name,parts in (("TP",(0,)),("SAP",(1,)),("both",(0,1)))})
    removals["unilateral_TP"] = {r["id"] for r in rows if r["side"]=="R" and r["part"]==0}
    result = {}
    for name, ids in removals.items():
        if not ids:
            result[name] = {"informative": False, "reason": "no qualifying observation to remove"}
            continue
        remaining = [r for r in rows if r["id"] not in ids]
        comparable = {**initial, "clusters":[r for r in initial["clusters"] if r["id"] not in ids]}
        result[name] = {**changes(comparable, resolve(remaining, options, prior, cfg, family, margin)),
                        "removed_clusters": len(ids)}
    if best[0]:
        duplicate = {**best[0], "id": max(r["id"] for r in rows)+1}
        result["duplicate"] = changes(initial, resolve(rows+[duplicate], options, prior, cfg, family, margin))
    outside = next((r["id"] for r in initial["clusters"] if r["outlier"]), None)
    if outside is not None:
        reduced = resolve([r for r in rows if r["id"]!=outside], options, prior, cfg, family, margin)
        result["existing_outlier_added"] = changes(reduced, initial)
    for delta in (-8, -4, 4, 8):
        shifted = [{**a, "s": a["s"]+delta, "interval":
                    [u+delta for u in a["interval"]] if a.get("interval") else None} if a.get("valid") else a
                   for a in options]
        result[f"edge_{delta:+}mm"] = changes(initial, resolve(rows, shifted, prior, cfg, family, margin, cached=cached))
    p = actor["probability"].copy()
    p[actor["semantic"]==4] = 0.
    anchor = initial["anchor"]
    if anchor.get("valid") and len(anchor["vertices"]):
        support = np.asarray(anchor["vertices"], dtype=int)
        high = support[x[support,0]>=np.quantile(x[support,0], .70)]
        p[high] = 0.
        old = sacral_support(x, p, original)
        reduced = anchors(x,p,visits,old,train["bias"][arm],policy)
        result["partial_sacrum"] = {**changes(initial,resolve(rows,reduced,prior,cfg,family,margin,cached=cached)),
                                   "excluded_support_points":len(high)}
    alternate = "SAP" if initial["primary"]==0 else "TP"
    result["alternate_primary"] = changes(initial, resolve(rows,options,prior,cfg,alternate,margin,cached=cached))
    result["competing_global_shift"] = changes(initial, resolve(rows,options,prior,cfg,family,max(1.15,margin),
                                                               cached=cached))
    return result


def diagnose(root, out):
    lock, cfg, original, train = frozen(out)
    results, edge_cases = {}, {}
    for role in ("fitting", "calibration"):
        results[role] = {}
        for item in scenes(root, out, role):
            prepared = prepare(item, original, train, cfg)
            settings = lock
            if lock["arm"] == "R2" and role == "fitting":
                settings = {**lock, "arm": "J0"}
            test = stress_case(item, prepared, settings, cfg, original, train)
            results[role][item[0]] = {**test, "cluster_input": settings["arm"]}
            if role == "fitting":
                _, reference = offline(item, original)
                edge_cases[item[0]] = {arm: {policy: [
                    {"predicted": anchor, "reference": reference} for anchor in options]
                    for policy, options in value[2].items()} for arm, value in prepared.items()}
            print("Robustness", role, item[0], flush=True)
    receipt(out/"robustness.json", results)
    receipt(out/"fitting_anchor_hypotheses.json", edge_cases)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("fit", "select", "seal_actors", "evaluate", "diagnose"))
    cli.add_argument("root", type=Path)
    cli.add_argument("out", type=Path)
    args = cli.parse_args()
    globals()[args.stage](args.root, args.out)
