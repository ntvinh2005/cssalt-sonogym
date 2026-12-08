"""Calibrate V13.4-A, seal actor maps, then score archived measured clouds."""

import argparse
from pathlib import Path

from run_stage1_confirmation import file_sha256, read_json
from .stage1_landmark_v6_data import check, sealed
from .stage1_landmark_v81_data import receipt
from .stage1_landmark_v13_data import ARMS
from .stage1_landmark_v13_evaluate import maps
from .stage1_landmark_v131_run import cluster_score
from .stage1_landmark_v132_evaluate import engineering
from .stage1_landmark_v132_run import check_counts, parameters, score_case, write_csv
from .stage1_landmark_v133_evaluate import association_context
from .stage1_landmark_v134a_data import PROTOCOL, measured_scenes, parent
from .stage1_landmark_v134a_evaluate import (
    export_mask, paired_targets, perfect_mask, preservation, score, summary, whole_case_oracle,
)
from .stage1_landmark_v134a_rules import Numbering

CORE = ("B1", "B2", "B3", "B4", "B5")
COMPARATORS = ("B0", "Anchor", "C4", "C4/best")
ABLATIONS = tuple("B5/"+k for k in ("ordinary", "longitudinal", "TP", "SAP", "SP", "TP-SAP",
                                     "no-ordinal", "ordinary-propagation"))
METHODS = (*COMPARATORS, *CORE, "B5/best", *ABLATIONS)


def state(root, out):
    old, original, fit, _ = parameters(root)
    cfg = read_json(PROTOCOL)
    track = sealed(out/"fitting_statistics.json")
    check(out/"source_manifest.json", track["source_manifest_sha256"])
    sources = sealed(out/"source_manifest.json")
    if set(track["fitting_anatomies"]) != set(sources["roles"]["fitting"]):
        raise ValueError("The fitted ordinal distributions differ from the authorized D16")
    priors = sealed(parent(root)/"priors.json")
    return cfg, old, original, {**fit["prior"], "track_spacing": track["track_spacing"]}, priors


def case_inputs(root, sid, cfg, old, prior, priors):
    archive = parent(root)
    path = archive/"actor"/f"{sid}.json"
    check(path, sealed(archive/"actor_freeze.json")["actors"][sid])
    rows = sealed(path)
    cases = {}
    for arm in ARMS:
        source = rows[arm]
        rules = source["rules"]
        c4 = rules["C4"]
        legacy = {k: rules[k] for k in (*COMPARATORS, "B3")}
        legacy["Legacy B3"] = legacy.pop("B3")
        cases[arm] = Numbering(source["descriptors"], c4["anchor"], c4["anchor_candidates"],
                               prior, old, cfg, priors, legacy)
    return cases


def decision(cases, cfg, omit=None):
    usable = [case for sid, case in cases.items() if sid != omit]
    baseline = [case["R2"]["B0"] for case in usable]
    target = lambda r: r["domains"]["target_semantic"]
    baseline_correct = sum(target(r)["correct"] for r in baseline)
    baseline_low = sum(target(r)["correct"] / target(r)["qualified"] < .2 for r in baseline)
    chosen = []
    for arm in ARMS:
        for method in CORE:
            for margin in cfg["absolute_margin_grid"]:
                records = [case[arm][f"{method}@{margin}"] for case in usable]
                rows = [r["score"] for r in records]
                correct = sum(target(r)["correct"] for r in rows)
                damage = sum(r["preservation"]["previously_correct_damaged"] for r in records)
                qualified = sum(target(r)["qualified"] for r in rows)
                rates = [target(r)["correct"] / target(r)["qualified"] for r in rows]
                strict = sum(r["numbered_50"] for r in rows)
                high = sum(r["numbered_75"] for r in rows)
                severe = sum(r < .2 for r in rates)
                gate = engineering(rows)
                promotion = {
                    "engineering": gate["pass"],
                    "point_gain": correct-baseline_correct >= cfg["min_calibration_gain"]*qualified,
                    "preservation": damage <= cfg["max_calibration_damage"]*baseline_correct,
                    "structure_counts": strict >= sum(r["numbered_50"] for r in baseline)
                        and high >= sum(r["numbered_75"] for r in baseline),
                    "severe_cases": severe <= baseline_low,
                }
                rank = (all(promotion.values()), -severe, min(rates), correct, -damage, strict, high, -margin)
                chosen.append((rank, arm, method, margin, promotion))
    rank, arm, core, margin, promotion = max(chosen, key=lambda r: r[0])
    method = core if margin == cfg["comparison_margin"] else f"{core}/calibrated"
    return {"arm": arm if rank[0] else "R2", "method": method if rank[0] else "B0",
            "candidate_arm": arm, "candidate_method": method, "candidate_core_method": core,
            "margin": margin, "comparison_margin": cfg["comparison_margin"], "rank": rank,
            "promotion": promotion}


def code_hashes():
    folder = Path(__file__).parent
    paths = [PROTOCOL, *[folder/f"stage1_landmark_v134a_{name}.py" for name in
                         ("data", "ordinal", "rules", "evaluate", "run")]]
    return {str(p): file_sha256(p) for p in paths}


def select(root, out):
    cfg, old, original, prior, priors = state(root, out)
    cases = {}
    for item in measured_scenes(root, out, "calibration"):
        sid = item[0]
        _, _, ref, reference = score_case(item, original)
        engines = case_inputs(root, sid, cfg, old, prior, priors)
        lock_target = engines["R2"].archive["B0"]
        actor_base = item[3]["R2"]
        base_abs = maps(actor_base, lock_target)[0]
        values = {}
        for arm, numberer in engines.items():
            actor = item[3][arm]
            base = cluster_score(actor, ref)
            oracle = perfect_mask(actor, ref)
            previous = numberer.archive["B0"]
            rows = {"B0": score(actor, previous, ref, base, reference, oracle)}
            for method in CORE:
                for margin in cfg["absolute_margin_grid"]:
                    result = numberer.infer(method, margin, details=False)
                    new_score = score(actor, result, ref, base, reference, oracle)
                    absolute = maps(actor, result)[0]
                    damaged = int((oracle.target & (base_abs == ref["owner"]) &
                                   (absolute != ref["owner"])).sum())
                    rows[f"{method}@{margin}"] = {
                        "score": new_score, "preservation": {"previously_correct_damaged": damaged}}
            values[arm] = rows
            numberer.clear()
        cases[sid] = values
        print("Calibration", sid, flush=True)
    selection = decision(cases, cfg)
    receipt(out/"calibration.json", {"cases": cases, "leave_one_calibration_out": {
        sid: decision(cases, cfg, omit=sid) for sid in cases}})
    names = ("source_manifest", "fitting_statistics", "calibration")
    receipt(out/"selection.json", {**selection, "code": code_hashes(),
        "inputs": {n: file_sha256(out/f"{n}.json") for n in names},
        "relation_priors_sha256": file_sha256(parent(root)/"priors.json"),
        "selection_rule": "Compare all four representations on calibration. Require all engineering criteria, a "
                          "one-point gain, frozen numbered-structure counts, <=4% damage and no more severe cases "
                          "against R2/B0 to promote. Rank by severe cases, worst accuracy, correct points, "
                          "preservation and structures. Prefer the narrower margin for exact ties."})
    print("Frozen selection", selection, flush=True)


def frozen(root, out):
    lock = sealed(out/"selection.json")
    for path, digest in lock["code"].items():
        check(Path(path), digest)
    for key, digest in lock["inputs"].items():
        check(out/f"{key}.json", digest)
    check(parent(root)/"priors.json", lock["relation_priors_sha256"])
    return lock, state(root, out)


def methods(lock):
    return tuple(dict.fromkeys((*METHODS, lock["candidate_method"])))


def seal_actors(root, out):
    lock, (cfg, old, _, prior, priors) = frozen(root, out)
    selection_sha = file_sha256(out/"selection.json")
    stamps = {}
    for role in ("calibration", "retrospective"):
        for item in measured_scenes(root, out, role):
            sid = item[0]
            path = out/"actor"/f"{sid}.json"
            stamp = path.with_suffix(".sha256")
            case_receipt = out/"actor_receipts"/f"{sid}.json"
            if path.is_file() and stamp.is_file() and case_receipt.is_file():
                previous = sealed(case_receipt)
                if previous["selection_sha256"] == selection_sha:
                    stamps[sid] = check(path, previous["sha256"])
                    print("Reused sealed actor", role, sid, flush=True)
                    continue
            engines = case_inputs(root, sid, cfg, old, prior, priors)
            payload = {}
            for arm, numberer in engines.items():
                all_rules = {}
                for method in methods(lock):
                    margin = lock["margin"] if method.endswith("/calibrated") else lock["comparison_margin"]
                    all_rules[method] = numberer.infer(method, margin, details=method not in ABLATIONS)
                payload[arm] = {"descriptors": numberer.rows, "rules": all_rules}
                numberer.clear()
            receipt(path, payload)
            stamps[sid] = file_sha256(path)
            receipt(case_receipt, {"selection_sha256": selection_sha, "sha256": stamps[sid]})
            print("Actor sealed", role, sid, flush=True)
    receipt(out/"actor_freeze.json", {"actors": stamps, "selection_sha256": selection_sha})


def oracle_numbering(base, labels):
    clusters = [{**r, "level": labels.get(r["id"]),
                 "reason_code": "assigned" if labels.get(r["id"]) else "insufficient_evidence"}
                for r in base["clusters"]]
    return {**base, "clusters": clusters, "first_level": None}


def oracle_mask_stage(root, out):
    _, (_, _, original, _, _) = frozen(root, out)
    seal = sealed(out/"actor_freeze.json")
    check(out/"selection.json", seal["selection_sha256"])
    manifests = {}
    for role in ("calibration", "retrospective"):
        for item in measured_scenes(root, out, role):
            sid = item[0]
            check(out/"actor"/f"{sid}.json", seal["actors"][sid])
            _, _, ref, _ = score_case(item, original)
            manifests[sid] = {"role": role, "arms": {arm: export_mask(
                out/"oracle_masks"/sid/f"{arm}.npz", perfect_mask(item[3][arm], ref)) for arm in ARMS}}
    receipt(out/"oracle_masks_manifest.json", {"sessions": manifests, "tie_break": "smallest level integer",
        "actor_freeze_sha256": file_sha256(out/"actor_freeze.json")})


def evaluate(root, out):
    import numpy as np

    lock, (cfg, old, original, prior, _) = frozen(root, out)
    seal = sealed(out/"actor_freeze.json")
    check(out/"selection.json", seal["selection_sha256"])
    mask_manifest = sealed(out/"oracle_masks_manifest.json")
    check(out/"actor_freeze.json", mask_manifest["actor_freeze_sha256"])
    cases, transitions, oracles, pools = {}, {}, {}, {}
    for role in ("calibration", "retrospective"):
        cases[role] = {}
        for item in measured_scenes(root, out, role):
            sid = item[0]
            path = out/"actor"/f"{sid}.json"
            check(path, seal["actors"][sid])
            payload = sealed(path)
            _, _, ref, reference = score_case(item, original)
            results, changes, offline, pool_report = {}, {}, {}, {}
            for arm in ARMS:
                cloud = item[3][arm]
                base = cluster_score(cloud, ref)
                oracle = perfect_mask(cloud, ref)
                mask_receipt = mask_manifest["sessions"][sid]["arms"][arm]
                path = out/"oracle_masks"/sid/f"{arm}.npz"
                check(path, mask_receipt["sha256"])
                with np.load(path) as frozen_mask:
                    for key, value in (("vertex_index", oracle.indices), ("target_qualified", oracle.target),
                                       ("oracle_level", oracle.levels), ("oracle_correct_mask", oracle.mask),
                                       ("oracle_correct_vertex_index", oracle.indices[oracle.mask])):
                        if not np.array_equal(frozen_mask[key], value):
                            raise ValueError(f"Changed frozen Oracle mask {sid} {arm} {key}")
                arm_data = payload[arm]
                ctx = association_context(arm_data["descriptors"], cloud, ref, prior, old)
                predictions = arm_data["rules"]
                results[arm] = {m: score(cloud, v, ref, base, reference, oracle,
                                         ctx if "group_hypotheses" in v else None)
                                for m, v in predictions.items()}
                changes[arm] = {m: preservation(cloud, predictions["B0"], predictions[m], ref, base,
                                  before_score=results[arm]["B0"], after_score=results[arm][m])
                                for m in methods(lock) if m != "B0"}
                changes[arm]["B4->B5"] = preservation(cloud, predictions["B4"], predictions["B5"], ref, base,
                    before_score=results[arm]["B4"], after_score=results[arm]["B5"])
                pool = [{**h, "id": f"B5:{h['id']}"} for h in predictions["B5"]["candidate_hypotheses"]]
                for m in (*COMPARATORS, "B5", "B5/best"):
                    pool.append({"id": m, "source": m, "labels": {r["id"]: r["level"]
                                                                for r in predictions[m]["clusters"]}})
                winner = whole_case_oracle(cloud, pool, ref, oracle)
                pool_report[arm] = {k: v for k, v in winner.items() if k != "absolute"}
                levels = {int(k): int(oracle.levels[np.flatnonzero(cloud["membership"] == k)[0]])
                          for k in np.unique(cloud["membership"]) if k >= 0}
                labels = {"Perfect": {k: v for k, v in levels.items() if v},
                          "Pool": winner["best"]["labels"]}
                offline[arm] = {}
                for key, label in labels.items():
                    # Retain the archived anchor and association context, replacing only the numbering output.
                    fields = ("clusters", "anchor", "positions", "tracks", "chains", "forward", "backward",
                              "latent_positions", "hypotheses", "reason", "first_level", "primary")
                    skeleton = {k: v for k, v in predictions["B0"].items() if k in fields}
                    numbered = oracle_numbering(skeleton, label)
                    offline[arm][key] = {"numbering": numbered, "reference_membership": False,
                                        "score": score(cloud, numbered, ref, base, reference, oracle)}
            cases[role][sid], transitions[sid], oracles[sid], pools[sid] = results, changes, offline, pool_report
            print("Evaluated", role, sid, flush=True)
        check_counts(role, cases[role])
    summaries = {role: {arm: {m: summary([r[arm][m] for r in cohort.values()]) for m in methods(lock)}
                        for arm in ARMS} for role, cohort in cases.items()}
    held = cases["retrospective"]
    prev = summaries["retrospective"]["R2"]["B0"]
    d = prev["domains"]["target_semantic"]
    if (d["correct"], d["assigned"], d["qualified"], prev["structures"]["numbered_50"],
        prev["structures"]["numbered_75"], prev["oracle_conditioned"]["oracle_correct"]) != (
            9830, 12294, 14083, 166, 152, 13241):
        raise ValueError("V13.2 R2/B4 and its Perfect ceiling did not reproduce")
    if summaries["retrospective"]["R2"]["C4"]["domains"]["target_semantic"]["correct"] != 9817:
        raise ValueError("V13.3 R2/C4 did not reproduce")
    intervals = {arm: {m: paired_targets({sid: d[arm][m] for sid, d in held.items()},
                         {sid: d[arm]["B0"] for sid, d in held.items()}, **cfg["bootstrap"])
                         for m in (*CORE, "B5/best", lock["candidate_method"])} for arm in ARMS}
    receipt(out/"retrospective.json", {"cases": cases, "summary": summaries, "preservation": transitions,
                                     "paired": intervals})
    receipt(out/"evaluator_oracles.json", oracles)
    receipt(out/"candidate_pool.json", pools)
    write_csv(out, cases)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("phase", choices=("select", "seal_actors", "oracle_mask_stage", "evaluate"))
    cli.add_argument("root", type=Path)
    cli.add_argument("out", type=Path)
    args = cli.parse_args()
    globals()[args.phase](args.root, args.out)
