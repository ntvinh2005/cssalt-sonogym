"""Diagnose the sealed retrospective maps and stress the numbering rules on development data."""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from run_stage1_confirmation import file_sha256
from .stage1_landmark_v6_data import check, sealed
from .stage1_landmark_v81_data import receipt
from .stage1_landmark_v13_evaluate import maps
from .stage1_landmark_v131_evaluate import _matched_levels, reference_domains
from .stage1_landmark_v131_run import changes, cluster_score
from .stage1_landmark_v132_diagnose import exclude, remove
from .stage1_landmark_v132_evaluate import _qualified_owners
from .stage1_landmark_v132_run import context, infer, parameters, score_case
from .stage1_landmark_v133_diagnose import confusion
from .stage1_landmark_v133_rules import solve_arm
from .stage1_landmark_v134a_data import measured_scenes, parent
from .stage1_landmark_v134a_evaluate import perfect_mask, score, whole_case_oracle
from .stage1_landmark_v134a_rules import Numbering
from .stage1_landmark_v134a_run import case_inputs, oracle_numbering, state

FAILURES = ("s0344", "s1372", "s1233", "s1395")


def all_candidates(root, out):
    """Measure the separate whole-case ceiling across every sealed principal generator."""
    freeze = sealed(out/"actor_freeze.json")
    masks = sealed(out/"oracle_masks_manifest.json")
    check(out/"actor_freeze.json", masks["actor_freeze_sha256"])
    _, _, original, _, _ = state(root, out)
    all_cases = {}
    for role in ("calibration", "retrospective"):
        all_cases[role] = {}
        for item in measured_scenes(root, out, role):
            sid = item[0]
            path = out/"actor"/f"{sid}.json"
            check(path, freeze["actors"][sid])
            actors = sealed(path)
            _, _, ref, reference = score_case(item, original)
            arms = {}
            for arm, data in actors.items():
                cloud = item[3][arm]
                oracle = perfect_mask(cloud, ref)
                mask_path = out/"oracle_masks"/sid/f"{arm}.npz"
                check(mask_path, masks["sessions"][sid]["arms"][arm]["sha256"])
                with np.load(mask_path) as cached:
                    if not np.array_equal(cached["oracle_correct_vertex_index"], oracle.indices[oracle.mask]):
                        raise ValueError("All-generator audit must use the same exact Oracle domain")
                hypotheses = []
                for name, result in data["rules"].items():
                    hypotheses.extend({**h, "id": f"{name}:{h['id']}", "source": f"{name} {h['source']}"}
                                      for h in result.get("candidate_hypotheses", ()))
                    hypotheses.append({"id": name, "source": name, "labels": {
                        r["id"]: r["level"] for r in result["clusters"]}})
                winner = whole_case_oracle(cloud, hypotheses, ref, oracle)
                labels = winner["best"]["labels"]
                numbering = oracle_numbering(data["rules"]["B0"], labels)
                arms[arm] = {"best": winner["best"], "unique_candidates": winner["unique_candidates"],
                    "score": score(cloud, numbering, ref, cluster_score(cloud, ref), reference, oracle)}
            all_cases[role][sid] = arms
            print("All sealed hypotheses evaluated", role, sid, flush=True)
    receipt(out/"all_candidate_pool.json", {"cases": all_cases,
        "scope": "Every retained hypothesis from each sealed principal generator, plus the final maps "
                 "from all evaluated methods and ablations. The verifier ranks a narrower pool. "
                 "This reference-assisted diagnostic selects one whole map per case."})


def ordinal_audit(data, owners, level):
    rows = data["descriptors"]
    known = {r["id"] for r in rows if r["track"] is not None and owners.get(r["id"]) == level}
    found = {}
    for arm in ("B1", "B2", "B3", "B5"):
        result = data["rules"][arm]
        tracked = {cid for track in result["tracks"].values()
                   for direction in ("hypotheses", "reverse_hypotheses")
                   for option in track[direction] for position in option["positions"]
                   for cid in position["members"] if cid in known}
        clean = []
        mixed = []
        for group in result.get("group_hypotheses", ()):
            represented = {owners[cid] for cid in group["members"] if cid in owners}
            covered = known.intersection(group["members"])
            if not covered:
                continue
            (clean if represented == {level} else mixed).append(sorted(covered))
        first_full_rank = None
        for rank, hypothesis in enumerate(result.get("candidate_hypotheses", ()), start=1):
            labels = {int(cid): lev for cid, lev in hypothesis["labels"].items()}
            assigned = {cid for cid, lev in labels.items() if lev == level and cid in owners}
            if known and known <= assigned and all(owners[cid] == level for cid in assigned):
                first_full_rank = rank
                break
        found[arm] = {"independent_ids": sorted(tracked), "largest_clean": max(clean, key=len, default=[]),
                      "distinct_clean": len({tuple(x) for x in clean}), "mixed_groups": len(mixed),
                      "first_rank_with_all_qualified_track_clusters_clean_and_correct": first_full_rank}
    return {"qualified_track_clusters": sorted(known), "stages": found}


def failure_cases(root, out):
    lock = sealed(out/"selection.json")
    benchmark = sealed(out/"retrospective.json")
    pools = sealed(out/"candidate_pool.json")
    oracles = sealed(out/"evaluator_oracles.json")
    stamp = sealed(out/"actor_freeze.json")
    prior_cases = sealed(parent(root)/"failure_cases.json")
    control = prior_cases["control"]
    _, _, original, _, _ = state(root, out)
    cases = {}
    for item in measured_scenes(root, out, "retrospective"):
        sid = item[0]
        if sid not in (*FAILURES, control):
            continue
        path = out/"actor"/f"{sid}.json"
        check(path, stamp["actors"][sid])
        data = sealed(path)
        _, _, ref, _ = score_case(item, original)
        details = {}
        for arm, actor_data in data.items():
            cloud = item[3][arm]
            target = reference_domains(ref)["target_semantic"]
            owners = _qualified_owners(cloud, ref, target)
            matched = _matched_levels(ref, cluster_score(cloud, ref), .50)
            names = dict.fromkeys(("B0", "C4", "B2", "B3", "B4", "B5", "B5/best", lock["candidate_method"]))
            elements = {m: actor_data["rules"][m] for m in names}
            for m in ("Pool", "Perfect"):
                elements[m] = oracles[sid][arm][m]["numbering"]
            matrices = {}
            for m, result in elements.items():
                emitted = {r["id"]: r["level"] or 0 for r in result["clusters"]}
                absolute = maps(cloud, result)[0]
                matrices[m] = {"target_points": confusion(ref["owner"][target], absolute[target]),
                               "matched_instances": confusion(list(matched.values()),
                                                              [emitted[i] for i in matched])}
            best = pools[sid][arm]["best"]
            winner = actor_data["rules"]["B5"]["hypotheses"][:3]
            details[arm] = {"levels": {i: ordinal_audit(actor_data, owners, i) for i in range(1, 6)},
                            "candidate_pool_best": best, "highest_actor_candidates": winner,
                            "confusion": matrices}
        table = benchmark["cases"]["retrospective"][sid]["R2"]
        b0, b5 = (table[m]["domains"]["target_semantic"] for m in ("B0", "B5"))
        pool = details["R2"]["candidate_pool_best"]
        previous = prior_cases["cases"].get(sid, {}).get("mechanism")
        text = (f"On frozen R2 clusters, the archived map numbered {b0['correct']}/{b0['qualified']} "
                f"target points correctly. B5 numbered {b5['correct']} correctly and assigned {b5['assigned']}. "
                f"The evaluator-only best whole-case candidate numbered {pool['target_correct']} correctly. ")
        if sid == "s1372":
            audit = details["R2"]["levels"][3]
            clean = audit["stages"]["B5"]["largest_clean"]
            text += (f"Independent hypotheses kept {len(audit['stages']['B5']['independent_ids'])} of "
                     f"{len(audit['qualified_track_clusters'])} qualified L3 track clusters. "
                     f"The largest retained pure L3 alignment contained {len(clean)} of those clusters.")
        elif sid == "s1395":
            c4 = table["C4"]["domains"]["target_semantic"]
            text += f"V13.3 C4 assigned {c4['assigned']} of the same target points."
        elif previous:
            text += previous
        cases[sid] = {"mechanism": text, "archived_mechanism": previous,
                      "confusion": details["R2"]["confusion"]["B0"], "representations": details}
    if set(cases) != {*FAILURES, control}:
        raise ValueError("Missing diagnostic case")
    receipt(out/"failure_cases.json", {"failed_cases": FAILURES, "control": control, "cases": cases,
        "retro_status": "DEVELOPMENT_EXPOSED", "actor_freeze_sha256": file_sha256(out/"actor_freeze.json")})


def rebuilt(numberer, rows, anchor):
    valid = {r["id"] for r in rows}
    archive = {k: remove(v, {c["id"] for c in v["clusters"]} - valid) for k, v in numberer.archive.items()}
    return Numbering(rows, anchor, [anchor], numberer.prior, numberer.old, numberer.cfg, numberer.priors, archive)


def perturbations(engine, baseline):
    rows = engine.rows
    best = {r["id"]: r["level"] for r in baseline["clusters"] if r["level"] is not None}
    positions = baseline["positions"]
    spacing = engine.prior["spacing"]
    chosen = [r for r in rows if r["id"] in best]
    strongest = max(chosen, key=lambda r: r["reliability"], default=None)
    remove_ids = {}
    for p, name in ((0, "TP"), (1, "SAP")):
        target = max((r for r in chosen if r["part"] == p), key=lambda r: r["reliability"], default=None)
        if target:
            remove_ids[f"one_{name}"] = {target["id"]}
    if strongest:
        candidates = [r for r in chosen if r["track"] and best[r["id"]] in (2, 3, 4)]
        middle_track = max(candidates, key=lambda r: r["reliability"], default=None)
        if middle_track:
            remove_ids["single_track_missing_internal"] = {
                r["id"] for r in rows if r["track"] == middle_track["track"] and
                abs(r["s_common"]-middle_track["s_common"]) <= .28*spacing}
        shadow = {**strongest, "id": max(r["id"] for r in rows)+1}
        yield "duplicate", rows+[shadow], engine.anchor, set()
        same = [r for r in rows if r["part"] == strongest["part"] and r["track"] == strongest["track"]]
        switched = next((r["track"] for r in rows if r["part"] == strongest["part"]
                         and r["track"] and r["track"] != strongest["track"]), None)
        if switched and len(same) >= 2:
            moved = [{**r, "track": switched} if r["id"] == strongest["id"] else r for r in rows]
            yield "wrong_cross_track_association", moved, engine.anchor, set()
    if positions:
        if len(positions) >= 3:
            middle = positions[len(positions)//2]["center"]
            remove_ids["all_tracks_missing_internal"] = {
                r["id"] for r in rows if abs(r["s_common"]-middle) < .38*spacing}
        first, last = positions[0]["center"], positions[-1]["center"]
        remove_ids["reduced_cranial_coverage"] = {r["id"] for r in rows if r["s_common"] > last-.36*spacing}
        remove_ids["caudal_multiple_tracks"] = {r["id"] for r in rows if r["s_common"] < first+.36*spacing}
        for name, outside in (("exclude_caudal_lookalike", [r for r in rows if r["s_common"] < first-.5*spacing]),
                              ("exclude_cranial_lookalike", [r for r in rows if r["s_common"] > last+.5*spacing])):
            if outside:
                remove_ids[name] = {max(outside, key=lambda r: r["reliability"])["id"]}
        for label, subset in (("local_spacing", [r for r in rows if r["s_common"] >= (first+last)/2]),
                              ("correlated_track_displacement", [r for r in rows if r["part"] == 0])):
            if subset:
                ids = {r["id"] for r in subset}
                perturbed = [{**r, "s_common": r["s_common"]+5., "median": np.asarray(r["median"])+[5,0,0],
                              "quantiles": np.asarray(r["quantiles"])+[5,0,0]} if r["id"] in ids else r for r in rows]
                yield label, perturbed, engine.anchor, set()
    for name, ids in remove_ids.items():
        if ids:
            yield name, [r for r in rows if r["id"] not in ids], engine.anchor, ids
    if engine.anchor["valid"]:
        for delta in (-8., -4., 4., 8., -spacing):
            a = engine.anchor
            moved = {**a, "s": a["s"]+delta, "interval": [x+delta for x in a["interval"]]}
            yield f"anchor_{delta:+.1f}_mm", rows, moved, set()


def robust(root, out):
    cfg, old, original, prior, priors = state(root, out)
    _, _, old_fit, legacy_fit = parameters(root)
    observations, leave_out = {}, {}
    legacy_cfg = sealed(parent(root)/"selection.json")
    archive_protocol = Path("experiments/multi_anatomy/stage1_model_b_v13_3/protocol.json")
    from run_stage1_confirmation import read_json
    c4_cfg = read_json(archive_protocol)
    for role in ("fitting", "calibration"):
        observations[role] = {}
        for item in measured_scenes(root, out, role):
            sid = item[0]
            if role == "fitting":
                adjusted = exclude(old_fit, legacy_fit, sid)
                fitted_prior = {**adjusted["prior"], "track_spacing": {
                    name: {**v, "median_mm": v["leave_one_out_median_mm"].get(sid, v["median_mm"])}
                    for name, v in prior["track_spacing"].items()}}
                data = context(item, root, old, original, adjusted, fitting=True)["J0"]
                margin = old["default_margin"]
                c4 = solve_arm(data["rows"], data["anchor"], fitted_prior, old, c4_cfg, priors,
                               "C4", mode="extent", margin=legacy_cfg["margin"], details=False)
                hist = {"B0": infer(data, fitted_prior, old, "B4", margin), "Anchor": data["B0"],
                        "C4": c4, "C4/best": c4}
                numberer = Numbering(data["rows"], data["anchor"], [data["anchor"]], fitted_prior,
                                    old, cfg, priors, hist)
                cloud = item[3]["J0"]
                _, _, ref, reference = score_case(item, original)
                base, mask = cluster_score(cloud, ref), perfect_mask(cloud, ref)
                leave_out[sid] = {m: score(cloud, numberer.infer(m, details=False), ref, base, reference, mask)
                                  for m in ("B0","B2","B3","B5")}
            else:
                numberer = case_inputs(root, sid, cfg, old, prior, priors)["R2"]
            # Isolate the new generator under perturbations. Reusing fixed archived labels here
            # would mask sensitivity to changes in the observed geometry.
            baseline = numberer.infer("B3", details=False)
            samples = {}
            for name, rows, anchor, deleted in perturbations(numberer, baseline):
                variant = rebuilt(numberer, rows, anchor)
                predicted = variant.infer("B3", details=False)
                samples[name] = changes(remove(baseline, deleted), predicted)
                variant.clear()
            observations[role][sid] = samples
            numberer.clear()
            print("Development perturbations", role, sid, flush=True)
    counts = {}
    for role, by_id in observations.items():
        counter = {}
        for samples in by_id.values():
            for k, v in samples.items():
                counter.setdefault(k, Counter()).update({"evaluated": 1, "informative": int(v["informative"]),
                    "global_shift": int(v["global_shift"]), "collapse": int(v["collapse"]), "changed": v["changed"],
                    "lost": v["lost"]})
        counts[role] = counter
    receipt(out/"robustness.json", {"cases": observations, "summary": counts, "arm": "B3",
        "rationale": "Fresh ordinal hypotheses under each intervention, with no archived numbered candidate fallback."})
    receipt(out/"fitting_leave_one_out.json", {"cases": leave_out, "representation": "J0",
        "scope": "Spacing, offsets and anchor bias refit without the scored anatomy. Archived V13.3 geometric "
                 "relationship statistics remain pooled on D16. This is a partial fitting sensitivity analysis."})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("phase", choices=("robust", "failure_cases", "all_candidates"))
    cli.add_argument("root", type=Path)
    cli.add_argument("out", type=Path)
    args = cli.parse_args()
    globals()[args.phase](args.root, args.out)
