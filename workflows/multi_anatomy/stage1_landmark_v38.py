"""Run the three V38 archive investigations and fixed-representation intervention ladder."""

import argparse
from collections import defaultdict
from pathlib import Path
import time

import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import average_precision_score, roc_auc_score

from run_stage1_confirmation import file_sha256, read_json
from .stage1_landmark_v6_data import check, sealed
from .stage1_landmark_v19_evaluate import write_csv
from .stage1_landmark_v29_evaluate import reference
from .stage1_landmark_v29_metrics import compare_fixed, fields
from .stage1_landmark_v31_evaluate import fixed_index
from .stage1_landmark_v32_oracle import scores_against
from .stage1_landmark_v34_repair import read_map
from .stage1_landmark_v37_audit import apply_levels
from .stage1_landmark_v38_evidence import (FAMILIES, OLD_PART, constrained_local, native, public_regions,
                                          qualify_regions, relation_rows)
from .stage1_landmark_v38_shape import actor_pairs, library
from .stage1_landmark_v81_data import emit, receipt
from .stage1_landmark_v92_evaluate import npz
from .stage1_landmark_v151 import load_stage
from .v36_surface import A3, V17, existing, nodes as public_nodes, public_pose
from .v36_surface_evaluate import owner as qualified_owner

SPEC = Path("experiments/multi_anatomy/stage1_model_b_v38/protocol.json")
OWN = Path("experiments/multi_anatomy/v36_surface/protocol.json")


def table(path, rows):
    if rows:
        write_csv(path, rows)
    else:
        path.write_text("status\nNO_ELIGIBLE_ROWS\n")


def inventory_path(work, sid):
    path, = (work / "sonogym-v32" / "inventory").glob(f"*/{sid}")
    return path


def fixed_masks(pred, ref, levels):
    idx = fixed_index(pred["xyz_mm"], ref)
    matched, _, _, correct, lumbar, joint = compare_fixed(idx, fields(pred["part"], levels, pred["side"]), ref)
    return matched, correct, lumbar, joint


def baseline(work, sid, ref, primary):
    path = inventory_path(work, sid)
    e0, _ = read_map(path / "E0-original.npz")
    s1, _ = read_map(path / "E0-S1.npz")
    official, _ = read_map(path / "Official-original.npz")
    v34_path = Path(sealed(work / "sonogym-v34" / "repair" / "actor_seal.json")["maps"][sid])
    v34, card = read_map(v34_path.with_suffix(".npz"))
    for k in ("xyz_mm", "vertex", "part", "side", "membership"):
        np.testing.assert_array_equal(v34[k], primary[k])
    old = {name: fixed_masks(pred, ref, pred["levels"][0]) for name, pred in
           (("V34", v34), ("E0", e0), ("E0_S1", s1), ("R2_G0", official))}
    v37_path = work / "sonogym-v37" / "audit" / "maps" / f"{sid}.npz"
    pin = sealed(work / "sonogym-v37" / "audit" / "lineage.json")
    check(v37_path, pin["artifacts"][sid]["oracle_maps"])
    replay = npz(v37_path)
    o34 = v34["levels"][0]
    np.testing.assert_array_equal(o34, replay["O0"])
    np.testing.assert_array_equal(v34["vertex"], replay["vertex"])
    counts = {key: int((item[2] & item[3]).sum()) for key, item in old.items()}
    counts["perfect_level"] = int((old["V34"][2] & old["V34"][1][:, 0] & old["V34"][1][:, 2]).sum())
    counts.update({key: int((z[2] & z[3]).sum()) for key in ("O1", "O1_exact_relative", "O2_exact_relative")
                   if (z := fixed_masks(v34, ref, replay[key]))})
    anchor = card["records"][0].get("anchor")
    return v34, old, counts, anchor


def make_constraints(image, facet, ownership, cfg):
    result = defaultdict(set)
    groups = defaultdict(set)
    for r in image:
        if len(r["frame_votes"]) < cfg["minimum_frame_votes"]:
            continue
        a, b = r["original_a"], r["original_b"]
        if a >= 0 and b >= 0 and a != b:
            result["B-original_" + r["observation"]].add((a, b, r["offset"]))
        a, b = r["verified_a"], r["verified_b"]
        if a == b or a not in ownership or b not in ownership:
            continue
        if ownership[b][1] - ownership[a][1] != r["offset"]:
            continue
        if r["part_a"] in FAMILIES and r["part_b"] in FAMILIES:
            result["B-verified_" + r["observation"]].add((a, b, r["offset"]))
        if r["offset"] == 0 and ({r["part_a"], r["part_b"]} & {3, 7}):
            groups["expanded"].add((a, b, 0))
    for r in facet:
        if r["geometry_supported"] < cfg["minimum_frame_votes"]:
            continue
        a, b = r["cranial_iap"], r["caudal_sap"]
        u, v = ((r["original_a"], r["original_b"]) if r["part_a"] == 7 else
                (r["original_b"], r["original_a"]))
        if u >= 0 and v >= 0 and u != v:
            # A-O1 uses correct visible fine types with the original measured binding.
            result["A-O1"].add((u, v, 1))
            if r["signed_correct"]:
                result["A-O2"].add((u, v, 1))
        if r["signed_correct"] and a in ownership and b in ownership and a != b:
            if ownership[b][1] - ownership[a][1] == 1:
                result["A-O3"].add((a, b, 1))
    result["A-O4"] = result["A-O3"] | groups["expanded"]
    for stage in ("original", "verified"):
        for mode in ("image", "window", "complementary"):
            result[f"B-{stage}_all"] |= result[f"B-{stage}_{mode}"]
    return result


def score(case, arm, pred, ref, old, levels, explanation, events, resolved):
    matched, correct, lumbar, joint = fixed_masks(pred, ref, levels)
    row = dict(anatomy=case, arm=arm, lumbar_den=int(lumbar.sum()), full_den=len(lumbar),
               fixed_lumbar_joint=int((lumbar & joint).sum()), fixed_full_joint=int(joint.sum()),
               fixed_lumbar_level=int((lumbar & correct[:, 1]).sum()), relation_edges=len(events),
               changed_vertices=int((levels != pred["levels"][0]).sum()), resolved_clusters=len(resolved),
               anchor_claim_status=str(dict(explanation)))
    for name, (seen, _, _, good) in old.items():
        for scope, result in scores_against(joint, matched, good, seen, lumbar).items():
            row.update({f"{name}_{scope}_{key}": value for key, value in result.items()})
    return row


def match_report(rows):
    result = []
    for arm in ("centroid_extent", "surface", "semantic_surface", "visible_surface"):
        for subset in ("all", "matched", "E2", "uncovered"):
            complete = [r for r in rows if r["arm"] == arm and r["reference"] in (0, 1) and r["score"] is not None]
            if subset == "matched":
                by = defaultdict(list)
                for r in complete:
                    by[r["anatomy"], r["family"]].append(r)
                complete = []
                for q in by.values():
                    a, b = ([r for r in q if r["reference"] == i] for i in (1, 0))
                    if not a or not b:
                        continue
                    cost = np.array([[max(abs(i["distance_mm"] - j["distance_mm"]),
                                          abs(i["longitudinal_mm"] - j["longitudinal_mm"]))
                                      for j in b] for i in a])
                    x, y = linear_sum_assignment(np.where(cost <= 6, cost, 1e6))
                    for i, j in zip(x, y):
                        if cost[i, j] <= 6:
                            complete.extend((a[i], b[j]))
            if subset in ("E2", "uncovered"):
                complete = [r for r in complete if (r["E2"] is not None) == (subset == "E2")]
            for measure in ("score", "E2", "distance_mm", "longitudinal_mm"):
                take = [r for r in complete if r[measure] is not None]
                y = [r["reference"] for r in take]
                values = [(1 if measure in ("score", "E2") else -1) * r[measure] for r in take]
                result.append({"arm": arm, "subset": subset, "measure": measure, "pairs": len(y),
                               "anatomies": len({r["anatomy"] for r in take}),
                               "positive": sum(y), "adjacent": len(y) - sum(y),
                               "auc": roc_auc_score(y, values) if len(set(y)) > 1 else None,
                               "ap": average_precision_score(y, values) if len(set(y)) > 1 else None})
    return result


def case_run(root, work, out, case, dataset, cfg, own_cfg, templates):
    data = dataset[case]
    public, pose_hashes = public_pose(root, case, {"cases": dataset})
    base, pred, actor, (raw, xyz, mapping, frame, error, member), hashes = existing(root, work, case, public)
    regions = public_regions(raw, mapping, frame, member, data["baseline_threshold"], cfg)
    saved = {"frame": np.array([r["frame"] for r in regions]), "region": np.array([r["id"] for r in regions]),
             "resolved_cluster": np.array([r["original"] for r in regions]),
             "center": np.array([r["center"] for r in regions])}
    receipt_path = out / "actor" / f"{case}.json"
    dig = emit(receipt_path.with_suffix(".npz"), **saved)
    old_nodes = public_nodes(base, pred)
    rows = {r["id"]: r for r in actor["nodes"]}
    learned = actor["probabilities"]["E2_only"]
    graph = {tuple(sorted(edge)): p[4] for edge, p in zip(actor["edges"], learned, strict=True)}
    strong_boundaries = [(int(i), int(j), int(np.argmax(p)) - 4) for (i, j), p in
                         zip(actor["edges"], learned, strict=True) if max(p) >= .9 and abs(int(np.argmax(p)) - 4) <= 1]
    prior = load_stage(root, actor["stage"])[4]["prior"]
    actor_membership = np.where(mapping >= 0, member[mapping.clip(0)], -1)
    hypotheses = actor_pairs(case, old_nodes, graph, raw, {**public, "fused_xyz": xyz}, frame,
                            actor_membership, templates, prior["prior"]["spacing"], cfg) if templates else []
    receipt(receipt_path, {"arrays": dig, "registered_error_mm": error, "pose_source": pose_hashes,
                           "inputs": hashes, "shape_hypotheses": hypotheses})
    # Reference reads begin after the independent public candidates have a checksum.
    ref, ref_hash = reference(root / V17, case)
    v34, old, counts, v34_anchor = baseline(work, case, ref, base)
    native_file = root / A3 / "supervision" / case / "rays.npz"
    with np.load(native_file, allow_pickle=False) as z:
        qualified, visibility, native_hashes = native(root, case, data, raw, mapping, frame, {"target": z["target"]}, cfg)
    regions_qualified = list(qualify_regions(regions, qualified, mapping, member, cfg))
    image, facet = relation_rows(case, regions_qualified, public, raw, cfg)
    owners = {i: result for i in old_nodes if (result := qualified_owner(base, ref, i, own_cfg)) is not None}
    constraints = make_constraints(image, facet, owners, cfg)
    levels = v34["levels"][0]
    incumbent = {i: int(np.median(levels[np.asarray(n["vertices"], int)])) for i, n in rows.items()}
    records, shape_rows = [], []
    anchor = actor["numbering"]["anchor"]
    if v34_anchor and v34_anchor.get("valid"):
        anchor = next((r for r in actor["anchors"] if r["valid"] and r["s"] == v34_anchor.get("s")), v34_anchor)
    for item in hypotheses:
        i, j = item["i"], item["j"]
        delta = owners[j][1] - owners[i][1] if i in owners and j in owners else None
        for name, both in item["models"].items():
            value = both["adjacent"]["cost"] - both["same"]["cost"] if len(both) == 2 else None
            shape_rows.append({**{k: item[k] for k in ("anatomy", "distance_mm", "longitudinal_mm", "E2", "family")},
                               "i": i, "j": j, "arm": name, "score": value,
                               "reference": int(delta == 0) if delta is not None and abs(delta) <= 1 else None,
                               "same_cost": both.get("same", {}).get("cost"),
                               "adjacent_cost": both.get("adjacent", {}).get("cost"),
                               "same_rays": both.get("same", {}).get("rays"),
                               "same_contradictions": both.get("same", {}).get("proximal_contradictions"),
                               "adjacent_rays": both.get("adjacent", {}).get("rays"),
                               "adjacent_contradictions": both.get("adjacent", {}).get("proximal_contradictions")})
            # A narrow affirmative source can propose a same-owner tie that contradicts the incumbent.
            # The template supplies no absolute level or unsupported relationship.
            if name == "visible_surface" and value is not None and value >= 1.0:
                constraints["C-shape"].add((i, j, 0))
    arms = ("G", "A-O1", "A-O2", "A-O3", "A-O4", "B-original_image", "B-original_window",
            "B-original_complementary", "B-original_all", "B-verified_image", "B-verified_window",
            "B-verified_complementary", "B-verified_all", "C-shape", "Safeguarded_V34")
    altered = {}
    for arm in arms:
        events = constraints[arm]
        claims, diagnostics = constrained_local(rows, events, incumbent, prior, anchor, cfg, strong_boundaries)
        new = apply_levels(levels, {i: n["vertices"] for i, n in rows.items()}, claims)
        records.append(score(case, arm, v34, ref, old, new, diagnostics, events, claims))
        altered[arm.replace("-", "_")] = new
    qfile = out / "evaluation" / f"{case}.npz"
    qh = emit(qfile, vertex=v34["vertex"], graded_region_ids=np.array([r["id"] for r in regions_qualified if "owner" in r]),
              **altered)
    visual_candidates = [r for r in regions_qualified if "owner" in r]
    review = {}
    def materialize(r):
        f = r["frame"]
        points = r["hits"]
        checked = r.get("fine_hits", [])
        return {"frame_index": f, "frame_id": int(public["frame"][f]), "region": r["id"],
                "measured_pixels": np.column_stack((raw["pixel_row"][points], raw["pixel_col"][points])).tolist(),
                "evaluator_pixels": np.column_stack((raw["pixel_row"][checked], raw["pixel_col"][checked])).tolist(),
                "owner": r.get("owner"), "subregion": r.get("part"), "cluster": r["original"]}
    for name, code in (("Lamina provisional witness", 3), ("IAP provisional witness", 7)):
        candidate = [r for r in visual_candidates if r["part"] == code]
        if candidate:
            review[name] = [materialize(max(candidate, key=lambda r: r["qualified_hits"]))]
    for name, pairs in (("IAP–SAP candidate", facet),
                        ("Same-vertebra image relationship", [r for r in image if r["offset"] == 0]),
                        ("Adjacent-vertebra image relationship", [r for r in image if abs(r["offset"]) == 1])):
        if pairs:
            example = max(pairs, key=lambda r: (r.get("geometry_supported", 0), len(r["frame_votes"])))
            review[name] = [materialize(regions_qualified[example[k]]) for k in ("a", "b")]
    receipt(qfile.with_suffix(".json"), {"arrays": qh, "actor": file_sha256(receipt_path), "review": review,
             "reference": ref_hash, "native": native_hashes,
             "relations": {arm: sorted(value) for arm, value in constraints.items() if value}})
    for item in [*image, *facet]:
        item["frame_votes"] = len(item["frame_votes"])
    return (dict(anatomy=case, cohort=data["cohort"], fixed_lumbar=int(old["V34"][2].sum()),
                 fixed_full=len(old["V34"][2]), regions=len(regions),
                 qualified_regions=sum("owner" in r for r in regions_qualified), **counts),
            visibility, image, facet, records, shape_rows)


def pooled(rows):
    result = []
    for arm in dict.fromkeys(r["arm"] for r in rows):
        sub = [r for r in rows if r["arm"] == arm]
        accuracy = np.array([r["fixed_lumbar_joint"] / r["lumbar_den"] for r in sub])
        gains = np.array([r["V34_lumbar_new"] - r["V34_lumbar_lost"] for r in sub])
        result.append({"arm": arm, "anatomies": len(sub), "improved_anatomies": int((gains > 0).sum()),
                       "anatomies_above_90": int((accuracy > .9).sum()),
                       "catastrophic_under_20": int((accuracy < .2).sum()),
                       "lower_tail_mean": float(np.sort(accuracy)[:max(1, len(sub) // 4)].mean()),
                       "quartile_25": float(np.quantile(accuracy, .25)), "worst": float(np.min(accuracy)),
                       "v34_net_lumbar": int(gains.sum()),
                       **{k: sum(r[k] for r in sub) for k in sub[0] if k not in
                          ("anatomy", "arm", "anchor_claim_status")}})
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("work", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--smoke-shape", action="store_true", help="One donor and two public pair fits on the fitting case")
    a = p.parse_args()
    cfg, own = read_json(SPEC), read_json(OWN)
    dataset = sealed(a.root / A3 / "dataset.json")["cases"]
    plan = sealed(a.root / V17 / "plan.json")
    fold = plan["splits"][cfg["fold"]]
    requested = cfg["template_anatomies"]
    if not set(requested) <= set(fold["fit"]):
        raise ValueError("Shape template sources must be fitting-only")
    shape_cases = set(cfg["development_priority"] + cfg["shape_controls"])
    if shape_cases & set(requested):
        raise ValueError("Shape templates touch the comparison cohort")
    if a.smoke_shape:
        a.smoke = True
        cfg["shape_pair_budget_per_anatomy"] = 2
        requested = ["s1379"]
        shape_cases = {"s0010"}
    cases = ["s0010"] if a.smoke else sorted(dataset)
    a.out.mkdir(exist_ok=True, parents=True)
    (a.out / "actor").mkdir(exist_ok=True)
    (a.out / "evaluation").mkdir(exist_ok=True)
    templates, template_pins = library(a.root, dataset, requested, cfg) if not a.smoke or a.smoke_shape else ([], {})
    outputs = defaultdict(list)
    start = time.monotonic()
    for case in cases:
        data = case_run(a.root, a.work, a.out, case, dataset, cfg, own, templates if case in shape_cases else [])
        outputs["baseline"].append(data[0])
        for key, values in zip(("visibility", "images", "facets", "fixed", "shape"), data[1:]):
            outputs[key].extend(values)
        print(case, data[0]["qualified_regions"], len(data[3]), len(data[5]), flush=True)
        # Write each stage after every case so timeout leaves a usable measured receipt.
        for key, values in outputs.items():
            table(a.out / f"{key}.csv", values)
    table(a.out / "downstream_summary.csv", pooled(outputs["fixed"]))
    table(a.out / "shape_matched.csv", match_report(outputs["shape"]))
    counts = {k: sum(r[k] for r in outputs["baseline"]) for k in
              ("fixed_lumbar", "fixed_full", "V34", "E0", "E0_S1", "O1", "O1_exact_relative",
               "O2_exact_relative", "perfect_level")}
    if not a.smoke:
        assert tuple(counts.values()) == (28138, 82788, 23272, 19679, 23220, 25317, 25401, 25515, 25877), counts
    summary = {r["arm"]: r for r in pooled(outputs["fixed"])}
    screens = {arm: {"passes_300_bin_development_screen": r["v34_net_lumbar"] >= cfg["investment_net_bins"] and
                    r["improved_anatomies"] >= cfg["investment_anatomies"],
                    "net_lumbar": r["v34_net_lumbar"], "improved": r["improved_anatomies"]}
               for arm, r in summary.items() if arm.startswith(("A-", "B-", "C-"))}
    receipt(a.out / "stage1_summary.json", {"baseline": counts, "screens": screens,
            "config": file_sha256(SPEC), "templates": len(templates), "template_inputs": template_pins,
            "split": fold, "shape_track": "Track D archived E0. Shape source anatomies are excluded.",
            "without_training_or_new_acquisition": True, "smoke_only": a.smoke, "seconds": time.monotonic() - start})
    print(counts, screens, flush=True)


if __name__ == "__main__":
    main()
