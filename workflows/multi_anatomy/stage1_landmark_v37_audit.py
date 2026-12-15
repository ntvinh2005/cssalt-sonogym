"""Fixed-domain grouping and anchor interventions on the exact V34 representation."""

import argparse
from itertools import combinations
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
from sklearn.metrics import average_precision_score, roc_auc_score

from run_stage1_confirmation import file_sha256, read_json
from .stage1_landmark_v6_data import check, sealed
from .stage1_landmark_v17_actor import fold_for
from .stage1_landmark_v17_data import measured, paths
from .stage1_landmark_v19_evaluate import write_csv
from .stage1_landmark_v29_evaluate import reference
from .stage1_landmark_v29_metrics import compare_fixed, fields
from .stage1_landmark_v30_graph import qualified_nodes
from .stage1_landmark_v30_oracles import eligible_landmark
from .stage1_landmark_v31_evaluate import fixed_index
from .stage1_landmark_v32_oracle import scores_against
from .stage1_landmark_v34_repair import read_map
from .stage1_landmark_v81_data import receipt
from .stage1_landmark_v92_evaluate import npz
from .stage1_landmark_v151 import load_stage
from .stage1_landmark_v160_graph import translations
from .stage1_model_c_v35_evaluate import load_benchmark

SPEC = Path("experiments/multi_anatomy/stage1_model_b_v37/protocol.json")


def component_slots(nodes, owners, spacing):
    """Infer the relative order and any missing slot from measured group centers."""
    groups = sorted(set(owners.values()))
    centers = {
        group: np.median([nodes[i]["s_common"] for i in owners if owners[i] == group])
        for group in groups
    }
    previous = None
    slot = 0
    slots = {}
    for group in sorted(groups, key=centers.get, reverse=True):
        if previous is not None:
            slot += max(1, int(np.rint((previous - centers[group]) / spacing)))
        slots[group] = slot
        previous = centers[group]
    return {i: slots[group] for i, group in owners.items()}


def apply_levels(incumbent, points, labels):
    level = incumbent.copy()
    for group, value in labels.items():
        level[points[group]] = value
    return level


def ownership_points(base, owner):
    """Represent qualified measured owners by the median of the observed family centers."""
    points = {}
    nodes = {}
    x = -base["xyz_mm"][:, 0]
    for level in range(1, 6):
        ids = np.flatnonzero((owner == level) & np.isin(base["part"], [0, 1, 2]))
        if not len(ids):
            continue
        points[level] = ids
        medians = [np.median(x[ids[base["part"][ids] == part]]) for part in np.unique(base["part"][ids])]
        nodes[level] = {"s_common": float(np.median(medians)), "reliability": 1.}
    return points, nodes


def decode(routes, nodes, prior, anchor, graph):
    """Apply the existing V16 anchor residual and abstention policy to each component."""
    numberer = SimpleNamespace(by_id=nodes, prior=prior["prior"], priors=prior,
                               cfg={"absolute_anchor_limit": graph["absolute_anchor_limit"]})
    result, options = {}, []
    for route in routes:
        if not route or max(route.values()) > 4:
            continue
        candidates, pick = translations(list(route.items()), numberer, [anchor], graph)
        options.append([c["labels"] for c in candidates if c["passed"]])
        result.update(next((c["labels"] for c in candidates if c["start"] == pick), {}))
    return result, options


def best_translation(incumbent, points, choices, evaluate):
    """Score separately after measured decoding. Each scored map is a whole translation."""
    level = incumbent.copy()
    for component in choices:
        if component:
            level = max((apply_levels(level, points, labels) for labels in component),
                        key=lambda candidate: evaluate(candidate)[0]["joint"])
    return level


def exact_relative(owners):
    """Evaluator supplies relative offsets only. Rebase the origin before decoding."""
    return {i: level - min(owners.values()) for i, level in owners.items()}


def e2_routes(card, eligible):
    name = "V163-H3" if card["h3_available"] else "V163-H2"
    arm = card["graph_arms"][name]
    components = arm["relative"][0] if arm["relative"] else []
    routes = []
    for component in components:
        slots = {int(i): int(value) for i, value in component if int(i) in eligible}
        if slots:
            origin = min(slots.values())
            routes.append({i: value - origin for i, value in slots.items()})
    return routes, name


def score_case(root, v17, archive, case, cfg):
    base, incumbent, baseline_card = load_benchmark(archive, case)
    source = baseline_card["source"]
    actor_path = Path(source["source"]) / "actor.json"
    check(actor_path, source["actor_hash"])
    card = sealed(actor_path)
    ref, ref_hash = reference(v17, case)
    np.testing.assert_array_equal(base["vertex"], ref["E0_vertex_index"])
    index = fixed_index(base["xyz_mm"], ref)
    np.testing.assert_array_equal(index, ref["E0_fixed_index"])
    for node in card["nodes"]:
        np.testing.assert_array_equal(base["membership"][node["vertices"]], node["id"])

    def evaluate(level):
        seen, _, _, correct, lumbar, joint = compare_fixed(index, fields(base["part"], level, base["side"]), ref)
        return {"fixed_lumbar": int(lumbar.sum()), "fixed_full": len(lumbar),
                "fixed_level": int((lumbar & correct[:, 1]).sum()),
                "part_side": int((lumbar & correct[:, 0] & correct[:, 2]).sum()),
                "joint": int((lumbar & joint).sum()), "full_joint": int(joint.sum())}, joint, seen, lumbar

    old = incumbent["levels"][0]
    base_metrics, base_joint, base_seen, lumbar = evaluate(base["levels"][0])
    old_metrics, old_joint, old_seen, _ = evaluate(old)
    path = archive.parent / "sonogym-v32" / "inventory" / baseline_card["fold"] / case
    official, official_card = read_map(path / "Official-original.npz")
    archived, archived_card = read_map(path / "E0-original.npz")
    comparators = {"V34": (old_joint, old_seen), "E0_S1": (base_joint, base_seen)}
    for name, pred in (("E0", archived), ("R2_G0", official)):
        other_index = fixed_index(pred["xyz_mm"], ref)
        seen, _, _, _, _, joint = compare_fixed(other_index, fields(pred["part"], pred["levels"][0], pred["side"]), ref)
        comparators[name] = joint, seen

    native = {k: ref[f"E0_reference_{k}"] for k in ("level", "part", "side")}
    owner, _ = qualified_nodes(card, native["part"], native["level"], native["side"], cfg["qualification"])
    nodes = {r["id"]: r for r in card["nodes"]}
    points = {i: np.asarray(n["vertices"], int) for i, n in nodes.items()}
    point_groups, point_nodes = ownership_points(base, native["level"])
    singletons = {i: i for i in point_groups}
    prior = load_stage(root, card["stage"])[4]["prior"]
    spacing = prior["prior"]["spacing"]
    anchor = card["numbering"]["anchor"]
    witness, witness_reason = eligible_landmark(base, card, native, owner, nodes, prior, cfg["witness"])
    e2, graph_name = e2_routes(card, owner)
    arms = [
        ("O1", [component_slots(nodes, owner, spacing)], owner, nodes, points),
        ("O2", [component_slots(point_nodes, singletons, spacing)], singletons, point_nodes, point_groups),
        ("O1_exact_relative", [exact_relative(owner)], owner, nodes, points),
        ("O2_exact_relative", [exact_relative(singletons)], singletons, point_nodes, point_groups),
        ("O4", e2, owner, nodes, points),
    ]
    output = [("O0", old, {}), ("V30_E0_S1", base["levels"][0], {})]
    for arm, routes, groups, observed, memberships in arms:
        labels, options = decode(routes, observed, prior, anchor, cfg["graph"])
        output.append((arm, apply_levels(old, memberships, labels), labels))
        if arm != "O4":
            output.append((arm + "_best_permitted", best_translation(old, memberships, options, evaluate), {}))
    anchored = owner if witness is not None else {}
    point_anchored = singletons if witness is not None and 5 in singletons else {}
    output.extend([("O3_cluster", apply_levels(old, points, anchored), anchored),
                   ("O3", apply_levels(old, point_groups, point_anchored), point_anchored)])
    maps = {}
    rows = []
    for arm, levels, claims in output:
        metrics, joint, seen, _ = evaluate(levels)
        changed = levels != old
        scored = {"anatomy": case, "cohort": baseline_card["cohort"], "fold": baseline_card["fold"],
                  "arm": arm, **metrics,
                  "joint_delta_vs_V34": metrics["joint"] - old_metrics["joint"],
                  "changed_vertices": int(changed.sum()), "absolute_claims": len(claims),
                  "absolute_measured_anchor_valid": bool(anchor["valid"]), "O3_witness": witness,
                  "O3_status": witness_reason, "O4_source": graph_name,
                  "qualified_clusters": len(owner), "total_clusters": len(nodes),
                  "qualified_owner_points": sum(map(len, point_groups.values()))}
        for tag, (correct, matched) in comparators.items():
            changes = scores_against(joint, seen, correct, matched, lumbar)
            for scope, values in changes.items():
                scored.update({f"{tag}_{scope}_{k}": value for k, value in values.items()})
        rows.append(scored)
        maps[arm] = levels
    receipt_row = {"reference": ref_hash, "V30": baseline_card["sha256"], "V34": cfg["repair_hashes"][case],
                   "E0": archived_card["sha256"], "official": official_card["sha256"], "actor": source["actor_hash"]}
    pairs = frozen_pairs(actor_path.parent, card, owner, case, "E0", "E0 archived native ownership")
    return rows, maps, receipt_row, base["vertex"], pairs


def frozen_pairs(path, actor, owner, case, representation, qualification):
    archive = path / "prediction.npz"
    check(archive, actor["sha256"])
    data = npz(archive)
    nodes = {i["id"]: i for i in actor["nodes"]}
    centers = {i: np.median(data["xyz_mm"][nodes[i]["vertices"]], axis=0) for i in owner}
    embedding = {i: np.median(data["embedding"][nodes[i]["vertices"]], axis=0) for i in owner}
    probabilities = actor["probabilities"]
    relation = probabilities["E2_only"] if "E2_only" in probabilities else probabilities["learned"]
    e2 = {tuple(sorted(link)): p[4] for link, p in zip(actor["edges"], relation, strict=True)}
    pairs = []
    for i, j in combinations(sorted(owner), 2):
        d = abs(owner[i] - owner[j])
        if d > 1:
            continue
        a, b = sorted((nodes[i]["part"], nodes[j]["part"]))
        if a == b:
            continue
        pairs.append({"anatomy": case, "representation": representation, "qualification": qualification,
                      "a": i, "b": j, "part_pair": f"{a}-{b}", "same": int(d == 0),
                      "distance_mm": float(np.linalg.norm(centers[i] - centers[j])),
                      "longitudinal_mm": abs(nodes[i]["s_common"] - nodes[j]["s_common"]),
                      "embedding_distance": float(np.linalg.norm(embedding[i] - embedding[j])),
                      "e2_same": e2.get((i, j))})
    return pairs


def pairing_summary(rows):
    """Report scores within the same pairs and macro-average within-anatomy AUC."""
    output = []
    for rep in sorted({r["representation"] for r in rows}):
        for view in ("all", "E2_support", "E2_unsupported"):
            data = [r for r in rows if r["representation"] == rep and (view == "all" or
                    (r["e2_same"] is not None) == (view == "E2_support"))]
            for key, sign in (("distance_mm", -1), ("longitudinal_mm", -1), ("embedding_distance", -1), ("e2_same", 1)):
                selected = [r for r in data if r[key] is not None]
                truth = [r["same"] for r in selected]
                if len(set(truth)) < 2:
                    continue
                scores = [sign * r[key] for r in selected]
                aucs = []
                for subject in sorted({r["anatomy"] for r in selected}):
                    entries = [r for r in selected if r["anatomy"] == subject]
                    same = [r["same"] for r in entries]
                    if len(set(same)) == 2:
                        aucs.append(roc_auc_score(same, [sign * r[key] for r in entries]))
                output.append({"representation": rep, "view": view, "score": key,
                               "pairs": len(truth), "same": sum(truth), "adjacent": len(truth) - sum(truth),
                               "anatomies_both_classes": len(aucs),
                               "macro_auc": float(np.mean(aucs)) if aucs else None,
                               "pooled_auc": roc_auc_score(truth, scores),
                               "pooled_ap": average_precision_score(truth, scores)})
    return output


def stability(xyz, owner, part, side, lane_bits, rng, case):
    rows = []
    for group in np.unique(owner[owner > 0]):
        mask = (owner == group) & np.isin(part, (0, 1, 2))
        ix = np.flatnonzero(mask)
        if len(ix) < 12:
            continue

        def centers(indices):
            values = [np.median(xyz[indices[part[indices] == p]], axis=0) for p in np.unique(part[indices])]
            return np.median(xyz[indices], axis=0), np.median(values, axis=0)

        full = centers(ix)
        variants = {"thinning": rng.choice(ix, len(ix) // 2, replace=False)}
        for p in np.unique(part[ix]):
            variants[f"leave_part_{p}"] = ix[part[ix] != p]
        supported = np.bitwise_or.reduce(lane_bits[ix])
        for lane in range(int(supported).bit_length()):
            bit = np.uint64(1 << lane)
            if supported & bit:
                variants[f"leave_lane_{lane}"] = ix[(lane_bits[ix] & ~bit) != 0]
        for s in (0, 1):
            variants[f"retain_side_{s}"] = ix[(side[ix] == s) | (part[ix] == 2)]
        for name, indices in variants.items():
            if len(indices) < 6:
                continue
            error = np.linalg.norm(np.asarray(centers(indices)) - full, axis=1)
            rows.append({"anatomy": case, "anonymous_event": int(group), "perturbation": name,
                         "points": len(indices), "robust_median_mm": float(error[0]), "family_balanced_mm": float(error[1])})
    return rows


def supervise(root, v17, fold, case, cfg, rng):
    from .stage1_landmark_v26 import targets

    cloud = paths(root, v17, fold, case, "D1")
    raw, fused, mapping = measured(cloud)
    data, card = targets(v17, fold, case, "D1", cloud)
    xyz = fused["xyz_mm"]
    owner, part, side = (data[k] for k in ("owner", "part", "side"))
    valid = np.isin(owner, range(1, 6))
    publish = np.isin(part, (0, 1, 2)) & valid
    strict = np.zeros(len(xyz), bool)
    families = {}
    bilateral = disconnected = 0
    for group in np.unique(owner[valid]):
        ids = np.flatnonzero((owner == group) & publish)
        fam = {p for p in range(3) if (part[ids] == p).sum() >= cfg["minimum_family_points"]}
        for p in fam:
            strict[ids[part[ids] == p]] = True
        families[group] = fam
        bilateral += bool({0, 1} <= set(side[ids]))
        if len(ids) >= 2:
            adjacency = cKDTree(xyz[ids]).sparse_distance_matrix(cKDTree(xyz[ids]), cfg["component_radius_mm"],
                                                                output_type="coo_matrix")
            _, labels = connected_components(adjacency, directed=False)
            disconnected += (np.bincount(labels) >= cfg["minimum_family_points"]).sum() >= 2
    positive = sum(len(list(combinations(f, 2))) for f in families.values())
    adjacent = [(g, g + 1) for g in families if g + 1 in families]
    negative = sum(len(families[a]) * len(families[b]) for a, b in adjacent)
    # Use all raw lane witnesses so a shared point survives a leave-lane-out perturbation.
    lane_by_vertex = np.zeros(len(xyz), dtype=np.uint64)
    good = (mapping >= 0) & (raw["lane"] >= 0) & (raw["lane"] < 63)
    np.bitwise_or.at(lane_by_vertex, mapping[good], np.uint64(1) << raw["lane"][good].astype(np.uint64))
    return {"anatomy": case, "points": len(xyz), "qualified_owner_points": int(valid.sum()),
            "qualified_part_owner_points": int(publish.sum()), "structure_supported_points": int(strict.sum()),
            "signed_lateral_points": int((publish & np.isin(side, (0, 1))).sum()),
            "physical_owners": len(families), "cross_family_owners": sum(len(f) >= 2 for f in families.values()),
            "bilateral_owners": bilateral, "disconnected_owners": disconnected,
            "adjacent_owner_pairs": len(adjacent), "cross_family_positive_combinations": positive,
            "adjacent_family_negative_combinations": negative, "target_sha256": card["sha256"],
            "cloud_sha256": card["cloud_receipt"]}, stability(xyz, np.where(valid, owner, 0), part, side, lane_by_vertex, rng, case)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("v34", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--preflight", action="store_true")
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    cfg = read_json(SPEC)
    v17 = a.root / cfg["v17"]
    plan = sealed(v17 / "plan.json")
    fold = cfg["pilot_fold"]
    split = plan["splits"][fold]
    fit_card = sealed(v17 / "fitting" / f"{fold}.json")["arms"]["E3"]
    assert not set(plan["model_a"][fold]["dependencies"]) & set(split["held"])
    repair = sealed(a.v34 / "repair" / "actor_seal.json")
    cfg["repair_hashes"] = {case: sealed(Path(path).with_suffix(".json"))["sha256"] for case, path in repair["maps"].items()}
    rng = np.random.default_rng(cfg["seed"])
    cases = list(split["fit"][:1]) if a.preflight else sorted(plan["cases"])
    training = split["fit"][:1] if a.preflight else split["fit"]
    supervised, centers = [], []
    for case in training:
        row, details = supervise(a.root, v17, fold, case, cfg, rng)
        supervised.append(row)
        centers.extend(details)
    write_csv(a.out / "ownership.csv", supervised)
    write_csv(a.out / "target_stability.csv", centers)
    rows, seals, pairs = [], {}, []
    (a.out / "maps").mkdir(exist_ok=True)
    for case in cases:
        metrics, maps, seals[case], vertex, case_pairs = score_case(a.root, v17, a.v34, case, cfg)
        rows.extend(metrics)
        pairs.extend(case_pairs)
        assert fold_for(plan, case) == metrics[0]["fold"]
        p = a.out / "maps" / f"{case}.npz"
        np.savez_compressed(p, vertex=vertex, **maps)
        seals[case]["oracle_maps"] = file_sha256(p)
    candidate_lineage = {case: plan["cases"][case]["baseline_fit"] for case in split["fit"] + split["inner"] + split["held"]}
    checkpoints = {}
    if not a.preflight:
        for role in ("inner", "held"):
            for case in split[role]:
                source = a.v34.parent / "sonogym-v31" / "actors" / role / fold / case / "B0-12.json"
                stamp = sealed(source)
                assert stamp["checkpoint"] == fit_card["checkpoint"]
                actor_path = Path(stamp["actor_source"]) / "actor.json"
                check(actor_path, stamp["actor_sha256"])
                actor = sealed(actor_path)
                from .stage1_landmark_v26 import targets

                cloud = Path(actor["reconstruction_dir"])
                check(cloud / "A_fused.npz", sealed(cloud / "actor.json")["files"]["A_fused.npz"])
                with np.load(actor_path.with_name("prediction.npz"), allow_pickle=False) as prediction:
                    np.testing.assert_array_equal(prediction["xyz_mm"], npz(cloud / "A_fused.npz")["xyz_mm"])
                    if role == "inner":
                        target, target_card = targets(v17, fold, case, "D1", cloud)
                        payload_hash = target_card["sha256"]
                    else:
                        fixed, payload_hash = reference(v17, case)
                        np.testing.assert_array_equal(fixed_index(prediction["xyz_mm"], fixed), fixed["E3_fixed_index"])
                        target = {k: fixed[f"E3_reference_{v}"] for k, v in (("part", "part"), ("owner", "level"), ("side", "side"))}
                        target["vertex_index"] = fixed["E3_vertex_index"]
                    np.testing.assert_array_equal(prediction["vertex_index"], target["vertex_index"])
                ownership, _ = qualified_nodes(actor, target["part"], target["owner"], target["side"], cfg["qualification"])
                pairs.extend(frozen_pairs(actor_path.parent, actor, ownership, case, f"E3_{role}", "E3 qualified native ownership"))
                checkpoints[case] = {"prediction_sha256": actor["sha256"], "actor_sha256": stamp["actor_sha256"], "target_sha256": payload_hash}
    write_csv(a.out / "pairs.csv", pairs)
    write_csv(a.out / "frozen_pair_summary.csv", pairing_summary(pairs))
    write_csv(a.out / "per_anatomy.csv", rows)
    groups = {arm: [r for r in rows if r["arm"] == arm] for arm in sorted({r["arm"] for r in rows})}
    summary = []
    for arm, results in groups.items():
        for tag in ["All", "D28", "calibration", "retrospective", "pilot-held"]:
            group = [r for r in results if (tag == "All" or r["cohort"] == tag or
                     tag == "pilot-held" and r["anatomy"] in split["held"])]
            if not group:
                continue
            acc = np.array([r["joint"] / r["fixed_lumbar"] for r in group])
            row = {"arm": arm, "scope": tag, "anatomies": len(group), "macro": float(acc.mean()),
                   "worst": float(acc.min()), "q25": float(np.quantile(acc, .25)),
                   "improved_cases": sum(r["joint_delta_vs_V34"] > 0 for r in group),
                   "above_90": int((acc > .90).sum()),
                   "anchor_cases": sum(r["absolute_claims"] > 0 for r in group)}
            for k in ["fixed_lumbar", "fixed_full", "fixed_level", "part_side", "joint", "full_joint",
                      "joint_delta_vs_V34", *[k for k in group[0] if k.startswith(("V34_", "E0_S1_", "E0_", "R2_G0_"))]]:
                row[k] = sum(r[k] for r in group)
            summary.append(row)
    write_csv(a.out / "summary.csv", summary)
    receipt(a.out / "lineage.json", {"protocol": file_sha256(SPEC), "seed": cfg["seed"], "fold": fold, "split": split,
            "model_a": plan["model_a"][fold], "E3": fit_card, "E3_pair_actors": checkpoints,
            "E0_model_a_per_case_fit": candidate_lineage,
            "E0_routes_touching_outer_held": sorted(case for case, ids in candidate_lineage.items() if set(ids) & set(split["held"])),
            "artifacts": seals, "preflight": a.preflight})
    if not a.preflight:
        actual = {(r["arm"], r["scope"]): r for r in summary}
        assert actual["O0", "All"]["joint"] == 23272 and actual["V30_E0_S1", "All"]["joint"] == 23220
        assert actual["O0", "All"]["part_side"] == 25877
        assert actual["O0", "All"]["fixed_lumbar"] == 28138 and actual["O0", "All"]["fixed_full"] == 82788
        screen = actual["O1_exact_relative", "All"]
        passed = screen["joint_delta_vs_V34"] >= cfg["screen_bins"] and screen["improved_cases"] >= cfg["screen_anatomies"]
        receipt(a.out / "gate.json", {"grouping_screen": passed, "measured_anchor_arm": screen,
                "pilot_o1_relative": actual["O1_exact_relative", "pilot-held"],
                "pilot_o2_relative": actual["O2_exact_relative", "pilot-held"],
                "minimum_net_bins": cfg["screen_bins"], "minimum_improved_anatomies": cfg["screen_anatomies"]})


if __name__ == "__main__":
    main()
