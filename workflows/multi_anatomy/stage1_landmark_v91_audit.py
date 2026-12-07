"""Audit qualified reference support and evaluate sealed instance centers."""

import argparse
from pathlib import Path

import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist, pdist

from run_stage1_confirmation import file_sha256, read_json
from .stage1_landmark_v5_evaluate import clusters
from .stage1_landmark_v6_data import check, sealed
from .stage1_landmark_v8_audit import PROTOCOL as V8_PROTOCOL
from .stage1_landmark_v8_evaluation import PARTS
from .stage1_landmark_v81_data import receipt
from .stage1_landmark_v9_data import baseline_clusters, load_scene
from .stage1_landmark_v9_evaluate import (
    CHALLENGES, COHORTS, challenge_pairs, groups_from_membership, score_challenges,
    score_prediction, summary,
)

D0_ARMS = ("C0", "C1", "M1", "XYZ")
D0_EXPECTED = {
    "fitting": {"M1": (135, 145), "XYZ": (129, 145)},
    "calibration": {"M1": (13, 16), "XYZ": (14, 16)},
    "historical_validation": {"M1": (34, 44), "XYZ": (34, 44)},
    "retrospective": {"M1": (38, 43), "XYZ": (39, 43)},
}
TARGET_RULE = {"minimum_vertices": 12, "maximum_shift_mm": 6., "maximum_shift_fraction": .25}


def center_stability(xyz, vertices, lanes, *, seed=91, repetitions=24):
    """Measure displacement of an observed-surface median after dropping support."""
    at = np.asarray(vertices)
    points = xyz[at]
    center = np.median(points, axis=0)
    rng = np.random.default_rng(seed)
    n = len(points)
    if n >= 6:
        random_halves = [rng.choice(n, (n + 1) // 2, replace=False) for _ in range(repetitions)]
        six_point_samples = [rng.choice(n, 6, replace=False) for _ in range(repetitions)]
        # Drop opposite ends of each measured axis in turn.
        k = n // 4
        axis_tail = [order[sl] for order in np.argsort(points, axis=0, kind="stable").T
                     for sl in (slice(k, None), slice(None, -k))]
    else:
        random_halves, axis_tail, six_point_samples = [], [], []
    vertex_lane = lanes[at]
    lane_drops = [keep for lane in np.unique(vertex_lane)
                  if len(keep := np.flatnonzero(vertex_lane != lane)) >= 3]
    pieces = sorted(clusters(xyz, at, 4., 1), key=len, reverse=True)

    def displacement(samples):
        if not samples:
            return None
        shifts = [np.linalg.norm(np.median(points[idx], axis=0) - center) for idx in samples]
        return float(np.percentile(shifts, 90))

    shifts = {
        "halfsample_p90_mm": displacement(random_halves),
        "lane_drop_p90_mm": displacement(lane_drops),
        "axis_tail_p90_mm": displacement(axis_tail),
    }
    return {
        "center": center, "observed": n, **shifts,
        "max_perturbation_p90_mm": max((v for v in shifts.values() if v is not None), default=None),
        "six_point_p90_mm": displacement(six_point_samples),
        "observed_lanes": len(np.unique(vertex_lane)), "tested_lane_removals": len(lane_drops),
        "reference_components": [len(p) for p in pieces],
        "largest_component_shift_mm": float(np.linalg.norm(np.median(xyz[pieces[0]], axis=0) - center)),
        "within_instance_p90_mm": float(np.percentile(np.linalg.norm(points - center, axis=1), 90)),
        "measured_extent_mm": np.ptp(points, axis=0),
    }


def center_targets(xyz, references, lanes, rule=TARGET_RULE):
    """Audit training-target stability using qualified references only."""
    rows = [center_stability(xyz, r["vertices"], lanes) for r in references]
    for i, (ref, row) in enumerate(zip(references, rows)):
        competitors = [j for j, r in enumerate(references)
                       if i != j and r["eligible"] and ref["part"] == r["part"]]
        axes = None
        if competitors:
            separation = np.abs(np.array([rows[j]["center"] for j in competitors]) - row["center"])
            closest = int(np.linalg.norm(separation, axis=1).argmin())
            axes = separation[closest]
        distance = float(np.linalg.norm(axes)) if axes is not None else None
        shift = row["max_perturbation_p90_mm"]
        limit = min(rule["maximum_shift_mm"], rule["maximum_shift_fraction"] * distance) if distance is not None else None
        passed = (row["observed"] >= rule["minimum_vertices"] and shift is not None and limit is not None
                  and row["lane_drop_p90_mm"] is not None and shift <= limit)
        row.update(identity=ref["identity"], part=ref["part"], evaluation_eligible=ref["eligible"],
                   nearest_center_mm=distance, nearest_center_axes_mm=axes, stability_limit_mm=limit,
                   eligible_for_offsets=bool(passed))
    return rows


def fragmentation_details(xyz, embedding, membership, semantic, probability, refs, scored, link_distance):
    """Inspect strict misses and fragmented references under the frozen linkage cap."""
    pred = {cluster["cluster"]: cluster for cluster in scored["clusters"]}
    rows = []
    for ref, metric in zip(refs, scored["references"]):
        if not ref["eligible"]:
            continue
        at = ref["vertices"]
        mask = (semantic[at] == ref["part"]) & (probability[at].max(axis=1) >= .6)
        supported = at[mask]
        physical = xyz[at]
        coords = embedding[supported]
        coverage = metric["best_cluster_points"] / len(at)
        outcome = metric["strict_outcome"]
        fragments = metric["fragments"]
        fragment_ids = [pred[f["cluster"]]["instance_id"] for f in fragments]
        fragment_points = [at[membership[at] == i] for i in fragment_ids]
        centers = np.array([np.median(xyz[i], axis=0) for i in fragment_points])
        strong_support = sum(len(i) for i in fragment_points)
        joint = np.concatenate(fragment_points) if fragment_points else np.empty(0, np.int64)
        within_cut = np.sum(cdist(coords, coords) <= link_distance + 1e-6, axis=1)
        degree_bound = int(within_cut.max()) if len(within_cut) else 0
        spread = float(pdist(coords).max(initial=0.))
        joint_spread = float(pdist(embedding[joint]).max(initial=0.))
        assigned = np.flatnonzero(np.isin(membership, fragment_ids))
        assigned_spread = float(pdist(embedding[assigned]).max(initial=0.))
        competing = set().union(*(pred[f["cluster"]]["identities"] for f in fragments)) - {ref["identity"]}
        rows.append({
            "identity": ref["identity"], "part": PARTS[ref["part"]], "strict_outcome": outcome,
            "fragmented": len(fragments) > 1, "reference": len(at), "frozen_foreground_points": len(supported),
            "largest_cluster_coverage": coverage, "fragmented_points": strong_support,
            "fragment_count": len(fragments), "competing_reference_identities": len(competing),
            "fragment_reference_centers_xyz_mm": centers,
            "fragment_center_distances_mm": pdist(centers) if len(centers) > 1 else [],
            "physical_axes_extent_mm": np.ptp(physical, axis=0),
            "physical_diameter_mm": float(pdist(physical).max(initial=0.)),
            "embedding_diameter_all": float(pdist(embedding[at]).max(initial=0.)),
            "embedding_diameter_supported": spread, "fragment_union_embedding_diameter": joint_spread,
            "fragment_union_exceeds_cut": len(fragments) > 1 and joint_spread > link_distance + 1e-6,
            "actor_fragment_union_embedding_diameter": assigned_spread,
            "actor_fragment_union_exceeds_cut": len(fragments) > 1 and assigned_spread > link_distance + 1e-6,
            "complete_link_distance": link_distance,
            "bounded_support_upper": degree_bound,
            "cap_precludes_50_even_if_semantics_sufficient": len(supported) >= .5 * len(at) and degree_bound < .5 * len(at),
            "cap_precludes_75_even_if_semantics_sufficient": len(supported) >= .75 * len(at) and degree_bound < .75 * len(at),
        })
    return rows


def held_reference_queries(representation, semantic, probability, refs):
    """Keep query reference points out of fitted prototype centers."""
    output = {}
    for part, name in enumerate(PARTS):
        items = [r for r in refs if r["eligible"] and r["part"] == part]
        if not items:
            output[name] = {"points": 0, "semantic_rejected": 0, "oracle_correct": 0,
                            "oracle_wrong_with_correct_semantic": 0}
            continue
        prototypes = np.array([np.median(representation[r["vertices"][::2]], axis=0) for r in items])
        queries = [r["vertices"][1::2] for r in items]
        at = np.concatenate(queries)
        target = np.repeat(np.arange(len(items)), [len(q) for q in queries])
        correct = cdist(representation[at], prototypes).argmin(axis=1) == target
        valid = (semantic[at] == part) & (probability[at].max(axis=1) >= .6)
        output[name] = {"points": len(at), "semantic_rejected": int((~valid).sum()),
                        "oracle_correct": int(correct.sum()), "oracle_wrong_with_correct_semantic": int((~correct & valid).sum())}
    return output


def isolated_linkage(embedding, semantic, probability, refs, distance):
    """Apply the frozen tree cut to each eligible reference's own qualified support."""
    output = []
    for ref in refs:
        if not ref["eligible"]:
            continue
        at = ref["vertices"]
        semantic_mask = (semantic[at] == ref["part"]) & (probability[at].max(axis=1) >= .6)
        points = embedding[at[semantic_mask]]
        if len(points) >= 2:
            labels = fcluster(linkage(points, method="complete"), distance, criterion="distance")
            cluster_sizes = np.sort(np.bincount(labels)[1:])[::-1]
        else:
            cluster_sizes = np.array([1] if len(points) else [])
        biggest = int(cluster_sizes.max(initial=0))
        output.append({"identity": ref["identity"], "part": PARTS[ref["part"]], "reference": len(at),
                       "semantic_supported": len(points), "component_sizes": cluster_sizes,
                       "largest_isolated_cluster_points": biggest,
                       "coverage": biggest / len(at) if biggest >= 6 else 0.})
    return output


def center_diagnostics(xyz, semantic, membership, centers_xyz_mm, center_part, center_instance_id, refs,
                       probability=None):
    """Match accepted centers by measured position and attribute held-point errors."""
    xyz, semantic, membership = map(np.asarray, (xyz, semantic, membership))
    centers_xyz_mm, center_part, center_instance_id = map(np.asarray,
                                                          (centers_xyz_mm, center_part, center_instance_id))
    accepted = center_instance_id >= 0
    if (centers_xyz_mm.shape != (len(center_part), 3) or center_instance_id.shape != center_part.shape
            or not np.isfinite(centers_xyz_mm).all() or np.any(~np.isin(center_part, (0, 1, 2)))
            or np.any(center_instance_id < -1) or len(np.unique(center_instance_id[accepted])) != accepted.sum()
            or set(center_instance_id[accepted]) != set(membership[membership >= 0])):
        raise ValueError("One finite accepted XYZ center is required per predicted instance")
    if any(np.any(semantic[membership == i] != p) for i, p in zip(center_instance_id[accepted], center_part[accepted])):
        raise ValueError("Accepted center part differs from measured predicted cluster")
    output = {}
    for part, name in enumerate(PARTS):
        items = [r for r in refs if r["eligible"] and r["part"] == part]
        pred = np.flatnonzero(accepted & (center_part == part))
        hypotheses = int(np.sum(center_part == part))
        ids = center_instance_id[pred]
        # A reference center for matching never includes the alternating held query.
        centers = np.array([np.median(xyz[r["vertices"][::2]], axis=0) for r in items]).reshape(-1, 3)
        separations = cdist(centers, centers)
        np.fill_diagonal(separations, np.inf)
        limits = np.clip(.45 * separations.min(axis=1, initial=np.inf), 4., 12.)
        distance = cdist(centers, centers_xyz_mm[pred])
        valid = distance <= limits[:, None]
        # Maximize admissible pairs before minimizing measured distance.
        rows, cols = linear_sum_assignment(np.where(valid, distance / 12. - len(items) - 1., 0.))
        match = {int(r): int(c) for r, c in zip(rows, cols) if valid[r, c]}
        assigned = set(match.values())
        duplicate = sum(j not in assigned and valid[:, j].any() for j in range(len(pred)))
        losses = dict.fromkeys(("query_points", "semantic_rejected", "missing_center",
                                "conditional_correct", "conditional_unassigned", "conditional_wrong_cluster"), 0)
        details = []
        for i, r in enumerate(items):
            query = r["vertices"][1::2]
            supported = semantic[query] == part
            if probability is not None:
                supported &= probability[query].max(axis=1) >= .6
            query_valid = query[supported]
            losses["query_points"] += len(query)
            losses["semantic_rejected"] += int((~supported).sum())
            j = match.get(i)
            discovered = j is not None
            if not discovered:
                losses["missing_center"] += len(query_valid)
            else:
                selected = membership[query_valid]
                losses["conditional_correct"] += int(np.sum(selected == ids[j]))
                losses["conditional_unassigned"] += int(np.sum(selected < 0))
                losses["conditional_wrong_cluster"] += int(np.sum((selected >= 0) & (selected != ids[j])))
            details.append({"identity": r["identity"], "matched": discovered,
                            "reference_center_xyz_mm": centers[i], "distance_limit_mm": limits[i],
                            "matched_instance_id": int(ids[j]) if discovered else None,
                            "center_error_mm": float(distance[i, j]) if discovered else None,
                            "query_points": len(query), "semantic_supported_queries": len(query_valid)})
        output[name] = {
            "reference_centers": len(items), "candidate_centers": hypotheses, "predicted_centers": len(pred),
            "rejected_centers": hypotheses - len(pred), "reference_matched_centers": len(match),
            "missing_centers": len(items) - len(match), "duplicate_centers": duplicate,
            "undetermined_centers": len(pred) - len(match) - duplicate,
            "center_error_mm": [detail["center_error_mm"] for detail in details if detail["matched"]],
            **losses, "references": details,
        }
    return output


def resource_records(v9, release):
    previous_freeze = sealed(v9 / "freeze.json")
    previous_seal = sealed(v9 / "selection.json")
    check(v9 / "selection.json", previous_freeze["selection_sha256"])
    check(release / "dataset.json", previous_freeze["dataset_sha256"])
    checkpoint = previous_seal["arms"]["M1"]
    check(Path(checkpoint["path"]), checkpoint["sha256"])
    return previous_freeze, previous_seal


def predict_record(path, digest, scene):
    check(path, digest)
    with np.load(path, allow_pickle=False) as z:
        record = {key: z[key] for key in z.files}
    for a, b in (("xyz_mm", "xyz"), ("vertex_index", "vertex_index"),
                 ("probability", "probability"), ("semantic", "semantic")):
        np.testing.assert_array_equal(record[a], scene[b])
    return record


def cap_counterfactual(release, v9, out):
    previous, settings = resource_records(v9, release)
    sessions = {}
    for sid in sorted(COHORTS["fitting"] | COHORTS["calibration"]):
        scene = load_scene(release, sid, targets=True)
        case = {}
        for arm in ("M1", "XYZ"):
            prediction = predict_record(v9 / "predictions" / arm / f"{sid}.npz",
                                        previous["predictions"][arm][sid], scene)
            case[arm] = isolated_linkage(prediction["embedding"], scene["semantic"], scene["probability"],
                                        scene["references"], settings["arms"][arm]["distance"])
        sessions[sid] = case
    receipt(out / "linkage_counterfactual.json", {"sessions": sessions,
            "dataset_sha256": file_sha256(release / "dataset.json"),
            "v9_freeze_sha256": file_sha256(v9 / "freeze.json"),
            "reference_assisted_is_actor_performance": False})


def bilateral_endpoints(xyz, refs):
    """Find closest qualified endpoints of same-level left and right references."""
    references = {}
    for ref in refs:
        if ref["eligible"] and ref["part"] in (0, 1) and ref["side"] in (0, 1):
            level = ref["identity"].split("_", 1)[0]
            references.setdefault((level, ref["part"]), {})[ref["side"]] = ref
    pairs = []
    for (level, part), sides in sorted(references.items()):
        if len(sides) != 2:
            continue
        left, right = (sides[i]["vertices"] for i in (0, 1))
        distance, nearest = cKDTree(xyz[right]).query(xyz[left])
        a = int(distance.argmin())
        pairs.append({"part": PARTS[part], "level": level, "vertices": [int(left[a]), int(right[nearest[a]])],
                      "distance_mm": float(distance[a])})
    return pairs


def bilateral_coverage(membership, pairs):
    result = {}
    for part in PARTS[:2]:
        selected = [row for row in pairs if row["part"] == part]
        labels = np.asarray([membership[row["vertices"]] for row in selected]).reshape(-1, 2)
        assigned = np.all(labels >= 0, axis=1)
        same = assigned & (labels[:, 0] == labels[:, 1])
        result[part] = {"pairs": len(selected), "both_assigned": int(assigned.sum()),
                        "separated": int((assigned & ~same).sum()), "merged": int(same.sum()),
                        "undetermined": int((~assigned).sum())}
    return result


def bilateral_evaluation(release, v9, out, arms, freeze):
    if freeze is None:
        raise ValueError("Bilateral evaluation requires the sealed V9.1 prediction manifest")
    reviewed = sealed(out / "evaluation.json")
    check(freeze, reviewed["actor_freeze_sha256"])
    previous, _ = resource_records(v9, release)
    final = sealed(freeze)
    if not arms or set(arms) != set(final["predictions"]):
        raise ValueError("Use all frozen V9.1 arms for bilateral evaluation")
    sessions = {}
    for sid in sorted(reviewed["sessions"]):
        scene = load_scene(release, sid, targets=True)
        pairs = bilateral_endpoints(scene["xyz"], scene["references"])
        scores = {}
        for arm in (*D0_ARMS, *arms):
            if arm in ("C0", "C1"):
                membership, _ = baseline_clusters(release, sid, arm, return_arrays=True)
            else:
                root, manifest = (v9, previous) if arm in D0_ARMS else (out, final)
                p = root / "predictions" / arm / f"{sid}.npz"
                membership = predict_record(p, manifest["predictions"][arm][sid], scene)["membership"]
            scores[arm] = bilateral_coverage(membership, pairs)
        sessions[sid] = {"pairs": pairs, "scores": scores}
    totals = {}
    for cohort, cases in COHORTS.items():
        totals[cohort] = {}
        for arm in (*D0_ARMS, *arms):
            totals[cohort][arm] = {}
            for part in PARTS[:2]:
                rows = [sessions[s]["scores"][arm][part] for s in sorted(cases)]
                totals[cohort][arm][part] = {k: sum(r[k] for r in rows) for k in rows[0]}
    receipt(out / "bilateral_evaluation.json", {"sessions": sessions, "cohorts": totals,
            "actor_freeze_sha256": file_sha256(freeze), "evaluation_sha256": file_sha256(out / "evaluation.json")})


def diagnostic_summary(sessions):
    combined = {}
    for cohort, members in COHORTS.items():
        cases = [s for s in sorted(members) if s in sessions]
        if not cases:
            continue
        table = combined[cohort] = {}
        for arm in sessions[cases[0]]["center_metrics"]:
            table[arm] = {}
            for p in PARTS:
                items = [sessions[s]["center_metrics"][arm][p] for s in cases]
                result = {k: sum(x[k] for x in items) for k in items[0] if k not in ("references", "center_error_mm")}
                error = [e for x in items for e in x["center_error_mm"]]
                result["center_error_median_mm"] = float(np.median(error)) if error else None
                result["center_error_p90_mm"] = float(np.percentile(error, 90)) if error else None
                result["conditional_query_points"] = sum(result[key] for key in
                    ("conditional_correct", "conditional_unassigned", "conditional_wrong_cluster"))
                table[arm][p] = result
    return combined


def run(release, v9, out, phase, arms, freeze):
    config = read_json(V8_PROTOCOL)
    previous, baseline_selection = resource_records(v9, release)
    case_ids = COHORTS["fitting"] | COHORTS["calibration"]
    if phase == "final":
        if freeze is None:
            raise ValueError("Held evaluation requires the sealed prediction manifest")
        final = sealed(freeze)
        check(release / "dataset.json", final["dataset_sha256"])
        check(out / "selection.json", final["selection_sha256"])
        check(v9 / "freeze.json", final["v9_freeze_sha256"])
        selection = sealed(out / "selection.json")
        if (not arms or len(arms) != len(set(arms)) or set(arms) & set(D0_ARMS)
                or set(arms) != set(final["predictions"]) or set(arms) != set(selection["arms"])
                or selection["selected"] not in arms or selection["selected"] != final["selected"]
                or selection["dataset_sha256"] != final["dataset_sha256"]
                or selection["v9_freeze_sha256"] != final["v9_freeze_sha256"]
                or not selection["development_only"]):
            raise ValueError("Use the complete frozen set of V9.1 actor arms")
        case_ids = set().union(*COHORTS.values())
        for arm in arms:
            for sid in case_ids:
                check(out / "predictions" / arm / f"{sid}.npz", final["predictions"][arm][sid])
    else:
        if arms or freeze:
            raise ValueError("Development Phase A uses only frozen V9 inputs")
        final, selection = None, None
    sessions = {}
    stability_rows = {}
    for sid in sorted(case_ids):
        scene = load_scene(release, sid, targets=True)
        xyz, refs, semantic, probability = (scene[key] for key in ("xyz", "references", "semantic", "probability"))
        pairs = challenge_pairs(xyz, refs)
        result = {"role": scene["role"], "anatomy": scene["anatomy"], "reference_unknown": scene["unknown"],
                  "scores": {}, "center_metrics": {}, "offline_reference_assisted": {}, "fragmentation_audit": {}}
        for arm in (*D0_ARMS, *arms):
            side = None
            if arm in ("C0", "C1"):
                membership, side = baseline_clusters(release, sid, arm, return_arrays=True)
                prediction = None
            else:
                source, manifest = (v9, previous) if arm in D0_ARMS else (out, final)
                prediction = predict_record(source / "predictions" / arm / f"{sid}.npz",
                                            manifest["predictions"][arm][sid], scene)
                membership = prediction["membership"]
            score = score_prediction(membership, semantic, scene["truth"], refs, config, side=side)
            score["challenges"] = score_challenges(membership, pairs)
            result["scores"][arm] = score
            if arm in D0_ARMS:
                groups = groups_from_membership(membership, semantic, side)
                centers = np.array([np.median(xyz[g["vertices"]], axis=0) for g in groups]).reshape(-1, 3)
                parts = np.array([g["part"] for g in groups])
                ids = np.array([g["instance_id"] for g in groups])
            else:
                centers = prediction["centers_xyz_mm"]
                parts = prediction["center_part"]
                ids = prediction["center_instance_id"]
                np.testing.assert_array_equal(prediction["center_accepted"], ids >= 0)
            result["center_metrics"][arm] = center_diagnostics(xyz, semantic, membership, centers, parts, ids,
                                                               refs, probability)
            if prediction is not None:
                coordinates = prediction.get("votes_xyz_mm", prediction.get("embedding", xyz))
                result["offline_reference_assisted"][arm] = held_reference_queries(coordinates, semantic, probability, refs)
            if phase == "development" and arm in ("M1", "XYZ"):
                result["fragmentation_audit"][arm] = fragmentation_details(
                    xyz, coordinates, membership, semantic, probability, refs, score,
                    baseline_selection["arms"][arm]["distance"])
        sessions[sid] = result
        if phase == "development":
            stability_rows[sid] = center_targets(xyz, refs, scene["lane"])
    cohorts = summary(sessions, (*D0_ARMS, *arms))
    for cohort, table in cohorts.items():
        for arm in ("M1", "XYZ"):
            matched = (sum(q["matched_50"] for q in table[arm].values()),
                       sum(q["reference"] for q in table[arm].values()))
            if matched != D0_EXPECTED[cohort][arm]:
                raise ValueError(f"Frozen {arm} {cohort} baseline changed: {matched}")
        print(cohort, {arm: {p: (v["matched_50"], v["reference"]) for p, v in stats.items()}
                       for arm, stats in table.items()}, flush=True)
    filename = "phase_a.json" if phase == "development" else "evaluation.json"
    receipt(out / filename, {
        "phase": phase, "selected": selection.get("selected") if selection else None,
        "dataset_sha256": file_sha256(release / "dataset.json"), "v9_freeze_sha256": file_sha256(v9 / "freeze.json"),
        "actor_freeze_sha256": file_sha256(freeze) if freeze else None,
        "cohorts": cohorts, "sessions": sessions, "center_diagnostics": diagnostic_summary(sessions),
        "center_target_rule": TARGET_RULE, "stability": stability_rows, "challenge_definitions": CHALLENGES,
        "reference_assisted_is_actor_performance": False,
        "center_metric_baseline": "D0 uses medians of reconstructed actor clusters as retrospective center proxies",
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("release", type=Path)
    parser.add_argument("v9", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--phase", choices=("development", "cap-counterfactual", "final", "bilateral"), required=True)
    parser.add_argument("--arms", nargs="*", default=[])
    parser.add_argument("--freeze", type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.phase == "cap-counterfactual":
        if args.arms or args.freeze:
            parser.error("The isolated-reference diagnostic uses frozen V9 predictions only")
        cap_counterfactual(args.release, args.v9, args.out)
    elif args.phase == "bilateral":
        bilateral_evaluation(args.release, args.v9, args.out, args.arms, args.freeze)
    else:
        run(args.release, args.v9, args.out, args.phase, args.arms, args.freeze)
