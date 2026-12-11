"""Audit shape and reference-derived descriptors on unchanged measured memberships."""

from collections import Counter
from itertools import combinations
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.optimize import linear_sum_assignment

from .stage1_landmark_v6_data import check, sealed
from .stage1_landmark_v81_data import emit, receipt
from .stage1_landmark_v92_evaluate import npz
from .stage1_landmark_v11_run import decoded
from .stage1_landmark_v13_evaluate import maps as point_maps
from .stage1_landmark_v13_rules import positions
from .stage1_landmark_v131_run import cluster_score
from .stage1_landmark_v134a_evaluate import perfect_mask, score
from .stage1_landmark_v134b_priors import qualified_owners
from .stage1_landmark_v134b_rules import Numbering
from .stage1_landmark_v135a_rank import raw_order
from .stage1_landmark_v138_graph import items
from .stage1_landmark_v138_run import config, measured
from .stage1_landmark_v141 import ARM, make_variant
from .stage1_landmark_v142 import frozen_pool
from .stage1_landmark_v151 import load_actor, score_case
from .stage1_landmark_v153 import inputs
from .stage1_landmark_v153_evaluate import count, point_counts
from .stage1_landmark_v160 import V155, c1_region, context
from .stage1_landmark_v161 import REVIEW, V144, V150, V160
from .stage1_landmark_v161_graph import oracle_maps, oracle_metrics, stats, topology
from .stage1_landmark_v161_surface import bin_keys, occupied, spatial_loss, surfaces

DESCRIPTORS = ("D0", "D1", "D2", "D3", "D4")


def descriptors(row, support, plan):
    if len(support) < plan["minimum_geometry_points"]:
        return row
    q = np.quantile(support, [.05, .25, .5, .75, .95], axis=0)
    return {**row, "median": q[2], "quantiles": q, "extent": np.ptp(support, axis=0)}


def axis(points, plan):
    if len(points) < plan["minimum_orientation_points"]:
        return None
    values, vectors = np.linalg.eigh(np.cov(points.T))
    if values[-1] <= 0 or values[-1] < plan["minimum_orientation_ratio"]*values[-2]:
        return None
    return vectors[:, -1]


def shape(points, reference, plan):
    q = np.quantile(points, [.05, .5, .95], axis=0)
    r = np.quantile(reference, [.05, .5, .95], axis=0)
    ratio = [(b-a)/(d-c) if d>c else None for a,b,c,d in zip(q[0], q[2], r[0], r[2], strict=True)]
    x, y = (bin_keys(p, plan["bin_mm"]) for p in (points, reference))
    u, v = (axis(occupied(p, plan["bin_mm"]), plan) for p in (points, reference))
    angle = None if u is None or v is None else float(np.degrees(np.arccos(np.clip(abs(u@v), 0., 1.))))
    delta = q[1]-r[1]
    uniform_delta = np.median(occupied(points, plan["bin_mm"]), axis=0)-np.median(occupied(reference, plan["bin_mm"]), axis=0)
    return {"center": q[1], "reference_center": r[1], "displacement": delta,
            "position_error_mm": float(np.linalg.norm(delta)), "equal_bin_displacement": uniform_delta,
            "extent_ratio": ratio, "extent": q[[0, 2]], "reference_extent": r[[0, 2]],
            "spatial_coverage": len(x & y)/len(y), "occupancy_iou": len(x & y)/len(x | y),
            "orientation_error_deg": angle}


def association(cluster, refs, minimum):
    matches = sorted(cluster["identities"].items(), key=lambda el: (-el[1], el[0]))
    if not matches or matches[0][1] < minimum:
        return None
    name, support = matches[0]
    # Keep fragments of a clear identity, but omit weak majorities and part errors.
    if (refs[name]["part"] != cluster["part"] or support < .85*cluster["qualified"]
            or (len(matches) > 1 and matches[1][1] == support)):
        return None
    return name


def unqualified(in_node, ref, target, part):
    q = in_node & target
    if q.sum() < 3:
        if np.sum(in_node & (ref["sacrum"] | (ref["lumbar"] & ~target))) > .5*in_node.sum():
            return "non_target_reference"
        return "insufficient_target_support" if q.any() else "reference_unavailable"
    values = np.bincount(ref["owner"][q], minlength=6)
    if values.max() < .85*q.sum():
        return "mixed_levels"
    if np.sum(ref["part"][q] == part) < .85*q.sum():
        return "part_disagreement"
    raise ValueError("An unqualified cluster passed the reproduced V16.0 ownership rules")


def replay_numbering(n, alternatives, setup):
    raw = n.verification_pool()
    ranked = raw_order(raw, setup["head"])
    alignments = n.alignment("local")+n.alignment("longitudinal")
    frac, policy = setup["policy"]
    # The V14.1 variant requires the original single-anchor control for its margin comparison.
    from .stage1_landmark_v134a_rules import propagate
    base = {"numbering": n.apply(ranked, alignments, frac*setup["margin_unit"], policy),
            "selected_raw": ranked[0]["labels"] if ranked else {}, "raw": [h["labels"] for h in ranked],
            "propagated": [propagate(h, n.by_id, n.prior, n.cfg, n.extent, True) for h in ranked]}
    amended = make_variant(n, raw, ranked, base, alignments, alternatives, setup) if alternatives else base
    pool, _ = frozen_pool({"arms": {"A1": amended}, "alternatives": alternatives}, raw, setup, n)
    return pool, amended["numbering"]


def correct_deltas(levels, old, ref, mask):
    good = mask.target & (levels == ref["owner"])
    old_good = mask.target & (old == ref["owner"])
    return {"gain": int((good & ~old_good).sum()), "damage": int((old_good & ~good).sum()),
            "preserved": int((good & old_good).sum())}


def score_propagation(n, pool, output, actor, ref, mask, ref_edge, structure, old, counts):
    levels = point_maps(actor, output)[0]
    measure = score(actor, output, ref, structure, ref_edge, mask)
    return {"result": measure, **correct_deltas(levels, old, ref, mask),
            "raw_ceiling": max((count(h["labels"], counts) for h in pool), default=0),
            "completed_ceiling": max((count(h["completed"], counts) for h in pool), default=0),
            "candidates": len(pool), "tracks": {str(i): q["track"] for i, q in n.by_id.items()},
            "relative": {r["id"]: r["relative"] for r in output["clusters"]}}, levels


def comparison(before, after, xyz):
    a, b = np.unique(before[before >= 0]), np.unique(after[after >= 0])
    x = np.array([np.sum(before == i) for i in a])
    y = np.array([np.sum(after == i) for i in b])
    overlap = np.zeros((len(a), len(b)), int)
    valid = (before >= 0) & (after >= 0)
    np.add.at(overlap, (np.searchsorted(a, before[valid]), np.searchsorted(b, after[valid])), 1)
    inner = overlap / np.maximum(1, x[:, None]+y[None, :]-overlap)
    aa, bb = linear_sum_assignment(inner, maximize=True)
    matches = [{"source": int(a[i]), "target": int(b[j]), "iou": float(inner[i, j]),
                "center_error_mm": float(np.linalg.norm(
                    np.median(xyz[before == a[i]], axis=0)-np.median(xyz[after == b[j]], axis=0)))}
               for i, j in zip(aa, bb, strict=True) if overlap[i, j]]
    fragments = (overlap >= 3) & (overlap >= .15*x[:, None])
    merges = (overlap >= 3) & (overlap >= .15*y[None, :])
    return {"matched": matches, "split": int((fragments.sum(axis=1) >= 2).sum()),
            "merge": int((merges.sum(axis=0) >= 2).sum())}


def scale_audit(scene, split, actor, ref, sign, n, plan, graph_plan):
    original = split["decoder_factor"]
    result = {}
    for factor in (.8, 1., 1.2):
        if factor == original:
            prediction = decoded(scene, {**split, "decoder_factor": factor}, actor["probability"], actor["embedding"])
            np.testing.assert_array_equal(actor["membership"], prediction["membership"])
        else:
            prediction = decoded(scene, {**split, "decoder_factor": factor}, actor["probability"], actor["embedding"])
        membership = prediction["membership"]
        records = cluster_score(prediction, ref)
        rel = comparison(actor["membership"], membership, actor["xyz_mm"])
        xyz = positions(actor["xyz_mm"], sign)
        by_id = {}
        for i in np.unique(membership[membership >= 0]):
            at = membership == i
            med = np.median(xyz[at], axis=0)
            part = int(prediction["semantic"][at][0])
            by_id[int(i)] = {"id": int(i), "part": part, "track": None,
                             "s_common": float(med[0]-n.prior["offset"][part]), "point_count": int(at.sum())}
        graph = topology(by_id, n.prior["spacing"], plan, graph_plan, "E0")
        owner = qualified_owners(prediction, by_id.values(), ref)
        oracle = perfect_mask(prediction, ref)
        hist = point_counts(prediction, ref, oracle)
        _, conn = stats(by_id, graph, owner, {i: int(hist[i][v]) for i, v in owner.items()},
                        {i: r["point_count"] for i, r in by_id.items()})
        result[str(factor)] = {**rel, "retained_factor": original, "strict": sum(records["groups"][p]["matched_50"]
                for p in ("TP", "SAP", "SP")), "perfect": int(oracle.mask.sum()), "connectivity": conn,
                "median_matched_purity": float(np.median([v["purity"] for v in records["clusters"]
                        if v["purity"] is not None])) if any(v["purity"] is not None for v in records["clusters"]) else None}
    return result


def geometry_stage(root, out, stage, plan):
    baseline = sealed(root/V160/"protocol.json")
    state, _, _, archive = context(root, stage)
    role, base, _, _, setup, ctx, _, _ = state
    originals = sealed(root/V155/"evaluation"/f"{stage}.json")
    acquisition = sealed(root/V144/"replay_inventory.json")
    previous = out/"initial_geometry_evaluator"/f"{stage}.json"
    rerun = sealed(previous) if previous.is_file() else None
    output = {}
    for sid, row, scene, _, args in items(root, archive, role, ctx["validation"]):
        started = perf_counter()
        n, old_pool, b0, anchors, _ = inputs(root, sid, state)
        loaded = load_actor(root, sid, state)
        actor, ref, mask, record = score_case(root, sid, state, loaded, args)
        sign = n.original
        xyz = positions(actor["xyz_mm"], sign)
        membership = actor["membership"]
        structure = cluster_score(actor, ref)
        owners = qualified_owners(actor, n.rows, ref)
        exact, old = record(None)
        count_ref = point_counts(actor, ref, mask)
        reference = {r["identity"]: r for r in ref["references"]}
        annotations = {r["identity"]: r for r in structure["references"]}
        edge = sealed(base/"graph"/sid/"evaluation.json")["fitting"]["reference_edge"]
        observed = sealed(root/V150/"observability"/sid/"inventory.json")
        if observed["public"] != acquisition[sid]["public"] or observed["public"] != row["public_acquisition"]:
            raise ValueError(f"{sid}: archive session does not match the original measured cloud")
        if rerun is None:
            physical = surfaces(root, observed)
        else:
            p = out/"initial_geometry_maps_evaluator"/f"{sid}.npz"
            card = sealed(p.with_suffix(".json"))
            check(p, card["sha256"])
            saved = npz(p)
            np.testing.assert_array_equal(saved["vertex_index"], actor["vertex_index"])
            np.testing.assert_array_equal(saved["membership"], membership)
            np.testing.assert_array_equal(saved["xyz_mm"], actor["xyz_mm"])
            physical = {}
            for i, name in enumerate(card["surface_ids"]):
                stage_loss = rerun[sid]["spatial_loss"][name]
                physical[name] = {**{k: saved[k][saved[f"{k}_id"] == i] for k in ("full","visible")},
                                  **{k: stage_loss[k] for k in ("lanes","incident_rays","matched_rays")}}

        if not physical:
            raise ValueError(f"{sid}: no compatible processed bone surface")
        encoded = {}
        stage_losses = {}
        for name in sorted(reference.keys() | physical.keys()):
            if name == "Sacrum":
                all_points = np.flatnonzero(ref["sacrum"])
                semantic = all_points[actor["semantic"][all_points] == 3]
                clustered = np.empty(0, dtype=int)
            else:
                instance = reference.get(name)
                all_points = np.asarray(instance["vertices"] if instance else [], dtype=int)
                semantic = all_points[actor["semantic"][all_points] == instance["part"]] if instance else all_points
                clustered = semantic[membership[semantic] >= 0]
            support = {"measured": len(all_points), "semantic": len(semantic),
                       "clustered": len(clustered) if name != "Sacrum" else None,
                       "eligible": bool(reference[name]["eligible"]) if name in reference else False,
                       "stages": {}}
            for label, p in (("measured", xyz[all_points]), ("semantic", xyz[semantic]), ("clustered", xyz[clustered])):
                if len(p):
                    support["stages"][label] = np.median(p, axis=0)
            if name in physical:
                p = physical[name]
                support.update(spatial_loss(p, actor["xyz_mm"][all_points], actor["xyz_mm"][semantic],
                                            actor["xyz_mm"][clustered], plan["bin_mm"]))
                for label in ("full", "visible"):
                    if len(p[label]):
                        support["stages"][label] = np.median(positions(p[label], sign), axis=0)
                if name == "Sacrum":
                    support["g0_visible_bins"] = None
            stage_losses[name] = support
            encoded[name] = all_points

        geometry = {arm: [] for arm in DESCRIPTORS}
        clusters = {}
        raw = {r["id"]: r for r in n.raw}
        replacements = {arm: Counter() for arm in DESCRIPTORS[1:]}
        for cluster in structure["clusters"]:
            cid = cluster["instance_id"]
            node = raw[cid]
            node_mask = membership == cid
            name = association(cluster, reference, plan["minimum_geometry_points"])
            status = "qualified" if cid in owners else unqualified(node_mask, ref, mask.target, node["part"])
            card = {"id": cid, "point_count": int(node_mask.sum()), "part": node["part"], "side": node["side"],
                    "track": n.by_id[cid]["track"], "level": b0["numbering"]["clusters"][cluster["cluster"]]["level"],
                    "center": node["median"], "association": name, "qualified": status, "coverage": cluster["coverage"],
                    "purity": cluster["purity"], "merged": cluster["merged"], "lanes": node["lanes"],
                    "geometry": None, "strict": False}
            geometry["D0"].append(node)
            support = {arm: np.empty((0, 3)) for arm in DESCRIPTORS[1:]}
            if name is not None:
                at = encoded[name]
                support["D1"] = xyz[at[membership[at] == cid]]
                support["D2"] = xyz[at]
                support["D3"] = positions(physical[name]["visible"], sign) if name in physical else support["D3"]
                support["D4"] = positions(physical[name]["full"], sign) if name in physical else support["D4"]
                card.update(geometry=shape(xyz[node_mask], xyz[at], plan),
                            strict=annotations[name]["matched_cluster"] == cluster["cluster"],
                            fragment_count=len(annotations[name]["fragments"]),
                            largest_fragment=annotations[name]["best_cluster_points"]/len(at),
                            numbered_points=int((mask.target & node_mask & (old == ref["owner"])).sum()),
                            qualified_points=int((mask.target & node_mask).sum()),
                            correctly_numbered_instance_points=int((old[at[membership[at] == cid]] == int(name[1])).sum()))
            for arm, points in support.items():
                new = descriptors(node, points, plan)
                if new is not node:
                    replacements[arm][name] += 1
                geometry[arm].append(new)
            clusters[cid] = card
        if sum(c["strict"] for c in clusters.values()) != sum(structure["groups"][p]["matched_50"] for p in ("TP", "SAP", "SP")):
            raise ValueError("The strict-match inventory failed its independent reproduction")
        rel_stats = relation_audit(clusters, n.prior["offset"])

        replay, original_numbering = replay_numbering(n, anchors[1:], setup)
        levels = point_maps(actor, original_numbering)[0]
        np.testing.assert_array_equal(old, levels, err_msg=f"{sid}: original numbering replay")
        if [(h["labels"], h["completed"]) for h in replay] != [(h["labels"], h["completed"]) for h in old_pool]:
            raise ValueError(f"{sid}: D0 candidate inventory did not match A1")
        metrics = {"D0": score_propagation(n, replay, original_numbering, actor, ref, mask, edge, structure, old, count_ref)[0]}
        view = {"vertex_index": actor["vertex_index"], "xyz_mm": actor["xyz_mm"], "membership": membership,
                "semantic": actor["semantic"], "truth": ref["truth"], "owner": ref["owner"], "qualified": mask.target,
                "A1": old}
        integrated = {}
        geom_view = {}
        reliability = {i:r["reliability"] for i,r in n.by_id.items()}
        old_graph = {method: topology(n.by_id, n.prior["spacing"], plan, baseline, method) for method in ("E0", plan["integrated_topology"])}
        for arm, rows in geometry.items():
            nn = n if arm == "D0" else Numbering({"rows": rows, "anchor": measured(base, sid, ARM)["anchor"]},
                                                setup["prior"], *config(), measured_reliability=reliability)
            if arm != "D0":
                candidates, selected = replay_numbering(nn, anchors[1:], setup)
                result, final = score_propagation(nn, candidates, selected, actor, ref, mask, edge, structure, old, count_ref)
                metrics[arm] = {**result, "replaced": sum(replacements[arm].values()),
                                "duplicated_instances": sum(x>1 for x in replacements[arm].values()),
                                "relative_audit": map_relative(result["relative"], owners)}
                view[arm] = final
            geom_view[arm] = {str(i): {"center": r["median"], "quantiles": r["quantiles"], "extent": r["extent"],
                                  "track": r["track"]} for i, r in nn.by_id.items()}
            if arm in ("D0", plan["integrated_descriptor"]):
                landmark = c1_region(root, sid, stage)
                for top in ("E0", plan["integrated_topology"]):
                    key = f"X{('D0', plan['integrated_descriptor']).index(arm)*2+int(top!='E0')}"
                    integrated[key] = {}
                    current_graph = topology(nn.by_id, nn.prior["spacing"], plan, baseline, top)
                    for tag, links in (("recomputed", current_graph), ("fixed", old_graph[top])):
                        components, conn = stats(nn.by_id, links, owners,
                                                 {i: count_ref[i][v] for i,v in owners.items()},
                                                 {r["id"]: r["point_count"] for r in rows})
                        maps, _ = oracle_maps(components, owners, nn, anchors, baseline, landmark, ctx["offsets"])
                        integrated[key][tag] = {"connectivity": conn, "oracle": oracle_metrics(
                            maps, count_ref, int(mask.target.sum()), originals[sid]["best_union"], int(mask.mask.sum()))}
            if nn is not n:
                nn.clear()
        metrics["D0"]["relative_audit"] = map_relative(metrics["D0"]["relative"], owners)
        scale = rerun[sid]["scale"] if rerun is not None else (
            scale_audit(scene, args[3], actor, ref, sign, n, plan, baseline) if sid in REVIEW else {})
        output[sid] = {"cohort": role, "reference_sha256": ref["reference_sha256"], "surface_provenance": observed["path_sha256"],
                       "qualified": int(mask.target.sum()), "strict": sum(c["strict"] for c in clusters.values()),
                       "eligible_instances": sum(r["eligible"] for r in reference.values()), "geometry": metrics,
                       "integrated": integrated, "spatial_loss": stage_losses, "clusters": clusters,
                       "relations": rel_stats, "scale": scale, "exact_a1": exact,
                       "r2_a1": originals[sid]["original"]["transitions"]["R2"],
                       "archive_s2": originals[sid]["archive_s2_correct"], "seconds": perf_counter()-started}
        p = out/"geometry_maps_evaluator"/f"{sid}.npz"
        refids = sorted(physical)
        for key in ("full", "visible"):
            view[key] = np.concatenate([physical[name][key] for name in refids])
            view[f"{key}_id"] = np.repeat(np.arange(len(refids)), [len(physical[name][key]) for name in refids])
        seal = emit(p, **view)
        receipt(p.with_suffix(".json"), {"surface_ids": refids, "measured_ids": [r["identity"] for r in ref["references"]],
                                         "descriptors": geom_view, "measured_reliability": reliability, "sha256": seal})
        print("Geometry", stage, sid, [(a, metrics[a]["result"]["domains"]["target_semantic"]["correct"]) for a in metrics],
              "seconds", round(perf_counter()-started, 1), flush=True)
        n.clear()
    receipt(out/"geometry_evaluator"/f"{stage}.json", output)


def map_relative(labels, owners):
    total, exact, assigned = 0, 0, 0
    for i,j in combinations(sorted(owners), 2):
        total += 1
        a,b = labels.get(i), labels.get(j)
        if a is not None and b is not None:
            assigned += 1
            exact += int((b-a) == -(owners[j]-owners[i]))
    return {"pairs": total, "assigned": assigned, "exact": exact}


def relation_audit(clusters, offsets):
    result = {"same": [], "adjacent": [], "wrong_longitudinal_order": 0, "order_pairs": 0,
              "side_agreement": 0, "side_available": 0}
    associated = [c for c in clusters.values() if c["strict"]]
    for c in associated:
        if c["part"] < 2 and c["side"]:
            result["side_available"] += 1
            result["side_agreement"] += c["side"] == c["association"][-1]
    for a, b in combinations(associated, 2):
        level_delta = int(a["association"][1])-int(b["association"][1])
        pred = np.asarray(a["center"])-np.asarray(b["center"])
        ref = a["geometry"]["reference_center"]-b["geometry"]["reference_center"]
        if abs(level_delta) < 2:
            result["same" if not level_delta else "adjacent"].append(float(np.linalg.norm(pred-ref)))
        correction = offsets[a["part"]]-offsets[b["part"]]
        if level_delta and abs(ref[0]-correction) >= 3.:
            result["order_pairs"] += 1
            result["wrong_longitudinal_order"] += bool(np.sign(ref[0]-correction) != np.sign(pred[0]-correction))
    return result
