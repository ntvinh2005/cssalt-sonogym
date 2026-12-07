"""Audit measured foreground and replay the frozen anatomical center decoder."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from run_stage1_confirmation import file_sha256, read_json
from .stage1_landmark_v6_data import check, sealed
from .stage1_landmark_v81_data import emit, receipt
from .stage1_landmark_v8_evaluation import PARTS
from .stage1_landmark_v9_data import load_scene
from .stage1_landmark_v9_evaluate import COHORTS, challenge_pairs, score_challenges, score_prediction
from .stage1_landmark_v91_decoder import decode, density_modes, weighted_bins
from .stage1_landmark_v91_run import PROTOCOL as V91_PROTOCOL, verified_sources

ARMS = ("S0", "S1", "S2", "S2-UNKNOWN")
DEVELOPMENT = ("fitting", "calibration")
PROTOCOL = Path("experiments/multi_anatomy/stage1_model_b_v9_2/protocol.json")
CLASSES = (*PARTS, "Sacrum", "Other")
OTHER = 4
SUBTYPES = {1: "Body", 2: "Pedicle", 3: "Lamina", 7: "IAP"}
EXPECTED_BASELINE = {"fitting": 133, "calibration": 15,
                     "historical_validation": 35, "retrospective": 38}
CENTER_KEYS = ("centers_xyz_mm", "center_part", "center_instance_id", "center_accepted",
               "center_support", "center_status")
STRUCTURAL = ("reference", "matched_50", "matched_75", "reference_points", "best_cluster_points",
              "fragmented", "excess_fragments", "merged", "merged_misses",
              "duplicate_pure_predictions", "predicted", "unsupported", "unresolved",
              "unassigned_measured", "candidate_centers", "accepted_centers",
              "insufficient_semantic_support", "covered_points",
              "conditional_reference", "conditional_matched")


def foreground(probability, cutoff):
    return (probability.argmax(axis=1) < 3) & (probability.max(axis=1) >= cutoff)


def decode_foreground(xyz, semantic, probability, embedding, cfg, factor):
    """Route revised classes through the unchanged four-column actor decoder."""
    eligible = foreground(probability, cfg["semantic_min_probability"])
    if np.any(probability.argmax(axis=1)[eligible] != semantic[eligible]):
        raise ValueError("Decoder could admit a non-target, rejected or incorrectly routed point")
    result = decode(xyz, probability, cfg, factor, embedding=embedding)
    if np.any((result["membership"] >= 0) & ~eligible):
        raise ValueError("Clustering admitted a point outside the actor foreground")
    return {**result, "decoder_eligible": eligible}


def oracle_probability(probability, expanded_target):
    """Suppress only source-supported Other vertices, retaining every row."""
    out = probability.copy()
    out[expanded_target == OTHER] = [0, 0, 0, 1]
    return out


def divide(n, d):
    return float(n / d) if d else None


def class_confusion(target, prediction):
    labelled = target >= 0
    column = np.where(prediction[labelled] >= 0, prediction[labelled], 5)
    return np.bincount(6 * target[labelled] + column, minlength=30).reshape(5, 6)


def semantic_metrics(target, prediction, native_subtype, decoder_eligible):
    """Report common and enhanced five-class masks without treating IGNORE as Other."""
    known = target >= 0
    matrix = class_confusion(target, prediction)
    columns = matrix.sum(axis=0)
    totals = matrix.sum(axis=1)
    classes = {}
    for k, name in enumerate(CLASSES):
        tp = int(matrix[k, k])
        fp = int(columns[k] - tp)
        fn = int(totals[k] - tp)
        classes[name] = {"reference": int(totals[k]), "predicted_on_reference": int(columns[k]),
                         "precision": divide(tp, tp + fp), "recall": divide(tp, tp + fn),
                         "f1": divide(2 * tp, 2 * tp + fp + fn), "iou": divide(tp, tp + fp + fn)}
        if k < 3:
            routed = decoder_eligible & (prediction == k)
            hits = int(np.sum(routed & (target == k)))
            classes[name]["decoder_correct_points"] = hits
            classes[name]["decoder_recall"] = divide(hits, totals[k])
            classes[name]["decoder_precision"] = divide(hits, np.sum(routed & known))
    macro_terms = [classes[k]["f1"] for k in CLASSES if classes[k]["reference"]]
    target_mask = known & (target < 3)
    other = target == OTHER
    predicted_target = (prediction >= 0) & (prediction < 3)
    accepted = prediction >= 0
    correct_eligible = decoder_eligible & target_mask & (prediction == target)
    by_subtype = {}
    for code, name in SUBTYPES.items():
        at = other & (native_subtype == code)
        n = int(at.sum())
        hits = int(np.sum(at & (prediction == OTHER)))
        unknown = int(np.sum(at & ~accepted))
        by_subtype[name] = {"reference": n, "predicted_other": hits, "other_recall": divide(hits, n),
                            "rejected_as_unknown": unknown,
                            "routed_to_target": int(np.sum(at & decoder_eligible))}
    return {"matrix_rows_reference_columns_prediction": matrix, "classes": classes,
            "macro_f1": float(np.mean(macro_terms)) if macro_terms else None,
            "macro_classes_with_reference": len(macro_terms), "other_by_native_subtype": by_subtype,
            "measured": len(target), "qualified": int(known.sum()),
            "accepted_measured": int(accepted.sum()), "unknown_measured": int((~accepted).sum()),
            "accepted_coverage": float(accepted.mean()) if len(accepted) else None,
            "unqualified_accepted": int(np.sum(~known & accepted)),
            "unqualified_rejected": int(np.sum(~known & ~accepted)),
            "target_reference": int(target_mask.sum()), "other_reference": int(other.sum()),
            "target_predicted_target": int(np.sum(target_mask & predicted_target)),
            "target_predicted_other": int(np.sum(target_mask & (prediction == OTHER))),
            "target_predicted_unknown": int(np.sum(target_mask & ~accepted)),
            "other_predicted_target": int(np.sum(other & predicted_target)),
            "other_predicted_other": int(np.sum(other & (prediction == OTHER))),
            "other_predicted_unknown": int(np.sum(other & ~accepted)),
            "other_decoder_eligible": int(np.sum(other & decoder_eligible)),
            "decoder_target_accepted": int(np.sum(decoder_eligible & target_mask)),
            "decoder_target_correct": int(correct_eligible.sum()),
            "decoder_target_coverage": divide(np.sum(decoder_eligible & target_mask), target_mask.sum()),
            "decoder_target_class_recall": divide(correct_eligible.sum(), target_mask.sum()),
            "decoder_target_class_precision": divide(correct_eligible.sum(), np.sum(decoder_eligible & known)),
            "decoder_true_foreground_precision": divide(np.sum(decoder_eligible & target_mask),
                                                          np.sum(decoder_eligible & known)),
            "decoder_unqualified_accepted": int(np.sum(decoder_eligible & ~known))}


def center_footprints(xyz, decoder_probability, embedding, cfg, factor, result, reference):
    """Replay exact initial density basins to attribute support for every candidate."""
    xyz = np.asarray(xyz, dtype=np.float64)
    coordinates = np.asarray(embedding, dtype=np.float64) * cfg["m1_units_to_mm"]
    confidence = decoder_probability.max(axis=1)
    routing = decoder_probability.argmax(axis=1)
    expand = reference["expanded_target"]
    native = reference["native_subtype"]
    rows = []
    for part in range(3):
        at = np.flatnonzero((routing == part) & result["decoder_eligible"])
        peaks_at = np.flatnonzero(result["center_part"] == part)
        if not len(at):
            if len(peaks_at):
                raise ValueError("Centers exist without measured foreground")
            continue
        base = np.array(cfg["bandwidth_mm"][part], dtype=float) * factor
        scale = np.r_[base, np.repeat(np.exp(np.log(base).mean()), coordinates.shape[1] - 3)]
        bins, _, mass, bin_count, bin_id = weighted_bins(
            xyz[at], coordinates[at] / scale, confidence[at], cfg["measured_pooling_mm"])
        _, density, parent = density_modes(bins, mass, cfg)
        basin_count = np.bincount(parent, weights=bin_count, minlength=len(bins))
        peaks = np.flatnonzero(basin_count)
        peaks = peaks[np.lexsort((peaks, -density[peaks], -basin_count[peaks]))]
        np.testing.assert_array_equal(basin_count[peaks], result["center_support"][peaks_at])
        for j, peak in zip(peaks_at, peaks):
            basin = at[parent[bin_id] == peak]
            other = basin[expand[basin] == OTHER]
            rows.append({"candidate": int(j), "part": PARTS[part],
                         "accepted": bool(result["center_accepted"][j]), "measured": len(basin),
                         "qualified_other": len(other), "unknown_reference": int(np.sum(expand[basin] < 0)),
                         "qualified_other_density_weight": float(confidence[other].sum()),
                         "other_native_subtypes": {name: int(np.sum(native[other] == code))
                                                   for code, name in SUBTYPES.items()}})
    return rows


def contamination(data, result, score, reference, cfg, factor):
    label = reference["expanded_target"]
    native = reference["native_subtype"]
    other = label == OTHER
    prediction = data["semantic"]
    confidence = data["confidence"]
    member = result["membership"]
    clusters = {}
    for item in score["clusters"]:
        ident = item["instance_id"]
        vertices = member == ident
        n = int(np.sum(vertices & other))
        clusters[item["cluster"]] = {
            "instance_id": ident, "part": PARTS[item["part"]], "measured": int(vertices.sum()),
            "qualified_other": n, "unknown_reference": int(np.sum(vertices & (label < 0))),
            "merged": item["merged"],
            "other_native_subtypes": {name: int(np.sum(vertices & other & (native == code)))
                                      for code, name in SUBTYPES.items()},
        }
    fragmented = [x for x in score["references"] if x["eligible"] and len(x["fragments"]) > 1]
    contaminated_fragments = [x["identity"] for x in fragmented
                              if any(clusters[f["cluster"]]["qualified_other"] for f in x["fragments"])]
    subtype_rows = {}
    scopes = {name: other & (native == code) for code, name in SUBTYPES.items()}
    scopes["total"] = other
    scopes["unknown_reference"] = label < 0
    for name, at in scopes.items():
        subrows = {}
        for kind, value in zip((*CLASSES, "UNKNOWN"), (0, 1, 2, 3, 4, -1)):
            mask = at & (prediction == value)
            values = confidence[mask]
            subrows[kind] = {"points": int(mask.sum()),
                             "confidence_mean": float(values.mean()) if len(values) else None,
                             "confidence_median": float(np.median(values)) if len(values) else None,
                             "confidence_p90": float(np.percentile(values, 90)) if len(values) else None,
                             "decoder_foreground": int(np.sum(mask & result["decoder_eligible"])),
                             "assigned_cluster": int(np.sum(mask & (member >= 0)))}
        subtype_rows[name] = subrows
    basins = center_footprints(data["xyz_mm"], data["decoder_probability"], result["embedding"],
                              cfg, factor, result, reference)
    return {"reference_points_by_native_subtype_and_prediction": subtype_rows,
            "clusters": list(clusters.values()), "candidate_centers": basins,
            "fragmented_identities_with_other_contamination": contaminated_fragments,
            "clusters_containing_qualified_other": sum(row["qualified_other"] > 0 for row in clusters.values()),
            "merged_clusters_containing_qualified_other": sum(row["qualified_other"] > 0 and row["merged"]
                                                                  for row in clusters.values()),
            "candidate_centers_with_qualified_other": sum(row["qualified_other"] > 0 for row in basins),
            "accepted_centers_with_qualified_other": sum(row["qualified_other"] > 0 and row["accepted"]
                                                              for row in basins)}


def score_instances(result, semantic, truth, refs, pairs):
    report = score_prediction(result["membership"], semantic, truth, refs)
    report["challenges"] = score_challenges(result["membership"], pairs)
    report["unassigned_all_measured"] = int(np.sum(result["membership"] < 0))
    for k, part in enumerate(PARTS):
        centers = result["center_part"] == k
        report["groups"][part]["candidate_centers"] = int(centers.sum())
        report["groups"][part]["accepted_centers"] = int(np.sum(centers & result["center_accepted"]))
    return report


def structure_summary(sessions, arms):
    output = {}
    for cohort, cases in COHORTS.items():
        available = sorted(set(cases) & sessions.keys())
        if not available:
            continue
        output[cohort] = {}
        for arm in arms:
            result = {}
            for part in PARTS:
                values = [sessions[s]["scores"][arm]["groups"][part] for s in available]
                row = {key: sum(item[key] for item in values) for key in STRUCTURAL}
                purities = [p for item in values for p in item["qualified_purities"]]
                row["mean_qualified_cluster_purity"] = float(np.mean(purities)) if purities else None
                row["largest_cluster_reference_coverage"] = divide(row["best_cluster_points"],
                                                                    row["reference_points"])
                row["strict_recall"] = divide(row["matched_50"], row["reference"])
                row["recall_at_75_percent_coverage"] = divide(row["matched_75"], row["reference"])
                for challenge, counters in sessions[available[0]]["scores"][arm]["challenges"][part].items():
                    row[challenge] = {k: sum(sessions[s]["scores"][arm]["challenges"][part][challenge][k]
                                              for s in available) for k in counters if k != "examples"}
                result[part] = row
            output[cohort][arm] = result
        baseline = output[cohort]["S0"]
        if sum(row["matched_50"] for row in baseline.values()) != EXPECTED_BASELINE[cohort]:
            raise ValueError(f"Frozen D1-M1 baseline changed on {cohort}")
    return output


def resources(release, v9, v91):
    _, v9_freeze, _ = verified_sources(release, v9)
    old = sealed(v91 / "freeze.json")
    selection = sealed(v91 / "selection.json")
    check(v91 / "selection.json", old["selection_sha256"])
    check(v9 / "freeze.json", old["v9_freeze_sha256"])
    check(release / "dataset.json", old["dataset_sha256"])
    check(V91_PROTOCOL, selection["protocol_sha256"])
    if selection["selected"] != "D1-M1":
        raise ValueError("V9.1 selected decoder differs from D1-M1")
    factor = selection["arms"]["D1-M1"]["factor"]
    return old, v9_freeze, read_json(V91_PROTOCOL), factor


def npz(path):
    with np.load(path, allow_pickle=False) as data:
        return dict(data)


def frozen_scene(v9, v91, old, v9_freeze, sid, scene):
    path_v9 = v9 / "predictions/M1" / f"{sid}.npz"
    path_v91 = v91 / "predictions/D1-M1" / f"{sid}.npz"
    check(path_v9, v9_freeze["predictions"]["M1"][sid])
    check(path_v91, old["predictions"]["D1-M1"][sid])
    original = npz(path_v91)
    embedding = npz(path_v9)["embedding"]
    np.testing.assert_array_equal(embedding, original["embedding"])
    for key, expected in (("xyz_mm", scene["xyz"]), ("vertex_index", scene["vertex_index"]),
                          ("probability", scene["probability"]), ("semantic", scene["semantic"])):
        np.testing.assert_array_equal(original[key], expected)
    probability = original["probability"]
    return original, {"xyz_mm": original["xyz_mm"], "vertex_index": original["vertex_index"],
                      "semantic": original["semantic"], "probability": np.pad(probability, ((0, 0), (0, 1))),
                      "decoder_probability": probability, "confidence": probability.max(axis=1),
                      "rejection": np.zeros(len(probability), dtype=bool)}


def make_prediction(actor, original, cfg, factor, *, assert_replay=False):
    embedding = original["embedding"]
    result = decode_foreground(actor["xyz_mm"], actor["semantic"], actor["decoder_probability"],
                               embedding, cfg, factor)
    if assert_replay:
        for key in ("membership", *CENTER_KEYS):
            np.testing.assert_array_equal(result[key], original[key])
    original_eligible = foreground(original["probability"], cfg["semantic_min_probability"])
    removed = original_eligible & ~result["decoder_eligible"]
    changed = original_eligible & result["decoder_eligible"] & (actor["semantic"] != original["semantic"])
    return {**actor, **result, "embedding": embedding, "removed": removed, "part_changed": changed}


def verify_routing(actor, original, cfg):
    probability, routed = actor["probability"], actor["decoder_probability"]
    labels = actor["semantic"]
    n = len(original["semantic"])
    if probability.shape != (n, 5) or routed.shape != (n, 4) or labels.shape != (n,):
        raise ValueError("Semantic and decoder arrays must preserve every measured row")
    np.testing.assert_array_equal(actor["rejection"], labels == -1)
    np.testing.assert_array_equal(labels[labels >= 0], probability.argmax(axis=1)[labels >= 0])
    np.testing.assert_allclose(actor["confidence"], probability.max(axis=1), atol=1e-7, rtol=0)
    cutoff = cfg["semantic_min_probability"]
    eligible = (labels >= 0) & (labels < 3) & (actor["confidence"] >= cutoff)
    np.testing.assert_array_equal(foreground(routed, cutoff), eligible)
    weights = np.maximum(original["probability"].max(axis=1)[eligible], cutoff)
    np.testing.assert_allclose(routed.max(axis=1)[eligible], weights, atol=1e-7, rtol=0)


def assigned_contamination(result, reference):
    membership = result["membership"]
    target = reference["expanded_target"]
    output = {}
    for k, part in enumerate(PARTS):
        assigned = (result["semantic"] == k) & (membership >= 0)
        contaminant = assigned & (target == OTHER)
        output[part] = {
            "assigned_measured": int(assigned.sum()), "qualified_other": int(contaminant.sum()),
            "unqualified_reference": int(np.sum(assigned & (target < 0))),
            "clusters_containing_qualified_other": len(np.unique(membership[contaminant])),
        }
    return output


def load_foreground_reference(out, manifest, sid, scene):
    path = out / "references" / f"{sid}.npz"
    check(path, manifest["sessions"][sid]["sha256"])
    ref = npz(path)
    np.testing.assert_array_equal(ref["xyz_mm"], scene["xyz"])
    np.testing.assert_array_equal(ref["vertex_index"], scene["vertex_index"])
    common, expanded, subtype = (ref[k] for k in ("common_target", "expanded_target", "native_subtype"))
    if (any(a.shape != scene["vertex_index"].shape for a in (common, expanded, subtype))
            or np.any((common >= 0) & (expanded != common))
            or np.any((expanded == OTHER) & ~np.isin(subtype, tuple(SUBTYPES)))):
        raise ValueError(f"Expanded reference conflicts with the common mask or native subtype: {sid}")
    if np.any((expanded == OTHER) & (scene["truth"] != -1)):
        raise ValueError(f"Expanded Other overwrites an archived V8.2 anatomical instance reference: {sid}")
    return ref


def oracle(release, v9, v91, out):
    old, v9_freeze, cfg, factor = resources(release, v9, v91)
    reference_manifest = out / "development_reference_manifest.json"
    refs = sealed(reference_manifest)
    sessions, audit, totals = {}, {}, {}
    for cohort in DEVELOPMENT:
        truths, predictions = [], []
        for sid in sorted(COHORTS[cohort]):
            scene = load_scene(release, sid, targets=True)
            ref = load_foreground_reference(out, refs, sid, scene)
            old_result, base = frozen_scene(v9, v91, old, v9_freeze, sid, scene)
            baseline = make_prediction(base, old_result, cfg, factor, assert_replay=True)
            mask = ref["expanded_target"] == OTHER
            suppressed = {**base, "semantic": np.where(mask, OTHER, base["semantic"]),
                          "decoder_probability": oracle_probability(base["decoder_probability"],
                                                                     ref["expanded_target"])}
            intervention = make_prediction(suppressed, old_result, cfg, factor)
            pair_groups = challenge_pairs(scene["xyz"], scene["references"])
            sessions[sid] = {"scores": {
                key: score_instances(result, result["semantic"], scene["truth"], scene["references"], pair_groups)
                for key, result in (("S0", baseline), ("oracle", intervention))
            }, "other_reference_vertices": int(mask.sum()),
                "excluded_from_active_foreground": int(intervention["removed"].sum())}
            audit[sid] = contamination(base, baseline, sessions[sid]["scores"]["S0"], ref, cfg, factor)
            truths.append(ref)
            predictions.append(baseline)
            print("oracle", sid, "Other", int(mask.sum()),
                  "excluded", int(intervention["removed"].sum()), flush=True)
        totals[cohort] = accumulate_semantics(truths, predictions, "expanded_target")
    summary = structure_summary(sessions, ("S0", "oracle"))
    changes = {c: {p: {k: row[k] - aggregate["S0"][p][k] for k in STRUCTURAL}
                   for p, row in aggregate["oracle"].items()} for c, aggregate in summary.items()}
    source = {"dataset_sha256": file_sha256(release / "dataset.json"),
              "v91_freeze_sha256": file_sha256(v91 / "freeze.json"),
              "development_reference_manifest_sha256": file_sha256(reference_manifest)}
    receipt(out / "oracle_foreground.json", {**source, "evaluator_only": True,
            "cohorts": summary, "delta": changes, "sessions": sessions})
    receipt(out / "contamination_audit.json", {**source, "evaluator_only": True,
            "sessions": audit, "cohorts": totals})
    for c, aggregate in summary.items():
        print(c, {arm: [row["matched_50"] for row in rows.values()]
                  for arm, rows in aggregate.items()}, flush=True)


def accumulate_semantics(truths, predictions, target):
    fields = [np.concatenate([ref[k] for ref in truths]) for k in (target, "native_subtype")]
    data = [np.concatenate([a[k] for a in predictions]) for k in ("semantic", "decoder_eligible")]
    return semantic_metrics(fields[0], data[0], fields[1], data[1])


def actor_checks(release, v9, v91, out, cases):
    selection = sealed(out / "selection.json")
    semantic = sealed(out / "semantic_freeze.json")
    check(out / "selection.json", semantic["selection_sha256"])
    for k, path in (("dataset_sha256", release / "dataset.json"),
                    ("v9_freeze_sha256", v9 / "freeze.json"),
                    ("v91_freeze_sha256", v91 / "freeze.json"),
                    ("protocol_sha256", PROTOCOL),
                    ("development_reference_manifest_sha256", out / "development_reference_manifest.json")):
        check(path, selection[k])
    if (selection["selected"] != "S2-UNKNOWN" or semantic["selected"] != selection["selected"]
            or semantic["dataset_sha256"] != selection["dataset_sha256"]):
        raise ValueError("Invalid V9.2 foreground selection")
    for arm in ARMS:
        if not cases <= set(semantic["predictions"][arm]):
            raise ValueError(f"Missing sealed actor predictions for {arm}")
        for sid in cases:
            check(out / "semantic" / arm / f"{sid}.npz", semantic["predictions"][arm][sid])
    return selection


def replay_actors(release, v9, v91, out, cases, old, v9_freeze, cfg, factor):
    hashes, maps = defaultdict(dict), {}
    for sid in sorted(cases):
        scene = load_scene(release, sid)
        original, base = frozen_scene(v9, v91, old, v9_freeze, sid, scene)
        maps[sid] = {}
        for arm in ARMS:
            actor = npz(out / "semantic" / arm / f"{sid}.npz")
            if arm == "S0":
                for field in base:
                    np.testing.assert_array_equal(actor[field], base[field])
            else:
                verify_routing(actor, original, cfg)
            for k in ("xyz_mm", "vertex_index"):
                np.testing.assert_array_equal(actor[k], original[k])
            result = make_prediction(actor, original, cfg, factor, assert_replay=arm == "S0")
            np.testing.assert_array_equal(result["decoder_eligible"], actor["foreground"])
            hashes[arm][sid] = emit(out / "predictions" / arm / f"{sid}.npz", **result)
            maps[sid][arm] = result
        print("frozen decoder", sid, flush=True)
    return dict(hashes), maps


def evaluate(release, v9, v91, out, phase):
    old, v9_freeze, cfg, factor = resources(release, v9, v91)
    cohorts = tuple(COHORTS) if phase == "final" else DEVELOPMENT
    cases = set().union(*(COHORTS[c] for c in cohorts))
    selection = actor_checks(release, v9, v91, out, cases)
    hashes, maps = replay_actors(release, v9, v91, out, cases, old, v9_freeze, cfg, factor)
    # The entire actor archive is sealed before any held reference table is opened.
    if phase == "final":
        receipt(out / "freeze.json", {"selected": selection["selected"],
                "dataset_sha256": selection["dataset_sha256"],
                "selection_sha256": file_sha256(out / "selection.json"),
                "semantic_freeze_sha256": file_sha256(out / "semantic_freeze.json"),
                "predictions": hashes})
    develop = sealed(out / "development_reference_manifest.json")
    held = sealed(out / "held_reference_manifest.json") if phase == "final" else {}
    if any(m["dataset_sha256"] != selection["dataset_sha256"] for m in (develop, held) if m):
        raise ValueError("Evaluation reference manifest changed anatomy release")
    if held and (held["selection_sha256"] != file_sha256(out / "selection.json")
                 or held["policy"] != develop["policy"]):
        raise ValueError("Held references differ from the sealed selection or development reference policy")
    sessions, semantic_summary = {}, {}
    for cohort in cohorts:
        cohort_truths, cohort_predictions = [], defaultdict(list)
        for sid in sorted(COHORTS[cohort]):
            scene = load_scene(release, sid, targets=True)
            ref = load_foreground_reference(out, develop if cohort in DEVELOPMENT else held, sid, scene)
            pair_groups = challenge_pairs(scene["xyz"], scene["references"])
            case = {"scores": {}, "semantic": {}, "role": scene["role"], "anatomy": scene["anatomy"]}
            cohort_truths.append(ref)
            for arm in ARMS:
                result = maps[sid][arm]
                case["scores"][arm] = score_instances(result, result["semantic"], scene["truth"],
                                                       scene["references"], pair_groups)
                case["semantic"][arm] = {
                    mode: semantic_metrics(ref[mode], result["semantic"], ref["native_subtype"],
                                           result["decoder_eligible"])
                    for mode in ("common_target", "expanded_target")
                }
                case["semantic"][arm]["removed_from_original_foreground"] = int(result["removed"].sum())
                case["semantic"][arm]["routed_from_other_target_class"] = int(result["part_changed"].sum())
                case["semantic"][arm]["assigned_contamination"] = assigned_contamination(result, ref)
                cohort_predictions[arm].append(result)
            sessions[sid] = case
            print("reference evaluation", sid, flush=True)
        semantic_summary[cohort] = {
            arm: {mode: accumulate_semantics(cohort_truths, records, mode)
                  for mode in ("common_target", "expanded_target")}
            for arm, records in cohort_predictions.items()
        }
        for arm in ARMS:
            assigned = semantic_summary[cohort][arm].setdefault("assigned_contamination", {})
            for part in PARTS:
                rows = [sessions[sid]["semantic"][arm]["assigned_contamination"][part]
                        for sid in COHORTS[cohort]]
                assigned[part] = {key: sum(row[key] for row in rows) for key in rows[0]}
    summary = structure_summary(sessions, ARMS)
    artifact = "evaluation.json" if phase == "final" else "development_evaluation.json"
    receipt(out / artifact, {"phase": phase, "selected": selection["selected"],
          "dataset_sha256": selection["dataset_sha256"],
          "actor_freeze_sha256": file_sha256(out / "freeze.json") if phase == "final" else None,
          "cohorts": summary, "semantic": semantic_summary, "sessions": sessions})
    for c, aggregate in summary.items():
        print(c, {arm: [row["matched_50"] for row in rows.values()]
                  for arm, rows in aggregate.items()}, flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for k in ("release", "v9_run", "v91_run", "out"):
        parser.add_argument(k, type=Path)
    parser.add_argument("--phase", choices=("oracle", "development", "final"), required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.phase == "oracle":
        oracle(args.release, args.v9_run, args.v91_run, args.out)
    else:
        evaluate(args.release, args.v9_run, args.v91_run, args.out, args.phase)
