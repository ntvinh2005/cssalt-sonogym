"""Lock V25, select routes on sealed inner folds, and evaluate on unchanged measured vertices."""

import argparse
import os
from pathlib import Path
from time import perf_counter

import numpy as np

from run_stage1_confirmation import file_sha256, read_json
from .stage1_landmark_v6_data import check, sealed
from .stage1_landmark_v8_audit import PROTOCOL as V8
from .stage1_landmark_v13_rules import positions, sacral_regions, sacral_support
from .stage1_landmark_v131_run import qualified_anchor
from .stage1_landmark_v138_run import config as numbering_config
from .stage1_landmark_v17 import decoder
from .stage1_landmark_v17_actor import fold_for
from .stage1_landmark_v17_data import FOLDS, paths
from .stage1_landmark_v18 import PROTOCOL as V18, actor_source, anchor_view, inputs
from .stage1_landmark_v19_evaluate import write_csv
from .stage1_landmark_v24 import PROTOCOL as V24, lineage, sources
from .stage1_landmark_v24_decoder import trace_g0
from .stage1_landmark_v24_metrics import instance_reference
from .stage1_landmark_v25_evaluate import (
    audit_probability, eval_native, raw_reference, score_held,
)
from .stage1_landmark_v25_routing import confidence_route, context_recovery, sacrum_input
from .stage1_landmark_v81_data import emit, json_value, receipt
from .stage1_landmark_v92_evaluate import npz

PROTOCOL = Path("experiments/multi_anatomy/stage1_model_b_v25/protocol.json")
V24_DIR = "stage1-model-b-v24"
ROOT = Path("workflows/multi_anatomy")


def lock(out, v24):
    stamp = out/"protocol_lock.json"
    files = [PROTOCOL, V24, ROOT/"stage1_landmark_v91_decoder.py",
             *[ROOT/f"stage1_landmark_v25{s}.py" for s in ("", "_routing", "_evaluate", "_summary")]]
    v24_stamp = v24/"protocol_lock.json"
    sealed(v24_stamp)
    if not stamp.exists():
        receipt(stamp, {"files": {str(p): file_sha256(p) for p in files},
                        "v24_lock": file_sha256(v24_stamp)})
    record = sealed(stamp)
    if set(record["files"]) != set(map(str, files)):
        raise ValueError("V25 lock file list differs")
    for path, digest in record["files"].items():
        check(Path(path), digest)
    check(v24_stamp, record["v24_lock"])


def anchor_for(pred, arm, x, visits, cfg13):
    probability = sacrum_input(pred, arm)
    anchor = sacral_support(x, probability, cfg13)
    regions = sacral_regions(x, probability, visits, cfg13)
    eligible = []
    for region in regions:
        known = [q["s"] for q in eligible] + ([anchor["s"]] if anchor["valid"] else [])
        if (region["valid"] and len(region["lanes"]) >= 2
                and all(abs(region["s"] - s) > cfg13["anchor_edge_tolerance_mm"] for s in known)):
            eligible.append(region)
        if len(eligible) == 2:
            break
    return {**anchor, "regions": regions, "eligible_regions": eligible}


def build(pred, cfg, g0, factor, x, visits, cfg13, arms):
    trace_g0(pred, g0, factor)
    baseline = confidence_route(pred, g0, factor)
    np.testing.assert_array_equal(baseline["semantic"], pred["semantic"])
    np.testing.assert_array_equal(baseline["admitted"], pred["decoder_eligible"])
    built = {"S0": baseline}

    def admission(key):
        if key not in built:
            family, index = key.split("/")
            option = int(index)
            options = ({"threshold": cfg["confidence"][option]} if family == "S1"
                       else {"hierarchy": cfg["hierarchical"][option]})
            built[key] = confidence_route(pred, g0, factor, **options)
        return built[key]

    by_removed_mask = {}
    result = {}
    for name, key in arms.items():
        if key in ("S3", "S3E"):
            arm = context_recovery(pred, baseline, g0, factor, cfg["recovery"], spatial=key == "S3")
        elif key.startswith("S4-"):
            seed = admission(key[3:])
            # S4 may decode with S1 or S2. Only original high-confidence points
            # within its clusters supply recovery votes.
            seed = {**seed, "reliable_seed": baseline["admitted"]}
            arm = context_recovery(pred, seed, g0, factor, cfg["recovery"], spatial=True)
        else:
            arm = baseline if key == "S0" else admission(key)
        if np.any((arm["membership"] >= 0) & (arm["semantic"] == 3)):
            raise ValueError("A vertex cannot support both accepted lumbar and Sacrum")
        removed = ((pred["semantic"] == 3) & (arm["semantic"] != 3)).tobytes()
        if removed not in by_removed_mask:
            by_removed_mask[removed] = anchor_for(pred, arm, x, visits, cfg13)
        result[name] = {**arm, "anchor": by_removed_mask[removed]}
    return result


def track_config(root):
    params = decoder(root)
    return params["decoder"], params["decoder_factor"], numbering_config()[1]


def data_fit(root, v17, plan, stage, sid):
    fold = plan["splits"][stage]
    a = plan["model_a"][stage]
    record_path = v17/"fitting"/f"{stage}.json"
    record = sealed(record_path)
    arm = record["selected"]
    b = record["arms"][arm]
    allowed = set(fold["outer_fit"])
    held = set(fold["held"])
    if (sid not in fold["inner"] or held & allowed
            or not set(a["dependencies"] + b["fit"] + b["inner"]).issubset(allowed)):
        raise ValueError("Inner calibration violates the original outer split")
    cloud = paths(root, v17, stage, sid, "D1")
    cloud_stamp = cloud/"inference.json"
    model_a = sealed(cloud_stamp)
    if model_a["checkpoint"] != a["checkpoint"] or model_a["stage"] != stage:
        raise ValueError(f"Unexpected inner Model A route {stage}/{sid}")
    folder = v17/"semantic"/stage/arm/sid
    actor = sealed(folder/"actor.json")
    if (actor["checkpoint"], actor["stage"], actor["domain"], Path(actor["cloud"])) != (b["checkpoint"], stage, "D1", cloud):
        raise ValueError(f"Unexpected inner Model B route {stage}/{sid}")
    check(folder/"prediction.npz", actor["sha256"])
    pred = npz(folder/"prediction.npz")
    target_path = v17/"targets"/stage/"D1"/f"{sid}.npz"
    target_card = sealed(target_path.with_suffix(".json"))
    check(target_path, target_card["sha256"])
    check(cloud/"actor.json", target_card["cloud_receipt"])
    target = npz(target_path)
    np.testing.assert_array_equal(pred["vertex_index"], target["vertex_index"])
    from .stage1_landmark_v17_data import measured
    raw, fused, mapping = measured(cloud)
    np.testing.assert_array_equal(pred["xyz_mm"], fused["xyz_mm"])
    np.testing.assert_array_equal(pred["raw_to_fused"], mapping)
    return pred, raw, raw_reference(target["part"], target["owner"], target["side"]), {
        "upstream_a": a["checkpoint"], "upstream_b": b["checkpoint"], "actor": actor["sha256"],
        "cloud_sha256": target_card["cloud_receipt"], "target_sha256": target_card["sha256"],
        "fitting_receipt_sha256": file_sha256(record_path), "inner_a_receipt_sha256": file_sha256(cloud_stamp),
    }


def scene_coordinates(pred, raw, cfg13):
    return positions(pred["xyz_mm"], cfg13), {"map": pred["raw_to_fused"], "lane": raw["lane"], "frame": raw["frame"]}


def fit_fold(root, out, v17, plan, stage, cfg):
    started = perf_counter()
    g0, factor, cfg13 = track_config(root)
    choices = [f"S1/{i}" for i in range(len(cfg["confidence"]))] + [
        f"S2/{i}" for i in range(len(cfg["hierarchical"]))
    ]
    alternatives = ["S0", *choices, "S3", "S3E", *[f"S4-{k}" for k in choices]]
    rows = []
    for sid in plan["splits"][stage]["inner"]:
        pred, raw, ref, lineage_card = data_fit(root, v17, plan, stage, sid)
        x, visits = scene_coordinates(pred, raw, cfg13)
        built = build(pred, cfg, g0, factor, x, visits, cfg13, {k: k for k in alternatives})
        baseline = built["S0"]
        reference_anchor = qualified_anchor(x, {"sacrum": ref["part"] == 3}, cfg13)
        audit, _ = audit_probability(pred, baseline, ref, g0, factor, cfg, x, reference_anchor)
        scores = {}
        for k, arm in built.items():
            row, _, _ = eval_native(pred, arm, baseline, ref, x, cfg13, reference_anchor)
            scores[k] = {name: row[name] for name in ("oracle", "qualified", "gain", "damage", "sacrum_consumed", "anchor")}
        rows.append({"sid": sid, "fold": stage, "audit": audit, "scores": scores, "lineage": lineage_card})
    receipt(out/"fitting"/f"{stage}.json",
            {"rows": rows, "lock": file_sha256(out/"protocol_lock.json"), "seconds": perf_counter() - started,
             "job": os.environ.get("SLURM_JOB_ID")})
    print(stage, [(r["sid"], {k: s["oracle"] for k, s in r["scores"].items()}) for r in rows], flush=True)


def fitting_choice(rows, cfg):
    policy = cfg["fit"]
    by_anatomy = {}
    baseline = [r["scores"]["S0"] for r in rows]
    stats = {}
    for key in rows[0]["scores"]:
        scores = [r["scores"][key] for r in rows]
        by_anatomy.clear()
        for r, a, b in zip(rows, scores, baseline, strict=True):
            by_anatomy.setdefault(r["sid"], []).append((a["oracle"] - b["oracle"]) / max(1, b["qualified"]))
        means = [np.mean(a) for a in by_anatomy.values()]
        sacrum = sum(r["audit"]["true_sacrum"]["count"] for r in rows)
        consumption = sum(r["sacrum_consumed"] for r in scores) / max(1, sacrum)
        anchor_safe = all((not b["anchor"]["valid"] or a["anchor"]["valid"]) and
                          abs(a["anchor"]["edge_change_mm"] or 0.) <= policy["max_anchor_displacement_mm"]
                          for a, b in zip(scores, baseline, strict=True))
        positive = sum(x > 0 for x in means)
        safe = consumption <= policy["max_true_sacrum_consumed_fraction"] and anchor_safe
        stats[key] = {"macro_gain": float(np.mean(means)), "positive_anatomies": positive,
                      "sacrum_consumption_fraction": consumption, "anchor_safe": anchor_safe, "safe": safe,
                      "evidence": bool(safe and np.mean(means) > 0 and positive >= policy["min_positive_anatomies_per_fold"])}
    # Fixed tie order favors the stricter predeclared alternative.
    choices = {"S0": "S0", "S3": "S3", "S3E": "S3E"}
    for arm in ("S1", "S2"):
        options = [k for k in stats if k.startswith(arm + "/")]
        choices[arm] = max(options, key=lambda k: (stats[k]["safe"], stats[k]["macro_gain"]))
    # A combined arm needs fitting-side evidence for both components and an
    # incremental macro gain over each of them.
    combined = [f"S4-{choices[arm]}" for arm in ("S1", "S2") if stats[choices[arm]]["evidence"]]
    justified = [
        k for k in combined if stats["S3"]["evidence"] and stats[k]["evidence"]
        and stats[k]["macro_gain"] > max(stats[k[3:]]["macro_gain"], stats["S3"]["macro_gain"])
    ]
    if justified:
        choices["S4"] = max(justified, key=lambda k: stats[k]["macro_gain"])
    return {"arms": choices, "fit_statistics": stats, "fit_anatomies": sorted(by_anatomy)}


def select(out, cfg, plan):
    lock_sha = file_sha256(out/"protocol_lock.json")
    fits = {}
    all_rows = []
    for fold in FOLDS:
        path = out/"fitting"/f"{fold}.json"
        run = sealed(path)
        rows = run["rows"]
        if run["lock"] != lock_sha or {r["sid"] for r in rows} != set(plan["splits"][fold]["inner"]):
            raise ValueError("Incomplete or incompatible inner outcomes")
        fits[fold] = {**fitting_choice(rows, cfg), "receipt": file_sha256(path)}
        all_rows.extend(rows)
    fits["final"] = fitting_choice(all_rows, cfg)
    if set(fits["final"]["fit_anatomies"]) & set(plan["splits"]["final"]["held"]):
        raise ValueError("Historical evaluation leaks into routing selection")
    # S4 on an ineligible route uses S0. Keep this explicit at configuration
    # level so arm aggregation never compares different anatomy denominators.
    combined_active = any("S4" in r["arms"] for r in fits.values())
    if combined_active:
        for row in fits.values():
            row["arms"].setdefault("S4", "S0")
    receipt(out/"selection.json", {"routes": fits, "lock": lock_sha,
            "historical_policy": "D28 inner predictions, macro-weighted once per anatomy",
            "combined_active": combined_active})
    for stage, row in fits.items():
        print(stage, row["arms"], flush=True)


def held_case(root, out, v17, plan, sid, cfg, selection):
    started = perf_counter()
    v24 = root/V24_DIR
    v18 = root/"stage1-model-b-v18"
    stage = fold_for(plan, sid)
    folder, card, _ = actor_source(root, v17, plan, sid, "R2")
    pred = npz(folder/"prediction.npz")
    from .stage1_landmark_v17_data import measured
    raw, fused, mapping = measured(Path(card["reconstruction_dir"]))
    np.testing.assert_array_equal(pred["xyz_mm"], fused["xyz_mm"])
    np.testing.assert_array_equal(pred["raw_to_fused"], mapping)
    np.testing.assert_array_equal(pred["vertex_index"], np.arange(len(pred["xyz_mm"])))
    g0, factor, cfg13 = track_config(root)
    x, visits = scene_coordinates(pred, raw, cfg13)
    chosen = selection["routes"][stage]["arms"]
    built = build(pred, cfg, g0, factor, x, visits, cfg13, chosen)
    v18_actor = sealed(v18/"actor"/"R2"/f"{sid}.json")
    if json_value(anchor_view(built["S0"]["anchor"])) != v18_actor["anchor"]["raw"]:
        raise ValueError(f"{sid}: original measured Sacrum anchor did not reproduce")

    # Commit predictions, original evidence and source indices before opening evaluator labels.
    actor_path = out/"actor"/f"{sid}.npz"
    fields = ("membership", "semantic", "region", "admitted", "routing", "context",
              "center_instance_id", "centers_xyz_mm", "center_support", "center_part",
              "neighbor_embedding", "neighbor_xyz_mm")
    digest = emit(actor_path, xyz_mm=pred["xyz_mm"], vertex_index=pred["vertex_index"],
                  probability=pred["probability"], embedding=pred["embedding"],
                  **{f"{arm}_{key}": vals[key] for arm, vals in built.items() for key in fields})
    receipt(actor_path.with_suffix(".json"), {"source_path": str(folder/"prediction.npz"),
            "source_sha256": card["sha256"], "sha256": digest, "fold": stage, "choices": chosen,
            "selection": file_sha256(out/"selection.json"), "model_b": card["model_b"],
            "anchors": {k: r["anchor"] for k, r in built.items()}})

    v24_case = sealed(v24/"evaluator"/f"{sid}.json")
    ref_path = v24/"evaluator"/f"{sid}.npz"
    check(ref_path, v24_case["arrays_sha256"])
    refs = npz(ref_path)
    archive_path = v17/"evaluation"/f"{sid}.npz"
    check(archive_path, v24_case["reference_sha256"])
    archive = npz(archive_path)
    v18_eval = sealed(v18/"evaluator"/f"{sid}.json")
    for rep in ("R1", "R2"):
        rp, rr, idx, _, _, _ = sources(root, v17, plan, sid, rep, archive, {
            "actor": sealed(v18/"actor"/rep/f"{sid}.json"), "metrics": v18_eval["arms"][rep]["metrics"],
        })
        for k in ("xyz_mm", "vertex_index", "raw_to_fused"):
            np.testing.assert_array_equal(rp[k], pred[k])
        for k in ("owner", "part", "side", "qualified"):
            np.testing.assert_array_equal(rr[k], refs[f"R2_{k}"])
        np.testing.assert_array_equal(idx, refs["R2_fixed_index"])
    ref = {k: refs[f"R2_{k}"] for k in ("owner", "part", "side", "qualified")}
    v8, params24 = read_json(V8), read_json(V24)
    truth, instances = instance_reference(pred, ref, raw, v8)
    np.testing.assert_array_equal(truth, refs["R2_instance"])
    reference_anchor = qualified_anchor(x, {"sacrum": ref["part"] == 3}, cfg13)
    audit, quantities = audit_probability(pred, built["S0"], ref, g0, factor, cfg, x, reference_anchor)
    result, events = score_held(sid, pred, built, ref, x, cfg13, archive, refs["R2_fixed_index"],
                                v8, params24, truth, instances, quantities)
    native24 = v24_case["reps"]["R2"]["native"]
    s0 = result["S0"]
    assert all(s0[k] == native24[k] for k in ("oracle", "qualified", "unclustered", "mixed"))
    assert s0["reasons"] == native24["attributes"]["unclustered"]["routes"]
    assert s0["fixed"] == v24_case["reps"]["R2"]["fixed"]
    np.testing.assert_array_equal(s0["semantic"]["confusion"], v24_case["reps"]["R2"]["semantic"]["confusion"])
    cohort = plan["cases"][sid]["cohort"]
    rows = [{**r, "cohort": cohort, "fold": stage} for r in events]
    events_file = out/"evaluator"/f"{sid}-events.csv"
    if rows:
        events_file.parent.mkdir(parents=True, exist_ok=True)
        write_csv(events_file, rows)
    evaluator_path = out/"evaluator"/f"{sid}.npz"
    eval_sha = emit(evaluator_path, **ref, instance=truth, original_oracle=refs["R2_oracle"],
                    fixed_index=refs["R2_fixed_index"], **quantities)
    receipt(evaluator_path.with_suffix(".json"), {
        "sid": sid, "cohort": cohort, "stage": stage, "scores": result, "probability_audit": audit,
        "choices": chosen, "actor_sha256": digest, "sha256": eval_sha,
        "probability_fields": list(quantities), "events": len(events), "seconds": perf_counter() - started,
        "job": os.environ.get("SLURM_JOB_ID"),
    })
    print(sid, {k: (r["oracle"], r["gain"], r["damage"], r["sacrum_consumed"]) for k, r in result.items()}, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("action", choices=("lock", "fit", "select", "held"))
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--shard", type=int, default=0)
    a = p.parse_args()
    cfg = read_json(PROTOCOL)
    _, v17, plan = inputs(a.root, V18)
    lock(a.out, a.root/V24_DIR)
    if a.action == "lock":
        lineage(a.root, a.out, v17, plan)
    elif a.action == "fit":
        sealed(a.out/"lineage.json")
        for stage in FOLDS[a.shard::a.workers]:
            fit_fold(a.root, a.out, v17, plan, stage, cfg)
    elif a.action == "select":
        select(a.out, cfg, plan)
    else:
        choice = sealed(a.out/"selection.json")
        check(a.out/"protocol_lock.json", choice["lock"])
        for sid in sorted(plan["cases"])[a.shard::a.workers]:
            held_case(a.root, a.out, v17, plan, sid, cfg, choice)


if __name__ == "__main__":
    main()
