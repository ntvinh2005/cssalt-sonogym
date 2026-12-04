"""Audit sealed inputs and construct masked, echo-linked Model B V2 supervision."""

import argparse
from collections import Counter, defaultdict
import csv
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
import torch

from run_stage1_confirmation import file_sha256, read_json, read_jsonl, validate_seal, write_json, write_seal
from .stage1_landmark_ct import PROTOCOL as BASE_PROTOCOL
from .stage1_landmark_model_a import validate_dependencies
from .stage1_landmark_model_b import POSITIVE, PointLandmarks, target_candidates
from .stage1_landmark_observability import LEVEL_CODES
from .stage1_multilane_clouds import read_cloud

PROTOCOL = Path("experiments/multi_anatomy/stage1_model_b_v2/protocol.json")
PARTS = ("TP", "SAP", "SP")
LEVELS = ("L4", "L5")
SIDES = ("L", "R", "M")
TOP_K = (1, 5, 10, 20)


def identity(name):
    level, part, *side = name.split("_")
    return PARTS.index(part), LEVELS.index(level), SIDES.index(side[0] if side else "M")


def audit_sources(source, prior):
    dependencies = source / "model_a_dependencies.json"
    obs = source / "observability.json"
    old = source / "model_b/frozen.json"
    for path in (dependencies, obs, old, source / "annotation_review.json",
                 source / "model_b_gate.json", source / "held_out_predictions.json",
                 source / "held_out_evaluation.json", source / "model_a_data/protocol.json"):
        validate_seal(path)
    refs, deps, model = read_json(obs), read_json(dependencies), read_json(old)
    base = read_json(BASE_PROTOCOL)
    role = {name: base[name] for name in ("training", "calibration", "evaluation")}
    if deps["model_b_partition"] != role or model["train_anatomies"] != role["training"] or (
            model["selection_and_calibration"] != role["calibration"] or model["eval_anatomies"] != role["evaluation"]):
        raise ValueError("Model A/B dependency partitions disagree")
    source_path = source / "model_b/checkpoint.pt"
    if (file_sha256(source_path) != model["checkpoint_sha256"]
            or refs["model_a_manifest_sha256"] != file_sha256(dependencies)
            or refs["review_sha256"] != file_sha256(source / "annotation_review.json")
            or deps["input_protocol_sha256"] != file_sha256(source / "model_a_data/protocol.json")):
        raise ValueError("B1 or reference seals disagree")
    review = read_json(source / "annotation_review.json")
    audited = {}
    for session, entry in deps["sessions"].items():
        anatomy = entry["anatomy"]
        public = Path(entry["inference_public"])
        if (anatomy not in set().union(*map(set, role.values()))
                or public != prior / "matched/acquisitions" / f"{session}_raster/public"):
            raise ValueError("Unexpected acquisition source")
        actor = source / "actor" / session / "actor.json"
        manifest = Path(entry["checkpoint_manifest"])
        if source / "model_a" not in manifest.parents:
            raise ValueError("Unexpected checkpoint path")
        for sealed in (actor, manifest):
            validate_seal(sealed)
        data, fit = read_json(actor), read_json(manifest)
        validate_dependencies(set(role["training"]) - {anatomy}, fit, anatomy)
        annotation = source / "annotations" / f"{anatomy}.json"
        if (validate_seal(annotation) != review["sources"][anatomy]["annotation_sha256"]
                or file_sha256(actor) != entry["actor_sha256"]
                or data["model_seal_sha256"] != file_sha256(manifest)
                or fit["training_side_sessions_by_role"] != entry["fitting_selection_and_calibration"]
                or file_sha256(manifest.parent / "checkpoint.pt") != entry["checkpoint_sha256"]
                or fit["checkpoint_sha256"] != entry["checkpoint_sha256"]
                or data["checkpoint_sha256"] != entry["checkpoint_sha256"]
                or data["anatomy"] != anatomy or data["held_out"] != session
                or file_sha256(actor.parent / "A_fused.npz") != data["files"]["A_fused.npz"]
                or file_sha256(public / "frames.jsonl") != data["public_frames_sha256"]):
            raise ValueError(f"{session}: inputs do not match frozen manifests")
        oracle_dir = prior / "matched/clouds" / session / "evaluator"
        oracle_receipt = oracle_dir / "metrics.json"
        reference = read_json(oracle_receipt)
        if reference["reference_asset_sha256"] != read_json(annotation)["simulator_label_sha256"]:
            raise ValueError(f"{session}: evaluator asset differs from reviewed CT")
        audited[session] = {**entry, "source_role": next(r for r,v in role.items() if anatomy in v),
                            "cloud_sha256": data["files"]["A_fused.npz"],
                            "annotation_sha256": file_sha256(annotation),
                            "r2_sha256": file_sha256(oracle_dir / "R2_raw.npz"),
                            "r2_metrics_sha256": file_sha256(oracle_receipt)}
    if set(audited) != {row["session"] for row in refs["rows"]}:
        raise ValueError("Unmatched sessions in observability audit")
    return {"sessions": audited, "partition": role, "B1_checkpoint_sha256": model["checkpoint_sha256"],
            "B1_prediction_sha256": file_sha256(source / "held_out_predictions.json"),
            "observability_sha256": file_sha256(obs), "model_a_dependencies_sha256": file_sha256(dependencies),
            "medical_reference_sha256": file_sha256(Path("docs/research/MBB_POC_MEDICAL_TECHNICAL_REFERENCE_v1.0.md"))}


def public_cloud(source, entry, session):
    path = source / "actor" / session / "A_fused.npz"
    if file_sha256(path) != entry["cloud_sha256"]:
        raise ValueError(f"{session}: measured cloud changed")
    cloud = read_cloud(path)
    public = Path(entry["inference_public"])
    home = np.asarray(read_jsonl(public / "frames.jsonl")[0]["calibrated_contact_robot_base_mm"])
    return cloud, (cloud["xyz_mm"] - home).astype(np.float32), home


def exact_ray_level(cloud, r2):
    if not len(r2["frame"]):
        return np.full(len(cloud["frame"]),-1,dtype=int)
    width = 256
    code = r2["frame"].astype(np.int64) * width + r2["pixel_col"]
    if len(np.unique(code)) != len(code):
        raise ValueError("R2 must contain one qualified interface per ray")
    sorted_idx = np.argsort(code)
    query = cloud["frame"].astype(np.int64) * width + cloud["pixel_col"]
    index = np.searchsorted(code[sorted_idx], query)
    row = sorted_idx[np.minimum(index, len(code) - 1)]
    known = (code[row] == query) & (abs(r2["pixel_row"][row].astype(int) - cloud["pixel_row"]) <= 3)
    return np.where(known, r2["level"][row], -1)


def make_supervision(rows, cloud, oracle, names):
    base = read_json(BASE_PROTOCOL)
    n = len(cloud["xyz_mm"])
    ray = exact_ray_level(cloud, oracle)
    level = np.full(n, -1, dtype=np.int8)
    for i, name in enumerate(LEVELS):
        level[ray == LEVEL_CODES[name]] = i
    part_side = np.full((n, 2), -1, dtype=np.int8)
    assignments = np.zeros(n, dtype=np.int16)
    targets = np.zeros((n + 1, len(names)), np.float32)
    details = {}
    for row in rows:
        name = row["landmark"]
        state, candidates, weights = target_candidates(row, cloud, oracle, base)
        part, vertebra, side = identity(name)
        strong = candidates[level[candidates] == vertebra]
        part_side[strong] = (part, side)
        assignments[strong] += 1
        if name in names and state >= 0:
            col = names.index(name)
            if state == POSITIVE:
                targets[candidates, col] = weights
            else:
                targets[-1, col] = 1
        details[name] = {"state": int(state), "candidate_count": len(candidates), "part_points": len(strong),
                         "observability": row["observability"], "part": PARTS[part],
                         "r2_distinct_frames": row.get("geometric_support", {}).get("R2", {}).get("distinct_frames", 0)}
    part_side[assignments != 1] = -1
    return targets, np.column_stack((part_side[:,0], level, part_side[:,1])), details, ray


def grouped_rows(source):
    rows = defaultdict(list)
    for row in read_json(source / "observability.json")["rows"]:
        rows[row["session"]].append(row)
    return rows


def prepare(source, prior, out):
    provenance = audit_sources(source, prior)
    cfg = read_json(PROTOCOL)
    if provenance["medical_reference_sha256"] != read_json(BASE_PROTOCOL)["medical_reference_sha256"]:
        raise ValueError("Medical technical reference changed")
    role_rows = defaultdict(dict)
    names = read_json(source / "model_b/frozen.json")["eligible"]
    out.mkdir(parents=True, exist_ok=True)
    data = out / "supervision"
    data.mkdir(exist_ok=True)
    for session, rows in grouped_rows(source).items():
        entry = provenance["sessions"][session]
        if entry["source_role"] == "evaluation":
            continue
        cloud, _, _ = public_cloud(source, entry, session)
        oracle = read_cloud(prior / "matched/clouds" / session / "evaluator/R2_raw.npz")
        targets, labels, details, _ = make_supervision(rows, cloud, oracle, names)
        path = data / f"{session}.npz"
        np.savez_compressed(path, targets=targets, labels=labels)
        role_rows[entry["source_role"]][session] = {
            "anatomy": entry["anatomy"], "regions": details, "points": len(labels),
            "masked_part_points": int((labels[:,0] < 0).sum()),
            "part_points": {part:int((labels[:,0] == i).sum()) for i,part in enumerate(PARTS)},
            "level_points": {level:int((labels[:,1] == i).sum()) for i,level in enumerate(LEVELS)},
            "side_points": {side:int((labels[:,2] == i).sum()) for i,side in enumerate(SIDES)},
            "supervision_sha256": file_sha256(path),
        }
    stats = {}
    for role, records in role_rows.items():
        stats[role] = {part: {"anatomies": sorted({r["anatomy"] for r in records.values() if r["part_points"][part]}),
                              "regions": sum(d["part"] == part and d["part_points"] > 0
                                             for r in records.values() for d in r["regions"].values()),
                              "points": sum(r["part_points"][part] for r in records.values())} for part in PARTS}
    target = out / "input_audit.json"
    write_json(target, {**provenance, "configuration_sha256": file_sha256(PROTOCOL), "landmarks": names,
                        "rule": "reviewed observable cap with target_candidates plus same-ray qualified same-level R2. "
                                "Level-only evidence includes same-ray L4/L5 elsewhere; part/side outside caps are ignored.",
                        "roles": role_rows, "part_counts": stats})
    write_seal(target)
    print("Supervision", stats, flush=True)


def rank_landmark(probabilities, candidates, xyz, top, old_accepted, row, ray, labels, eligibility):
    rank = None
    if len(candidates):
        order = np.argsort(-probabilities[:-1], kind="stable")
        rank = int(np.flatnonzero(np.isin(order, candidates))[0]) + 1
    distance = None if not row["annotation_reviewed"] else float(np.linalg.norm(xyz[top] - row["reference_base_mm"]))
    expected = identity(row["landmark"])
    level = ray[top]
    state = row["observability"]
    flags = {
        "annotation_uncertainty": state == "ANNOTATION_UNCERTAIN",
        "insufficient_observation": state not in ("ANNOTATION_UNCERTAIN", "OBSERVED_SUPPORTED"),
        "model_a_candidate_missing": state == "OBSERVED_SUPPORTED" and not len(candidates),
        "ranking_failure": rank is not None and rank > 1,
        "confidence_failure": rank == 1 and not old_accepted,
        "wrong_level": None if level < 0 else bool(level != LEVEL_CODES[LEVELS[expected[1]]]),
        "wrong_part": None if labels[top,0] < 0 else bool(labels[top,0] != expected[0]),
        "wrong_laterality": None if labels[top,2] < 0 else bool(labels[top,2] != expected[2]),
    }
    return {"top_index": int(top), "best_eligible_rank": rank,
            "retrieval": {str(k): rank is not None and rank <= k for k in TOP_K},
            "top_anchor_distance_mm": distance, "none": float(probabilities[-1]),
            "supported": state == "OBSERVED_SUPPORTED", "eligible_candidates": len(candidates),
            "trained_identity": bool(eligibility), "accepted": bool(old_accepted), **flags}


def diagnose(source, prior, out):
    audit_file = out / "input_audit.json"
    validate_seal(audit_file)
    audit = read_json(audit_file)
    old = read_json(source / "model_b/frozen.json")
    old_calls = read_json(source / "held_out_predictions.json")["sessions"]
    names = old["eligible"]
    model = PointLandmarks(len(names))
    model.load_state_dict(torch.load(source / "model_b/checkpoint.pt", weights_only=True, map_location="cpu"))
    model.eval()
    results, shifts = [], defaultdict(dict)
    for session, rows in grouped_rows(source).items():
        entry = audit["sessions"][session]
        cloud, xyz, _ = public_cloud(source, entry, session)
        oracle = read_cloud(prior / "matched/clouds" / session / "evaluator/R2_raw.npz")
        _, labels, _, ray = make_supervision(rows, cloud, oracle, names)
        tree = cKDTree(xyz)
        translations = read_json(PROTOCOL)["diagnostic_translations_mm"] if entry["source_role"] == "evaluation" else [[0,0,0]]
        for shift in translations:
            with torch.inference_mode():
                prob = model(torch.from_numpy((xyz + np.array(shift)).astype(np.float32))).softmax(0).numpy()
            for row in rows:
                key = row["landmark"]
                _, candidates, _ = target_candidates(row, cloud, oracle, read_json(BASE_PROTOCOL))
                record = {"observability": row["observability"], "anatomy": entry["anatomy"],
                          "session": session, "role": entry["source_role"], "landmark": key}
                if key not in names:
                    if shift == [0,0,0]:
                        results.append({**record, "eligible_candidates": len(candidates), "trained_identity": False})
                    continue
                col = names.index(key)
                top = int(prob[:-1,col].argmax())
                confidence = float(prob[tree.query_ball_point(xyz[top],3.),col].sum())
                accepted = confidence >= old["threshold"] and confidence > prob[-1,col]
                values = rank_landmark(prob[:,col], candidates, cloud["xyz_mm"], top, accepted, row, ray, labels, True)
                output = {**record, **values, "confidence": confidence}
                if shift == [0,0,0]:
                    archived = old_calls.get(session, {}).get("B1", {}).get(key)
                    if archived is not None and (archived["accepted"] != accepted or
                            archived["accepted"] and archived["cloud_index"] != top):
                        raise ValueError("B1 historical inference did not reproduce")
                    results.append(output)
                if entry["source_role"] == "evaluation":
                    shifts[str(shift)][f"{session}/{key}"] = output
    result = out / "baseline_diagnosis.json"
    write_json(result, {"rows": results, "translations": shifts, "source_checkpoint":old["checkpoint_sha256"],
                        "ranking": "point probability descending, stable tie handling; NONE excluded from point ranking"})
    write_seal(result)
    with (out / "baseline_diagnosis.csv").open("w",newline="") as stream:
        fields=sorted({key for row in results for key in row})
        writer=csv.DictWriter(stream,fieldnames=fields)
        writer.writeheader()
        writer.writerows(results)
    for role in ("calibration","evaluation"):
        matched=[row for row in results if row["role"]==role and row.get("best_eligible_rank") is not None]
        print("B1",role,len(matched),dict(Counter(row["best_eligible_rank"] for row in matched)),flush=True)


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("step",choices=("prepare","diagnose"))
    for name in ("source","prior","out"):
        p.add_argument(name,type=Path)
    args=p.parse_args()
    {"prepare":prepare,"diagnose":diagnose}[args.step](args.source,args.prior,args.out)
