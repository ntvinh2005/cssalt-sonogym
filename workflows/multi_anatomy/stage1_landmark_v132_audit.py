"""Audit five anatomical tracks using archived evaluator evidence."""

import argparse
from collections import Counter
from itertools import combinations
from pathlib import Path

import nibabel as nib
import numpy as np
import yaml

from run_stage1_confirmation import file_sha256, read_json, read_jsonl, validate_seal
from .stage1_landmark_v5_data import anatomy_geometry, sample_semantic, side_labels
from .stage1_landmark_v6_data import LUMBAR, V5CFG, check, sealed
from .stage1_landmark_v81_data import receipt
from .stage1_landmark_v82 import paths as history_paths
from .stage1_landmark_v9_evaluate import score_prediction
from .stage1_landmark_v92_evaluate import npz
from .stage1_landmark_v13_data import reference_data, roles, source
from .stage1_landmark_v131_data import scenes
from .stage1_multilane_clouds import read_cloud
from .stage1_multilane_evaluate import SPACING

TRACKS = {"TP-A": "TP_L", "TP-B": "TP_R", "SAP-A": "SAP_L", "SAP-B": "SAP_R", "SP": "SP"}
SUBREGION = np.array([-1, -1, -1, -1, 2, 0, 1, -1])
PARTS = ("TP", "SAP", "SP")
SOURCE_STAGES = {
    "native_voxels": "native_subregion_voxels_in_processed_owner",
    "first_visible_rays": "first_visible_rays_with_source_part",
    "qualified_echo_rays": "qualified_echo_rays_with_source_part",
    "model_a_measured_vertices": "measured_fused_vertices_on_qualified_source_part_rays",
}


def sources(root, source_root, sid, role, reference):
    public = Path(reference["public_acquisition"])
    session = public.parent.name
    case = source_root/"cases"/sid
    if not case.exists():
        data = root/"stage1-model-b-v8-1-20261206/dataset"
        if reference["role"] == "new_training":
            # V8.2 kept the expanded references and public reconstruction lineage.
            # Original acquisition and subregion evidence remain under V8.1.
            inventory = sealed(data/"anatomy_inventory.json")["anatomies"][sid]
            sim = Path(inventory["processed_labels"])
            check(sim, inventory["processed_labels_sha256"])
            seg = data/"privileged/ct_semantic"/f"{sid}.nii.gz"
            echo = data/"privileged/echo"/sid
            transfer = sealed(data/"privileged/references"/f"{sid}.json")
            check(seg, transfer["subregion_sha256"])
            if "echo_r2_sha256" in transfer:
                check(echo/"R2_raw.npz", transfer["echo_r2_sha256"])
            for name, field in (("R1", "first_visible_rays"), ("R2", "echo_rays")):
                counts = Counter(read_cloud(echo/f"{name}_raw.npz")["level"])
                if any(counts[int(code)] != n for code, n in transfer[field].items()):
                    raise ValueError(f"{sid}: archived {name} counts differ from the reference receipt")
        else:
            _, _, sim, seg, _, echo, _ = history_paths(root/"stage1-model-b-v8-2-20261206", sid)
        schedules = [data/"prepared/schedule"/session/"actor_capture.yaml",
                     *public.parents[2].glob(f"*/schedule/{session}/actor_capture.yaml")]
        schedule = next((path for path in schedules if path.exists()), None)
        if schedule is not None:
            validate_seal(schedule)
        return sim, seg, echo, schedule, None

    preparation = sealed(case/"preparation.json")
    inventory = case/"anatomy_inventory.json"
    check(inventory, preparation["files"]["anatomy_inventory.json"])
    record = sealed(inventory)["anatomies"][sid]
    sim = Path(record["processed_labels"])
    check(sim, record["processed_labels_sha256"])
    stage = "held" if role == "retrospective" else role
    study_path = source_root/"privileged"/stage/"studies"/f"{sid}.json"
    study = sealed(study_path)
    echo = case/"privileged/echo"/sid
    check(echo/"metrics.json", study["echo_metrics_sha256"])
    seg = case/"privileged/ct_semantic"/f"{sid}.nii.gz"
    check(seg.with_suffix("").with_suffix(".json"), study["subregion_checkpoint_receipt_sha256"])
    transfer = sealed(Path(study["references_path"]).with_suffix(".json"))
    check(seg, transfer["subregion_sha256"])
    schedule = case/"prepared/schedule"/session/"actor_capture.yaml"
    check(schedule, preparation["files"][str(schedule.relative_to(case))])
    return sim, seg, echo, schedule, (study["identity_observability_diagnostic"], file_sha256(study_path))


def track_codes(subregion, owner, voxel, affine, midline):
    part = SUBREGION[subregion]
    data = {"label": part, "level": owner, "owner_ijk": voxel}
    side_labels(data, affine, midline, V5CFG["boundary_side_deadband_mm"])
    track = np.where(part == 2, 4, part*2 + data["side"])
    valid = np.isin(owner, LUMBAR) & (part >= 0) & (data["side"] >= 0)
    return np.where(valid, (32-owner.astype(int) - 1)*5 + track, -1)


def scene_voxels(sim_path, seg_path):
    sim, seg = nib.load(sim_path), nib.load(seg_path)
    volume, native = (np.asarray(image.dataobj, dtype=np.uint8) for image in (sim, seg))
    _, midline = anatomy_geometry(volume, sim.affine)
    subregion = np.argwhere(np.isin(native, (4, 5, 6)))
    projected = np.rint(nib.affines.apply_affine(np.linalg.solve(sim.affine, seg.affine), subregion)).astype(int)
    inside = ((projected >= 0) & (projected < volume.shape)).all(axis=1)
    indices = projected[inside]
    code = track_codes(native[tuple(subregion[inside].T)], volume[tuple(indices.T)], indices, sim.affine, midline)
    return sim.affine, np.linalg.inv(seg.affine), volume, native, midline, indices, code


def native_counts(track_code):
    return np.bincount(track_code[track_code >= 0], minlength=25)


def existing_echo_stages(echo, metadata, scene, transfer):
    affine, inv_seg, volume, native, midline, _, track_code = scene
    result = {"native_voxels": native_counts(track_code)}
    translation = np.asarray(metadata["native_to_base_translation_mm"])
    rotation = np.asarray(metadata["native_to_base_rotation"])
    for name, key in (("R1", "first_visible_rays"), ("R2", "qualified_echo_rays")):
        path = echo/f"{name}_raw.npz"
        if not path.exists():
            result[key] = None
            if name == "R2":
                result["model_a_measured_vertices"] = None
            continue
        raw = read_cloud(path)
        vox = np.floor((raw["xyz_mm"] - translation) @ rotation / SPACING).astype(int)
        inside = ((vox >= 0) & (vox < volume.shape)).all(axis=1)
        inside &= volume[tuple(vox.clip(0, np.asarray(volume.shape)-1).T)] == raw["level"]
        sem = sample_semantic(vox, affine, native, inv_seg)
        labels = track_codes(sem, raw["level"], vox, affine, midline)
        labels[~inside] = -1
        result[key] = native_counts(labels)
        if name == "R2":
            idx = np.asarray(transfer.get("r2_index", ()), dtype=int)
            valid = (idx >= 0) & (idx < len(labels))
            result["model_a_measured_vertices"] = native_counts(labels[idx[valid]]) if len(idx) else None
    return result


def planned_mask(voxels, waypoints):
    """Test nominal raster strips in the processed native surface plane."""
    if not len(waypoints) or not len(voxels):
        return np.zeros(len(waypoints), dtype=bool)
    target = np.asarray(waypoints, dtype=float)
    delta = (voxels[:, None, (0, 2)] + .5 - target[None, :, :2])*SPACING
    direction = np.stack([np.cos(target[:, 2]), np.sin(target[:, 2])], axis=-1)
    along = np.sum(delta*direction, axis=2)
    cross = np.sum(delta*np.column_stack([-direction[:, 1], direction[:, 0]]), axis=2)
    voxel_half_diagonal = SPACING*np.sqrt(2)/2
    return ((abs(along) <= 37.5 + voxel_half_diagonal) &
            (abs(cross) <= voxel_half_diagonal)).any(axis=0)


def valid_mask(voxels, translation, rotation, origins, basis):
    """Test source voxels against archived pose and beam aperture."""
    if not len(origins) or not len(voxels):
        return np.zeros(len(origins), dtype=bool)
    base = (voxels + .5)*SPACING @ rotation.T + translation
    extent = SPACING*np.sqrt(3)/2
    local = [base @ basis[:, :, d].T - np.sum(origins*basis[:, :, d], axis=1)
             for d in range(3)]
    return ((np.abs(local[0]) <= 37.5 + extent) & (np.abs(local[1]) <= extent) &
            (local[2] >= -extent) & (local[2] <= 99.5 + extent)).any(axis=0)


def acquisitions(row, echo, schedule):
    public = Path(row["public_acquisition"])
    frames_path = public/"frames.jsonl"
    check(frames_path, row["acquisition_receipt"]["public_frames_sha256"])
    meta = read_json(echo/"metrics.json")
    seq = set(r["frame"] for r in meta["frames"])
    frames = [r for r in read_jsonl(frames_path) if r["frame_sequence"] in seq]
    if len(frames) != len(seq) or any(not all(r[k] for k in ("contact_ok", "workspace_ok", "image_valid"))
                                     for r in frames):
        raise ValueError("Archived echo frames and synchronized acquisition disagree")
    capture = public.parent
    plan_path = schedule if schedule is not None else capture/"raster_commands.jsonl"
    summary_path = capture/"summary.json"
    summary = read_json(summary_path)
    commands = yaml.safe_load(schedule.read_text())["raster"]["waypoints"] if schedule else (
        read_jsonl(plan_path) if plan_path.exists() else [])
    complete = (len(commands) == summary["planned_raster_samples"]
                and len({row["id"] for row in commands}) == len(commands))
    plan = [r["target"] for r in commands if not r.get("static_skip_reason")] if complete else None
    sources = {"recorded_frames_sha256": file_sha256(frames_path), "summary_sha256": file_sha256(summary_path),
               "echo_metrics_sha256": file_sha256(echo/"metrics.json"),
               "plan_sha256": file_sha256(plan_path) if plan_path.exists() else None}
    counts = {"archived_valid_frames": len(frames), "planned_commands": summary["planned_raster_samples"],
              "archived_plan_complete": complete,
              "planned_admissible_commands": None if plan is None else len(plan)}
    origins = np.array([r["calibrated_image_origin_robot_base_mm"] for r in frames])
    basis = np.array([r["actor_base_to_ee_rotation_columns"] for r in frames])
    return meta, plan, origins, basis, counts, sources


def direct_acquisition_stages(scene, acquisition):
    meta, plan, origins, basis, _, _ = acquisition
    rotation = np.asarray(meta["native_to_base_rotation"])
    translation = np.asarray(meta["native_to_base_translation_mm"])
    *_, voxels, code = scene
    planned, valid = [], []
    for k in range(25):
        pts = np.unique(voxels[code == k], axis=0)
        planned.append(None if plan is None else int(planned_mask(pts, plan).sum()))
        valid.append(int(valid_mask(pts, translation, rotation, origins, basis).sum()))
    return {"planned_admissible_footprint_frames": planned, "valid_beam_intersection_frames": valid}


def reason(stages, match):
    """Trace the first unsupported transition while leaving upstream uncertainty explicit."""
    stages_by_cause = {
        "native_voxels": "no_distinct_native_source_part",
        "planned_admissible_footprint_frames": "outside_admissible_planned_footprint",
        "valid_beam_intersection_frames": "no_valid_acquisition_intersection",
        "first_visible_rays": "no_first_visible_source_part_return",
        "qualified_echo_rays": "no_qualified_source_part_echo",
        "model_a_measured_vertices": "no_corresponding_model_a_reconstruction",
        "qualified_reference_vertices": "no_qualified_reference_support",
    }
    first_missing = None
    for key in reversed(stages_by_cause):
        if stages[key]:
            break
        if stages[key] == 0:
            first_missing = key
    if first_missing is not None:
        return stages_by_cause[first_missing]
    if not match["eligible"]:
        return "sparse_qualified_reference" if stages["qualified_reference_vertices"] else "unknown_source_observability"
    if match["matched"]:
        return "recovered_cluster"
    if not match["correct_semantic_vertices"]:
        return "missing_semantic_recognition"
    return "instance_recovery_below_v8_threshold"


def cluster_records(predictions, ref):
    matches = {}
    for arm, prediction in predictions.items():
        score = score_prediction(prediction["membership"], prediction["semantic"], ref["truth"], ref["references"])
        groups = score["clusters"]
        pure = Counter(q["dominant"] for q in groups if not q["unresolved"])
        matches[arm] = {}
        for row in score["references"]:
            identity = row["identity"]
            index = row["matched_cluster"]
            matches[arm][identity] = {
                "eligible": row["eligible"], "correct_semantic_vertices": row["semantic_points"],
                "matched": index is not None if row["eligible"] else None,
                "matched_75": row["recovered_75"] if row["eligible"] else None,
                "cluster_id": groups[index]["instance_id"] if index is not None else None,
                "fragment_count": len(row["fragments"]), "duplicate_pure_clusters": max(0, pure[identity]-1),
            }
    return matches


def coverage_summary(cases):
    levels = [row for case in cases.values() for row in case["levels"].values()]
    histograms = {}
    stage_names = list(next(iter(levels[0]["tracks"].values()))["stages"])
    metrics = {name: lambda t, name=name: t["stages"][name] for name in stage_names}
    arms = sorted({a for row in levels for track in row["tracks"].values() for a in track["clusters"]})
    for arm in arms:
        metrics[f"strict_{arm}"] = lambda t, arm=arm: t["clusters"].get(arm, {}).get("matched")
    if any(track.get("numbered") is not None for row in levels for track in row["tracks"].values()):
        metrics["selected_correctly_numbered"] = lambda t: (t["numbered"] or {}).get("correct")
    for name, count in metrics.items():
        known_hits = [sum(bool(count(t)) for t in row["tracks"].values()) for row in levels]
        unknown = [sum(count(t) is None for t in row["tracks"].values()) for row in levels]
        histogram = {str(k): known_hits.count(k) for k in range(6)}
        histograms[name] = {"available_track_histogram": histogram, "unknown_tracks": sum(unknown),
                            "levels_with_unknown_tracks": sum(k > 0 for k in unknown),
                            "levels_with_at_least_3_verified": sum(k >= 3 for k in known_hits),
                            "levels_with_4_verified": known_hits.count(4),
                            "levels_with_at_most_3_verified": sum(k <= 3 for k in known_hits),
                            "levels_with_zero_verified": known_hits.count(0),
                            "levels_with_zero_verified_and_no_unknown_stage_values":
                                sum(k == 0 and u == 0 for k, u in zip(known_hits, unknown, strict=True))}
    families = {"TP": ("TP-A", "TP-B"), "SAP": ("SAP-A", "SAP-B"), "SP": ("SP",)}
    failures = {p: np.array([not any(r["tracks"][t]["stages"]["qualified_reference_vertices"] for t in tracks)
                              for r in levels]) for p, tracks in families.items()}
    pair_failures = {"-".join((a, b)): {"neither_family_has_qualified_vertices": int((failures[a]&failures[b]).sum()),
                                        "first_family_missing": int(failures[a].sum()),
                                        "second_family_missing": int(failures[b].sum())}
                     for a, b in combinations(families, 2)}
    boundaries = {f"L{k}": {stage: sum(bool(count(t)) for row in cases.values()
                                       for t in row["levels"][str(k)]["tracks"].values())
                            for stage, count in metrics.items()} for k in (1, 5)}
    return {"expected_levels": len(levels), "expected_track_slots": len(levels)*5, "histograms": histograms,
            "reason_counts": Counter(t["primary_reason"] for l in levels for t in l["tracks"].values()),
            "family_failure_overlap": pair_failures,
            "boundary_detected_tracks": boundaries,
            "fragmented_levels": {arm: sum(any(t["clusters"].get(arm, {}).get("fragment_count", 0) > 1
                                               for t in l["tracks"].values()) for l in levels) for arm in arms},
            "duplicate_levels": {arm: sum(any(t["clusters"].get(arm, {}).get("duplicate_pure_clusters", 0) > 0
                                               for t in l["tracks"].values()) for l in levels) for arm in arms}}


def case_audit(root, role, sid, row, predictions, args, labels=None):
    ref = reference_data(args)
    sim, seg, echo, schedule, study = sources(root, args[0], sid, role, row)
    native, study_hash = study if study is not None else (None, None)
    acq = acquisitions(row, echo, schedule)
    scene = scene_voxels(sim, seg)
    direct = direct_acquisition_stages(scene, acq)
    source_stages = existing_echo_stages(echo, acq[0], scene, npz(Path(ref["reference_path"]))) if native is None else None
    ref_count = {q["identity"]: len(q["vertices"]) for q in ref["references"]}
    pred = cluster_records(predictions, ref)
    levels = {}
    for level in range(1, 6):
        tracks = {}
        for kind, track in enumerate(TRACKS):
            identity = f"L{level}_{TRACKS[track]}"
            i = (level-1)*5+kind
            stages = {}
            for k, field in SOURCE_STAGES.items():
                values = source_stages[k] if source_stages is not None else None
                value = (values[i] if values is not None else None) if native is None else native[field].get(identity, 0)
                stages[k] = None if value is None else int(value)
            stages = {"native_voxels": stages.pop("native_voxels"), **{k: v[i] for k, v in direct.items()},
                      **stages, "qualified_reference_vertices": ref_count.get(identity, 0)}
            blank = {"eligible": False, "correct_semantic_vertices": 0, "fragment_count": 0,
                     "duplicate_pure_clusters": 0, "cluster_id": None, "matched_75": None,
                     "matched": None}
            clusters = {arm: per_case.get(identity, blank) for arm, per_case in pred.items()}
            focus = "JH" if "JH" in clusters else "J0"
            selected_arm, selected_levels = labels if labels else (None, {})
            target = clusters.get(selected_arm, {}).get("cluster_id")
            numbered_level = selected_levels.get(target)
            tracks[track] = {"stages": stages, "primary_reason": reason(stages, clusters[focus]), "clusters": clusters,
                             "numbered": None if selected_arm is None else
                                 {"method_input": selected_arm, "matched_cluster": target,
                                  "level": numbered_level, "correct": None if target is None else numbered_level == level}}
        levels[str(level)] = {"tracks": tracks}
    lineage = {**acq[-1], "processed_labels_sha256": file_sha256(sim), "subregions_sha256": file_sha256(seg),
               "frozen_reference_sha256": ref["reference_sha256"], "measured_cloud_sha256": row["cloud_sha256"],
               "study_sha256": study_hash,
               "echo_attribution": "V10.1/V11.1 sealed identity ledger" if native else "reconstructed from V8.2 archived rays"}
    if native is None:
        for variant in ("R1", "R2"):
            ray_file = echo/f"{variant}_raw.npz"
            lineage[f"{variant}_raw_sha256"] = file_sha256(ray_file) if ray_file.exists() else None
    return {"levels": levels, "acquisition": acq[-2], "sources": lineage}


def audit(root, out, role):
    prior = root/"stage1-model-b-v13-1-20261207"
    registered = roles(source(root)[-1])[role]
    seal_dir = out
    # Reviewed numbering and retrospective references wait for an exact V13.2 seal.
    numbering = {}
    if role != "fitting" and (out/"actor_freeze.json").exists():
        permission = sealed(seal_dir/"actor_freeze.json")
        check(out/"selection.json", permission["selection_sha256"])
        choice = sealed(out/"selection.json")
        arm = choice["arm"]
        method = choice["method"]
        for sid in registered:
            path = out/"actor"/f"{sid}.json"
            check(path, permission["actors"][sid])
            result = sealed(path)[arm]["rules"][method]
            numbering[sid] = (arm, {c["id"]: c["level"] for c in result["clusters"]})
    if role == "retrospective" and set(numbering) != set(registered):
        raise PermissionError("Retrospective observability requires frozen V13.2 actor outputs and selection")
    cases = {}
    for sid, row, _, predictions, args in scenes(root, prior, role):
        cases[sid] = case_audit(root, role, sid, row, predictions, args, numbering.get(sid))
        print(role, sid, "evaluator evidence accounted", flush=True)
    assert set(cases) == set(registered)
    receipt(out/f"observability_{role}.json", {"role": role, "cases": cases, "summary": coverage_summary(cases),
             "provenance": {"side_convention": "A corresponds to qualified reference L, B to reference R",
                            "nominal_plan": "XZ footprint proxy of static-admissible target poses",
                            "valid_pose": "registered archived ultrasound plane versus source voxel support",
                            "source_zero": "zero archived supported evidence in this stage, not proven anatomy absent",
                            "source_unknown": "null indicates stage or qualified attribution unavailable",
                            "cluster_cause_input": "JH where available, J0 otherwise",
                            "clinical_validation": "NOT_ESTABLISHED"}})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("role", choices=("fitting", "calibration", "retrospective"))
    options = parser.parse_args()
    audit(options.root, options.out, options.role)
