"""Audit sealed robot predictions against the provisional L5 reference offline."""

import argparse
from collections import Counter
from itertools import combinations
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist
import torch
import yaml

from two_stage_navigation.acquisition_integrity import validate_actor_6dof_record
from two_stage_navigation.contracts import ultrasound_sha256
from two_stage_navigation.sonoanatomy_labels import right_level_masks
from two_stage_navigation.ultrasound_plane_geometry import sample_label_image
from workflows.mbb_direct_sonographic.localize import distinct_poses, region_distance
from workflows.mbb_direct_sonographic.prepare import digest, read_json, verify, write_json
from workflows.mbb_direct_target_learning.label_pilot import NEGATIVE, POSITIVE, label_frame
from workflows.mbb_target_guided.evaluate import csv_table
from workflows.mbb_target_guided.survey import CONVERSION, frozen_inputs
from workflows.mbb_target_training.data import pose_arrays, pose_distances
from workflows.mbb_target_training.evaluate import read_ledger
from workflows.mbb_target_training.models import TargetUNet, normalize, predict_image
from workflows.mbb_target_training.prospective import patient_to_base

from .live import ACTOR_FIELDS, BASE, M1_SHA, RULES_SHA, STAGE1_SHA, THRESHOLD
from .feasibility import EXPERIMENT, FEASIBILITY_FIELDS, protocol
from .native_live import MODE as NATIVE_MODE, EXPERIMENT as NATIVE_EXPERIMENT, protocol as native_protocol
from .review import LABELS, bmode, overlays, scale


def verify_actor(session):
    seal = session / "direct_target_actor.sha256"
    for line in seal.read_text().splitlines():
        sha, name = line.split()
        verify(session / name, sha)
    actor = read_json(session / "direct_target_actor.json")
    active = actor["mode"] in {"feasibility", NATIVE_MODE}
    fields = FEASIBILITY_FIELDS if active else ACTOR_FIELDS
    if (actor["threshold"] != THRESHOLD or actor["m1_sha256"] != M1_SHA
            or actor["actor_fields"] != list(fields)
            or actor["mode"] not in {"shadow", "autonomous", "feasibility", NATIVE_MODE}):
        raise ValueError("live output differs from frozen actor contract")
    if actor["mode"] == "shadow" and (actor["accepted"] or actor["planned_local"] or actor["source_for_local"] is not None
                                      or actor["verifier"] is not None or any(x["local"] for x in actor["frames"])):
        raise ValueError("shadow attempted localization or candidate-directed motion")
    if actor["stage1_provenance"] != "historical actor-visible cf7_00":
        raise ValueError("unexpected Stage 1 data origin")
    result = read_json(session / "actor_result.json")
    if result["stage1_sha256"] != STAGE1_SHA or result["frame_count"] != len(actor["frames"]):
        raise ValueError("acquisition and actor provenance differ")
    if active:
        context = session.parent / "context"
        load_protocol = native_protocol if actor["mode"] == NATIVE_MODE else protocol
        settings = load_protocol(context / "readiness.json")
        verify(context / "readiness.json", actor["readiness_sha256"])
        verify(context / "historical_readiness.json", settings["readiness_sha256"])
        expected = NATIVE_EXPERIMENT if actor["mode"] == NATIVE_MODE else EXPERIMENT
        if (actor["experiment"] != expected or actor["original_readiness_status"] != "NOT_READY"
                or result["seed"] not in settings["session_seeds"] or result["protocol_sha256"] != settings["scan_sha256"]
                or len(actor["local_commands_dispatched"]) > settings["local_attempt_budget"]
                or result["action_steps"] > settings["action_steps"]):
            raise ValueError("feasibility outputs departed from the frozen run")
    return actor, result


def verify_online_parity(images, scored, online_heat, checkpoint, t4):
    valid = np.array([r["image_valid"] for r in scored])
    if not valid.any():
        return {"checked": 0}
    torch.set_num_threads(2)
    verify(checkpoint, M1_SHA)
    model = TargetUNet(t4, False)
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True)["state"])
    model.eval()
    canonical = predict_image(model, normalize(images[valid]), "cpu", 8)
    logged = [r for r in scored if r["image_valid"]]
    live_score = np.array([r["confidence"] for r in logged])
    live_rc = np.array([r["row_col"] for r in logged])
    return {
        "checked": int(valid.sum()),
        "max_heatmap_abs_difference": float(np.max(np.abs(canonical["heatmaps"] - online_heat[valid]))),
        "max_confidence_abs_difference": float(np.max(np.abs(canonical["score"] - live_score))),
        "max_center_difference_mm": float(.5 * np.max(np.linalg.norm(canonical["rc"] - live_rc, axis=1))),
        "classification_changes": int(np.count_nonzero((canonical["score"] >= THRESHOLD) != (live_score >= THRESHOLD))),
    }


def evaluate(opts, *, actor_verifier=verify_actor):
    session = opts.robot
    actor, result = actor_verifier(session)
    frames = read_ledger(session / "public/frames.jsonl")
    with np.load(session / "public/ultrasound.npz", allow_pickle=False) as archive:
        images = archive["ultrasound"]
    with np.load(session / "direct_target_heatmaps.npz", allow_pickle=False) as archive:
        heatmaps = archive["heatmaps"]
    private = read_ledger(session / "privileged/full_pose_replay.jsonl")
    with np.load(session / "privileged/pixel_to_volume_coordinates.npz", allow_pickle=False) as archive:
        grids = archive["human_img_coords"]
    if not len(frames) == len(private) == len(images) == len(actor["frames"]) == len(heatmaps) == len(grids):
        raise ValueError("acquisition, image, heatmap and the offline geometry logs differ")
    config, historical, echo = frozen_inputs(BASE / "mbb_target_guided_acquisition_v1.json", opts.reference)
    verify(opts.labels, historical["label_map_sha256"])
    verify(BASE / "mbb_direct_sonographic_v2.json", RULES_SHA)
    rules = read_json(BASE / "mbb_direct_sonographic_v2.json")
    nii = nib.load(opts.labels)
    volume = np.asarray(nii.dataobj)
    semantics = nib.load(opts.semantics)
    if volume.shape != semantics.shape or not np.allclose(nii.affine, semantics.affine):
        raise ValueError("semantic labels use a different voxel lattice")
    masks = right_level_masks(np.asarray(semantics.dataobj), volume, nii.affine, "L5")
    bone = {int(x) for x, acoustic in yaml.safe_load(CONVERSION.read_text()).items() if acoustic == 13}
    with np.load(opts.reference / "reference.npz", allow_pickle=False) as data:
        core, envelope = data["annotation_core"], data["annotation_uncertainty_region"]
    tree, outer = cKDTree(core), cKDTree(envelope)
    core_index_mm = 1.5 * nib.affines.apply_affine(np.linalg.inv(nii.affine), core)
    context = (core, envelope, tree, bone, masks, echo, historical["pilot"])

    archived = [*read_json(opts.pool / "manifest.json")["frames"],
                *read_json(opts.historical)["frames"],
                *read_json(opts.prospective)["frames"]]
    historical_robot = getattr(opts, "prior_robot", None)
    identical_initial_scan = None
    if historical_robot:
        archived.extend(read_ledger(historical_robot / "public/frames.jsonl"))
        identical_initial_scan = (read_json(session / "waypoints.json") == read_json(historical_robot / "waypoints.json"))
        if actor["mode"] in {"feasibility", NATIVE_MODE} and not identical_initial_scan:
            raise ValueError("initial trajectory differs from the actor-visible shadow scan")
    hashes = {item["frame_sha256"] for item in archived}
    dist, angle = pose_distances(pose_arrays(frames), pose_arrays(archived))
    known_near = ((dist <= 2.) & (angle <= 1.)).any(axis=1)
    rows, assets, references, seen = [], [], [], set()
    latest_producer = -1
    for i, (public, record, pose, image, grid) in enumerate(zip(frames, actor["frames"], private, images, grids)):
        if (i != public["frame_sequence"] or i != pose["frame_sequence"]
                or ultrasound_sha256(image) != public["frame_sha256"]
                or any(record[key] != public[key] or pose[key] != public[key] for key in ("acquisition_id", "frame_sha256"))):
            raise ValueError("sealed acquisition sources are out of sync")
        valid = public["image_valid"]
        if valid:
            validate_actor_6dof_record(public)
            if (public["producer_sequence"] <= latest_producer
                    or not all(public[k] for k in ("contact_ok", "producer_advanced", "transition_valid"))):
                raise ValueError("a valid image was not an independent fresh producer event")
        latest_producer = max(latest_producer, public["producer_sequence"])
        key = public["frame_sha256"]
        novel = key not in hashes and key not in seen
        seen.add(key)
        raw = sample_label_image(volume=volume, coordinates_index=grid, width=image.shape[1], depth=image.shape[0])
        label, labels = label_frame(image, raw, grid, nii.affine, volume, public, pose, context) if valid else ({}, {})
        saved_masks = {k: labels.get(k, np.zeros(image.shape, dtype=bool))
                       for k in ("target_geometry_mask", "target_uncertainty_mask", "target_visibility_mask")}
        assets.append(saved_masks)
        rotation, offset = patient_to_base(public, pose)
        reference = core_index_mm @ rotation.T + offset
        references.append(reference)
        row = {**public, **label, **record, "novel_exact_image": novel,
               "known_2mm_1deg_pose": bool(known_near[i]), "core_center_distance_mm": None,
               "envelope_center_distance_mm": None, "region_min_core_distance_mm": None,
               "region_p95_core_distance_mm": None}
        if record["model_detected"]:
            point = np.asarray(record["center_robot_base_mm"])
            ras = nib.affines.apply_affine(nii.affine, ((point - offset) @ rotation) / 1.5)
            region = np.asarray(record["candidate_xyz_mm"])
            query = nib.affines.apply_affine(nii.affine, ((region - offset) @ rotation) / 1.5)
            distances = tree.query(query)[0]
            row.update(core_center_distance_mm=float(tree.query(ras)[0]),
                       envelope_center_distance_mm=float(outer.query(ras)[0]),
                       region_min_core_distance_mm=float(distances.min()),
                       region_p95_core_distance_mm=float(np.quantile(distances, .95)))
            echo_positions = np.argwhere(saved_masks["target_visibility_mask"])
            row["center_to_qualified_echo_mm"] = (float(echo["pixel_mm"] * np.linalg.norm(
                echo_positions - np.asarray(record["row_col"]), axis=1).min()) if len(echo_positions) else None)
        rows.append(row)

    spatially_comparable = [i for i, r in enumerate(rows) if r["direct_candidate"] and r["novel_exact_image"]]
    distinct = distinct_poses(frames, rules)
    potential_pairs = []
    for i, j in combinations(spatially_comparable, 2):
        if not distinct[i, j]:
            continue
        p, q = (np.asarray(rows[x]["candidate_xyz_mm"]) for x in (i, j))
        distance = region_distance(p, q)
        potential_pairs.append({"frames": [i, j], "bidirectional_p95_mm": distance,
                                "descriptively_within_2mm": distance <= rules["max_disagreement_mm"],
                                "offline_visibility": [rows[x].get("visibility") for x in (i, j)]})
    hit = [i for i, r in enumerate(rows) if r["model_detected"]]
    selected = (actor["verifier"]["support_frames"] if actor["accepted"] else [])
    final = None
    if selected:
        i = selected[0]
        rotation, offset = patient_to_base(frames[i], private[i])
        region = np.asarray(actor["verifier"]["region_xyz_mm"])
        raster = nib.affines.apply_affine(nii.affine, ((region - offset) @ rotation) / 1.5)
        distances = tree.query(raster)[0]
        center = np.median(region, axis=0)
        center_ras = nib.affines.apply_affine(nii.affine, ((center - offset) @ rotation) / 1.5)
        final = {"median_core_mm": float(np.median(distances)), "p90_core_mm": float(np.quantile(distances, .9)),
                 "coordinate_wise_median_robot_base_mm": center.tolist(),
                 "median_point_core_mm": float(tree.query(center_ras)[0]),
                 "median_point_envelope_mm": float(outer.query(center_ras)[0]),
                 "median_envelope_mm": float(np.median(outer.query(raster)[0])),
                 "region_extent_mm": actor["verifier"]["diameter_mm"],
                 "inter_view_mm": actor["verifier"]["max_disagreement_mm"]}

    info = {
        "mode": actor["mode"], "seed": result["seed"], "actor_prediction_seal_sha256": digest(session / "direct_target_actor.sha256"),
        "stage1": "REUSED_CF7_00_STAGE2_ONLY",
        "stage1_region": result["stage1_region"], "seed_source": result["protocol_sha256"],
        "planned_initial_waypoints": actor["planned_initial"], "attempted_waypoints": len(frames) + len(actor["failed_moves"]),
        "captured_images": len(frames), "valid_images": sum(r["image_valid"] for r in rows), "novel_images": sum(
            r["image_valid"] and r["novel_exact_image"] for r in rows),
        "valid_images_in_previously_sampled_pose_neighborhood": sum(
            r["image_valid"] and r["known_2mm_1deg_pose"] for r in rows),
        "model_detections": len(hit), "region_extent_eligible": len(spatially_comparable),
        "first_detection": hit[0] if hit else None, "detection_status_by_label": dict(Counter(rows[i]["visibility"] for i in hit)),
        "offline_visibility_counts": dict(Counter(r["visibility"] for r in rows if r["image_valid"])),
        "local_verification_frames": sum(r["local"] for r in rows), "verified_independent_views": len(selected),
        "diagnostic_distinct_pairs": potential_pairs, "accepted": actor["accepted"], "final": final, "status": actor["status"],
        "elapsed_seconds_reported_by_runner": result["elapsed_seconds"],
        "online_offline_inference_parity": verify_online_parity(images, rows, heatmaps, opts.checkpoint, opts.t4),
        "information_boundary": {
            "online": actor["actor_fields"], "network_input": "one normalized B-mode image",
            "anatomy_opened_after_actor_prediction_seal_verification": True,
            "shadow_issued_no_candidate_directed_commands": actor["mode"] == "shadow" and not actor["planned_local"],
            "initial_scan_matches_nonprivileged_shadow": identical_initial_scan,
        },
    }
    active = actor["mode"] in {"feasibility", NATIVE_MODE}
    if active:
        info.update(feasibility_evidence(actor, result, rows, final, distinct, selected))
    opts.output.mkdir(parents=True)
    write_json(opts.output / "session_results.json", info)
    write_json(opts.output / "frame_results.json", rows)
    csv_table(opts.output / "frames.csv", [{k: v for k, v in row.items() if k != "candidate_xyz_mm"} for row in rows])
    if active:
        csv_table(opts.output / "local_view_comparisons.csv", info["local_view_comparisons"])
        csv_table(opts.output / "local_dispatch_ledger.csv", info["local_dispatch_ledger"])
    np.savez_compressed(opts.output / "evaluator_only_overlays.npz",
                        **{key: np.stack([a[key] for a in assets]) for key in assets[0]},
                        reference_robot_base_mm=np.stack(references))
    print(info, flush=True)
    return rows, images, heatmaps, assets, references, info


def feasibility_evidence(actor, result, rows, final, distinct, selected):
    comparisons = []
    for i, r in enumerate(rows):
        if not r["local"]:
            continue
        j = r["source_for_local"]
        source = rows[j]
        ra, rb = [np.asarray(p["actor_base_to_ee_rotation_columns"]) for p in (source, r)]
        translation = 1000. * np.linalg.norm(np.subtract(
            source["actor_base_to_ee_position_m"], r["actor_base_to_ee_position_m"]))
        rotation = np.rad2deg(np.arccos(np.clip((np.sum(ra * rb) - 1.) / 2., -1., 1.)))
        plane = np.rad2deg(np.arccos(np.clip(abs(ra[:, 1] @ rb[:, 1]), 0., 1.)))
        available = source["direct_candidate"] and r["direct_candidate"]
        distance = (region_distance(np.asarray(source["candidate_xyz_mm"]), np.asarray(r["candidate_xyz_mm"]))
                    if available else None)
        comparisons.append({"source_frame": j, "local_frame": i, "local_command_index": r["local_command_index"],
                            "translation_mm": float(translation), "rotation_deg": float(rotation),
                            "plane_orientation_deg": float(plane), "distinct": bool(distinct[j, i]),
                            "new_hash_in_session": r["new_image_hash"], "novel_hash_vs_audited_sources": r["novel_exact_image"],
                            "bidirectional_p95_mm": distance, "source_visibility": source["visibility"],
                            "local_visibility": r.get("visibility"), "model_status": r["status"],
                            "online_association": r["online_association"]})
    support = [{"frame": i, "visibility": rows[i].get("visibility"), "local": rows[i]["local"],
                "center_to_qualified_echo_mm": rows[i].get("center_to_qualified_echo_mm"),
                "core_center_distance_mm": rows[i]["core_center_distance_mm"],
                "envelope_center_distance_mm": rows[i]["envelope_center_distance_mm"]} for i in selected]
    fresh_support = any(r["local_frame"] in selected and r["source_frame"] == actor["source_for_local"]
                        and r["distinct"] and r["new_hash_in_session"] for r in comparisons)
    supported = bool(support) and all(r["visibility"] in POSITIVE and r["center_to_qualified_echo_mm"] is not None
                                    and r["center_to_qualified_echo_mm"] <= 2 for r in support)
    accepted = actor["accepted"]
    if accepted and (actor["source_for_local"] not in selected or not fresh_support):
        raise ValueError("online acceptance lacked distinct fresh local support")
    if not accepted:
        outcome = ("FAILED_DISCOVERY" if not any(r["direct_candidate"] for r in rows if not r["local"])
                   else "FAILED_LOCAL_VERIFICATION")
    elif not supported or final["median_core_mm"] > 2 or final["median_point_core_mm"] > 2:
        outcome = "FAILED_INDEPENDENT_ANATOMICAL_CORRESPONDENCE"
    else:
        outcome = "FEASIBLE_IN_SESSION"
    acquired = {r["local_command_index"]: r for r in comparisons}
    dispatches = []
    for i, item in enumerate(actor["local_commands_dispatched"]):
        observed = acquired.get(i, {})
        dispatches.append({"local_command_index": i, **item, **observed,
                           "outcome": "IMAGE_RECORDED" if observed else "NO_IMAGE_RECORDED"})
    positives = [r for r in rows if r["model_detected"] and r.get("visibility") in POSITIVE]
    return {
        "feasibility_verdict": outcome, "action_steps": result["action_steps"],
        "local_attempts_dispatched": len(actor["local_commands_dispatched"]),
        "local_valid_images": sum(r["local"] and r["image_valid"] for r in rows),
        "local_view_comparisons": comparisons, "local_dispatch_ledger": dispatches,
        "longitudinal_context_frames": sum(r["longitudinal_context"] for r in rows),
        "offline_supported_detections": sum(r["model_detected"] and r.get("visibility") in POSITIVE for r in rows),
        "offline_false_positive_candidates": sum(r["model_detected"] and r.get("visibility") in NEGATIVE for r in rows),
        "supported_detections_core_bands": {f"within_{mm}_mm": sum(r["core_center_distance_mm"] <= mm
                                                                for r in positives) for mm in (2, 5)},
        "verification_history": actor["verification_steps"], "online_support_offline_audit": support,
        "online_final_disagreement_mm": final["inter_view_mm"] if final else None,
        "independent_anatomical_verification": "PASS" if outcome == "FEASIBLE_IN_SESSION" else ("FAIL" if accepted else "N/A"),
    }


def selected_views(rows):
    matching = [i for i, r in enumerate(rows) if r["model_detected"] and r.get("visibility") in POSITIVE]
    unsupported = [i for i, r in enumerate(rows) if r["model_detected"] and r.get("visibility") not in POSITIVE]
    abstained = sorted((i for i, r in enumerate(rows) if r["image_valid"] and not r["model_detected"]),
                      key=lambda i: -rows[i]["confidence"])
    picks = matching[:2] + unsupported[:2] + abstained[:2]
    return picks or [0]


def examples(rows, images, heatmaps, assets, status, output):
    picks = selected_views(rows)
    active = status["mode"] in {"feasibility", NATIVE_MODE}
    if active:
        first = status["first_detection"]
        local = [r["frame_sequence"] for r in rows if r["local"]]
        picks = list(dict.fromkeys(([first] if first is not None else []) + local[:2] + picks))
    fig, axes = plt.subplots(len(picks), 3, figsize=(9.5, 3.0 * len(picks)), layout="constrained", squeeze=False)
    for i, line in zip(picks, axes):
        r = rows[i]
        for panel in line:
            bmode(panel, images[i])
        scale(line[0])
        line[0].set_title(f"Executed waypoint {r['waypoint_index']} · frame {i}")
        line[1].imshow(np.ma.masked_where(heatmaps[i] < .12, heatmaps[i]), cmap="magma", vmin=0, vmax=1, alpha=.67)
        score = r.get("confidence")
        phase = "local verification" if r["local"] else "scan"
        line[1].set_title(f"M1 {phase} · {score:.3f}" if score is not None else "Invalid image")
        if r["model_detected"]:
            overlay = np.zeros(images[i].shape, dtype=bool)
            overlay[tuple(np.asarray(r["candidate_pixels"]).T)] = True
            overlays(line[1], overlay, "#42dfff", 7)
        overlays(line[2], assets[i]["target_geometry_mask"], "#68a9dd")
        overlays(line[2], assets[i]["target_visibility_mask"], "#62f4ae")
        line[2].set_title("Offline only · " + LABELS.get(r.get("visibility"), "invalid"))
    fig.savefig(output / ("active_bmode_examples.png" if active else "shadow_bmode_examples.png"), dpi=190)
    plt.close(fig)


def acquisition_sheet(rows, images, heatmaps, output):
    local = [r["frame_sequence"] for r in rows if r["local"]]
    sources = {rows[i]["source_for_local"] for i in local}
    picks = sorted(set(local) | sources)
    if not picks:
        return
    cols = 6
    fig, axes = plt.subplots((len(picks) + cols - 1) // cols, cols, figsize=(14, 3 * ((len(picks) + cols - 1) // cols)),
                             layout="constrained", squeeze=False)
    for ax in axes.flat:
        ax.set_axis_off()
    for i, ax in zip(picks, axes.flat):
        r = rows[i]
        bmode(ax, images[i])
        scale(ax)
        ax.imshow(np.ma.masked_where(heatmaps[i] < .12, heatmaps[i]), cmap="magma", vmin=0, vmax=1, alpha=.65)
        stage = f"local from {r['source_for_local']}" if r["local"] else "discovery source"
        q = f"{r['confidence']:.3f}" if r["image_valid"] else "invalid"
        association = r.get("online_association", r["status"]).replace("_", " ")
        ax.set_title(f"{i:03d} · {stage} · {q}\n{association.lower()}", fontsize=7, wrap=True)
    fig.savefig(output / "active_local_acquisitions_actor_only.png", dpi=190)
    plt.close(fig)


def spatial_review(rows, references, output, status=None):
    active = status and status["mode"] in {"feasibility", NATIVE_MODE}
    coords = 1000 * np.asarray([r["actor_base_to_ee_position_m"] for r in rows])
    directions = np.asarray([r["actor_base_to_ee_rotation_columns"] for r in rows])[:, :, 2]
    fig = plt.figure(figsize=(12.6, 5), layout="constrained")
    ax = fig.add_subplot(121, projection="3d")
    ax.plot(*coords.T, c="#6899cc", linewidth=1.1)
    picks = slice(None, None, 7)
    ax.quiver(*coords[picks].T, *directions[picks].T, length=10, color="#193953", linewidth=.7)
    if active:
        local = np.asarray([r["local"] for r in rows], dtype=bool)
        if np.any(local):
            ax.scatter(*coords[local].T, c="#c46d32", s=10, label="Local acquisitions")
            ax.quiver(*coords[local].T, *directions[local].T, length=7, color="#c46d32", linewidth=.6)
            ax.legend(fontsize=7)
    ax.set(xlabel="X (mm)", ylabel="Y (mm)", zlabel="Z (mm)", title="Executed probe trajectory and depth axis")
    bx = fig.add_subplot(122, projection="3d")
    bx.scatter(*references[0][::7].T, c="#9ca4ab", s=5, alpha=.7, label="Offline provisional reference")
    detected = [r for r in rows if r["model_detected"]]
    for label, color, kind in (("Offline supported", "#19765e", True), ("Offline unsupported or uncertain", "#e35c3c", False)):
        matches = [r for r in detected if (r.get("visibility") in POSITIVE) == kind]
        if matches:
            point_sets = np.concatenate([np.asarray(r["candidate_xyz_mm"]) for r in matches])
            bx.scatter(*point_sets.T, color=color, s=8, alpha=.25)
            xyz = np.stack([np.asarray(r["center_robot_base_mm"]) for r in matches])
            bx.scatter(*xyz.T, color=color, s=19, marker="x", label=label)
    bx.set(xlabel="X (mm)", ylabel="Y (mm)", zlabel="Z (mm)",
           title=f"{len(detected)} projected M1 detections · " + (status["status"] if active else "shadow"))
    if active and status["final"]:
        bx.scatter(*status["final"]["coordinate_wise_median_robot_base_mm"], c="#1687cc", marker="*", s=100,
                   label="Accepted-region median")
    bx.legend(fontsize=7)
    fig.savefig(output / ("active_trajectory_and_regions.png" if active else "shadow_trajectory_and_regions.png"), dpi=195)
    plt.close(fig)


def put(canvas, text, x, y, size=.58, color=(230, 237, 246)):
    cv2.putText(canvas, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, size, color, 1, cv2.LINE_AA)


def shadow_video(session, rows, images, heatmaps, assets, references, status, output):
    width, height, fps = 1280, 720, 5.
    active_mode = status["mode"] in {"feasibility", NATIVE_MODE}
    video = output / ("s0010-m1-active-executed-acquisition.mp4" if active_mode
                      else "s0010-m1-shadow-executed-acquisition.mp4")
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    if not writer.isOpened():
        raise RuntimeError("MP4 codec unavailable")
    positions = 1000 * np.asarray([r["actor_base_to_ee_position_m"] for r in rows])
    extent = np.vstack([positions, references[0]])
    low, high = extent.min(axis=0), extent.max(axis=0)

    def trajectory_pixel(xyz):
        x, _, z = np.clip((np.asarray(xyz) - low) / np.maximum(high - low, 1), 0, 1)
        return int(1012 + x * 240), int(460 - z * 295)

    zeros = [(1012, 165), (1252, 460)]
    try:
        for i, (row, image, heat, mask) in enumerate(zip(rows, images, heatmaps, assets)):
            camera = cv2.imread(str(session / f"public/robot/{i:03d}.jpg"))
            if camera is None:
                raise ValueError(f"missing actual simulator camera frame {i}")
            canvas = np.full((height, width, 3), 21, dtype=np.uint8)
            canvas[100:580, 16:656] = cv2.resize(camera, (640, 480))
            lo, hi = np.percentile(image, [5, 99.5])
            gray = np.uint8(np.clip((image - lo) / max(1e-6, hi - lo), 0., 1.) * 255)
            live = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
            color = cv2.applyColorMap(np.uint8(255 * heat), cv2.COLORMAP_MAGMA)
            active = heat >= .12
            live[active] = ((.35 * live[active]) + (.65 * color[active])).astype(np.uint8)
            overlay = live.copy()
            overlay[mask["target_geometry_mask"]] = (230, 170, 85)
            overlay[mask["target_visibility_mask"]] = (100, 244, 100)
            if row["model_detected"]:
                rr, cc = np.rint(row["row_col"]).astype(int)
                cv2.drawMarker(live, (int(cc), int(rr)), (246, 218, 70), cv2.MARKER_CROSS, 12, 1)
            canvas[140:340, 690:840] = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
            canvas[370:570, 690:840] = live
            canvas[370:570, 850:1000] = overlay
            cv2.line(canvas, (699, 327), (719, 327), (255, 255, 255), 1)
            put(canvas, "10 mm", 724, 330, .36)
            put(canvas, "Raw ultrasound", 690, 126, .46)
            put(canvas, "Frozen M1", 690, 360, .46)
            put(canvas, "Offline overlay", 850, 360, .46)
            points = np.asarray([trajectory_pixel(p) for p in positions[:i + 1]], dtype=np.int32)
            cv2.rectangle(canvas, *zeros, (76, 79, 89), 1)
            for point in references[i][::12]:
                cv2.circle(canvas, trajectory_pixel(point), 1, (177, 177, 177), -1)
            cv2.polylines(canvas, [points], False, (231, 172, 93), 1)
            cv2.circle(canvas, tuple(points[-1]), 4, (247, 226, 133), -1)
            if row["model_detected"]:
                cv2.drawMarker(canvas, trajectory_pixel(row["center_robot_base_mm"]), (74, 186, 247),
                               cv2.MARKER_CROSS, 12, 2)
            put(canvas, "Executed trajectory (base X,Z)", 1009, 145, .43)
            put(canvas, "Gray: reference (offline)", 1004, 484, .43)
            put(canvas, "Orange: M1 detection", 1004, 507, .43)
            if row["model_detected"]:
                for point in row["candidate_xyz_mm"]:
                    cv2.circle(canvas, trajectory_pixel(point), 1, (74, 186, 247), -1)
                put(canvas, f"Region extent: {row['candidate_extent_mm']:.2f} mm", 1004, 530, .43)
            title = ("Stage 2 / active local verification" if row["local"] else "Stage 2 / autonomous scan"
                     ) if active_mode else ("Stage 2 / shadow diagnostic" if status["mode"] == "shadow" else "Stage 2 / autonomous")
            put(canvas, f"SonoGym s0010  |  {title}  |  frame {i + 1:03d}/{len(rows):03d}", 22, 43, .72)
            score = row.get("confidence")
            detection = (f"{score:.3f} / {THRESHOLD:.3f} | "
                         f"{'detected' if row['model_detected'] else 'abstained'}" if score is not None else "invalid image")
            put(canvas, f"M1: {detection}", 24, 625, .57)
            put(canvas, f"Offline: {LABELS.get(row.get('visibility'), 'invalid')}", 24, 652, .52)
            if active_mode:
                decision = row.get("online_association", row["status"])
                if row["local"]:
                    decision = f"Source {row['source_for_local']:03d} | " + decision
                if i == len(rows) - 1:
                    decision = f"Final actor decision: {status['status']}"
            else:
                decision = "No target released" if status["mode"] == "shadow" else status["status"]
            put(canvas, decision, 24, 688, .59)
            writer.write(canvas)
    finally:
        writer.release()
    capture, decoded = cv2.VideoCapture(str(video)), 0
    try:
        while True:
            ok, pixel = capture.read()
            if not ok:
                break
            if pixel.shape != (height, width, 3):
                raise ValueError("decoded video dimensions differ")
            decoded += 1
    finally:
        capture.release()
    if decoded != len(rows):
        raise ValueError("decoded frame count differs from the acquired exposures")
    write_json(output / "video_verified.json", {"path": video.name, "sha256": digest(video), "fps": fps,
                                                "decoded_frames": decoded, "dimensions_px": [width, height],
                                                "source": "actual camera captures synchronized to executed ultrasound waypoints"})


def run(opts):
    rows, images, heatmaps, labels, references, status = evaluate(opts)
    examples(rows, images, heatmaps, labels, status, opts.output)
    if status["mode"] in {"feasibility", NATIVE_MODE}:
        acquisition_sheet(rows, images, heatmaps, opts.output)
    spatial_review(rows, references, opts.output, status)
    shadow_video(opts.robot, rows, images, heatmaps, labels, references, status, opts.output)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("robot", "reference", "labels", "semantics", "checkpoint", "t4", "pool", "historical", "prospective", "output"):
        cli.add_argument(f"--{key}", type=Path, required=True)
    cli.add_argument("--prior-robot", type=Path)
    run(cli.parse_args())

