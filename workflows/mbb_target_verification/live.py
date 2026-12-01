"""Use one frozen image-only predictor inside the existing acquisition loop."""

from pathlib import Path

import numpy as np
from scipy import ndimage
import torch

from two_stage_navigation.acquisition_integrity import validate_actor_6dof_record
from two_stage_navigation.contracts import ultrasound_sha256
from two_stage_navigation.simple_landmark_mapping import project_image
from two_stage_navigation.sonoanatomy_labels import image_cortical_support
from workflows.mbb_direct_sonographic.localize import (
    TP, contiguous_runs, distinct_poses, observed_profiles, profile_evidence, verify_session,
)
from workflows.mbb_direct_sonographic.prepare import digest, read_json, verify, write_json
from workflows.mbb_local_active.live import local_targets
from workflows.mbb_target_training.models import SHAPE, TargetUNet, normalize, predict_image, to_world

THRESHOLD = 0.6232048869132996
M1_SHA = "b7070702569154ec76d2e0cbbed6a65d246c330738fab5fd8413666cde5d41ff"
T4_SHA = "1efc323e9c379bcf657eb59fb793cfa30b98e618033a3abc1966a4f3cc69bf47"
RULES_SHA = "e5a004be64ab2bf4fe1b0a905c0eda48fa2c0ac7e4f6a9fdad4d6f69e5cecf8d"
LOCAL_POLICY_SHA = "7ec49c73536dd73e6a26327dbffd7a139575e9ac58d51bceb6d1069cfe198163"
STAGE1_SHA = "1fcfd37760034feaf5eccca586a687713a04181fcb943df293d5b1c213a1f4a8"
BASE = Path("experiments/unity_two_stage_transfer")
ACTOR_FIELDS = (
    "acquisition_id", "frame_sha256", "frame_sequence", "phase", "waypoint_index", "image_valid",
    "contact_ok", "producer_advanced", "transition_valid", "producer_sequence", "stage1_session_id",
    "actor_base_to_ee_position_m", "actor_base_to_ee_quaternion_wxyz", "actor_base_to_ee_rotation_columns",
    "actor_joint_position_rad", "simulation_step", "simulation_time_s",
    "requested_relative_pose_index", "executed_relative_pose_index", "level_hypotheses",
)


def authorize(mode, readiness_path):
    if mode == "m1-independent":
        from .independent_live import protocol

        protocol(readiness_path)
        return digest(readiness_path)
    if mode == "m1-evidence":
        from .evidence_live import protocol

        protocol(readiness_path)
        return digest(readiness_path)
    if mode == "m1-native":
        from .native_live import protocol

        protocol(readiness_path)
        return digest(readiness_path)
    if mode == "feasibility":
        from .feasibility import protocol

        protocol(readiness_path)
        return digest(readiness_path)
    gate = read_json(readiness_path)
    if mode not in {"autonomous", "shadow"} or gate.get("selected_image_model") != "M1":
        raise ValueError("unexpected direct localization mode or selected predictor")
    accepted = gate.get("decision") == "PASS" and bool(gate.get("checks")) and all(gate["checks"].values())
    if mode == "autonomous" and not accepted:
        raise ValueError("unchanged readiness gate must pass before autonomous localization")
    if mode == "shadow" and (accepted or gate.get("decision") != "NOT_READY"):
        raise ValueError("shadow is reserved for an evaluated readiness failure")
    return digest(readiness_path)


def image_prediction(model, image):
    if image.shape != SHAPE or not np.isfinite(image).all():
        raise ValueError("unexpected live B-mode geometry or values")
    return predict_image(model, normalize(image[None]), "cpu", 1)


def observed_tp_context(image, mask, probability, rules):
    safe = (mask == 1) & image_cortical_support(image)
    points = np.argwhere(safe)
    if len(points) < rules["anchor_span_px"]:
        return False
    annotations = {TP: (points, probability[1][tuple(points.T)])}
    for pixels, supported, _ in observed_profiles(image, rules):
        matched, _ = profile_evidence(pixels, supported, annotations, rules)
        if contiguous_runs(matched[TP], rules["anchor_span_px"]):
            return True
    return False


def candidate_from_prediction(prediction, frame, rules):
    score = float(prediction["score"][0])
    peak = prediction["heatmaps"][0]
    grid = project_image(frame, peak.shape, rules["pixel_mm"])
    center = to_world(prediction["rc"], grid[[0, 0, 1], [0, 1, 0]][None])[0]
    row = {
        "confidence": score, "model_detected": score >= THRESHOLD, "direct_candidate": False,
        "row_col": prediction["rc"][0].tolist(), "center_robot_base_mm": center.tolist(),
        "candidate_extent_mm": float(prediction["extent_mm"][0]), "candidate_pixels": [], "support_pixels": {},
        "candidate_xyz_mm": [], "status": "BELOW_FROZEN_THRESHOLD",
    }
    if score >= THRESHOLD:
        label, _ = ndimage.label(peak >= .60 * score)
        i = np.unravel_index(np.argmax(peak), peak.shape)
        pixels = np.argwhere(label == label[i])
        row.update(
            direct_candidate=row["candidate_extent_mm"] <= rules["max_region_diameter_mm"],
            candidate_pixels=pixels.tolist(), candidate_xyz_mm=grid[tuple(pixels.T)].tolist(),
            status=("M1_IMAGE_CANDIDATE" if row["candidate_extent_mm"] <= rules["max_region_diameter_mm"]
                    else "M1_CANDIDATE_TOO_WIDE"),
        )
    return row


class LiveTarget:
    actor_fields = ACTOR_FIELDS

    def __init__(self, mode, checkpoint, t4, readiness, stage1_hash, stage1_id):
        self.mode = mode
        self.gate_sha = authorize(mode, readiness)
        if stage1_id != "cf7_00" or stage1_hash != STAGE1_SHA:
            raise ValueError("unexpected actor-visible Stage 1 provenance")
        direct, policy = BASE / "mbb_direct_sonographic_v2.json", BASE / "mbb_local_active_verification_v1.json"
        verify(direct, RULES_SHA)
        verify(policy, LOCAL_POLICY_SHA)
        self.rules, self.policy = read_json(direct), read_json(policy)
        self.model_sha = verify(checkpoint, M1_SHA)
        verify(t4, T4_SHA)
        self.model = TargetUNet(t4, False)
        self.model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True)["state"])
        self.model.eval()
        self.frames, self.results, self.heatmaps, self.planned = [], [], [], []
        self.source, self.verifier = None, None

    def observe(self, record, image, l5_tp_context, is_local):
        if set(record) != set(self.actor_fields):
            raise ValueError("live target accepts only the public acquisition contract")
        frame = record.copy()
        if len(self.frames) != frame["frame_sequence"] or ultrasound_sha256(image) != frame["frame_sha256"]:
            raise ValueError("live inference and acquisition are out of sync")
        self.frames.append(frame)
        row = {"direct_candidate": False, "model_detected": False, "status": "INVALID_ACQUISITION"}
        heat = np.zeros(SHAPE, dtype=np.float32)
        if frame["image_valid"]:
            if not all(frame[k] for k in ("contact_ok", "producer_advanced", "transition_valid")):
                raise ValueError("invalid acquisition marked as eligible")
            validate_actor_6dof_record(frame)
            prediction = image_prediction(self.model, image)
            heat = prediction["heatmaps"][0]
            row = candidate_from_prediction(prediction, frame, self.rules)
        row["longitudinal_context"] = bool(l5_tp_context and frame["phase"] == "longitudinal" and frame["image_valid"])
        row["local"] = is_local
        row["distinct_from_source"] = False
        if self.source is not None:
            row["distinct_from_source"] = bool(distinct_poses(self.frames, self.rules)[self.source, -1])
        self.results.append(row)
        self.heatmaps.append(heat)
        if self.mode != "autonomous":
            return False
        if self.source is None and row["direct_candidate"]:
            self.source = frame["frame_sequence"]
        if self.source is not None:
            self.verifier = self.verify()
        return bool(is_local and self.verifier and self.verifier["accepted"] and any(
            self.results[i]["local"] for i in self.verifier["support_frames"]))

    def verify(self):
        eligible, evidence = [], []
        seen = set()
        for i, (frame, result) in enumerate(zip(self.frames, self.results)):
            evidence.append({**result, "status": "LONGITUDINAL_CONTEXT" if result["longitudinal_context"] else result["status"]})
            if frame["image_valid"] and frame["frame_sha256"] not in seen:
                eligible.append(i)
                seen.add(frame["frame_sha256"])
        return verify_session(self.frames, evidence, eligible, self.rules)

    def local_waypoints(self, limits):
        if self.mode != "autonomous" or self.source is None:
            return []
        if not 0 < self.policy["max_additional_frames"] <= 24:
            raise ValueError("historical local acquisition budget exceeds maximum")
        self.planned = local_targets(self.frames[self.source]["requested_relative_pose_index"], limits, self.policy)
        return self.planned

    def seal_details(self):
        return {}

    def seal(self, folder, failed, initial_count, final_accepted):
        path = folder / "direct_target_actor.json"
        np.savez_compressed(folder / "direct_target_heatmaps.npz", heatmaps=np.asarray(self.heatmaps))
        initial = next((i for i, r in enumerate(self.results) if r["model_detected"]), None)
        write_json(path, {
            "mode": self.mode, "stage1_provenance": "historical actor-visible cf7_00",
            "threshold": THRESHOLD, "m1_sha256": self.model_sha, "readiness_sha256": self.gate_sha,
            "actor_fields": list(self.actor_fields), "images_evaluated": len(self.frames),
            "planned_initial": initial_count, "source_frame": initial, "source_for_local": self.source,
            "accepted": bool(final_accepted and self.mode in {"autonomous", "feasibility", "m1-native", "m1-evidence", "m1-independent"}),
            "planned_local": self.planned,
            "failed_moves": failed, "verifier": self.verifier,
            "status": ("SHADOW_NO_TARGET_RELEASED" if self.mode == "shadow" else
                       "MULTI_VIEW_VERIFIED" if final_accepted else "ABSTAINED"),
            "frames": [{**r, "acquisition_id": f["acquisition_id"], "frame_sha256": f["frame_sha256"]}
                       for r, f in zip(self.results, self.frames)],
            **self.seal_details(),
        })
        items = (path, folder / "direct_target_heatmaps.npz", folder / "public/frames.jsonl",
                 folder / "public/ultrasound.npz")
        (folder / "direct_target_actor.sha256").write_text(
            "".join(f"{digest(p)}  {p.relative_to(folder)}\n" for p in items))

