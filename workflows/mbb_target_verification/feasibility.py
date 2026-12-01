"""Schedule and associate active M1 observations using the frozen verifier."""

import numpy as np

from workflows.mbb_local_active.live import local_targets
from workflows.mbb_direct_sonographic.prepare import read_json
from workflows.mbb_target_verification.live import ACTOR_FIELDS, LiveTarget, THRESHOLD

EXPERIMENT = "AUTONOMOUS_LOCALIZATION_FEASIBILITY"
FEASIBILITY_FIELDS = tuple(k for k in ACTOR_FIELDS if k not in {"executed_relative_pose_index", "level_hypotheses"})


def protocol(path):
    settings = read_json(path)
    if (settings["experiment"] != EXPERIMENT or settings["historical_readiness"] != "NOT_READY"
            or settings["threshold"] != THRESHOLD or settings["session_seeds"] != [2026122506, 2026122507]
            or settings["initial_waypoints"] != 102 or settings["local_attempt_budget"] != 24
            or settings["action_steps"] != 16500):
        raise ValueError("unexpected feasibility protocol")
    return settings


def commands_for_candidate(frame, result, limits, policy):
    anchor = np.asarray(frame["requested_relative_pose_index"])
    poses = local_targets(anchor, limits, policy)
    rotation = np.asarray(frame["actor_base_to_ee_rotation_columns"])
    center_from_probe = np.asarray(result["center_robot_base_mm"]) - 1000 * np.asarray(frame["actor_base_to_ee_position_m"])
    # Within each translation, favor the yaw placing the candidate closest to the rotated plane.
    def order(item):
        index, (_, command) = item
        delta = np.asarray(command) - anchor
        normal = np.cos(delta[2]) * rotation[:, 1] - np.sin(delta[2]) * rotation[:, 0]
        translation = command[:2]
        first = next(i for i, (_, pose) in enumerate(poses) if pose[:2] == translation)
        return first, abs(float(normal @ center_from_probe)), index

    return [pose for _, pose in sorted(enumerate(poses), key=order)]


class FeasibilityTarget(LiveTarget):
    actor_fields = FEASIBILITY_FIELDS

    def __init__(self, mode, checkpoint, t4, authorization, stage1_hash, stage1_id):
        super().__init__(mode, checkpoint, t4, authorization, stage1_hash, stage1_id)
        self.settings = protocol(authorization)
        self.local_commands, self.attempts, self.verification_steps = [], [], []

    def local_waypoints(self, limits):
        if not self.results[-1]["direct_candidate"]:
            return
        remaining = self.settings["local_attempt_budget"] - len(self.local_commands)
        if remaining <= 0:
            self.results[-1]["local_search"] = "LOCAL_ATTEMPT_BUDGET_EXHAUSTED"
            return
        self.source = len(self.results) - 1
        frame, candidate = self.frames[self.source], self.results[self.source]
        self.planned = commands_for_candidate(frame, candidate, limits, self.policy)[:remaining]
        attempt = {"source_frame": self.source, "source_center_robot_base_mm": candidate["center_robot_base_mm"],
                   "planned_commands": self.planned, "first_command_index": len(self.local_commands)}
        self.attempts.append(attempt)
        for phase, command in self.planned:
            self.local_commands.append({"source_frame": self.source, "command": list(command)})
            yield phase, command
        attempt["outcome"] = (self.verification_steps[-1]["status"]
                              if self.verification_steps and self.verification_steps[-1]["source_frame"] == self.source
                              else "NO_LOCAL_IMAGE_RECORDED")
        self.source = None

    def observe(self, record, image, l5_tp_context, is_local):
        super().observe(record, image, l5_tp_context, is_local)
        i = len(self.frames) - 1
        row = self.results[i]
        if not is_local:
            return False
        row["source_for_local"] = self.source
        row["local_command_index"] = len(self.local_commands) - 1
        row["new_image_hash"] = not any(f["frame_sha256"] == record["frame_sha256"] for f in self.frames[:i])
        check = self.verify()
        current = [j for j in check["support_frames"] if self.results[j].get("source_for_local") == self.source
                   and self.results[j]["distinct_from_source"] and self.results[j]["new_image_hash"]]
        accepted = check["accepted"] and self.source in check["support_frames"] and bool(current)
        status = "MULTI_VIEW_VERIFIED" if accepted else (
            "SOURCE_AND_FRESH_LOCAL_SUPPORT_NOT_BOTH_INCLUDED" if check["accepted"] else check["status"])
        pairs = [p for p in check["pairs"] if self.source in (p["a"], p["b"])]
        self.verification_steps.append({"frame": i, "source_frame": self.source, "status": status,
                                        "source_pairs": pairs, "context_frames": check["longitudinal_context_frames"]})
        row["online_association"] = status
        self.verifier = check
        if accepted:
            self.attempts[-1]["outcome"] = status
        return accepted

    def seal_details(self):
        return {"experiment": EXPERIMENT, "original_readiness_status": "NOT_READY",
                "local_attempts": self.attempts, "local_commands_dispatched": self.local_commands,
                "verification_steps": self.verification_steps,
                "actor_information": "image-only M1; public robot-base pose and Stage 1 scan command"}

