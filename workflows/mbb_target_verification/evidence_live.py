"""Integrate image-only confirming observations into live Stage 2 acquisition."""

from workflows.mbb_direct_sonographic.prepare import digest, read_json
from .evidence_verifier import EvidenceAttempt, role
from .feasibility import FeasibilityTarget
from .image_echo import echo_for
from .live import BASE, LiveTarget, THRESHOLD
from .native_verifier import observation

MODE = "m1-evidence"
EXPERIMENT = "M1_EVIDENCE_CONFIRMATION"
CONFIG = BASE / "mbb_m1_evidence_confirmation_v1.json"


def protocol(path):
    settings = read_json(path)
    if (digest(path) != digest(CONFIG) or settings["experiment"] != EXPERIMENT
            or settings["historical_readiness"] != "NOT_READY" or settings["threshold"] != THRESHOLD
            or settings["agreement_mm"] != 2 or settings["region_extent_mm"] != 6
            or settings["minimum_views"] != 2 or settings["local_attempt_budget"] != 24):
        raise ValueError("unexpected M1-evidence protocol")
    return settings


class EvidenceTarget(FeasibilityTarget):
    def __init__(self, mode, checkpoint, t4, authorization, stage1_hash, stage1_id):
        LiveTarget.__init__(self, mode, checkpoint, t4, authorization, stage1_hash, stage1_id)
        self.settings = protocol(authorization)
        self.local_commands, self.attempts, self.verification_steps = [], [], []
        self.evidence_attempts, self.previous_supported, self.tracker = [], [], None
        self.accepted = False

    def local_waypoints(self, limits):
        source = observation(self.frames[-1], self.results[-1], self.l5_boundary)
        if not self.results[-1]["direct_candidate"]:
            return
        if not source.l5_command_band:
            self.results[-1]["local_search"] = "OUTSIDE_STAGE1_L5_COMMAND_BAND"
            return
        preceding = {f["frame_sha256"] for f in self.frames[:-1]}
        if source.image_hash in preceding:
            self.results[-1]["local_search"] = "DUPLICATE_IMAGE"
            return
        source_echo = self.results[-1]["image_only_echo"]
        for phase, pose in super().local_waypoints(limits):
            if self.tracker is None:
                self.tracker = EvidenceAttempt(source, source_echo, len(self.evidence_attempts), self.rules, preceding)
            yield phase, pose
        if self.tracker is None:
            return
        self.verifier = self.tracker.decision(self.previous_supported)
        self.evidence_attempts.append(self.verifier)
        self.attempts[-1]["outcome"] = self.verifier["status"]
        self.previous_supported.extend(self.tracker.groups[g["id"]] for g in self.verifier["hypotheses"]
                                       if g["independently_supported"])
        self.accepted = self.verifier["accepted"]
        if self.accepted:
            self.source = source.frame
        self.tracker = None

    def observe(self, record, image, l5_tp_context, is_local):
        LiveTarget.observe(self, record, image, l5_tp_context, is_local)
        row = self.results[-1]
        obs = observation(record, row, self.l5_boundary,
                          self.tracker.source.acquisition if is_local else None,
                          self.tracker.index if is_local else None)
        echo = echo_for(image, row, self.rules, self.settings)
        row.update(stage1_l5_command_band=obs.l5_command_band, image_only_echo=echo,
                   evidence_role=role(obs, echo, self.rules))
        if is_local:
            event = self.tracker.add(obs, echo)
            row.update(source_for_local=self.source, local_command_index=len(self.local_commands) - 1,
                       new_image_hash=not any(f["frame_sha256"] == obs.image_hash for f in self.frames[:-1]),
                       online_association=event["association"])
            self.verification_steps.append({"frame": obs.frame, "source_frame": self.source,
                                            "status": event["association"], "attempt": obs.attempt})
        return False

    def seal_details(self):
        return {**super().seal_details(), "experiment": EXPERIMENT,
                "evidence_attempts": self.evidence_attempts,
                "incomplete_attempt": (self.tracker.decision() | {"accepted": False, "status": "INCOMPLETE_ATTEMPT",
                                        "region_xyz_mm": [], "support_frames": []} if self.tracker else None),
                "stage1_l5_command_boundary": self.l5_boundary}

