"""Run independent local confirmation during autonomous Stage 2 acquisition."""

from workflows.mbb_direct_sonographic.prepare import digest, read_json
from .evidence_live import EvidenceTarget
from .feasibility import FeasibilityTarget
from .independent_verifier import IndependentAttempt, discovery_role
from .live import BASE, LiveTarget, THRESHOLD
from .native_verifier import observation

MODE = "m1-independent"
EXPERIMENT = "M1_INDEPENDENT_LOCAL_CONFIRMATION"
CONFIG = BASE / "mbb_m1_independent_local_confirmation_v1.json"


def protocol(path):
    settings = read_json(path)
    a3 = read_json(BASE / "mbb_m1_evidence_confirmation_v1.json")
    preserved = ("historical_readiness", "initial_waypoints", "local_attempt_budget", "action_steps",
                 "threshold", "scan_sha256", "profile_sha256", "revision_sha256", "readiness_sha256",
                 "agreement_mm", "region_extent_mm", "minimum_views", "source_routing", "echo")
    if (digest(path) != digest(CONFIG) or settings["experiment"] != EXPERIMENT
            or settings["threshold"] != THRESHOLD or any(settings[k] != a3[k] for k in preserved)):
        raise ValueError("unexpected independent local confirmation protocol")
    return settings


class IndependentTarget(EvidenceTarget):
    def __init__(self, mode, checkpoint, t4, authorization, stage1_hash, stage1_id):
        LiveTarget.__init__(self, mode, checkpoint, t4, authorization, stage1_hash, stage1_id)
        self.settings = protocol(authorization)
        self.local_commands, self.attempts, self.verification_steps = [], [], []
        self.evidence_attempts, self.previous_supported, self.tracker = [], [], None
        self.accepted = False

    def local_waypoints(self, limits):
        row = self.results[-1]
        if not row["direct_candidate"]:
            return
        source = observation(self.frames[-1], row, self.l5_boundary)
        if not source.l5_command_band:
            row["local_search"] = "OUTSIDE_STAGE1_L5_COMMAND_BAND"
            return
        preceding = {f["frame_sha256"] for f in self.frames[:-1]}
        if source.image_hash in preceding:
            row["local_search"] = "DUPLICATE_IMAGE"
            return
        for phase, pose in FeasibilityTarget.local_waypoints(self, limits):
            if self.tracker is None:
                self.tracker = IndependentAttempt(source, row["image_only_echo"], len(self.evidence_attempts),
                                                  self.rules, preceding)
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
        super().observe(record, image, l5_tp_context, is_local)
        if not is_local:
            row = self.results[-1]
            obs = observation(record, row, self.l5_boundary)
            row["evidence_role"] = discovery_role(obs, row["image_only_echo"], self.rules)
        return False

    def seal_details(self):
        return {**super().seal_details(), "experiment": EXPERIMENT}
