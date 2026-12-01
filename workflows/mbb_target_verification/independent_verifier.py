"""Keep the discovery source as an association anchor for local confirmation."""

from .evidence_verifier import CONFIRMATION_ELIGIBLE, PROPOSAL_ONLY, EvidenceAttempt, role
from .live import THRESHOLD

DISCOVERY_PROPOSAL_ONLY = "DISCOVERY_PROPOSAL_ONLY"


class IndependentAttempt(EvidenceAttempt):
    def __init__(self, source, source_echo, index, rules, seen_hashes=()):
        super().__init__(source, source_echo, index, rules, seen_hashes)
        if source.confidence < THRESHOLD:
            raise ValueError("discovery below the frozen M1 threshold")
        self.source_role = DISCOVERY_PROPOSAL_ONLY
        self.groups[0].clear()

    def add(self, record, echo):
        if record.region_mm and record.confidence < THRESHOLD:
            raise ValueError("candidate below the frozen M1 threshold")
        return super().add(record, echo)

    def decision(self, previous=()):
        result = super().decision(previous)
        if result["accepted"]:
            result["status"] = "M1_INDEPENDENT_LOCAL_CONFIRMED"
        return result


def discovery_role(record, echo, rules):
    value = role(record, echo, rules)
    if value in {PROPOSAL_ONLY, CONFIRMATION_ELIGIBLE}:
        return DISCOVERY_PROPOSAL_ONLY
    return value
