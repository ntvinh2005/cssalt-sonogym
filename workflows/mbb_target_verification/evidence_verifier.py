"""Associate proposals causally and release regions made only of confirming views."""

from itertools import combinations

import numpy as np

from workflows.mbb_direct_sonographic.localize import region_distance
from .native_verifier import diameter, is_distinct

PROPOSAL_ONLY = "PROPOSAL_ONLY"
CONFIRMATION_ELIGIBLE = "CONFIRMATION_ELIGIBLE"


def role(record, echo, rules):
    if not record.integrity:
        return "INVALID_ACQUISITION"
    if not record.region_mm:
        return record.status
    if not record.l5_command_band:
        return "OUTSIDE_STAGE1_L5_COMMAND_BAND"
    if record.extent_mm > rules["max_region_diameter_mm"]:
        return "M1_CANDIDATE_TOO_WIDE"
    return CONFIRMATION_ELIGIBLE if echo["passes"] else PROPOSAL_ONLY


def gap(a, b):
    return region_distance(np.asarray(a.region_mm), np.asarray(b.region_mm))


class EvidenceAttempt:
    def __init__(self, source, source_echo, index, rules, seen_hashes=()):
        self.source_role = role(source, source_echo, rules)
        if (self.source_role not in {PROPOSAL_ONLY, CONFIRMATION_ELIGIBLE} or source.source is not None
                or source.attempt is not None or source.image_hash in seen_hashes):
            raise ValueError("invalid discovery proposal")
        self.source, self.index, self.rules = source, index, rules
        self.latest = source.frame
        self.hashes = set(seen_hashes) | {source.image_hash}
        self.anchors = [source]
        self.groups = [[source] if self.source_role == CONFIRMATION_ELIGIBLE else []]
        self.events, self.coordinates, self.ambiguous = [], [], []

    def add(self, record, echo):
        if record.source != self.source.acquisition or record.attempt != self.index or record.frame <= self.latest:
            raise ValueError("noncausal observation or wrong source/attempt")
        self.latest = record.frame
        duplicate = record.image_hash in self.hashes
        self.hashes.add(record.image_hash)
        eligibility = role(record, echo, self.rules)
        event = {"frame": record.frame, "acquisition": record.acquisition, "image_hash": record.image_hash,
                 "source": record.source, "attempt": record.attempt, "confidence": record.confidence,
                 "extent_mm": record.extent_mm, "region_xyz_mm": record.region_mm,
                 "role": eligibility, "echo": echo, "hypotheses": [], "comparisons": []}
        self.events.append(event)
        if duplicate or eligibility not in {PROPOSAL_ONLY, CONFIRMATION_ELIGIBLE}:
            event["association"] = "DUPLICATE_IMAGE" if duplicate else eligibility
            return event
        compatible = []
        distinct_source = is_distinct(self.source, record, self.rules)
        event["distinct_from_source"] = distinct_source
        for i, (anchor, confirming) in enumerate(zip(self.anchors, self.groups)):
            members = confirming if anchor in confirming else [anchor, *confirming]
            comparisons = [{"a": m.frame, "b": record.frame, "hypothesis": i, "p95_mm": gap(m, record),
                            "physically_distinct": is_distinct(m, record, self.rules)} for m in members]
            event["comparisons"].extend(comparisons)
            if all(c["p95_mm"] <= self.rules["max_disagreement_mm"] for c in comparisons):
                compatible.append((i, distinct_source and all(c["physically_distinct"] for c in comparisons)))
        self.coordinates.extend(event["comparisons"])
        event["hypotheses"] = [i for i, _ in compatible]
        if len(compatible) > 1:
            event["association"] = "AMBIGUOUS_HYPOTHESIS"
            self.ambiguous.append(record.frame)
        elif not compatible:
            event["association"] = "SEPARATE_HYPOTHESIS"
            event["hypotheses"] = [len(self.groups)]
            self.anchors.append(record)
            self.groups.append([record] if distinct_source and eligibility == CONFIRMATION_ELIGIBLE else [])
        else:
            i, independent = compatible[0]
            if eligibility == PROPOSAL_ONLY:
                event["association"] = "ASSOCIATED_PROPOSAL_ONLY"
            elif not independent:
                event["association"] = "REDUNDANT_VIEW"
            else:
                event["association"] = "CONFIRMS_HYPOTHESIS"
                self.groups[i].append(record)
        return event

    def decision(self, previous=()):
        groups = []
        for i, records in enumerate(self.groups):
            size = diameter(np.concatenate([r.region_mm for r in records])) if records else 0.
            groups.append({"id": i, "anchor_frame": self.anchors[i].frame,
                           "support_frames": [r.frame for r in records], "diameter_mm": size,
                           "independently_supported": len(records) >= self.rules["min_views"]
                           and size <= self.rules["max_region_diameter_mm"]})
        confirming = self.groups[0]
        competitors = [g["id"] for g in groups[1:] if g["independently_supported"]]
        prior = [[q.frame for q in group] for group in previous if
                 any(gap(r, q) > self.rules["max_disagreement_mm"] for r in confirming for q in group)]
        if len(confirming) < self.rules["min_views"]:
            status = "INSUFFICIENT_DISTINCT_CONFIRMATION"
        elif not groups[0]["independently_supported"]:
            status = "MULTIVIEW_REGION_TOO_WIDE"
        elif self.ambiguous:
            status = "AMBIGUOUS_HYPOTHESIS_ASSOCIATION"
        elif competitors or prior:
            status = "COMPETING_SUPPORTED_HYPOTHESES"
        else:
            status = "M1_EVIDENCE_CONFIRMED"
        accepted = status == "M1_EVIDENCE_CONFIRMED"
        return {"attempt": self.index, "source_frame": self.source.frame, "source_acquisition": self.source.acquisition,
                "source_role": self.source_role, "latest_observed_frame": self.latest, "status": status,
                "accepted": accepted, "hypotheses": groups, "associations": list(self.events),
                "ambiguous_frames": list(self.ambiguous), "competing_hypotheses": competitors,
                "previous_supported_conflicts": prior, "pairs": list(self.coordinates),
                "contradictions": [c for c in self.coordinates if c["p95_mm"] > self.rules["max_disagreement_mm"]],
                "support_frames": groups[0]["support_frames"] if accepted else [],
                "region_xyz_mm": np.concatenate([r.region_mm for r in confirming]).tolist() if accepted else [],
                "diameter_mm": groups[0]["diameter_mm"] if accepted else None,
                "confirmation_confidence": min(r.confidence for r in confirming) if accepted else None,
                "max_disagreement_mm": max((gap(a, b) for a, b in combinations(confirming, 2)), default=None)}

