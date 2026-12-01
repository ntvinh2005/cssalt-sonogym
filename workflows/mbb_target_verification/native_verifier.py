"""Associate M1 observations in arrival order, within their source acquisition."""

from dataclasses import dataclass
from itertools import combinations

import numpy as np
from scipy.spatial.distance import pdist

from workflows.mbb_direct_sonographic.localize import region_distance
from workflows.mbb_observed_surface.localize import distinct_poses


@dataclass(frozen=True)
class Observation:
    frame: int
    acquisition: str
    image_hash: str
    confidence: float
    position_m: tuple
    rotation: tuple
    region_mm: tuple
    extent_mm: float
    source: str | None
    attempt: int | None
    status: str
    integrity: bool
    l5_command_band: bool


def observation(frame, prediction, lower_l5_boundary, source=None, attempt=None):
    return Observation(
        frame["frame_sequence"], frame["acquisition_id"], frame["frame_sha256"],
        prediction.get("confidence", 0.), tuple(frame["actor_base_to_ee_position_m"]),
        tuple(map(tuple, frame["actor_base_to_ee_rotation_columns"])),
        tuple(map(tuple, prediction.get("candidate_xyz_mm", ()))),
        prediction.get("candidate_extent_mm", 0.), source, attempt, prediction["status"],
        all(frame[k] for k in ("image_valid", "contact_ok", "producer_advanced", "transition_valid")),
        frame["requested_relative_pose_index"][1] < lower_l5_boundary,
    )


def is_distinct(a, b, rules):
    records = [
        {"frame_sequence": i, "frame_sha256": r.image_hash, "actor_base_to_ee_position_m": r.position_m,
         "actor_base_to_ee_rotation_columns": r.rotation}
        for i, r in enumerate((a, b))
    ]
    return bool(distinct_poses(records, rules)[0, 1])


def diameter(points):
    return float(pdist(points).max()) if len(points) > 1 else 0.


class HypothesisAttempt:
    def __init__(self, source, index, rules, seen_hashes=()):
        if not source.integrity or not source.l5_command_band or not source.region_mm or source.attempt is not None:
            raise ValueError("invalid discovery source")
        if source.image_hash in seen_hashes or source.extent_mm > rules["max_region_diameter_mm"]:
            raise ValueError("discovery source fails freshness or extent")
        self.source, self.index, self.rules = source, index, rules
        self.latest = source.frame
        self.hashes = set(seen_hashes) | {source.image_hash}
        self.groups = [[source]]
        self.events, self.distances, self.ambiguous = [], [], []

    def add(self, record):
        if record.source != self.source.acquisition or record.attempt != self.index or record.frame <= self.latest:
            raise ValueError("noncausal observation or wrong acquisition association")
        self.latest = record.frame
        already_seen = record.image_hash in self.hashes
        self.hashes.add(record.image_hash)
        event = {"frame": record.frame, "acquisition": record.acquisition, "source": record.source,
                 "attempt": record.attempt, "confidence": record.confidence, "image_hash": record.image_hash,
                 "observation_status": record.status, "l5_command_band": record.l5_command_band,
                 "extent_mm": record.extent_mm, "comparisons": [], "hypotheses": []}
        self.events.append(event)
        if not record.integrity or already_seen or not record.l5_command_band or not record.region_mm:
            event["association"] = ("INVALID_ACQUISITION" if not record.integrity else "DUPLICATE_IMAGE" if already_seen
                                    else "OUTSIDE_STAGE1_L5_COMMAND_BAND" if not record.l5_command_band else record.status)
            return event
        if record.extent_mm > self.rules["max_region_diameter_mm"]:
            event["association"] = "M1_CANDIDATE_TOO_WIDE"
            return event
        compatible = []
        for group, members in enumerate(self.groups):
            comparisons = []
            for a in members:
                gap = region_distance(np.asarray(a.region_mm), np.asarray(record.region_mm))
                relation = {"a": a.frame, "b": record.frame, "hypothesis": group, "p95_mm": gap,
                            "physically_distinct": is_distinct(a, record, self.rules)}
                comparisons.append(relation)
            event["comparisons"].extend(comparisons)
            if all(c["p95_mm"] <= self.rules["max_disagreement_mm"] for c in comparisons):
                compatible.append((group, all(c["physically_distinct"] for c in comparisons)))
        self.distances.extend(event["comparisons"])
        event["hypotheses"] = [i for i, _ in compatible]
        if len(compatible) > 1:
            event["association"] = "AMBIGUOUS_HYPOTHESIS"
            self.ambiguous.append(record.frame)
        elif not compatible:
            event["association"] = "SEPARATE_HYPOTHESIS"
            event["hypotheses"] = [len(self.groups)]
            self.groups.append([record])
        else:
            group, independent = compatible[0]
            event["association"] = "SUPPORTS_HYPOTHESIS" if independent else "REDUNDANT_VIEW"
            if independent:
                self.groups[group].append(record)
        return event

    def decision(self, previous=()):
        groups = []
        for i, records in enumerate(self.groups):
            points = np.concatenate([r.region_mm for r in records])
            size = diameter(points)
            groups.append({"id": i, "support_frames": [r.frame for r in records], "diameter_mm": size,
                           "independently_supported": len(records) >= self.rules["min_views"]
                           and size <= self.rules["max_region_diameter_mm"]})
        source = self.groups[0]
        source_region = np.concatenate([r.region_mm for r in source])
        earlier_conflicts = [
            [r.frame for r in group] for group in previous
            if any(region_distance(np.asarray(s.region_mm), np.asarray(r.region_mm)) > self.rules["max_disagreement_mm"]
                   for s in source for r in group)
        ]
        competitors = [g["id"] for g in groups[1:] if g["independently_supported"]]
        status = ("INSUFFICIENT_DISTINCT_LOCAL_SUPPORT" if len(source) < self.rules["min_views"] else
                  "MULTIVIEW_REGION_TOO_WIDE" if not groups[0]["independently_supported"] else
                  "AMBIGUOUS_HYPOTHESIS_ASSOCIATION" if self.ambiguous else
                  "COMPETING_SUPPORTED_HYPOTHESES" if competitors or earlier_conflicts else
                  "M1_SOURCE_VERIFIED")
        accepted = status == "M1_SOURCE_VERIFIED"
        return {"attempt": self.index, "source_frame": self.source.frame, "source_acquisition": self.source.acquisition,
                "latest_observed_frame": self.latest, "status": status, "accepted": accepted,
                "hypotheses": groups, "associations": list(self.events), "ambiguous_frames": list(self.ambiguous),
                "competing_hypotheses": competitors, "previous_supported_conflicts": earlier_conflicts,
                "pairs": list(self.distances),
                "contradictions": [d for d in self.distances if d["p95_mm"] > self.rules["max_disagreement_mm"]],
                "support_frames": groups[0]["support_frames"] if accepted else [],
                "region_xyz_mm": source_region.tolist() if accepted else [],
                "diameter_mm": groups[0]["diameter_mm"] if accepted else None,
                "max_disagreement_mm": max((region_distance(np.asarray(a.region_mm), np.asarray(b.region_mm))
                                             for a, b in combinations(source, 2)), default=None)}

