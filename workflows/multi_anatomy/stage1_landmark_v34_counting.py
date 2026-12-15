"""Associate registered gap observations and count only physically observed events."""

from dataclasses import dataclass

import numpy as np

UNKNOWN, SACRUM, GAP, BONE = -1, 0, 1, 2


@dataclass(frozen=True)
class Track:
    frames: tuple[int, ...]
    longitudinal_mm: float


def sequential(events):
    """SLIDE-inspired baseline using acquisition order and a bone reset."""
    number = np.zeros(len(events), dtype=np.int8)
    anchored = False
    seen_bone = False
    count = 0
    for i, event in enumerate(events):
        if event == SACRUM:
            anchored, seen_bone, count = True, True, 0
        elif event == BONE and anchored:
            seen_bone = True
        elif event == GAP and anchored:
            if seen_bone:
                count += 1
                seen_bone = False
            number[i] = count if count <= 5 else 0
    return number


def gap_tracks(events, longitudinal_mm, merge_mm):
    longitudinal = np.asarray(longitudinal_mm)
    locations = np.flatnonzero(events == GAP)
    bone = longitudinal[events == BONE]
    groups = []
    for frame in locations[np.argsort(longitudinal[locations], kind="stable")]:
        if groups:
            start, last = longitudinal[[groups[-1][0], groups[-1][-1]]]
            intermediate = np.any((bone > last + 1) & (bone < longitudinal[frame] - 1))
            if longitudinal[frame] - start <= merge_mm and not intermediate:
                groups[-1].append(int(frame))
                continue
        groups.append([int(frame)])
    return [Track(tuple(v), float(np.median(longitudinal[v]))) for v in groups]


def has_coverage(left, right, observed, maximum_gap_mm):
    inside = observed[(observed > left) & (observed < right)]
    return bool(np.max(np.diff(np.r_[left, np.sort(inside), right])) <= maximum_gap_mm)


def spatial(events, longitudinal_mm, *, merge_mm, maximum_gap_mm, valid=None, verified_anchor=None):
    """Keep absolute ambiguity when a chain from caudal support is incomplete.

    Positive counts are ordinal indices from Sacrum, with one meaning the
    L5–S1 interval. Zero means that an absolute ordinal is unsupported.
    """
    events = np.asarray(events)
    coords = np.asarray(longitudinal_mm, dtype=float)
    valid = np.isfinite(coords) if valid is None else np.asarray(valid, dtype=bool) & np.isfinite(coords)
    events = np.where(valid, events, UNKNOWN)
    tracks = gap_tracks(events, coords, merge_mm)
    accepted = np.flatnonzero(events == SACRUM)
    if verified_anchor is not None:
        accepted = np.intersect1d(accepted, verified_anchor)
    anchor = float(coords[accepted].max()) if len(accepted) else None
    bone = coords[events == BONE]
    assigned = np.zeros(len(events), dtype=np.int8)
    # Unknown frames do not prove a fully observed anatomical transition.
    resolved_poses = coords[valid & (events >= 0)]
    audit = []
    connected = anchor is not None
    previous = anchor
    for k, track in enumerate(tracks, 1):
        station = track.longitudinal_mm
        reason = "observed"
        if previous is None:
            reason = "missing_anchor"
        elif station <= previous:
            reason = "inconsistent_order"
        elif not has_coverage(previous, station, resolved_poses, maximum_gap_mm):
            reason = "coverage_gap"
        elif k > 1 and not np.any((bone > previous) & (bone < station)):
            reason = "missing_intervening_bone"
        elif k > 5:
            reason = "unsupported_ordinal"
        connected &= reason == "observed"
        ordinal = k if connected else 0
        assigned[list(track.frames)] = ordinal
        last_possible = 5 - (len(tracks) - k)
        plausible = [ordinal] if ordinal else list(range(k, last_possible + 1))
        audit.append({"frames": list(track.frames), "longitudinal_mm": station,
                      "relative_track": k, "absolute_ordinal": ordinal,
                      "ordinal_hypotheses": plausible, "reason": reason,
                      "absolute_reason": reason if reason != "observed" or ordinal else "earlier_transition_uncertain"})
        previous = station
    return assigned, audit


def observed_oracles(events, anonymous_truth, coordinates, valid, verified_sacral_frames, cfg):
    """Evaluate only the gap and Sacrum events visible in the supplied frames."""
    gap = events == GAP
    oracle_1 = sequential(events)
    oracle_2, tracks_2 = spatial(events, coordinates, valid=valid, merge_mm=cfg["merge_mm"],
                                 maximum_gap_mm=cfg["max_sweep_discontinuity_mm"])
    oracle_3, tracks_3 = spatial(events, coordinates, valid=valid, merge_mm=cfg["merge_mm"],
                                 maximum_gap_mm=cfg["max_sweep_discontinuity_mm"],
                                 verified_anchor=verified_sacral_frames)
    gap_ids = np.unique(anonymous_truth[gap])
    complete = np.array_equal(gap_ids, np.arange(1, 6)) and bool(len(verified_sacral_frames))
    arms = {}
    for name, values, tracks in (("O1", oracle_1, []), ("O2", oracle_2, tracks_2), ("O3", oracle_3, tracks_3)):
        comparable = gap & (anonymous_truth > 0)
        arms[name] = dict(correct=int(np.sum(comparable & (values == anonymous_truth))),
                          observed=int(comparable.sum()), assigned=int(np.sum(comparable & (values > 0))),
                          partial_exact=bool(comparable.any() and np.all(values[comparable] == anonymous_truth[comparable])),
                          exact_sequence=bool(complete and np.all(values[comparable] == anonymous_truth[comparable])),
                          assignments=values.tolist(), tracks=tracks)
    return dict(eligible_complete=complete, distinct_events=int(len(gap_ids)), oracle=arms)
