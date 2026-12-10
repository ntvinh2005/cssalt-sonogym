"""Infer ordinal tracks before aligning their relative positions."""

from collections import defaultdict
from functools import lru_cache
from itertools import combinations
from math import log1p, sqrt, tanh

from .stage1_landmark_v132_rules import TRACKS, TRACK_FAMILY
from .stage1_landmark_v133_priors import pair_evidence


def _track_spacing(name, prior):
    fitting = prior.get("track_spacing", {}).get(name, {})
    center = fitting.get("median_mm", prior["spacing"])
    scale = max(.20 * center, fitting.get("scale_mm", .29 * center))
    return center, scale


def _representative(group, by_id):
    return min(group, key=lambda cid: (-by_id[cid]["reliability"], cid))


def _gap_cost(delta, steps, cadence, scale, penalty):
    error = (delta / steps - cadence) / scale
    return .50 * log1p(error * error) * sqrt(steps) + penalty * (steps - 1)


def _track_path(groups, slots, score, by_id, direction, cadence, scale, penalty):
    if direction == "backward":
        groups = tuple(tuple(sorted(r)) for r in reversed(groups))
        slots = tuple(slots[-1] - i for i in reversed(slots))
    else:
        groups = tuple(tuple(sorted(r)) for r in groups)
    positions = []
    events = []
    for group, slot in zip(groups, slots, strict=True):
        key = _representative(group, by_id)
        row = by_id[key]
        position = {"slot": slot, "members": list(group), "representative": key,
                    "center": row["s_common"], "weight": row["reliability"]}
        if positions:
            previous = positions[-1]
            gap = slot - previous["slot"]
            delta = position["center"] - previous["center"]
            gap_evidence = {"from": previous["representative"], "to": key,
                            "steps": gap, "delta_mm": delta,
                            "cost": _gap_cost(delta, gap, cadence, scale, penalty)}
            position["gap_hypotheses"] = [gap_evidence]
            events.append({**gap_evidence, "kind": "consecutive" if gap == 1 else "missing"})
        for duplicate in group:
            if duplicate != key:
                events.append({"from": key, "to": duplicate, "steps": 0, "kind": "duplicate",
                               "delta_mm": abs(by_id[duplicate]["s_common"] - row["s_common"])})
        positions.append(position)
    used = {c for g in groups for c in g}
    return {"positions": positions, "score": score, "transitions": events,
            "missing_slots": [j for j in range(slots[-1]+1) if j not in slots],
            "rejected": sorted(by_id.keys() - used), "direction": direction}


def _track_search(rows, cadence, scale, max_slots, cfg, direction, before_cap=None):
    """Bound alternatives by consumed slots and retained positions at each observation."""
    if not rows:
        return []
    by_id = {r["id"]: r for r in rows}
    penalty = cfg.get("ordinal_gap_cost", .30)
    width = cfg.get("ordinal_track_beam_per_span", 4)
    limit = cfg.get("ordinal_track_hypotheses", 8)
    states = [(0., (), ())]
    for row in rows if direction == "forward" else reversed(rows):
        cid, reliability = row["id"], row["reliability"]
        incoming = defaultdict(list)
        for score, groups, slots in states:
            skip = (score - .16 * reliability, groups, slots)
            incoming[(slots[-1], len(slots)) if slots else (-1, 0)].append(skip)
            reward = .56 + .57 * reliability
            if not groups:
                incoming[(0, 1)].append((score + reward, ((cid,),), (0,)))
                continue
            last = by_id[_representative(groups[-1], by_id)]
            delta = abs(row["s_common"] - last["s_common"])
            # Associate a fragment as one alternative while retaining its original identity.
            duplicate_cost = .70 * log1p((delta / (.22 * cadence)) ** 2)
            duplicate = (score + .19 * reliability - duplicate_cost,
                         (*groups[:-1], (*groups[-1], cid)), slots)
            incoming[(slots[-1], len(slots))].append(duplicate)
            for step in range(1, max_slots - slots[-1]):
                end = slots[-1] + step
                cost = _gap_cost(delta, step, cadence, scale, penalty)
                incoming[(end, len(slots)+1)].append(
                    (score + reward - cost, (*groups, (cid,)), (*slots, end)))
        states = [s for seq in incoming.values() for s in sorted(seq, reverse=True)[:width]]

    ordered = sorted((s for s in states if s[1]), reverse=True)
    if before_cap is not None:
        before_cap.extend(_track_path(groups, slots, score, by_id, direction, cadence, scale, penalty)
                          for score, groups, slots in ordered)
    # Preserve the leading alternatives and reserve several alternatives with distinct spans.
    diverse = {}
    for item in ordered:
        slots = item[2]
        diverse.setdefault((slots[-1], len(slots)), item)
    selected = list(dict.fromkeys((*ordered[:max(1, limit//2)], *diverse.values(), *ordered)))
    return [_track_path(groups, slots, score, by_id, direction, cadence, scale, penalty)
            for score, groups, slots in selected[:limit]]


def independent_tracks(rows, prior, oldcfg, cfg):
    """Estimate each original track separately with forward and backward hypotheses."""
    result = {}
    for name in TRACKS:
        source = sorted((r for r in rows if r["track"] == name),
                        key=lambda r: (r["s_common"], r["id"]))
        eligible = [r for r in source if r["point_count"] >= oldcfg["minimum_points"]]
        cadence, scale = _track_spacing(name, prior)
        args = (eligible, cadence, scale, oldcfg["lumbar_levels"], cfg)
        forward = _track_search(*args, "forward")
        reverse = _track_search(*args, "backward")
        result[name] = {"positions": forward[0]["positions"] if forward else [],
                        "hypotheses": forward, "reverse_hypotheses": reverse,
                        "rejected": [r["id"] for r in source if r["point_count"] < oldcfg["minimum_points"]],
                        "spacing_mm": cadence, "scale_mm": scale}
    return result


def _signature(positions):
    return tuple((p["slot"], tuple(p["members"])) for p in positions)


def _options(track, limit):
    """Deduplicate equivalent directions and softly support bidirectional agreement."""
    alternatives = {}
    for option in (*track["hypotheses"], *track["reverse_hypotheses"]):
        signature = _signature(option["positions"])
        if signature not in alternatives:
            alternatives[signature] = (option, set())
        current, directions = alternatives[signature]
        directions.add(option["direction"])
        if option["score"] > current["score"]:
            alternatives[signature] = (option, directions)
    result = [{**option, "directions": sorted(directions),
               "score": option["score"] + (.10 if len(directions)==2 else 0.)}
              for option, directions in alternatives.values()]
    return sorted(result, key=lambda p: (-p["score"], _signature(p["positions"])))[:limit]


def align_tracks(rows, tracks, prior, cfg, priors, *, compatibility="longitudinal",
                 vote="weighted", families=(0, 1, 2), single=False, pair_score=None,
                 absolute_score=None, audit=None, before_output=None, transition_score=None):
    """Align each retained ordinal path by an integer offset within the five slots."""
    if compatibility not in {"longitudinal", "extent", "3d", "none"}:
        raise ValueError(f"Unknown ordinal compatibility mode {compatibility!r}")
    if vote not in {"ordinary", "weighted"}:
        raise ValueError(f"Unknown ordinal consensus mode {vote!r}")
    by_id = {r["id"]: r for r in rows}
    spacing = prior["spacing"]
    max_slots = 5
    pair_weight = cfg.get("ordinal_soft_pair_weight", .38)
    family_cap = cfg.get("ordinal_family_cap", 1.25)
    search_width = cfg.get("ordinal_alignment_beam", 14)
    local_width = cfg.get("ordinal_track_hypotheses", 8)
    output_width = cfg.get("ordinal_alignment_hypotheses", 12)
    active = [name for name in TRACKS if TRACK_FAMILY[name] in families and tracks[name]["hypotheses"]]
    options = {name: _options(tracks[name], local_width) for name in active}
    active.sort(key=lambda name: (-options[name][0]["score"], name))
    if single:
        active = active[:1]
    if not active:
        return []

    @lru_cache(maxsize=None)
    def pair(a, b):
        if pair_score is not None:
            return tanh(pair_score(a, b))
        if compatibility == "none":
            return 0.
        first, second = by_id[a], by_id[b]
        if priors is None:
            residual = abs(first["s_common"] - second["s_common"]) / spacing
            return tanh(1. - 4. * residual)
        value = pair_evidence(first, second, priors, compatibility)["score"]
        return tanh(value)

    @lru_cache(maxsize=None)
    def group(members):
        support = defaultdict(float)
        weights = [max(.08, by_id[c]["reliability"]) for c in members]
        for cid, weight in zip(members, weights, strict=True):
            support[by_id[cid]["part"]] += weight if vote == "weighted" else .67
        votes = sum(min(family_cap, w) for w in support.values())
        agreement = sum(pair(*p) for p in combinations(members, 2))
        divisor = len(members) * (len(members)-1)/2
        soft = agreement / divisor if divisor else 0.
        center = sum(by_id[c]["s_common"] * w for c, w in zip(members, weights, strict=True)) / sum(weights)
        reward = .64 * votes + .16 * (len(support)-1) + pair_weight * soft
        return center, reward, votes, soft

    # A state is a tuple of (track, offset, hypothesis-index) choices.
    beam = [(0., (), (), None, 0.)]
    used_options = {}
    for name in active:
        used_options[name] = options[name]
        next_states = {}
        for previous_score, assignments, slots, first_level, previous_geometry in beam:
            for h, hypothesis in enumerate(options[name]):
                additions = [(p["slot"], p["representative"]) for p in hypothesis["positions"]]
                for offset in range(-max_slots+1, max_slots) if slots else (0,):
                    if audit is not None:
                        audit["considered"] += 1
                    minimum = min(slots[0][0], offset) if slots else 0
                    maximum = max(slots[-1][0], offset+additions[-1][0]) if slots else additions[-1][0]
                    if maximum-minimum >= max_slots:
                        if audit is not None:
                            audit["span"] += 1
                        continue
                    if first_level is not None and not (maximum < first_level <= max_slots+minimum):
                        if audit is not None:
                            audit["absolute_range"] += 1
                        continue
                    merged = dict(slots)
                    for slot, cid in additions:
                        index = slot + offset
                        merged[index] = tuple(sorted((*merged.get(index, ()), cid)))
                    normalized = tuple((i-minimum, members) for i,members in sorted(merged.items()))
                    positions = [(slot, *group(members)[:2]) for slot, members in normalized]
                    if any(k[1] >= j[1] for k, j in zip(positions, positions[1:])):
                        if audit is not None:
                            audit["order"] += 1
                        continue
                    path = tuple((t, d-minimum, q) for t,d,q in assignments) + ((name,offset-minimum,h),)
                    reward = sum(v[2] for v in positions)
                    for a,b in zip(positions, positions[1:]):
                        reward -= .45 * _gap_cost(b[1]-a[1], b[0]-a[0], spacing, .29*spacing, .30)
                    # Track scores distinguish local ordinal variants without overpowering consensus.
                    reward += .34 * sum(used_options[t][q]["score"] for t,_,q in path)
                    if transition_score is not None:
                        reward += transition_score(normalized)
                    starts = ((None,) if absolute_score is None else
                              range(maximum+1,max_slots+1) if first_level is None else
                              (first_level-minimum,))
                    for start in starts:
                        key = (start, normalized)
                        bonus = 0. if start != 5 else absolute_score(normalized[0][1])
                        state = (reward+bonus, path, normalized, start, reward)
                        if audit is not None:
                            audit["expanded"] += 1
                            audit["duplicate_state"] += int(key in next_states)
                        if key not in next_states or state[0] > next_states[key][0]:
                            next_states[key] = state
            # Omitting a track keeps the same measured score and absolute interpretation.
            if slots:
                candidate = (previous_score, assignments, slots, first_level, previous_geometry)
                key = (first_level,slots)
                if key not in next_states or candidate[0]>next_states[key][0]:
                    next_states[key] = candidate
        ranked = sorted(next_states.values(), key=lambda x: (-x[0], x[2], x[1], x[3] or 0))
        shapes = {}
        for state in ranked:
            shape = (state[3], tuple(slot for slot, _ in state[2]))
            shapes.setdefault(shape, state)
        if audit is not None:
            audit["visited_unique"] += len(ranked)
            audit["beam_pruned"] += max(0,len(ranked)-search_width)
        diverse = list(dict.fromkeys((*ranked[:max(1, search_width//2)], *shapes.values(), *ranked)))
        beam = sorted(diverse[:search_width], key=lambda x: (-x[0], x[2], x[1], x[3] or 0))
    if before_output is not None:
        for _,selections,slots,_,_ in ranked:
            positions = defaultdict(list)
            for name,offset,i in selections:
                for p in options[name][i]["positions"]:
                    positions[p["slot"]+offset].extend(p["members"])
            before_output.append({"positions":[{"slot":slot,"members":positions[slot]} for slot,_ in slots]})
    results = []
    for score, selections, slots, start, geometry in beam[:output_width]:
        chosen = [(name,d,options[name][h]) for name,d,h in selections]
        representatives = {}
        by_slot = {}
        for name, offset, hypothesis in chosen:
            for p in hypothesis["positions"]:
                representatives[p["representative"]] = p
                by_slot.setdefault(p["slot"]+offset, []).append(name)
        output = []
        observations = set()
        for slot, members in slots:
            center, reward, vote_count, soft = group(members)
            names = sorted(by_slot[slot])
            families_present = sorted({TRACK_FAMILY[t] for t in names})
            fragments = [{"id": c, "kept": key} for key in members
                         for c in representatives[key]["members"] if c != key]
            observations.update(members)
            observations.update(d["id"] for d in fragments)
            output.append({"slot": slot,"center": center,"members": list(members),"tracks": names,
                "families": families_present, "missing_tracks": [t for t in active if t not in names],
                "support": min(1., vote_count/3.5), "quality": max(by_id[c]["reliability"] for c in members),
                "reward": reward, "soft_compatibility": soft, "bilateral": len(names)>len(families_present),
                "duplicate_ids": [r["id"] for r in fragments], "suppression": fragments,
                "lanes": sorted({lane for c in members for lane in by_id[c].get("lanes", ())})})
        results.append({"positions": output, "score": score,
                        **({"first_level":start,"geometry_score":geometry} if start is not None else {}),
                        "tracks_used": [name for name, _, _ in chosen],
                        "track_choices": {name: {"offset": offset,
                                                  "positions": p["positions"],
                                                  "directions": p["directions"]}
                                          for name,offset,p in chosen},
                        "transitions": {name: p["transitions"] for name,_,p in chosen},
                        "missing_slots": [j for j in range(slots[-1][0]+1) if j not in dict(slots)],
                        "duplicate_ids": sorted(c for p in output for c in p["duplicate_ids"]),
                        "rejected": sorted(by_id.keys()-observations), "source": "track-first"})
    return results


def build(rows, prior, oldcfg, cfg, priors, **kwargs):
    tracks = independent_tracks(rows, prior, oldcfg, cfg)
    return tracks, align_tracks(rows, tracks, prior, cfg, priors, **kwargs)
