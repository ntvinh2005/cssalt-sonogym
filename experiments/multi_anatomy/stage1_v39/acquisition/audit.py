"""Verify V35 routes and test what archived complementary scans can add."""

import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path

import numpy as np


SACRUM = 0
GAP = 1
REQUIRED_ORDINALS = frozenset(range(1, 6))


def digest(path):
    hashed = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            hashed.update(block)
    return hashed.hexdigest()


def read_sealed(path):
    if digest(path) != path.with_suffix(".sha256").read_text().split()[0]:
        raise ValueError(f"Invalid receipt for {path}")
    return json.loads(path.read_text())


def read_csv(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def count_true(rows, field):
    return sum(row[field] == "True" for row in rows)


def sum_field(rows, field):
    return sum(int(row[field] or 0) for row in rows)


def summarize_archive(root):
    dataset = read_sealed(root / "dataset" / "dataset.json")
    map_seal = read_sealed(root / "results" / "actor_seal.json")
    counting = read_csv(root / "results" / "counting.csv")
    maps = read_csv(root / "results" / "map_accuracy.csv")
    measured, tracks, map_rows = {}, [], []
    for entry in dataset["records"]:
        anatomy, domain = entry["case"], entry["arm"]
        if entry["role"] == "fit":
            continue
        path = root / "results" / "actor" / anatomy / domain / "map.json"
        if entry["status"] == "measured":
            case_key = f"{anatomy}/{domain}"
            if digest(path) != map_seal[case_key]:
                raise ValueError(f"Result differs from actor seal: {path}")
            card = read_sealed(path)
            npz = path.with_suffix(".npz")
            if digest(npz) != card["arrays"]:
                raise ValueError(f"Array receipt differs from actor map: {npz}")
            with np.load(npz, allow_pickle=False) as arr:
                for arm in ("unrestricted", "safeguarded"):
                    if any(arr[arm] != arr["baseline"]):
                        raise ValueError(f"V35 map changed relative to baseline: {npz}, {arm}")
            record = {**entry, **{
                "actor_anchor": card["anchor"], "actor_claims": len(card["claim"]),
                "actor_linked_evidence": len(card["evidence"]),
                "actor_whole_chain": card["whole_chain"],
                "actor_sha256": map_seal[case_key]}}
            measured[anatomy, domain] = record
            map_rows.append(record)
        else:
            map_rows.append({**entry, "actor_anchor": "", "actor_claims": "",
                             "actor_linked_evidence": "", "actor_whole_chain": "",
                             "actor_sha256": ""})
    for role in ("validation", "held"):
        for domain in ("direct", "sweep"):
            actual = [r for r in counting if r["role"] == role and r["domain"] == domain
                      and r["method"] == "C4-Relative" and r["support"] == "own_predictions"]
            fixed = [r for r in maps if r["role"] == role and r["domain"] == domain]
            incumbent = [r for r in fixed if r["method"] == "V34"]
            challenger = [r for r in fixed if r["method"] == "unrestricted"]
            track = {
                "role": role, "domain": domain, "attempted": len(actual),
                "measured": sum(r["status"] == "measured" for r in actual),
                "qualified_complete": count_true(actual, "eligible_complete"),
                "exact_complete": count_true(actual, "exact"),
                "observed_anchor": count_true(actual, "anchor"),
            }
            for field in ("ordinals_correct", "ordinals_assigned", "qualified_gap_frames",
                          "true_gap_frames", "false_gap_frames", "unadjudicated_gap_frames",
                          "duplicates", "merged", "spurious", "unadjudicated_tracks", "missed"):
                track[field] = sum_field(actual, field)
            track.update({
                "V34_lumbar": sum_field(incumbent, "lumbar"),
                "V35_lumbar": sum_field(challenger, "lumbar"),
                "lumbar_denominator": sum_field(incumbent, "denominator"),
                "joint_gained": sum_field(challenger, "lumbar_gained"),
                "joint_damaged": sum_field(challenger, "lumbar_damaged"),
                "changed_vertices": sum_field(challenger, "changed_vertices"),
            })
            tracks.append(track)
    return measured, tracks, map_rows


def route_measurements(root, anatomy, domain, actor):
    directory = root / "dataset" / anatomy / domain
    observed = read_sealed(directory / "observations.json")
    reference = read_sealed(directory / "supervision.json")
    actor_map = read_sealed(root / "results" / "actor" / anatomy / domain / "map.json")
    if observed["arrays"] != reference["measurements"] or observed["arrays"] != actor_map["scan"]:
        raise ValueError(f"Actor and evaluator image lineage differs: {directory}")
    observation_data = directory / "observations.npz"
    reference_data = directory / "supervision.npz"
    if digest(reference_data) != reference["arrays"] or digest(observation_data) != observed["arrays"]:
        raise ValueError(f"Array integrity failure: {directory}")
    with np.load(reference_data, allow_pickle=False) as data:
        event, ordinal = data["event"], data["ordinal"]
    with np.load(observation_data, allow_pickle=False) as data:
        position, rotation, lanes = data["position"], data["rotation"], data["lane"]
    if not (actor["registered"] == len(event) == len(position) == len(lanes) == len(rotation)):
        raise ValueError(f"Observation row correspondence differs: {directory}")
    return event, ordinal, position, rotation, lanes


def qualified(events, ordinals, selection):
    event = events[selection]
    ordinal = ordinals[selection]
    return frozenset(ordinal[event == GAP].tolist()), int((event == SACRUM).sum())


def codes(values):
    return ",".join(str(value) for value in sorted(values))


def eligible(ordinals, sacrum):
    return ordinals == REQUIRED_ORDINALS and sacrum >= 2


def paired_complement(root, measured):
    results = []
    for anatomy in sorted({case for case, domain in measured if domain == "sweep"}):
        direct, sweep = (measured[anatomy, domain] for domain in ("direct", "sweep"))
        de, do, dp, dr, dl = route_measurements(root, anatomy, "direct", direct)
        se, so, sp, sr, sl = route_measurements(root, anatomy, "sweep", sweep)
        budget = min(len(de), len(se))
        # Selection uses only route length and acquisition order, fixed independently of labels.
        direct_idx = np.arange(budget) * len(de) // budget
        sweep_idx = np.arange(budget) * len(se) // budget
        d_full, d_anchor = qualified(de, do, slice(None))
        s_full, s_anchor = qualified(se, so, slice(None))
        d_equal, d_equal_anchor = qualified(de, do, direct_idx)
        s_equal, s_equal_anchor = qualified(se, so, sweep_idx)
        # Check pose duplication and independence without ultrasound or evaluator labels.
        exact_repeat = np.array([
            np.any(np.all(np.isclose(position, dp, atol=1e-6, rtol=0), axis=1)
                   & np.all(np.isclose(rotation, dr, atol=1e-6, rtol=0),
                            axis=tuple(range(1, dr.ndim))))
            for position, rotation in zip(sp, sr)
        ])
        results.append({
            "anatomy": anatomy, "role": direct["role"],
            "direct_frames": len(de), "sweep_frames": len(se), "equal_frame_budget": budget,
            "direct_unique_lane_ids": len(np.unique(dl)), "sweep_unique_lane_ids": len(np.unique(sl)),
            "sweep_exact_pose_repeats": int(exact_repeat.sum()),
            "direct_full_ordinals": codes(d_full), "sweep_full_ordinals": codes(s_full),
            "sweep_new_ordinals": codes(s_full - d_full),
            "full_union_ordinals": codes(d_full | s_full),
            "direct_full_sacrum_frames": d_anchor, "sweep_full_sacrum_frames": s_anchor,
            "direct_full_L5_S1": int(((de == GAP) & (do == 1)).sum()),
            "sweep_full_L5_S1": int(((se == GAP) & (so == 1)).sum()),
            "direct_qualified_complete": eligible(d_full, d_anchor),
            "sweep_qualified_complete": eligible(s_full, s_anchor),
            "union_qualified_complete": eligible(d_full | s_full, d_anchor + s_anchor),
            "direct_equal_ordinals": codes(d_equal), "sweep_equal_ordinals": codes(s_equal),
            "direct_equal_sacrum_frames": d_equal_anchor, "sweep_equal_sacrum_frames": s_equal_anchor,
            "direct_equal_qualified_complete": eligible(d_equal, d_equal_anchor),
            "sweep_equal_qualified_complete": eligible(s_equal, s_equal_anchor),
            "direct_actor_anchor": direct["actor_anchor"], "sweep_actor_anchor": sweep["actor_anchor"],
            "direct_actor_linked_evidence": direct["actor_linked_evidence"],
            "sweep_actor_linked_evidence": sweep["actor_linked_evidence"],
            "direct_actor_claims": direct["actor_claims"], "sweep_actor_claims": sweep["actor_claims"],
        })
    return results


def oracle_diagnostics(root):
    oracle = read_csv(root / "audit_surfaces" / "oracles.csv")
    failures = read_csv(root / "audit_surfaces" / "failure_ledger.csv")
    summary = []
    for arm in sorted({row["arm"] for row in oracle}):
        selected = [row for row in oracle if row["arm"] == arm]
        row = {"arm": arm, "anatomies": len(selected)}
        for field in ("ordinals_correct", "ordinals_assigned", "qualified_gap_frames",
                      "linked_instances", "recoverable", "damaged"):
            row[field] = sum_field(selected, field)
        summary.append(row)
    diagnosis = [{"diagnosis": label, "events": count} for label, count in
                 Counter(row["diagnosis"] for row in failures).most_common()]
    return summary, diagnosis


def main(root, output):
    output.mkdir(parents=True, exist_ok=True)
    measured, tracks, maps = summarize_archive(root)
    write_csv(output / "counting_and_repair.csv", tracks)
    write_csv(output / "per_route.csv", maps)
    write_csv(output / "paired_view_availability.csv", paired_complement(root, measured))
    oracle, failures = oracle_diagnostics(root)
    write_csv(output / "oracle_summary.csv", oracle)
    write_csv(output / "event_failure_counts.csv", failures)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    main(args.archive, args.output)
