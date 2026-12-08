"""Build anatomy-balanced geometry profiles from only the declared fitting IDs."""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from run_stage1_confirmation import file_sha256, read_json
from .stage1_landmark_v6_data import check, sealed
from .stage1_landmark_v81_data import receipt
from .stage1_landmark_v13_data import ARMS
from .stage1_landmark_v13_rules import descriptors as actor_descriptors, sacral_support
from .stage1_landmark_v131_anchor import bias_stats
from .stage1_landmark_v131_evaluate import reference_domains
from .stage1_landmark_v131_run import case_context, qualified_anchor
from .stage1_landmark_v132_rules import TRACKS, correction, descriptors
from .stage1_landmark_v133_priors import _start_profiles, fit_records, pair_features
from .stage1_landmark_v134b_data import development

ORIGINAL = Path("experiments/multi_anatomy/stage1_model_b_v13/protocol.json")
LEGACY = Path("experiments/multi_anatomy/stage1_model_b_v13_2/protocol.json")
ORDINAL = Path("experiments/multi_anatomy/stage1_model_b_v13_4a/protocol.json")


def geometry(item, original):
    xyz, visits = case_context(item, original)
    result = {}
    for arm, actor in item[3].items():
        probability = actor["probability"].copy()
        probability[actor["semantic"] == 4] = 0
        anchor = sacral_support(xyz, probability, original)
        rows = actor_descriptors(xyz, actor["semantic"], probability, actor["membership"], visits, anchor, original)
        result[arm] = {"anchor": anchor, "rows": rows}
    return xyz, result


def central_geometry(xyz, reference):
    levels = {}
    for level in range(1, 6):
        parts = defaultdict(list)
        for q in reference["references"]:
            if q["eligible"] and q["identity"].startswith(f"L{level}_"):
                parts[q["part"]].append(float(np.median(xyz[q["vertices"],0])))
        if parts:
            levels[level] = {part: float(np.median(values)) for part, values in parts.items()}
    return levels


def qualified_owners(actor, rows, reference):
    target = reference_domains(reference)["target_semantic"]
    owners = {}
    for row in rows:
        usable = target & (actor["membership"] == row["id"])
        values = reference["owner"][usable]
        if len(values) < 3:
            continue
        sizes = np.bincount(values, minlength=6)
        majority = int(sizes.argmax())
        if sizes[majority] >= .85*len(values) and (reference["part"][usable] == row["part"]).sum() >= .85*len(values):
            owners[row["id"]] = majority
    return owners


def level_counts(actor, reference):
    qualified = reference_domains(reference)["target_semantic"]
    membership = actor["membership"]
    targets = reference["owner"]
    present = qualified & (membership >= 0)
    clusters, inverse = np.unique(membership[present], return_inverse=True)
    counts = np.zeros((len(clusters), 6), dtype=int)
    np.add.at(counts, (inverse, targets[present]), 1)
    return {int(i): row.tolist() for i, row in zip(clusters, counts, strict=True)}


def cache(root, out):
    manifest = sealed(out/"inventory.json")
    ids = sum((manifest["groups"][name] for name in ("D16","D12-Graph")), [])
    original = read_json(ORIGINAL)
    hashes = {}
    for item, ref in development(root, out, ids, references=True):
        sid = item[0]
        xyz, measured = geometry(item, original)
        receipt(out/"descriptors"/f"{sid}.json", measured)
        anchor = qualified_anchor(xyz, ref, original)
        evidence = {"anatomy": sid, "centers": central_geometry(xyz, ref), "reference_edge": anchor,
            "qualified_targets": int(reference_domains(ref)["target_semantic"].sum()),
            "reference_path": ref["reference_path"], "reference_sha256": ref["reference_sha256"],
            "owners": {arm: qualified_owners(item[3][arm], measured[arm]["rows"], ref) for arm in ARMS},
            "counts": {arm: level_counts(item[3][arm], ref) for arm in ARMS}}
        receipt(out/"fitting_evidence"/f"{sid}.json", evidence)
        hashes[sid] = {name: file_sha256(out/name/f"{sid}.json") for name in ("descriptors", "fitting_evidence")}
        print("Verified reference and measured descriptors", sid, flush=True)
    if set(hashes) != set(ids):
        raise ValueError("Reference-qualified evidence did not cover the frozen D28")
    receipt(out/"evidence.json", {"anatomies": hashes, "inventory_sha256": file_sha256(out/"inventory.json")})


def read_cache(out, ids, *, with_reference=False):
    manifest = sealed(out/"evidence.json")
    check(out/"inventory.json", manifest["inventory_sha256"])
    data = {}
    for sid in sorted(ids):
        path = out/"descriptors"/f"{sid}.json"
        check(path, manifest["anatomies"][sid]["descriptors"])
        actor = sealed(path)
        if not with_reference:
            data[sid] = actor
            continue
        path = out/"fitting_evidence"/f"{sid}.json"
        check(path, manifest["anatomies"][sid]["fitting_evidence"])
        data[sid] = actor, sealed(path)
    return data


def overview(records):
    offset_samples = defaultdict(list)
    spacing_samples = {}
    gap_samples = {}
    for sid, (_, ref) in records.items():
        centers = {int(level): float(np.median(list(parts.values()))) for level,parts in ref["centers"].items()}
        shifts = defaultdict(list)
        for level, parts in ref["centers"].items():
            if len(parts) > 1:
                for p, value in parts.items():
                    shifts[int(p)].append(value-centers[int(level)])
        for p, values in shifts.items():
            offset_samples[p].append(float(np.median(values)))
        distances = [centers[i-1]-centers[i] for i in range(2,6) if i-1 in centers and i in centers]
        good = [value for value in distances if 10 < value < 60]
        if good:
            spacing_samples[sid] = float(np.median(good))
        if ref["reference_edge"]["valid"] and 5 in centers:
            gap_samples[sid] = centers[5]-ref["reference_edge"]["s"]
    gap, spacing = np.array(list(gap_samples.values())), np.array(list(spacing_samples.values()))
    if len(gap)<5 or len(spacing)<5 or set(offset_samples)!=set(range(3)):
        raise ValueError("Insufficient independent fitting evidence for spacing")
    return {"spacing":float(np.median(spacing)), "gap":float(np.median(gap)),
            "gap_sd":max(5., float(1.4826*np.median(abs(gap-np.median(gap))))),
            "spacing_scale":float(1.4826*np.median(abs(spacing-np.median(spacing)))),
            "offset":[float(np.median(offset_samples[p])) for p in range(3)],
            "spacing_anatomies":len(spacing), "gap_anatomies":len(gap),
            "offset_anatomies":[len(offset_samples[p]) for p in range(3)]}


def per_arm(records, arm, prior, old):
    anchors = [{"anatomy":sid, "predicted":actor[arm]["anchor"], "reference":ref["reference_edge"]}
               for sid,(actor,ref) in records.items()]
    bias = bias_stats(anchors)
    pairs = []
    starts = {}
    cadence = defaultdict(list)
    for sid, (actor, ref) in records.items():
        measured = actor[arm]
        rows = descriptors(measured["rows"], prior, old)
        owners = {int(k):v for k,v in ref["owners"][arm].items()}
        qualified = [r for r in rows if r["id"] in owners]
        for i, first in enumerate(qualified):
            for second in qualified[i+1:]:
                delta = abs(owners[first["id"]]-owners[second["id"]])
                pairs.append({**pair_features(first,second), "anatomy":sid,
                              "category": ("same" if delta == 0 else "adjacent" if delta == 1 else "distant")})
        edge = correction(measured["anchor"],bias,old)
        start = {}
        for level in range(1,6):
            family = {}
            for part, name in enumerate(("TP","SAP","SP")):
                choices = [r for r in qualified if r["part"]==part and owners[r["id"]]==level]
                if choices and edge["valid"]:
                    by_track = {}
                    for r in sorted(choices, key=lambda q:(-q["reliability"],q["id"])):
                        by_track.setdefault(r["track"],r)
                    family[name] = float(np.median([r["s_common"] for r in by_track.values()])-edge["s"])
            if family:
                start[str(level)] = {**family,"consensus":float(np.median(list(family.values())))}
        starts[sid] = start
        for track in TRACKS:
            coords = defaultdict(list)
            for r in qualified:
                if r["track"] == track:
                    coords[owners[r["id"]]].append(r["s_common"])
            center = {i:float(np.median(v)) for i,v in coords.items()}
            steps = [center[i-1]-center[i] for i in range(2,6) if i-1 in center and i in center]
            good = [s for s in steps if 10 < s < 60]
            if good:
                cadence[track].append(float(np.median(good)))
    track_spacing = {}
    for name in TRACKS:
        obs = np.array(cadence[name])
        center = float(np.median(obs)) if len(obs) >= 4 else prior["spacing"]
        mad = float(1.4826*np.median(abs(obs-center))) if len(obs) >= 4 else 0.
        track_spacing[name] = {"median_mm":center,"scale_mm":max(.17*prior["spacing"],mad),"anatomies":len(obs)}
    return {"bias":bias, "prior":{**prior,"track_spacing":track_spacing},
            "pairs":fit_records(pairs),"start":_start_profiles(starts),
            "relation_anatomies":len({r["anatomy"] for r in pairs}),
            "fitting_ids":sorted(records)}


def fit(records, ids, old):
    if set(records)!=set(ids) or len(records)!=len(ids):
        raise ValueError("Fitting references differ from the declared partition")
    common = overview(records)
    return {arm: per_arm(records,arm,common,old) for arm in ARMS}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("out", type=Path)
    args = cli.parse_args()
    cache(args.root, args.out)
