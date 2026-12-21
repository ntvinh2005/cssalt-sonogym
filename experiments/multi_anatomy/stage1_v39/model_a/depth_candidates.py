"""Frozen detector inference and physical candidate-capacity audit."""
import argparse
from collections import defaultdict
import csv
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path
from time import monotonic
from zipfile import ZipFile

import numpy as np
from scipy.spatial import cKDTree
import torch
import torch.nn.functional as F

from contracts import raster_round_trip
from real import evaluation_module
from score import checkpoint
from workflows.multi_anatomy.stage1_learned_surface import decode
from workflows.multi_anatomy.stage1_model_a_v2 import WideSurfaceUNet
from workflows.multi_anatomy.stage1_model_a_v3 import configuration


ARMS = ("HISTORICAL", "V3_CONTROL", "A", "B", "C", "D", "FULL")
METHODS = ("operational", "valid_top1", "window_mass", "top3", "top5")
MM = (.5, 1., 2., 3., 5.)
BINS = np.arange(0, 155.25, .25)


def write_json(path, record):
    path.write_text(json.dumps(record, indent=2, sort_keys=True, allow_nan=False)+"\n")


def write_csv(path, records):
    records = list(records)
    fields = list(dict.fromkeys(key for row in records for key in row))
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fields)
        writer.writeheader()
        writer.writerows(records)


def opened(args):
    code = args.v4/"experiments/multi_anatomy/stage1_model_a_v4/vendor/cavalcanti_v3.py"
    _, evaluator, tracker, _ = evaluation_module(code, args.external)
    evaluator.DATA = tracker.DATA = args.data
    evaluator.verify = lru_cache(maxsize=32)(evaluator.verify)
    roster = [r for r in evaluator.manifest().values() if r["partition"] == "heldout"]
    if len(roster) != 16 or len({r["subject_id"] for r in roster}) != 8:
        raise ValueError("Frozen cohort changed")
    return evaluator, roster


def preflight(args, evaluator, roster):
    result = {}
    for record in roster:
        mode = record["modality"]
        if mode in result:
            continue
        raster = evaluator.Raster(mode)
        checks = raster_round_trip(raster)
        raw = np.add.outer(np.arange(1080, dtype=np.float32)*.125,
                           np.arange(1920, dtype=np.float32)*.25)
        actual = raster.image(raw)
        expected = (raster.coords[0]+raster.y0)*.125 + (raster.coords[1]+raster.x0)*.25
        checks["physical_gradient_sampling_error"] = float(np.max(np.abs(
            actual[raster.valid]-expected[raster.valid])))
        if checks["physical_gradient_sampling_error"] > 1e-4:
            raise ValueError("Frozen adapter sampled at unexpected rows or columns")
        result[mode] = checks
    write_json(args.output/"a0_geometry.json", result)
    print("A0", result, flush=True)


def candidates(probabilities, valid, spacing, neighborhood):
    # Operational path uses the exact historical implementation and then masks invalid geometry.
    row, confidence, none = decode(probabilities, neighborhood)
    device = row.device
    cols = torch.arange(row.shape[1], device=device)
    admitted = (confidence >= .45) & (confidence > none) & valid[row, cols]
    depth = probabilities[:, :-1, :]
    valid_top = depth.masked_fill(~valid, -torch.inf).argmax(dim=1)
    valid_top = valid_top.masked_fill(~valid.any(dim=0), -1)
    window = round(1/spacing)
    per_row = F.avg_pool1d(depth.transpose(1, 2), 2*window+1, stride=1, padding=window)
    per_row = (per_row * (2*window+1)).transpose(1, 2)
    peaks, peak_mass = [], []
    eligible = valid[None].expand_as(depth).clone()
    coordinates = torch.arange(depth.shape[1], device=device)[None, :, None]
    separation = 2.0 / spacing
    for _ in range(5):
        scores = per_row.masked_fill(~eligible, -torch.inf)
        mass, peak = scores.max(dim=1)
        peaks.append(peak.masked_fill(~torch.isfinite(mass), -1))
        peak_mass.append(mass.masked_fill(~torch.isfinite(mass), 0))
        eligible &= (coordinates - peak[:, None, :]).abs() > separation
    pack = {
        "operational": row.masked_fill(~admitted, -1).to(torch.int16),
        "op_row": row.to(torch.int16), "op_confidence": confidence, "none": none,
        "valid_top1": valid_top.to(torch.int16), "ranked_peaks": torch.stack(peaks, dim=1).to(torch.int16),
        "peak_mass": torch.stack(peak_mass, dim=1),
    }
    return {key: value.cpu().numpy() for key, value in pack.items()}


def infer_scan(record, evaluator, models, hashes, args, cfg):
    scan = record["scan_id"]
    path = args.data/f"{scan}.labels.zip"
    evaluator.verify(path, record["labels_md5"])
    raster = evaluator.Raster(record["modality"])
    device = next(next(iter(models.values())).parameters()).device
    valid = torch.as_tensor(raster.valid, device=device)
    cache = args.output/"probabilities"/scan
    cache.mkdir(parents=True, exist_ok=True)
    models_out = {arm: defaultdict(list) for arm in models}
    normalized_hash = sha256()
    percentiles = []
    with ZipFile(path) as archive:
        entries = evaluator.file_map(archive)
        frames = np.array([entry[0] for entry in entries])
        probabilities = {
            arm: np.lib.format.open_memmap(cache/f"{arm}.probability.npy", mode="w+", dtype=np.float16,
                                           shape=(len(entries), 201, 150)) for arm in models}
        for start in range(0, len(entries), cfg["batch_size"]):
            chunk = entries[start:start+cfg["batch_size"]]
            images = [raster.image(evaluator.metaimage(archive, row[1])) for row in chunk]
            packed = evaluator.Batch(images).images
            normalized_hash.update(packed.tobytes())
            raw = np.asarray(images)
            all_levels = np.percentile(raw, [5, 95], axis=(1, 2)).T
            valid_levels = np.percentile(raw[:, raster.valid], [5, 95], axis=1).T
            percentiles.extend(np.column_stack((all_levels, valid_levels)).tolist())
            tensor = torch.from_numpy(packed.astype(np.float32)).to(device)
            with torch.inference_mode():
                for arm, model in models.items():
                    p = model(tensor).softmax(1)
                    decoded = candidates(p, valid, raster.scale, round(cfg["neighborhood_mm"]/raster.scale))
                    for key, values in decoded.items():
                        models_out[arm][key].append(values)
                    probabilities[arm][start:start+len(chunk)] = p.to(torch.float16).cpu().numpy()
    parity = {}
    for arm, arrays in models_out.items():
        probabilities[arm].flush()
        arrays = {name: np.concatenate(values) for name, values in arrays.items()}
        np.savez_compressed(cache/f"{arm}.candidates.npz", frame=frames, **arrays)
        old = args.v4/"artifacts/model-a-v4/cavalcanti_exploratory"/arm/"visualizations"/scan/"actor_columns.npz"
        with np.load(old) as stored:
            np.testing.assert_array_equal(frames, stored["frame"])
            old_row, old_mass, old_none = (stored[k] for k in ("row", "confidence", "none"))
            old_columns = np.arange(old_row.shape[1])
            old_use = (old_mass >= .45) & (old_mass > old_none) & raster.valid[old_row, old_columns]
            old_operational = np.where(old_use, old_row, -1)
            parity[arm] = {
                "argmax_disagreements": int(np.sum(old_row != arrays["op_row"])),
                "admission_or_location_disagreements": int(np.sum(old_operational != arrays["operational"])),
                "confidence_abs_diff_max": float(np.abs(old_mass-arrays["op_confidence"]).max()),
                "none_abs_diff_max": float(np.abs(old_none-arrays["none"]).max()),
            }
            if parity[arm]["admission_or_location_disagreements"]:
                raise ValueError(f"Frozen operational actor changed on {scan}, {arm}: {parity[arm]}")
    write_json(cache/"seal.json", {
        "format_version": 1, "layout": "frame, depth (final row NONE), column",
        "probability_dtype": "float16; candidates and reference gates were computed in float32",
        "checkpoint_hashes": hashes, "normalized_fp16_sha256": normalized_hash.hexdigest(),
        "frame_count": len(frames), "annotation_archive_md5": record["labels_md5"],
        "operating_threshold": .45, "operational_parity": parity,
        "percentiles_all5_all95_valid5_valid95_median_raw_gray": np.median(percentiles, axis=0).tolist(),
        "candidate_separation_mm_strictly_greater_than": 2.0,
    })
    print("inferred", scan, len(entries), flush=True)


def distances(points, references, reference_tree):
    if not len(points):
        return np.empty(0), np.full(len(references), np.inf)
    return reference_tree.query(points)[0], cKDTree(points).query(references)[0]


def histogram(values, edges=BINS):
    return np.histogram(values[np.isfinite(values)], bins=edges)[0]


def acc(out, a, b, points, area):
    out["frames"] += 1
    out["prediction_points"] += len(a)
    out["reference_points"] += len(b)
    out["valid_raster_mm2"] += area
    out["prediction_distance_hist"] += histogram(a)
    out["reference_distance_hist"] += histogram(b)
    out["superficial_predictions_le10mm"] += np.sum(points[:, 0] <= 10)
    out["superficial_unmatched_1mm_le10mm"] += np.sum((points[:, 0] <= 10) & (a > 1))
    for tol in MM:
        out[f"pred_hits_{tol:g}mm"] += np.sum(a <= tol)
        out[f"ref_hits_{tol:g}mm"] += np.sum(b <= tol)


def true_peaks(probabilities, valid, spacing):
    """Rank local window-mass maxima, rejecting plateau duplicates and broad shoulders."""
    rows = valid.shape[0]
    result = np.empty((len(probabilities), 5, valid.shape[1]), dtype=np.int16)
    radius = round(1/spacing)
    separation = 2/spacing
    distance_grid = np.arange(rows)[None, :, None]
    for start in range(0, len(probabilities), 32):
        depth = np.asarray(probabilities[start:start+32, :-1], dtype=np.float32)
        # A box sum using an explicit depth window retains equal-valued plateaus.
        pad = np.pad(depth, ((0, 0), (radius, radius), (0, 0)))
        mass = sum(pad[:, k:k+rows] for k in range(2*radius+1))
        mass = np.where(valid, mass, -np.inf)
        edges = np.pad(mass, ((0, 0), (1, 1), (0, 0)), constant_values=-np.inf)
        peaks = (mass > edges[:, :-2]) & (mass >= edges[:, 2:]) & valid
        count = len(depth)
        for rank in range(5):
            available = np.where(peaks, mass, -np.inf)
            choice = available.argmax(axis=1)
            selected = np.take_along_axis(available, choice[:, None, :], axis=1)[:, 0]
            result[start:start+count, rank] = np.where(np.isfinite(selected), choice, -1)
            peaks &= np.abs(distance_grid-choice[:, None, :]) > separation
    return result


def method_rows(bundle, frame):
    ranked = bundle["ranked_peaks"][frame]
    return (
        bundle["operational"][frame, None, :], bundle["valid_top1"][frame, None, :],
        ranked[:1], ranked[:3], ranked)


def point_array(raster, rows):
    rank, col = np.nonzero(rows >= 0)
    return raster.prediction(rows[rank, col], col)


def summary_hist(values, quantile, bins):
    cumulative = np.cumsum(values)
    if not cumulative[-1]:
        return None
    index = int(np.searchsorted(cumulative, quantile*cumulative[-1], side="left"))
    return float((bins[index]+bins[index+1])/2)


def summarize(out):
    clean = {k: float(v) if isinstance(v, (float, np.floating)) else int(v)
             for k, v in out.items() if not k.endswith("_hist")}
    n_pred, n_ref = clean["prediction_points"], clean["reference_points"]
    for tol in MM:
        p = clean[f"pred_hits_{tol:g}mm"]/n_pred if n_pred else 0
        r = clean[f"ref_hits_{tol:g}mm"]/n_ref
        clean.update({f"precision_{tol:g}mm": p, f"recall_{tol:g}mm": r,
                      f"f1_{tol:g}mm": 2*p*r/(p+r) if p+r else 0,
                      f"optimistic_f1_deletion_ceiling_{tol:g}mm": 2*r/(1+r)})
    clean["unmatched_prediction_density_1mm_per_cm2"] = (
        (n_pred - clean["pred_hits_1mm"]) / clean["valid_raster_mm2"] * 100)
    for direction in ("prediction", "reference"):
        for suffix, q in (("median", .5), ("p95", .95)):
            key = f"{direction}_distance_hist"
            clean[f"{direction}_{suffix}_mm"] = summary_hist(out[key], q, BINS)
    for kind in ("ref_window_mass", "annotated_ray_none", "accepted_none", "rejected_none"):
        for suffix, q in (("median", .5), ("p95", .95)):
            key = f"{kind}_hist"
            if key in out:
                clean[f"{kind}_{suffix}"] = summary_hist(out[key], q, np.linspace(0, 1, 101))
    return clean


def fresh_totals():
    return {
        **{k: 0 for k in ("frames", "prediction_points", "reference_points", "valid_raster_mm2",
                           "superficial_predictions_le10mm", "superficial_unmatched_1mm_le10mm")},
        **{f"{d}_hits_{tol:g}mm": 0 for tol in MM for d in ("pred", "ref")},
        **{f"{d}_distance_hist": np.zeros(len(BINS)-1, np.int64) for d in ("prediction", "reference")},
    }


def confidence_diagnostics(totals, ref, raster, bundle, probabilities, frame):
    edges = np.linspace(0, 1, 101)
    none = bundle["none"][frame]
    accepted = bundle["operational"][frame] >= 0
    mm = raster.scale
    # Reference probability mass is unioned over the physical depth windows of all
    # annotated pixels within the same model ray cell. Unannotated rays stay unknown.
    source = (ref-raster.offset*raster.spacing)/mm
    col = np.rint(source[:, 1]).astype(int)
    inbounds = (col >= 0) & (col < len(none))
    col = col[inbounds]
    ref_row = source[inbounds, 0]
    use = raster.valid.any(axis=0)[col]
    col, ref_row = col[use], ref_row[use]
    ref_rows = np.arange(raster.valid.shape[0])
    near = np.zeros(raster.valid.shape, dtype=bool)
    for offset in range(-round(1/mm), round(1/mm)+1):
        row = np.rint(ref_row).astype(int) + offset
        qualifies = ((row >= 0) & (row < len(ref_rows)) & (np.abs(row-ref_row)*mm <= 1))
        near[row[qualifies],col[qualifies]] = True
    represented = near.any(0)
    mass = np.sum(np.asarray(probabilities[frame, :-1], dtype=np.float32)*near, axis=0)
    for key, samples in (("ref_window_mass", mass[represented]), ("annotated_ray_none", none[represented]),
                         ("accepted_none", none[accepted]), ("rejected_none", none[~accepted & raster.valid.any(0)])):
        name = f"{key}_hist"
        totals[name] = totals.get(name, np.zeros(100, np.int64)) + histogram(samples, edges)


def score_scan(record, evaluator, args):
    sid = record["scan_id"]
    archive_path = args.data/f"{sid}.labels.zip"
    raster = evaluator.Raster(record["modality"])
    cache = args.output/"probabilities"/sid
    bundles = {}
    for arm in ARMS:
        with np.load(cache/f"{arm}.candidates.npz") as saved:
            bundles[arm] = {key: saved[key] for key in saved.files}
    probabilities = {arm: np.load(cache/f"{arm}.probability.npy", mmap_mode="r") for arm in ARMS}
    for arm, p in probabilities.items():
        bundles[arm]["ranked_peaks"] = true_peaks(p, raster.valid, raster.scale)
    totals = {(arm, method): fresh_totals() for arm in ARMS for method in METHODS}
    reference_frames, empty, clipped_points = 0, 0, 0
    area = float(raster.valid.sum()*raster.scale**2)
    with ZipFile(archive_path) as archive:
        entries = evaluator.file_map(archive)
        for bundle in bundles.values():
            np.testing.assert_array_equal(bundle["frame"], [entry[0] for entry in entries])
        for i, entry in enumerate(entries):
            ref, clipped = raster.mask(evaluator.metaimage(archive, entry[2]))
            clipped_points += clipped
            if not len(ref):
                empty += 1
                continue
            reference_frames += 1
            tree = cKDTree(ref)
            for arm, bundle in bundles.items():
                errors = []
                for method, rows in zip(METHODS, method_rows(bundle, i), strict=True):
                    points = point_array(raster, rows)
                    a, b = distances(points, ref, tree)
                    acc(totals[arm, method], a, b, points, area)
                    errors.append(b)
                op = totals[arm, "operational"]
                confidence_diagnostics(op, ref, raster, bundle, probabilities[arm], i)
                for tol in MM:
                    operational, top1, window, top3, top5 = (error <= tol for error in errors)
                    gate = top1 & ~operational
                    alternate = ~top1 & top5 & ~operational
                    absent = ~top1 & ~top5 & ~operational
                    for name, subset in (
                        ("miss_valid_top1_recovers", gate), ("miss_top5_alt_only", alternate),
                        ("miss_top5_and_top1_absent", absent), ("valid_top1_missed_but_op_localized", ~top1 & operational),
                        ("window_top1_localized", window), ("window_alt_rank2_or3", top3 & ~window),
                        ("window_alt_rank4_or5", top5 & ~top3), ("no_window_top5_localized", ~top5),
                    ):
                        key = f"{name}_{tol:g}mm"
                        op[key] = op.get(key, 0) + int(subset.sum())
                first_rank = np.full(len(ref), 0, dtype=np.int32)
                for rank, rows in enumerate(bundle["ranked_peaks"][i], 1):
                    points = point_array(raster, rows[None, :])
                    if len(points):
                        error = cKDTree(points).query(ref)[0]
                        first_rank[(error <= 1) & (first_rank == 0)] = rank
                for rank in range(6):
                    key = f"first_localized_peak_rank_{rank}_1mm"
                    op[key] = op.get(key, 0) + int(np.sum(first_rank == rank))
    print("scored", sid, reference_frames, empty, flush=True)
    shared = {"scan": sid, "subject": record["subject_id"], "selection": record["selection"],
              "modality": record["modality"], "empty_or_outside_frames": empty,
              "clipped_reference_points": clipped_points}
    return {(arm, method): ({**shared, "arm": arm, "method": method}, values)
            for (arm, method), values in totals.items()}


def aggregate(args, scan_data):
    scan_rows, subject_totals = [], {}
    for metadata, counts in scan_data:
        if not counts["reference_points"]:
            continue
        scan_rows.append({**metadata, **summarize(counts)})
        group = tuple(metadata[key] for key in ("arm", "method", "selection", "subject"))
        if group not in subject_totals:
            subject_totals[group] = {"counts": fresh_totals(), "scans": 0}
        bucket = subject_totals[group]
        bucket["scans"] += 1
        for key, value in counts.items():
            bucket["counts"][key] = bucket["counts"].get(key, 0) + value
    group_rows = defaultdict(list)
    subject_rows = []
    for (arm, method, selection, subject), bucket in subject_totals.items():
        if method == "operational":
            for tol in MM:
                suffix = f"{tol:g}mm"
                t = bucket["counts"]
                parts = sum(t[f"{name}_{suffix}"] for name in (
                    "miss_valid_top1_recovers", "miss_top5_alt_only", "miss_top5_and_top1_absent"))
                if parts + t[f"ref_hits_{suffix}"] != t["reference_points"]:
                    raise ValueError((arm, selection, subject, tol, "non-disjoint decomposition"))
        row = {"arm": arm, "method": method, "selection": selection, "subject": subject,
               "scans": bucket["scans"], **summarize(bucket["counts"])}
        subject_rows.append(row)
        group_rows[arm, method, selection].append(row)
    rng = np.random.default_rng(39012026)
    by_group = []
    comparison = []
    for (arm, method, selection), rows in sorted(group_rows.items()):
        rows = sorted(rows, key=lambda r: r["subject"])
        out = {"arm": arm, "method": method, "selection": selection, "subjects": len(rows),
               "scans": sum(r["scans"] for r in rows), "frames": sum(r["frames"] for r in rows)}
        indices = rng.integers(len(rows), size=(10000, len(rows)))
        for key in rows[0]:
            if not isinstance(rows[0][key], (int, float)) or key in ("scans", "frames"):
                continue
            values = np.array([r[key] for r in rows if r[key] is not None])
            out[key+"_macro"] = float(values.mean()) if len(values) else None
            if key.startswith(("f1_", "recall_", "precision_", "optimistic_")) and len(values) == len(rows):
                lo, hi = np.quantile(values[indices].mean(1), [.025, .975])
                out[key+"_ci_low"], out[key+"_ci_high"] = float(lo), float(hi)
        by_group.append(out)
        incumbent = {r["subject"]: r for r in group_rows[arm, "operational", selection]}
        a2 = {r["subject"]: r for r in group_rows["HISTORICAL", "operational", selection]}
        v4a = {r["subject"]: r for r in group_rows["A", "operational", selection]}
        for label, control in (("same_checkpoint_operational", incumbent), ("historical_A2_operational", a2),
                               ("V4_A_operational", v4a)):
            values = np.array([r["f1_1mm"]-control[r["subject"]]["f1_1mm"] for r in rows])
            lo, hi = np.quantile(values[indices].mean(1), [.025, .975])
            comparison.append({"arm": arm, "method": method, "selection": selection, "control": label,
                               "paired_subjects": len(values), "f1_change_1mm": float(values.mean()),
                               "ci_low": float(lo), "ci_high": float(hi)})
    write_csv(args.output/"a1_scans.csv", scan_rows)
    write_csv(args.output/"a1_subjects.csv", subject_rows)
    write_csv(args.output/"a1_summary.csv", by_group)
    write_csv(args.output/"a1_paired.csv", comparison)


def run(args):
    start = monotonic()
    evaluator, roster = opened(args)
    preflight(args, evaluator, roster)
    if args.mode == "preflight":
        return
    if args.mode in ("infer", "all"):
        torch.set_num_threads(2)
        torch.set_num_interop_threads(1)
        cfg = configuration()
        models, hashes = {}, {}
        for arm in ARMS:
            path, hashes[arm] = checkpoint(args.root, args.prior, args.v4/"artifacts/model-a-v4", arm)
            model = WideSurfaceUNet().to(args.device).eval()
            model.load_state_dict(torch.load(path, map_location=args.device, weights_only=True))
            models[arm] = model
        for record in roster:
            infer_scan(record, evaluator, models, hashes, args, cfg)
        del models
    if args.mode in ("score", "all"):
        scan_data = []
        for record in roster:
            scan_data.extend(score_scan(record, evaluator, args).values())
        aggregate(args, scan_data)
    print(f"Mode {args.mode}, {monotonic() - start:.1f} elapsed seconds", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("output", "root", "v4", "prior", "external", "data"):
        parser.add_argument("--"+key, type=Path, required=True)
    parser.add_argument("--mode", choices=("preflight", "infer", "score", "all"), default="all")
    parser.add_argument("--device", default="cuda")
    run(parser.parse_args())
