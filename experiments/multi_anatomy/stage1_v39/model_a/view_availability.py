"""Measure availability of independent receive geometry without reading any masks."""
import argparse
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from depth_candidates import opened, true_peaks, write_csv
from real import evaluation_module
from workflows.multi_anatomy.stage1_landmark_v6_data import sealed


def candidate_visibility(normalized_points, frame, plane, pose, spacing, xspan, yspan, opinion):
    """Count distinct support planes covering a point before any echo test."""
    other = np.flatnonzero(opinion)
    other = other[np.abs(other-frame) >= 10]
    tilt = np.abs(plane[other, :3, 2] @ plane[frame, :3, 2])
    baseline = np.linalg.norm(pose[other,:3,3]-pose[frame,:3,3], axis=1)
    independent = other[(baseline >= 5.) & (tilt < np.cos(np.deg2rad(5)))]
    indices = (np.arange(len(plane)), other, independent)
    results = []
    for ii in indices[1:]:
        offset = normalized_points[None] - plane[ii, None, :3, 3]
        pixels = np.einsum("npc,nci->npi", offset, plane[ii, :3, :3])
        u,v,w = pixels.transpose(2,0,1)
        eligible = ((u >= 0) & (u <= xspan) & (v >= 3.) & (v <= yspan)
                    & (np.abs(w) <= 1.5*spacing))
        results.append(eligible.sum(axis=0))
    return results


def run(args):
    evaluator, roster = opened(args)
    v4 = args.v4/"artifacts/model-a-v4"
    code = args.v4/"experiments/multi_anatomy/stage1_model_a_v4/vendor/cavalcanti_v3.py"
    _, _, tracker, _ = evaluation_module(code, args.external)
    tracker.DATA = args.data
    rows = []
    tracked = {}
    for i in range(2):
        chunk = sealed(v4/f"cavalcanti_exploratory/shard-{i}.json")
        tracked.update({rec["scan"]: rec["tracking"]["status"] for rec in chunk["scans"]})
    for record in roster:
        sid = record["scan_id"]
        if tracked[sid] != "validated":
            rows.append({"protocol": record["selection"], "scan": sid, "status": tracked[sid]})
            continue
        archive = args.data/"raw"/f"{sid}.raw.zip"
        if not archive.is_file():
            archive = args.data/f"{sid}.raw.zip"
        with ZipFile(archive) as z:
            pose, stamps, raw, name = tracker.read_poses(z, record["modality"])
            raster = evaluator.Raster(record["modality"])
            _, projection, _, status = tracker.geometry(sid, raster, pose, stamps, raw, name, z)
            if status["status"] != "validated":
                raise ValueError(f"{sid} independent pose qualification drifted")
        cache = args.output/"probabilities"/sid
        prob = np.load(cache/"A.probability.npy", mmap_mode="r")
        with np.load(cache/"A.candidates.npz") as candidate:
            frame_ids = candidate["frame"]
            IDs = np.linspace(0, len(frame_ids)-1, 32, dtype=int)
            operational = candidate["operational"][IDs]
        candidate = true_peaks(prob[IDs], raster.valid, raster.scale)
        sources = np.arange(len(projection)) % 10 == 0
        total, nearby, independent, two_independent = 0, 0, 0, 0
        for index, candidate_rows in enumerate(candidate):
            frame = frame_ids[IDs[index]]
            # Visit every eighth ray admitted by the original model. The source
            # frames use raw temporal indices with no access to annotation presence.
            col = np.flatnonzero(operational[index] >= 0)[::8]
            rows_at = candidate_rows[:, col]
            rank, local = np.nonzero(rows_at >= 0)
            if not len(rank):
                continue
            image = raster.prediction(rows_at[rank, local], col[local])
            xyz = tracker.world(image, projection[frame])
            adjacent, separate = candidate_visibility(
                xyz, frame, projection, pose, raster.scale,
                (raster.x1-raster.x0-1)*raster.spacing[1], (raster.y1-raster.y0-1)*raster.spacing[0],
                sources)
            total += len(separate)
            nearby += int(np.sum(adjacent > 0))
            independent += int(np.sum(separate > 0))
            two_independent += int(np.sum(separate >= 2))
        rows.append({"protocol":record["selection"], "scan":sid, "status":"validated",
                     "frame_samples": len(IDs), "queried_hypotheses": total, "overlap_only": nearby,
                     "at_least_one_independent": independent, "at_least_two_independent": two_independent,
                     "independent_fraction": independent/total if total else 0})
        print(rows[-1], flush=True)
    write_csv(args.output/"a2_view_geometry_private.csv", rows)
    aggregate = []
    for group in sorted({r["protocol"] for r in rows}):
        selected = [x for x in rows if x["protocol"] == group]
        scored = [x for x in selected if x["status"] == "validated"]
        eligible = [x for x in scored if x["independent_fraction"] >= .20]
        denominator = sum(x["queried_hypotheses"] for x in scored)
        aggregate.append({"protocol": group, "scans":len(selected), "tracking_validated":len(scored),
                          "scans_reach_20pct_eligible_hypotheses":len(eligible),
                          "queries": denominator,
                          "geometric_overlap":sum(x["overlap_only"] for x in scored),
                          "one_independent_support":sum(x["at_least_one_independent"] for x in scored),
                          "two_independent_support":sum(x["at_least_two_independent"] for x in scored),
                          "passes_at_least_half_validated_scans":2*len(eligible) >= len(scored) if scored else False})
    write_csv(args.output/"a2_view_geometry_aggregate.csv", aggregate)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("output", "root", "v4", "prior", "external", "data"):
        parser.add_argument("--"+key, type=Path, required=True)
    run(parser.parse_args())
