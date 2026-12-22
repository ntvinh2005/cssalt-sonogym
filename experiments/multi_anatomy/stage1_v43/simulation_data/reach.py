"""Measure candidate-only recoverability on the prespecified first fitting split."""

from collections import Counter
import inspect
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.spatial import cKDTree
import torch

from experiments.multi_anatomy.stage1_v39.structure.archives import digest, verified_arrays
from experiments.multi_anatomy.stage1_v42.lineage.reconstruct import write
from workflows.multi_anatomy.stage1_learned_surface import decode
from workflows.multi_anatomy.stage1_model_a_v2 import WideSurfaceUNet, raw_cloud
from workflows.multi_anatomy.stage1_model_a_v3 import configuration
from workflows.multi_anatomy.stage1_multilane_clouds import fuse

from .bank import Bank
from .prepare import lineage, parser, ray_cloud


PEAK_COUNTS = (1, 3, 5)
DIAGNOSTIC_FOLD = 0
FRAMES_PER_CASE = 32


def ranked_peaks(probability):
    from ..hybrid.model import peaks

    depth = probability[:, :-1, :].transpose(1, 2).contiguous()
    valid = torch.ones_like(depth, dtype=torch.bool)
    axial = torch.arange(depth.shape[-1], device=depth.device, dtype=depth.dtype) * .5
    row, live = peaks(depth, valid, max(PEAK_COUNTS), axial)
    return torch.where(live, row, -1).cpu().numpy()


def directional_reach(target, frame, col, depth, radius=1.0):
    reference_hits = np.zeros(target.shape, dtype=bool)
    for f in range(len(target)):
        present = frame == f
        reference_cols = np.flatnonzero((target[f] >= 0) & (target[f] < 200))
        if not present.any() or not len(reference_cols):
            continue
        tree = cKDTree(.5 * np.column_stack((col[present], depth[present])))
        separation = tree.query(.5 * np.column_stack((reference_cols, target[f, reference_cols])))[0]
        reference_hits[f, reference_cols] = separation <= radius
    return reference_hits


def fixed_counts(xyz, reference):
    match = cKDTree(xyz).query(reference["xyz"])[0] <= 2
    lumbar = reference["part"] < 3
    return dict(fixed_full_hits=int(match.sum()), fixed_lumbar_hits=int((match & lumbar).sum()))


def resolution_sensitivity(cloud, reference):
    fused = fuse(cloud, 1.5)
    counts = fixed_counts(fused["xyz_mm"], reference)
    return {"fused_points_at_1p5": len(fused["xyz_mm"]),
            **{f"{key}_at_1p5": count for key, count in counts.items()}}


def covering_candidates(pose, target, selected, probability, reference):
    """Count nominated candidates separately from any operational prediction."""
    qualified = (target >= 0) & (target < 200)
    at = np.where(selected >= 0)
    frame, col = at[:2]
    row = selected[at]
    same_ray_hits = (np.abs(selected - target[..., None]) <= 2) & (selected >= 0) & qualified[..., None]
    branch = ray_cloud(pose, frame, row, col, probability[frame, row, col])
    fused = fuse(branch, 2.0)
    hits = same_ray_hits.any(-1)
    directional = directional_reach(target, frame, col, row)
    qualified_absence = target[frame, col] == 200
    identifiable_wrong = qualified[frame, col] & (np.abs(row - target[frame, col]) > 2)
    record = dict(references_hit=int(hits.sum()), references_hit_directional=int(directional.sum()),
                  candidates=len(frame), candidates_on_confirmed_none=int(qualified_absence.sum()),
                  candidates_outside_reference_tolerance_on_positive=int(identifiable_wrong.sum()),
                  candidates_on_unknown=int((target[frame, col] == -100).sum()), fused_points=len(fused["xyz_mm"]),
                  **fixed_counts(fused["xyz_mm"], reference), **resolution_sensitivity(branch, reference))
    return record, hits, directional


def report_dense(pose, target, probability, reference):
    # Array is limited to the same subsampled training-only frames as peak arms.
    frame, col, row = np.indices((*target.shape, 200), dtype=np.int32).reshape(3, -1)
    dense = ray_cloud(pose, frame, row, col, probability[frame, row, col])
    fused = fuse(dense, 2.0)
    positive = (target >= 0) & (target < 200)
    within = np.abs(np.arange(200)[None, :, None] - target[:, None, :]) <= 2
    target_mass = (probability[:, :-1, :] * within).sum(1)[positive]
    return dict(references_hit=int(positive.sum()), references_hit_directional=int(positive.sum()),
                candidates=len(row), candidates_on_confirmed_none=int((target == 200).sum()) * 200,
                candidates_outside_reference_tolerance_on_positive=int((~within & positive[:, None, :]).sum()),
                candidates_on_unknown=int((target == -100).sum()) * 200, fused_points=len(fused["xyz_mm"]),
                target_window_mass_sum=float(target_mass.sum()), **fixed_counts(fused["xyz_mm"], reference),
                **resolution_sensitivity(dense, reference))


@torch.inference_mode()
def audit(bank, previous, reserve, frames, cpu):
    source = lineage(bank, previous, reserve)
    device = torch.device("cpu" if cpu else "cuda")
    torch.set_num_threads(1)
    model = WideSurfaceUNet().to(device).eval()
    model.load_state_dict(torch.load(previous / "scratch.pt", weights_only=True, map_location=device))
    fixed = bank.historical / "stage1-model-b-v17-20261211" / "evaluation"
    rows = {}
    output = bank.artifacts / "candidate_reach"
    output.mkdir(parents=True, exist_ok=True)
    for case in bank.roster(DIAGNOSTIC_FOLD):
        begin = perf_counter()
        frames_used = np.linspace(0, bank.frame_count(case) - 1,
                                  min(frames, bank.frame_count(case)), dtype=int)
        window = bank.window(DIAGNOSTIC_FOLD, case, frames_used)
        target = window["target"]
        positive = (target >= 0) & (target < 200)
        reference, seal = verified_arrays(fixed / f"{case}.npz", "reference_sha256")
        inference = perf_counter()
        probability = torch.cat([model(torch.from_numpy(batch).to(device)).float().softmax(1)
                                 for batch in np.array_split(window["image"], max(1, (len(target) + 7) // 8))])
        probs = probability.cpu().numpy()
        selection = ranked_peaks(probability)
        decoded = [arr.cpu().numpy() for arr in decode(probability, 2)]
        legacy = raw_cloud(window, decoded, .45, configuration())
        legacy_fused = fuse(legacy, 2.0)
        accepted = (decoded[1] >= .45) & (decoded[1] > decoded[2])
        legacy_hits = accepted & positive & (np.abs(decoded[0] - target) <= 2)
        inference_seconds = perf_counter() - inference
        rows[case] = dict(frames=len(frames_used), reference_returns=int(positive.sum()),
                          fixed_full=len(reference["part"]), fixed_lumbar=int((reference["part"] < 3).sum()),
                          fixed_reference_sha256=seal["reference_sha256"],
                          model_and_selection_seconds=inference_seconds)
        first_hits = first_directional = None
        for count in PEAK_COUNTS:
            started = perf_counter()
            rec, hits, directional = covering_candidates(window, target, selection[..., :count], probs, reference)
            if count == 1:
                first_hits, first_directional = hits, directional
            rec["reference_recovered_over_top1"] = int((hits & ~first_hits).sum())
            rec["directional_recovered_over_top1"] = int((directional & ~first_directional).sum())
            rec["diagnostic_seconds"] = perf_counter() - started
            rows[case][f"k{count}"] = rec
        dense = report_dense(window, target, probs, reference)
        dense["reference_recovered_over_top1"] = int((positive & ~first_hits).sum())
        dense["directional_recovered_over_top1"] = int((positive & ~first_directional).sum())
        rows[case].update(dense=dense, legacy=dict(accepted=len(legacy["xyz_mm"]),
                                                qualified_accepted=int((accepted & (target != -100)).sum()),
                                                matching_references=int(legacy_hits.sum()),
                                                **fixed_counts(legacy_fused["xyz_mm"], reference),
                                                **resolution_sensitivity(legacy, reference)),
                          seconds=perf_counter() - begin)
        print("CANDIDATES", case, rows[case], flush=True)

    kept = ("frames", "reference_returns", "fixed_full", "fixed_lumbar", "seconds", "model_and_selection_seconds")
    summary = {key: sum(row[key] for row in rows.values()) for key in kept}
    for key in ("k1", "k3", "k5", "dense", "legacy"):
        total = Counter()
        for row in rows.values():
            total.update(row[key])
        summary[key] = total
    from ..hybrid.model import peaks

    module = Path(inspect.getfile(peaks))
    summary.update(identity=source, peak_selector_runtime_path=str(module),
                   peak_selector_sha256=digest(module), training_only_fold=DIAGNOSTIC_FOLD, cases=len(rows),
                   frame_selection="Uniform index coverage of the complete sweep, same frames for every comparison",
                   fused_voxel_mm=2.0, secondary_fused_voxel_mm=1.5, label_distance_mm=1.0, fixed_distance_mm=2.0,
                   metrics="Candidate-only support and candidate burden. These are not detector scores.",
                   source_sha256=digest(Path(__file__)), slurm_job_id=os.environ.get("SLURM_JOB_ID"))
    write(output / "case_receipts.json", rows)
    write(output / "summary.json", summary)
    print("CANDIDATE AUDIT COMPLETE", json.dumps(summary), flush=True)


if __name__ == "__main__":
    cli = parser(__doc__)
    cli.add_argument("--frames", type=int, default=FRAMES_PER_CASE)
    cli.add_argument("--cpu", action="store_true")
    args = cli.parse_args()
    if args.frames < 1:
        raise ValueError("Frame sample count must be positive")
    audit(Bank(args.historical, args.folds, args.artifacts), args.previous, args.reserve, args.frames, args.cpu)
