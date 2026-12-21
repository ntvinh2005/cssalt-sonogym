"""Evaluator-only IGNORE counterfactual on frozen D28 training detections."""
import argparse
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from depth_candidates import write_csv, write_json
from workflows.multi_anatomy.stage1_landmark_v6_data import check, sealed
from workflows.multi_anatomy.stage1_model_a_v3 import configuration
from workflows.multi_anatomy.stage1_multilane_clouds import fuse, voxel_indices


def subset(data, mask):
    return {key: value[mask] for key, value in data.items()}


def run(args):
    source = args.root/"stage1-model-a-v3-20261211"
    histories = sealed(source/"full_d28_fits.json")
    fitting = histories["A2"]["split"]["fit"]
    cfg = configuration()
    expected = histories["A2"]["fitting"]["ignore"]
    per_case = []
    for case in sorted(fitting):
        supervision = source/"supervision"/case
        recon = source/"reconstruction/A2"/case
        reference_seal = sealed(supervision/"seal.json")
        actor_seal = sealed(recon/"actor.json")
        for name in ("A_raw.npz", "A_fused.npz", "columns.npz"):
            check(recon/name, actor_seal["files"][name])
        label_key = "files" if "files" in reference_seal else "hashes"
        if label_key not in reference_seal:
            raise ValueError(reference_seal.keys())
        check(supervision/"rays.npz", reference_seal[label_key]["rays.npz"])
        with np.load(supervision/"rays.npz") as labels, np.load(recon/"columns.npz") as actor:
            frame = labels["frame"]
            np.testing.assert_array_equal(frame, actor["frame"])
            target, confidence, none = labels["target"], actor["confidence"], actor["none"]
        with np.load(recon/"A_raw.npz") as raw, np.load(recon/"A_fused.npz") as original:
            lookup = {fid: index for index, fid in enumerate(frame)}
            row = np.asarray([lookup[fid] for fid in raw["frame"]], dtype=int)
            ignored = target[row, raw["pixel_col"]] < 0
            weak = subset(raw, ~ignored)
            measured = fuse(weak, cfg["voxel_mm"])
            exact = fuse(raw, cfg["voxel_mm"])
            np.testing.assert_array_equal(exact["xyz_mm"], original["xyz_mm"])
            with_all = len(exact["xyz_mm"])
            retained = len(measured["xyz_mm"])
            paired = cKDTree(measured["xyz_mm"]).query(exact["xyz_mm"])[0]
            # Count common voxels with any change in the selected measured representative. Since the historical
            # voxel traversal is lexicographic, inverse membership maps are deterministic.
            keys_all = np.unique(voxel_indices(raw["xyz_mm"], cfg["voxel_mm"]), axis=0)
            keys_without = np.unique(voxel_indices(weak["xyz_mm"], cfg["voxel_mm"]), axis=0)
            keys = {tuple(key): ix for ix, key in enumerate(keys_all)}
            order = np.array([keys[tuple(key)] for key in keys_without])
            displacement = np.linalg.norm(exact["xyz_mm"][order]-measured["xyz_mm"], axis=1)
            per_case.append({
                "anatomy": case, "frames": len(frame), "ignored_supervision": int((target < 0).sum()),
                "accepted_ignore_at_benchmark_0.45": int(((target < 0)&(confidence >= .45)&(confidence > none)).sum()),
                "reconstruction_threshold": actor_seal["threshold"],
                "raw_with_all": len(raw["xyz_mm"]), "removed_raw_ignore": int(ignored.sum()),
                "fused_original": with_all, "fused_without_ignore": retained, "fused_only_ignore_voxels": with_all-retained,
                "changed_common_voxel_representatives": int((displacement > 1e-5).sum()),
                "common_voxel_representative_shift_p95_mm": float(np.quantile(displacement, .95)),
                "original_to_reduced_geometric_set_shift_p95_mm": float(np.quantile(paired, .95)),
            })
    assert sum(r["ignored_supervision"] for r in per_case) == expected
    write_csv(args.output/"a0_ignore_reconstruction_by_anatomy.csv", per_case)
    counts = ("frames", "ignored_supervision", "accepted_ignore_at_benchmark_0.45",
              "raw_with_all", "removed_raw_ignore", "fused_original", "fused_without_ignore",
              "fused_only_ignore_voxels", "changed_common_voxel_representatives")
    write_json(args.output/"a0_ignore_reconstruction_summary.json",
               {"anatomies": len(per_case), **{name: sum(r[name] for r in per_case) for name in counts}})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("output", "root", "v4", "prior", "external", "data"):
        parser.add_argument("--"+key, type=Path, required=True)
    run(parser.parse_args())
