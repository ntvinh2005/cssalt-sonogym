"""Compare sealed independent annotations in the native CT scanner frame."""

from __future__ import annotations

import argparse
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.distance import pdist

from workflows.mbb_direct_sonographic.prepare import digest, read_json, verify, write_json
from workflows.mbb_observed_surface.audit import exposed_faces


def sealed_annotation(folder, rules):
    manifest = folder / "SHA256SUMS"
    checked = {}
    for line in manifest.read_text().splitlines():
        expected, name = line.split(maxsplit=1)
        name = name.removeprefix("*").removeprefix("./")
        path = (folder / name).resolve()
        if not path.is_relative_to(folder.resolve()):
            raise ValueError("annotation manifest references an outside path")
        checked[name] = verify(path, expected)
    mandatory = {"annotation.npz", "metadata.json", "rationale.md"}
    if mandatory - checked.keys() or not any(p.endswith(".png") for p in checked):
        raise ValueError(f"incomplete sealed annotation: {folder}")
    info = read_json(folder / "metadata.json")
    if info["coordinate_system"] != rules["coordinate_system"]:
        raise ValueError("annotation uses a different physical coordinate frame")
    with np.load(folder / "annotation.npz", allow_pickle=False) as sections:
        core, uncertainty = (np.asarray(sections[k], dtype=float) for k in
                             ("annotation_core", "annotation_uncertainty_region"))
    for p in (core, uncertainty):
        if p.ndim != 2 or p.shape[1] != 3 or not np.all(np.isfinite(p)):
            raise ValueError("expected finite N×3 RAS coordinates in millimeters")
    return info, core, uncertainty, digest(manifest)


def area_statistics(faces_world, face_axes, affine):
    basis = affine[:3, :3].T
    weights = np.array([np.linalg.norm(np.cross(basis[(axis + 1) % 3], basis[(axis + 2) % 3]))
                        for axis in range(3)])
    return weights[face_axes]


def geometry_metrics(a, b, face_points, weights, tolerance, surface_bound):
    to_b = cKDTree(b).query(a)[0]
    to_a = cKDTree(a).query(b)[0]
    map_a = cKDTree(a).query(face_points)[0] <= tolerance
    map_b = cKDTree(b).query(face_points)[0] <= tolerance
    common_area = weights[map_a & map_b].sum()
    area_a, area_b = weights[map_a].sum(), weights[map_b].sum()
    support_tree = cKDTree(face_points)
    both_on_surface = bool(max(support_tree.query(a)[0].max(), support_tree.query(b)[0].max()) <= surface_bound)
    metrics = {
        "centroid_separation_mm": float(np.linalg.norm(a.mean(0) - b.mean(0))),
        "directed_p95_mm": [float(np.percentile(d, 95)) for d in (to_b, to_a)],
        "directed_median_mm": [float(np.median(d)) for d in (to_b, to_a)],
        "hausdorff_mm": float(max(to_b.max(), to_a.max())),
        "core_diameters_mm": [float(pdist(p).max()) if len(p) >= 2 else 0. for p in (a, b)],
        "directed_fraction_within_voxel": [float(np.mean(d <= tolerance)) for d in (to_b, to_a)],
        "sampled_areas_mm2": [float(area_a), float(area_b)],
        "common_face_dice": float(2 * common_area / (area_a + area_b)) if area_a + area_b else 0.,
        "common_face_iou": float(common_area / (area_a + area_b - common_area)) if area_a + area_b else 0.,
        "both_on_l5_surface": both_on_surface,
    }
    return metrics


def run(a_dir, b_dir, segmentation, settings, output):
    config = read_json(settings)
    rules = config["annotation"]
    verify(segmentation, config["label_map_sha256"])
    ann = [sealed_annotation(path, config) for path in (a_dir, b_dir)]
    if ann[0][3] == ann[1][3]:
        raise ValueError("the independent annotation seals must differ")
    img = nib.load(segmentation)
    if not np.allclose(img.header.get_zooms(), config["label_voxel_mm"], atol=1e-4):
        raise ValueError("label map spacing differs from the frozen protocol")
    volume = np.asarray(img.dataobj)
    l5 = volume == config["bone_label"]
    faces, axes = exposed_faces(l5)
    face_points = nib.affines.apply_affine(img.affine, faces)
    weights = area_statistics(face_points, axes, img.affine)
    _, a, ua, _ = ann[0]
    _, b, ub, _ = ann[1]
    reasons, stats = [], None
    if any(info["feature_code"] != config["feature_code"] or info["annotation_status"] != "PROVISIONAL"
           for info, *_ in ann):
        reasons.append("ANATOMICAL_IDENTITY_UNRESOLVED_OR_NONMATCHING")
    if not (len(a) and len(b)):
        reasons.append("ONE_OR_BOTH_CORES_EMPTY")
    if not (len(ua) and len(ub)):
        reasons.append("ONE_OR_BOTH_UNCERTAINTY_REGIONS_EMPTY")
    if len(a) and len(b):
        stats = geometry_metrics(a, b, face_points, weights, config["label_voxel_mm"],
                                 rules["surface_membership_mm"])
        middle = np.median(face_points[:, 0])
        stats["both_on_right"] = bool(np.all(a[:, 0] > middle) and np.all(b[:, 0] > middle))
        stats["directed_uncertainty_p95_mm"] = [
            float(np.percentile(cKDTree(core).query(zone)[0], 95)) if len(zone) else None
            for core, zone in ((a, ua), (b, ub))
        ]
        consensus = ((cKDTree(a).query(face_points)[0] <= rules["consensus_match_mm"])
                     & (cKDTree(b).query(face_points)[0] <= rules["consensus_match_mm"]))
        stats["potential_consensus_area_mm2"] = float(weights[consensus].sum())
        checks = {
            "centroid": stats["centroid_separation_mm"] <= rules["max_centroid_mm"],
            "surface_distance": max(stats["directed_p95_mm"]) <= rules["max_bidirectional_p95_mm"],
            "surface_overlap": stats["common_face_dice"] >= rules["min_common_face_dice"],
            "on_right_l5": stats["both_on_l5_surface"] and stats["both_on_right"],
            "bounded_cores": max(stats["core_diameters_mm"]) <= rules["max_core_diameter_mm"],
            "bounded_uncertainty": all(value is not None and value <= rules["max_uncertainty_from_core_mm"]
                                       for value in stats["directed_uncertainty_p95_mm"]),
            "shared_area": stats["potential_consensus_area_mm2"] >= rules["min_consensus_area_mm2"],
        }
        reasons.extend(name for name, passes in checks.items() if not passes)
        stats["engineering_checks"] = checks
    if not reasons:
        # Freeze overlap before rendering or opening a visibility label.
        surface = np.unique(face_points[consensus], axis=0)
        envelope = np.unique(np.concatenate((ua, ub, a, b, surface)), axis=0)
        np.savez_compressed(output / "candidate_consensus.npz", annotation_core=surface,
                            annotation_uncertainty_region=envelope)
    verdict = {
        "status": "ANNOTATION_REFERENCE_NOT_ESTABLISHED" if reasons else "ANATOMICAL_REVIEW_REQUIRED",
        "reasons": reasons, "metrics": stats, "config_sha256": digest(settings),
        "sources": [{"annotation_path": str(path), "seal_sha256": item[3], "metadata": item[0],
                     "core_samples": len(item[1]), "uncertainty_samples": len(item[2])}
                    for path, item in zip((a_dir, b_dir), ann)],
        "native_spacing_mm": list(map(float, img.header.get_zooms())),
        "historical_midpoint_used": False, "clinician_validated": False,
    }
    write_json(output / "annotation_agreement.json", verdict)
    print(verdict["status"], reasons)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("a-dir", "b-dir", "segmentation", "settings", "output"):
        cli.add_argument(f"--{key}", required=True, type=Path)
    args = cli.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    run(*vars(args).values())
