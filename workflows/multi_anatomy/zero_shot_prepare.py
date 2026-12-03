"""Check the reviewed anatomy and freeze privileged target-guided capture schedules."""

import argparse
from collections import Counter
from itertools import product
from pathlib import Path

import nibabel as nib
import numpy as np
import pyvista as pv
from scipy.ndimage import map_coordinates
from scipy.spatial import cKDTree
import torch
import yaml

from workflows.mbb_direct_sonographic.prepare import digest, read_json, verify, write_json
from workflows.mbb_target_guided.survey import (
    BASE, CONVERSION, ECHO, HISTORICAL, balanced, control_kind, evaluate_pose, route, write_schedule,
)

CASES = {"s1082": (51, 4, 2026123301), "s1365": (38, 2, 2026123302), "s0058": (24, 6, 2026123303)}
SPLIT = Path("experiments/multi_anatomy/phase31_v201_split.json")
SPLIT_SHA = "a6086c4b148066846b3426547ed96ea1e15be615a24be09072fd453b66a6f59f"
HISTORICAL_CAPTURE = BASE / "mbb_target_guided_acquisition_v1.json"
SIG = [[154.5, 111, 152], [157, 112, 149.5], [158, 111, 148.5]]
RAS = [[16.6865234375, 131.4365234375, 843.2000122070312],
       [20.4365234375, 132.9365234375, 839.4500122070312],
       [21.9365234375, 131.4365234375, 837.9500122070312]]


def read_reference(directory, case):
    receipt = read_json(directory / "review_manifest.json")
    item = receipt["cases"][case]
    candidate = directory / case / "reviewed_points_delivered_crop.npz"
    source = directory / case / "candidate_consensus_source.npz"
    verify(candidate, item["reviewed_npz_sha256"])
    verify(source, item["source_npz_sha256"])
    with np.load(candidate, allow_pickle=False) as a, np.load(source, allow_pickle=False) as b:
        core, extra = a["reviewed_core_ras_mm"], a["review_uncertain_ras_mm"]
        keep, uncertain = a["reviewed_core_source_row"], a["review_uncertain_source_row"]
        original, broad = b["annotation_core"], b["annotation_uncertainty_region"]
        if ((len(core), len(extra)) != CASES[case][:2]
                or not np.array_equal(np.sort(np.r_[keep, uncertain]), np.arange(len(original)))
                or not np.array_equal(core, original[keep]) or not np.array_equal(extra, original[uncertain])
                or not np.array_equal(broad, a["source_uncertainty_ras_mm"])):
            raise ValueError(f"Reviewed point partition or coordinates differ: {case}")
        if case == "s0058":
            indices = np.array([np.flatnonzero(uncertain == n).item() for n in (13, 28, 29)])
            np.testing.assert_array_equal(a["review_uncertain_native_ijk"][indices], SIG)
            np.testing.assert_allclose(extra[indices], RAS, atol=1e-10, rtol=0)
            if len(np.union1d(keep, [13, 28, 29])) != 27:
                raise ValueError("Historical central selection missing")
        envelope = np.unique(np.concatenate([broad, extra]), axis=0)
    verify(directory / "POINT_DECISIONS.csv", next(
        line.split()[0] for line in (directory / "SHA256SUMS").read_text().splitlines()
        if line.split()[-1] == "POINT_DECISIONS.csv"))
    return core, envelope, {"reviewed_core": len(core), "uncertain_overlap": len(extra),
                            "full_uncertainty": len(envelope), "source_overlap": len(original),
                            "reviewed_file": str(candidate), "reviewed_sha256": digest(candidate),
                            "original_file": str(source), "original_sha256": digest(source),
                            "expert_anatomical_sign_off": receipt["expert_anatomical_sign_off"],
                            "RAS_mm_only": True}


def stats(x):
    return {"median": float(np.median(x)), "p95": float(np.percentile(x, 95)), "max": float(np.max(x))}


def checked_package(package, case, split, exposure, core):
    from workflows.multi_anatomy.convert import verify_package
    m = verify_package(package)
    native_files = read_json(package / "annotation/manifest.json")
    native = nib.load(native_files["native_ct"])
    mask = nib.load(native_files["native_masks"]["L5"])
    label = nib.load(package / "combined_label_map.nii.gz")
    volume = np.asarray(label.dataobj, dtype=np.uint8)
    transform = read_json(package / "transforms.json")
    original = split["cases"][case]
    ct = digest(Path(native_files["native_ct"]))
    verify(Path(native_files["native_masks"]["L5"]), m["source_hashes"]["segmentations/vertebrae_L5.nii.gz"])
    if (case != m["case_id"] or ct != original["ct_sha256"] or case in exposure["documented_exposed_ids"]
            or ct in exposure["known_ct_sha256s"] or original["l5_fingerprint"] in exposure["known_l5_fingerprints"]):
        raise ValueError(f"Source identity or documented exposure failed: {case}")
    for img in (native, mask, label):
        if nib.aff2axcodes(img.affine) != ("R", "A", "S") or not np.allclose(img.header.get_zooms(), 1.5):
            raise ValueError(f"Unexpected native or processed coordinate convention: {case}")
    np.testing.assert_allclose(mask.affine, native.affine, atol=1e-6, rtol=0)
    np.testing.assert_allclose(label.affine, transform["image_to_ct_ras_mm"], atol=1e-6, rtol=0)
    native_surface = pv.read(package / "annotation/native_vertebrae_L5_RAS_mm.stl")
    converted = pv.read(package / "vertebrae_L5.stl")
    converted.points = nib.affines.apply_affine(label.affine, converted.points)
    _, a = native_surface.find_closest_cell(core, return_closest_point=True)
    _, b = converted.find_closest_cell(core, return_closest_point=True)
    distance = np.linalg.norm(core - b, axis=1)
    displacement = np.linalg.norm(a - b, axis=1)
    index = nib.affines.apply_affine(np.linalg.inv(label.affine), core)
    # The exported native mesh is at the source binary-mask half isosurface.
    inside = map_coordinates((volume == 27).astype(np.float32), index.T, order=1, prefilter=False)
    l5_mid_r = .5 * (converted.bounds[0] + converted.bounds[1])
    label_support = np.array([27, 28])
    if (not np.all(np.isin(label_support, np.unique(volume)))
            or not np.all(core[:, 0] > l5_mid_r) or max(distance.max(), displacement.max()) > 1.5):
        raise ValueError(f"Target geometry failed right L5 / one-voxel displacement check: {case}")
    to_base = np.asarray(transform["index_to_robot_base_m_at_configured_reset"])
    scaled = to_base[:3, :3] / .0015
    np.testing.assert_allclose(scaled.T @ scaled, np.eye(3), atol=1e-7)
    if np.linalg.det(scaled) <= 0:
        raise ValueError("Patient-to-robot transform reflects axes")
    audit = {
        "native_CT_sha256": ct, "processed_labels_sha256": m["outputs"]["combined_label_map.nii.gz"],
        "frozen_split_L5_fingerprint": original["l5_fingerprint"],
        "documented_or_exact_prior_exposure": False, "unresolved_alias_limit": exposure["alias_limit"],
        "native_CT_affine": native.affine.tolist(), "processed_affine": label.affine.tolist(),
        "right_of_L5_mesh_midpoint": True, "source_label_ids_verified": [27, 28],
        "reference_to_native_surface_mm": stats(np.linalg.norm(core - a, axis=1)),
        "reference_to_processed_surface_mm": stats(distance),
        "native_to_processed_nearest_surface_displacement_mm": stats(displacement),
        "outside_processed_half_isosurface": int((inside < .5 - 1e-5).sum()),
        "distance_over_voxel_mm": int((distance > 1.5).sum()),
        "reference_RAS_mm_not_snapped": core.tolist(), "reference_processed_index": index.tolist(),
        "reference_robot_base_mm_at_reset": (1000 * nib.affines.apply_affine(to_base, index)).tolist(),
    }
    return label, volume, index, audit, m


def picks(rows, geometry, initial):
    ranking = geometry["ranking"]
    feasible = [v for v in rows if v["static_feasible"]]
    targets = balanced(sorted((v for v in feasible if v["potential_first_hit_columns"] >= 3),
                              key=lambda v: (-v["score"], v["candidate_id"])),
                       120, [], ranking, "geometry_target")
    control = [v for v in feasible if v["potential_first_hit_columns"] < 3]
    reference = np.array([p["command"] for p in targets]) if targets else np.array([initial])
    groups = {k: [] for k in sorted(set(control_kind(v) for v in control))}
    for p in control:
        groups[control_kind(p)].append(p)
    controls = []
    for kind, items in groups.items():
        ordered = sorted(items, key=lambda p: (np.linalg.norm((reference - p["command"]) * [1.5, 1.5, 25],
                                                               axis=1).min(),
                                              -p["core_columns"], p["candidate_id"]))
        controls += balanced(ordered, 40 // len(groups), targets + controls, ranking, kind)
    if len(controls) < 40:
        extra = balanced(sorted(control, key=lambda p: (-p["core_columns"], p["candidate_id"])),
                         40 - len(controls), targets + controls, ranking, "nearby_control")
        controls += [{**p, "purpose": control_kind(p)} for p in extra]
    return route(targets + controls, initial=initial)


def prepare_case(args, case, split, exposure, historical, old, *,
                 reference_bundle=None, seed=None, grid=(16, 12), select_primary=True):
    out = args.output / case
    out.mkdir(exist_ok=False)
    package = args.packages / case
    core, envelope, reference = (read_reference(args.review, case) if reference_bundle is None else reference_bundle)
    label, volume, core_index, audit, manifest = checked_package(package, case, split, exposure, core)
    write_json(out / "reference_and_geometry.json", {"reference": reference, **audit})
    np.savez_compressed(out / "reference.npz", annotation_core=core, annotation_uncertainty_region=envelope)

    cfg = yaml.safe_load((package / "guidance.yaml").read_text())
    old_range = np.asarray(cfg["sim"]["patient_xz_range"])
    lower, upper = old_range.copy()
    # Keep the proven reset pose. Extend only the offline sampling rectangle toward
    # the right side of this patient's target, with a bounded 45 mm extension.
    upper[0] = max(upper[0], min(np.ceil(core_index[:, 0].max()) + 8, upper[0] + 30))
    lower[2], upper[2] = old["workspace"][0][2], old["workspace"][1][2]
    surfaces = tuple(torch.load(package / f, map_location="cpu", weights_only=True).numpy()
                     for f in ("body_lowest_y_array.pt", "body_surface_normal_array.pt"))
    occupied = surfaces[0][int(lower[0]):int(upper[0])+1, int(lower[1]):int(upper[1])+1]
    if occupied.shape != tuple((upper[:2] - lower[:2] + 1).astype(int)) or (occupied <= 0).any():
        raise ValueError("Proposed rectangle lacks posterior contact geometry")
    bounds = [lower.tolist(), upper.tolist()]
    cfg["sim"]["patient_xz_range"] = bounds
    guidance = out / "guidance.yaml"
    guidance.write_text(yaml.safe_dump(cfg, sort_keys=False))
    protocol = {
        "anatomy": case, "reserved_seeds": old["reserved_seeds"], "gate": old["gate"],
        "ranking": old["ranking"], "workspace": bounds, "smoke_workspace": old_range.tolist(),
        "reference_sha256": digest(out / "reference.npz"), "guidance_sha256": digest(guidance),
        "geometry_only_planning_without_SAP_TP_subtype_masks": True,
        "capture": {k: v for k, v in old["capture"].items() if k != "stage1_context"},
        "primary": {"seed": CASES[case][2] if seed is None else seed, "target_budget": 120, "control_budget": 40},
    }
    write_json(out / "protocol.json", protocol)
    xs = np.unique(np.rint(np.linspace(lower[0], upper[0], grid[0])).astype(int))
    zs = np.unique(np.rint(np.linspace(lower[1], upper[1], grid[1])).astype(int))
    angles = [1., 1.3, np.pi/2, 1.82, 2.05, 2.3, 2.55, 2.76, 2.95, 3.]
    bone = [int(k) for k, v in yaml.safe_load(CONVERSION.read_text()).items() if v == 13]
    tree = cKDTree(core)
    rows = [evaluate_pose(i, tuple(map(float, pose)), volume, label.affine, surfaces, tree, bone,
                          None, protocol, historical["pilot"])
            for i, pose in enumerate(product(xs, zs, angles))]
    write_json(out / "survey.json", rows)
    initial = cfg["sim"]["patient_xz_init_range"][0]
    selected = picks(rows, protocol, initial) if select_primary else []
    if selected:
        write_schedule(out, "primary", selected, protocol, out / "protocol.json", out / "survey.json")
    result = {
        "surveyed": len(rows), "static_feasible": sum(p["static_feasible"] for p in rows),
        "in_plane": sum(p.get("core_samples_in_plane", 0) > 0 for p in rows),
        "in_field": sum(p.get("core_samples_in_fov", 0) > 0 for p in rows),
        "potential_first_hit": sum(p.get("potential_first_hit_columns", 0) >= 3 for p in rows),
        "planned": len(selected), "planned_kinds": dict(Counter(x["purpose"] for x in selected)),
        "planned_families": dict(Counter(x["family"] for x in selected)),
        "asset_manifest_sha256": digest(package / "manifest.json"),
        "label_resampling_mm": manifest["conversion"],
    }
    write_json(out / "survey_summary.json", result)
    print(case, result, flush=True)
    return protocol, rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("review", "packages", "exposure", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    verify(SPLIT, SPLIT_SHA)
    split, exposure = read_json(SPLIT), read_json(args.exposure)
    if set(CASES) != set(split["pilot_development"]) or not set(CASES) <= set(split["development"]):
        raise ValueError("Campaign must use only the frozen pilot development subjects")
    historical, old = read_json(HISTORICAL), read_json(HISTORICAL_CAPTURE)
    verify(ECHO, old["echo_rules_sha256"])
    for case in CASES:
        try:
            prepare_case(args, case, split, exposure, historical, old)
        except (AssertionError, ValueError, OSError, RuntimeError) as exc:
            import traceback
            write_json(args.output / case / "preparation_failed.json", {"error": str(exc), "traceback": traceback.format_exc()})
            print(case, "preparation failed", exc, flush=True)


if __name__ == "__main__":
    main()
