from pathlib import Path
import hashlib
import json
import platform

import matplotlib
import nibabel as nib
import numpy as np
import scipy
from scipy import ndimage, spatial
import vtk
from vtk.util.numpy_support import vtk_to_numpy

from render import CASES, ROOT, SOURCE, load_case


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def mesh(path):
    reader = vtk.vtkSTLReader()
    reader.SetFileName(str(path))
    reader.Update()
    polydata = reader.GetOutput()
    faces = vtk_to_numpy(polydata.GetPolys().GetConnectivityArray()).reshape((-1, 3))
    vertices = vtk_to_numpy(polydata.GetPoints().GetData()).astype(np.float64)
    locator = vtk.vtkStaticCellLocator()
    locator.SetDataSet(polydata)
    locator.BuildLocator()
    return vertices[faces], locator


def nearest(locator, coordinates):
    points, distances = [], []
    for p in coordinates:
        closest = [0., 0., 0.]
        cell_id, sub_id, dist_squared = vtk.reference(0), vtk.reference(0), vtk.reference(0.)
        locator.FindClosestPoint(p, closest, cell_id, sub_id, dist_squared)
        points.append(closest)
        distances.append(float(dist_squared) ** .5)
    return np.array(points), np.array(distances)


def local_samples(triangles, anchors):
    lows = anchors.min(axis=0) - 2.0
    highs = anchors.max(axis=0) + 2.0
    near = np.all(triangles.max(axis=1) >= lows, axis=1)
    near &= np.all(triangles.min(axis=1) <= highs, axis=1)
    weights = np.array([[a, b, 4-a-b] for a in range(5) for b in range(5-a)]) / 4
    samples = (weights @ triangles[near]).reshape((-1, 3))
    return np.unique(np.round(samples, 7), axis=0)


def components(mask):
    rows = np.array(np.where(mask))
    lower, upper = rows.min(axis=1), rows.max(axis=1)
    bounds = tuple(slice(lo, hi + 1) for lo, hi in zip(lower, upper))
    labeled, count = ndimage.label(mask[bounds])
    sizes = np.bincount(labeled.ravel())
    results = []
    bounding_boxes = ndimage.find_objects(labeled)
    for label in sorted(range(1, count + 1), key=lambda value: sizes[value], reverse=True):
        box = bounding_boxes[label - 1]
        results.append({
            "voxels": int(sizes[label]),
            "ijk_min": [int(offset + part.start) for offset, part in zip(lower, box)],
            "ijk_max": [int(offset + part.stop - 1) for offset, part in zip(lower, box)],
        })
    return results


def build(case, definitions):
    case_root = ROOT / case
    ct_img, ct, masks = load_case(case)
    affine = ct_img.affine
    inverse = np.linalg.inv(affine)
    manifest_path = SOURCE / case / "annotation" / "manifest.json"
    native = json.loads(manifest_path.read_text())
    mesh_paths = {
        level: manifest_path.parent / f"native_vertebrae_{level}_RAS_mm.stl" for level in ("L4", "L5")
    }
    _, l4_locator = mesh(mesh_paths["L4"])
    l5, l5_locator = mesh(mesh_paths["L5"])
    seed_ijk = np.array(definitions["core"])
    border_ijk = np.array(definitions["border"])
    seed_ras = nib.affines.apply_affine(affine, seed_ijk)
    border_ras = nib.affines.apply_affine(affine, border_ijk)
    trace, core_snap = nearest(l5_locator, seed_ras)
    borders, border_snap = nearest(l5_locator, border_ras)

    line = np.concatenate([np.linspace(a, b, 13) for a, b in zip(trace, trace[1:])])
    line, _ = nearest(l5_locator, line)
    samples = local_samples(l5, np.concatenate((trace, borders)))
    d_core = spatial.cKDTree(line).query(samples)[0]
    d_border = spatial.cKDTree(borders).query(samples)[0]
    core = np.unique(np.concatenate((samples[d_core <= 1.1], trace)), axis=0)
    d_to_core = spatial.cKDTree(core).query(samples)[0]
    region = samples[(d_core > 1.1) & (d_border <= 1.15) & (d_to_core <= 6.0)]
    core_dist = float(spatial.distance.pdist(core).max())
    uncertain_dist = float(spatial.cKDTree(core).query(region)[0].max())
    _, mesh_dist = nearest(l5_locator, np.concatenate((core, region)))
    _, l4_dist = nearest(l4_locator, core)
    assert core_dist <= 12
    assert np.max(core_snap) <= 1.5
    assert np.max(border_snap) <= 1.5
    assert np.max(mesh_dist) <= 1.5
    assert uncertain_dist <= 6

    core_ijk = nib.affines.apply_affine(inverse, core)
    region_ijk = nib.affines.apply_affine(inverse, region)
    core_trace_mesh_ijk = nib.affines.apply_affine(inverse, trace)
    border_trace_mesh_ijk = nib.affines.apply_affine(inverse, borders)
    np.savez_compressed(case_root / "annotation.npz",
                        annotation_core=core,
                        annotation_uncertainty_region=region,
                        annotation_core_ijk=core_ijk,
                        annotation_uncertainty_region_ijk=region_ijk,
                        core_trace_ijk=seed_ijk,
                        uncertainty_trace_ijk=border_ijk,
                        core_trace_mesh_ijk=core_trace_mesh_ijk,
                        uncertainty_trace_mesh_ijk=border_trace_mesh_ijk,
                        ct_affine=affine)
    paths = {
        "native_ct": native["native_ct"],
        "native_mask_L4": native["native_masks"]["L4"],
        "native_mask_L5": native["native_masks"]["L5"],
        "native_mesh_L4": str(mesh_paths["L4"]),
        "native_mesh_L5": str(mesh_paths["L5"]),
    }
    source_inputs = {name: {"path": path, "sha256": sha256(path)} for name, path in paths.items()}
    assert source_inputs["native_ct"]["sha256"] == native["source"]["ct_sha256"]

    data = {
        "case_id": case,
        "coordinate_system": "CT RAS millimetres",
        "feature_code": "RIGHT_L5_CRANIAL_TP_ROOT_LATERAL_SAP_NECK",
        "annotation_status": "PROVISIONAL",
        "source_manifest": str(manifest_path),
        "source_inputs": source_inputs,
        "source_reference": {
            "record": native["source"]["record"],
            "version": native["source"]["version"],
            "license": native["source"]["license"],
            "doi": native["source"]["doi"],
        },
        "source_ct_shape": list(ct.shape),
        "source_ct_spacing_mm": list(map(float, ct_img.header.get_zooms())),
        "source_ct_affine": affine.tolist(),
        "numbers": {
            "n_core_points": len(core),
            "n_uncertainty_points": len(region),
            "core_diameter_mm": core_dist,
            "core_bounds_ijk": [core_ijk.min(axis=0).tolist(), core_ijk.max(axis=0).tolist()],
            "core_bounds_ras_mm": [core.min(axis=0).tolist(), core.max(axis=0).tolist()],
            "max_core_trace_to_l5_mesh_mm": float(core_snap.max()),
            "max_uncertainty_trace_to_l5_mesh_mm": float(border_snap.max()),
            "max_output_point_to_l5_mesh_mm": float(mesh_dist.max()),
            "max_uncertainty_to_nearest_core_mm": uncertain_dist,
            "min_core_to_l4_mesh_mm": float(l4_dist.min()),
            "core_trace_ras_mm": trace.tolist(),
            "core_trace_ct_intensity_hu": ndimage.map_coordinates(
                ct, core_trace_mesh_ijk.T, order=1, output=np.float64).tolist(),
            "core_trace_ct_intensity_hu_1p5_mm_craniolateral": ndimage.map_coordinates(
                ct, core_trace_mesh_ijk.T + np.array([[1], [0], [1]]) / np.sqrt(2),
                order=1, output=np.float64).tolist(),
            "core_trace_ct_intensity_hu_1p5_mm_caudomedial": ndimage.map_coordinates(
                ct, core_trace_mesh_ijk.T - np.array([[1], [0], [1]]) / np.sqrt(2),
                order=1, output=np.float64).tolist(),
        },
        "source_mask_components_6_connected": {
            level: components(mask) for level, mask in zip(("L4", "L5"), masks)
        },
        "runtime": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "nibabel": nib.__version__,
            "scipy": scipy.__version__,
            "matplotlib": matplotlib.__version__,
            "vtk": vtk.vtkVersion.GetVTKVersion(),
        },
    }
    (case_root / "metadata.json").write_text(json.dumps(data, indent=2) + "\n")
    print(case, json.dumps(data["numbers"]), flush=True)
    for level, parts in data["source_mask_components_6_connected"].items():
        print(case, level, len(parts), parts[:5], flush=True)


def main():
    traces = json.loads((ROOT / "trace_points.json").read_text())
    for case in CASES:
        build(case, traces[case])


if __name__ == "__main__":
    main()
