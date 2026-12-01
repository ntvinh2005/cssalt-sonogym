"""Freeze the shared part of two CT-defined cortical patches."""

import argparse
import importlib.util
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy.spatial import cKDTree
import vtk
from vtk.util.numpy_support import numpy_to_vtk, numpy_to_vtkIdTypeArray, vtk_to_numpy

from workflows.mbb_direct_sonographic.prepare import digest, read_json, verify, write_json
from .annotation_gate import sealed_annotation


def make_mesh(triangles):
    vertices, connectivity = np.unique(triangles.reshape(-1, 3), axis=0, return_inverse=True)
    points = vtk.vtkPoints()
    points.SetData(numpy_to_vtk(vertices, deep=True))
    cells = vtk.vtkCellArray()
    cells.SetData(numpy_to_vtkIdTypeArray(np.arange(0, connectivity.size + 1, 3, dtype=np.int64), deep=True),
                  numpy_to_vtkIdTypeArray(connectivity.reshape(-1).astype(np.int64), deep=True))
    mesh = vtk.vtkPolyData()
    mesh.SetPoints(points)
    mesh.SetPolys(cells)
    return mesh


def choose_intersection(a_triangles, b_triangles):
    mesh = make_mesh(a_triangles)
    locator = vtk.vtkStaticCellLocator()
    locator.SetDataSet(mesh)
    locator.BuildLocator()
    selected = []
    for tri in b_triangles:
        all_inside = True
        for vertex in np.vstack((tri, tri.mean(0))):
            hit = [0., 0., 0.]
            cell, sub, distance2 = vtk.mutable(0), vtk.mutable(0), vtk.mutable(0.)
            locator.FindClosestPoint(vertex, hit, cell, sub, distance2)
            if float(distance2) > 1e-8:
                all_inside = False
                break
        selected.append(all_inside)
    return b_triangles[np.asarray(selected, dtype=bool)]


def area(tris):
    return float(0.5 * np.linalg.norm(np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0]), axis=-1).sum())


def freeze(a, b, ct, labels, config_file, comparison, reviewer, historical, output):
    config = read_json(config_file)
    audit = read_json(comparison)
    if audit["status"] != "ANATOMICAL_REVIEW_REQUIRED":
        raise ValueError("frozen geometry requirements did not pass")
    verify(config_file, audit["config_sha256"])
    verify(ct, config["ct_sha256"])
    verify(labels, config["label_map_sha256"])
    records = [sealed_annotation(folder, config) for folder in (a, b)]
    if [item[3] for item in records] != [record["seal_sha256"] for record in audit["sources"]]:
        raise ValueError("review inputs differ from the independent sealed geometry")
    review = read_json(reviewer)
    if review["decision"] != "PROVISIONAL_MATCHING_BONY_FEATURE":
        raise ValueError("the cortical feature has not passed the anatomical review")
    verify(comparison, review["agreement_sha256"])
    verify(comparison.with_name("ct_and_proxy_comparison.png"), review["ct_comparison_sha256"])

    spec = importlib.util.spec_from_file_location("sealed_annotator_a", a / "annotate.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    image, _, data, bone, solid, lower, _, _ = mod.read_images(ct, labels)
    vertices, faces = mod.surface(solid, lower, image.affine)
    codes, *_ = mod.annotate(vertices, faces, bone, data, image.affine)
    a_triangles = vertices[faces[codes == 2]]
    np.testing.assert_array_equal(mod.sample_triangles(a_triangles), records[0][1])

    reader = vtk.vtkXMLPolyDataReader()
    reader.SetFileName(str(b / "l5_annotated_surface.vtp"))
    reader.Update()
    geom = reader.GetOutput()
    triangles = vtk_to_numpy(geom.GetPoints().GetData())[vtk_to_numpy(
        geom.GetPolys().GetConnectivityArray()).reshape(-1, 3)]
    b_triangles = triangles[vtk_to_numpy(geom.GetCellData().GetScalars()) == 2]
    np.testing.assert_allclose(b_triangles.mean(1), records[1][1], atol=1e-6)
    shared = choose_intersection(a_triangles, b_triangles).astype(float)
    shared_area = area(shared)
    if not config["annotation"]["min_consensus_area_mm2"] <= shared_area <= min(area(a_triangles), area(b_triangles)):
        raise ValueError("literal shared core has insufficient surface extent")
    core = mod.sample_triangles(shared)
    envelope = np.unique(np.concatenate([item[j] for item in records for j in (1, 2)]), axis=0)
    envelope_error = cKDTree(core).query(envelope)[0]
    historical_file = historical / "historical_proxy.npz"
    historical_digest = next(line.split()[0] for line in (historical / "checksums.sha256").read_text().splitlines()
                             if line.split()[-1] == historical_file.name)
    verify(historical_file, historical_digest)
    with np.load(historical_file, allow_pickle=False) as saved:
        old = saved["points_ras_mm"]
    old_distance = cKDTree(core).query(old)[0]
    # Store only actual shared surface samples and preserve the two original envelopes.
    output.mkdir(parents=True, exist_ok=False)
    path = output / "reference.npz"
    np.savez_compressed(path, annotation_core=core, annotation_uncertainty_region=envelope, core_triangles=shared)
    record = {
        "status": "PROVISIONAL_BONE_REFERENCE_ESTABLISHED", "anatomy": config["anatomy"],
        "coordinate_system": config["coordinate_system"], "input_coordinate_provenance": "NIfTI aligned-anatomy sform RAS+",
        "feature_code": config["feature_code"], "clinician_validated": False,
        "annotation_agreement_sha256": digest(comparison), "anatomical_review_sha256": digest(reviewer),
        "reference_sha256": digest(path), "configuration_sha256": digest(config_file),
        "selected_area_mm2": [area(a_triangles), area(b_triangles), shared_area],
        "shared_triangles": len(shared), "shared_surface_sample_count": len(core),
        "uncertainty_p95_from_shared_core_mm": float(np.percentile(envelope_error, 95)),
        "uncertainty_max_from_shared_core_mm": float(envelope_error.max()),
        "historical_midpoint_distance_to_shared_core_mm": {
            "median": float(np.median(old_distance)), "p95": float(np.percentile(old_distance, 95)),
            "max": float(old_distance.max()), "min": float(old_distance.min()), "count": len(old),
        },
        "annotation_seals": [r[3] for r in records],
    }
    write_json(output / "reference.json", record)
    print(record)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("a", "b", "ct", "labels", "config-file", "comparison", "reviewer", "historical", "output"):
        cli.add_argument(f"--{key}", type=Path, required=True)
    freeze(*vars(cli.parse_args()).values())
