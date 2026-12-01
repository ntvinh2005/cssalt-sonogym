import json
from pathlib import Path

import nibabel as nib
import numpy as np
from PIL import Image
import vtk
from vtk.util.numpy_support import vtk_to_numpy

from build_annotation import sha256


WORKSPACE = Path(__file__).resolve().parent
CLOUD_CODES = {"annotation_core": 2, "annotation_uncertainty_region": 1}


def read_mesh(name):
    reader = vtk.vtkXMLPolyDataReader()
    reader.SetFileName(str(WORKSPACE / name))
    reader.Update()
    mesh = reader.GetOutput()
    vertices = vtk_to_numpy(mesh.GetPoints().GetData())
    faces = vtk_to_numpy(mesh.GetPolys().GetConnectivityArray()).reshape(-1, 3)
    return mesh, vertices, faces


def main():
    metadata = json.loads((WORKSPACE / "metadata.json").read_text())
    assert metadata["coordinate_system"] == "scanner_RAS_mm"
    assert metadata["annotation_status"] == "PROVISIONAL"
    assert metadata["feature_code"] == "RIGHT_L5_CRANIAL_TP_ROOT_LATERAL_SAP_NECK"
    assert metadata["label"] == 27 and metadata["side"] == "RIGHT"
    assert metadata["annotation_uncertainty_contains_core"] is False
    for name, path in metadata["input_paths"].items():
        path = Path(path)
        assert sha256(path) == metadata["input_sha256"][name]
        volume = nib.load(path)
        assert list(volume.shape) == metadata["nifti"]["shape"]
        np.testing.assert_array_equal(volume.affine, metadata["nifti"]["affine"])
        assert nib.aff2axcodes(volume.affine) == tuple(metadata["nifti"]["axis_codes"])
        assert volume.get_sform(coded=True)[1] == metadata["nifti"]["sform_code"]
        assert volume.get_qform(coded=True)[1] == metadata["nifti"]["qform_code"]

    full, full_vertices, full_faces = read_mesh("l5_exterior.vtp")
    patch, points, faces = read_mesh("l5_annotated_surface.vtp")
    assert full.GetNumberOfPoints() == metadata["external_l5_surface"]["mesh_vertices"]
    assert full.GetNumberOfCells() == metadata["external_l5_surface"]["mesh_triangles"]
    assert len(full_vertices) == 8378 and len(full_faces) == 16756
    categories = vtk_to_numpy(patch.GetCellData().GetScalars())
    assert set(categories) == set(CLOUD_CODES.values())
    centers = points[faces].mean(axis=1)
    locator = vtk.vtkStaticCellLocator()
    locator.SetDataSet(full)
    locator.BuildLocator()
    nearest = [0.0, 0.0, 0.0]
    cell_id, sub_id, dist_sq = vtk.reference(0), vtk.reference(0), vtk.reference(0.0)
    for point in points:
        locator.FindClosestPoint(point, nearest, cell_id, sub_id, dist_sq)
        assert float(dist_sq) < 1e-12

    with np.load(WORKSPACE / "annotation.npz", allow_pickle=False) as archive:
        assert set(archive.files) == set(CLOUD_CODES)
        combined = []
        for name, value in CLOUD_CODES.items():
            samples = archive[name]
            summary = metadata["sample_checks"][name]
            assert samples.shape == (summary["samples"], 3)
            assert samples.dtype.kind == "f" and np.isfinite(samples).all() and np.all(samples[:, 0] > 0)
            np.testing.assert_array_equal(samples, centers[categories == value])
            combined.append(samples)
    combined = np.concatenate(combined, axis=0)
    assert len(np.unique(combined, axis=0)) == len(combined)
    for file in WORKSPACE.glob("*.png"):
        with Image.open(file) as picture:
            picture.verify()
    print(f"Verified {len(combined)} distinct samples on the saved L5 mesh and decoded all PNGs.")


if __name__ == "__main__":
    main()
