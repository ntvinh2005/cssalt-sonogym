"""Verify the source transforms and render native reference geometry."""
import json

import nibabel as nib
import numpy as np
import vtk
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from vtk.util.numpy_support import vtk_to_numpy

from export import nearest, sha256
from render import CASES, ROOT, SOURCE


def transformed_mesh(path, affine):
    reader = vtk.vtkSTLReader()
    reader.SetFileName(str(path))
    reader.Update()
    surface = reader.GetOutput()
    world = nib.affines.apply_affine(affine, vtk_to_numpy(surface.GetPoints().GetData()))
    points = vtk.vtkPoints()
    points.SetNumberOfPoints(len(world))
    for i, row in enumerate(world):
        points.SetPoint(i, row)
    surface.SetPoints(points)
    locator = vtk.vtkStaticCellLocator()
    locator.SetDataSet(surface)
    locator.BuildLocator()
    index = vtk_to_numpy(surface.GetPolys().GetConnectivityArray()).reshape((-1, 3))
    return world[index], locator


def draw_mesh(case, surfaces, core, uncertainty):
    midpoint = core.mean(axis=0)
    fig = plt.figure(figsize=(13, 4.7), layout="constrained")
    for index, (name, elevation, azimuth, half_width) in enumerate(
            (("Posterior overview", 14, -83, 67), ("Posterolateral", 20, -64, 27),
             ("Superior-oblique", 52, -34, 22)), 1):
        ax = fig.add_subplot(1, 3, index, projection="3d", computed_zorder=False)
        center = np.median(surfaces[1].reshape(-1, 3), axis=0) + (0, 0, 14) if index == 1 else midpoint
        low, high = center - half_width, center + half_width
        for zorder, (triangles, tint) in enumerate(zip(surfaces, ((.69, .55, .90), (.63, .78, .84))), 1):
            local = (triangles.max(axis=1) >= low).all(axis=1) & (triangles.min(axis=1) <= high).all(axis=1)
            triangles = triangles[local]
            normals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
            denom = np.linalg.norm(normals, axis=1).clip(min=1e-9)
            diffuse = np.abs(normals @ np.array((.35, -.80, .48)) / denom)
            shade = .56 + .42 * diffuse
            faces = shade[:, None] * np.asarray(tint)[None]
            ax.add_collection3d(Poly3DCollection(triangles, facecolors=faces, linewidth=0,
                                                alpha=.42 if index == 1 else .28, zorder=zorder))
        ax.scatter(*uncertainty.T, c="#ba2069", s=3.3, alpha=.8, depthshade=False, zorder=4)
        ax.scatter(*core.T, c="#ffbd13", s=5.8, alpha=1, depthshade=False, zorder=5)
        ax.set(xlim=(low[0], high[0]), ylim=(low[1], high[1]), zlim=(low[2], high[2]),
               xlabel="R (mm)", ylabel="A (mm)", zlabel="S (mm)", title=name)
        ax.set_box_aspect((1, 1, 1))
        ax.tick_params(labelsize=6, pad=0)
        ax.view_init(elev=elevation, azim=azimuth)
    legend = [Line2D([0], [0], marker="o", c=c, linestyle="", label=name)
              for name, c in (("L4", "#9a7abf"), ("L5", "#7eabb4"),
                              ("Core", "#ffbd13"), ("Uncertainty", "#ba2069"))]
    fig.legend(handles=legend, loc="outside lower center", ncols=4)
    fig.suptitle(f"{case} | Native anatomical evidence | CT RAS millimetres")
    fig.savefig(ROOT / case / "proposal_surface.png", dpi=165)
    plt.close(fig)


def verify_and_render(case):
    study = ROOT / case
    package = SOURCE / case
    manifest = json.loads((package / "manifest.json").read_text())
    resolved = json.loads((package / "transforms.json").read_text())
    inputs = {name: sha256(package / name)
              for name in ("combined_label_map.nii.gz", "transforms.json", "vertebrae_L5.stl")}
    assert all(manifest["outputs"][name] == value for name, value in inputs.items())
    with np.load(study / "annotation.npz", allow_pickle=False) as annotation:
        core = annotation["annotation_core"]
        uncertainty = annotation["annotation_uncertainty_region"]
        source_affine = annotation["ct_affine"]
    affine = nib.load(package / "combined_label_map.nii.gz").affine
    np.testing.assert_allclose(affine, resolved["image_to_ct_ras_mm"], atol=1e-6, rtol=0)
    np.testing.assert_allclose(source_affine, resolved["native_index_to_ct_ras_mm"], atol=1e-6, rtol=0)
    expected = np.linalg.inv(affine) @ source_affine
    np.testing.assert_allclose(expected, resolved["native_index_to_processed_index"], atol=1e-6, rtol=0)
    to_robot = np.asarray(resolved["index_to_robot_base_m_at_configured_reset"])
    rotation = to_robot[:3, :3] / .0015
    np.testing.assert_allclose(rotation.T @ rotation, np.eye(3), atol=1e-7, rtol=0)
    np.testing.assert_allclose(np.linalg.det(rotation), 1., atol=1e-7, rtol=0)
    point = np.concatenate((core, uncertainty))
    to_base = to_robot @ np.linalg.inv(affine)
    robot = nib.affines.apply_affine(to_base, point)
    recovered = nib.affines.apply_affine(np.linalg.inv(to_base), robot)
    residual = np.linalg.norm(recovered - point, axis=1).max()
    _, locator = transformed_mesh(package / "vertebrae_L5.stl", affine)
    _, gap = nearest(locator, point)
    assert residual < 1e-6 and gap.max() < 1.5
    surfaces = [transformed_mesh(package / "annotation" / f"native_vertebrae_{level}_RAS_mm.stl",
                                 np.eye(4))[0] for level in ("L4", "L5")]
    draw_mesh(case, surfaces, core, uncertainty)
    processed_i = nib.affines.apply_affine(np.linalg.inv(affine), point)[:, 0]
    result = {
        "source_package": str(package),
        "source_hashes_verified": inputs,
        "annotation_sha256": sha256(study / "annotation.npz"),
        "reference_index_to_CT_RAS_max_roundtrip_mm": float(residual),
        "native_points_to_processed_L5_surface_max_core_mm": float(gap[:len(core)].max()),
        "native_points_to_processed_L5_surface_max_uncertainty_mm": float(gap[len(core):].max()),
        "indexed_smoke_workspace_only": resolved["workspace_index"],
        "target_range_processed_i": [float(processed_i.min()), float(processed_i.max())],
        "scope": "Offline coordinate and surface correspondence. Probe reach and echo evidence are unmeasured.",
    }
    (study / "geometry_verification.json").write_text(json.dumps(result, indent=2) + "\n")
    print(case, result, flush=True)


if __name__ == "__main__":
    for case_id in CASES:
        verify_and_render(case_id)
