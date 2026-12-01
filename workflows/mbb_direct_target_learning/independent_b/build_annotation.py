from __future__ import annotations

import argparse
import hashlib
import json
import platform
import subprocess
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.patheffects as path_effects
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection, PolyCollection
from matplotlib.colors import to_rgb
from matplotlib.lines import Line2D
from matplotlib.ticker import MultipleLocator
import nibabel as nib
import numpy as np
import scipy
from scipy.ndimage import binary_fill_holes, label, map_coordinates
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
import vtk
from vtk.util.numpy_support import numpy_to_vtk, numpy_to_vtkIdTypeArray, vtk_to_numpy


OUTPUT = Path(__file__).resolve().parent
ASSETS = Path("/blue/lampotan/share/vinhnguyen1/cssalt-sonogym-runtime/assets/data/HumanModels")
CT = ASSETS / "selected_dataset/s0010/ct.nii.gz"
LABELS = ASSETS / "selected_dataset_stl/s0010/combined_label_map.nii.gz"
L5 = 27
CORE_COLOR = "#16e7ea"
UNCERTAINTY_COLOR = "#ffb648"
OUTLINE_COLORS = {25: "#999999", 26: "#a388c3", 27: "#80c1ff", 28: "#83bf8e"}
AXIS_NAMES = ("R [+] / L [−]", "A [+] / P [−]", "S [+] / I [−]")
PLANES = {"axial": (0, 1, 2), "sagittal": (1, 2, 0), "coronal": (0, 2, 1)}


def read_inputs():
    ct = nib.load(CT)
    seg = nib.load(LABELS)
    assert ct.shape == seg.shape and np.array_equal(ct.affine, seg.affine)
    assert nib.aff2axcodes(ct.affine) == ("R", "A", "S")
    assert np.array_equal(ct.affine[:3, :3], np.eye(3) * 1.5)
    for volume in (ct, seg):
        assert volume.get_sform(coded=True)[1] == 2
        assert volume.get_qform(coded=True)[1] == 0
    return ct, seg


def ras(affine, indices):
    return nib.affines.apply_affine(affine, indices)


def surface(mask, affine):
    indices = np.array(np.where(mask))
    low = indices.min(axis=1) - 2
    high = indices.max(axis=1) + 3
    cropped = mask[tuple(slice(a, b) for a, b in zip(low, high))]
    component, count = label(cropped)
    volumes = np.bincount(component.ravel())[1:]
    assert count and volumes.max() == cropped.sum()
    outside_only = binary_fill_holes(cropped)
    volume = vtk.vtkImageData()
    volume.SetDimensions(outside_only.shape)
    volume.SetSpacing(*np.diag(affine)[:3])
    volume.SetOrigin(*ras(affine, low))
    scalars = numpy_to_vtk(outside_only.astype(np.uint8).ravel(order="F"), deep=True)
    volume.GetPointData().SetScalars(scalars)
    extractor = vtk.vtkFlyingEdges3D()
    extractor.SetInputData(volume)
    extractor.SetValue(0, 0.5)
    extractor.ComputeNormalsOff()
    extractor.ComputeGradientsOff()
    extractor.Update()
    normals = vtk.vtkPolyDataNormals()
    normals.SetInputConnection(extractor.GetOutputPort())
    normals.SetSplitting(False)
    normals.SetAutoOrientNormals(True)
    normals.SetConsistency(True)
    normals.ComputeCellNormalsOn()
    normals.ComputePointNormalsOff()
    normals.Update()
    mesh = normals.GetOutput()
    vertices = vtk_to_numpy(mesh.GetPoints().GetData()).astype(np.float64)
    faces = vtk_to_numpy(mesh.GetPolys().GetConnectivityArray()).reshape(-1, 3).astype(np.int32)
    outward = vtk_to_numpy(mesh.GetCellData().GetNormals()).astype(np.float64)
    edge_filter = vtk.vtkFeatureEdges()
    edge_filter.SetInputData(mesh)
    edge_filter.BoundaryEdgesOn()
    edge_filter.NonManifoldEdgesOn()
    edge_filter.FeatureEdgesOff()
    edge_filter.ManifoldEdgesOff()
    edge_filter.Update()
    assert edge_filter.GetOutput().GetNumberOfCells() == 0
    return mesh, vertices, faces, outward, {
        "mask_voxels": int(cropped.sum()),
        "filled_interior_voxels": int(outside_only.sum() - cropped.sum()),
        "component_count": count,
        "mesh_vertices": len(vertices),
        "mesh_triangles": len(faces),
        "mesh_boundary_or_nonmanifold_edges": edge_filter.GetOutput().GetNumberOfCells(),
    }


def get_axis_mm(affine, axis, indices):
    return affine[axis, axis] * np.asarray(indices) + affine[axis, 3]


def slices(ct, seg, affine, plane, fixed, spans, output, points=None, show_labels=True,
           step=None):
    horz, vert, orth = PLANES[plane]
    columns = 4
    rows = (len(fixed) + columns - 1) // columns
    fig, panels = plt.subplots(rows, columns, figsize=(15, rows * 3.25), squeeze=False)
    for value, panel in zip(fixed, panels.ravel()):
        ranges = [np.arange(*a) for a in spans]
        ranges[orth] = np.array([value])
        index = np.ix_(*ranges)
        pixels = np.take(ct[index], 0, axis=orth).T
        labels = np.take(seg[index], 0, axis=orth).T
        h = get_axis_mm(affine, horz, ranges[horz])
        v = get_axis_mm(affine, vert, ranges[vert])
        coord = get_axis_mm(affine, orth, value)
        panel.imshow(pixels, cmap="gray", origin="lower", interpolation="nearest",
                     extent=(h[0] - 0.75, h[-1] + 0.75, v[0] - 0.75, v[-1] + 0.75),
                     vmin=-150, vmax=850)
        if show_labels:
            for label_id, color in OUTLINE_COLORS.items():
                mask = labels == label_id
                if mask.any() and not mask.all():
                    panel.contour(h, v, mask, levels=[0.5], colors=[color],
                                  linewidths=0.62, alpha=0.72)
        if points:
            for polygons, color in points:
                segments = section(polygons, orth, coord)
                if len(segments):
                    panel.add_collection(LineCollection(segments[:, :, [horz, vert]],
                                                        colors=[color], linewidths=2.0))
        left = h[0] + 2
        base = v[0] + 3
        stroke = [path_effects.withStroke(linewidth=3.2, foreground="black")]
        panel.plot([left, left + 10], [base, base], color="white", linewidth=1.8,
                   path_effects=stroke)
        panel.text(left, base + 1, "10 mm", color="white", fontsize=7, va="bottom",
                   path_effects=[path_effects.withStroke(linewidth=1.6, foreground="black")])
        panel.set_title(f"Index {value}    {AXIS_NAMES[orth][0]} {coord:.2f} mm", fontsize=9)
        panel.set_xlabel(AXIS_NAMES[horz], fontsize=7, labelpad=1)
        panel.set_ylabel(AXIS_NAMES[vert], fontsize=7, labelpad=1)
        panel.tick_params(labelsize=7, length=2)
        if step is not None:
            panel.xaxis.set_major_locator(MultipleLocator(step))
            panel.yaxis.set_major_locator(MultipleLocator(step))
            panel.grid(alpha=0.25, lw=0.45)
    for panel in panels.ravel()[len(fixed):]:
        panel.axis("off")
    legend = []
    if show_labels:
        legend.extend(Line2D([0], [0], color=OUTLINE_COLORS[k], label=name)
                      for k, name in [(25, "Sacrum"), (26, "S1"), (27, "L5"), (28, "L4")])
    if points:
        legend.extend([Line2D([0], [0], color=CORE_COLOR, label="Core"),
                       Line2D([0], [0], color=UNCERTAINTY_COLOR, label="Uncertainty")])
    fig.suptitle(f"s0010 · {plane.capitalize()} CT on the supplied voxel grid · NIfTI RAS+ (mm)", y=0.995)
    if legend:
        fig.legend(handles=legend, loc="upper center", bbox_to_anchor=(0.5, 0.975),
                   ncols=len(legend), fontsize=8)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(OUTPUT / output, dpi=170)
    plt.close(fig)


VIEWS = {
    "posterior": ((0, -1, 0), (0, 0, 1)),
    "superior": ((0, 0, 1), (0, 1, 0)),
    "right lateral": ((1, 0, 0), (0, 0, 1)),
    "right posterosuperior": ((0.50, -0.75, 1.20), (0, 0, 1)),
}


def plot_surface(geometry, output, selected=None, detail_bounds=None, views=VIEWS):
    _, vertices, faces, normals, _ = geometry
    triangles = vertices[faces]
    if selected is not None:
        triangles, normals, classification = selected
    fig, panels = plt.subplots(2, 2, figsize=(13.2, 10.5))
    colors = np.tile(to_rgb("#c6c1b6"), (len(triangles), 1))
    if selected is not None:
        colors[classification == 1] = to_rgb(UNCERTAINTY_COLOR)
        colors[classification == 2] = to_rgb(CORE_COLOR)
    for (view, (toward, vertical)), panel in zip(views.items(), panels.ravel()):
        toward = np.asarray(toward, dtype=float)
        toward /= np.linalg.norm(toward)
        horizontal = np.cross(vertical, toward)
        horizontal /= np.linalg.norm(horizontal)
        vertical = np.cross(toward, horizontal)
        basis = np.stack((horizontal, vertical, toward))
        projection = vertices @ basis.T
        tri = triangles @ basis.T
        order = np.argsort(tri[:, :, 2].mean(axis=1), kind="stable")
        shade = np.clip(0.55 + 0.45 * (normals @ toward), 0.30, 1.0)
        panel.add_collection(PolyCollection(tri[order, :, :2],
                                            facecolors=colors[order] * shade[order, None],
                                            edgecolors="face", linewidths=0.15))
        bounds = projection[:, :2]
        if detail_bounds is not None:
            bounds = detail_bounds @ np.stack((horizontal, vertical)).T
        low, high = bounds.min(axis=0) - 4, bounds.max(axis=0) + 4
        panel.set(xlim=(low[0], high[0]), ylim=(low[1], high[1]),
                  title=view.title(), aspect="equal")
        panel.plot([low[0] + 2, low[0] + 12], [low[1] + 1] * 2, color="black", lw=2)
        panel.text(low[0] + 2, low[1] + 1.6, "10 mm", fontsize=8)
        if view in ("posterior", "superior"):
            panel.set_xlabel(AXIS_NAMES[0] if horizontal[0] > 0 else "L [+] / R [−]")
        if view == "right lateral":
            panel.set_xlabel(AXIS_NAMES[1] if horizontal[1] > 0 else "P [+] / A [−]")
        if view != "right posterosuperior":
            panel.set_ylabel(AXIS_NAMES[1] if view == "superior" else AXIS_NAMES[2])
        else:
            panel.set(xlabel="Horizontal projection (mm)", ylabel="Vertical projection (mm)")
    fig.suptitle("s0010 · complete L5 exterior surface from label 27")
    if selected is not None:
        fig.legend(handles=[Line2D([0], [0], color=CORE_COLOR, lw=4, label="Core"),
                            Line2D([0], [0], color=UNCERTAINTY_COLOR, lw=4, label="Uncertainty")],
                   loc="upper center", bbox_to_anchor=(0.5, 0.951), ncols=2)
    fig.tight_layout(rect=(0, 0, 1, 0.935))
    fig.savefig(OUTPUT / output, dpi=180)
    plt.close(fig)


def inspection(ct, sg, affine, geometry):
    plot_surface(geometry, "inspection_l5_surface.png")
    spans = ((100, 163), (56, 115), (101, 148))
    slices(ct, sg, affine, "axial", range(111, 135, 2), spans, "inspection_axial.png")
    slices(ct, sg, affine, "sagittal", range(137, 161, 2), spans, "inspection_sagittal.png")
    slices(ct, sg, affine, "coronal", range(66, 90, 2), spans, "inspection_coronal.png")


def detail(ct, sg, affine, geometry):
    spans = ((135, 155), (76, 99), (117, 137))
    slices(ct, sg, affine, "axial", range(123, 131), spans, "detail_axial.png", step=3)
    slices(ct, sg, affine, "sagittal", range(140, 148), spans, "detail_sagittal.png", step=3)
    slices(ct, sg, affine, "coronal", range(82, 94), spans, "detail_coronal.png", step=3)
    bounds = np.stack(np.meshgrid([12, 33], [78, 103], [309, 333]), axis=-1).reshape(-1, 3)
    plot_surface(geometry, "detail_l5_surface.png", detail_bounds=bounds)


def section(triangles, axis, coordinate):
    delta = triangles[:, :, axis] - coordinate
    straddles = (delta.min(axis=1) <= 1e-7) & (delta.max(axis=1) >= -1e-7)
    segments = []
    for triangle, difference in zip(triangles[straddles], delta[straddles]):
        hits = list(triangle[np.abs(difference) <= 1e-7])
        for start, end in [(0, 1), (1, 2), (2, 0)]:
            if difference[start] * difference[end] < -1e-14:
                fraction = -difference[start] / (difference[end] - difference[start])
                hits.append(triangle[start] + fraction * (triangle[end] - triangle[start]))
        if len(hits) == 2:
            segments.append(hits)
        elif len(hits) == 3:
            segments.extend([[hits[0], hits[1]], [hits[1], hits[2]], [hits[2], hits[0]]])
    return np.asarray(segments, dtype=np.float64).reshape(-1, 2, 3)


def subdivision_weights(divisions):
    triangles = []
    for j in range(divisions):
        for k in range(divisions - j):
            triangles.append([(j, k), (j + 1, k), (j, k + 1)])
            if j + k + 1 < divisions:
                triangles.append([(j + 1, k), (j + 1, k + 1), (j, k + 1)])
    weights = np.asarray(triangles, dtype=np.float64) / divisions
    return np.concatenate((1 - weights.sum(axis=2, keepdims=True), weights), axis=2)


def trace_distance(samples, affine, trace):
    coordinates = get_axis_mm(affine, 1, trace[:, 0])
    bends = np.stack([np.interp(samples[:, 1], coordinates, trace[:, index])
                      for index in range(1, 7)], axis=1).reshape(-1, 3, 2)
    offsets = samples[:, None, [0, 2]] - bends[:, :2]
    edges = bends[:, 1:] - bends[:, :2]
    fraction = np.clip((edges * offsets).sum(axis=2) / (edges ** 2).sum(axis=2), 0, 1)
    return np.linalg.norm(offsets - edges * fraction[:, :, None], axis=2).min(axis=1)


def polygon_components(triangles):
    _, cells = np.unique(triangles.reshape(-1, 3), axis=0, return_inverse=True)
    edges = cells.reshape(-1, 3)[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2)
    edges.sort(axis=1)
    _, inverse, counts = np.unique(edges, axis=0, return_inverse=True, return_counts=True)
    face_ids = np.repeat(np.arange(len(triangles)), 3)
    order = np.argsort(inverse, kind="stable")
    start = np.cumsum(counts) - counts
    pairs = start[counts == 2]
    graph = coo_matrix((np.ones(len(pairs)), (face_ids[order[pairs]], face_ids[order[pairs + 1]])),
                       shape=(len(triangles), len(triangles))).tocsr()
    _, labels_by_face = connected_components(graph, directed=False)
    return np.sort(np.bincount(labels_by_face))[::-1].tolist()


def select_surface(geometry, affine):
    _, vertices, faces, normals, _ = geometry
    trace = np.loadtxt(OUTPUT / "traces.csv", delimiter=",", skiprows=1)
    triangles = vertices[faces]
    lower = np.array([14, get_axis_mm(affine, 1, 83), 313])
    upper = np.array([27, get_axis_mm(affine, 1, 91), 325])
    intersects_search_box = np.all(triangles.max(axis=1) >= lower, axis=1)
    intersects_search_box &= np.all(triangles.min(axis=1) <= upper, axis=1)
    near = np.einsum("tbi,fic->ftbc", subdivision_weights(4), triangles[intersects_search_box])
    local_normals = normals[intersects_search_box]
    normal_cross_section = np.maximum(local_normals[:, 0], local_normals[:, 2])
    center = near.mean(axis=2)
    distance = trace_distance(center.reshape(-1, 3), affine, trace).reshape(center.shape[:2])
    core_slice_range = get_axis_mm(affine, 1, [85, 89])
    core = (distance <= 0.85) & (normal_cross_section[:, None] > 0.01)
    core &= (center[:, :, 1] >= core_slice_range[0] - 1e-7)
    core &= (center[:, :, 1] <= core_slice_range[1] + 1e-7)
    uncertainty = (distance <= 2.10) & (center[:, :, 1] >= lower[1] - 1e-7)
    uncertainty &= (center[:, :, 1] <= upper[1] + 1e-7)
    uncertainty &= ~core
    code = np.where(core, 2, np.where(uncertainty, 1, 0)).astype(np.uint8)
    subdivided = np.concatenate((triangles[~intersects_search_box], near.reshape(-1, 3, 3)), axis=0)
    directions = np.concatenate((normals[~intersects_search_box], np.repeat(local_normals, 16, axis=0)))
    all_codes = np.concatenate((np.zeros((~intersects_search_box).sum(), dtype=np.uint8), code.ravel()))
    return subdivided, directions, all_codes, int(code.size)


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def summarize(samples, triangles, normals, affine, ct, mask, source_mesh):
    box = np.stack((samples.min(axis=0), samples.max(axis=0))).round(6).tolist()
    cross = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    area = (np.linalg.norm(cross, axis=1) / 2).sum()
    closest = vtk.vtkStaticCellLocator()
    closest.SetDataSet(source_mesh)
    closest.BuildLocator()
    nearest = [0.0, 0.0, 0.0]
    face_id, sub_id, distance_squared = vtk.reference(0), vtk.reference(0), vtk.reference(0.0)
    maximum_distance_squared = 0.0
    for point in samples:
        closest.FindClosestPoint(point, nearest, face_id, sub_id, distance_squared)
        maximum_distance_squared = max(maximum_distance_squared, float(distance_squared))
    assert maximum_distance_squared < 1e-12
    inv_affine = np.linalg.inv(affine)
    interior = ras(inv_affine, samples - normals * 0.75)
    exterior = ras(inv_affine, samples + normals * 0.75)
    ct_inside = map_coordinates(ct, interior.T, order=1, output=np.float64)
    ct_outside = map_coordinates(ct, exterior.T, order=1, output=np.float64)
    mask_inside = map_coordinates(mask, interior.T, order=1, output=np.float64)
    mask_outside = map_coordinates(mask, exterior.T, order=1, output=np.float64)
    assert np.all(mask_inside > mask_outside)
    return {
        "samples": len(samples),
        "ras_axis_aligned_bounds_mm": box,
        "area_mm2": round(float(area), 6),
        "max_source_mesh_distance_mm": float(np.sqrt(maximum_distance_squared)),
        "edge_connected_triangle_counts": polygon_components(triangles),
        "ct_inward_value_at_0p75_mm_median": float(np.median(ct_inside)),
        "ct_outward_value_at_0p75_mm_median": float(np.median(ct_outside)),
        "ct_inward_gt_outward": int((ct_inside > ct_outside).sum()),
        "mask_inward_gt_outward": int((mask_inside > mask_outside).sum()),
    }


def write_surface(mesh, triangles, codes):
    writer = vtk.vtkXMLPolyDataWriter()
    writer.SetFileName(str(OUTPUT / "l5_exterior.vtp"))
    writer.SetInputData(mesh)
    assert writer.Write() == 1

    points, ids = np.unique(triangles.reshape(-1, 3), axis=0, return_inverse=True)
    vtk_points = vtk.vtkPoints()
    vtk_points.SetData(numpy_to_vtk(points, deep=True))
    cells = vtk.vtkCellArray()
    offsets = np.arange(0, len(ids) + 1, 3, dtype=np.int64)
    cells.SetData(numpy_to_vtkIdTypeArray(offsets, deep=True),
                  numpy_to_vtkIdTypeArray(ids.astype(np.int64), deep=True))
    patch = vtk.vtkPolyData()
    patch.SetPoints(vtk_points)
    patch.SetPolys(cells)
    categories = numpy_to_vtk(codes, deep=True)
    categories.SetName("annotation_category_1_uncertainty_2_core")
    patch.GetCellData().SetScalars(categories)
    writer = vtk.vtkXMLPolyDataWriter()
    writer.SetFileName(str(OUTPUT / "l5_annotated_surface.vtp"))
    writer.SetInputData(patch)
    assert writer.Write() == 1


def export(ct, sg, affine, geometry):
    triangles, normals, codes, candidates = select_surface(geometry, affine)
    groups = {k: triangles[codes == v] for k, v in
              [("annotation_core", 2), ("annotation_uncertainty_region", 1)]}
    clouds = {key: value.mean(axis=1) for key, value in groups.items()}
    for cloud in clouds.values():
        assert cloud.ndim == 2 and cloud.shape[1] == 3 and np.isfinite(cloud).all()
        assert np.unique(cloud, axis=0).shape == cloud.shape
    coordinate_summary = {
        key: summarize(clouds[key], value, normals[codes == v], affine, ct, sg == L5, geometry[0])
        for (key, value), v in zip(groups.items(), [2, 1])
    }
    assert len(coordinate_summary["annotation_core"]["edge_connected_triangle_counts"]) == 1
    np.savez_compressed(OUTPUT / "annotation.npz", **clouds)
    write_surface(geometry[0], triangles[codes > 0], codes[codes > 0])
    metadata = {
        "anatomy_id": "s0010",
        "annotation_status": "PROVISIONAL",
        "anatomical_feature": (
            "Right L5 external cortex at the turn from the lateral neck of the superior "
            "articular process onto the cranial root of the transverse process, as a "
            "provisional simulator bone reference for the right L4 medial branch."
        ),
        "feature_code": "RIGHT_L5_CRANIAL_TP_ROOT_LATERAL_SAP_NECK",
        "coordinate_system": "scanner_RAS_mm",
        "coordinate_frame_detail": (
            "Direct numerical RAS+ coordinates from the shared aligned-anatomy NIfTI "
            "sform. The inputs specify sform code 2, qform code 0 and unset unit metadata. "
            "Millimeters follow the supplied 1.5 isotropic anatomical scale. Original "
            "scanner hardware registration is unverified."
        ),
        "side": "RIGHT",
        "branch": "L4 medial branch of the dorsal ramus",
        "vertebra": "L5",
        "label": L5,
        "input_paths": {"ct": str(CT), "full_segmentation": str(LABELS)},
        "input_sha256": {"ct": sha256(CT), "full_segmentation": sha256(LABELS)},
        "nifti": {
            "shape": list(ct.shape),
            "affine": affine.tolist(),
            "axis_codes": ["R", "A", "S"],
            "voxel_spacing_mm": [1.5, 1.5, 1.5],
            "qform_code": 0,
            "sform_code": 2,
        },
        "repo_head": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "annotation_role": "annotator-b",
        "versions": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "nibabel": nib.__version__,
            "matplotlib": matplotlib.__version__,
            "vtk": vtk.vtkVersion.GetVTKVersion(),
        },
        "external_l5_surface": geometry[-1],
        "candidate_subtriangles": candidates,
        "excluded_subtriangles": candidates - sum(len(v) for v in groups.values()),
        "annotation_uncertainty_contains_core": False,
        "core_plus_uncertainty_component_sizes": polygon_components(triangles[codes > 0]),
        "sample_checks": coordinate_summary,
    }
    (OUTPUT / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(json.dumps(metadata["sample_checks"], indent=2))
    points = [(groups["annotation_uncertainty_region"], UNCERTAINTY_COLOR),
              (groups["annotation_core"], CORE_COLOR)]
    spans = ((134, 156), (75, 98), (118, 138))
    slices(ct, sg, affine, "axial", range(123, 131), spans, "axial_ct_overlay.png", points, step=3)
    slices(ct, sg, affine, "sagittal", range(139, 147), spans, "sagittal_ct_overlay.png", points, step=3)
    slices(ct, sg, affine, "coronal", range(83, 92), spans, "coronal_ct_overlay.png", points, step=3)
    colored = triangles, normals, codes
    plot_surface(geometry, "l5_surface_overlays.png", selected=colored)
    bounds = np.stack(np.meshgrid([12, 33], [78, 103], [309, 333]), axis=-1).reshape(-1, 3)
    plot_surface(geometry, "l5_surface_overlays_detail.png", selected=colored, detail_bounds=bounds)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["inspection", "detail", "export"])
    args = parser.parse_args()
    ct, seg = read_inputs()
    ct_data = np.asarray(ct.dataobj)
    seg_data = np.asarray(seg.dataobj)
    geometry = surface(seg_data == L5, ct.affine)
    if args.stage == "inspection":
        inspection(ct_data, seg_data, ct.affine, geometry)
    elif args.stage == "detail":
        detail(ct_data, seg_data, ct.affine, geometry)
    else:
        export(ct_data, seg_data, ct.affine, geometry)


if __name__ == "__main__":
    main()
