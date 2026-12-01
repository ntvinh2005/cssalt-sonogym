import argparse
import hashlib
import json
import platform
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
import nibabel as nib
import numpy as np
import scipy
from scipy.ndimage import binary_fill_holes, generate_binary_structure, label, map_coordinates
import vtk
from vtk.util.numpy_support import numpy_to_vtk, vtk_to_numpy


CORE_COLOR = np.array([0.96, 0.34, 0.15])
UNCERTAINTY_COLOR = np.array([0.25, 0.84, 0.95])
AXES = {
    "Axial": (0, 1, 2, "L", "R", "P", "A"),
    "Coronal": (0, 2, 1, "L", "R", "I", "S"),
    "Sagittal": (1, 2, 0, "P", "A", "I", "S"),
}
VIEWS = (
    ("Posterior", [0, -1, 0], [0, 0, 1], "L", "R", "I", "S"),
    ("Superior", [0, 0, 1], [0, 1, 0], "L", "R", "P", "A"),
    ("Right lateral", [1, 0, 0], [0, 0, 1], "P", "A", "I", "S"),
    ("Right posterosuperior oblique", [1, -1, 1], [0, 0, 1], "posteromedial", "anterolateral", "I", "S"),
)
CORE_STROKES = (
    (87.3798828125, ((20.13, 320.8), (20.88, 320.05), (21.63, 319.3), (21.63, 317.8), (22.38, 317.05), (23.88, 317.05))),
    (88.8798828125, ((20.13, 321.55), (20.13, 320.8), (20.88, 320.05), (21.63, 319.3), (22.38, 318.55), (24.63, 318.55))),
    (90.3798828125, ((20.13, 321.55), (20.13, 320.8), (20.88, 320.05), (22.38, 320.05), (23.13, 319.3), (23.88, 318.55))),
    (91.8798828125, ((19.38, 321.55), (20.13, 320.8), (20.88, 320.05), (22.38, 320.05), (23.88, 320.05))),
)
POSTERIOR_STROKES = (
    (82.8798828125, ((21.63, 322.3), (21.63, 320.8), (20.88, 319.3))),
    (84.3798828125, ((21.63, 322.3), (21.63, 320.8), (21.63, 319.3), (21.63, 317.8))),
    (85.8798828125, ((20.13, 322.3), (20.13, 320.8), (20.88, 320.05), (21.63, 319.3), (21.63, 317.8))),
)


def read_images(ct_path, bone_path):
    ct_image = nib.load(ct_path)
    bone_image = nib.load(bone_path)
    if ct_image.shape != bone_image.shape or not np.array_equal(ct_image.affine, bone_image.affine):
        raise ValueError("The verified common grid has changed.")
    affine = ct_image.affine
    if not np.array_equal(affine[:3, :3], np.diag([1.5, 1.5, 1.5])):
        raise ValueError("Expected an axis-aligned 1.5 mm RAS+ grid.")

    ct = ct_image.get_fdata(dtype=np.float32)
    labels = np.asanyarray(bone_image.dataobj)
    bone = labels == 27
    locations = np.argwhere(bone)
    lower = locations.min(axis=0) - 2
    upper = locations.max(axis=0) + 3
    crop = tuple(slice(start, end) for start, end in zip(lower, upper))
    cropped_bone = bone[crop]
    connectivity = generate_binary_structure(3, 1)
    components, _ = label(cropped_bone, structure=connectivity)
    counts = np.bincount(components.ravel())
    largest = 1 + np.argmax(counts[1:])
    solid = binary_fill_holes(components == largest, structure=connectivity)
    return ct_image, bone_image, ct, bone, solid, lower, counts[1:], int(solid.sum() - counts[largest])


def surface(solid, lower, affine):
    vtk.vtkMultiThreader.SetGlobalMaximumNumberOfThreads(1)
    image = vtk.vtkImageData()
    image.SetDimensions(*solid.shape)
    image.SetOrigin(*nib.affines.apply_affine(affine, lower))
    image.SetSpacing(*affine.diagonal()[:3])
    image.GetPointData().SetScalars(numpy_to_vtk(solid.ravel(order="F").astype(np.uint8), deep=True))
    contour = vtk.vtkFlyingEdges3D()
    contour.SetInputData(image)
    contour.SetValue(0, 0.5)
    contour.ComputeNormalsOff()
    contour.ComputeGradientsOff()
    contour.Update()
    output = contour.GetOutput()
    vertices = vtk_to_numpy(output.GetPoints().GetData()).astype(np.float64)
    faces = vtk_to_numpy(output.GetPolys().GetConnectivityArray()).reshape(-1, 3).copy()
    edges = np.sort(np.concatenate((faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]])), axis=1)
    _, counts = np.unique(edges, return_counts=True, axis=0)
    if not np.all(counts == 2):
        raise ValueError("Expected two triangles at every edge of the external surface.")
    return vertices, faces


def distance_to_strokes(points, strokes):
    distance = np.full(len(points), np.inf)
    for y, pairs in strokes:
        polyline = np.array([(x, y, z) for x, z in pairs])
        for head, tail in zip(polyline[:-1], polyline[1:]):
            direction = tail - head
            fraction = np.clip(((points - head) @ direction) / (direction @ direction), 0, 1)
            closest = head + fraction[:, None] * direction
            distance = np.minimum(distance, np.linalg.norm(points - closest, axis=1))
    return distance


def connected_to_face(faces, eligible, seed):
    edge_to_faces = {}
    for face in np.flatnonzero(eligible):
        a, b, c = faces[face]
        for pair in ((a, b), (b, c), (c, a)):
            edge_to_faces.setdefault(tuple(sorted(pair)), []).append(face)
    keep = np.zeros(len(faces), dtype=bool)
    pending = [seed]
    keep[seed] = True
    while pending:
        face = pending.pop()
        a, b, c = faces[face]
        for pair in ((a, b), (b, c), (c, a)):
            for neighbor in edge_to_faces[tuple(sorted(pair))]:
                if not keep[neighbor]:
                    pending.append(neighbor)
                    keep[neighbor] = True
    return keep


def annotate(vertices, faces, bone, ct, affine):
    triangles = vertices[faces]
    centers = triangles.mean(axis=1)
    normals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    normal_lengths = np.linalg.norm(normals, axis=1)
    if np.any(normal_lengths == 0):
        raise ValueError("Unexpected degenerate surface triangles.")
    normals /= normal_lengths[:, None]
    affine_inverse = np.linalg.inv(affine)
    offsets = np.stack((centers + 0.7 * normals, centers - 0.7 * normals))
    values = map_coordinates(
        bone.astype(np.float32), nib.affines.apply_affine(affine_inverse, offsets).reshape(-1, 3).T, order=1,
    ).reshape(2, -1)
    outward = values[0] < values[1]
    if not outward.all():
        raise ValueError("Surface triangle normals should face away from the L5 interior.")

    faces_lateral_or_cranial = (normals[:, 0] + normals[:, 2]) / np.sqrt(2) >= 0.25
    central_distance = distance_to_strokes(centers, CORE_STROKES)
    posterior_distance = distance_to_strokes(centers, POSTERIOR_STROKES)
    candidate_core = faces_lateral_or_cranial & (central_distance <= 1.05)
    seed = int(np.argmin(np.where(candidate_core, central_distance, np.inf)))
    if not candidate_core[seed]:
        raise ValueError("Manual CT traces did not intersect the expected external surface.")
    core = connected_to_face(faces, candidate_core, seed)
    candidate_uncertainty = faces_lateral_or_cranial & (
        (central_distance <= 2.55) | (posterior_distance <= 1.65)
    )
    uncertainty = connected_to_face(faces, candidate_uncertainty, seed)
    if not np.all(uncertainty[core]):
        raise ValueError("The uncertainty region must contain the core.")
    codes = np.select([core, uncertainty], [2, 1], default=0)
    ct_values = map_coordinates(
        ct, nib.affines.apply_affine(affine_inverse, offsets[:, core]).reshape(-1, 3).T, order=1,
    ).reshape(2, -1)
    return codes, normal_lengths / 2, candidate_core, candidate_uncertainty, ct_values


def sample_triangles(triangles):
    divisions = 4
    weights = np.array([(a, b, divisions - a - b) for a in range(divisions + 1)
                        for b in range(divisions + 1 - a)]) / divisions
    points = np.einsum("aw,twk->tak", weights, triangles).reshape(-1, 3)
    return np.unique(points, axis=0)


def address(ax, x, y, settings):
    ax.text(0.015, 0.5, settings[3], transform=ax.transAxes, va="center", color="white",
            bbox=dict(facecolor="black", alpha=0.6, edgecolor="none", pad=2))
    ax.text(0.985, 0.5, settings[4], transform=ax.transAxes, va="center", ha="right", color="white",
            bbox=dict(facecolor="black", alpha=0.6, edgecolor="none", pad=2))
    ax.text(0.5, 0.015, settings[5], transform=ax.transAxes, va="bottom", ha="center", color="white",
            bbox=dict(facecolor="black", alpha=0.6, edgecolor="none", pad=2))
    ax.text(0.5, 0.985, settings[6], transform=ax.transAxes, va="top", ha="center", color="white",
            bbox=dict(facecolor="black", alpha=0.6, edgecolor="none", pad=2))
    ax.set(xlabel=x, ylabel=y, aspect="equal")


def intersect_section(triangles, axis, coordinate):
    distance = triangles[:, :, axis] - coordinate
    distance[np.abs(distance) < 1e-4] = 0
    crosses = (distance.min(axis=1) <= 0) & (distance.max(axis=1) >= 0)
    lines = []
    for triangle, relative in zip(triangles[crosses], distance[crosses]):
        points = list(triangle[relative == 0])
        for start, end in ((0, 1), (1, 2), (2, 0)):
            if relative[start] * relative[end] < 0:
                fraction = relative[start] / (relative[start] - relative[end])
                points.append(triangle[start] + fraction * (triangle[end] - triangle[start]))
        if len(points) == 2:
            lines.append(points)
        if len(points) == 3:
            lines.extend(((points[0], points[1]), (points[1], points[2]), (points[2], points[0])))
    return np.asarray(lines).reshape(-1, 2, 3)


def ct_slice(ax, ct, bone, affine, settings, fixed, ranges, surface_regions=()):
    horizontal, vertical, through = settings[:3]
    voxel = int(np.rint((fixed - affine[through, 3]) / affine[through, through]))
    fixed_coordinate = voxel * affine[through, through] + affine[through, 3]
    selection = [slice(None)] * 3
    selection[through] = voxel
    img = ct[tuple(selection)].T
    section = bone[tuple(selection)].T
    x = np.arange(img.shape[1]) * affine[horizontal, horizontal] + affine[horizontal, 3]
    y = np.arange(img.shape[0]) * affine[vertical, vertical] + affine[vertical, 3]
    ax.imshow(img, cmap="gray", vmin=-250, vmax=950, origin="lower", interpolation="nearest",
              extent=(x[0] - .75, x[-1] + .75, y[0] - .75, y[-1] + .75))
    if section.any():
        ax.contour(x, y, section, levels=[0.5], colors=["#f5d174"], linewidths=0.65, alpha=0.9)
    for triangles, color in surface_regions:
        lines = intersect_section(triangles, through, fixed_coordinate)
        ax.add_collection(LineCollection(lines[:, :, [horizontal, vertical]], colors=[color], linewidths=2.2))
    names = ("R+", "A+", "S+")
    ax.set(xlim=ranges[horizontal], ylim=ranges[vertical],
           title=f"{names[through]} {fixed_coordinate:.2f} mm · voxel {voxel}")
    address(ax, f"{names[horizontal]} (mm)", f"{names[vertical]} (mm)", settings)


def save_slices(path, ct, bone, affine, ranges, levels, surface_regions=()):
    fig, panels = plt.subplots(3, len(levels[0]), figsize=(len(levels[0]) * 3.2, 9.7), layout="constrained")
    for (name, settings), row, coordinates in zip(AXES.items(), panels, levels):
        for axis, fixed in zip(row, coordinates):
            ct_slice(axis, ct, bone, affine, settings, fixed, ranges, surface_regions)
        row[0].set_ylabel(name + "\n" + row[0].get_ylabel())
    title = "s0010 · CT source voxels · L5 outline in gold"
    if surface_regions:
        title += " · Surface intersections in orange (core) and cyan (extra uncertainty)"
    fig.suptitle(title)
    fig.savefig(path, dpi=170)
    plt.close(fig)


def render(vertices, triangles, view, face_codes=None, size=620):
    direction = np.array(view[1], dtype=float)
    direction /= np.linalg.norm(direction)
    right = np.cross(view[2], direction)
    right /= np.linalg.norm(right)
    up = np.array(view[2], dtype=float)
    up -= direction * np.dot(up, direction)
    up /= np.linalg.norm(up)
    projected = vertices @ np.column_stack((right, up, direction))
    span = np.ptp(projected[:, :2], axis=0)
    scale = (size - 55) / span.max()
    center = (projected[:, :2].max(axis=0) + projected[:, :2].min(axis=0)) / 2
    projected[:, :2] = (projected[:, :2] - center) * scale + (size - 1) / 2

    depth = np.full((size, size), -np.inf)
    rgb = np.full((size, size, 3), [0.10, 0.14, 0.18], dtype=float)
    for index, triangle in enumerate(triangles):
        p, q, r = projected[triangle]
        edge1, edge2 = q - p, r - p
        denominator = edge1[0] * edge2[1] - edge1[1] * edge2[0]
        if abs(denominator) < 1e-8:
            continue
        ix_start, iy_start = np.ceil(np.min([p, q, r], axis=0)[:2]).astype(int)
        ix_end, iy_end = np.floor(np.max([p, q, r], axis=0)[:2]).astype(int)
        xx, yy = np.meshgrid(np.arange(ix_start, ix_end + 1), np.arange(iy_start, iy_end + 1))
        first = ((xx - p[0]) * edge2[1] - (yy - p[1]) * edge2[0]) / denominator
        second = (edge1[0] * (yy - p[1]) - edge1[1] * (xx - p[0])) / denominator
        zz = p[2] + first * edge1[2] + second * edge2[2]
        keep = (
            (first >= -1e-7) & (second >= -1e-7) & (first + second <= 1 + 1e-7)
            & (zz > depth[yy, xx])
        )
        if not keep.any():
            continue
        px, py = xx[keep], yy[keep]
        depth[py, px] = zz[keep]
        world = vertices[triangle]
        normal = np.cross(world[1] - world[0], world[2] - world[0])
        normal /= np.linalg.norm(normal)
        if np.dot(normal, direction) < 0:
            normal *= -1
        light = 0.65 * direction + 0.43 * up - 0.47 * right
        shade = 0.49 + 0.49 * np.clip(np.dot(normal, light), 0, 1)
        base = np.array([0.93, 0.89, 0.80])
        if face_codes is not None:
            if face_codes[index] == 1:
                base = UNCERTAINTY_COLOR
            if face_codes[index] == 2:
                base = CORE_COLOR
        rgb[py, px] = shade * base
    return rgb, projected, scale


def save_views(path, vertices, triangles, face_codes):
    figure, panels = plt.subplots(2, 2, figsize=(12, 11.3), layout="constrained")
    for axis, view in zip(panels.flat, VIEWS):
        rgb, _, scale = render(vertices, triangles, view, face_codes)
        axis.imshow(rgb, origin="lower")
        axis.set_title(view[0])
        axis.set_axis_off()
        for label_string, x, y, ha, va in (
            (view[3], 0.03, .50, "left", "center"),
            (view[4], 0.97, .50, "right", "center"),
            (view[5], .5, 0.03, "center", "bottom"),
            (view[6], .5, 0.97, "center", "top"),
        ):
            axis.text(x, y, label_string, transform=axis.transAxes, ha=ha, va=va, color="white", fontsize=8)
        axis.plot([33, 33 + 10 * scale], [35, 35], color="white", lw=2)
        axis.text(33, 44, "10 mm", color="white", fontsize=8)
    figure.suptitle("s0010 · complete L5 surface · right transverse-process root / superior articular process neck")
    panels.flat[0].legend(handles=[
        Line2D([0], [0], color=CORE_COLOR, lw=4, label="Core"),
        Line2D([0], [0], color=UNCERTAINTY_COLOR, lw=4, label="Extra uncertainty"),
    ], loc="upper right", frameon=True, fontsize=8)
    figure.savefig(path, dpi=170)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ct", type=Path, required=True)
    parser.add_argument("--label-map", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    ct_img, bone_img, ct, bone, solid, lower, counts, filled = read_images(args.ct, args.label_map)
    aff = ct_img.affine
    vertices, faces = surface(solid, lower, aff)
    codes, areas, core_eligible, uncertainty_eligible, ct_values = annotate(vertices, faces, bone, ct, aff)
    triangles = vertices[faces]
    core = sample_triangles(triangles[codes == 2])
    uncertainty = sample_triangles(triangles[codes > 0])
    hashes = {}
    for source in (args.ct, args.label_map):
        hashes[str(source)] = hashlib.sha256(source.read_bytes()).hexdigest()
    metadata = {
        "anatomical_feature": "Cranial surface of the right L5 transverse-process root turning onto the low lateral neck of the right L5 superior articular process.",
        "feature_code": "RIGHT_L5_CRANIAL_TP_ROOT_LATERAL_SAP_NECK",
        "annotation_status": "PROVISIONAL",
        "coordinate_system": "scanner_RAS_mm",
        "coordinate_provenance": "Dataset NIfTI sform, code 2 (aligned anatomical RAS+). Native scanner/DICOM transform unavailable.",
        "uncertainty_region_includes_core": True,
        "subject": "s0010",
        "label_value": 27,
        "source_hashes_sha256": hashes,
        "image_shape": list(ct_img.shape),
        "voxel_spacing_mm": list(map(float, ct_img.header.get_zooms())),
        "affine": aff.tolist(),
        "qform_codes_ct_then_label": [int(image.header["qform_code"]) for image in (ct_img, bone_img)],
        "sform_codes_ct_then_label": [int(image.header["sform_code"]) for image in (ct_img, bone_img)],
        "nifti_spatial_unit_ct_then_label": [image.header.get_xyzt_units()[0] for image in (ct_img, bone_img)],
        "l5_voxel_count": int(bone.sum()),
        "l5_component_voxels": list(map(int, sorted(counts, reverse=True))),
        "internal_voxels_filled": filled,
        "l5_mesh_vertices": len(vertices),
        "l5_mesh_triangles": len(faces),
        "l5_mesh_edges_incident_to_two_triangles": True,
        "core_eligible_triangles": int(core_eligible.sum()),
        "core_triangles": int((codes == 2).sum()),
        "core_surface_area_mm2": float(areas[codes == 2].sum()),
        "core_points": len(core),
        "core_bounds_ras_mm": [core.min(axis=0).tolist(), core.max(axis=0).tolist()],
        "core_ct_intensity_median_inward_0_7_mm": float(np.median(ct_values[1])),
        "core_ct_intensity_median_outward_0_7_mm": float(np.median(ct_values[0])),
        "core_triangles_inward_ct_intensity_higher": int((ct_values[1] > ct_values[0]).sum()),
        "uncertainty_eligible_triangles": int(uncertainty_eligible.sum()),
        "uncertainty_triangles": int((codes > 0).sum()),
        "uncertainty_surface_area_mm2": float(areas[codes > 0].sum()),
        "uncertainty_points": len(uncertainty),
        "uncertainty_bounds_ras_mm": [uncertainty.min(axis=0).tolist(), uncertainty.max(axis=0).tolist()],
        "software": {
            "Python": platform.python_version(),
            "NumPy": np.__version__,
            "SciPy": scipy.__version__,
            "nibabel": nib.__version__,
            "Matplotlib": matplotlib.__version__,
            "VTK": vtk.vtkVersion.GetVTKVersion(),
        },
    }
    print(json.dumps(metadata, indent=2))
    args.output.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(args.output / "annotation.npz", annotation_core=core,
                        annotation_uncertainty_region=uncertainty)
    (args.output / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    save_views(args.output / "l5_complete.png", vertices, faces, codes)
    save_slices(args.output / "ct_overview.png", ct, bone, aff,
                ((-51, 45), (49, 137), (279, 349)),
                ((303, 309, 315, 321, 327),
                 (66, 72, 78, 84, 90),
                 (10, 16, 22, 28, 34)))
    save_slices(args.output / "ct_right_detail.png", ct, bone, aff,
                ((10, 36), (76, 103), (308, 335)),
                ((314.8, 316.3, 317.8, 319.3, 320.8, 322.3),
                 (84.38, 85.88, 87.38, 88.88, 90.38, 91.88),
                 (17.88, 19.38, 20.88, 22.38, 23.88, 25.38)),
                ((triangles[codes == 1], UNCERTAINTY_COLOR), (triangles[codes == 2], CORE_COLOR)))


if __name__ == "__main__":
    main()
