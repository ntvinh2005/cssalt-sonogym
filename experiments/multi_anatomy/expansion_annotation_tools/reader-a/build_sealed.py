"""Build one independent native-CT reader's provisional annotations."""
import csv
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
import json
import os

from inspect_ct import CASES, ROOT, OUTPUT, read_data, montage, meshes
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
import nibabel as nib
import numpy as np
from scipy.ndimage import label, map_coordinates
from scipy.spatial import cKDTree
from scipy.spatial.distance import pdist
import trimesh

SPLIT = Path(os.environ["SONOGYM_PHASE31_SPLIT"])
SPLIT_SHA = "a6086c4b148066846b3426547ed96ea1e15be615a24be09072fd453b66a6f59f"
PROTOCOL = Path(os.environ["SONOGYM_PHASE32_PROTOCOL"])
PROTOCOL_SHA = "64d14d4706078f8941498672ae769b02c9c7edabc5e8d3a11fed329fc9776e79"

def digest(path):
    checksum = sha256()
    with Path(path).open("rb") as src:
        for chunk in iter(lambda: src.read(1024 * 1024), b""):
            checksum.update(chunk)
    return checksum.hexdigest()


def surface_points(section, affine, mesh):
    ys = list(map(int, section))
    arc_parameter = np.linspace(0, 1, 13)
    traced_lines = []
    for points in section.values():
        points = np.asarray(points, dtype=float)
        arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
        traced_lines.append([np.interp(arc_parameter, arc / arc[-1], c) for c in points.T])
    heights = np.linspace(min(ys), max(ys), 2 * (max(ys) - min(ys)) + 1)
    layers = []
    for y_value in heights:
        layer = np.stack(
            [[np.interp(y_value, ys, column) for column in line.T] for line in np.asarray(traced_lines).transpose(1, 0, 2)],
            axis=1,
        )
        layers.extend(zip(layer[:, 0], np.full(len(arc_parameter), y_value), layer[:, 1]))
    by_voxel = np.asarray(layers)
    traced_ras = nib.affines.apply_affine(affine, by_voxel)

    # Candidate triangles are all faces in the reviewer-delineated local region.
    triangles = mesh.triangles
    lo = traced_ras.min(axis=0) - 3.0
    hi = traced_ras.max(axis=0) + 3.0
    local = ((triangles.max(axis=1) >= lo) & (triangles.min(axis=1) <= hi)).all(axis=1)
    surface = trimesh.Trimesh(mesh.vertices, mesh.faces[local], process=False)
    distances = []
    projected = []
    for point in traced_ras:
        surface_sites = trimesh.triangles.closest_point(surface.triangles, np.broadcast_to(point, (len(surface.faces), 3)))
        norms = np.linalg.norm(surface_sites - point, axis=1)
        idx = np.argmin(norms)
        distances.append(norms[idx])
        projected.append(surface_sites[idx])
    distances = np.asarray(distances)
    projected = np.asarray(projected)
    if not np.all(np.isfinite(distances)) or not np.all(distances <= 1.5):
        raise ValueError(f"Trace projects >1.5 mm from the local external L5 mesh, max {distances.max():.3f} mm")
    return np.unique(np.round(projected, decimals=6), axis=0), distances, traced_ras


def draw_surface(case, path, bones, core, uncertainty):
    figure, subplots = plt.subplots(2, 3, figsize=(13, 7), layout="constrained")
    l4, l5 = bones
    bounds_center = core.mean(axis=0)
    palette = [(0.83, 0.78, 0.70), (0.33, 0.49, 0.59)]
    views = [
        ("Posterior", (0, 2), 1, -1),
        ("Superior", (0, 1), 2, 1),
        ("Right lateral", (1, 2), 0, 1),
    ]
    dims = ("R", "A", "S")
    for col, (title, planed, depth, sign) in enumerate(views):
        pts = np.concatenate((l4.triangles, l5.triangles), axis=0)
        depth_order = np.argsort(pts.mean(axis=1)[:, depth] * sign)
        normals = np.concatenate((l4.face_normals, l5.face_normals), axis=0)
        classes = np.r_[np.zeros(len(l4.faces), dtype=int), np.ones(len(l5.faces), dtype=int)]
        shadow = 0.60 + 0.4 * np.maximum(sign * normals[:, depth], 0.0)
        colors = np.asarray(palette)[classes] * shadow[:, None]
        for row, axis in enumerate(subplots[:, col]):
            pc = PolyCollection(pts[depth_order][:, :, planed], closed=True, facecolors=colors[depth_order], edgecolors="none", alpha=.75)
            axis.add_collection(pc)
            axis.autoscale_view()
            for sites, color, size, label in ((uncertainty, "#76ec7f", 6, "Uncertainty"), (core, "#ffca36", 9, "Core")):
                axis.scatter(sites[:, planed[0]], sites[:, planed[1]], color=color, s=size, label=label, zorder=3)
            if row == 1:
                for idx, dim in enumerate(planed):
                    bounds = (bounds_center[dim] - 13, bounds_center[dim] + 13)
                    (axis.set_xlim if idx == 0 else axis.set_ylim)(*bounds)
            axis.set_aspect("equal")
            axis.set_xlabel(f"{dims[planed[0]]} (mm)")
            axis.set_ylabel(f"{dims[planed[1]]} (mm)")
            axis.set_title(title if row == 0 else f"{title} crop")
    subplots[0, 0].legend(loc="upper left", fontsize=7)
    figure.suptitle(f"{case} native surfaces  |  L5 blue, L4 tan  |  annotation marks projected above surfaces")
    figure.savefig(path, dpi=195)
    plt.close(figure)




def seal(directory, files):
    with (directory / "SHA256SUMS").open("x") as dst:
        for path in sorted(files):
            dst.write(f"{digest(path)}  {path.relative_to(directory)}\n")


def build(case, trace, config):
    ct, masks, bounds, manifest_path = read_data(case)
    workspace = json.loads(manifest_path.read_text())
    asset_path = manifest_path.parent.parent / "manifest.json"
    asset = json.loads(asset_path.read_text())
    folder = OUTPUT / case
    paths = {
        "native_ct": Path(workspace["native_ct"]),
        "native_l4_mask": Path(workspace["native_masks"]["L4"]),
        "native_l5_mask": Path(workspace["native_masks"]["L5"]),
        "native_l5_mesh": manifest_path.parent / "native_vertebrae_L5_RAS_mm.stl",
        "native_l4_mesh": manifest_path.parent / "native_vertebrae_L4_RAS_mm.stl",
    }
    checksums = {name: digest(path) for name, path in paths.items()}
    for name, relative in (
        ("native_ct", "ct.nii.gz"),
        ("native_l4_mask", "segmentations/vertebrae_L4.nii.gz"),
        ("native_l5_mask", "segmentations/vertebrae_L5.nii.gz"),
    ):
        if checksums[name] != asset["source_hashes"][relative]:
            raise ValueError(f"{case} native source changed: {name}")
    for level in ("L4", "L5"):
        if checksums[f"native_{level.lower()}_mesh"] != asset["outputs"][f"annotation/native_vertebrae_{level}_RAS_mm.stl"]:
            raise ValueError(f"{case} native mesh changed: {level}")
    if checksums["native_ct"] != config["cases"][case]["ct_sha256"]:
        raise ValueError(f"{case} native CT differs from the frozen split")
    assert np.allclose(ct.get_qform(),ct.get_sform(),atol=1e-5,rtol=0)
    l4, l5 = (trimesh.load_mesh(paths[key]) for key in ("native_l4_mesh", "native_l5_mesh"))
    rules = json.loads(PROTOCOL.read_text())
    core, core_delta, raw_core = surface_points(trace["core"], ct.affine, l5)
    broad, broad_delta, raw_broad = surface_points(trace["plausible"], ct.affine, l5)
    envelope = np.unique(np.vstack([core,broad]),axis=0)
    uncertainty = len(envelope) - len(core)
    assert uncertainty > 0
    diameter = float(pdist(core).max())
    unc_extent = float(cKDTree(core).query(envelope)[0].max())
    assert diameter <= rules["annotation"]["max_core_diameter_mm"]
    assert unc_extent <= rules["annotation"]["max_uncertainty_from_core_mm"]
    inverse = np.linalg.inv(ct.affine)
    core_ijk, uncertainty_ijk = (nib.affines.apply_affine(inverse, a) for a in (core,envelope))
    l5_bounds = bounds[1]
    l5_connected, _ = label(masks[1][l5_bounds])
    sizes = np.bincount(l5_connected.ravel())[1:]
    main_label = sizes.argmax() + 1
    start = np.array([s.start for s in l5_bounds])
    support = map_coordinates((l5_connected == main_label).astype(np.float32), (core_ijk-start).T, order=1, prefilter=False)
    l4_overlap = map_coordinates(masks[0].astype(np.float32), core_ijk.T, order=1, prefilter=False)
    assert np.min(support) > .05 and np.max(l4_overlap) < .5
    assert np.min(core_ijk[:,0]) > np.mean(np.argwhere(l5_connected == main_label)[:,0]) + start[0]
    l4_min = float(trimesh.proximity.closest_point_naive(l4,core)[1].min())
    l5_max = float(trimesh.proximity.closest_point_naive(l5,core)[1].max())
    assert l5_max < 1.e-4 and l4_min > l5_max
    membership_residual = float(np.max(np.linalg.norm(nib.affines.apply_affine(ct.affine, core_ijk)-core,axis=1)))
    metadata = {
        "case_id": case,
        "partition": "validation",
        "reader": "A, independent AI annotation",
        "feature_code": rules["feature_code"],
        "coordinate_system": rules["coordinate_system"],
        "annotation_status": "PROVISIONAL",
        "clinical_expert_validation": "NOT_ESTABLISHED",
        "source_protocol_sha256": PROTOCOL_SHA,
        "patient_split_sha256": SPLIT_SHA,
        "native_index_to_ct_ras_mm": ct.affine.tolist(),
        "native_ct_shape": list(ct.shape),
        "native_ct_voxel_mm": list(map(float,ct.header.get_zooms()[:3])),
        "native_ct_affine_roundtrip_max_error_mm": membership_residual,
        "sources": {name: {"path":str(paths[name]), "sha256":h} for name,h in checksums.items()},
        "annotation_manifest": {"path":str(manifest_path), "sha256":digest(manifest_path)},
        "asset_manifest": {"path":str(asset_path), "sha256":digest(asset_path)},
        "native_ct_core_coronal_j": list(map(int,trace["core"])),
        "native_ct_uncertainty_coronal_j": list(map(int,trace["plausible"])),
        "core_points": len(core),
        "uncertainty_points_including_core": len(envelope),
        "core_centroid_native_ijk": core_ijk.mean(axis=0).tolist(),
        "core_centroid_ras_mm": core.mean(axis=0).tolist(),
        "max_uncertainty_distance_to_core_mm": unc_extent,
        "core_diameter_mm": diameter,
        "max_trace_to_mesh_mm": float(max(core_delta.max(), broad_delta.max())),
        "max_core_to_native_L5_mesh_mm": l5_max,
        "min_core_to_native_L4_mesh_mm": l4_min,
        "native_L5_component_sizes_voxels": sorted(map(int,sizes),reverse=True),
        "blinding": "Native CT, L4/L5 masks and surfaces only; no model, prior validation annotation, or other reader outputs inspected.",
    }
    (folder / "metadata.json").write_text(json.dumps(metadata,indent=2)+"\n")
    (folder / "rationale.md").write_text(
        f"# {case} independent native CT read\n\n" + trace["note"] +
        "\n\nThe source CT sampling is 1.5 mm. The hand-delineated arcs mark a moment of cortical curvature "
        "across contiguous native coronal sections. The accompanying raw and annotated axial and sagittal sections "
        "check continuity and laterality. The uncertainty envelope contains the core and nearby plausible arcs. "
        "The annotations describe a provisional bony simulator research reference. Clinical sign-off remains unestablished.\n")
    np.savez_compressed(folder / "annotation.npz", annotation_core=core,
                        annotation_uncertainty_region=envelope, native_ct_to_ras=ct.affine,
                        core_manual_samples_ras_mm=raw_core, uncertainty_manual_samples_ras_mm=raw_broad)
    with (folder/"surface_samples.csv").open("w", newline="") as dst:
        table = csv.writer(dst)
        table.writerow(["annotation","R_mm","A_mm","S_mm","native_i","native_j","native_k"])
        for role,ras,ijk in (("core",core,core_ijk),("envelope_including_core",envelope,uncertainty_ijk)):
            table.writerows([role,*x,*v] for x,v in zip(ras,ijk,strict=True))
    draw_surface(case,folder/"target_on_native_L4_L5_mesh.png",(l4,l5),core,envelope)
    image = np.asarray(ct.dataobj)
    center = trace["center"]
    for axis,name in enumerate(("sagittal","coronal","axial")):
        horizontal, vertical = (d for d in range(3) if d != axis)
        x,y = center[horizontal],center[vertical]
        montage(case,image,masks,range(center[axis]-2,center[axis]+3),(axis,horizontal,vertical,x-8,x+8,y-8,y+8),
                folder/f"target_{name}.png",True,[(uncertainty_ijk,"#FFD15A"),(core_ijk,"#F758B8")])
    annotated_files = [
        path for path in folder.iterdir()
        if path.suffix in (".npz",".png",".csv",".json",".md")
    ]
    seal(folder,annotated_files)
    return metadata


if __name__ == "__main__":
    if digest(SPLIT) != SPLIT_SHA or digest(PROTOCOL) != PROTOCOL_SHA:
        raise ValueError("Frozen split or annotation protocol changed")
    config=json.loads(SPLIT.read_text())
    if set(CASES) != set(config["validation"]):
        raise ValueError("Unexpected validation cohort")
    traces=json.loads((OUTPUT / "native_traces.json").read_text())
    result={case:build(case,traces[case],config) for case in CASES}
    receipt={
        "reader":"A",
        "annotation_review_scope":"Validation only",
        "created_utc":datetime.now(timezone.utc).isoformat(),
        "clinical_anatomical_validation":"NOT_ESTABLISHED",
        "cases":result,
    }
    (OUTPUT/"reader_a_receipt.json").write_text(json.dumps(receipt,indent=2)+"\n")
    bases = [OUTPUT/"native_traces.json", OUTPUT/"build_sealed.py", OUTPUT/"inspect_ct.py", OUTPUT/"reader_a_receipt.json"]
    seal(OUTPUT, bases + [path for case in CASES for path in (OUTPUT/case).iterdir() if path.is_file()])
    for case,result in result.items():
        print(case, result["core_points"], result["uncertainty_points_including_core"],result["core_diameter_mm"],
              result["max_trace_to_mesh_mm"],flush=True)
