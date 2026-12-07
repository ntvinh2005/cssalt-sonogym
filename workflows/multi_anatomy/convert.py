"""Build a resampled patient package using the existing SonoGym guidance contract."""

from hashlib import sha256
import json
from pathlib import Path
import resource
import time

import nibabel as nib
from nibabel.processing import resample_from_to
import numpy as np
import pyvista as pv
from scipy import ndimage as ndi
from scipy.spatial.transform import Rotation
import torch
import yaml

from .catalog import LEVELS, body_plane, canonical_grid, level_path
from .source import file_hash, write_json

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "config/guidance_baseline.yaml"
MAPPING = Path(__file__).with_name("labels_v201.json")
ACOUSTIC = ROOT / "source/spinal_surgery/spinal_surgery/lab/sensors/cfgs/label_conversion.yaml"
RES_MM = 1.5
BODY_ID = 120


def grid_spec(image, spacing=RES_MM):
    resolution = np.asarray(image.header.get_zooms()[:3])
    affine = image.affine.copy()
    affine[:3, :3] = np.eye(3)*spacing
    shape = tuple(np.ceil((np.array(image.shape)-1)*resolution/spacing).astype(int)+1)
    return shape, affine


def resample(image, spec, order, outside, dtype):
    data = np.asarray(image.dataobj, dtype=dtype)
    if image.shape == spec[0] and np.allclose(image.affine, spec[1], rtol=0, atol=1e-5):
        return data
    aligned = resample_from_to(nib.Nifti1Image(data, image.affine), spec, order=order, cval=outside)
    return np.asarray(aligned.dataobj, dtype=dtype)


def mesh(mask):
    grid = pv.ImageData(dimensions=np.array(mask.shape)+2, origin=(-1,-1,-1))
    grid.point_data["inside"] = np.pad(mask, 1).ravel(order="F").astype(np.uint8)
    return grid.contour([.5], method="flying_edges").triangulate().clean().compute_normals(
        cell_normals=False, point_normals=True, consistent_normals=True, auto_orient_normals=True)


def mesh_report(surface, mask, exterior_errors):
    points = surface.points
    values = ndi.map_coordinates(np.pad(mask, 1).astype(np.float32), (points+1).T, order=1)
    if not np.allclose(values, .5, atol=1e-5):
        exterior_errors.append("nonmatching_mesh_isosurface")
    if surface.n_open_edges:
        exterior_errors.append("open_mesh_edges")
    return {"vertices": int(surface.n_points), "faces": int(surface.n_faces_strict), "bounds_index": list(surface.bounds),
            "max_occupancy_isovalue_error": float(np.abs(values-.5).max()), "open_edges": int(surface.n_open_edges)}


def write_usda(collision_surface, path):
    points = collision_surface.points
    faces = collision_surface.faces.reshape(-1, 4)[:,1:]
    with path.open("w") as f:
        f.write('#usda 1.0\n( defaultPrim = "Patient"\n    metersPerUnit = 1\n    upAxis = "Z"\n)\n')
        f.write('def Xform "Patient" ( prepend apiSchemas = ["PhysicsRigidBodyAPI", "PhysicsMassAPI"] )\n{\n')
        f.write('    bool physics:kinematicEnabled = true\n    float physics:mass = 60\n')
        f.write('    def Mesh "Body" ( prepend apiSchemas = ["PhysicsCollisionAPI", "PhysicsMeshCollisionAPI"] )\n    {\n')
        f.write('        uniform token subdivisionScheme = "none"\n        uniform token physics:approximation = "none"\n')
        f.write('        color3f[] primvars:displayColor = [(0.51, 0.37, 0.36)]\n')
        f.write('        int[] faceVertexCounts = [' + ",".join(["3"]*len(faces)) + ']\n')
        f.write('        int[] faceVertexIndices = [' + ",".join(str(i) for i in faces.ravel()) + ']\n')
        f.write('        point3f[] points = [' + ",".join(f"({x:.6g},{y:.6g},{z:.6g})" for x,y,z in points) + ']\n')
        lo,hi = points.min(0),points.max(0)
        f.write(f'        float3[] extent = [({lo[0]},{lo[1]},{lo[2]}),({hi[0]},{hi[1]},{hi[2]})]\n    }}\n}}\n')


def contact_arrays(body):
    valid = body.any(axis=1)
    height = np.where(valid, np.argmax(body, axis=1), -1)
    if not valid.any():
        raise ValueError("missing body contact surface")
    # Inward normal to the posterior height surface y = h(x,z). Smooth the heights only for normals.
    nearest = ndi.distance_transform_edt(~valid, return_distances=False, return_indices=True)
    smooth = ndi.gaussian_filter(height[tuple(nearest)].astype("float32"), 2.)
    dx, dz = np.gradient(smooth)
    vectors = np.stack([-dx, np.ones_like(dx), -dz], axis=-1)
    normals = vectors/np.linalg.norm(vectors,axis=-1,keepdims=True)
    normals[~valid] = [0.,1.,0.]
    return height.astype(np.int64), normals.astype(np.float32)


def roi(mask, affine):
    p = np.argwhere(mask)
    return nib.affines.apply_affine(affine,p.mean(0))


def configure(package, source, affine, bones, height, placement_skin):
    cfg = yaml.safe_load(BASE.read_text())
    case_id = source["case_id"]
    low_centers = np.stack([np.argwhere(bones[l]).mean(0) for l in ("L5", "L4")])
    lx, _, lz = map(int, np.rint(low_centers.mean(0)))
    x, z = lx-8, lz
    ha = int(height[x,z])
    if ha < 0:
        raise ValueError("missing posterior skin at placement anchor")
    rot = Rotation.from_euler("yxz", cfg["patient"]["euler_yxz"], degrees=True).as_matrix()
    offset = np.asarray(placement_skin)-rot @ (np.array([x,ha,z])*RES_MM/1000)
    cfg["patient"].update(id_list=[case_id], label_res=RES_MM/1000, pos=offset.tolist(),
                          asset_packages={case_id: str(package.resolve())})
    rectangle = [[x-11, z-19, 0.], [x+9, z+19, 3.15]]
    corners = height[rectangle[0][0]:rectangle[1][0]+1, rectangle[0][1]:rectangle[1][1]+1]
    if corners.shape != (21,39) or (corners < 0).any():
        raise ValueError("configured workspace exceeds posterior body coverage")
    cfg["sim"].update(patient_xz_range=rectangle, patient_xz_init_range=[[x,z,1.57],[x,z,1.57]],
                      episode_length=240)
    cfg["motion_planning"].update(use_vertebra_goal=False, patient_xz_goal=[x,z,1.57])
    # Smoke locations use source anatomy only for infrastructure validation.
    waypoints = []
    for phase, angle in (("transverse", 0.), ("oblique", .78), ("longitudinal", 1.57)):
        for dx, dz in ((-3,-12),(3,-5),(-3,5),(3,12)):
            waypoints.append({"view": phase, "command_index": [x+dx,z+dz,angle]})
    patient_to_world = np.eye(4)
    patient_to_world[:3,:3], patient_to_world[:3,3] = rot, offset
    voxel_to_patient = np.diag([RES_MM/1000]*3+[1.])
    world_from_voxel = patient_to_world @ voxel_to_patient
    robot_initial = np.eye(4)
    robot_initial[:3,3] = cfg["robot"]["pos"]
    return cfg, {"image_to_ct_ras_mm": affine.tolist(), "index_to_patient_m": voxel_to_patient.tolist(),
                 "patient_to_world_m": patient_to_world.tolist(),
                 "index_to_robot_base_m_at_configured_reset": (np.linalg.inv(robot_initial) @ world_from_voxel).tolist(),
                 "posterior_skin_anchor_index": [x, ha, z], "posterior_skin_anchor_world_m": list(placement_skin),
                 "workspace_index": rectangle, "smoke_waypoints": waypoints,
                 "posture": "Supine CT in rigid simulator placement. No simulated physiological posture deformation."}


def case_hashes(source):
    paths = [source/"ct.nii.gz", *sorted((source/"segmentations").glob("*.nii.gz")), source/"provenance.json"]
    return {str(p.relative_to(source)): file_hash(p) for p in paths}


def verify_package(directory, manifest=None):
    manifest = manifest or json.loads((directory/"manifest.json").read_text())
    for name, checksum in manifest["outputs"].items():
        if file_hash(directory/name) != checksum:
            raise ValueError(f"asset seal mismatch: {name}")
    return manifest


def convert(source, output, placement_skin=(0.02,-.255,.935), *, progress=None):
    def report(stage):
        if progress is not None:
            progress(stage)
    source, output = source.resolve(), output.resolve()
    provenance = json.loads((source/"provenance.json").read_text())
    if provenance["version"] != "2.0.1":
        raise ValueError("this version of the acoustic conversion is pinned to v2.0.1")
    inputs = case_hashes(source)
    if inputs["ct.nii.gz"] != provenance["ct_sha256"]:
        raise ValueError("native CT differs from the locked partition")
    config = {"resolution_mm": RES_MM, "skin_world_anchor_m": list(placement_skin),
              "class_mapping_sha256": file_hash(MAPPING), "acoustic_mapping_sha256": file_hash(ACOUSTIC),
              "base_guidance_sha256": file_hash(BASE)}
    if (output/"manifest.json").is_file():
        existing = verify_package(output)
        if existing["source_hashes"] != inputs or existing["conversion"] != config:
            raise ValueError("conversion differs from the verified patient package")
        return existing
    pending = output.with_name(output.name + ".pending")
    if pending.exists():
        # Interrupted intermediates are kept for examination and never used as a verified package.
        pending.rename(output.with_name(output.name + f".interrupted-{time.time_ns()}"))
    pending.mkdir(parents=True)
    started = time.monotonic()
    report("native CT loading")
    native_ct = nib.load(source/"ct.nii.gz")
    ct = canonical_grid(native_ct)
    spec = grid_spec(ct)
    hu = resample(ct, spec, 1, -1024., np.float32)
    if not np.isfinite(hu).all():
        raise ValueError("non-finite CT intensity")
    report("posterior body extraction")
    occupancy = np.stack([body_plane(hu[:,:,z]) for z in range(hu.shape[2])], axis=2)
    if not occupancy.any():
        raise ValueError("missing body boundary")
    labels = np.where(occupancy, BODY_ID, 0).astype(np.uint8)
    acoustic = yaml.safe_load(ACOUSTIC.read_text())
    mapping = json.loads(MAPPING.read_text())["classes"]
    overlap, missing, bones = {}, [], {}
    present = {p.name.removesuffix(".nii.gz") for p in (source/"segmentations").glob("*.nii.gz")}
    report("acoustic mask composition")
    labels_with_priority = sorted(mapping.items(), key=lambda kv: (acoustic[int(kv[0])] == 13, int(kv[0])))
    for index, (number, name) in enumerate(labels_with_priority, 1):
        if index % 20 == 0:
            report(f"acoustic mask {index}/{len(labels_with_priority)}")
        key = int(number)
        path = source/"segmentations"/f"{name}.nii.gz"
        if not path.exists():
            missing.append(name)
            continue
        image = canonical_grid(nib.load(path))
        if image.shape != ct.shape or not np.allclose(image.affine,ct.affine,atol=.02,rtol=0):
            raise ValueError(f"source mask differs from CT lattice: {name}")
        selected = resample(image, spec, 0, 0, np.uint8) > 0
        overlap[name] = {"previous_tissue_voxels": int(np.count_nonzero(selected & (labels!=0) & (labels!=BODY_ID))),
                         "outside_inferred_body_voxels": int(np.count_nonzero(selected & ~occupancy))}
        inside = selected & occupancy
        labels[inside] = key
        if name in {f"vertebrae_{l}" for l in LEVELS} and inside.any():
            bones[name.rsplit("_",1)[1]] = inside
    failures = []
    for level, index in (("L4",28),("L5",27)):
        if level not in bones:
            raise ValueError(f"required bone absent: {level}")
        if np.count_nonzero(labels[bones[level]] != index)/np.count_nonzero(bones[level]) > .01:
            raise ValueError(f"{level} mask overlap exceeded 1 percent")
    report("processed image and contact output")
    affine = spec[1]
    nib.save(nib.Nifti1Image(np.rint(hu).clip(-32768,32767).astype(np.int16), affine), pending/"ct.nii.gz")
    nib.save(nib.Nifti1Image(labels, affine), pending/"combined_label_map.nii.gz")
    height, normals = contact_arrays(occupancy)
    torch.save(torch.from_numpy(height), pending/"body_lowest_y_array.pt")
    torch.save(torch.from_numpy(normals), pending/"body_surface_normal_array.pt")
    report("body collision mesh")
    body_mesh = mesh(occupancy)
    meshes = {"body":mesh_report(body_mesh, occupancy, failures)}
    body_mesh.save(pending/"body.stl")
    # The collision USD and body STL use the same full surface, and are in processed voxel units.
    write_usda(body_mesh,pending/"body.usda")
    for level in ("L4","L5"):
        surface = mesh(bones[level])
        meshes[level] = mesh_report(surface,bones[level],failures)
        surface.save(pending/f"vertebrae_{level}.stl")
    report("guidance and transformed anatomy checks")
    cfg, transforms = configure(output, provenance, affine, bones, height, placement_skin)
    (pending/"guidance.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    native_to_processed = np.linalg.solve(affine, native_ct.affine)
    probes = np.array([[0,0,0],list(np.array(native_ct.shape)-1),[2.7,13.4,5.6]])
    projected = nib.affines.apply_affine(native_to_processed,probes)
    back = nib.affines.apply_affine(np.linalg.inv(native_to_processed),projected)
    roundtrip = float(np.max(np.linalg.norm(nib.affines.apply_affine(native_ct.affine,back-probes)-native_ct.affine[:3,3],axis=1)))
    if roundtrip > 1e-6 or failures:
        raise ValueError(f"asset geometry checks failed: {failures}; round trip {roundtrip}")
    transforms.update(native_index_to_ct_ras_mm=native_ct.affine.tolist(),
                      native_index_to_processed_index=native_to_processed.tolist(),
                      native_ct_roundtrip_max_mm=roundtrip)
    write_json(pending/"transforms.json",transforms)
    annotation = pending/"annotation"
    annotation.mkdir()
    for level in ("L4","L5"):
        original = canonical_grid(nib.load(source/level_path(level)))
        native_mesh = mesh(np.asanyarray(original.dataobj)>0)
        native_mesh.points = nib.affines.apply_affine(original.affine,native_mesh.points)
        native_mesh.save(annotation/f"native_vertebrae_{level}_RAS_mm.stl")
    write_json(annotation/"manifest.json",{"case_id":provenance["case_id"],"status":"UNANNOTATED",
                "native_ct":str(source/"ct.nii.gz"),"native_masks":{l:str(source/level_path(l)) for l in ("L4","L5")},
                "surface_coordinates":"CT RAS millimetres",
                "target_annotations":[],"source":provenance})
    manifest = {"case_id":provenance["case_id"],"source":provenance,"source_hashes":inputs,"conversion":config,
                "processed_shape":list(labels.shape),"bone_centers_ras_mm":{l:roi(bones[l],affine).tolist() for l in bones},
                "label_priority":"body fallback, then mapped soft tissue, then bone. Ascending class number within each tier. Overlap is audited.",
                "body_inference":"Axial HU > -350, two-voxel closing, largest component and fill holes. Outside the inferred body has label 0.",
                "acoustic_fallback":"Existing simulator label 120 (acoustic class 12). This is inferred generic tissue.",
                "acoustic_uses_unchanged_renderer":True,"overlap":overlap,"missing_mapped_masks":missing,
                "unmapped_mask_names":sorted(present-set(mapping.values())), "mesh_checks":meshes,
                "conversion_seconds":time.monotonic()-started,"process_peak_rss_kib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}
    manifest["outputs"] = {str(p.relative_to(pending)):file_hash(p) for p in sorted(pending.rglob("*")) if p.is_file()}
    write_json(pending/"manifest.json",manifest)
    verify_package(pending,manifest)
    if output.exists():
        raise ValueError("refusing to overwrite an existing unsealed output")
    pending.rename(output)
    return manifest
