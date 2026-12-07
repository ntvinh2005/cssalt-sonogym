"""Prepare source-guided, localized scans without changing acoustic or reference models."""

import argparse
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy.spatial import cKDTree
import yaml

from run_stage1_confirmation import file_sha256, read_json
from .stage1_landmark_v6_data import check, sealed
from .stage1_landmark_v81_data import receipt
from .stage1_landmark_v101_acquisition import verify_preparation
from .stage1_landmark_v101_reference import current_policy
from .stage1_landmark_v12_train import PROTOCOL
from .stage1_multilane_plan import TEMPLATE, setup


def nearest(a, b, home):
    if not len(a) or not len(b):
        raise ValueError("Missing native support for targeted relationship")
    distance, cols = cKDTree(b).query(a)
    centers = (a[:, [0, 2]] + b[cols][:, [0, 2]]) / 2
    displacement = (centers - home) * 1.5
    cost = distance * 1.5 + .10 * abs(displacement[:, 0]) + .03 * abs(displacement[:, 1])
    cost += np.where((np.abs(displacement) > [36, 70]).any(axis=1), 1e4, 0)
    i = int(np.argmin(cost))
    return displacement[i], float(distance[i] * 1.5)


def locate(package, seg_path, home, kind):
    image = nib.load(package / "combined_label_map.nii.gz")
    atlas = nib.load(seg_path)
    mask = np.asarray(image.dataobj, dtype=np.uint8)
    semantics = np.asarray(atlas.dataobj, dtype=np.uint8)
    native = np.argwhere(np.isin(semantics, (3, 4, 6, 7)))
    part = semantics[tuple(native.T)]
    world = nib.affines.apply_affine(atlas.affine, native)
    vox = np.rint(nib.affines.apply_affine(np.linalg.inv(image.affine), world)).astype(int)
    inside = ((vox >= 0) & (vox < np.asarray(mask.shape))).all(axis=1)
    vox, part = vox[inside], part[inside]
    owner = mask[tuple(vox.T)]
    enough = np.isin(owner, np.arange(27, 32)) & ((np.abs((vox[:, [0, 2]] - home) * 1.5) <= [44, 90]).all(1))
    vox, part, owner = vox[enough], part[enough], owner[enough]
    sap = vox[part == 6]
    if kind == "H2":
        options = [nearest(vox[(part == 6) & (owner == a)], vox[(part == 6) & (owner == a + 1)], home)
                   for a in range(27, 31) if np.any((part == 6) & (owner == a))
                   and np.any((part == 6) & (owner == a + 1))]
        return min(options, key=lambda item: item[1] + .04 * np.linalg.norm(item[0]))
    if kind == "H4":
        # A narrow strip near the posterolateral extent gives separated partial views.
        side = sap[sap[:, 0] > home[0]]
        if not len(side):
            side = sap
        return (np.median(side[:, [0, 2]], axis=0) - home) * 1.5, None
    return nearest(sap, vox[np.isin(part, (3, 7) if kind == "H3" else (4,))], home)


def prepare(data, work, sid, index):
    roles = sealed(work / "roles.json")
    check(PROTOCOL, roles["protocol_sha256"])
    authorized = roles["roles"]["D16-Core"][8:]
    if sid not in authorized or authorized.index(sid) != index:
        raise PermissionError("Only sealed fitting sources may guide targeted acquisitions")
    out = work / "target"
    original = sealed(data / "partitions.json")
    partition = {**original, "calibration": [], "held": [], "fitting": authorized, "D12": [], "D16": []}
    if not (out / "partitions.json").exists():
        receipt(out / "partitions.json", partition)
        ref = sealed(data / "privileged/reference_policy.json")
        if current_policy() != ref["policy"]:
            raise ValueError("Reference qualification code has changed")
        receipt(out / "privileged/reference_policy.json", {**ref, "partitions_sha256": file_sha256(out / "partitions.json")})
    if sealed(out / "partitions.json") != partition:
        raise ValueError("Target acquisition roles changed")
    new = out / "cases" / sid
    old = data / "cases" / sid
    if (new / "preparation.json").exists():
        verify_preparation(new, out / "partitions.json", sid)
        return
    prep = verify_preparation(old, data / "partitions.json", sid)
    for rel in (f"packages/{sid}", f"privileged/ct_inputs/{sid}_0000.nii.gz",
                f"privileged/ct_semantic/{sid}.nii.gz", f"privileged/ct_semantic/{sid}.json",
                f"privileged/ct_semantic/{sid}.sha256"):
        dst = new / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        if not dst.is_symlink():
            dst.symlink_to(old / rel)
    native = out / "native" / sid
    native.parent.mkdir(parents=True, exist_ok=True)
    if not native.is_symlink():
        native.symlink_to(data / "native" / sid)
    package = new / "packages" / sid
    seg = new / "privileged/ct_semantic" / f"{sid}.nii.gz"
    check(seg, sealed(seg.with_suffix("").with_suffix(".json"))["subregion_sha256"])
    legacy = sealed(old / "prepared/boundary_audit.json")[sid]
    home = legacy["home_xz_index"]
    kind = ("H1","H2","H3","H4","H5","H2","H1","H4")[index]
    target, distance = locate(package, seg, home, kind)
    offset = (np.rint(np.clip(target, [-34, -64], [34, 64]) / 1.5) * 1.5).tolist()
    cfg = sealed(old / "raster.json")
    cfg.update(capture_cases=authorized, development_cases=authorized, first_seed=2026121200,
               lateral_extent_mm=15 if kind != "H4" else 12, longitudinal_extent_mm=30 if kind == "H5" else 24,
               lane_spacing_mm=3 if index % 2 == 0 else 6, sampling_step_mm=3 if index % 2 == 0 else 2,
               raster_center_mm=offset, raster_reverse=index % 2 == 1,
               raster_angle_delta_rad=float(np.deg2rad(7.5 if index % 2 == 0 else -7.5)))
    raster = new / "raster.json"
    receipt(raster, cfg)
    prepared = new / "prepared"
    audit = setup(sid, new / "packages", package, cfg, prepared, yaml.safe_load(TEMPLATE.read_text()), raster)
    receipt(prepared / "boundary_audit.json", {sid: audit})
    inv = sealed(old / "anatomy_inventory.json")
    inv["anatomies"][sid].update(processed_labels=str(package / "combined_label_map.nii.gz"),
                                  planned_samples=audit["planned_samples"])
    receipt(new / "anatomy_inventory.json", inv)
    files = list(prep["files"])
    receipt(new / "preparation.json", {**prep, "partitions_sha256": file_sha256(out / "partitions.json"),
        "planned_samples": audit["planned_samples"], "static_admissible_samples": audit["static_admissible_samples"],
        "files": {rel: file_sha256(new / rel) for rel in files}})
    receipt(new / "target_plan.json", {"case": sid, "relationship": kind, "source_separation_mm": distance,
        "center_offset_mm": offset, "source_checkpoint_sha256": file_sha256(seg),
        "planned_samples": audit["planned_samples"], "static_admissible_samples": audit["static_admissible_samples"],
        "original_raster_sha256": file_sha256(old / "raster.json"), "target_raster_sha256": file_sha256(raster)})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("case")
    parser.add_argument("index", type=int)
    args = parser.parse_args()
    prepare(args.data, args.out, args.case, args.index)
