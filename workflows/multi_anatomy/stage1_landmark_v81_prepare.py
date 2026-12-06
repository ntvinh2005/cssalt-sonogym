"""Prepare only authorized anatomy packages and fixed posterior rasters."""

import argparse
from pathlib import Path
from time import perf_counter

import nibabel as nib
import numpy as np
import torch
import yaml

from run_stage1_confirmation import file_sha256, read_json, write_json, write_seal
from .convert import configure
from .stage1_landmark_ct import PROTOCOL as CT_PROTOCOL
from .stage1_multilane_plan import TEMPLATE, setup

PROTOCOL = Path("experiments/multi_anatomy/stage1_model_b_v8_1/protocol.json")
RASTER = Path("experiments/multi_anatomy/stage1_scaled_surface/raster.json")
SPLIT = Path("experiments/multi_anatomy/phase31_v201_split.json")
EXTERNAL = Path("experiments/unity_two_stage_transfer/mbb_final_registration_v1.json")


def roles(cfg, reserved):
    groups = {**cfg["historical"], **{k: cfg[k] for k in
              ("new_training", "historical_validation", "prospective_calibration", "independent_evaluation")}}
    result = {}
    for role, anatomies in groups.items():
        for case in anatomies:
            if case in result or case in reserved:
                raise ValueError(f"Invalid or duplicate anatomy partition: {case}")
            result[case] = role
    return result


def upstream_package(assets, case, dst):
    src = assets / "selected_dataset_stl" / case
    ct = assets / "selected_dataset" / case / "ct.nii.gz"
    dst.mkdir(parents=True)
    for name in ("combined_label_map.nii.gz", "body_lowest_y_array.pt", "body_surface_normal_array.pt"):
        (dst / name).symlink_to((src / name).resolve(strict=True))
    image = nib.as_closest_canonical(nib.load(ct))
    mask = nib.load(dst / "combined_label_map.nii.gz")
    height = torch.load(dst / "body_lowest_y_array.pt", map_location="cpu", weights_only=True).numpy()
    grid = np.asarray(mask.dataobj, dtype=np.uint8)
    if nib.aff2axcodes(mask.affine) != ("R", "A", "S") or not np.allclose(nib.affines.voxel_sizes(mask.affine), 1.5, atol=.01):
        raise ValueError(f"{case}: incompatible simulator label geometry")
    if image.shape != mask.shape or not np.allclose(image.affine, mask.affine, atol=1e-5):
        raise ValueError(f"{case}: bundled CT and label grid differ")
    (dst / "ct.nii.gz").symlink_to(ct.resolve(strict=True))
    bones = {f"L{32-k}": grid == k for k in range(27, 32)}
    guidance, transform = configure(dst, {"case_id": case}, mask.affine, bones, height, (.02, -.255, .935))
    guidance["patient"].pop("asset_packages")
    (dst / "guidance.yaml").write_text(yaml.safe_dump(guidance))
    transform["native_index_to_processed_index"] = np.linalg.solve(mask.affine, image.affine).tolist()
    write_json(dst / "transforms.json", transform)
    write_json(dst / "manifest.json", {"case_id": case, "source_ct_sha256": file_sha256(ct),
               "outputs": {p.name: file_sha256(p) for p in sorted(dst.iterdir())}})
    return ct, dst


def crop_case(ct, mask, dst):
    image = nib.as_closest_canonical(nib.load(ct))
    owners = nib.load(mask)
    ijk = np.argwhere(np.isin(np.asarray(owners.dataobj, dtype=np.uint8), range(27, 32)))
    if not len(ijk):
        raise ValueError("No lumbar voxels in processed mask")
    native = nib.affines.apply_affine(np.linalg.solve(image.affine, owners.affine), ijk)
    spacing = nib.affines.voxel_sizes(image.affine)
    pad = np.ceil(np.asarray(read_json(CT_PROTOCOL)["crop_padding_ras_mm"])/spacing).astype(int)
    low = np.maximum(0, np.floor(native.min(0)).astype(int)-pad)
    high = np.minimum(image.shape, np.ceil(native.max(0)).astype(int)+pad+1)
    cropped = image.slicer[tuple(slice(a,b) for a,b in zip(low,high))]
    nib.save(cropped, dst)
    return {"native_ct": str(ct), "native_ct_sha256": file_sha256(ct), "crop_sha256": file_sha256(dst),
            "crop_offset": low.tolist(), "crop_shape": list(cropped.shape), "crop_affine": cropped.affine.tolist()}


def prepare(root, runtime, data, historical):
    cfg = read_json(PROTOCOL)
    reserved = sorted(set(read_json(SPLIT)["reserved_test"] + read_json(EXTERNAL)["external_reserve_candidates"]))
    members = roles(cfg, reserved)
    assets = runtime / "assets/data/HumanModels"
    installed = {p.name for root in (assets/"selected_dataset",data/"native") for p in root.iterdir() if p.is_dir()}
    if installed - set(members) - set(reserved):
        raise ValueError("Unclassified anatomy IDs in installed inventory")
    old = read_json(historical/"model_a_dependencies.json")
    sections = {case: {"anatomy": case, "role": role, "installed": case in installed,
                       "prior_sessions": sorted(k for k,v in old["sessions"].items() if v["anatomy"]==case)}
                for case,role in members.items()}
    reference = root/"privileged"
    reference.mkdir(parents=True,exist_ok=True)
    (reference/"ct_inputs").mkdir(exist_ok=True)
    prepared = root/"prepared"
    prepared.mkdir()
    raster = {**read_json(RASTER), "capture_cases":cfg["new_training"]+cfg["historical_validation"],
              "development_cases":cfg["new_training"]+cfg["historical_validation"], "first_seed":cfg["seed"]}
    raster_file = root/"raster.json"
    write_json(raster_file,raster)
    audit = {}
    template = yaml.safe_load(TEMPLATE.read_text())
    for case in raster["capture_cases"]:
        start = perf_counter()
        if case in cfg["new_training"]:
            ct, package = upstream_package(assets,case,root/"packages"/case)
        else:
            ct = data/"native"/case/"ct.nii.gz"
            package = data/"sonogym-phase31"/case
            (root/"packages"/case).symlink_to(package.resolve(strict=True))
        label = package/"combined_label_map.nii.gz"
        crop = crop_case(ct,label,reference/"ct_inputs"/f"{case}_0000.nii.gz")
        audit[case] = setup(case,root/"packages",assets/"selected_dataset_stl/s0010",raster,
                            prepared,template,raster_file)
        sections[case].update(crop=crop, processed_labels=str(label), processed_labels_sha256=file_sha256(label),
                              planned_samples=audit[case]["planned_samples"], preparation_seconds=perf_counter()-start)
        print(case, audit[case]["static_admissible_samples"], sections[case]["preparation_seconds"], flush=True)
    for path, payload in ((prepared/"boundary_audit.json",audit),(root/"anatomy_inventory.json",
        {"anatomies":sections,"reserved_ids_metadata_only":reserved,"unavailable_release":"v3.0.0 metadata only",
         "aliases":"Cross-release patient linkage unavailable. Exact CT/hash and L5 shape checks required before inclusion."}),
        (root/"partitions.json",{**cfg,"D6":cfg["historical"]["training"]})):
        write_json(path,payload)
        write_seal(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "runtime", "data", "historical"):
        parser.add_argument(name,type=Path)
    args = parser.parse_args()
    prepare(args.root,args.runtime,args.data,args.historical)
