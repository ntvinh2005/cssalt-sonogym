"""Prepare native CT subregions for independent landmark proposals."""

import argparse
from pathlib import Path

import nibabel as nib
import numpy as np

from run_stage1_confirmation import file_sha256, read_json, write_json, write_seal

PROTOCOL = Path("experiments/multi_anatomy/stage1_3d_landmarks/protocol.json")


def source_paths(runtime, dataset, case):
    if case == "s0010":
        data = runtime / "assets/data/HumanModels"
        return (data / "selected_dataset/s0010/ct.nii.gz",
                data / "selected_dataset_stl/s0010/combined_label_map.nii.gz", None)
    native = dataset / "native" / case
    return native / "ct.nii.gz", native / "segmentations", dataset / "sonogym-phase31" / case / "combined_label_map.nii.gz"


def cases(cfg):
    return [case for group in ("training", "calibration", "evaluation") for case in cfg[group]]


def crop(runtime, dataset, study):
    cfg = read_json(PROTOCOL)
    destination = study / "ct_inputs"
    destination.mkdir(parents=True, exist_ok=True)
    (study / "ct_semantic").mkdir(exist_ok=True)
    definitions = study / "landmark_protocol.json"
    write_json(definitions, cfg)
    write_seal(definitions)
    source = {}
    for case in cases(cfg):
        ct_path, masks, _ = source_paths(runtime, dataset, case)
        ct = nib.load(ct_path)
        if nib.aff2axcodes(ct.affine) != ("R", "A", "S"):
            raise ValueError(f"{case}: expected native RAS axes to preserve laterality")
        if case == "s0010":
            frozen = runtime / "outputs/unity_two_stage_transfer/s0010_sap_semantic_review_v3/52078067/raw_prediction/s0010.nii.gz"
            if file_sha256(frozen) != "a78daeae9159f0df28ba6fffcb8e8d7ef6c2e87f490c9598acfcb82efad1677f":
                raise ValueError("archived s0010 semantic prediction changed")
            path = study / "ct_semantic/s0010.nii.gz"
            if not path.exists():
                path.symlink_to(frozen)
            source[case] = {"input": str(ct_path), "sha256": file_sha256(ct_path), "offset": [0,0,0], "inference": "archived"}
            continue
        bounds = []
        for level in cfg["levels"]:
            segment = nib.load(masks / f"vertebrae_{level}.nii.gz")
            if segment.shape != ct.shape or not np.allclose(segment.affine, ct.affine, atol=1e-5, rtol=0):
                raise ValueError(f"{case} {level}: CT and mask grids differ")
            indices = np.argwhere(np.asanyarray(segment.dataobj) > 0)
            bounds.append((indices.min(0), indices.max(0)+1))
        padding = np.ceil(np.array(cfg["crop_padding_ras_mm"])/nib.affines.voxel_sizes(ct.affine)).astype(int)
        low = np.maximum(0, np.min([a for a,_ in bounds], axis=0)-padding)
        high = np.minimum(ct.shape, np.max([b for _,b in bounds], axis=0)+padding)
        cropped = ct.slicer[tuple(slice(a,b) for a,b in zip(low,high))]
        path = destination / f"{case}_0000.nii.gz"
        if not path.exists():
            nib.save(cropped, path)
        source[case] = {"input": str(ct_path), "sha256": file_sha256(ct_path),
                        "cropped_sha256": file_sha256(path), "offset": low.tolist(), "inference": "native crop"}
        print(case, cropped.shape, flush=True)
    path = study / "ct_input_manifest.json"
    write_json(path, source)
    write_seal(path)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["crop"])
    p.add_argument("runtime", type=Path)
    p.add_argument("dataset", type=Path)
    p.add_argument("study", type=Path)
    a = p.parse_args()
    crop(a.runtime, a.dataset, a.study)
