"""Run the frozen Phase 3.2 agreement gate for the independently sealed validation cases."""

import argparse
import importlib.util
from pathlib import Path
from shutil import copyfile

import nibabel as nib
import numpy as np

from workflows.mbb_direct_sonographic.prepare import digest, read_json, verify, write_json
from workflows.mbb_direct_target_learning.annotation_gate import run, sealed_annotation
from .expansion_plan import VALIDATION
from .zero_shot_prepare import SPLIT, SPLIT_SHA

PHASE32_SHA = "64d14d4706078f8941498672ae769b02c9c7edabc5e8d3a11fed329fc9776e79"


def reader_copy(root, case, destination):
    seal = root / "SHA256SUMS"
    target = destination / "SHA256SUMS"
    destination.mkdir()
    copied = []
    for line in seal.read_text().splitlines():
        expected, name = line.split(maxsplit=1)
        original = (root / name.removeprefix("*")).resolve()
        if not original.is_relative_to(root.resolve()):
            raise ValueError("Reader seal points outside its output")
        verify(original, expected)
        if original.parent == (root / case).resolve() and original.name != "SHA256SUMS":
            copyfile(original, destination / original.name)
            copied.append(f"{expected}  {original.name}\n")
    target.write_text("".join(copied))
    return digest(seal)


def compare(phase32, packages, reader_a, reader_b, output):
    protocol = phase32 / "protocol.json"
    verify(protocol, PHASE32_SHA)
    verify(SPLIT, SPLIT_SHA)
    settings, split = read_json(protocol), read_json(SPLIT)
    if set(VALIDATION) != set(split["validation"]):
        raise ValueError("validation cases differ from the locked patient split")
    spec = importlib.util.spec_from_file_location("phase32_compare", phase32 / "comparison/compare.py")
    review = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(review)
    output.mkdir(parents=True, exist_ok=False)
    results = {}
    for case in VALIDATION:
        native_l5, mesh, expected = review.inputs(case, packages, split, settings)
        folder = output / case
        folder.mkdir()
        readers = [folder / "reader-a", folder / "reader-b"]
        source_seals = [reader_copy(root, case, dest) for root, dest in zip((reader_a, reader_b), readers, strict=True)]
        annotations = [sealed_annotation(path, settings) for path in readers]
        if source_seals[0] == source_seals[1] or annotations[0][3] == annotations[1][3]:
            raise ValueError("validation annotation seals must differ")
        for info, _, _, _ in annotations:
            if info["case_id"] != case:
                raise ValueError("annotation case differs from frozen validation subject")
            sources = info.get("source_inputs", info.get("sources", {}))
            asset_names = {"ct_sha256": ("native_ct",), "l4_mask_sha256": ("native_l4_mask", "native_mask_L4"),
                           "l5_mask_sha256": ("native_l5_mask", "native_mask_L5"),
                           "l5_mesh_sha256": ("native_l5_mesh", "native_mesh_L5")}
            for key, value in expected.items():
                declared = info.get(key) or next((sources[name]["sha256"] for name in asset_names[key]
                                                  if name in sources), None)
                if declared is not None and declared != value:
                    raise ValueError(f"validation reader used different {key}")
                if declared is None and key != "l5_mesh_sha256":
                    raise ValueError(f"validation reader has no {key} provenance")
            raw_affine = info.get("source_ct_affine", info.get("native_index_to_ct_ras_mm"))
            np.testing.assert_allclose(raw_affine, nib.load(native_l5).affine, atol=1e-5, rtol=0)
        config = folder / "resolved-settings.json"
        write_json(config, {**settings, "anatomy": case, "bone_label": settings["mask_inside_value"],
                            "label_voxel_mm": settings["source_voxel_spacing_mm"][0],
                            "label_map_sha256": expected["l5_mask_sha256"]})
        run(*readers, native_l5, config, folder)
        report = read_json(folder / "annotation_agreement.json")
        review.plot_comparison(annotations, mesh, report, folder)
        results[case] = {"status": report["status"], "metrics": report["metrics"], "reasons": report["reasons"],
                         "phase32_protocol_sha256": PHASE32_SHA,
                         "agreement_sha256": digest(folder / "annotation_agreement.json"),
                         "source_asset_checksums": expected, "reader_root_seals": source_seals,
                         "used_model_predictions": False}
    write_json(output / "validation_review.json", results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("phase32", "packages", "reader-a", "reader-b", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    compare(args.phase32, args.packages, args.reader_a, args.reader_b, args.output)
