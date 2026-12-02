"""Summarize the sealed package receipts and test their loader paths."""

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np
import yaml


def audit(study, packages, humans):
    checkout = Path(__file__).resolve().parents[2]
    catalog = study / "catalog"
    split_path = catalog / "split.json"
    split_digest = hashlib.sha256(split_path.read_bytes()).hexdigest()
    if (catalog / "split.sha256").read_text().split()[0] != split_digest:
        raise ValueError("Split checksum does not match")
    split = json.loads(split_path.read_text())
    groups = ("development", "validation", "reserved_test")
    partitions = {case: group for group in groups for case in split[group]}
    if set(partitions) != set(split["cases"]) or len(partitions) != sum(len(split[group]) for group in groups):
        raise ValueError("Unexpected patient partition")
    loader_path = checkout / "source/spinal_surgery/spinal_surgery/assets/guidance_patient.py"
    spec = importlib.util.spec_from_file_location("guidance_patient", loader_path)
    loader = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(loader)

    results = {}
    for case, partition in partitions.items():
        package = packages / case
        manifest = json.loads((package / "manifest.json").read_text())
        transforms = json.loads((package / "transforms.json").read_text())
        annotation = json.loads((package / "annotation/manifest.json").read_text())
        cfg = yaml.safe_load((package / "guidance.yaml").read_text())
        files = loader.patient_files(humans, cfg["patient"])
        if manifest["case_id"] != case or cfg["patient"]["id_list"] != [case]:
            raise ValueError(f"Wrong patient identity: {case}")
        if len(files) != 1 or Path(files[0][0]) != package.resolve():
            raise ValueError(f"Wrong loader identity: {case}")
        if manifest["source_hashes"]["ct.nii.gz"] != split["cases"][case]["ct_sha256"]:
            raise ValueError(f"Wrong source CT: {case}")
        for transform in (
            "image_to_ct_ras_mm", "patient_to_world_m", "index_to_patient_m", "native_index_to_processed_index"
        ):
            matrix = np.asarray(transforms[transform], dtype=float)
            if matrix.shape != (4, 4) or not np.isfinite(matrix).all() or np.linalg.det(matrix[:3, :3]) == 0:
                raise ValueError(f"Invalid {transform}: {case}")
        roundtrip = transforms["native_ct_roundtrip_max_mm"]
        meshes = manifest["mesh_checks"]
        invalid_mesh = any(
            mesh["open_edges"] != 0 or not 0 <= mesh["max_occupancy_isovalue_error"] <= 1e-6
            for mesh in (meshes[level] for level in ("body", "L4", "L5"))
        )
        if not 0 <= roundtrip <= 1e-6 or invalid_mesh:
            raise ValueError(f"Invalid mesh or round trip: {case}")
        if annotation["status"] != "UNANNOTATED" or annotation["target_annotations"]:
            raise ValueError(f"Unexpected target annotation: {case}")
        for source in (annotation["native_ct"], *annotation["native_masks"].values()):
            if not Path(source).is_file():
                raise FileNotFoundError(source)
        capture = study / "smoke" / case / "smoke_validation.json"
        frames = None
        if capture.exists():
            receipt = json.loads(capture.read_text())
            if case not in split["pilot_development"] or receipt["case_id"] != case or not receipt["pass"]:
                raise ValueError(f"Unexpected live capture: {case}")
            frames = receipt["capture"]["eligible_frames"]
        results[case] = {
            "partition": partition,
            "package": str(package),
            "source_ct_sha256": manifest["source_hashes"]["ct.nii.gz"],
            "package_manifest_sha256": hashlib.sha256((package / "manifest.json").read_bytes()).hexdigest(),
            "loader_path_check": "PASS",
            "native_ct_roundtrip_max_mm": roundtrip,
            "mesh_checks": meshes,
            "annotation_status": annotation["status"],
            "live_valid_frames": frames,
            "conversion_seconds": manifest["conversion_seconds"],
            "conversion_peak_rss_kib": manifest["process_peak_rss_kib"],
        }

    return {
        "split_sha256": split_digest,
        "verified_static_packages": len(results),
        "live_smoke_tested_subjects": sum(r["live_valid_frames"] is not None for r in results.values()),
        "subjects": results,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("study", "packages", "humans", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    output = audit(args.study, args.packages, args.humans)
    args.output.write_text(json.dumps(output, indent=2) + "\n")
    print(f"Static verified: {output['verified_static_packages']}. "
          f"Live ultrasound: {output['live_smoke_tested_subjects']}.")


if __name__ == "__main__":
    main()
