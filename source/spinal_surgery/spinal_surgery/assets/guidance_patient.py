"""Resolve legacy and manifest-driven patient filenames for ultrasound guidance."""

from pathlib import Path


def patient_files(human_root, patient):
    root = Path(human_root)
    ids = patient["id_list"]
    packages = patient.get("asset_packages", {})
    if set(packages) - set(ids):
        raise ValueError("patient package key does not match a configured patient")
    target = patient["target_anatomy"]
    results = []
    for case in ids:
        if case not in packages:
            stl = root / "selected_dataset_stl" / case
            results.append((stl, root / "selected_dataset" / case / "ct.nii.gz",
                            stl / "combined_label_map.nii.gz",
                            root / "selected_dataset_body_from_urdf" / case / "combined_wrapwrap/combined_wrapwrap.usd",
                            stl / (target+".stl"), stl / ("standard_right_traj_"+target[-2:]+".stl")))
            continue
        package = Path(packages[case])
        if not package.is_absolute() or not (package / "manifest.json").is_file():
            raise ValueError(f"expected a converted package directory for {case}")
        paths = (package, package / "ct.nii.gz", package / "combined_label_map.nii.gz",
                 package / "body.usda", package / (target+".stl"), None)
        required = (*paths[1:-1], package / "body_lowest_y_array.pt", package / "body_surface_normal_array.pt")
        if not all(p.is_file() for p in required):
            raise FileNotFoundError(f"incomplete guidance patient package for {case}")
        results.append(paths)
    return [tuple(str(p) if p is not None else None for p in row) for row in results]
