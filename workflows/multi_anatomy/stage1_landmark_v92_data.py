"""Extract qualified measured non-target subregions from sealed simulator evidence."""

import argparse
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy.spatial import cKDTree

from run_stage1_confirmation import file_sha256, read_json
from .stage1_landmark_v5_data import BONE_CODES, owner_labels, ray_indices, sample_semantic
from .stage1_landmark_v5_evaluate import clusters
from .stage1_landmark_v6_data import LUMBAR, V5CFG, check, fusion_membership, sealed
from .stage1_landmark_v7_study import reference
from .stage1_landmark_v81_data import emit, receipt
from .stage1_landmark_v82 import raw_agreement
from .stage1_landmark_v9_data import CALIBRATION, FIT, RETROSPECTIVE, VALIDATION
from .stage1_multilane_clouds import read_cloud
from .stage1_multilane_evaluate import exterior_faces

SUBTYPES = {1: "Body", 2: "Pedicle", 3: "Lamina", 7: "IAP"}
NATIVE = {**SUBTYPES, 4: "SP", 5: "TP", 6: "SAP"}
CLASSES = ("TP", "SAP", "SP", "Sacrum", "Other")
MINIMUM_FRAMES = 2
POLICY = {
    "native": NATIVE,
    "max_same_ray_depth_rows": V5CFG["max_same_ray_depth_rows"],
    "max_same_ray_distance_mm": V5CFG["max_same_ray_distance_mm"],
    "max_surface_distance_mm": V5CFG["max_surface_distance_mm"],
    "boundary_radius_mm": V5CFG["boundary_radius_mm"],
    "voxel_mm": V5CFG["voxel_mm"],
    "minimum_qualifying_raw_frames": MINIMUM_FRAMES,
    "boundary": "exclude different native subtype nearby even within the Other class",
    "raw_conflict": "veto different qualified native subtypes and different owner evidence",
    "source_label_zero": "never admits Other",
}


def source_paths(release, sid):
    repository = release.parent.parent
    row = sealed(release / "dataset.json")["sessions"][sid]
    public = Path(row["public_acquisition"])
    acquisition = row.get("acquisition_receipt")
    if acquisition is None and row["role"] == "evaluation":
        ancestry_path = repository / "stage1-3d-landmark-detection-20261204" / "model_a_dependencies.json"
        ancestry = sealed(ancestry_path)["sessions"][sid]
        actor_receipt = Path(row["actor"]) / "actor.json"
        if (Path(ancestry["inference_public"]) != public or ancestry["anatomy"] != row["anatomy"]):
            raise ValueError(f"{sid}: retrospective acquisition differs from sealed actor ancestry")
        check(actor_receipt, ancestry["actor_sha256"])
        acquisition = read_json(actor_receipt)
    if acquisition is None:
        raise ValueError(f"{sid}: missing acquisition provenance")
    for name, key in (("frames.jsonl", "public_frames_sha256"), ("ultrasound.npz", "public_ultrasound_sha256")):
        check(public / name, acquisition[key])

    if row["role"] in ("training", "calibration", "evaluation"):
        v5 = repository / "stage1-model-b-v5-20261204"
        v6 = repository / "stage1-model-b-v6-20261204"
        inv = sealed(v5 / "inventory.json")
        v6_receipt = sealed(v6 / "dataset.json")["sessions"][sid]
        assets = inv["anatomies"][row["anatomy"]]["assets"]
        unique = {Path(k).name: Path(k) for k in assets}
        ct = unique["ct.nii.gz"]
        sim = unique["combined_label_map.nii.gz"]
        seg = unique[f"{row['anatomy']}.nii.gz"]
        for name in (ct, sim, seg):
            check(name, assets[str(name)])
        scaled = repository / "stage1-scaled-bone-surface-20261204"
        echo = scaled / "matched" / "clouds" / sid / "evaluator"
        check(echo / "R2_raw.npz", v6_receipt["r2_sha256"])
        metrics = echo / "metrics.json"
        metrics_digest = assets.get(str(metrics))
        if metrics_digest is None:
            # The original and recovery sessions share one V5 anatomy entry.
            metrics_digest = sealed(scaled / "data" / "dataset.json")["cases"][sid]["evaluator_metrics_sha256"]
        check(metrics, metrics_digest)
        old = v5 / "labels" / f"{sid}.npz"
        check(old, inv["sessions"][sid]["labels_sha256"])
    elif row["role"] in ("new_training", "historical_validation"):
        root = repository / "stage1-model-b-v8-1-20261206" / "dataset"
        inv = sealed(root / "anatomy_inventory.json")["anatomies"][sid]
        exported = sealed(root / "privileged" / "references" / f"{sid}.json")
        ct, sim = Path(inv["crop"]["native_ct"]), Path(inv["processed_labels"])
        seg = root / "privileged" / "ct_semantic" / f"{sid}.nii.gz"
        echo = root / "privileged" / "echo" / sid
        check(ct, inv["crop"]["native_ct_sha256"])
        check(sim, inv["processed_labels_sha256"])
        check(seg, exported["subregion_sha256"])
        if "echo_r2_sha256" in exported:
            check(echo / "R2_raw.npz", exported["echo_r2_sha256"])
        old = None
    else:
        raise ValueError(f"Unsupported role: {sid}")
    return row, ct, sim, seg, public, echo, old


def qualify_other(common, native, verified, conflict, boundary, matching_frames):
    """Keep unqualified and disputed measurements outside the training mask."""
    eligible = ((common < 0) & np.isin(native, tuple(SUBTYPES)) & verified & ~conflict & ~boundary
                & (matching_frames >= MINIMUM_FRAMES))
    expanded = np.where(eligible, 4, common).astype(np.int8)
    tier = np.where(common == 4, 1, np.where(eligible, 2, 0)).astype(np.uint8)
    subtype = np.where(tier == 1, 3, np.where(tier == 2, native, 0)).astype(np.uint8)
    return expanded, subtype, tier


def make_reference(release, out, sid, *, sources=None):
    if sources is None:
        sources = source_paths(release, sid)
    row, ct_path, sim_path, seg_path, public, echo, old = sources
    ref_key = "expanded_reference" if "expanded_reference" in row else "historical_reference"
    ref_path = Path(row[ref_key])
    check(ref_path, row[ref_key + "_sha256"])
    with np.load(ref_path, allow_pickle=False) as file:
        archived = dict(file)

    actor = Path(row["actor"])
    check(actor / "A_fused.npz", row["cloud_sha256"])
    check(actor / "A_raw.npz", sealed(actor / "actor.json")["files"]["A_raw.npz"])
    raw, fused = (read_cloud(actor / f"A_{kind}.npz") for kind in ("raw", "fused"))
    xyz = fused["xyz_mm"]
    n = len(xyz)
    index = np.arange(n, dtype=np.int64)
    np.testing.assert_array_equal(archived["measured_index"], index)
    mapping = fusion_membership(raw, fused, V5CFG["voxel_mm"])
    np.testing.assert_array_equal(mapping, archived["raw_to_fused"])

    r2_path = echo / "R2_raw.npz"
    r2 = read_cloud(r2_path)
    metadata = read_json(echo / "metrics.json")
    sim, seg = map(nib.load, (sim_path, seg_path))
    volume = np.asarray(sim.dataobj, dtype=np.uint8)
    subtype_volume = np.asarray(seg.dataobj, dtype=np.uint8)
    unexpected = np.setdiff1d(np.unique(subtype_volume), [0, *NATIVE])
    if len(unexpected):
        raise ValueError(f"{sid}: unexpected native subregion codes {unexpected}")
    # Match original closed vocabulary, with finer boundary checking for Other subtypes.
    native_config = {**V5CFG, "lumbar_subregion_to_class": {str(k): k for k in NATIVE}}
    _, exterior, boundary, voxel = owner_labels(r2, sim, volume, seg, metadata, public.parent, native_config)
    native = sample_semantic(voxel, sim.affine, subtype_volume, np.linalg.inv(seg.affine))
    raw_ix, fused_ix = [ray_indices(c, r2, V5CFG["max_same_ray_depth_rows"], V5CFG["max_same_ray_distance_mm"])
                        for c in (raw, fused)]
    np.testing.assert_array_equal(fused_ix, archived["r2_index"])
    p, q = raw_ix.clip(0), fused_ix.clip(0)
    if old:
        with np.load(old, allow_pickle=False) as file:
            np.testing.assert_array_equal(raw_ix, file["raw_r2_index"])
            np.testing.assert_array_equal(fused_ix, file["fused_r2_index"])
            raw_distance = file["raw_surface_distance_mm"]
            source_conflict = file["fused_quality"] == 4
    else:
        faces, _, _ = exterior_faces(volume, np.isin(volume, BONE_CODES))
        rotation = np.asarray(metadata["native_to_base_rotation"])
        offset = np.asarray(metadata["native_to_base_translation_mm"])
        raw_distance = cKDTree(faces @ rotation.T + offset).query(raw["xyz_mm"])[0]
        source_conflict = archived["quality"] == 4

    owner = archived["owner_level"]
    raw_valid = (raw_ix >= 0) & exterior[p] & (raw_distance <= V5CFG["max_surface_distance_mm"])
    raw_same_owner = r2["level"][p] == owner[mapping]
    raw_different_owner = np.bincount(mapping[raw_valid & ~raw_same_owner], minlength=n) > 0
    raw_known = raw_valid & raw_same_owner & (native[p] > 0)
    conflicting_subtype, representative_mismatch, _, _ = raw_agreement(
        mapping, n, raw_known, native[p], native[q], raw["frame"], raw["lane"])
    _, _, frames, lanes = raw_agreement(
        mapping, n, raw_known & ~boundary[p], native[p], native[q], raw["frame"], raw["lane"])
    verified = ((fused_ix >= 0) & exterior[q] & np.isin(owner, LUMBAR) & (owner == r2["level"][q])
                & (archived["surface_distance_mm"] <= V5CFG["max_surface_distance_mm"]))
    conflict = (archived["conflict"] | archived["near_other_owner"] | source_conflict | raw_different_owner
                | conflicting_subtype | representative_mismatch)
    common = reference(archived)[1].astype(np.int8)
    target, subtype, tier = qualify_other(common, native[q], verified, conflict, boundary[q], frames)
    output = out / "references" / f"{sid}.npz"
    path_hash = emit(output, xyz_mm=xyz, vertex_index=index, common_target=common, expanded_target=target,
                     native_subtype=subtype, other_tier=tier, owner_level=owner,
                     source_native=np.where(fused_ix >= 0, native[q], 0), qualified_frames=frames,
                     qualified_lanes=lanes, source_voxel=voxel[q], r2_index=fused_ix,
                     source_boundary=boundary[q], source_verified=verified, source_conflict=conflict)
    available = verified & np.isin(native[q], tuple(SUBTYPES))
    counts = {}
    for code, name in SUBTYPES.items():
        accepted = np.flatnonzero(subtype == code)
        graph_regions = sum(len(clusters(xyz, accepted[owner[accepted] == k], 4., 1))
                            for k in np.unique(owner[accepted]))
        selected = available & (native[q] == code)
        counts[name] = {
            "source_candidates": int(selected.sum()),
            "reviewed_historical_points": int(np.sum((subtype == code) & (tier == 1))),
            "source_provisional_points": int(np.sum((subtype == code) & (tier == 2))),
            "connected_regions_4mm_same_owner": graph_regions,
            "boundary_excluded_candidates": int(np.sum(selected & boundary[q] & (common < 0))),
            "conflicting_candidates": int(np.sum(selected & conflict & (common < 0))),
            "low_support_candidates": int(np.sum(selected & ~boundary[q] & ~conflict & (frames < MINIMUM_FRAMES) & (common < 0))),
            "retained_historical_target_candidates": int(np.sum(selected & (common >= 0) & (common < 4))),
        }
    result = {
        "role": row["role"], "anatomy": row["anatomy"], "path": str(output), "sha256": path_hash,
        "cloud_sha256": row["cloud_sha256"], "historical_reference_sha256": row[ref_key + "_sha256"],
        "vertices": n, "native_subtype_counts": counts, "common_by_class": np.bincount(common + 1, minlength=6),
        "expanded_by_class": np.bincount(target + 1, minlength=6),
        "source_sha256": {str(p): file_sha256(p) for p in (ct_path, sim_path, seg_path, r2_path, echo / "metrics.json")},
    }
    print(sid, result["expanded_by_class"].tolist(), {k: v["source_provisional_points"] for k, v in counts.items()}, flush=True)
    return result


def build(release, out, phase, freeze=None):
    data = sealed(release / "dataset.json")
    source_hash = file_sha256(release / "dataset.json")
    if phase == "development":
        subjects = FIT + CALIBRATION
    else:
        if freeze is None:
            raise ValueError("Held labels require a frozen V9.2 model and rejection policy")
        selection = sealed(freeze)
        if source_hash != selection["dataset_sha256"]:
            raise ValueError("Held configuration must use the identical dataset")
        if (selection.get("selected") != "S2-UNKNOWN" or not selection.get("semantic_checkpoint_sha256")
                or not {"probability", "margin"} <= set(selection.get("rejection", {}))):
            raise ValueError("Held labels require the selected V9.2 checkpoint and confidence policy")
        development = out / "development_reference_manifest.json"
        check(development, selection["development_reference_manifest_sha256"])
        dev = sealed(development)
        quality = out / "quality" / "other_quality.json"
        check(quality, selection["quality_sha256"])
        review = sealed(quality)
        if (not review["admission_gate_passed"]
                or review["source_reference_manifest_sha256"] != selection["development_reference_manifest_sha256"]):
            raise ValueError("Held labels require the frozen source-review receipt")
        if dev["policy"] != POLICY | {"native": {str(k): v for k, v in NATIVE.items()}}:
            raise ValueError("Other reference generation changed after development")
        subjects = VALIDATION + RETROSPECTIVE
    if not set(subjects) <= set(data["sessions"]):
        raise ValueError("V8.2 release is missing V9.2 sessions")
    sessions = {sid: make_reference(release, out, sid) for sid in subjects}
    receipt(out / f"{phase}_reference_manifest.json", {
        "dataset_sha256": source_hash, "policy": POLICY, "phase": phase,
        "index_and_coordinate_preserved": True, "reference_only": True, "sessions": sessions,
        "class_order_after_ignore": ["IGNORE", *CLASSES],
        "selection_sha256": file_sha256(freeze) if freeze is not None else None,
    })


def support_summary(out, phase):
    """Count measured regions without modifying the sealed reference labels."""
    path = out / f"{phase}_reference_manifest.json"
    manifest = sealed(path)
    cohorts = {"fitting": FIT, "calibration": CALIBRATION} if phase == "development" else {
        "historical_validation": VALIDATION, "retrospective": RETROSPECTIVE,
    }
    summary = {}
    for name, sessions in cohorts.items():
        by_class = {label: {"points": 0, "regions": 0, "anatomies": []} for label in CLASSES}
        for sid in sessions:
            row = manifest["sessions"][sid]
            array = Path(row["path"])
            check(array, row["sha256"])
            with np.load(array, allow_pickle=False) as file:
                semantic, owner, xyz = (file[k] for k in ("expanded_target", "owner_level", "xyz_mm"))
            for code, label in enumerate(CLASSES):
                idx = np.flatnonzero(semantic == code)
                if not len(idx):
                    continue
                stats = by_class[label]
                stats["points"] += len(idx)
                stats["regions"] += sum(len(clusters(xyz, idx[owner[idx] == k], 4., 1))
                                        for k in np.unique(owner[idx]))
                stats["anatomies"].append(row["anatomy"])
        for values in by_class.values():
            values["anatomies"] = sorted(set(values["anatomies"]))
            values["anatomy_count"] = len(values["anatomies"])
        summary[name] = by_class
    receipt(out / f"{phase}_support_summary.json", {
        "reference_manifest_sha256": file_sha256(path),
        "regions": "4 mm connected components within qualified class and first-visible vertebral owner",
        "cohorts": summary,
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("release", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--phase", required=True, choices=("development", "held"))
    parser.add_argument("--freeze", type=Path)
    parser.add_argument("--summarize-only", action="store_true")
    args = parser.parse_args()
    if not args.summarize_only:
        build(args.release, args.out, args.phase, args.freeze)
    support_summary(args.out, args.phase)
