"""Freeze session partitions and verify the native target supervision."""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from two_stage_navigation.contracts import ultrasound_sha256
from two_stage_navigation.simple_landmark_mapping import project_image
from workflows.mbb_direct_sonographic.prepare import digest, read_json, verify, write_json

CATEGORIES = ("TARGET_OUT_OF_PLANE", "TARGET_OUT_OF_FOV", "TARGET_VISIBLE", "TARGET_PARTIALLY_VISIBLE",
              "TARGET_OCCLUDED", "VISIBILITY_UNCERTAIN")
ARRAYS = ("ultrasound", "target_heatmap", "target_visibility_mask", "target_uncertainty_mask",
          "valid_target_supervision_mask", "anatomical_labels", "target_projection_robot_base_mm")


def pose_arrays(rows):
    return (1000 * np.asarray([r["actor_base_to_ee_position_m"] for r in rows]),
            np.asarray([r["actor_base_to_ee_rotation_columns"] for r in rows]))


def pose_distances(left, right):
    pos, rot = left
    q, s = right
    translation = np.linalg.norm(pos[:, None] - q, axis=-1)
    cosine = (rot.reshape(-1, 9) @ s.reshape(-1, 9).T - 1.0) / 2.0
    return translation, np.rad2deg(np.arccos(np.clip(cosine, -1., 1.)))


def near(left, right, mm, deg):
    distance, angle = pose_distances(left, right)
    return (distance <= mm) & (angle <= deg)


def label_record(row, arrays, index, *, require_semantic=True):
    image, heat, echo, uncertainty, valid, target_world = (arrays[k][index] for k in ARRAYS if k != "anatomical_labels")
    classes = arrays["anatomical_labels"][index] if require_semantic else None
    if image.shape != (200, 150) or ultrasound_sha256(image) != row["frame_sha256"]:
        raise ValueError("image identity or calibration failed")
    if not all(x.shape == image.shape for x in (heat, echo, uncertainty, valid, target_world[..., 0])):
        raise ValueError("mask geometry differs from the image")
    positive = heat > 0
    category = CATEGORIES.index(row["visibility"])
    if (not np.isfinite(heat).all() or heat.min() < 0 or heat.max() > 1 or (positive & (~valid | ~echo)).any()
            or bool(positive.any()) != (category in (2, 3)) or bool(valid.any()) != (category <= 3)
            or (classes is not None and (classes.shape != image.shape or not set(np.unique(classes)) <= {0, 1, 2, 3, 255}))):
        raise ValueError("frozen supervision mask or labels failed")
    grid = project_image(row, image.shape, .5)
    if positive.any() and np.linalg.norm(grid[positive] - target_world[positive], axis=-1).max() > .0015:
        raise ValueError("target coordinates and public pose disagree")
    corners = grid[[0, 0, 1], [0, 1, 0]]
    if not np.allclose(np.linalg.norm(corners[1:] - corners[0], axis=1), .5, atol=1e-5):
        raise ValueError("recorded image spacing differs from 0.5 mm")
    return {"images": image, "heat": heat, "echo": echo, "uncertainty": uncertainty,
            "valid": valid, **({"semantic": classes} if classes is not None else {}), "kind": category,
            "pose": np.r_[row["actor_base_to_ee_position_m"], np.ravel(row["actor_base_to_ee_rotation_columns"])],
            "grid_frame": corners}


def save_arrays(out, name, records):
    np.savez_compressed(out / f"{name}.npz", **{k: np.stack([x[k] for x in records]) for k in records[0]})


def load_records(pool, output, config):
    spec = read_json(pool / "manifest.json")
    sources = {}
    for name, receipt in spec["sources"].items():
        archive_path = Path(receipt["labels_file"])
        verify(archive_path, receipt["labels_sha256"])
        manifest = read_json(archive_path.with_name("manifest.json"))
        verify(archive_path, manifest["labels_sha256"])
        with np.load(archive_path, allow_pickle=False) as archive:
            sources[name] = (manifest["frames"], {key: archive[key] for key in ARRAYS})
    records, arrays = [], []
    for row in spec["frames"]:
        if row["seed"] in config["reserved_seeds"] or row["anatomy"] != "s0010":
            raise ValueError("reserved seed or wrong anatomy")
        expected, source = sources[row["source"]]
        index = row["label_archive_index"]
        provenance = expected[index]
        if any(provenance[key] != row[key] for key in ("frame_sha256", "actor_base_to_ee_position_m",
                                                       "actor_base_to_ee_rotation_columns", "visibility")):
            raise ValueError("pool record and source execution ledger disagree")
        records.append({**row, "acquisition_id": provenance.get("acquisition_id"),
                        "frame_sequence": provenance["frame_sequence"], "original_session": provenance.get("session", provenance.get("session_id")),
                        "phase": provenance.get("executed_plane_family", provenance.get("phase"))})
        arrays.append(label_record(row, source, index))
    if len(records) != 603 or len({r["image_sha256"] for r in records}) != len(records):
        raise ValueError("unexpected development data or duplicate hash")
    if Counter(r["visibility"] for r in records) != dict(zip(CATEGORIES, [393, 1, 58, 81, 34, 36])):
        raise ValueError("unexpected frozen class counts")
    return records, arrays


def split(rows, config):
    poses = pose_arrays(rows)
    distance, angle = pose_distances(poses, poses)
    narrow = (distance <= config["minimum_pose_mm"]) & (angle <= config["minimum_pose_deg"])
    broad = (distance <= config["broader_pose_mm"]) & (angle <= config["broader_pose_deg"])
    normals = poses[1][:, :, 1]
    plane = np.rad2deg(np.arccos(np.clip(np.abs(normals @ normals.T), 0., 1.)))
    sweep = np.asarray([r["sweep"] for r in rows])
    evaluation = sweep == config["retrospective_sweep"]
    val_session = np.isin(sweep, config["validation_sweeps"])
    validation = val_session & ~narrow[:, evaluation].any(axis=1)
    training = ~(val_session | evaluation) & ~narrow[:, evaluation | validation].any(axis=1)
    flags = {"train": training, "validation": validation, "retrospective": evaluation,
             "purged": ~(training | validation | evaluation)}
    audit = {}
    for left, right in (("train", "validation"), ("train", "retrospective"), ("validation", "retrospective")):
        paired = np.ix_(flags[left], flags[right])
        if narrow[paired].any():
            raise ValueError("cross-partition leakage at 2 mm and 1 degree")
        audit[f"{left}_vs_{right}"] = {
            "near_2mm_1deg_pairs": int(narrow[paired].sum()),
            "near_5mm_10deg_pairs": int(broad[paired].sum()),
            "left_frames_with_5mm_10deg_neighbor": int(broad[paired].any(axis=1).sum()),
            "left_frames_with_15deg_plane_neighbor": int((plane[paired] < config["plane_neighborhood_deg"]).any(axis=1).sum()),
        }
    return flags, audit


def audit_pretraining(rows, flags, training_manifest):
    pre = read_json(training_manifest)
    hashes = {p.get(k) for p in pre for k in ("image_sha256", "training_image_sha256")}
    ids = {p["source_acquisition"] for p in pre}
    seeds = {p["source_seed"] for p in pre}
    return {"manifest_sha256": digest(training_manifest), "rows": len(pre), "source_seeds": sorted(seeds),
            "coordinate_note": "T4 stores native subject-frame poses; executed actor-base pairs are audited separately.",
            "per_partition": {k: {"exact_image_overlap": sum(r["frame_sha256"] in hashes for r, keep in zip(rows, mask) if keep),
                                   "source_acquisition_overlap": sum(r["acquisition_id"] in ids for r, keep in zip(rows, mask) if keep),
                                   "source_seed_overlap": sum(r["seed"] in seeds for r, keep in zip(rows, mask) if keep)}
                              for k, mask in flags.items()}}


def run(opts):
    config = read_json(opts.config)
    verify(opts.reference, config["reference_sha256"])
    verify(opts.t4, config["t4_sha256"])
    rows, arrays = load_records(opts.pool, opts.output, config)
    flags, audit = split(rows, config)
    opts.output.mkdir(parents=True, exist_ok=False)
    manifest = {}
    hashes = {}
    for name, mask in flags.items():
        manifest[name] = [row for row, keep in zip(rows, mask) if keep]
        if name != "purged":
            save_arrays(opts.output, name, [row for row, keep in zip(arrays, mask) if keep])
            hashes[name] = digest(opts.output / f"{name}.npz")
    info = {
        "config_sha256": digest(opts.config), "source_pool_sha256": digest(opts.pool / "manifest.json"),
        "reference_sha256": digest(opts.reference), "t4_sha256": digest(opts.t4),
        "counts": {key: dict(Counter(r["visibility"] for r in values)) for key, values in manifest.items()},
        "array_sha256": hashes, "pose_leakage": audit,
        "pretraining": audit_pretraining(rows, flags, opts.t4.with_name("training_manifest.json")),
        "shared_prefix_group": "2026121700 includes the archived 126-frame extension",
        "partitions": manifest,
    }
    write_json(opts.output / "split.json", info)
    print(info["counts"], info["pose_leakage"], info["pretraining"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("config", "pool", "reference", "t4", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    run(parser.parse_args())
