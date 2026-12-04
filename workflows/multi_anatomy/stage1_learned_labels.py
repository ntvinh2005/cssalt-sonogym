"""Audit archived raster acquisitions and prepare per-column supervision."""

import argparse
import csv
from collections import Counter, defaultdict
from pathlib import Path

import nibabel as nib
import numpy as np
import yaml
from scipy.spatial import cKDTree

from run_stage1_confirmation import file_sha256, read_json, read_jsonl, validate_seal, write_json, write_seal

from .stage1_multilane_actor import public_frames
from .stage1_multilane_clouds import cortical_peaks, read_cloud
from .stage1_multilane_evaluate import SOURCE_MAP, SPACING

IGNORE = -100
PROTOCOL = Path("experiments/multi_anatomy/stage1_learned_surface/protocol.json")
BASELINE = Path("experiments/multi_anatomy/stage1_multilane/protocol.json")


def supervision(image, hit, inside, agrees, r2, rules, tolerance):
    depth, _, qualified = cortical_peaks(image, rules)
    row = hit.argmax(axis=0)
    count = (qualified & (abs(depth[:, None] - row) <= tolerance)).sum(axis=0)
    possible = hit.any(axis=0)
    if not np.array_equal(possible & (count > 0), r2):
        raise ValueError("archived R2 diverges from the original matching rule")
    match = qualified & (abs(depth[:, None] - row) <= tolerance)
    echo = depth[match.argmax(axis=0)]
    # Disagreement anywhere up to the interface and its matching band invalidates correspondence.
    checked = (np.arange(len(image))[:, None] <= row + tolerance) & inside
    consensus = (agrees | ~checked).all(axis=0)
    positive = r2 & (count == 1) & inside[echo, np.arange(image.shape[1])] & consensus
    negative = ~possible & inside.all(axis=0) & agrees.all(axis=0)
    target = np.full(image.shape[1], IGNORE, dtype=np.int16)
    target[positive] = echo[positive]
    target[negative] = len(image)
    return target, np.where(possible, row, -1), {
        "unmatched_interface": int((possible & (count == 0)).sum()),
        "multiple_qualified_depths": int((possible & (count > 1)).sum()),
        "unique_match_failed_geometry_check": int((r2 & (count == 1) & ~positive).sum()),
        "no_hit_incomplete_or_disagreeing_ray": int((~possible & ~negative).sum()),
    }


def lane_roles(metadata, gap_mm, allow_buffer=False):
    ids = np.array([m["lane_id"] for m in metadata])
    lanes, counts = np.unique(ids, return_counts=True)
    eligible = lanes[counts >= 10]
    if allow_buffer and len(eligible) < 2:
        return np.full(len(ids), "buffer", dtype="<U11"), {"reason": "too few lane blocks"}
    width = 2 if len(eligible) >= 9 else 1
    selection, calibration = eligible[:width], eligible[-width:]
    # One complete neighboring lane is a buffer on both sides of fitting lanes.
    roles = np.full(len(ids), "buffer", dtype="<U11")
    roles[np.isin(ids, selection)] = "selection"
    roles[np.isin(ids, calibration)] = "calibration"
    roles[(ids > selection[-1]+1) & (ids < calibration[0]-1)] = "fit"
    origin = np.array([m["calibrated_image_origin_robot_base_mm"] for m in metadata])
    nonfit = np.isin(roles, ["selection", "calibration"])
    if allow_buffer and not (np.any(roles == "selection") and np.any(roles == "calibration")):
        return np.full(len(ids), "buffer", dtype="<U11"), {"reason": "no distinct end blocks"}
    nearest = cKDTree(origin[nonfit]).query(origin)[0]
    before = int((roles == "fit").sum())
    roles[(roles == "fit") & (nearest < gap_mm)] = "buffer"
    if not all(np.any(roles == role) for role in ("fit", "selection", "calibration")):
        if allow_buffer:
            return np.full(len(ids), "buffer", dtype="<U11"), {"reason": "insufficient separated poses"}
        raise ValueError(f"insufficient spatial separation in observed lanes {lanes}")
    if cKDTree(origin[roles == "selection"]).query(origin[roles == "calibration"])[0].min() < gap_mm:
        if allow_buffer:
            return np.full(len(ids), "buffer", dtype="<U11"), {"reason": "selection and calibration overlap"}
        raise ValueError("selection and calibration contain neighboring poses")
    return roles, {"removed_close_fit_frames": before-int((roles == "fit").sum()),
                   "minimum_retained_fit_to_selection_or_calibration_mm": float(nearest[roles == "fit"].min()),
                   "lanes": {r: np.unique(ids[roles == r]).tolist() for r in np.unique(roles)}}



def frame_assignments(output, folds, sessions=None):
    with (output / "frame_assignments.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        header = ["anatomy", "frame", "lane", "image_sha256", "positive", "none", "ignore", *folds]
        if sessions is not None:
            header.insert(1, "session")
        writer.writerow(header)
        for case, anatomy in (sessions or {c:c for c in folds.values()}).items():
            identity = [anatomy, case] if sessions is not None else [case]
            with np.load(output / f"{case}.npz", allow_pickle=False) as data:
                target = data["target"]
                none = target == 200
                positive = (target >= 0) & ~none
                for i, (frame, lane, sha, role) in enumerate(zip(
                        data["frame"], data["lane"], data["image_sha256"], data["roles"])):
                    writer.writerow([*identity, frame, lane, sha, positive[i].sum(), none[i].sum(),
                                     (target[i] == IGNORE).sum(),
                                     *("held_out" if anatomy == held else role for held in folds.values())])



def grouped_roles(source, sessions, gap):
    groups = defaultdict(list)
    for case, anatomy in sessions.items():
        metadata = read_jsonl(source / "acquisitions" / f"{case}_raster" / "public/frames.jsonl")
        groups[anatomy].append((case, metadata[1:]))
    hashes = Counter(r["frame_sha256"] for group in groups.values() for _, rows in group for r in rows)
    result = {}
    for group in groups.values():
        together = [row for _, rows in group for row in rows]
        roles, split = lane_roles(together, gap, allow_buffer=True)
        start = 0
        previous_waypoints = set()
        for case, rows in group:
            block = roles[start:start+len(rows)].copy()
            duplicate = np.array([hashes[r["frame_sha256"]] > 1 for r in rows])
            repeat = np.array([r["raster_waypoint_id"] in previous_waypoints for r in rows])
            block[duplicate | repeat] = "buffer"
            result[case] = block, {**split, "exact_duplicate_frames_buffered": int(duplicate.sum()),
                                   "cross_session_repeat_frames_buffered": int(repeat.sum())}
            previous_waypoints.update(r["raster_waypoint_id"] for r in rows if hashes[r["frame_sha256"]] == 1)
            start += len(rows)
    return result


def prepare(source, output, cfg, protocol_path=PROTOCOL):
    output.mkdir(parents=True, exist_ok=True)
    manifest_file = output / "dataset.json"
    sessions = cfg.get("session_anatomies")
    if manifest_file.is_file():
        validate_seal(manifest_file)
        for case, entry in read_json(manifest_file)["cases"].items():
            if file_sha256(output / f"{case}.npz") != entry["dataset_sha256"]:
                raise ValueError("prepared dataset checksum mismatch")
        frame_assignments(output, cfg["folds"], sessions)
        return
    baseline = read_json(BASELINE)
    rules = read_json(Path(baseline["echo_rule_source"]))
    audit_path = source / "prepared/boundary_audit.json"
    validate_seal(audit_path)
    audit = read_json(audit_path)
    source_ids = [int(k) for k, v in yaml.safe_load(SOURCE_MAP.read_text()).items() if int(v) == 13]
    bone = np.isin(np.arange(256), source_ids)
    seen = set()
    manifest = {"protocol_sha256": file_sha256(protocol_path), "source": str(source),
                "rules_sha256": file_sha256(Path(baseline["echo_rule_source"])),
                "boundary_audit_sha256": file_sha256(audit_path), "label_conversion_sha256": file_sha256(SOURCE_MAP),
                "definitions": {"positive": "one qualified R2 echo with verified native-ray correspondence",
                                "negative": "entire sampled ray inside verified native lattice and no bone",
                                "ignore": "all other columns"}, "cases": {}}
    by_session = grouped_roles(source, sessions, cfg["pose_gap_mm"]) if sessions else {}
    for case, expected in cfg["frame_counts"].items():
        capture = source / "acquisitions" / f"{case}_raster"
        public, private = capture / "public", capture / "privileged"
        cloud_dir = source / "clouds" / case
        actor_seal = cloud_dir / "actor/seal.json"
        validate_seal(actor_seal)
        receipt = read_json(actor_seal)
        for name in ("frames", "ultrasound"):
            suffix = "jsonl" if name == "frames" else "npz"
            if file_sha256(public / f"{name}.{suffix}") != receipt[f"public_{name}_sha256"]:
                raise ValueError("public acquisition checksum mismatch")
        for name in ("R3_raw.npz", "R3_fused.npz"):
            if file_sha256(cloud_dir / "actor" / name) != receipt["files"][name]:
                raise ValueError("historical baseline reconstruction checksum mismatch")
        metrics_path = cloud_dir / "evaluator/metrics.json"
        metrics = read_json(metrics_path)
        native = Path(audit[case]["native_label"])
        if (file_sha256(native) != audit[case]["native_label_sha256"]
                or metrics["reference_asset_sha256"] != audit[case]["native_label_sha256"]
                or metrics["actor_seal_sha256"] != file_sha256(actor_seal)):
            raise ValueError("native geometry or actor seal mismatch")
        volume = np.asarray(nib.load(native).dataobj, dtype=np.uint8)
        notes = read_jsonl(private / "annotations.jsonl")
        with np.load(private / "raw_labels.npz", allow_pickle=False) as npz:
            plane_labels = npz["raw_labels"]
        if len(notes) != len(plane_labels) or len(notes) != expected+1:
            raise ValueError("incomplete archived label stack")
        oracles = {a: read_cloud(cloud_dir / "evaluator" / f"{a}_raw.npz") for a in ("R1", "R2")}
        oracle_frames = {
            a: np.searchsorted(points["frame"], np.arange(expected+2))
            for a, points in oracles.items()
        }
        for a, points in oracles.items():
            if len(points["frame"]) != metrics["arms"][a]["raw_points"] or np.any(np.diff(points["frame"]) < 0):
                raise ValueError("invalid archived oracle order or count")
        rotation = np.array(metrics["native_to_base_rotation"])
        translation = np.array(metrics["native_to_base_translation_mm"])
        bound = np.array(volume.shape)-1
        images, metadata, targets, interfaces = [], [], [], []
        ignored_reasons = {}
        for i, (meta, image, snapshot) in enumerate(public_frames(public)):
            protected = notes[i]
            if (any(meta[k] != protected[k] for k in ("session_id", "frame_sequence", "frame_sha256"))
                    or protected["public_plane_lattice_error_mm"] > baseline["pose_lattice_tolerance_mm"]
                    or image.shape != (200, 150) or not np.isfinite(image).all()
                    or meta["pixel_resolution_mm"] != cfg["spacing_mm"]
                    or not (meta["image_valid"] and meta["contact_ok"] and meta["workspace_ok"])):
                raise ValueError("archived geometry, calibration or synchronization mismatch")
            if i == 0:
                continue
            if sessions is None and meta["frame_sha256"] in seen:
                raise ValueError("exact cross-frame B-mode duplicate")
            seen.add(meta["frame_sha256"])
            # Reuse the archived evaluator's center-sample native-lattice convention.
            h_origin = (np.asarray(snapshot.image_origin_mm)-translation) @ rotation
            basis = rotation.T @ np.asarray(snapshot.rotation)
            u, v = np.meshgrid((np.arange(150)-75)*cfg["spacing_mm"], np.arange(200)*cfg["spacing_mm"])
            lattice = (h_origin + u[...,None]*basis[:,0] + v[...,None]*basis[:,2])/SPACING
            inside = ((lattice >= 0) & (lattice <= bound)).all(2)
            indices = np.clip(lattice, 0, bound).astype(int)
            labels = plane_labels[i]
            agrees = volume[tuple(np.moveaxis(indices, -1, 0))] == labels
            hit = bone[labels] & inside
            col = np.flatnonzero(hit.any(axis=0))
            row = hit.argmax(axis=0)[col]
            r1, r2 = [slice(oracle_frames[a][i], oracle_frames[a][i+1]) for a in ("R1", "R2")]
            if (not np.array_equal(oracles["R1"]["pixel_col"][r1], col)
                    or not np.array_equal(oracles["R1"]["pixel_row"][r1], row)
                    or not np.allclose(oracles["R1"]["xyz_mm"][r1], snapshot.interface_points_mm(col, row),
                                       rtol=0, atol=baseline["pose_lattice_tolerance_mm"])):
                raise ValueError("archived R1 rays differ from synchronized native correspondence")
            support = np.isin(np.arange(150), oracles["R2"]["pixel_col"][r2])
            if not np.array_equal(oracles["R2"]["pixel_row"][r2], hit.argmax(axis=0)[support]):
                raise ValueError("archived R2 interface depths differ")
            target, interface, reasons = supervision(image, hit, inside, agrees, support, rules,
                                                      baseline["oracle_echo_match_depth_pixels"])
            for name, n in reasons.items():
                ignored_reasons[name] = ignored_reasons.get(name, 0) + n
            images.append(image)
            metadata.append(meta)
            targets.append(target)
            interfaces.append(interface)
        if len(images) != expected:
            raise ValueError("a valid raster frame is missing")
        roles, split = by_session[case] if sessions else lane_roles(metadata, cfg["pose_gap_mm"])
        target = np.stack(targets)
        role_counts = {}
        for role in ["all", *np.unique(roles)]:
            take = target if role == "all" else target[roles == role]
            role_counts[role] = {"frames": len(take), "positive": int(((take >= 0) & (take < 200)).sum()),
                                 "negative": int((take == 200).sum()), "ignore": int((take == IGNORE).sum())}
        if sum(ignored_reasons.values()) != role_counts["all"]["ignore"]:
            raise ValueError("ignored column accounting failed")
        path = output / f"{case}.npz"
        np.savez(path, images=np.stack(images).astype(np.float32), target=target,
                 reference_row=np.stack(interfaces).astype(np.int16), roles=roles,
                 frame=np.array([m["frame_sequence"] for m in metadata]),
                 lane=np.array([m["lane_id"] for m in metadata]),
                 image_sha256=np.array([m["frame_sha256"] for m in metadata]))
        manifest["cases"][case] = {"counts": role_counts, "split": split, "ignore_reasons": ignored_reasons,
                                  "dataset_sha256": file_sha256(path), "source_actor": receipt,
                                  "reference_sha256": file_sha256(native), "evaluator_metrics_sha256": file_sha256(metrics_path),
                                  "privileged_annotations_sha256": file_sha256(private / "annotations.jsonl"),
                                  "raw_plane_labels_sha256": file_sha256(private / "raw_labels.npz"),
                                  "oracle_files_sha256": {p.name: file_sha256(p) for p in
                                      sorted((cloud_dir / "evaluator").glob("R[12]_*.npz"))}}
        print(case, role_counts, flush=True)
    write_json(manifest_file, manifest)
    write_seal(manifest_file)
    frame_assignments(output, cfg["folds"], sessions)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    prepare(args.source, args.output, read_json(PROTOCOL))
