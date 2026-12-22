"""Cavalcanti center-image contract and measured neighboring views."""

from collections import Counter, defaultdict
from dataclasses import dataclass
from hashlib import sha256
import json

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from engine import ARCHIVE_HASH, evaluator_for, read_scans
from lane import PROTOCOLS, roster_check


CONTEXT_HASH = "2080b465ca3f706d3e968021be5670c31b2cd8fed6a2b1e5e89876f1a2951b98"
OFFSETS = np.array([-4, -3, -2, -1, 1, 2, 3, 4])
SPACING_MM = .5
DISTINCT_TRANSLATION_MM = .5
DISTINCT_ROTATION_RAD = np.deg2rad(1.)
REBASE = np.array([[1., 0., 0.], [0., 0., 1.], [0., -1., 0.]])


def digest(path):
    with path.open("rb") as stream:
        return sha256_file(stream)


def sha256_file(stream):
    result = sha256()
    for block in iter(lambda: stream.read(8 * 1024**2), b""):
        result.update(block)
    return result.hexdigest()


def view_labels(translation, rotations):
    """First matching near-pose is a repeated view, with center as the first view."""
    representative = []
    labels = []
    for translation_i, rotation_i in zip(translation, rotations, strict=True):
        match = next((i for i, (position, orientation) in enumerate(representative)
                      if np.linalg.norm(translation_i - position) <= DISTINCT_TRANSLATION_MM
                      and (rotation_i * orientation.inv()).magnitude() <= DISTINCT_ROTATION_RAD), None)
        if match is None:
            match = len(representative)
            representative.append((translation_i, rotation_i))
        labels.append(match)
    return np.asarray(labels, np.int64)


def rebase(relative, center):
    """Map the ultrasound lattice into the physical coordinates of the center image."""
    reference = np.concatenate((np.zeros((1, 6), relative.dtype), relative), axis=0)
    translation = reference[:, :3]
    rotations = Rotation.from_rotvec(reference[:, 3:])
    view = view_labels(translation, rotations)
    origin = translation + rotations.apply(center)
    basis = rotations.as_matrix() @ REBASE
    return origin.astype(np.float32), basis.astype(np.float32), view


@dataclass(frozen=True)
class Context:
    frames: np.ndarray | None
    available: np.ndarray
    translation_and_rotation: np.ndarray
    center: np.ndarray
    eligible: np.ndarray

    def inputs(self, sweep, i, device):
        image = sweep["images"][i][None, None]
        valid = sweep["trace"].valid
        if not self.eligible[i]:
            return {"image": image.float(), "valid": valid[None]}
        use = self.available[i]
        relative = self.translation_and_rotation[i, use]
        origin, basis, view = rebase(relative, self.center)
        neighbors = torch.as_tensor(np.array(self.frames[i, use]), device=device)
        images = torch.cat((image, neighbors[:, None]), dim=0).float()
        return dict(image=images, origin=torch.as_tensor(origin, device=device),
                    basis=torch.as_tensor(basis, device=device),
                    valid=valid.expand(len(images), -1, -1),
                    view_id=torch.as_tensor(view, device=device),
                    lateral=(torch.arange(150, device=device, dtype=torch.float32) - 75) * SPACING_MM,
                    axial=torch.arange(200, device=device, dtype=torch.float32) * SPACING_MM)


def load(args, device):
    manifest, scans = read_scans(args, device)
    roster_check(manifest, scans)
    add_raster_origin(scans, evaluator_for(args))
    path = args.context / "manifest.json"
    if digest(path) != CONTEXT_HASH:
        raise ValueError("V41 measured temporal manifest hash changed")
    temporal = json.loads(path.read_text())
    if (temporal["adaptation_manifest_sha256"] != ARCHIVE_HASH or
            not np.array_equal(temporal["offsets"], OFFSETS)):
        raise ValueError("Context identity or ordering changed")
    by_scan = {r["scan"]: r for r in temporal["scans"]}
    if set(by_scan) != {s["entry"]["scan"] for s in scans} or len(by_scan) != len(scans):
        raise ValueError("Context scan roster mismatch")
    inventory = defaultdict(Counter)
    internal = []
    for scan in scans:
        row = scan["entry"]
        context = by_scan[row["scan"]]
        if any(row[k] != context[k] for k in ("protocol", "modality")):
            raise ValueError("Context protocol or modality mismatch")
        directory = args.context / row["scan"]
        contract = directory / "contract.npz"
        with np.load(contract) as packet:
            if not np.array_equal(packet["frame"], scan["native_frames"]):
                raise ValueError("Context frame identity mismatch")
            available = packet["motion_ok"]
            measured_pose = packet["pose"]
            if (available.shape != (len(scan["images"]), len(OFFSETS))
                    or measured_pose.shape != available.shape + (6,)
                    or np.any(available & ~packet["valid"])
                    or not np.isfinite(measured_pose[available]).all()):
                raise ValueError("Invalid pose contract")
        if available.any() and context["status"] != "validated_pose_time":
            raise ValueError("Pose accepted without verified image correspondence")
        if int(available.any(axis=1).sum()) != context["counts"]["poses_eligible_any"]:
            raise ValueError("Pose eligibility receipt mismatch")
        by_distance = np.linalg.norm(measured_pose[..., :3], axis=-1) > DISTINCT_TRANSLATION_MM
        by_angle = np.linalg.norm(measured_pose[..., 3:], axis=-1) > DISTINCT_ROTATION_RAD
        eligible = (available & (by_distance | by_angle)).any(axis=1)
        frame_path = directory / "frames.npy"
        frames = np.load(frame_path, mmap_mode="r") if available.any() else None
        if frames is not None and frames.shape != available.shape + (200, 150):
            raise ValueError("Context image raster or center count mismatch")
        trace = scan["trace"]
        center = trace.center_mm
        scan["context"] = Context(frames, available, measured_pose, center, eligible)
        aggregate = inventory[row["protocol"]]
        aggregate["bundles"] += 1
        aggregate[context["status"]] += 1
        aggregate["all_positive_frames"] += len(scan["indices"])
        aggregate["paired_context_positive_frames"] += int(eligible[scan["indices"]].sum())
        aggregate["fallback_positive_frames"] += int((~eligible[scan["indices"]]).sum())
        aggregate["paired_context_bundles"] += int(eligible[scan["indices"]].any())
        internal.append(dict(identity=row["scan"], protocol=row["protocol"],
                             contract_sha256=digest(contract), frames_sha256=digest(frame_path) if frames is not None else None))
    return manifest, scans, dict(inventory), internal


def add_raster_origin(scans, evaluator):
    """Set the independent source coordinate of model column 75, row 0."""
    for scan in scans:
        raster = evaluator.Raster(scan["entry"]["modality"])
        assert raster.scale == SPACING_MM
        expected = raster.prediction(np.array([0]), np.array([75]))[0]
        center = np.array([expected[1], expected[0], 0.], dtype=np.float64)
        expected = raster.prediction(np.array([0, 17, 180]), np.array([0, 75, 148]))
        _, basis, _ = rebase(np.empty((0, 6)), center)
        point = center + ((np.array([0, 75, 148]) - 75) * SPACING_MM)[:, None] * basis[0, :, 0]
        point += (np.array([0, 17, 180]) * SPACING_MM)[:, None] * basis[0, :, 2]
        np.testing.assert_allclose(point[:, (1, 0)], expected, atol=1e-5)
        scan["trace"].center_mm = center
