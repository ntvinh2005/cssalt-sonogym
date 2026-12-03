"""Validate and project Phase 1 observations in robot-base coordinates."""

from dataclasses import dataclass

import numpy as np

from two_stage_navigation.contracts import ultrasound_sha256

CONTACT_OFFSET_MM = 130.0
IMAGE_ORIGIN_OFFSET_MM = 133.0
PIXEL_MM = 0.5
# Recorded rotations are normalized float64 reconstructions of float32 quaternions.
ROTATION_ATOL = 1e-7


@dataclass(frozen=True)
class Observation:
    identity: tuple
    frame_hash: str
    position_mm: tuple
    rotation: tuple
    contact_mm: tuple
    image_origin_mm: tuple
    image_shape: tuple
    simulation_time_s: float

    def interface_points_mm(self, columns, depths):
        rotation = np.asarray(self.rotation)
        return (np.asarray(self.image_origin_mm)
                + (np.asarray(columns) - self.image_shape[1] // 2)[..., None] * PIXEL_MM * rotation[:, 0]
                + np.asarray(depths)[..., None] * PIXEL_MM * rotation[:, 2])


class SnapshotSequence:
    """Accept synchronized frames in producer order, including gaps."""

    def __init__(self, session):
        self.session = session
        self.last = None
        self.hashes = set()

    def accept(self, row, image):
        if row["session_id"] != self.session or not all(
            row[k] for k in ("image_valid", "contact_ok", "workspace_ok", "action_accepted", "action_completed")
        ) or row["action_clamped"] or row.get("native_no_collide", False):
            raise ValueError("invalid acquisition")
        identity = (self.session, row["producer_sequence"], row["simulation_step"], row["acquisition_sequence"])
        timestamp = float(row["simulation_time_s"])
        if any(type(value) is not int or value < 0 for value in identity[1:]) or not np.isfinite(timestamp):
            raise ValueError("invalid snapshot sequence")
        if self.last is not None and (any(a <= b for a, b in zip(identity[1:], self.last.identity[1:]))
                                      or timestamp <= self.last.simulation_time_s):
            raise ValueError("stale or duplicate snapshot")
        digest = ultrasound_sha256(image)
        if digest != row["frame_sha256"] or image.shape != (200, 150) or not np.isfinite(image).all():
            raise ValueError("image does not match its snapshot")
        if digest in self.hashes:
            raise ValueError("duplicate image")
        p = np.asarray(row["actor_base_to_ee_position_m"], dtype=float) * 1000.0
        r = np.asarray(row["actor_base_to_ee_rotation_columns"], dtype=float)
        if (p.shape != (3,) or not np.isfinite(p).all() or r.shape != (3, 3)
                or not np.allclose(r.T @ r, np.eye(3), rtol=0, atol=ROTATION_ATOL)
                or abs(np.linalg.det(r) - 1) > ROTATION_ATOL):
            raise ValueError("invalid robot-base pose")
        # The standard downward-facing mount uses the tool's positive depth axis.
        if r[2, 2] >= 0:
            raise ValueError("probe outside the downward-facing calibration")
        contact = p + CONTACT_OFFSET_MM * r[:, 2]
        origin = p + IMAGE_ORIGIN_OFFSET_MM * r[:, 2]
        result = Observation(identity, digest, tuple(p), tuple(map(tuple, r)), tuple(contact),
                             tuple(origin), image.shape, timestamp)
        self.last = result
        self.hashes.add(digest)
        return result


def longitudinal_registration(frames, phases):
    """Estimate the final scan direction from the executed outbound contact path."""
    points = np.array([f.contact_mm for f in frames])
    delta = points - points[0]
    outbound = delta[np.asarray(phases) == "OUTBOUND_CAUDAL"]
    horizontal = outbound[:, :2]
    if not len(horizontal) or np.max(np.linalg.norm(horizontal, axis=1)) < 1.5:
        return None
    # The scanner moves caudally first. Fit a line through Home in the robot-base
    # horizontal plane, leaving contour-dependent height out of longitudinal distance.
    _, _, axes = np.linalg.svd(horizontal, full_matrices=False)
    tangent = axes[0]
    far = horizontal[np.argmax(np.linalg.norm(horizontal, axis=1))]
    if far @ tangent > 0:
        tangent = -tangent
    axis = np.array([*tangent, 0.0])
    z = delta @ axis
    span = float(np.ptp(z))
    transverse = delta[:, :2] @ np.array([-axis[1], axis[0]])
    transverse_rms = float(np.sqrt(np.mean(transverse ** 2)))
    return {
        "frame": "ROBOT_BASE", "units": "mm", "home_probe_origin_mm": points[0].tolist(),
        "increasing_cranial_axis": axis.tolist(), "longitudinal_sampling_span_mm": span,
        "fitted_scale": 1.0, "along_axis_rms_error_mm": 0.0, "along_axis_max_error_mm": 0.0,
        "horizontal_transverse_rms_mm": transverse_rms,
        "query_geometry_valid": span >= 30 and transverse_rms <= 3.0,
        "scale_and_along_axis_residual_by_construction": True,
        "registration_failure_reasons": (["SPAN_LT_30_MM"] if span < 30 else [])
        + (["TRANSVERSE_RMS_GT_3_MM"] if transverse_rms > 3.0 else []),
    }
