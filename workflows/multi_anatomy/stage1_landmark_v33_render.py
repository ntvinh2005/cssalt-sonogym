"""Render calibrated virtual SonoGym poses independently of robot motion."""

from pathlib import Path

from isaaclab.utils.math import matrix_from_quat, subtract_frame_transforms
import numpy as np
import torch

from .stage1_multilane_motion import supported
from .stage1_synchronization import CONTACT_OFFSET_MM, IMAGE_ORIGIN_OFFSET_MM, PIXEL_MM


def plane_angle(a, b):
    """Angle in degrees between unoriented calibrated image planes."""
    return float(np.degrees(np.arccos(np.clip(abs(np.dot(a[:, 1], b[:, 1])), 0, 1))))


def vector(tensor):
    return tensor[0].detach().cpu().double().numpy()


def render_direct(unwrapped, raster, raw_volume, output: Path, write_jsonl):
    # This uses the simulator's existing body contact geometry to place
    # virtual probes. The public stream carries only images and calibration.

    sensor = unwrapped.US_slicer
    base = unwrapped.robot.data.root_link_state_w[:, :7]
    human_pos, human_quat = unwrapped.world_to_human_pos, unwrapped.world_to_human_rot
    origin = np.asarray(raster["guard_origin_xz"])
    limits = sensor.x_z_range.detach().cpu().numpy()
    rows, frames, labels, evaluator = [], [], [], []
    for point in raster["direct_pose_targets"]:
        target = np.asarray(point["target"])
        row = {**point, "valid": False, "source": "virtual_contact_pose"}
        rows.append(row)
        if (np.any(target < limits[0]) or np.any(target > limits[1])
                or not supported(target, origin, raster["contact_mask"])):
            row["failure"] = "CONTACT_GRID_OR_COMMAND_RANGE"
            continue
        sensor.current_x_z_x_angle_cmd.copy_(torch.as_tensor(
            target[None], dtype=sensor.current_x_z_x_angle_cmd.dtype, device=sensor.current_x_z_x_angle_cmd.device))
        pos, quat = sensor.compute_world_ee_pose_from_cmd(human_pos, human_quat)
        sensor.slice_US(human_pos, human_quat, pos, quat)
        if bool(sensor.no_collide[0]) or not bool(sensor.label_img_tensor[0].any()):
            row["failure"] = "NATIVE_CONTACT_PROXY_REJECTED"
            continue
        pos_b, quat_b = subtract_frame_transforms(base[:, :3], base[:, 3:], pos, quat)
        pos_h, quat_h = subtract_frame_transforms(human_pos, human_quat, pos, quat)
        offset = vector(pos_b) * 1000
        basis = vector(matrix_from_quat(quat_b))
        basis_h = vector(matrix_from_quat(quat_h))
        image = sensor.us_img_tensor[0, :, :, 0].detach().cpu().numpy()
        if not np.isfinite(image).all() or not np.ptp(image) > 0:
            row["failure"] = "INVALID_IMAGE"
            continue
        np.testing.assert_allclose(basis.T @ basis, np.eye(3), atol=2e-5)
        coords = sensor.human_img_coords[0].detach().cpu().numpy()
        voxel = np.asarray(coords, dtype=int)
        native_grid = sensor.img_coords.reshape(-1, 3).detach().cpu().numpy()
        expected = (vector(pos_h) + (native_grid + [0, 0, sensor.height_img]) @ basis_h.T) / sensor.label_res
        expected = np.clip(expected, 0, np.asarray(raw_volume.shape) - 1)
        error = float(np.max(np.linalg.norm(expected - coords, axis=1)) * sensor.label_res * 1000)
        if error > .005:
            raise ValueError(f"Direct pose registration differs from the native lattice by {error} mm")
        raw = raw_volume[voxel[:, 0], voxel[:, 1], voxel[:, 2]]
        width, depth = sensor.img_size
        index = len(frames)
        frames.append(image)
        labels.append(raw.reshape(width, depth, -1)[:, :, 0].T)
        evaluator.append({"frame": index, "human_basis": basis_h.tolist(),
                          "human_image_origin_mm": (vector(pos_h)*1000 + basis_h[:, 2]*IMAGE_ORIGIN_OFFSET_MM).tolist()})
        row.update(valid=True, frame=index, image_rotation=basis.tolist(),
                   image_origin_mm=(offset + basis[:, 2]*IMAGE_ORIGIN_OFFSET_MM).tolist(),
                   contact_mm=(offset + basis[:, 2]*CONTACT_OFFSET_MM).tolist(),
                   pixel_resolution_mm=PIXEL_MM, registration_error_mm=error)
    write_jsonl(output / "public/direct_poses.jsonl", rows)
    if frames:
        np.savez_compressed(output / "public/direct_ultrasound.npz", ultrasound=np.stack(frames))
        np.savez_compressed(output / "privileged/direct_raw_labels.npz", raw_labels=np.stack(labels))
        write_jsonl(output / "privileged/direct_geometry.jsonl", evaluator)
    return {"planned": len(rows), "valid": len(frames)}
