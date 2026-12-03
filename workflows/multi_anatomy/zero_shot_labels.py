"""Target-only replay of the frozen visibility rules without SAP/TP subtype supervision."""

import nibabel as nib
import numpy as np

from two_stage_navigation.simple_landmark_mapping import project_image
from two_stage_navigation.sonoanatomy_labels import first_bone_surface
from two_stage_navigation.ultrasound_plane_geometry import sample_label_image
from workflows.mbb_direct_target_learning.label_pilot import (
    CALIBRATION_TOLERANCE_MM, NEGATIVE, POSITIVE, REGISTRATION_ORIGIN_M,
    fitted_plane, project_surface, target_evidence, visibility,
)
from workflows.mbb_target_training.prospective import patient_to_base


def label(image, flat_native, affine, volume, public, native, context, *, include_level_masks=False):
    core, envelope, tree, bone, echo, rules = context
    pixel = echo["pixel_mm"]
    if not np.allclose([native["label_resolution_m"], native["image_resolution_m"], native["image_origin_height_m"]],
                       [.0015, pixel / 1000, REGISTRATION_ORIGIN_M]):
        raise ValueError("Recorded calibration differs from the frozen image geometry")
    width, depth = image.shape[1], image.shape[0]
    grid = flat_native.reshape(width, depth, 3).transpose(1, 0, 2)
    raw = sample_label_image(volume=volume, coordinates_index=flat_native, width=width, depth=depth)
    fit, ras_grid, interior, lattice_error = fitted_plane(grid, affine, volume.shape, pixel)
    rotation, offset = patient_to_base(public, native)
    base_grid = project_image(public, image.shape, pixel)
    projected = 1.5 * grid[interior] @ rotation.T + offset
    parity = float(np.linalg.norm(base_grid[interior] - projected, axis=-1).max())
    if parity > CALIBRATION_TOLERANCE_MM:
        raise ValueError(f"Robot and native image planes disagree by {parity:.6f} mm")
    geometry, section_count, fov_count = project_surface(
        core, fit, image.shape, rules["central_plane_tolerance_mm"], pixel)
    uncertainty, _, _ = project_surface(envelope, fit, image.shape, rules["central_plane_tolerance_mm"], pixel)
    geometry &= interior
    uncertainty &= interior
    first = first_bone_surface(raw, bone)
    hits, observed, occluders, signal = target_evidence(image, raw, geometry, ras_grid, tree,
                                                        first, echo, rules)
    category = visibility(section_count, geometry, observed, occluders, rules)
    valid = np.zeros_like(first)
    heat = np.zeros_like(image, dtype=np.float32)
    if category in NEGATIVE:
        valid = interior & ~uncertainty
    elif category in POSITIVE:
        valid = interior & (~(uncertainty | geometry) | observed)
        heat[observed] = np.exp(-.5 * (tree.query(ras_grid[observed])[0] / rules["central_plane_tolerance_mm"])**2)
    projections = geometry | observed
    coordinates = np.full((*image.shape, 3), np.nan, dtype=np.float32)
    coordinates[projections] = base_grid[projections]
    ray_cols = np.flatnonzero(first.any(axis=0) & (raw != 0).any(axis=0))
    path = (first[:, ray_cols].argmax(axis=0) - (raw[:, ray_cols] != 0).argmax(axis=0)) * pixel
    fit_corners = np.array([[0, 0], [0, width - 1], [depth - 1, width - 1], [depth - 1, 0]])
    return {
        "visibility": category, "in_plane_core_samples": section_count, "in_fov_core_samples": fov_count,
        "geometric_core_columns": int(geometry.any(axis=0).sum()),
        "first_visible_core_candidate_columns": int(hits.any(axis=0).sum()),
        "image_supported_core_columns": int(observed.any(axis=0).sum()),
        "proximal_occluder_columns": int(occluders.any(axis=0).sum()),
        "target_valid_pixels": int(valid.sum()), "max_native_lattice_error_mm": lattice_error,
        "max_base_calibration_error_mm": parity,
        "executed_plane_corners_ras_mm": (fit[0] + fit_corners[:, :1] * fit[2] +
                                         fit_corners[:, 1:] * fit[1]).tolist(),
        "posterior_tissue_path_proxy_mm": float(np.median(path)) if len(path) else None,
        "first_visible_L4_columns": int(np.count_nonzero(first & (raw == 28))),
        "first_visible_L5_columns": int(np.count_nonzero(first & (raw == 27))),
    }, {
        "ultrasound": image, "target_geometry_mask": geometry, "target_uncertainty_mask": uncertainty,
        "target_visibility_mask": observed, "target_heatmap": heat, "valid_target_supervision_mask": valid,
        "potential_first_visible_core_mask": hits, "proximal_occluder_mask": occluders, "first_bone_mask": first,
        "qualifying_echo_mask": signal, "target_projection_robot_base_mm": coordinates,
        "plane_row_column_basis_ras_mm": fit[[0, 2, 1]],
        **({"first_visible_L4_mask": first & (raw == 28), "first_visible_L5_mask": first & (raw == 27)}
           if include_level_masks else {}),
    }, (rotation, offset)
