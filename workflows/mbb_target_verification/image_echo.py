"""Measure matched cortical echoes using only B-mode and the M1 component."""

import numpy as np

from workflows.mbb_adaptive_cortical.tracker import echo_fields


def echo_for(image, prediction, rules, config):
    return qualify_echo(image, prediction.get("candidate_pixels", []), prediction.get("row_col", []),
                        rules, config["echo"])


def qualify_echo(image, pixels, center_rc, rules, config):
    result = {"passes": False, "matched_columns": 0, "center_to_echo_mm": None,
              "matched_peaks_rc": [], "nearby_qualified_peaks_rc": []}
    image, pixels, center = np.asarray(image), np.asarray(pixels), np.asarray(center_rc)
    if image.ndim != 2 or min(image.shape) < 1 or not np.isfinite(image).all():
        return result | {"reason": "INVALID_B_MODE"}
    if not pixels.size:
        return result | {"reason": "EMPTY_CANDIDATE"}
    if (pixels.ndim != 2 or pixels.shape[1] != 2 or not np.issubdtype(pixels.dtype, np.integer)
            or center.shape != (2,) or not np.isfinite(center).all()
            or np.any(pixels < 0) or np.any(pixels >= image.shape)
            or np.any(center < 0) or np.any(center >= image.shape)):
        return result | {"reason": "INVALID_CANDIDATE"}
    depth, _, _, _, peaks = echo_fields(image, rules)
    radius = config["depth_radius_px"]
    # Keep the same-column matches to actual unpadded peak rows.
    matched = []
    for col in sorted(set(pixels[:, 1])):
        steps = depth[peaks[:, col]]
        candidates = pixels[pixels[:, 1] == col, 0]
        distances = np.abs(steps[:, None] - candidates)
        matched.extend((int(row), int(col)) for row in steps[np.any(distances <= radius, axis=1)])
    rows, cols = np.nonzero(peaks)
    points = np.column_stack((depth[rows], cols))
    low, high = pixels.min(axis=0) - radius, pixels.max(axis=0) + radius
    nearby = points[((points >= low) & (points <= high)).all(axis=1)]
    n = len({c for _, c in matched})
    distance = float(config["pixel_mm"] * np.min(np.linalg.norm(np.asarray(matched) - center, axis=1))) if matched else None
    reason = ("INSUFFICIENT_MATCHED_COLUMNS" if n < config["min_matched_columns"] else
              "CENTER_TOO_FAR_FROM_ECHO" if distance > config["max_center_mm"] else "MATCHED_ECHO")
    return {"passes": reason == "MATCHED_ECHO", "reason": reason, "matched_columns": n,
            "center_to_echo_mm": distance, "matched_peaks_rc": [list(pair) for pair in matched],
            "nearby_qualified_peaks_rc": nearby.tolist()}

