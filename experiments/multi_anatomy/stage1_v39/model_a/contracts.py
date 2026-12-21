"""Numerical contracts for experiment-only, frozen Model A audits."""
from collections import Counter

import numpy as np


LABELS = ("positive", "none", "ignore")


def full_label_exposures(realized):
    totals = Counter()
    for epoch in realized["epochs"].values():
        for counts in epoch["labels_by_anatomy"].values():
            totals.update({label: counts[label] for label in LABELS})
    return {name: totals[name] for name in LABELS}


def tissue_lookup(mapping):
    """Convert each source code once, including mappings with overlapping targets."""
    lut = np.arange(256, dtype=np.uint8)
    for source, dest in mapping.items():
        lut[int(source)] = int(dest)
    return lut


def legacy_tissue_lookup(mapping):
    """Historical order-sensitive conversion preserved as an audit control."""
    lut = np.arange(256, dtype=np.uint8)
    for source, dest in mapping.items():
        lut[lut == int(source)] = int(dest)
    return lut


def raster_round_trip(raster):
    """Check pixel centers, interpolation offsets, field of view and tracked rigid geometry."""
    rows, cols = np.nonzero(raster.valid)
    image_mm = raster.prediction(rows, cols)
    raw_pixels = image_mm / raster.spacing + [raster.y0, raster.x0]
    np.testing.assert_allclose(
        raw_pixels, raster.coords[:, rows, cols].T + [raster.y0, raster.x0], atol=1e-10
    )
    back = (image_mm-raster.offset*raster.spacing) / raster.scale
    local = np.column_stack((image_mm[:, 1], image_mm[:, 0],
                             np.zeros(len(rows)), np.ones(len(rows))))
    transformed = local @ raster.calibration.T
    recovered = transformed @ np.linalg.inv(raster.calibration).T
    roundtrip_px = float(np.abs(back-np.column_stack((rows, cols))).max())
    roundtrip_mm = float(np.abs(recovered-local).max())
    if roundtrip_px > 1e-6 or roundtrip_mm > 1e-6:
        raise ValueError("Frozen raster or calibration round trip failed")
    rotation = raster.calibration[:3, :3]
    return {
        "raw_shape": [1080, 1920],
        "roi": [raster.y0, raster.y1, raster.x0, raster.x1],
        "lattice": list(raster.valid.shape),
        "native_spacing_yx_mm": raster.spacing.tolist(),
        "valid_size_yx_mm": np.ptp(image_mm, axis=0).tolist(),
        "lattice_spacing_mm": raster.scale,
        "lattice_pad_fraction": float(1-raster.valid.mean()),
        "roundtrip_pixel_max": roundtrip_px,
        "calibration_roundtrip_mm_max": roundtrip_mm,
        "calibration_rotation_determinant": float(np.linalg.det(rotation)),
        "calibration_orthogonality_error": float(np.abs(rotation.T@rotation - np.eye(3)).max()),
    }
