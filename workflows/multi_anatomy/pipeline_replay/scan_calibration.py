"""Export display calibration from the sealed public scan records."""

from hashlib import sha256
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from numpy.lib import format


def digest(path):
    result = sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(chunk)
    return result.hexdigest()


def shape(path):
    with ZipFile(path) as archive, archive.open("ultrasound.npy") as stream:
        version = format.read_magic(stream)
        reader = {(1, 0): format.read_array_header_1_0, (2, 0): format.read_array_header_2_0}
        return reader[version](stream)[0]


def calibration(root, viewer):
    receipt = root / "stage1-model-b-v16-1-20261210" / "scan_archive.json"
    if digest(receipt) != receipt.with_suffix(".sha256").read_text().split()[0]:
        raise ValueError("Public scan catalog seal differs")
    scans = json.loads(receipt.read_text())
    calibrations = set()
    n = 0
    for sid, scan in sorted(scans.items()):
        public = Path(scan["public"])
        folder = viewer / "cases" / sid
        provenance = json.loads((folder / "provenance.json").read_text())
        raw_meta = public / "frames.jsonl"
        if digest(raw_meta) != provenance["sha256"]["frames"]:
            raise ValueError(f"{sid}: public frame receipt differs")
        rows = [json.loads(line) for line in raw_meta.read_text().splitlines()]
        count, height, width = shape(public / "ultrasound.npz")
        if count != len(rows):
            raise ValueError(f"{sid}: archive dimensions do not match the frame receipt")
        replay = (folder / "case.js").read_text().strip()
        frames = json.loads(replay.removeprefix("window.SONO_CASE=").removesuffix(";"))["frames"]
        measured = [row for row in rows if "lane_id" in row]
        if len(measured) != len(frames) or len(frames) != provenance["frames"]:
            raise ValueError(f"{sid}: incomplete replay")
        for row, frame in zip(measured, frames, strict=True):
            if (row["frame_sequence"], row["raster_waypoint_id"], row["lane_id"]) != (
                frame["sequence"], frame["station"], frame["lane"]
            ):
                raise ValueError(f"{sid}: unsynchronized frame")
        # image[y,x] is projected from its sample center by interface_points_mm.
        spacing = np.asarray([row["pixel_resolution_mm"] for row in measured])
        rotation = np.asarray([row["actor_base_to_ee_rotation_columns"] for row in measured])
        contact = np.asarray([row["calibrated_contact_robot_base_mm"] for row in measured])
        origin = np.asarray([row["calibrated_image_origin_robot_base_mm"] for row in measured])
        axial = rotation[:, :, 2]
        lateral = rotation[:, :, 0]
        offset = np.einsum("ij,ij->i", origin - contact, axial)
        np.testing.assert_allclose(origin - contact, offset[:, None] * axial, atol=1e-6, rtol=0)
        cols = np.array([0, width - 1, width - 1, 0]) - width // 2
        depth = np.array([0, 0, height - 1, height - 1])
        plane = origin[:, None, :] + (spacing[:, None] * cols)[:, :, None] * lateral[:, None, :]
        plane += (spacing[:, None] * depth)[:, :, None] * axial[:, None, :]
        np.testing.assert_allclose(plane, [frame["plane"] for frame in frames], atol=1e-6, rtol=0)
        calibrations.update((width, height, float(s), round(float(o), 6)) for s, o in zip(spacing, offset))
        n += len(frames)
    if len(calibrations) != 1 or len(scans) != 44 or n != 37405:
        raise ValueError("The frozen replay requires one verified calibration across its 44 cases")
    width, height, spacing, origin = calibrations.pop()
    data = {"width": width, "height": height, "lateralSpacingMm": spacing, "axialSpacingMm": spacing,
            "firstRowDepthMm": origin, "depthReference": "Calibrated probe contact",
            "cases": len(scans), "frames": n, "scanCatalogSha256": digest(receipt)}
    (viewer / "scan-calibration.js").write_text("window.SONO_SCAN_CALIBRATION=" + json.dumps(data) + ";\n")
    print(json.dumps(data), flush=True)


if __name__ == "__main__":
    import sys
    calibration(*(Path(arg) for arg in sys.argv[1:]))
