"""Verify the display-only release against the original replay and source raster."""

from pathlib import Path
import json
import sys

import numpy as np
from PIL import Image

from scan_calibration import digest


CASES = {"s0513": .50, "s0703": .32, "s1372": .76, "s1233": .48, "s0344": .61}


def verify(root, before, after):
    scientific_files = 0
    for line in (before / "SHA256SUMS").read_text().splitlines():
        expected, name = line.split("  ", 1)
        if not name.startswith(("cases/", "isaac-sim/")):
            continue
        if digest(after / name) != expected:
            raise ValueError(f"Scientific replay payload changed: {name}")
        scientific_files += 1
    for name in ("index-data.js", "audit.json", "fusion.js"):
        if digest(before / name) != digest(after / name):
            raise ValueError(f"Frozen catalog or reconstruction changed: {name}")
    scans = json.loads((root / "stage1-model-b-v16-1-20261210" / "scan_archive.json").read_text())
    for sid, fraction in CASES.items():
        folder = after / "cases" / sid
        data = json.loads((folder / "case.js").read_text().strip()
                          .removeprefix("window.SONO_CASE=").removesuffix(";"))
        path = Path(scans[sid]["public"]) / "ultrasound.npz"
        if digest(path) != json.loads((folder / "provenance.json").read_text())["sha256"]["ultrasound"]:
            raise ValueError(f"Archive hash differs: {sid}")
        with np.load(path, allow_pickle=False) as zipped:
            all_images = zipped["ultrasound"]
        for frame in (0, int(fraction*len(data["frames"])), len(data["frames"])-1):
            sheet, at = divmod(frame, data["perSheet"])
            x, y = (at % data["columns"])*150, (at // data["columns"])*200
            with Image.open(folder / f"scan-{sheet}.webp") as atlas:
                tile = np.asarray(atlas.convert("L").crop((x, y, x+150, y+200)))
            source = all_images[data["frames"][frame]["sequence"]]
            converted = np.rint(np.clip(source, 0., 16.)*(255./16.)).astype(np.uint8)
            np.testing.assert_array_equal(tile, converted)
        print(f"{sid}: initial, screenshot and final raster equal the archived 8-bit display conversion")
    print(f"{scientific_files} scientific replay files match the original SHA-256 inventory")


if __name__ == "__main__":
    verify(*(Path(arg) for arg in sys.argv[1:]))
