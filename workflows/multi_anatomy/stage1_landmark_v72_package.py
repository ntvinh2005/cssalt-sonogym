"""Verify the measured map exports and package the V7.2 review."""

import argparse
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path
import re
import subprocess
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np


HTML = ("anatomical_spine_map_actor.html", "anatomical_spine_map.html")
RECEIPTS = ("controls", "calibration", "predictions", "evaluation")
PLY = np.dtype([("x", "<f8"), ("y", "<f8"), ("z", "<f8"), ("r", "u1"),
                ("g", "u1"), ("b", "u1"), ("index", "<u4"), ("level", "u1"),
                ("part", "i1"), ("side", "i1"), ("relative", "<u2")])


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_seal(path):
    assert path.with_suffix(".sha256").read_text().split()[0] == sha(path)


def verify_map(source, expected, root):
    manifest = root / "anatomical_regions.json"
    verify_seal(manifest)
    meta = json.loads(manifest.read_text())
    cloud = source / "actor" / root.name / "A_fused.npz"
    assert sha(cloud) == expected == meta["original_cloud_sha256"]
    for name, digest in meta["files_sha256"].items():
        assert sha(root / name) == digest
    with np.load(cloud) as z:
        xyz = z["xyz_mm"]
    index = np.arange(len(xyz))
    assert len(index) == meta["point_count"]
    groups = defaultdict(list)
    for i, region in enumerate(meta["regions"]):
        groups[region["identity"]].append(i)
    assert dict(groups) == meta["identity_index"]
    assert meta["sequence_trace"]["initial_positions_mm"] or not meta["relative_positions_mm"]
    rows = root / "anatomical_map.csv"
    with rows.open(newline="") as stream, np.load(root / "anatomical_map.npz") as z:
        np.testing.assert_array_equal(z["xyz_mm"], xyz)
        np.testing.assert_array_equal(z["vertex_index"], index)
        columns = np.array([[int(q["vertex_index"]), float(q["x_mm"]), float(q["y_mm"]),
                             float(q["z_mm"]), int(q["relative_position"])] for q in csv.DictReader(stream)])
        np.testing.assert_array_equal(columns[:, 0], index)
        np.testing.assert_array_equal(columns[:, 1:4], xyz)
        np.testing.assert_array_equal(columns[:, 4], z["relative"])
        for i, region in enumerate(meta["regions"]):
            at = np.asarray(region["vertices"], dtype=int)
            np.testing.assert_array_equal(z["region_id"][at], i)
            np.testing.assert_array_equal(z["relative"][at], region["relative"])
            np.testing.assert_array_equal(z["level"][at], region["level"])
        _, data = (root / "anatomical_map.ply").read_bytes().split(b"end_header\n", 1)
        points = np.frombuffer(data, dtype=PLY)
        np.testing.assert_array_equal(np.column_stack([points[k] for k in ("x", "y", "z")]), xyz)
        np.testing.assert_array_equal(points["index"], index)
        for k, key in (("relative", "relative"), ("level", "level"), ("part", "part"), ("side", "side")):
            np.testing.assert_array_equal(points[k], z[key])
    return len(index)


def package(source, v6, out, *, version="7_2", regression_count=24, receipts=RECEIPTS):
    report=Path(f"docs/research/PHASE1_MODEL_B_V{version}_REPORT.md")
    config=Path(f"experiments/multi_anatomy/stage1_model_b_v{version}")
    for name in receipts:
        verify_seal(out / (name + ".json"))
    tests=(out / "regression.txt").read_text().strip()
    assert f"Ran {regression_count} tests" in tests and tests.endswith("OK")
    native = json.loads((out / "viewer_test.json").read_text())
    assert all(native[k] is True for k in ("native_browser_webgl", "rotation", "pan", "zoom", "evaluator"))
    data = {}
    for name in HTML:
        assert sha(out / name) == native["html_sha256"][name]
        payload = re.search(r'<script id="dataset" type="application/json">(.*?)</script>',
                            (out / name).read_text(), re.S)
        data[name] = json.loads(payload[1])
    dataset = v6 / "dataset.json"
    verify_seal(dataset)
    rows = json.loads(dataset.read_text())["sessions"]
    include = {sid for sid, q in rows.items() if q["role"] in {"training", "calibration", "evaluation"}}
    assert len(include) == native["actor"]["scenes"] == 10
    assert include == set(data[HTML[0]]) == set(data[HTML[1]])
    counts = {}
    for sid in sorted(include):
        actor = data[HTML[0]][sid]
        assert "offline" not in actor["v7"] and "CT_ref" not in actor["layers"]
        assert all("reference" not in q for q in actor["v7"]["regions"])
        assert "offline" in data[HTML[1]][sid]["v7"]
        counts[sid] = verify_map(source, rows[sid]["cloud_sha256"], out / "maps" / sid)
        assert actor["layers"]["A_fused"]["count"] == counts[sid]
    assert sum(counts.values()) == 107125
    result = {"measured_vertices": sum(counts.values()), "sessions": counts,
              "exact_xyz_and_indices_in_csv_npz_ply": True, "isolated_actor": True,
              "browser": native}
    (out / "export_verification.json").write_text(json.dumps(result, indent=2) + "\n")
    (out / "implementation_commit.txt").write_text(subprocess.check_output(["git", "rev-parse", "HEAD"], text=True))
    payload = set((out / "maps").rglob("*"))
    payload.update(out.glob("s*_*.png"))
    payload.update(out / name for name in (*HTML, "viewer_test.json", "native_webgl_review.png", "regression.txt",
                   "START_HERE.md", "implementation_commit.txt", "export_verification.json", "slurm_accounting.psv"))
    payload.update(out / (name + suffix) for name in receipts for suffix in (".json", ".sha256"))
    files = {p.relative_to(out).as_posix(): p for p in payload if not p.is_dir()}
    files[report.name] = report
    files.update({p.name: p for p in (config / "protocol.json", config / "outcome.json")})
    checksum = {name: sha(p) for name, p in sorted(files.items())}
    zip_path = out / f"MODEL_B_V{version}_REVIEW.zip"
    temp = zip_path.with_suffix(".tmp")
    with ZipFile(temp, "w", ZIP_DEFLATED) as z:
        for name, p in sorted(files.items()):
            z.write(p, name)
        z.writestr("SHA256SUMS", "".join(f"{digest}  {name}\n" for name, digest in checksum.items()))
    with ZipFile(temp) as z:
        assert z.testzip() is None
        for name, digest in checksum.items():
            assert hashlib.sha256(z.read(name)).hexdigest() == digest
    temp.replace(zip_path)
    digest = sha(zip_path)
    zip_path.with_suffix(".zip.sha256").write_text(f"{digest}  {zip_path.name}\n")
    print(f"Verified {len(files)} files and {sum(counts.values())} measured vertices")
    print(digest, zip_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "v6", "out"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    package(args.source, args.v6, args.out)
