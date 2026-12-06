"""Verify every measured cluster export and package the audited V8 review."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import re
import subprocess
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np

from run_stage1_confirmation import file_sha256
from .stage1_landmark_v6_data import check, sealed
from .stage1_landmark_v8_review import HTML, PLY, NAMES

RECEIPTS=("baseline_clustering","calibration","predictions","evaluation","reference_accounting","measured_regression")


def verify_map(base, source, row):
    meta=sealed(base/"anonymous_clusters.json")
    digest=row["cloud_sha256"]
    assert digest==meta["cloud_sha256"]
    check(source,digest)
    for filename,expected in meta["file_sha256"].items():
        check(base/filename,expected)
    with np.load(source,allow_pickle=False) as z:
        xyz=z["xyz_mm"]
    index=np.arange(len(xyz))
    assert meta["vertices"]==len(index)
    with np.load(base/"cluster_map.npz",allow_pickle=False) as z:
        np.testing.assert_array_equal(z["xyz_mm"],xyz)
        np.testing.assert_array_equal(z["vertex_index"],index)
        cluster=z["cluster"]
        np.testing.assert_array_equal(np.flatnonzero(z["status"]=="unresolved"),meta["unresolved_vertices"])
        np.testing.assert_array_equal(np.flatnonzero(z["status"]=="sacrum"),meta["sacrum_vertices"])
        assert meta["identity_index"]=={q["identity"]:q["id"] for q in meta["clusters"]}
        for q in meta["clusters"]:
            at=np.asarray(q["vertices"],dtype=int)
            np.testing.assert_array_equal(np.flatnonzero(cluster==q["id"]),at)
            assert np.all(z["identity"][at]==q["identity"])
        _,binary=(base/"cluster_map.ply").read_bytes().split(b"end_header\n",1)
        data=np.frombuffer(binary,dtype=PLY)
        np.testing.assert_array_equal(np.column_stack([data[k] for k in ("x","y","z")]),xyz)
        np.testing.assert_array_equal(data["vertex_index"],index)
        for name in ("cluster","semantic","side"):
            np.testing.assert_array_equal(data[name],z[name])
        with (base/"cluster_map.csv").open(newline="") as stream:
            rows=list(csv.DictReader(stream))
        np.testing.assert_array_equal([int(q["vertex_index"]) for q in rows],index)
        np.testing.assert_array_equal([[float(q[k]) for k in ("x_mm","y_mm","z_mm")] for q in rows],xyz)
        np.testing.assert_array_equal([int(q["cluster_index"]) for q in rows],cluster)
        np.testing.assert_array_equal([q["identity"] for q in rows],z["identity"])
        np.testing.assert_array_equal([q["semantic"] for q in rows],np.asarray(NAMES)[z["semantic"]])
    return len(xyz)


def package(source,v6,out):
    for key in RECEIPTS:
        sealed(out/(key+".json"))
    native=json.loads((out/"viewer_test.json").read_text())
    assert all(native[k] is True for k in ("native_browser_webgl","evaluator","rotation","pan","zoom"))
    assert native["actor"]["scenes"]==10 and native["actor"]["selectedLabels"]>0
    test=(out/"regression.txt").read_text().strip()
    assert "Ran 46 tests" in test and test.endswith("OK")
    dataset=sealed(v6/"dataset.json")["sessions"]
    selected={sid:r for sid,r in dataset.items() if r["role"] in ("training","calibration","evaluation")}
    for filename in HTML:
        check(out/filename,native["html_sha256"][filename])
        tag=re.search(r'<script id="dataset" type="application/json">(.*?)</script>',(out/filename).read_text(),re.S)
        scenes=json.loads(tag[1])
        assert set(scenes)==set(selected)
        for sid,q in scenes.items():
            assert set(q["layers"])=={"A_fused"}
            if filename==HTML[0]:
                assert "offline" not in q["v7"]
                for m in q["v7"]["views"].values():
                    assert "offline" not in m
                    assert all("reference" not in c and not re.match(r"L[1-5]_",c["identity"]) for c in m["regions"])
            else:
                assert "offline" in q["v7"]
    counts={sid:verify_map(out/"maps"/sid,source/"actor"/sid/"A_fused.npz",row) for sid,row in selected.items()}
    assert len(counts)==10 and sum(counts.values())==107125
    (out/"export_verification.json").write_text(json.dumps({
        "sessions":counts,"measured_vertices":sum(counts.values()),"physically_separate_actor":True,
        "exact_coordinates_and_indices":["CSV","NPZ","PLY"],"browser":native},indent=2)+"\n")
    (out/"implementation_commit.txt").write_text(subprocess.check_output(["git","rev-parse","HEAD"],text=True))
    payload=set((out/"maps").rglob("*"))
    payload.update(out.glob("*.png"))
    payload.update(out/pr for pr in (*HTML,"START_HERE.md","implementation_commit.txt","regression.txt",
                                    "viewer_test.json","export_verification.json","slurm_accounting.psv"))
    payload.update(out/(k+s) for k in RECEIPTS for s in (".json",".sha256"))
    files={p.relative_to(out).as_posix():p for p in payload if not p.is_dir()}
    report=Path("docs/research/PHASE1_MODEL_B_V8_REPORT.md")
    configs=Path("experiments/multi_anatomy/stage1_model_b_v8")
    files[report.name]=report
    files.update({f"protocol/{p.name}":p for p in configs.glob("*.json")})
    hashes={name:file_sha256(p) for name,p in sorted(files.items())}
    dst=out/"MODEL_B_V8_REVIEW.zip"
    partial=dst.with_suffix(".tmp")
    with ZipFile(partial,"w",ZIP_DEFLATED) as z:
        for name,p in sorted(files.items()):
            z.write(p,name)
        z.writestr("SHA256SUMS","".join(f"{digest}  {name}\n" for name,digest in hashes.items()))
    with ZipFile(partial) as z:
        assert z.testzip() is None
        for name,expected in hashes.items():
            assert hashlib.sha256(z.read(name)).hexdigest()==expected
    partial.replace(dst)
    digest=file_sha256(dst)
    dst.with_suffix(".zip.sha256").write_text(f"{digest}  {dst.name}\n")
    print(f"Verified {len(files)} files, {sum(counts.values())} measured vertices")
    print(digest,dst)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for k in ("source","v6","out"):
        parser.add_argument(k,type=Path)
    a=parser.parse_args()
    package(a.source,a.v6,a.out)
