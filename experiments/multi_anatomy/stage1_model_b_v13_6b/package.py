"""Verify and package the frozen V13.6-B calculations and exact-index exports."""

import argparse
import base64
import json
import re
from hashlib import sha256
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from experiments.multi_anatomy.stage1_model_b_v13_1.package_review import check, digest, sealed, sha256_stream


def verify_viewer(root, sid, row):
    pages={}
    for name in row["view_sha256"]:
        mode=Path(name).parts[0]
        script=re.search(r'<script id="dataset" type="application/json">(.*?)</script>',
                         (root/name).read_text(),re.S)
        scene=json.loads(script[1])[sid]
        pages[mode]=scene
        fused=scene["layers"]["A_fused"]
        for data,field in ((scene["vertexIndex"],"vertex_index_sha256"),(fused["xyz"],"xyz_sha256")):
            if sha256(base64.b64decode(data,validate=True)).hexdigest()!=row[field]:
                raise ValueError(f"Measured geometry or index payload changed in {name}")
    actor=pages["actor"]["v7"]
    if "offline" in actor or any("offline" in view for view in actor["views"].values()):
        raise ValueError(f"Evaluator data in actor viewer for {sid}")
    if "oracle_conditioned" not in pages["evaluator"]["v7"]["offline"]:
        raise ValueError(f"Missing evaluator Oracle overlay for {sid}")


def package(out):
    root=Path(__file__).resolve().parents[3]
    manifest=sealed(out/"review/review_manifest.json")
    check(out/"locked/configuration.json",manifest["locked_sha256"])
    if len(manifest["sessions"])!=13:
        raise ValueError("Expected the thirteen diagnostic review anatomies")
    for sid,row in manifest["sessions"].items():
        if not row["exact_index_exports_verified"]:
            raise ValueError("Missing exact-index measured map")
        for path,h in (row["maps_sha256"]|row["view_sha256"]).items():
            check(out/"review"/path,h)
        verify_viewer(out/"review",sid,row)
    for mode,name in (("actor","index_actor.html"),("evaluator","index.html")):
        check(out/"review"/mode/name,manifest["indexes"][mode])
    (out/"viewer_verification.txt").write_text(
        "Verified 13 actor and evaluator payload pairs against measured XYZ and vertex-index SHA-256. "
        "Actor payloads omit evaluator layers. Evaluator payloads include the exact Oracle masks.\n"
    )
    files={}
    for pattern in ("*.json","*.sha256","*.txt","*.csv","*.psv","fold-*.log","locked-*.log","review-*.log","tables-*.log","fold-*/**/*","locked/**/*","review/**/*"):
        for path in out.glob(pattern):
            if path.is_file() and not path.name.startswith("MODEL_B_V13_6B_REVIEW"):
                files[path.relative_to(out).as_posix()]=path
    for pattern in ("docs/research/PHASE1_MODEL_B_V13_6B*.md","experiments/multi_anatomy/stage1_model_b_v13_6b/*",
                    "workflows/multi_anatomy/stage1_landmark_v136b_*.py","tests/test_stage1_landmark_v136b.py",
                    "hpg/jobs/stage1_landmark_v136b_*.sbatch"):
        for path in root.glob(pattern):
            if path.is_file():
                files[path.relative_to(root).as_posix()]=path
    hashes={k:digest(v) for k,v in sorted(files.items())}
    final=out/"MODEL_B_V13_6B_REVIEW.zip"
    temp=final.with_suffix(".pending.zip")
    with ZipFile(temp,"w",ZIP_DEFLATED,compresslevel=3) as archive:
        for name,path in sorted(files.items()):
            archive.write(path,name)
        archive.writestr("SHA256SUMS","".join(f"{h}  {name}\n" for name,h in hashes.items()))
    with ZipFile(temp) as archive:
        for name,h in hashes.items():
            with archive.open(name) as stream:
                if sha256_stream(stream)!=h:
                    raise ValueError(f"Changed member {name}")
    temp.replace(final)
    checksum=digest(final)
    final.with_suffix(".zip.sha256").write_text(f"{checksum}  {final.name}\n")
    print(final,final.stat().st_size,len(hashes),checksum,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("out",type=Path)
    package(p.parse_args().out)
