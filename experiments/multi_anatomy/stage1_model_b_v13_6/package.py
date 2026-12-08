"""Verify and package the frozen V13.6 calculations and exact-index exports."""

import argparse
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from experiments.multi_anatomy.stage1_model_b_v13_1.package_review import check, digest, sealed, sha256_stream


def package(out):
    root=Path(__file__).resolve().parents[3]
    manifest=sealed(out/"review/review_manifest.json")
    check(out/"locked/configuration.json",manifest["locked_sha256"])
    if len(manifest["sessions"])!=44:
        raise ValueError("Expected all 44 authorized measured anatomies")
    for row in manifest["sessions"].values():
        if not row["exact_index_exports_verified"]:
            raise ValueError("Missing exact-index measured map")
        for path,h in (row["maps_sha256"]|row["view_sha256"]).items():
            check(out/"review"/path,h)
    for mode,name in (("actor","index_actor.html"),("evaluator","index.html")):
        check(out/"review"/mode/name,manifest["indexes"][mode])
    files={}
    for pattern in ("*.json","*.sha256","*.txt","*.csv","*.psv","frozen-*.log","ranked-*.log","historical-*.log",
                    "trace-*.log","gate-*.log","review-*.log","frozen/**/*","retrained/**/*","locked/**/*","review/**/*"):
        for path in out.glob(pattern):
            if path.is_file() and not path.name.startswith("MODEL_B_V13_6_REVIEW"):
                files[path.relative_to(out).as_posix()]=path
    for pattern in ("docs/research/PHASE1_MODEL_B_V13_6*.md","experiments/multi_anatomy/stage1_model_b_v13_6/*",
                    "workflows/multi_anatomy/stage1_landmark_v136_*.py","tests/test_stage1_landmark_v136.py",
                    "hpg/jobs/stage1_landmark_v136_*.sbatch"):
        for path in root.glob(pattern):
            if path.is_file():
                files[path.relative_to(root).as_posix()]=path
    hashes={k:digest(v) for k,v in sorted(files.items())}
    final=out/"MODEL_B_V13_6_REVIEW.zip"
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
