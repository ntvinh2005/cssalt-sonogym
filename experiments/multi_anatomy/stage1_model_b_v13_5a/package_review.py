"""Verify and package sealed V13.5-A results, exact measured maps and reproducibility files."""

import argparse
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from experiments.multi_anatomy.stage1_model_b_v13_1.package_review import check, digest, sealed, sha256_stream


def package(out):
    root=Path(__file__).resolve().parents[3]
    manifest=sealed(out/"review"/"review_manifest.json")
    if len(manifest["sessions"])!=44:
        raise ValueError("Measured reviews must cover the complete authorized cohort")
    for row in manifest["sessions"].values():
        if not row["exact_index_exports_verified"]:
            raise ValueError("Exact measured review arrays are missing")
        for p,expected in (row["maps_sha256"]|row["view_sha256"]).items():
            check(out/"review"/p,expected)
    for mode,name in (("actor","index_actor.html"),("evaluator","index.html")):
        check(out/"review"/mode/name,manifest["indexes"][mode])
    files={}
    for pattern in ("*.json","*.sha256","*.txt","*.csv","*.png","*.psv","fold-*/*.log","fold-*.log","baseline-*.log",
                    "locked-*.log","review-*.log","extreme-*.log","tables-*.log","fold-*/**/*","locked/**/*","review/**/*"):
        for path in out.glob(pattern):
            if path.is_file() and not path.name.startswith("MODEL_B_V13_5A_REVIEW"):
                files[path.relative_to(out).as_posix()]=path
    for pattern in ("docs/research/PHASE1_MODEL_B_V13_5A*.md","experiments/multi_anatomy/stage1_model_b_v13_5a/*",
                    "workflows/multi_anatomy/stage1_landmark_v135a_*.py","tests/test_stage1_landmark_v135a.py",
                    "hpg/jobs/stage1_landmark_v135a_*.sbatch"):
        for path in root.glob(pattern):
            if path.is_file():
                files[path.relative_to(root).as_posix()]=path
    stamps={key:digest(path) for key,path in sorted(files.items())}
    final=out/"MODEL_B_V13_5A_REVIEW.zip"
    temporary=final.with_suffix(".pending.zip")
    with ZipFile(temporary,"w",ZIP_DEFLATED,compresslevel=3) as archive:
        for key,path in sorted(files.items()):
            archive.write(path,key)
        archive.writestr("SHA256SUMS","".join(f"{h}  {n}\n" for n,h in stamps.items()))
    with ZipFile(temporary) as archive:
        for name,h in stamps.items():
            with archive.open(name) as f:
                if sha256_stream(f)!=h:
                    raise ValueError(f"ZIP member changed: {name}")
    temporary.replace(final)
    checksum=digest(final)
    final.with_suffix(".zip.sha256").write_text(f"{checksum}  {final.name}\n")
    print(final,final.stat().st_size,len(stamps),checksum,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("out",type=Path)
    package(parser.parse_args().out)
