"""Package the verified numerical review without duplicating raw upstream measurements."""

import argparse
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from experiments.multi_anatomy.stage1_model_b_v13_1.package_review import check, digest, sealed, sha256_stream


def package(out):
    review=out/"review"
    manifest=sealed(review/"review_manifest.json")
    check(out/"locked/configuration.json",manifest["locked_sha256"])
    roles=sealed(out/"inventory.json")["groups"]
    expected=set(sum(roles.values(),[]))
    if set(manifest["sessions"])!=expected:
        raise ValueError("Measured review differs from the authorized 44 anatomies")
    for mode, filename in (("actor","index_actor.html"),("evaluator","index.html")):
        check(review/mode/filename,manifest["indexes"][mode])
    for row in manifest["sessions"].values():
        if not row["exact_index_exports_verified"]:
            raise ValueError("An exact measured map is unverified")
        for path,stamp in (row["maps_sha256"]|row["view_sha256"]).items():
            check(review/path,stamp)
    inventory={}
    for pattern in ("*.json","*.sha256","*.txt","*.log","*.psv","*.csv","replay/results.*",
                    "replay/actor_freeze.*","input/*/source.*","fold-*/**/*","locked/**/*","review/**/*"):
        for path in out.glob(pattern):
            if path.is_file() and path.suffix not in (".zip",".pyc"):
                inventory[path.relative_to(out).as_posix()]=path
    work=Path(__file__).resolve().parents[3]
    reports=work/"docs/research"
    for path in reports.glob("PHASE1_MODEL_B_V13_4B*.md"):
        inventory[path.name]=path
    if "PHASE1_MODEL_B_V13_4B_REPORT.md" not in inventory:
        raise ValueError("The scientific report is required")
    for folder,pattern in ((work/"workflows/multi_anatomy","stage1_landmark_v134b_*.py"),
                           (work/"tests","test_stage1_landmark_v134b*.py"),
                           (work/"hpg/jobs","stage1_landmark_v134b_*.sbatch"),
                           (Path(__file__).parent,"*")):
        for path in folder.glob(pattern):
            if path.is_file():
                inventory[path.resolve().relative_to(work).as_posix()]=path
    stamps={name:digest(path) for name,path in sorted(inventory.items())}
    final=out/"MODEL_B_V13_4B_REVIEW.zip"
    pending=final.with_suffix(".pending.zip")
    with ZipFile(pending,"w",ZIP_DEFLATED,compresslevel=3) as archive:
        for key,path in sorted(inventory.items()):
            archive.write(path,key)
        archive.writestr("SHA256SUMS","".join(f"{h}  {n}\n" for n,h in stamps.items()))
    with ZipFile(pending) as archive:
        for name, expected in stamps.items():
            with archive.open(name) as stream:
                if sha256_stream(stream)!=expected:
                    raise ValueError(f"ZIP member changed: {name}")
    pending.replace(final)
    checksum=digest(final)
    final.with_suffix(".zip.sha256").write_text(f"{checksum}  {final.name}\n")
    print(json.dumps({"zip":str(final),"bytes":final.stat().st_size,"sha256":checksum,
        "cases":len(manifest["sessions"]),"files":len(stamps)},sort_keys=True),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("out",type=Path)
    package(p.parse_args().out)
