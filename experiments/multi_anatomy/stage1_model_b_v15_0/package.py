"""Build and verify the downloadable observability and oracle review."""

import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess
import zipfile


def digest(stream):
    sha=hashlib.sha256()
    for block in iter(lambda: stream.read(1<<20),b""):
        sha.update(block)
    return sha.hexdigest()


def sha256(path):
    with path.open("rb") as stream:
        return digest(stream)


def package(out):
    code=Path("experiments/multi_anatomy/stage1_model_b_v15_0")
    names=("PHASE1_MODEL_B_V15_0_REPORT.md","PHASE1_MODEL_B_V15_0_PER_ANATOMY.csv")
    sources=[Path("docs/research")/name for name in names]+[
        Path("docs/research/assets/v15_0_ultrasound_examples.png"),
        Path("workflows/multi_anatomy/stage1_landmark_v150.py"),
        Path("workflows/multi_anatomy/stage1_landmark_v150_oracle.py"),
        Path("tests/test_stage1_landmark_v150.py"),
        Path("hpg/jobs/multi_anatomy_stage1_cpu.sbatch"),
        *sorted(p for p in code.iterdir() if p.is_file())]
    entries={str(s):s for s in sources}
    entries["START_HERE.md"]=code/"START_HERE.md"
    for folder in ("review","observability","oracle","numbering_review","numbering_sensitivity","logs"):
        entries.update({str(p.relative_to(out)):p for p in sorted((out/folder).rglob("*")) if p.is_file()})
    for p in sorted(out.glob("*.log")):
        entries[p.name]=p
    for name in ("observability_summary.json","observability_summary.sha256","oracle_results.json",
                 "oracle_results.sha256","development_freeze.json","development_freeze.sha256",
                 "regression.txt","slurm.psv","per_anatomy.csv","visual_review.json"):
        entries[name]=out/name
    review=(out/"review/index.html").read_text()
    for href in re.findall(r'href="([^"]+)"',review):
        if not (out/"review"/href).is_file():
            raise ValueError(f"Missing review link {href}")
    cards=list((out/"observability").glob("*/inventory.json"))
    if len(cards)!=44 or len((out/"per_anatomy.csv").read_text().splitlines())!=45:
        raise ValueError("Missing anatomy rows")
    manifest=out/"provenance.json"
    commit=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip()
    manifest.write_text(json.dumps({"commit":commit,"base":"aaf4b5e58d3ca3f95e826a746c81ae258ae21eb6",
        "inventory_jobs":[54780176,54780447],"oracle_jobs":[54780704,54780844],
        "inventory_cards":{p.parent.name:sha256(p) for p in sorted(cards)},
        "source_files":{str(p):sha256(p) for p in sources}},indent=2,sort_keys=True)+"\n")
    entries[manifest.name]=manifest
    checksums={name:sha256(src) for name,src in entries.items()}
    inventory=out/"SHA256SUMS"
    inventory.write_text("".join(f"{v}  {k}\n" for k,v in sorted(checksums.items())))
    entries[inventory.name]=inventory
    target=out/"MODEL_B_V15_0_REVIEW.zip"
    with zipfile.ZipFile(target,"w",compression=zipfile.ZIP_DEFLATED,compresslevel=3) as bundle:
        for name,p in sorted(entries.items()):
            bundle.write(p,name)
    with zipfile.ZipFile(target) as bundle:
        if set(bundle.namelist())!=set(entries):
            raise ValueError("Review package file list does not match")
        for name,expected in checksums.items():
            with bundle.open(name) as data:
                if digest(data)!=expected:
                    raise ValueError(f"Archive round-trip differs for {name}")
    checksum=sha256(target)
    target.with_suffix(".zip.sha256").write_text(f"{checksum}  {target.name}\n")
    print(target, target.stat().st_size, len(entries), checksum)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("out",type=Path)
    package(p.parse_args().out)
