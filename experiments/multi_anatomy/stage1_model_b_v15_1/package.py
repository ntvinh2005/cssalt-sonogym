"""Package the report, verification traces, and measured map review."""

import argparse
import json
from pathlib import Path
import subprocess
import zipfile

from experiments.multi_anatomy.stage1_model_b_v15_0.package import digest, sha256


def package(out):
    experiment=Path("experiments/multi_anatomy/stage1_model_b_v15_1")
    sources=[Path("docs/research/PHASE1_MODEL_B_V15_1_REPORT.md"),
             Path("docs/research/PHASE1_MODEL_B_V15_1_PER_ANATOMY.csv"),
             *sorted(Path("docs/research/assets").glob("v15_1_*.png")),
             Path("workflows/multi_anatomy/stage1_landmark_v151.py"),
             Path("tests/test_stage1_landmark_v151.py"),
             Path("hpg/jobs/multi_anatomy_stage1_cpu.sbatch"),
             *sorted(p for p in experiment.iterdir() if p.is_file())]
    entries={str(p):p for p in sources}
    entries["START_HERE.md"]=experiment/"START_HERE.md"
    for folder in ("reproduction","selection","evaluator","review","logs"):
        entries.update({str(p.relative_to(out)):p for p in sorted((out/folder).rglob("*")) if p.is_file()})
    for name in ("protocol.json","reproduction.json","reproduction.sha256","selection_freeze.json",
                 "selection_freeze.sha256","comparisons.json","comparisons.sha256","cohort_metrics.csv",
                 "per_anatomy.csv","nominal_per_anatomy.csv","replacement_explanations.json",
                 "replacement_explanations.sha256","slurm.psv","regression.txt"):
        entries[name]=out/name
    manifest=out/"provenance.json"
    manifest.write_text(json.dumps({"commit":subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
        "base":"f5009c10ff08bf80fa685906d0fbb9e4d0cbfe42","source":"stage1-model-b-v15-0-20261209",
        "source_files":{str(p):sha256(p) for p in sources},
        "design_sha256":sha256(out/"protocol.json"),"selection_sha256":sha256(out/"selection_freeze.json")},
        indent=2,sort_keys=True)+"\n")
    entries[manifest.name]=manifest
    inventory=out/"SHA256SUMS"
    checksums={name:sha256(p) for name,p in entries.items()}
    inventory.write_text("".join(f"{v}  {k}\n" for k,v in sorted(checksums.items())))
    entries[inventory.name]=inventory
    target=out/"MODEL_B_V15_1_REVIEW.zip"
    with zipfile.ZipFile(target,"w",compression=zipfile.ZIP_DEFLATED,compresslevel=3) as bundle:
        for name,path in sorted(entries.items()):
            bundle.write(path,name)
    with zipfile.ZipFile(target) as bundle:
        if set(bundle.namelist())!=set(entries):
            raise ValueError("Review package file list differs")
        for name,value in checksums.items():
            with bundle.open(name) as stream:
                if digest(stream)!=value:
                    raise ValueError(f"Review package digest differs for {name}")
    checksum=sha256(target)
    target.with_suffix(".zip.sha256").write_text(f"{checksum}  {target.name}\n")
    print(target,len(entries),target.stat().st_size,checksum)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("out",type=Path)
    package(p.parse_args().out)
