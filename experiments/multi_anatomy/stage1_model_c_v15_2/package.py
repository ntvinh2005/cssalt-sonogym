"""Write and read back the V15.2 review archive."""

import argparse
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from run_stage1_confirmation import file_sha256
from workflows.multi_anatomy.stage1_landmark_v6_data import sealed


def package(out):
    e = sealed(out/"evaluator.json")
    if len(e["cases"]) != 7:
        raise ValueError("The full held cohort was not scored")
    study = Path("experiments/multi_anatomy/stage1_model_c_v15_2")
    files = {str(study/"START_HERE.md"):"START_HERE.md"}
    for pattern in ("docs/research/PHASE1_MODEL_B_V15_2_*",str(study/"*.py"),
                    str(study/"*.sbatch"),str(study/"protocol.json"),
                    "workflows/multi_anatomy/stage1_transition_v152_*.py",
                    "tests/test_stage1_transition_v152.py"):
        files.update({str(p):str(p) for p in Path().glob(pattern)})
    for pattern in ("*.json","*.sha256","*.csv","*.txt","*.psv","*.log","logs/*.log",
                    "public/*.json","public/*.sha256","models/**/*","predictions/**/*",
                    "annotations/**/*","actor/**/*","review/**/*"):
        files.update({str(p):str(p.relative_to(out)) for p in out.glob(pattern)
                      if p.is_file() and not p.name.startswith("MODEL_B_V15_2_REVIEW")})
    ordered = sorted(files,key=files.get)
    inventory = "".join(f"{file_sha256(Path(p))}  {files[p]}\n" for p in ordered)
    (out/"SHA256SUMS").write_text(inventory)
    final = out/"MODEL_B_V15_2_REVIEW.zip"
    tmp = final.with_suffix(".tmp")
    with ZipFile(tmp,"w",ZIP_DEFLATED,compresslevel=3) as archive:
        archive.write(out/"SHA256SUMS","SHA256SUMS")
        for p in ordered:
            archive.write(p,files[p])
    with ZipFile(tmp) as archive:
        if archive.testzip() is not None or len(archive.namelist())!=len(ordered)+1:
            raise ValueError("Review zip failed readback")
    tmp.replace(final)
    value = file_sha256(final)
    final.with_suffix(".zip.sha256").write_text(f"{value}  {final.name}\n")
    print(value, final, len(ordered)+1)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out",type=Path)
    package(p.parse_args().out)
