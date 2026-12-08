"""Verify the source artifacts and load only the authorized measurements."""

import argparse
from pathlib import Path
from shutil import copyfile

from run_stage1_confirmation import file_sha256
from .stage1_landmark_v6_data import check, sealed
from .stage1_landmark_v81_data import receipt
from .stage1_landmark_v132_data import scenes

PROTOCOL = Path("experiments/multi_anatomy/stage1_model_b_v13_3/protocol.json")


def archive(root):
    return root/"stage1-model-b-v13-2-20261207"


def verify(root,out):
    old=archive(root)
    stamp=sealed(old/"source_manifest.json")
    for path,sha in stamp["sha256"].items():
        check(Path(path),sha)
    source=sealed(root/"stage1-model-b-v13-1-20261207"/"source_manifest.json")
    for path,sha in source["source_sha256"].items():
        check(Path(path),sha)
    lock=sealed(old/"selection.json")
    frozen=sealed(old/"actor_freeze.json")
    check(old/"selection.json",frozen["selection_sha256"])
    for key,sha in lock["inputs"].items():
        check(old/f"{key}.json",sha)
    if set(frozen["actors"])!=set(stamp["roles"]["calibration"]+stamp["roles"]["retrospective"]):
        raise ValueError("V13.2 prediction IDs disagree with the audited cohort")
    for sid,sha in frozen["actors"].items():
        check(old/"actor"/f"{sid}.json",sha)
    expected=("source_manifest","selection","actor_freeze","evaluator_repair","retrospective","evaluator_oracles",
              "observability_fitting","observability_calibration","observability_retrospective")
    paths=[old/f"{name}.json" for name in expected]
    for path in paths:
        sidecar=path.with_suffix(".sha256")
        check(path,sidecar.read_text().split()[0])
        if path.stem.startswith("observability"):
            copyfile(path,out/path.name)
            copyfile(sidecar,out/sidecar.name)
    receipt(out/"source_manifest.json",{"roles":stamp["roles"],"sha256":{str(p):file_sha256(p) for p in paths},
          "geometry":"V13.1 loader checks coordinates, vertex indices, V12 actor seals and inherited A0/J0 equality.",
          "R2_fitting":"Unavailable frozen memberships. Fitting relationship priors use J0.",
          "calibration_baseline":{k:lock[k] for k in ("arm","method","margin")},
          "previous_actor_seal":file_sha256(old/"actor_freeze.json")})
    print("Verified V12, V13, V13.1 and V13.2 artifact lineage",flush=True)


def archived_case(root,sid):
    old=archive(root)
    path=old/"actor"/f"{sid}.json"
    check(path,sealed(old/"actor_freeze.json")["actors"][sid])
    return sealed(path)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root",type=Path)
    cli.add_argument("out",type=Path)
    args=cli.parse_args()
    verify(args.root,args.out)
