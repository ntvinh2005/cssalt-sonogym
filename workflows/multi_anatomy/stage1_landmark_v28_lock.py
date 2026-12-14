"""Seal V28 sources and upstream scientific inputs before each execution stage."""

import argparse
from pathlib import Path

from run_stage1_confirmation import file_sha256, read_json
from .stage1_landmark_v6_data import check, sealed
from .stage1_landmark_v81_data import receipt
from .stage1_landmark_v27 import PROTOCOL as V27
from .stage1_landmark_v28_capacity import PROTOCOL


def start(out):
    old = out.parent/"sonogym-v27"
    method = sealed(old/"method_lock.json")
    config = sealed(old/"protocol_lock.json")
    check(V27,config["files"][str(V27)])
    check(old/"protocol_lock.json",method["protocol"])
    if method["selector_eligible"] or any(r["attempts"]!=4 for r in method["attempts"].values()):
        raise ValueError("Unexpected upstream generator or fitting eligibility")
    workflow = Path("workflows/multi_anatomy")
    paths = [PROTOCOL,V27,*(workflow/f"stage1_landmark_{name}.py" for name in (
        "v160_graph","v164_actor","v27","v27_solver","v27_evaluate","v28_capacity"))]
    receipt(out/"run_lock.json",{
        "v27_protocol":file_sha256(V27),"v27_method":file_sha256(old/"method_lock.json"),
        "capacity_code":{str(f):file_sha256(f) for f in paths},
        "sources":{r:file_sha256(out.parent/r/"lineage.json") for r in ("sonogym-v26","sonogym-v27")},
        "fixed_budget":read_json(PROTOCOL)["v27_attempts"]})


def decisions(out):
    lock = sealed(out/"run_lock.json")
    for p,h in lock["capacity_code"].items():
        check(Path(p),h)
    code = [PROTOCOL,*[Path(f"workflows/multi_anatomy/stage1_landmark_v28_{k}.py")
                       for k in ("decisions","evidence","evaluate")]]
    receipt(out/"decision_lock.json",{"run":file_sha256(out/"run_lock.json"),
                                       "code":{str(p):file_sha256(p) for p in code},
                                       "learned_selector":False})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("out",type=Path)
    p.add_argument("stage",choices=("capacity","decisions"))
    a=p.parse_args()
    (start if a.stage=="capacity" else decisions)(a.out)
