"""Transfer the sealed V27 generator to V26 J-Long/S1."""

import argparse
from pathlib import Path

from run_stage1_confirmation import file_sha256, read_json
from .stage1_landmark_v6_data import check, sealed
from .stage1_landmark_v26 import phase_cases, upstream
from .stage1_landmark_v27 import PROTOCOL as V27, actor
from .stage1_landmark_v27_evaluate import baseline_case, score

PROTOCOL = Path("experiments/multi_anatomy/stage1_model_b_v28/protocol.json")
MODEL = "JLong"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--workers",type=int,default=1)
    p.add_argument("--shard",type=int,default=0)
    a=p.parse_args()
    _,plan = upstream(a.root)
    cfg = read_json(V27)
    frozen = sealed(a.out/"run_lock.json")
    for path,digest in frozen["capacity_code"].items():
        check(Path(path),digest)
    if file_sha256(V27)!=frozen["v27_protocol"] or cfg["initial_attempts"]!=read_json(PROTOCOL)["v27_attempts"]:
        raise ValueError("The transferred generator differs from the V27 budget")
    cases = phase_cases(plan,"held")
    for fold,sid in cases[a.shard::a.workers]:
        baseline_case(a.root,a.out,plan,MODEL,fold,sid,cfg)
        actor(a.root,a.out,plan,"held",MODEL,fold,sid,cfg,cfg["initial_attempts"])
        score(a.root,a.out,plan,"held",MODEL,fold,sid,cfg)


if __name__=="__main__":
    main()
