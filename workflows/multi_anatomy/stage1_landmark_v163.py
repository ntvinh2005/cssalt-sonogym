"""Run the preregistered V16.3 structural replay and constrained solver study."""

import argparse
from pathlib import Path

from run_stage1_confirmation import file_sha256, read_json
from .stage1_landmark_v6_data import sealed
from .stage1_landmark_v81_data import receipt
from .stage1_landmark_v151 import STAGES
from .stage1_landmark_v162_reproduce import lock
from .stage1_landmark_v163_reproduce import replay

SPEC = Path("experiments/multi_anatomy/stage1_model_b_v16_3/protocol.json")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("action", choices=("protocol", "replay", "lock-replay", "fitting", "lock-fitting", "predict",
                                           "seal-development", "evaluate", "decide", "seal-historical"))
    parser.add_argument("--stage", choices=STAGES)
    args = parser.parse_args()
    plan = read_json(SPEC)
    out = args.out
    if args.action == "protocol" and not (out/"protocol.json").exists():
        receipt(out/"protocol.json", plan)
    if sealed(out/"protocol.json") != plan:
        raise ValueError("Protocol differs from sealed settings")
    if args.action == "replay":
        replay(args.root, out, args.stage)
    elif args.action == "lock-replay":
        lock(out)
        audit = {stage: file_sha256(out/"structural_audit"/f"{stage}.json") for stage in STAGES}
        receipt(out/"baseline_lock.json", {"audit": audit, "domain": file_sha256(out/"reproduction_lock.json")})
    elif args.action != "protocol":
        from .stage1_landmark_v163_study import dispatch
        dispatch(args, plan)


if __name__ == "__main__":
    main()
