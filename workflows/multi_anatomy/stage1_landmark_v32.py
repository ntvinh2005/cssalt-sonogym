"""Run V32 actors and evaluators in separate scheduler steps."""

import argparse
from pathlib import Path

from run_stage1_confirmation import file_sha256, read_json
from .stage1_landmark_v6_data import sealed
from .stage1_landmark_v26 import phase_cases,upstream
from .stage1_landmark_v81_data import receipt
from .stage1_landmark_v32_inventory import inventory_case
from .stage1_landmark_v32_oracle import score_case,summarize

PROTOCOL=Path("experiments/multi_anatomy/stage1_model_b_v32/protocol.json")


def main():
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path);p.add_argument("out",type=Path)
    p.add_argument("action",choices=("inventory","score","round1","nested","repair","repair-score","summary",
                                     "observation","features","check-actor-seals"))
    p.add_argument("--workers",type=int,default=1);p.add_argument("--shard",type=int,default=0)
    a=p.parse_args(); cfg=read_json(PROTOCOL)
    v17,plan=upstream(a.root)
    all_cases=phase_cases(plan,"held")
    if a.action in ("round1","summary"):
        stage="scores" if a.action=="round1" else "repair-scores"
        files=[a.out/stage/f/f"{s}.json" for f,s in all_cases]
        rows=[sealed(pth) for pth in files]
        summarize(a.out,rows,cfg,a.action)
        if a.action=="summary":
            from .stage1_landmark_v32_results import select_fallback,summary
            select_fallback(a.out,all_cases)
            summary(a.out,rows,cfg)
        if a.action=="round1":
            receipt(a.out/"round1_lock.json",{"protocol":file_sha256(PROTOCOL),
                     "scores":{r["case"]:file_sha256(f) for r,f in zip(rows,files,strict=True)}})
        return
    if a.action=="nested":
        from .stage1_landmark_v32_nested import nested
        nested(a.root,a.out,v17,plan,cfg)
        return
    if a.action=="check-actor-seals":
        from .stage1_landmark_v32_inventory import V30,eligibility
        from .stage1_landmark_v30 import original as original30
        last=a.out.parent/"sonogym-v30"
        for fold,sid in all_cases:
            for mode,source in V30.items():
                _,card,pool,_,archive_trace=original30(a.root,last,v17,plan,source,fold,sid,"held")
                actor=sealed(a.out/"inventory"/fold/sid/f"{mode}.json")
                receipt_rows=eligibility(card,pool,source,archive_trace)
                for row in actor["records"][1:]:
                    q=receipt_rows[int(row["id"])]
                    assert (row["eligible"],row["is_S2"])==(q["P2_eligible"],q["is_S2"])
        print("Actor-only eligibility reproduces 132 sealed route records",flush=True)
        return
    if a.action=="features":
        from .stage1_landmark_v32_observation import aggregate
        aggregate(a.out,all_cases)
        return
    for f,s in all_cases[a.shard::a.workers]:
        args=(a.root,a.out,v17,plan,f,s)
        if a.action=="inventory":
            inventory_case(*args)
        elif a.action in ("score","repair-score"):
            score_case(*args,cfg,repairs=a.action=="repair-score")
        elif a.action=="repair":
            from .stage1_landmark_v32_repair import repair_case
            repair_case(*args,cfg)
        else:
            from .stage1_landmark_v32_observation import observations
            observations(*args,cfg)


if __name__=="__main__":
    main()
