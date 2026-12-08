"""Validate parent disjointness and summarize severity and statistical weight."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from workflows.multi_anatomy.stage1_landmark_v6_data import sealed
from workflows.multi_anatomy.stage1_landmark_v81_data import receipt


def inspect(path):
    v=sealed(path)
    parents=set(v["parent_fit"])
    variants=v["variants"]
    seen=set()
    counts=defaultdict(Counter)
    geometry=[]
    residual=[]
    for row in variants:
        if row["parent"] not in parents or row["parent"] in v["parent_validation"] or row["role"]!="fit":
            raise ValueError("A held parent or stress observation was present in a fitting receipt")
        key=(row["parent"],row["seed"])
        if key in seen:
            raise ValueError("A synthetic seed was reused by the same parent")
        seen.add(key)
        for budget in v["settings"]["budgets"]:
            if row["index"]<budget:
                counts[budget][row["kind"]]+=1
        operations=row["operations"]
        if row["kind"]=="geometry":
            geometry.extend(operations["geometry"]["track_steps_mm"].values())
        if "anchor_error" in operations:
            residual.append(operations["anchor_error"]["mm"])
    for scores in v["heads"].values():
        for head in scores.values():
            if not set(head["parents"])<=parents:
                raise ValueError("A ranker contains a validation parent")
            for parts in head["parents"].values():
                if abs(sum(r["weight"] for r in parts.values())-1)>1e-10:
                    raise ValueError("Parent ranker weights do not sum to one")
    quantile=lambda x:np.quantile(x,[.05,.5,.95]).tolist() if x else None
    prior=v["priors"]["0"]["prior"]
    return {"scope":v["scope"],"parents":len(parents),"counts":counts,
            "spacing_draws_mm_quantiles":quantile(geometry),"anchor_error_mm_quantiles":quantile(residual),
            "spacing_scale_change":{k:q["prior"]["spacing_scale"]-prior["spacing_scale"]
                for k,q in v["priors"].items() if k!="0"},
            "gap_mm_change":{k:q["prior"]["gap"]-prior["gap"] for k,q in v["priors"].items() if k!="0"},
            "independent_parent_count":{k:q["parent_count"] for k,q in v["priors_audit"].items()}}


def aggregate(out):
    rows={str(p.relative_to(out)):inspect(p) for p in sorted(out.glob("fold-*/*/*/train.json"))}
    if len(rows)!=32:
        raise ValueError("Expected the full four-outer, three-inner cohort on both inputs")
    late=out/"locked/refit/train.json"
    if late.is_file():
        rows[str(late.relative_to(out))]=inspect(late)
    held=sealed(out/"synthetic_stress.json")["cases"]
    for sid, arms in held.items():
        for tag_rows in arms.values():
            for row in tag_rows.values():
                v=row["manifest"]
                if v["parent"]!=sid or v["role"]!="stress":
                    raise ValueError("The synthetic stress receipt differs from the held parent")
    receipt(out/"descendant_audit.json",{"fitting":rows,"stress_parent_count":len(held)})
    print("Verified fitting and stress ancestry",len(rows),len(held),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("out",type=Path)
    aggregate(p.parse_args().out)
