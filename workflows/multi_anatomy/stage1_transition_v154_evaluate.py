"""Evaluate the sealed anonymous-transition experiment and its detector gate."""

import argparse
from pathlib import Path

from run_stage1_confirmation import file_sha256
from .stage1_landmark_v6_data import sealed
from .stage1_landmark_v81_data import receipt
from .stage1_landmark_v151 import STAGES
from .stage1_landmark_v153_evaluate import evaluate
from .stage1_transition_v154_oracle import ARMS, SCENARIOS, V153


def points(record):
    return record["score"]["domains"]["target_semantic"]


def check_reference(root,out,stage):
    p=out/"evaluation"/"study"/f"{stage}.json"
    reference=root/V153/"evaluation"/"ideal"/p.name
    current,previous=sealed(p),sealed(reference)
    if current.keys()!=previous.keys():
        raise ValueError("Anatomy scope differs from the archived study")
    for sid,r in current.items():
        old=previous[sid]
        if any(r[k]!=old[k] for k in ("G0","perfect","original")):
            raise ValueError(f"{sid}: Baseline candidate inventory disagrees")
        for arm,earlier in (("M0","G2-control"),("M1","G2")):
            a,b=r["arms"][f"B1/{arm}"],old["arms"][f"ideal/{earlier}"]
            if (a["raw"],a["completed"])!=(b["raw"],b["completed"]):
                raise ValueError(f"{sid}: Matched V15.3 generation changed")
    proof={"baseline_sha256":file_sha256(reference),"new_evaluation_sha256":file_sha256(p),"anatomies":len(current)}
    return current,proof


def reproduce(root,out):
    proof={stage:check_reference(root,out,stage)[1] for stage in STAGES}
    pilot=root/V153/"detector_reproduction.json"
    prior=sealed(pilot)
    if prior["totals"]!=[7979,8372] or points(prior["cases"]["s1391"])["correct"]!=884:
        raise ValueError("Archived C1/U3 reference differs from V15.2")
    receipt(out/"reproduction.json",{"parts":proof,"existing_detector_reference":{"path":str(pilot),
        "sha256":file_sha256(pilot),"source_inference_seal":prior["source_seal_sha256"],
        "totals":prior["totals"],"s1391":884}})


def decision(root,out):
    plan=sealed(out/"protocol.json")
    paths=[out/"evaluation"/"study"/f"fold-{i}.json" for i in range(4)]
    rows={}
    for p in paths:
        current,_=check_reference(root,out,p.stem)
        rows.update(current)
    if len(rows)!=28 or sum(r["qualified"] for r in rows.values())!=34023:
        raise ValueError("D28 mismatches the frozen point domain")
    result={}
    for scenario in SCENARIOS:
        nums={k:sum(r["arms"][f"{scenario}/{k}"]["completed"] for r in rows.values()) for k in ARMS}
        best_control=max(("M0","M1"),key=nums.get)
        differences={s:r["arms"][f"{scenario}/M2"]["completed"]-max(
            r["arms"][f"{scenario}/{k}"]["completed"] for k in ("M0","M1")) for s,r in rows.items()}
        gain=nums["M2"]-nums[best_control]
        result[scenario]={"counts":nums,"best_control":best_control,"gain":gain,"delta_vs_best_per_anatomy":differences,
                          "improved_anatomies":sum(d>0 for d in differences.values()),
                          "passes":gain>=plan["minimum_gain"] and sum(d>0 for d in differences.values())>=plan["minimum_improved"]}
    baselines=[r["original"] for r in rows.values()]
    base_correct=sum(points(r)["correct"] for r in baselines)
    r2_damage=sum(r["transitions"]["R2"]["damaged"] for r in baselines)
    policies={}
    for policy in ("S2","grouping"):
        actual=[r["arms"]["B2/M2"]["choices"][policy] for r in rows.values()]
        control=[max(points(r["arms"][f"B2/{k}"]["choices"][policy])["correct"] for k in ("M0","M1"))
                 for r in rows.values()]
        correct=sum(points(r)["correct"] for r in actual)
        damage=sum(r["transitions"]["A1"]["damaged"] for r in actual)
        r2=sum(r["transitions"]["R2"]["damaged"] for r in actual)
        newly_catastrophic=[sid for (sid,r),x in zip(rows.items(),actual,strict=True)
                if points(r["original"])["correct"]>=.2*r["qualified"] and points(x)["correct"]<.2*r["qualified"]]
        policies[policy]={"correct":correct,"strongest_per_anatomy_control":sum(control),"A1_damage":damage,
                          "R2_damage":r2,"new_catastrophic":newly_catastrophic,
                          "passes":correct>max(base_correct,sum(control)) and
                          damage<=plan["max_damage_fraction"]*base_correct and r2<=r2_damage and not newly_catastrophic}
    audit=sealed(out/"observability.json")
    counts_pass=any(v["passes"] for v in audit["fitting"].values())
    quantitative=counts_pass and all(v["passes"] for v in result.values()) and any(v["passes"] for v in policies.values())
    receipt(out/"development.json",{"sources":{p.name:file_sha256(p) for p in paths},
        "ceiling":result,"selection":policies,"adequate_fitting_counts":counts_pass,"quantitative_gate":quantitative,
        "held_visual_review_required_for_training":True,
        "sensitivity":result["B1"]["gain"]>0 and any(d>0 for d in result["B1"]["delta_vs_best_per_anatomy"].values())})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("action",choices=("score","sensitivity","decide","reproduce"))
    p.add_argument("--stage",choices=STAGES)
    a=p.parse_args()
    if a.action=="decide":
        decision(a.root,a.out)
    elif a.action=="reproduce":
        reproduce(a.root,a.out)
    else:
        evaluate(a.root,a.out,a.stage,"study" if a.action=="score" else "sensitivity")
