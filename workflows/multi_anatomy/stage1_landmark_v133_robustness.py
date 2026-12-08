"""Evaluate missing observations and descriptor perturbations on development data."""

import argparse
from pathlib import Path

import numpy as np

from .stage1_landmark_v81_data import receipt
from .stage1_landmark_v131_run import changes
from .stage1_landmark_v132_run import context
from .stage1_landmark_v133_data import scenes
from .stage1_landmark_v133_run import frozen
from .stage1_landmark_v133_rules import solve_arm


def perturb(rows,anchor,prior,old,cfg,priors,method,margin):
    def estimate(observations,edge=anchor):
        return solve_arm(observations,edge,prior,old,cfg,priors,method,margin=margin,details=False)

    baseline=estimate(rows)
    assigned={r["id"] for r in baseline["clusters"] if r["level"] is not None}
    if not assigned:
        return {"baseline_numbered":0,"informative":False,"tests":{}}
    positions=baseline["positions"]
    mid=positions[len(positions)//2]["center"]
    split=.34*prior["spacing"]
    credible=max((r for r in rows if r["id"] in assigned),key=lambda r:r["reliability"])
    removals={
        "one_track":{r["id"] for r in rows if r["track"]==credible["track"]},
        "multiple_tracks":{r["id"] for r in rows if r["part"]==credible["part"]},
        "all_tracks_internal":{r["id"] for r in rows if abs(r["s_common"]-mid)<split},
        "missing_first_position":{r["id"] for r in rows if abs(r["s_common"]-positions[0]["center"])<split},
        "missing_cranial_position":{r["id"] for r in rows if abs(r["s_common"]-positions[-1]["center"])<split},
        "correlated_majority_missing":{r["id"] for r in rows if r["part"] in (0,1) and abs(r["s_common"]-mid)<split},
    }
    test={}
    for name,ids in removals.items():
        if ids:
            before={**baseline,"clusters":[r for r in baseline["clusters"] if r["id"] not in ids]}
            test[name]=changes(before,estimate([r for r in rows if r["id"] not in ids]))

    def changed_row(values):
        return [values if r["id"]==credible["id"] else r for r in rows]

    test["duplicate"]=changes(baseline,estimate(rows+[{**credible,"id":max(r["id"] for r in rows)+1}]))
    other=1 if credible["part"]==0 else 0
    semantic_side=credible["geometric_side"]
    semantic_track=("TP" if other==0 else "SAP")+"-"+semantic_side if semantic_side else None
    test["incorrect_family_descriptor_only"]=changes(baseline,estimate(changed_row({**credible,
        "part":other,"track":semantic_track,
        "s_common":credible["s_common"]+prior["offset"][credible["part"]]-prior["offset"][other]})))
    if credible["part"]<2:
        test["ambiguous_side"]=changes(baseline,estimate(changed_row({**credible,"track":None,"geometric_side":None})))
    for i,name in enumerate(("longitudinal","lateral","posterior")):
        delta=np.zeros(3)
        delta[i]=6.
        d={**credible,"median":np.asarray(credible["median"])+delta,
           "quantiles":np.asarray(credible["quantiles"])+delta,"s_common":credible["s_common"]+delta[0]}
        test[f"{name}_descriptor_only"]=changes(baseline,estimate(changed_row(d)))
    translated=[]
    for r in rows:
        delta=np.array([5.,0.,0.]) if r["s_common"]>mid else np.zeros(3)
        translated.append({**r,"s_common":r["s_common"]+delta[0],"median":np.asarray(r["median"])+delta,
                           "quantiles":np.asarray(r["quantiles"])+delta})
    test["variable_spacing_descriptor_only"]=changes(baseline,estimate(translated))
    for name,center,sign in (("extra_caudal",positions[0]["center"],-1),("extra_cranial",positions[-1]["center"],1)):
        outside=[r for r in rows if (r["s_common"]-center)*sign>split]
        if outside:
            r=min(outside,key=lambda x:abs(x["s_common"]-center))
            test[name]=changes(estimate([i for i in rows if i["id"]!=r["id"]]),baseline)
    if anchor.get("valid"):
        for delta in (-8.,-4.,4.,8.,-prior["spacing"]):
            moved={**anchor,"s":anchor["s"]+delta,"interval":[u+delta for u in anchor["interval"]]}
            test[f"edge_{delta:+.1f}_mm"]=changes(baseline,estimate(rows,moved))
    return {"baseline_numbered":len(assigned),"informative":True,"tests":test}


def diagnose(root,out):
    lock,(cfg,old,original,fit,priors)=frozen(root,out)
    cases={}
    for role in ("fitting","calibration"):
        cases[role]={}
        for item in scenes(root,role):
            data=context(item,root,old,original,fit,fitting=role=="fitting")
            arm="J0" if role=="fitting" else "R2"
            arm_data=data[arm]
            options={"C4":("C4",lock["comparison_margin"]),
                     lock["candidate_method"]:(lock["candidate_core_method"],lock["margin"])}
            cases[role][item[0]]={"input":arm,"methods":{
                name:perturb(arm_data["rows"],arm_data["anchor"],fit["prior"],old,cfg,priors,method,margin)
                for name,(method,margin) in options.items()}}
            print("Robustness",role,item[0],flush=True)
    receipt(out/"robustness.json",{"candidate":lock["candidate_method"],"cases":cases,
            "scope":"Existing measured descriptors; synthetic coordinate changes are stress tests only."})


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root",type=Path)
    cli.add_argument("out",type=Path)
    args=cli.parse_args()
    diagnose(args.root,args.out)
