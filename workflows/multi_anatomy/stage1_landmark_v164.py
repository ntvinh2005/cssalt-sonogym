"""Orchestrate the preregistered selection-only CPU study."""

import argparse
from pathlib import Path

from run_stage1_confirmation import file_sha256, read_json
from .stage1_landmark_v6_data import check, sealed
from .stage1_landmark_v81_data import receipt
from .stage1_landmark_v151 import STAGES, load_stage
from .stage1_landmark_v162_reproduce import FIT_STAGES
from .stage1_landmark_v164_actor import V162,V163,prepare,predict
from .stage1_landmark_v164_evaluate import decision,evaluate_actor,evaluate_inventory,grouped_result

SPEC=Path("experiments/multi_anatomy/stage1_model_b_v16_4/protocol.json")


def split_audit(root,out):
    prior=root/V162/"actor"
    folds={s:sealed(prior/s/"fitting.json") for s in FIT_STAGES}
    report={}
    for stage,card in folds.items():
        fit,held=set(card["fit"]),set(card["held"])
        assert len(fit)==21 and len(held)==7 and not fit&held
        base=load_stage(root,stage)[2]
        inners=[]
        for k,d in enumerate(card["inner_splits"]):
            p=base/f"inner-{k}"
            check(p/"actor.json",d["actor_sha256"])
            check(p/"pools.json",d["priors_sha256"])
            assert set(d["fit"])|set(d["validation"])==fit and not set(d["fit"])&set(d["validation"])
            inners.append({**d,"archived_S2_geometry_and_coarse_pool":str(p/"pools.json")})
        other={j:sorted(held&set(b["fit"])) for j,b in folds.items() if j!=stage}
        assert all(len(o)==7 for o in other.values())
        v163=root/V163/"fitting"/f"{stage}.json"
        fitting=sealed(v163)
        assert set(fitting["outer_fitting"])==fit and set(fitting["outer_held"])==held
        report[stage]={"fit":sorted(fit),"held":sorted(held),"inner":inners,
            "other_outer_relation_fits_containing_current_held":other,
            "v163_fitting_sha256":file_sha256(v163),
            "missing":["nested-fold isolated frozen J-Long/G0 measured inputs for the common candidate sources",
                "complete nested A1 emitted and completed pools with edge and S2 provenance",
                "inner signed relationship probability receipts and full H2/H3 admitted candidate inventories"],
            "observed":"V16.3 fitting receipts use the outer relation head and the first inner validation set for an actor-only proxy. They do not contain nested candidate inventories.",
            "P2":"single fixed control using archived margins, with no estimated parameters or calibration",
            "P3_eligible":False}
    receipt(out/"split_isolation.json",report)


def seal_stages(out,stages,folder,target):
    locks={}
    ids=[]
    for stage in stages:
        p=out/folder/stage/"seal.json"
        d=sealed(p)
        check(out/"protocol.json",d["protocol"])
        locks[stage]=file_sha256(p)
        ids+=list(d["anatomies"])
    if len(set(ids))!=len(ids):
        raise ValueError("Repeated held anatomy")
    receipt(out/f"{target}.json",{"locks":locks,"anatomies":sorted(ids),"protocol":file_sha256(out/"protocol.json")})


def validated(out,stage,tag,folder):
    d=sealed(out/f"{tag}.json")
    check(out/"protocol.json",d["protocol"])
    check(out/folder/stage/"seal.json",d["locks"][stage])


def group(out,stages,cohort,plan):
    cases={s:r for st in stages for s,r in sealed(out/"candidate_evaluator"/f"{st}.json").items()}
    assert len(cases)=={"D28":28,"calibration":4,"retrospective":12}[cohort]
    result,paths,choices,gate=grouped_result(cases,plan,cohort)
    receipt(out/"oracle"/f"{cohort}.json",{"summary":result,"frontier":paths,"choices":choices})
    if gate is not None:
        receipt(out/"oracle_gate.json",gate)
        print("Evaluator-only aggregate oracle gate",gate,flush=True)


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root",type=Path)
    cli.add_argument("out",type=Path)
    cli.add_argument("action",choices=("protocol","inventory","lock-inventory","oracle","gate",
        "predict","lock-actor","evaluate","decide","historical-oracle"))
    cli.add_argument("--stage",choices=STAGES)
    cli.add_argument("--historical",action="store_true")
    a=cli.parse_args()
    root,out,stage=a.root,a.out,a.stage
    plan=read_json(SPEC)
    if a.action=="protocol":
        if not (out/"protocol.json").exists():
            receipt(out/"protocol.json",plan)
        split_audit(root,out)
    if sealed(out/"protocol.json")!=plan:
        raise ValueError("Frozen V16.4 protocol changed")
    name="historical" if a.historical or stage in STAGES[4:] else "development"
    stages=STAGES[4:] if name=="historical" else FIT_STAGES
    if name=="historical":
        sealed(out/"development.json")
    if a.action=="inventory":
        prepare(root,out,stage)
    elif a.action=="lock-inventory":
        seal_stages(out,stages,"inventory",f"{name}_inventory")
    elif a.action=="oracle":
        validated(out,stage,f"{name}_inventory","inventory")
        evaluate_inventory(root,out,stage)
    elif a.action=="gate":
        group(out,FIT_STAGES,"D28",plan)
    elif a.action=="predict":
        validated(out,stage,f"{name}_inventory","inventory")
        predict(root,out,stage)
    elif a.action=="lock-actor":
        seal_stages(out,stages,"actor",f"{name}_actor")
    elif a.action=="evaluate":
        validated(out,stage,f"{name}_actor","actor")
        evaluate_actor(root,out,stage)
    elif a.action=="decide":
        if sealed(out/"oracle_gate.json")["go"]:
            cases={s:r for st in FIT_STAGES for s,r in sealed(out/"evaluation"/f"{st}.json").items()}
            decision(root,out,cases,plan)
        else:
            receipt(out/"development.json",{"selected":"V164-P0","promoted":False,"reason":"oracle gate failed"})
    elif a.action=="historical-oracle":
        group(out,STAGES[4:5],"calibration",plan)
        group(out,STAGES[5:],"retrospective",plan)


if __name__=="__main__":
    main()
