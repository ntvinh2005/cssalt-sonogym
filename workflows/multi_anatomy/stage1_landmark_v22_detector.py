"""Replicate the unchanged V15.2 C1 protocol on the other D28 outer folds."""

import argparse
import os
from pathlib import Path

import numpy as np

from run_stage1_confirmation import file_sha256, read_json
from .stage1_landmark_v6_data import check, sealed
from .stage1_landmark_v18 import PROTOCOL as V18, inputs
from .stage1_landmark_v21 import PROTOCOL as V21
from .stage1_landmark_v81_data import receipt
from .stage1_transition_v152_data import SPEC
from .stage1_transition_v152_model import calibrate, finish_inference, load_case, pool_cases, predict_arm, train


PROTOCOL = Path("experiments/multi_anatomy/stage1_model_b_v22/protocol.json")


def transfer(source, target, cases, roles):
    for folder in roles:
        dest = target / folder
        dest.mkdir(parents=True,exist_ok=True)
        for sid in cases:
            path = source / folder / f"{sid}.json"
            info = sealed(path)
            check(path.with_suffix(".npz"),info["sha256"])
            for p in (path, path.with_suffix(".sha256"), path.with_suffix(".npz")):
                if not (dest/p.name).exists():
                    os.link(p,dest/p.name)
                check(dest/p.name,file_sha256(p))


def prepare(root, out, fold):
    cfg=read_json(PROTOCOL)
    if fold not in cfg["replicated_folds"]:
        raise ValueError("The original V15.2 checkpoint and historical cohorts stay frozen")
    spec=read_json(SPEC)
    v21=read_json(V21)
    _, v17, plan=inputs(root,V18)
    stage=plan["splits"][fold]
    source=root/v21["detector"]
    copied=out/"detector_replicas"/fold
    initial=sealed(source/"split.json")
    expected=set(initial["fold_fit"]+initial["held"])
    ids={k:sorted(stage[k]) for k in ("fit","inner","held","outer_fit")}
    if ([len(ids[k]) for k in ("fit","inner","held","outer_fit")] != [17,4,7,21] or
            any(set(ids[k])&set(ids[j]) for k,j in (("fit","inner"),("fit","held"),("inner","held"))) or
            set(ids["outer_fit"]+ids["held"]) != expected or set(ids["fit"]+ids["inner"]) != set(ids["outer_fit"])):
        raise ValueError("Detector lineage is not the sealed D28 17/4/7 route")
    split={"train":ids["fit"],"calibration":ids["inner"],"held":ids["held"],"fold_fit":ids["outer_fit"],
           "protocol_sha256":file_sha256(SPEC),"source_split_sha256":file_sha256(v17/"plan.json")}
    transfer(source,copied,split["fold_fit"],("public","annotations"))
    receipt(copied/"split.json",split)
    training=[load_case(copied,s) for s in split["train"]]
    calibration=[load_case(copied,s) for s in split["calibration"]]
    mask=lambda a: (a["category"]==1)&(a["windows"][:,0]>=0)
    t,c=([int(mask(a).sum()) for a in arr] for arr in (training,calibration))
    gate=spec["gate"]
    passed=(sum(n>0 for n in t)>=gate["minimum_training_anatomies"] and sum(t)>=gate["minimum_training_centers"]
            and sum(n>0 for n in c)>=gate["minimum_calibration_anatomies"]
            and all(len(x) for row in pool_cases(training) for x in row))
    receipt(copied/"supervision_gate.json",{"passed":passed,
            "train_positive_complete":dict(zip(split["train"],t,strict=True)),
            "calibration_positive_complete":dict(zip(split["calibration"],c,strict=True)),
            "label_protocol":"Exact V15.2 finite-slab supervision. V15.4 is reserved for geometric oracle diagnostics.",
            "sources":{s:{folder:file_sha256(source/folder/f"{s}.json") for folder in ("public","annotations")}
                       for s in split["fold_fit"]}})
    if not passed:
        raise ValueError("The original Model C supervision gate did not pass")
    print(fold,"positive complete center frames",sum(t),sum(c),flush=True)
    return copied


def fit(root,out,fold):
    target=prepare(root,out,fold)
    train(target,"C1")
    predict_arm(target,"C1","calibration")
    calibrate(root,target,("C1",))
    print(fold,"selected",sealed(target/"policy.json")["arms"]["C1"]["threshold"],flush=True)


def expose(root,out,fold):
    cfg=read_json(PROTOCOL)
    if fold not in cfg["replicated_folds"]:
        raise ValueError("Invalid replica route")
    lock=sealed(out/"reasoning_lock.json")
    for p,h in lock["files"].items():
        check(Path(p),h)
    target=out/"detector_replicas"/fold
    split=sealed(target/"split.json")
    policy=sealed(target/"policy.json")
    check(target/"split.json",policy["split_sha256"])
    training=sealed(target/"models"/"C1"/"training.json")
    if training["training_anatomies"]!=split["train"] or training["calibration_anatomies"]!=split["calibration"]:
        raise ValueError("Fitted checkpoints differ from the declared outer split")
    source=root/read_json(V21)["detector"]
    transfer(source,target,split["held"],("public",))
    predict_arm(target,"C1","held")
    finish_inference(target,("C1",))
    receipt(target/"held_provenance.json",{"route":fold,"policy_sha256":file_sha256(target/"policy.json"),
        "inference_sha256":file_sha256(target/"inference_freeze.json"),
        "lock_sha256":file_sha256(out/"reasoning_lock.json"),"job":os.getenv("SLURM_JOB_ID")})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("action",choices=("fit","held"))
    p.add_argument("fold")
    a=p.parse_args()
    (fit if a.action=="fit" else expose)(a.root,a.out,a.fold)
