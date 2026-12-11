"""Fit, freeze, and evaluate V16.2 on the original anatomy partitions."""

import argparse
from pathlib import Path

import numpy as np

from run_stage1_confirmation import file_sha256, read_json
from .stage1_landmark_v6_data import check, sealed
from .stage1_landmark_v81_data import receipt
from .stage1_landmark_v138_run import config, training_records
from .stage1_landmark_v141 import ARM
from .stage1_landmark_v142 import labels_of
from .stage1_landmark_v151 import STAGES
from .stage1_landmark_v153 import inputs
from .stage1_landmark_v160 import context
from .stage1_landmark_v161 import V160
from .stage1_landmark_v162_decode import ARMS, absolute, forest, global_decode, integrate
from .stage1_landmark_v162_relation import (
    E2_ONLY, GEOMETRY, LEARNED, MODES, design, fit, fitting_scenes, probability, symmetric_logits, tuning,
)
from .stage1_landmark_v162_reproduce import FIT_STAGES, V161
from .stage1_transition_v155 import source_case

SPEC = Path("experiments/multi_anatomy/stage1_model_b_v16_2/protocol.json")


def split(fitting, held, allowed):
    if (len(set(fitting)) != len(fitting) or len(set(held)) != len(held) or set(fitting)&set(held)
            or not set(fitting)|set(held) <= set(allowed)):
        raise ValueError("Invalid anatomy partition")
    return set(fitting),set(held)


def study_model(root,out,stage,plan,state,archive):
    role,base,folder,_,setup,_,_,_ = state
    outer_fit, held = split(setup["fit"],setup["validation"],setup["fit"]+setup["validation"])
    if (len(outer_fit),len(held)) != ((21,7) if role=="D28" else (28,4 if role=="calibration" else 12)):
        raise ValueError("Unexpected original anatomy split sizes")
    graph_plan = sealed(root/V161/"protocol.json")
    older = sealed(root/V160/"protocol.json")
    cfg = config()[0]
    records = training_records(base,archive,sorted(outer_fit),ARM)
    if set(records) != outer_fit:
        raise ValueError("Training archive has unexpected anatomy IDs")
    inner_receipts = []
    if role == "D28":
        inner = []
        for i in range(3):
            p = folder/f"inner-{i}"
            card = sealed(p/"actor.json")
            train, validation = split(card["fit"],card["validation"],outer_fit)
            if len(train)!=14 or len(validation)!=7 or train|validation != outer_fit:
                raise ValueError("Inner split differs from the outer fitting partition")
            prior = sealed(p/"pools.json")["prior"]
            use = lambda ids, extra: fitting_scenes({k:records[k] for k in ids},prior,cfg,graph_plan,older,extra=extra)
            inner.append((use(train,True),use(validation,False)))
            inner_receipts.append({"fit":sorted(train),"validation":sorted(validation),
                                   "actor_sha256":file_sha256(p/"actor.json"),
                                   "priors_sha256":file_sha256(p/"pools.json")})
        chosen,threshold,diagnostics = tuning(inner,plan)
    else:
        card=sealed(out/"development.json")
        chosen,threshold=card["historical_parameters"],card["historical_threshold"]
        diagnostics={"source_development_sha256":file_sha256(out/"development.json")}
    train=fitting_scenes(records,setup["prior"],cfg,graph_plan,older,extra=True)
    models={m:fit(train,chosen[m][0],plan["extra_pair_weight"] if m==LEARNED else 0.)
            for m in (LEARNED,E2_ONLY)}
    report={"fit":sorted(outer_fit),"held":sorted(held),"inner_splits":inner_receipts,
            "parameters":chosen,"confidence_threshold":threshold,"models":models,"inner_validation":diagnostics,
            "fitting_sources":{s:file_sha256(base/"graph"/s/"evaluation.json") for s in sorted(outer_fit)},
            "source_numbering_configuration":file_sha256(folder/"S2/configuration.json"),
            "graph_protocol_sha256":file_sha256(root/V161/"protocol.json"),
            "optimizer_protocol_sha256":file_sha256(root/V160/"protocol.json"),
            "protocol_sha256":file_sha256(out/"protocol.json")}
    return report,older


def predict(root,out,stage,plan):
    witness = sealed(out/"reproduction_lock.json")
    check(out/"reproduction"/f"{stage}.json",witness["stages"][stage])
    state, _, _, archive = context(root, stage)
    setup = state[4]
    destination = out/"actor"/stage
    locked = destination/"seal.json"
    if locked.is_file():
        lock=sealed(locked)
        check(out/"protocol.json",lock["protocol"])
        check(destination/"fitting.json",lock["fitting"])
        for sid,stamp in lock["anatomies"].items():
            check(destination/f"{sid}.json",stamp)
        return
    model,solver_plan = study_model(root,out,stage,plan,state,archive)
    receipt(destination/"fitting.json",model)
    graph_dir = root/V161/"graph_actor"/stage
    graph_seal = sealed(graph_dir/"seal.json")
    hashes={}
    for sid in model["held"]:
        case = source_case(graph_dir,sid,graph_seal)
        graph = [tuple(e) for e in case["graphs"]["E2"]]
        n,pool,b0,anchors,a1 = inputs(root,sid,state)
        old = b0["numbering"]
        selected = pool[b0["selected"]]["labels"] if b0["selected"] is not None else None
        f,b,g = design(n.by_id,graph,n.prior["spacing"],n.priors)
        z={GEOMETRY:g,**{m:symmetric_logits(coef,f,b) for m,coef in model["models"].items()}}
        p={m:probability(z[m],model["parameters"][m][1]) for m in MODES}
        relative={}
        diagnostics={}
        for arm,m in zip(ARMS[1:3],(GEOMETRY,LEARNED),strict=True):
            groups,accepted=forest(n.by_id,graph,p[m],n.prior["spacing"],model["confidence_threshold"])
            relative[arm]=[groups] if groups else []
            diagnostics[arm]={"edge_disposition":accepted}
        r1,r2,r3=ARMS[1:4]
        relative[r3],solver=global_decode(n.by_id,graph,p[LEARNED],n.prior["spacing"],solver_plan,
                                          relative[r2][0] if relative[r2] else ())
        outcomes={ARMS[0]:{"numbering":old,"pool":pool,"selected_raw":selected,
                           "disposition":"exact archived A1"}}
        for arm, groups in relative.items():
            decision,variants,starts=absolute(n,groups,anchors,solver_plan)
            outcomes[arm]={"numbering":decision,"pool":variants,"selected_raw":labels_of(decision),
                           "relative":groups,"absolute_candidates":starts}
        final, ranked, disposition=integrate(n,pool,outcomes[r3]["pool"],old,selected,anchors,setup)
        outcomes[ARMS[4]]={"numbering":final,"pool":ranked,
                          "selected_raw":ranked[0]["labels"] if disposition=="accepted graph candidate" else selected,
                          "disposition":disposition}
        target=destination/f"{sid}.json"
        receipt(target,{"edges":graph,"features":f,"probabilities":p,"threshold":model["confidence_threshold"],
                       "anchors":anchors,"diagnostics":diagnostics,"solver":solver,"arms":outcomes,
                       "source_graph_sha256":graph_seal["anatomies"][sid]})
        hashes[sid]=file_sha256(target)
        n.clear()
        print(stage,sid,"R3",solver["status"],solver["decoder"],round(solver["seconds"],2),
              "R4",disposition,flush=True)
    receipt(locked,{"anatomies":hashes,"fitting":file_sha256(destination/"fitting.json"),
                    "protocol":file_sha256(out/"protocol.json")})


def lock_predictions(out, stages, name):
    receipts={}
    subjects=[]
    for stage in stages:
        folder=out/"actor"/stage
        data=sealed(folder/"seal.json")
        check(out/"protocol.json",data["protocol"])
        check(folder/"fitting.json",data["fitting"])
        subjects.extend(data["anatomies"])
        receipts[stage]=file_sha256(folder/"seal.json")
    if len(set(subjects)) != len(subjects):
        raise ValueError("Same case appears in multiple held predictions")
    receipt(out/f"{name}_predictions.json",{"stages":receipts,"anatomies":sorted(subjects)})


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root",type=Path)
    cli.add_argument("out",type=Path)
    cli.add_argument("action",choices=("protocol","predict","evaluate","decide","seal-development","seal-historical"))
    cli.add_argument("--stage",choices=STAGES)
    args=cli.parse_args()
    plan=read_json(SPEC)
    if args.action == "protocol":
        if not (args.out/"protocol.json").exists():
            receipt(args.out/"protocol.json",plan)
    if sealed(args.out/"protocol.json")!=plan:
        raise ValueError("The study protocol differs from the sealed configuration")
    if args.action=="predict":
        predict(args.root,args.out,args.stage,plan)
    elif args.action.startswith("seal-"):
        _, name=args.action.split("-")
        lock_predictions(args.out,FIT_STAGES if name=="development" else STAGES[4:],name)
    elif args.action in ("evaluate","decide"):
        from .stage1_landmark_v162_evaluate import decide, evaluate
        if args.action=="evaluate":
            evaluate(args.root,args.out,args.stage)
        else:
            decide(args.root,args.out,plan)


if __name__=="__main__":
    main()
