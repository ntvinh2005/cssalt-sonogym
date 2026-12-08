"""Evaluate the two matched neural checkpoints with archived G0, R2 and S2."""

import argparse
import ast
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from run_stage1_confirmation import file_sha256, read_json
from .stage1_landmark_v6_data import check, sealed
from .stage1_landmark_v81_data import emit, json_value, receipt
from .stage1_landmark_v92_evaluate import npz
from .stage1_landmark_v8_audit import PROTOCOL as V8
from .stage1_landmark_v9_evaluate import challenge_pairs
from .stage1_landmark_v10_evaluate import changes, evaluate
from .stage1_landmark_v11_evaluate import semantic_score
from .stage1_landmark_v111_run import merge_types, score_other
from .stage1_landmark_v112_run import PROTOCOL as GRAPH
from .stage1_landmark_v12_run import load_head
from .stage1_landmark_v12_train import load_joint, prediction
from .stage1_landmark_v13_data import reference_data, source
from .stage1_landmark_v131_run import case_context, qualified_anchor
from .stage1_landmark_v134a_evaluate import export_mask, paired_targets, perfect_mask, summary
from .stage1_landmark_v134b_priors import geometry, level_counts, qualified_owners
from .stage1_landmark_v134b_run import config, selection_score
from .stage1_landmark_v138_graph import cohorts, items, stats, transfer
from .stage1_landmark_v138_run import generate, release
from .stage1_landmark_v139_train import SCHEDULES

ARMS=tuple(a for base in SCHEDULES for a in (base,base+"-R2"))
DIAGNOSTIC=("s1029","s1373","s0720","s1379","s0703","s1123","s1391","s1372","s1233","s0344")


def training_pair(out, *, publish=False):
    training=sealed(out/"training_audit.json")
    receipts={}
    manifests={}
    for name,kind in SCHEDULES.items():
        path=out/"models"/name/"J1/training.json"
        result=sealed(path)
        check(path.with_name("checkpoint.pt"),result["checkpoint_sha256"])
        check(path.with_name("updates.json"),result["update_manifest_sha256"])
        schedule=sealed(path.with_name("updates.json"))["updates"]
        if (result["training"]!=training["parents"] or result["instance_weight"]!=training["weight"] or
                result["schedule"]!=kind or result["original_slots"]!=training["original_updates"] or
                result["additional_slots"]!=training["extra_updates"] or
                result["split_sha256"]!=training["source_split_sha256"] or
                result["input_sha256"]!=training["source_input_sha256"]):
            raise ValueError(f"Training receipt differs from the accepted study {name}")
        receipts[name]=result
        manifests[name]=schedule
    long,mixed=manifests.values()
    pos=lambda s:[(r["epoch"],r["step"],r["parent"],r["extra"]) for r in s]
    if pos(long)!=pos(mixed):
        raise ValueError("The two training arms did not receive matched parent slots")
    for r,s in zip(long,mixed,strict=True):
        anticipated=training["views"][r["parent"]] if r["extra"] else r["parent"]
        if r["view"]!=r["parent"] or s["view"]!=anticipated:
            raise ValueError("Unexpected observation in the paired trace")
    if publish:
        receipt(out/"training_verified.json",{"training":receipts,
                "parent_slots_exact":True,"loss_settings":training["optimizer"],
                "audit_sha256":file_sha256(out/"training_audit.json")})
    return receipts


def authorized_graph(root,out,role):
    _,_,v12=source(root)
    lock=sealed(v12/"selection.json")
    check(v12/"Graph-Hard.json",lock["Graph-Hard_sha256"])
    for name,h in lock["actor_code_sha256"].items():
        current=Path(name)
        if current.name!="stage1_landmark_v11_model.py":
            check(current,h)
            continue
        # Only the training entry points and schedule can differ in this shared module.
        original=release(root,"8")/"checkout"/current
        check(original,h)
        training_functions={"train","optimize","epoch_cases"}
        def inference_ast(path):
            parsed=ast.parse(path.read_text())
            return [ast.dump(node) for node in parsed.body
                    if not isinstance(node,ast.FunctionDef) or node.name not in training_functions]
        if inference_ast(current)!=inference_ast(original):
            raise ValueError("Frozen inference code changed with the training schedule")
    cfg=read_json(GRAPH)
    if role!="D28":
        frozen=sealed(out/"selection.json")
        if frozen["stage"]!="locked":
            raise PermissionError("Historical measurements require a D28 lock")
    return load_head(v12,"hard"),cfg


def generate_cases(root,out,role,index,shards):
    start=perf_counter()
    torch.set_num_threads(1)
    archive,_,groups=cohorts(root)
    allowed=groups[role][index::shards]
    pair=training_pair(out)
    head,cfg=authorized_graph(root,out,role)
    device=torch.device("cpu")
    models={arm:load_joint(out/"models"/arm/"J1/checkpoint.pt",device) for arm in SCHEDULES}
    _,original,*_=config()
    for item in items(root,archive,role,allowed):
        sid,_,scene,old,args=item
        missing={arm for arm in ARMS if not (out/arm/"graph"/sid/"actor.sha256").exists()}
        if not missing:
            continue
        predictions={}
        actions={}
        affinity={}
        for name,model in models.items():
            new=prediction(scene,args[3],model,device)
            graph_name=name+"-R2"
            changed,acts,g,p=transfer(new,new["embedding"],head,cfg)
            predictions.update({name:new,graph_name:changed})
            actions[graph_name]=acts
            affinity[graph_name]=stats(g,p)
        _,measured=geometry((*item[:3],predictions,item[-1]),original)
        for name in SCHEDULES:
            if json_value(measured[name]["anchor"])!=json_value(measured[name+"-R2"]["anchor"]):
                raise ValueError(f"Graph changed measured Sacrum evidence on {sid}/{name}")
        for arm in missing:
            folder=out/arm/"graph"/sid
            data=predictions[arm]
            fields=("xyz_mm","vertex_index","semantic","probability","membership","decoder_eligible")
            for field,expected in (("xyz_mm",scene["xyz"]),("vertex_index",scene["vertex_index"])):
                np.testing.assert_array_equal(data[field],expected)
            stamp=emit(folder/"prediction.npz",**{k:data[k] for k in fields},
                       **({"embedding":data["embedding"]} if arm in SCHEDULES else {}))
            receipt(folder/"descriptors.json",{arm:measured[arm]})
            base=arm.removesuffix("-R2")
            receipt(folder/"actor.json",{"prediction_sha256":stamp,"descriptors_sha256":file_sha256(folder/"descriptors.json"),
                "checkpoint_sha256":pair[base]["checkpoint_sha256"],"graph_protocol_sha256":file_sha256(GRAPH),
                "model_a_geometry":item[1]["cloud_sha256"],"protected_graph":arm.endswith("-R2"),
                "actions":actions.get(arm,[]),"affinity":affinity.get(arm)})
        print("Sealed four measured actors",role,sid,flush=True)
    for item in items(root,archive,role,allowed):
        sid,_,scene,old,args=item
        if all((out/arm/"graph"/sid/"evaluation.sha256").exists() for arm in ARMS):
            continue
        ref=reference_data(args)
        src,bundle,_,_,inherited,_=args
        other=score_other(src,bundle,scene,inherited)
        truth=np.where(ref["semantic_target"]>=0,ref["semantic_target"],other["expanded_target"])
        qualified=truth>=0
        pairs=challenge_pairs(scene["xyz"],ref["references"])
        xyz,_=case_context(item,original)
        edge=qualified_anchor(xyz,ref,original)
        predictions={}
        for arm in ARMS:
            folder=out/arm/"graph"/sid
            card=sealed(folder/"actor.json")
            check(folder/"prediction.npz",card["prediction_sha256"])
            check(folder/"descriptors.json",card["descriptors_sha256"])
            predictions[arm]=npz(folder/"prediction.npz")
        scores={a:evaluate(p,ref,pairs) for a,p in predictions.items()}
        jh=evaluate(old["JH"],ref,pairs)
        for arm,cloud in predictions.items():
            folder=out/arm/"graph"/sid
            measured=sealed(folder/"descriptors.json")[arm]
            anchor=measured["anchor"]
            perfect=export_mask(folder/"perfect.npz",perfect_mask(cloud,ref))
            part=cloud["semantic"]
            known=qualified&(truth==part)
            conf=cloud["probability"][qualified].max(1)
            semantics=semantic_score(ref["semantic_target"],other["expanded_target"],other["source_native"],
                                     part,cloud["decoder_eligible"])
            scores[arm]["merge_types"]=merge_types(scores[arm],ref["references"],read_json(V8))
            delta={}
            compared = {a:old[a] for a in ("JH","J0")}
            if arm.endswith("-R2"):
                parent = arm.removesuffix("-R2")
                compared[parent] = predictions[parent]
            for a,p in compared.items():
                before=qualified&(truth==p["semantic"])
                delta[a]={"preserved":int(np.sum(before&known)),"damaged":int(np.sum(before&~known)),
                          "gained":int(np.sum(known&~before))}
            receipt(folder/"evaluation.json",{"clustering":scores[arm],"semantic":semantics,"semantic_changes":delta,
                "structure_changes_vs_JH":changes(jh,scores[arm]),"oracle":perfect,"anchor":anchor,
                "anchor_edge_error_mm":float(anchor["s"]-edge["s"]) if anchor["valid"] and edge["valid"] else None,
                "confidence_quantiles":np.quantile(conf,[.1,.5,.9]).tolist() if len(conf) else [],
                "fitting":{"reference_edge":edge,"counts":{arm:level_counts(cloud,ref)},
                           "owners":{arm:qualified_owners(cloud,measured["rows"],ref)}}})
        print("Measured clustering",role,sid,flush=True)
    receipt(out/f"actors-{role}-{index}.json",{"anatomies":allowed,"elapsed":perf_counter()-start,"role":role})


def number_fold(root,out,index):
    start=perf_counter()
    for arm in ARMS:
        generate(root,out/arm,"D28",index,"S2",representation=arm)
    receipt(out/f"number-fold-{index}.json",{"elapsed":perf_counter()-start,"index":index})


def out_of_fold(out,arm):
    result={}
    for index in range(4):
        path=out/arm/f"fold-{index}/S2"
        dat=sealed(path/"evaluation.json")
        check(path/"actor_freeze.json",dat["actor_freeze"])
        if result.keys()&dat["cases"].keys():
            raise ValueError("Numbering repeated an outer validation parent")
        result.update(dat["cases"])
    return result


def selection(root,out):
    training_pair(out,publish=True)
    baseline=sealed(release(root,"6b")/"development.json")
    base={sid:x["R2"]["scores"]["E0"] for sid,x in baseline["cases"].items()}
    base_summary=summary(base)
    base_points=base_summary["domains"]["target_semantic"]
    report={}
    passing=[]
    compiled={a:out_of_fold(out,a) for a in ARMS}
    for a,c in compiled.items():
        if set(c)!=set(base):
            raise ValueError("Numbering does not cover the same D28 anatomies")
        measured={s:v["score"] for s,v in c.items()}
        row=summary(measured)
        points=row["domains"]["target_semantic"]
        damaged=sum(v["transitions"]["R2"]["damaged"] for v in c.values())
        guard=(damaged<=.01*base_points["correct"] and
               all(row["structures"][k]>=base_summary["structures"][k] for k in ("numbered_50","numbered_75")) and
               all(row["reliability"][k]<=base_summary["reliability"][k] for k in ("below_20","complete_abstention")))
        passed=(guard and row["engineering"]["pass"] and
                points["overall_accuracy"]>base_points["overall_accuracy"] and
                points["overall_accuracy_anatomy_macro"]>base_points["overall_accuracy_anatomy_macro"])
        if passed:
            passing.append(a)
        report[a]={"summary":row,"damage_R2":damaged,"preservation":guard,"passed":passed,
                   "paired_R2":paired_targets(measured,base,draws=10000,seed=6139)}
        print("D28",a,points["correct"],points["assigned"],damaged,passed,flush=True)
    for a,b in (("J-Mixed","J-Long"),("J-Mixed-R2","J-Long-R2")):
        report[a]["paired_J_Long"]=paired_targets(
            {s:r["score"] for s,r in compiled[a].items()},{s:r["score"] for s,r in compiled[b].items()},
            draws=10000,seed=6139)
    oracle={s:max(x[a]["scores"]["E0"]["domains"]["target_semantic"]["correct"] for a in ("R2","JH"))
            for s,x in baseline["cases"].items()}
    rank=lambda a:selection_score(report[a]["summary"])
    receipt(out/"selection.json",{"stage":"locked","retained":max(passing,key=rank) if passing else "R2/G0",
           "strongest_J_Mixed":max(("J-Mixed","J-Mixed-R2"),key=rank),"report":report,
           "frozen_anatomy_oracle":{"correct":sum(oracle.values()),"per_anatomy":oracle},
           "study_folds_sha256":file_sha256(cohorts(root)[0]/"inventory.json")})


def number_historical(root,out,index):
    start=perf_counter()
    locked=sealed(out/"selection.json")
    if locked["stage"]!="locked":
        raise PermissionError("Historical numbering requires a locked development decision")
    arm=ARMS[index]
    for role in ("calibration","retrospective"):
        generate(root,out/arm,role,None,"S2",representation=arm)
    receipt(out/f"number-history-{index}.json",{"elapsed":perf_counter()-start,"arm":arm,
                                               "selection_sha256":file_sha256(out/"selection.json")})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("predict","fold","select","historical"))
    p.add_argument("root",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--index",type=int,choices=range(4),default=0)
    p.add_argument("--role",choices=("D28","calibration","retrospective"),default="D28")
    p.add_argument("--shards",type=int,default=4)
    a=p.parse_args()
    if a.stage=="predict":
        generate_cases(a.root,a.out,a.role,a.index,a.shards)
    elif a.stage=="fold":
        number_fold(a.root,a.out,a.index)
    elif a.stage=="select":
        selection(a.root,a.out)
    else:
        number_historical(a.root,a.out,a.index)
