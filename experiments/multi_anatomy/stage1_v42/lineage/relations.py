"""Refit signed E2 relations and create doubly excluded upstream observation banks."""

import argparse
from itertools import combinations
import json
from pathlib import Path

import numpy as np

from experiments.multi_anatomy.stage1_v39.structure.archives import arrays, digest, sealed, verified
from workflows.multi_anatomy.stage1_landmark_v13_evaluate import maps
from workflows.multi_anatomy.stage1_landmark_v131_run import qualified_anchor
from workflows.multi_anatomy.stage1_landmark_v134b_priors import central_geometry, overview, per_arm, qualified_owners
from workflows.multi_anatomy.stage1_landmark_v134b_run import config
from workflows.multi_anatomy.stage1_landmark_v134b_rules import Numbering
from workflows.multi_anatomy.stage1_landmark_v161_graph import topology
from workflows.multi_anatomy.stage1_landmark_v162_decode import absolute, forest
from workflows.multi_anatomy.stage1_landmark_v162_relation import (
    design, fit, fitting_scenes, probability, symmetric_logits,
)
from workflows.multi_anatomy.stage1_landmark_v17 import reference_rows
from workflows.multi_anatomy.stage1_model_a_v2_actor import measurement

from .reconstruct import write
from .semantic import BLOCKS, blocks, input_paths, mark, roles


E2_L2=.05
E2_TEMP=1.
E2_CONFIDENCE=.65
E2_EXTRA=.30


def read(path):
    return json.loads(path.read_text())


def model_raw(value):
    return {k[4:]:v for k,v in value.items() if k.startswith("raw_") and k!="raw_to_fused"}


def sealed_prediction(args, folder, omitted, case, protected):
    src=folder/"semantic"/mark(omitted)
    card=src/"fit.json"
    seal=read(src/"actor.json")
    verified(card,seal["fit_sha256"])
    weight=src/"E3/checkpoint.pt"
    verified(weight,seal["checkpoint_sha256"])
    provenance=read(card)
    involved=set(provenance["fit"])|set(provenance["det_influence"])
    if involved & (set(protected)|{case}) or case not in provenance["held"]:
        raise ValueError("Recursive semantic or detector ancestry reaches protected anatomy")
    pred_path=src/"held"/f"{case}.npz"
    observed_sha=seal["dispatch"][case]["measured_sha256"]
    verified(pred_path,seal["dispatch"][case]["prediction_sha256"])
    verified(input_paths(args,case)[1],observed_sha)
    return arrays(pred_path), observed_sha, involved, digest(card)


def make_record(args,folder,excluded,case,protected):
    pred,obs,deps,model_sha=sealed_prediction(args,folder,excluded,case,protected)
    n=len(pred["xyz_mm"])
    if n<12:
        return None,dict(semantic_fit_sha256=model_sha,upstream_fit=sorted(deps),reason="insufficient support")
    observed=arrays(input_paths(args,case)[1])
    raw=model_raw(observed)
    x,_,public=measurement(pred,raw,observed["raw_to_fused"])
    target=args.out/args.detector/"supervision"/case
    qualify=read(target/"supervision.json")
    if qualify["actor_sha256"]!=obs:
        raise ValueError("Training evaluator references another observation cloud")
    verified(target/"reference.npz",qualify["reference_sha256"])
    ref=arrays(target/"reference.npz")
    np.testing.assert_array_equal(pred["vertex_index"],ref["vertex"])
    ref["references"]=reference_rows(ref,pred["xyz_mm"])
    reference=dict(centers=central_geometry(x,ref),reference_edge=qualified_anchor(x,ref,config()[1]),
                   owners={"J-Long":qualified_owners(pred,public["rows"],ref)})
    return ({"J-Long":public},reference),dict(semantic_fit_sha256=model_sha,upstream_fit=sorted(deps),
                                             label_sha256=qualify["reference_sha256"])


def fit_e2(args, fold, split, folder, omitted, settings):
    old, _, _, _, graph, solver=settings
    records={}
    ancestry={}
    protected=set(fold["test"])|set(fold["validation"])
    protected |= {s for j in omitted for s in split[j]}
    for k,subject_group in enumerate(split):
        if k in omitted:
            continue
        for case in subject_group:
            use={*omitted,k}
            row,receipt=make_record(args,folder,use,case,protected)
            if row is not None:
                records[case]=row
            ancestry[case]=receipt
    result=dict(stats=None,model=None,direct_fit=sorted(records),excluded=sorted(protected),
                source_ancestry=ancestry,hyperparameters=dict(l2=E2_L2,temperature=E2_TEMP,
                confidence=E2_CONFIDENCE,extra_weight=E2_EXTRA),reason=None)
    try:
        stats=per_arm(records,"J-Long",overview(records),old)
        result["stats"]=stats
        scenes=fitting_scenes(records,stats,old,graph,solver,extra=True)
        if sum(bool(len(a[3])) for a in scenes.values())<3:
            raise ValueError("Fewer than three fitting anatomies have qualified signed pairs")
        result["model"]=fit(scenes,E2_L2,E2_EXTRA)
    except (ValueError,RuntimeError) as error:
        result["reason"]=str(error)
    return result


def encode_json(value):
    if isinstance(value,np.ndarray):
        return [encode_json(v) for v in value]
    if isinstance(value,np.generic):
        return value.item()
    if isinstance(value,dict):
        return {str(k):encode_json(v) for k,v in value.items()}
    if isinstance(value,(list,tuple)):
        return [encode_json(v) for v in value]
    return value


def decode_baseline(pred, measured, e2, settings):
    old,original,rules,protocol,graph,solver=settings
    n=len(pred["semantic"])
    side,level=np.full(n,-1,np.int8),np.zeros(n,np.int8)
    anchor=None
    chosen="no_fitting_prior"
    n_edges=0
    if n:
        _,_,public=measurement(pred,model_raw(measured),measured["raw_to_fused"])
        anchor=public["anchor"]
        if e2["stats"] is not None:
            nmb=Numbering(public,e2["stats"],old,original,rules,protocol)
            base=nmb.anchor_map()
            base_levels,_,base_sides,_=maps(pred,base)
            level,side=base_levels,base_sides
            anchor=base["anchor"]
            chosen="geometric"
            if e2["model"] is not None and nmb.by_id and anchor["valid"]:
                spacing=nmb.prior["spacing"]
                edges=topology(nmb.by_id,spacing,graph,solver,"E2")
                n_edges=len(edges)
                if edges:
                    x,y,_=design(nmb.by_id,edges,spacing,nmb.priors)
                    p=probability(symmetric_logits(e2["model"],x,y),E2_TEMP)
                    groups,_=forest(nmb.by_id,edges,p,spacing,E2_CONFIDENCE)
                    if groups:
                        attached,_,_=absolute(nmb,[groups],nmb.anchors,solver)
                        added,_,_,_=maps(pred,attached)
                        # P2-style measured routing conservatively fills unresolved assignments.
                        level=np.where(level>0,level,added)
                        chosen="E2_fill"
            nmb.clear()
        else:
            for row in public["rows"]:
                side[pred["membership"]==row["id"]]={None:-1,"L":0,"R":1}[row["side"]]
    if anchor is not None and bool(anchor["valid"]) and anchor.get("anchor_xyz") is not None:
        xyz=np.asarray(anchor["anchor_xyz"],float)*np.asarray(original["coordinate_sign"],float)
        if xyz.shape!=(3,) or not np.isfinite(xyz).all():
            raise ValueError("Invalid measured Sacrum coordinate transform")
        interval=anchor.get("interval")
        uncertainty=float(np.ptp(interval)/2) if interval is not None else 0.
        valid=True
    else:
        xyz=np.full(3,np.nan)
        uncertainty=0.
        valid=False
    expected_side=set(np.unique(side))
    if not expected_side<={-1,0,1}:
        raise ValueError("Geometric laterality convention is not L=0/R=1")
    result=dict(xyz=measured["xyz"],vertex=measured["vertex"],part=pred["semantic"],side=side,
                incumbent_levels=level,membership=pred["membership"],embedding=pred["embedding"],
                anchor_xyz_world=xyz,anchor_valid=np.asarray(valid),anchor_uncertainty_mm=np.asarray(uncertainty))
    result.update({k:measured[k] for k in ("vertex_confidence","vertex_lanes","vertex_observations")})
    return result,dict(reason=chosen,edges=n_edges,assigned=int((level>0).sum()),anchor_valid=valid)


def emit_scope(args,scope,folder,fold,split,fit_bank,settings,protected_block=None):
    result={}
    group_of={case:j for j,block in enumerate(split) for case in block}
    case_list=sorted(group_of) if protected_block is not None else sorted(group_of.keys()|set(fold["validation"])|set(fold["test"]))
    blocked=set() if protected_block is None else set(split[protected_block])
    outer=set(fold["test"])|set(fold["validation"])
    for case in case_list:
        omitted=set() if protected_block is None else {protected_block}
        if case in group_of:
            omitted.add(group_of[case])
        tag=mark(omitted)
        record=fit_bank[tag]
        target,in_stamp=input_paths(args,case)
        pred,observation_sha,sem_deps,sem_receipt=sealed_prediction(args,folder,omitted,case,outer|blocked)
        source=arrays(in_stamp)
        np.testing.assert_array_equal(pred["xyz_mm"],source["xyz"])
        deps=set(record["direct_fit"])|sem_deps
        for ancestor in record["source_ancestry"].values():
            deps.update(ancestor["upstream_fit"])
        if deps&(blocked|outer|{case}):
            raise ValueError("Recursive E2 ancestry reaches an outer/inner evaluation unit")
        act,audit=decode_baseline(pred,source,record,settings)
        out=folder/scope/"actor"/f"{case}.npz"
        out.parent.mkdir(parents=True,exist_ok=True)
        np.savez_compressed(out,**act)
        result[case]=dict(actor_sha256=digest(out),measured_sha256=observation_sha,
                          upstream_fit=sorted(deps),semantic_fit_sha256=sem_receipt,
                          e2_fit_sha256=digest(folder/"relation"/(tag+".json")),**audit)
    destination=folder/scope
    write(destination/"actor_manifest.json",dict(cases=result))
    write(destination/"ancestry.json",dict(
        outer_fit=sorted(fold["fit"]),outer_test=sorted(fold["test"]),validation=sorted(fold["validation"]),
        excluded_source=sorted(blocked),detector=args.detector,cases=result,
        fit_ancestry_recursively_excludes_test_and_case=True,
        patient_alias_crosswalk_available=False,source="scratch J-Long and refitted signed E2"))
    print("CLEAN ACTOR",args.detector,fold["fold"],scope,len(result),sum(r["assigned"] for r in result.values()),flush=True)


def execute(args):
    gpu_source=args.out/args.detector
    solver=sealed(args.historical/"stage1-model-b-v16-0-20261210/protocol.json")
    graph=sealed(args.historical/"stage1-model-b-v16-1-20261210/protocol.json")
    settings=(*config(),graph,solver)
    for fold in roles(args.folds):
        if args.fold is not None and fold["fold"] not in args.fold:
            continue
        folder=gpu_source/f"fold-{fold['fold']}"
        split=blocks(fold)
        fit_bank={}
        for size in range(3):
            for omitted in combinations(range(BLOCKS),size):
                name=mark(omitted)
                item=fit_e2(args,fold,split,folder,omitted,settings)
                write(folder/"relation"/(name+".json"),encode_json(item))
                fit_bank[name]=item
                print("CLEAN E2",args.detector,fold["fold"],name,len(item["direct_fit"]),item["reason"],flush=True)
        emit_scope(args,"outer",folder,fold,split,fit_bank,settings)
        for j in range(BLOCKS):
            emit_scope(args,f"inner-{j}",folder,fold,split,fit_bank,settings,protected_block=j)
    truth={}
    for case in sorted(c for f in roles(args.folds) for c in f["test"]):
        path=gpu_source/"supervision"/case/"supervision.json"
        x=read(path)
        truth[case]=x
    write(gpu_source/"supervision_manifest.json",dict(cases=truth))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("out","historical","folds"):
        p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--detector",default="scratch")
    p.add_argument("--fold",nargs="+",type=int)
    execute(p.parse_args())


if __name__=="__main__":
    main()
