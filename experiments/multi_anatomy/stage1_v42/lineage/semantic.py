"""Materialize separate truth and cross-fitted anatomical model outputs."""

import argparse
from itertools import combinations
import json
from pathlib import Path

import numpy as np
import torch

from experiments.multi_anatomy.stage1_v39.structure.archives import arrays, digest, sealed, verified
from workflows.multi_anatomy.stage1_landmark_v11_data import V9, V91
from workflows.multi_anatomy.stage1_landmark_v11_model import centered, geometry
from workflows.multi_anatomy.stage1_landmark_v17 import Fit, decode_case
from workflows.multi_anatomy.stage1_landmark_v17_data import SPEC
from workflows.multi_anatomy.stage1_landmark_v9_model import supervision
from workflows.multi_anatomy.stage1_model_a_v2_evaluate import Geometry
from workflows.multi_anatomy.stage1_multilane_clouds import fuse
from .reconstruct import write


BLOCKS=4
PASSES=36
SEED=170017


def roles(path):
    raw=json.loads(path.read_text())
    if isinstance(raw,dict):
        raw=raw["folds"]
    fit,validation,test=set(),set(),set()
    for f in raw:
        fit_, val, test_=map(set,(f["fit"],f["validation"],f["test"]))
        if fit_ & (val | test_) or val & test_:
            raise ValueError("Overlapping anatomy roles")
        if test & test_:
            raise ValueError("Case appears in two outer test groups")
        fit.update(fit_)
        validation.update(val)
        test.update(test_)
    if len(raw)!=5 or len(test)!=44 or (fit|validation)!=test:
        raise ValueError("Changed five-fold anatomy universe")
    return raw


def blocks(fold):
    fit=sorted(fold["fit"])
    return [fit[i::BLOCKS] for i in range(BLOCKS)]


def mark(omitted):
    return "all" if not omitted else "omit-"+"-".join(map(str,sorted(omitted)))


def input_paths(args, case):
    folder=args.out/args.detector/"measured"/case
    return folder/"actor.json",folder/"observations.npz"


def qualify(args):
    ds=args.historical/"stage1-model-a-v3-20261211"
    data=sealed(ds/"dataset.json")["cases"]
    canonical=roles(args.folds)
    if set().union(*(set(f["test"]) for f in canonical)) != set(data):
        raise ValueError("Evaluator universe differs from measured universe")
    for case in sorted(data):
        record,path=input_paths(args,case)
        src=json.loads(record.read_text())
        verified(path,src["observations_sha256"])
        dest=args.out/args.detector/"supervision"/case
        dst,stamp=dest/"reference.npz",dest/"supervision.json"
        if stamp.exists():
            prev=json.loads(stamp.read_text())
            verified(dst,prev["reference_sha256"])
            if prev["actor_sha256"]!=src["observations_sha256"]:
                raise ValueError("Labels no longer align to frozen geometry")
            continue
        dest.mkdir(parents=True,exist_ok=True)
        obs=arrays(path)
        n=len(obs["xyz"])
        if n:
            ray=ds/"supervision"/case/"rays.npz"
            verified(ray,data[case]["files"]["rays.npz"])
            geom=Geometry(args.historical,case,data[case],arrays(ray))
            raw={k[4:]:v for k,v in obs.items() if k.startswith("raw_") and k!="raw_to_fused"}
            fused=fuse(raw,1.5)
            np.testing.assert_array_equal(fused["xyz_mm"],obs["xyz"])
            ref,report=geom.native(raw,fused,{"raw_to_fused":obs["raw_to_fused"]})
            fields={k:ref[k] for k in ("owner","part","side","truth","lumbar","sacrum","joint")}
            qualified=int((fields["part"]>=0).sum())
        else:
            report={"reason":"no measured vertices"}
            fields={k: np.empty(0,np.int64) for k in ("owner","part","side","truth","lumbar","sacrum","joint")}
            qualified=0
        np.savez_compressed(dst,vertex=obs["vertex"],**fields)
        write(stamp,dict(case=case,reference_sha256=digest(dst),actor_sha256=src["observations_sha256"],
                         qualified=qualified,vertices=n,diagnostic=report))
        print("QUALIFIED",args.detector,case,n,qualified,flush=True)


def scene(args,case,device,instance_cfg,supervised):
    record,path=input_paths(args,case)
    raw=json.loads(record.read_text())
    verified(path,raw["observations_sha256"])
    obs=arrays(path)
    xyz=obs["xyz"]
    labels=None
    if supervised:
        root=args.out/args.detector/"supervision"/case
        stamp=json.loads((root/"supervision.json").read_text())
        if stamp["actor_sha256"]!=raw["observations_sha256"]:
            raise ValueError("Actor/target geometry mismatch")
        src=root/"reference.npz"
        verified(src,stamp["reference_sha256"])
        labels=arrays(src)
        np.testing.assert_array_equal(labels["vertex"],obs["vertex"])
    if not len(xyz):
        return None,labels,raw
    t=lambda item: torch.as_tensor(item,device=device)
    examples=dict(xyz=xyz,shape=t(centered(xyz,instance_cfg)),geometry=geometry(xyz,device),
                  vertex_index=obs["vertex"],raw_to_fused=obs["raw_to_fused"])
    if supervised:
        examples.update(target=t(labels["part"].astype(np.int64)),semantic_count=int((labels["part"]>=0).sum()),
                        pairs=[(t(i),t(g),n,t(p),t(q)) for i,g,n,p,q in supervision(
                            xyz,labels["truth"],labels["part"],instance_cfg["hard_negative_distance_mm"],61)])
    return examples,labels,raw


def semantic(args):
    folds=roles(args.folds)
    device=torch.device("cuda")
    cfg=json.loads(SPEC.read_text())
    instance=json.loads(V9.read_text())
    decoder=dict(decoder=json.loads(V91.read_text()),decoder_factor=1.)
    for fold in folds:
        f=fold["fold"]
        if args.fold is not None and f not in args.fold:
            continue
        directory=args.out/args.detector/f"fold-{f}"
        split=blocks(fold)
        examples={}
        evaluated={}
        for case in sorted(fold["fit"]):
            item,labels,_=scene(args,case,device,instance,True)
            if item is not None and item["semantic_count"]:
                examples[case]={"D1":item}
        for case in sorted(fold["test"]+fold["validation"]):
            evaluated[case]=scene(args,case,device,instance,False)[0]
        exclusion_sets=[x for size in range(4) for x in combinations(range(BLOCKS),size)]
        for omitted in exclusion_sets:
            name=mark(omitted)
            train=sorted(s for i,k in enumerate(split) if i not in omitted for s in k if s in examples)
            held=(sorted(fold["test"]+fold["validation"]) if not omitted else
                  sorted(s for j in omitted for s in split[j]))
            if not train:
                raise ValueError(f"No qualified measured training targets for {f} {name}")
            folder=directory/"semantic"/name
            card=folder/"fit.json"
            prior=directory/"semantic/plan.json"
            write(prior,dict(fold=fold,blocks=split,split_sha256=digest(args.folds),
                             model="scratch J-Long R2/M1 without fitted initialization",passes=PASSES))
            seed=SEED+100*f+sum(1<<k for k in omitted)
            worker=Fit("E3",folder,device,cfg,seed)
            if not card.exists():
                worker.advance(PASSES,{c:examples[c] for c in train},None,decoder,cfg,seed,final=True)
                write(card,dict(fit=train,held=held,outer_test=fold["test"],outer_validation=fold["validation"],
                                seed=seed,checkpoint_sha256=digest(worker.checkpoint),init=None,
                                source_detectors_sorted=sorted({json.loads(input_paths(args,c)[0].read_text())["checkpoint_sha256"] for c in train}),
                                history_sha256=digest(worker.dest/"history.json"),updates=len(train)*PASSES,
                                det_influence=json.loads((args.out/"scratch_receipt.json").read_text())["fitting"] if args.detector=="scratch" else []))
                print("JLONG",args.detector,f,name,len(train),len(held),len(train)*PASSES,flush=True)
            fit_seal=json.loads(card.read_text())
            verified(worker.checkpoint,fit_seal["checkpoint_sha256"])
            if train!=fit_seal["fit"] or held!=fit_seal["held"]:
                raise ValueError("Changed J-Long model role")
            worker.model.load_state_dict(torch.load(worker.checkpoint,map_location=device,weights_only=True))
            worker.model.eval()
            prediction={}
            for case in held:
                obs_file=input_paths(args,case)[1]
                row=evaluated.get(case) if case in evaluated else (examples[case]["D1"] if case in examples else scene(args,case,device,instance,False)[0])
                if row is None:
                    v=arrays(obs_file)
                    pred=dict(xyz_mm=v["xyz"],vertex_index=v["vertex"],raw_to_fused=v["raw_to_fused"],semantic=np.empty(0,np.int8),
                              membership=np.empty(0,np.int32),embedding=np.empty((0,8),np.float32),probability=np.empty((0,4),np.float32))
                else:
                    pred=decode_case(worker.model,row,decoder)
                dest=folder/"held"/f"{case}.npz"
                dest.parent.mkdir(parents=True,exist_ok=True)
                np.savez_compressed(dest,**pred)
                prediction[case]=dict(prediction_sha256=digest(dest),measured_sha256=digest(obs_file))
            write(folder/"actor.json",dict(fit_sha256=digest(card),checkpoint_sha256=fit_seal["checkpoint_sha256"],
                                         dispatch=prediction))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("qualify","semantic"))
    for key in ("out","historical","folds"):
        p.add_argument("--"+key,type=Path,required=True)
    p.add_argument("--detector",default="scratch")
    p.add_argument("--fold",nargs="+",type=int)
    args=p.parse_args()
    torch.set_num_threads(1)
    {"qualify":qualify,"semantic":semantic}[args.stage](args)


if __name__=="__main__":
    main()
