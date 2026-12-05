"""Seal actor-only instance outputs before retrospective scoring."""

import argparse
from itertools import product
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from run_stage1_confirmation import file_sha256, read_json
from .stage1_landmark_v5_model import locations_for_robustness
from .stage1_landmark_v6_data import PROTOCOL, check, read_samples, sealed
from .stage1_landmark_v6_grouping import calibration_key, geometric, group, match_instances
from .stage1_landmark_v6_train import forward, freeze, geometry_inputs, load_model


def perturbed_views(xyz,lane,semantic,seed):
    views=locations_for_robustness(xyz,lane,seed)
    for name, mask in (("unilateral", xyz[:,1] > np.median(xyz[:,1])),
                       ("reduced_longitudinal", xyz[:,0] > np.median(xyz[:,0])),
                       ("SP_evidence_removed",(semantic.argmax(1)!=2)|(semantic[:,2]<.75))):
        views[name]=(xyz[mask],np.flatnonzero(mask))
    # The inherited half-context view uses robot X and duplicates reduced longitudinal.
    views.pop("reduced_context")
    return views


def frozen_e1(v51,seal,sid):
    ref=v51/"predictions"/f"E1-61-{sid}.npz"
    check(ref,seal["arms"]["E1-61"]["sessions"][sid]["sha256"])
    with np.load(ref,allow_pickle=False) as z:
        return z["probability"]


def semantic_geometry(xyz, probability, pars):
    *geometry,threshold=pars
    independent=(1-probability[:,3])>=threshold
    p=np.full(len(xyz),-1,dtype=np.int16)
    c=np.zeros(len(xyz),dtype=np.float32)
    if independent.sum()>=geometry[-1]:
        p[independent],c[independent]=geometric(xyz[independent],*geometry)
        c[independent]*=1-probability[independent,3]
    return p,c


def calibrate_semantic_geometry(source,v51,out,cfg,actor_semantics):
    _,records=read_samples(source,out,{"calibration"},with_labels=True)
    r=records["s1365"]
    prob=frozen_e1(v51,actor_semantics,"s1365")
    trials=[]
    for p in product(cfg["geometry_gap_smoothing_mm"],cfg["geometry_prominence_fraction"],
                     cfg["minimum_cluster_points"],cfg["lumbar_proposal_cutoffs"]):
        y,c=semantic_geometry(r["xyz"],prob,p)
        trials.append(dict(parameters=list(p),metrics=match_instances(r["instance"],y,c)))
    record=dict(selected=max(trials,key=lambda a:calibration_key(a["metrics"])),trials=trials,
                anatomy="s1365",protocol_sha256=file_sha256(PROTOCOL),frozen_semantic_model="E1-61")
    freeze(out/"I0-S.json",record)
    return record


def infer(source,v51,out,device):
    cfg=read_json(PROTOCOL)
    manifest,recs=read_samples(source,out,{"evaluation","training","calibration"},with_labels=False)
    keep={s:r for s,r in recs.items() if r["row"]["role"]!="training" or s=="s0010"}
    cal=sealed(out/"I0.json")
    check(PROTOCOL,cal["protocol_sha256"])
    all_fitted={}
    for arm,seeds in cfg["seeds"].items():
        for seed in seeds:
            name=f"{arm}-{seed}"
            folder=out/"models"/name
            model,meta=load_model(folder,cfg,device,out)
            all_fitted[name]=(model,meta)
    selected=max(all_fitted,key=lambda n:calibration_key(all_fitted[n][1]["selected"]["metrics"]))
    actor_semantics=sealed(v51/"prediction_seal.json")
    cal_semantic=calibrate_semantic_geometry(source,v51,out,cfg,actor_semantics)
    outp=out/"predictions"
    outp.mkdir(exist_ok=True)
    result={}
    geometry_cache={}
    for sid,r in keep.items():
        geometry_cache[sid]=geometry_inputs(r["xyz"],device)
    for name,(model,meta) in {"I0":(None,cal),"I0-S":(None,cal_semantic),**all_fitted}.items():
        entries={}
        for sid,r in keep.items():
            xyz=r["xyz"]
            start=perf_counter()
            params=meta["selected"]["parameters"]
            if name=="I0":
                p,c=geometric(xyz,*params)
                data=dict(instance=p,confidence=c)
            elif name=="I0-S":
                p,c=semantic_geometry(xyz,frozen_e1(v51,actor_semantics,sid),params)
                data=dict(instance=p,confidence=c)
            else:
                e,l,s=forward(model,geometry_cache[sid])
                p,c=group(e,l,*params)
                data=dict(instance=p,confidence=c,embedding=e,lumbar_probability=l)
                if name.startswith(("I2","I3")):
                    data["semantic_probability"]=s
            seconds=perf_counter()-start
            if name in {selected,"I3-61"} and r["row"]["role"]=="evaluation":
                probability=frozen_e1(v51,actor_semantics,sid)
                for kind,(coords,idx) in perturbed_views(xyz,r["lane"],probability,cfg["review_seed"]).items():
                    embed,lum,_=forward(model,geometry_inputs(coords,device))
                    pred,conf=group(embed,lum,*params)
                    data[kind+"_indices"]=idx
                    data[kind+"_instance"]=pred
                    data[kind+"_confidence"]=conf
            dest=outp/f"{name}-{sid}.npz"
            np.savez_compressed(dest,**data)
            entries[sid]={"sha256":file_sha256(dest),"cloud_sha256":r["row"]["cloud_sha256"],"seconds":seconds}
            print(name,sid,len(np.unique(p[p>=0])),round(seconds,3),flush=True)
        receipt=out/f"{name}.json" if name in ("I0","I0-S") else out/"models"/name/"frozen.json"
        result[name]={"sessions":entries,"parameters":meta["selected"]["parameters"],"receipt_sha256":file_sha256(receipt)}
    freeze(out/"prediction_seal.json",{"dataset_sha256":file_sha256(out/"dataset.json"),
           "checkpoint_selection":"s1365 only","calibration_selected_learned":selected,"arms":result,
           "actor_semantic_sources":manifest["semantic_checkpoints"],
           "input_contract":"measured XYZ; public fused lane for perturbation; frozen actor semantic predictions for SP evidence removal"})


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for k in ("source","v51","out"):
        parser.add_argument(k,type=Path)
    parser.add_argument("--device",choices=("cuda","cpu"),default="cuda")
    a=parser.parse_args()
    torch.set_num_threads(2)
    infer(a.source,a.v51,a.out,a.device)
