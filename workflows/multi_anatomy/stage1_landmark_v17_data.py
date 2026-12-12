"""Build fold-compatible measured inputs and qualified evaluator targets."""

from pathlib import Path

import numpy as np
import torch

from run_stage1_confirmation import file_sha256
from .stage1_landmark_v6_data import check, fusion_membership, sealed
from .stage1_landmark_v81_data import emit, receipt
from .stage1_landmark_v92_evaluate import npz
from .stage1_model_a_v2 import Sample, columns, model_for, reconstruct
from .stage1_model_a_v2_evaluate import Geometry
from .stage1_model_a_v3 import configuration
from .stage1_multilane_clouds import read_cloud


V3="stage1-model-a-v3-20261211"
V139="stage1-model-b-v13-9-20261208"
SPEC=Path("experiments/multi_anatomy/stage1_model_b_v17/protocol.json")
FOLDS=tuple(f"fold-{i}" for i in range(4))
ARMS=("E2","E3","E4")


def paths(root,out,stage,sid,domain):
    v3=root/V3
    manifest=sealed(out/"plan.json")
    if domain=="D0":
        return Path(manifest["cases"][sid]["cloud_archive"])
    if stage=="final" or sid in manifest["splits"][stage]["held"]:
        return v3/"reconstruction"/"A2"/sid
    return out/"upstream"/stage/"reconstruction"/"A2"/sid


def verify_dependencies(card, allowed, held):
    deps=set().union(*(set(card["split"][k]) for k in ("fit","selection","calibration")))
    if deps.intersection(held) or not deps.issubset(allowed):
        raise ValueError("Model A lineage reaches an excluded Model B anatomy")
    return sorted(deps)


def plan(root,out):
    v3=root/V3
    prior=sealed(v3/"plan.json")
    data=sealed(v3/"dataset.json")
    cloud=sealed(v3/"reconstruction_lock.json")
    d28=prior["d28"]
    if len(data["cases"])!=44 or len(d28)!=28:
        raise ValueError("Unexpected evaluated cohort")
    folds={}
    lineage={}
    for stage in (*FOLDS,"final"):
        card=sealed(v3/"fits"/stage/"A2"/"seal.json")
        check(v3/"fits"/stage/"A2"/"checkpoint.pt",card["checkpoint"])
        split=card["split"]
        outer=sorted(set(split["fit"]+split["selection"]+split["calibration"]))
        lineage[stage]={"dependencies":verify_dependencies(card,outer,split["held"]),
                        "checkpoint":card["checkpoint"],"threshold":card["threshold"]}
        folds[stage]={"fit":split["fit"],"inner":split["selection"]+split["calibration"],
                      "held":split["held"],"outer_fit":outer}
    if sorted(s for f in FOLDS for s in folds[f]["held"])!=d28 or folds["final"]["fit"]!=d28:
        raise ValueError("D28 or fold coverage changed")
    # The final fitting arm reuses all 28 out-of-fold A2 clouds, and historical cases use final A2.
    for sid in data["cases"]:
        path=v3/"reconstruction"/"A2"/sid/"actor.json"
        check(path,cloud["actors"]["A2"][sid])
        inference=sealed(path.with_name("inference.json"))
        stage=next((f for f in FOLDS if sid in folds[f]["held"]),"final")
        if inference["checkpoint"]!=lineage[stage]["checkpoint"] or inference["stage"]!=stage:
            raise ValueError(f"Incorrect A2 cloud ancestry for {sid}")
    ckpt=root/V139/"models"/"J-Long"/"J1"
    old=sealed(ckpt/"training.json")
    check(ckpt/"checkpoint.pt",old["checkpoint_sha256"])
    record={"splits":folds,"model_a":lineage,"archive_model_a":prior["ancestry"],
            "archived_jlong":old,"cases":data["cases"],"protocol":file_sha256(SPEC),
            "v3_dataset":file_sha256(v3/"dataset.json"),"v3_clouds":file_sha256(v3/"reconstruction_lock.json"),
            "scratch":True}
    receipt(out/"plan.json",record)
    return record


def archived_lineage(root,manifest):
    audit_path=root/V139/"training_audit.json"
    split_path=root/"stage1-model-b-v11-1-20261207"/"split.json"
    audit,split=sealed(audit_path),sealed(split_path)
    direct=manifest["archived_jlong"]["training"]
    if audit["initialization"]!=split["initialization"] or direct!=audit["parents"] or direct!=split["training"]:
        raise ValueError("Archived J-Long training and initialization receipts disagree")
    for value in audit["initialization"].values():
        check(Path(value["path"]),value["sha256"])
    inherited=split["initialization_roles"]
    dependencies=set(direct).union(*(set(ids) for ids in inherited.values()))
    target=manifest["splits"]["final"]
    if dependencies.intersection(target["held"]):
        raise ValueError("Archived J-Long dependencies overlap the historical control holdout")
    eligible=sorted(set(target["fit"])-dependencies)
    if sorted(set(target["fit"])-set(direct))!=eligible:
        raise ValueError("Inherited J-Long dependencies change the downstream control fitting partition")
    return {"checkpoint":manifest["archived_jlong"]["checkpoint_sha256"],"direct":direct,
            "initialization":audit["initialization"],"inherited":inherited,
            "dependencies":sorted(dependencies),"eligible_control_fit":eligible,
            "training_audit_sha256":file_sha256(audit_path),"initial_split_sha256":file_sha256(split_path)}


def materialize(root,out,stage,parameters):
    if stage=="final":
        return
    v3=root/V3
    data=sealed(v3/"dataset.json")
    split=parameters["splits"][stage]
    spec=parameters["model_a"][stage]
    checkpoint=v3/"fits"/stage/"A2"/"checkpoint.pt"
    check(checkpoint,spec["checkpoint"])
    ctx=out/"upstream"/stage
    model=model_for("MA3").cuda().eval()
    model.load_state_dict(torch.load(checkpoint,weights_only=True,map_location="cuda"))
    cfg=configuration()
    for sid in split["outer_fit"]:
        dest=paths(root,out,stage,sid,"D1")
        stamp=dest/"inference.json"
        if stamp.with_suffix(".sha256").exists():
            prior=sealed(stamp)
            if prior["checkpoint"]!=spec["checkpoint"]:
                raise ValueError("Mismatched fitting cloud checkpoint")
            check(dest/"actor.json",prior["cloud_receipt"])
            continue
        sample=Sample(v3,sid,data)
        decoded=columns(model,sample,np.arange(len(sample.images)),cfg)
        reconstruct(ctx,sid,"A2",sample,decoded,spec["threshold"],cfg)
        receipt(stamp,{"checkpoint":spec["checkpoint"],"fit_dependencies":spec["dependencies"],
                       "cloud_receipt":file_sha256(dest/"actor.json"),"stage":stage})
        print("Compatible A2 cloud",stage,sid,flush=True)


def measured(path):
    seal=sealed(path/"actor.json")
    for name in ("A_raw.npz","A_fused.npz"):
        check(path/name,seal["files"][name])
    raw,fused=(read_cloud(path/f"A_{part}.npz") for part in ("raw","fused"))
    index=fusion_membership(raw,fused,1.5)
    return raw,fused,index


def qualification(root,out,stage,sid,domain,parameters):
    cloud=paths(root,out,stage,sid,domain)
    target=out/"targets"/stage/domain/f"{sid}.npz"
    stamp=target.with_suffix(".json")
    source=file_sha256(cloud/"actor.json")
    if stamp.with_suffix(".sha256").exists():
        row=sealed(stamp)
        check(target,row["sha256"])
        if row["cloud_receipt"]!=source:
            raise ValueError("Qualified labels do not match the actor geometry")
        return npz(target)
    raw,fused,index=measured(cloud)
    case=parameters["cases"][sid]
    geom=Geometry(root,sid,case,npz(root/V3/"supervision"/sid/"rays.npz"))
    ref,receipt_=geom.native(raw,fused,{"raw_to_fused":index})
    result={k:ref[k] for k in ("owner","part","side","lumbar","sacrum","joint","truth")}
    result["vertex_index"]=np.arange(len(fused["xyz_mm"]))
    target.parent.mkdir(parents=True,exist_ok=True)
    sha=emit(target,**result)
    parts=[int((ref["part"]==i).sum()) for i in range(4)]
    receipt(stamp,{"sha256":sha,"cloud_receipt":source,"anatomy":sid,"domain":domain,
        "stage":stage,"measured_points":len(result["vertex_index"]),"semantic_points":parts,
        "instance_points":[int(((ref["truth"]>=0)&(ref["part"]==i)).sum()) for i in range(3)],
        "instances":[len(np.unique(ref["truth"][(ref["truth"]>=0)&(ref["part"]==i)])) for i in range(3)],
        "ignored":int(np.count_nonzero(ref["part"]<0)),"transfer":receipt_})
    return result
