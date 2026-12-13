"""Export the V24 representation inspector in the existing Pipeline Replay."""

import argparse
from base64 import b64decode
import os
from pathlib import Path
from shutil import copy2,copytree

import numpy as np

from run_stage1_confirmation import file_sha256
from .stage1_landmark_v6_data import check,sealed
from .stage1_landmark_v20_review import package
from .stage1_landmark_v24 import PROTOCOL,lock
from .stage1_landmark_v24_metrics import oracle
from .stage1_landmark_v81_data import json_value,receipt
from .stage1_landmark_v92_evaluate import npz
from .stage1_model_a_v3_review import UI,js,packed,read_js

RELEASE = "MODEL_B_V24_REPRESENTATION_CLUSTERING_REVIEW.zip"


def feature_plot(embedding):
    e = embedding.astype(np.float64)
    x = e-e.mean(0)
    _,_,v = np.linalg.svd(x,full_matrices=False)
    sign = np.sign(v[np.arange(2),np.argmax(abs(v[:2]),axis=1)])
    return (x@v[:2].T)*sign


def clusters(xyz,membership):
    return {int(k):{"count":int((m:=membership==k).sum()),
                     "extent":np.percentile(xyz[m],90,axis=0)-np.percentile(xyz[m],10,axis=0),
                     "center":np.median(xyz[m],axis=0)} for k in np.unique(membership[membership>=0])}


def viewer(root,out):
    lock(out)
    gate = sealed(out/"decoder_gate.json")
    old = root/"stage1-model-b-v23"/"review"/"viewer"
    target = out/"review"/"viewer"
    target.mkdir(parents=True,exist_ok=True)
    for key in ("cases","isaac-sim"):
        if not (target/key).exists():
            copytree(old/key,target/key,copy_function=os.link)
    for p in old.iterdir():
        if p.is_file():
            copy2(p,target/p.name)
    copy2(UI/"viewer.js",target/"viewer.js")
    html = (UI/"index.html").read_text().replace("<!-- review-configurations -->",'<script defer src="configurations.js"></script>')
    (target/"index.html").write_text(html)
    config = read_js(old/"configurations.js","SONO_CONFIGS")
    config["labels"]["V24"] = "V24 · Representation audit"
    config["representationAudit"] = {"V24":True}
    labels = {"R1":"Archived J-Long · A2 · G0","R2":"V17 Model B · A2 · G0",
              "G1":"V24 · Spatial components","G2":"V24 · Embedding basins",
              "G3":"V24 · Omitted-support recovery","G4":"V24 · Spatial split and recovery"}
    cases = {}
    for sid in sorted(config["cases"]):
        row = sealed(out/"evaluator"/f"{sid}.json")
        data_path = out/"evaluator"/f"{sid}.npz"
        check(data_path,row["arrays_sha256"])
        data = npz(data_path)
        routes = config["routes"][sid]
        routes["V24"] = routes["V23"]
        config["cases"][sid].append("V24")
        folder = target/"cases"/sid
        original = read_js(folder/f'{routes["V24"]}.js',"SONO_CASE")
        xyz = np.frombuffer(b64decode(original["xyz"]),dtype="<f4").reshape(-1,3)
        idx = np.frombuffer(b64decode(original["vertex"]),dtype="<u4")
        predictions = {}
        for rep in ("R1","R2"):
            source = row["reps"][rep]
            path = Path(source["folder"])/"prediction.npz"
            check(path,source["prediction_sha256"])
            pred = npz(path)
            np.testing.assert_array_equal(pred["vertex_index"],idx)
            np.testing.assert_array_equal(pred["xyz_mm"],xyz)
            predictions[rep] = pred
        membership = {r:p["membership"] for r,p in predictions.items()}
        if gate["arms"]:
            path = out/"decoder"/"actor"/f"{sid}.npz"
            card = sealed(path.with_suffix(".json"))
            check(path,card["sha256"])
            loaded = npz(path)
            np.testing.assert_array_equal(loaded["vertex_index"],idx)
            membership.update({k:loaded[k] for k in gate["arms"]})
        methods,representations,actor,evaluator = {},{},{},{}
        for arm,member in membership.items():
            key = f"V24{arm}"
            rep = arm if arm in predictions else "R2"
            pred = predictions[rep]
            q = data[f"{rep}_qualified"]
            owner = data[f"{rep}_owner"]
            _,correct = oracle(member,owner,q)
            proposed = arm not in predictions
            values = np.zeros_like(pred["level"]) if proposed else pred["level"]
            config["methods"][key] = [labels[arm],"Representation diagnostic, measured clusters only" if proposed
                                      else "Frozen baseline representation and numbering"]
            methods[key] = {"values":packed(values,"u1"),"representation":key,
                            "measuredAssigned":int((member>=0).sum()),"measuredTotal":len(idx)}
            representations[key] = {"membership":packed(member,"<i4"),"semantic":packed(pred["semantic"],"u1")}
            actor[key] = {"embedding":rep,"clusters":clusters(xyz,member)}
            lines = {}
            for g in np.unique(member[member>=0]):
                at = q&(member==g)
                hist = np.bincount(owner[at],minlength=6)[1:]
                lines[int(g)] = {"counts":hist,"oracle_loss":int(hist.sum()-hist.max())}
            evaluator[key] = {"clusters":lines,"unclustered":int((q&(member<0)).sum()),
                              "oracle":int(correct.sum()),"qualified":int(q.sum())}
        response = {"case":sid,"methods":methods,"representations":representations,"arms":actor,
                    "features":{r:packed(feature_plot(p["embedding"]),"<f4") for r,p in predictions.items()},
                    "confidence":{r:packed(p["probability"].max(1),"<f4") for r,p in predictions.items()}}
        target_eval = {"case":sid,"arms":evaluator,"owner":packed(data["R2_owner"],"u1"),
                       "qualified":packed(data["R2_qualified"],"u1")}
        a,e = (folder/f"representation-{mode}.js" for mode in ("actor","evaluator"))
        js(a,"SONO_REPRESENTATION_ACTOR",json_value(response))
        js(e,"SONO_REPRESENTATION_EVALUATOR",json_value(target_eval))
        cases[sid] = {"dataset":routes["V24"],"vertices":len(idx),
                      "actor_sha256":file_sha256(a),"evaluator_sha256":file_sha256(e)}
    if len(cases)!=44:
        raise ValueError("Incomplete archived replay")
    js(target/"configurations.js","SONO_CONFIGS",config)
    guide = ("# V24 Representation audit\n\nOpen **viewer/index.html** and select V24 under Reconstruction. "
             "In the representation selector compare archived J-Long, V17 and available measured decoder diagnostics. "
             "Use the representation inspector to choose semantic, cluster or unclustered views. "
             "The embedding display uses two case-local components with independent axes per checkpoint. "
             "Enable Reference to load qualified ownership, mixed-cluster colors and per-cluster level-oracle losses. "
             "Proposed decoder memberships are representation diagnostics without inherited final vertebral labels.\n")
    for p in (out/"review"/"START_HERE.md",target/"START_HERE.md"):
        p.write_text(guide)
    receipt(out/"review"/"manifest.json",{"cases":cases,"config":file_sha256(target/"configurations.js"),
            "viewer_js":file_sha256(target/"viewer.js"),"lock":file_sha256(out/"protocol_lock.json")})
    print("Verified 44 representation payloads on the exact measured arrays",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("action",choices=("viewer","package"))
    p.add_argument("--destination",type=Path)
    a=p.parse_args()
    if a.action=="viewer":
        viewer(a.root,a.out)
    else:
        package(a.out,RELEASE,PROTOCOL,"PHASE1_MODEL_B_V24*",("decoder",),destination=a.destination)
