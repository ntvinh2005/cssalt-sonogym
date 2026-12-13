"""Publish the V23 association inspector using the archived replay frames and coordinates."""

import argparse
from base64 import b64decode
import os
from pathlib import Path
from shutil import copy2,copytree

import numpy as np

from run_stage1_confirmation import file_sha256,read_json
from .stage1_landmark_v6_data import check,sealed
from .stage1_landmark_v164_actor import point_labels,point_signature
from .stage1_landmark_v20_review import package
from .stage1_landmark_v21 import PROTOCOL as V21,scene
from .stage1_landmark_v23 import AXIS,PROTOCOL,lock
from .stage1_landmark_v81_data import json_value,receipt
from .stage1_model_a_v3_review import UI,js,packed,read_js

RELEASE = "MODEL_B_V23_JOINT_LANDMARK_ASSOCIATION_REVIEW.zip"


def graph_layer(row):
    return {"groups":row["hypotheses"],"nodes":row["nodes"],"initial":row["belief"]["P3"],
            "propagated":row["belief"]["P5"],"counterfactual":row["null"]["P5"]}


def viewer(root,out):
    cfg = read_json(PROTOCOL)
    lock(out)
    old = root/cfg["v22"]/"review"/"viewer"
    target = out/"review"/"viewer"
    target.mkdir(parents=True,exist_ok=True)
    for name in ("cases","isaac-sim"):
        if not (target/name).exists():
            copytree(old/name,target/name,copy_function=os.link)
    for p in old.iterdir():
        if p.is_file():
            copy2(p,target/p.name)
    copy2(UI/"viewer.js",target/"viewer.js")
    config = read_js(old/"configurations.js","SONO_CONFIGS")
    config["labels"]["V23"] = "V23 · Joint landmark association"
    config["correspondence"] = {"V23":True}
    config["propagation"]["V23"] = config["factor"]["V23"] = True
    config["methods"].update({f"V23{name}":label for name,label in {
        "T0":["R2 original map","Frozen same-representation baseline"],
        "T3":["V23 direct joint association","Diagnostic without propagation"],
        "T4":["V23 propagated association","Diagnostic with frozen V22 propagation"],
        "T5":["V23 guarded map","Joint correspondence with V22 safeguards"]}.items()})
    fingerprints = {}
    v21 = read_json(V21)
    for sid in sorted(config["cases"]):
        actor_file = out/"actor"/f"{sid}.json"
        actor = sealed(actor_file)
        ev = sealed(out/"evaluator"/f"{sid}.json")
        check(actor_file,ev["actor_sha256"])
        _,pred,_,_,pool,nodes,_,_,_ = scene(root,v21,sid)
        config["cases"][sid].append("V23")
        route = config["routes"][sid]
        route["V23"] = route["V22"]
        case = target/"cases"/sid
        b = read_js(case/f'{route["V23"]}.js',"SONO_CASE")
        xyz = np.frombuffer(b64decode(b["xyz"]),dtype="<f4").reshape(-1,3)
        np.testing.assert_array_equal(xyz,pred["xyz_mm"])
        np.testing.assert_array_equal(np.frombuffer(b64decode(b["vertex"]),dtype="<u4"),pred["vertex_index"])
        methods,finger = {},{}
        for name in ("T0","T3","T4","T5"):
            levels = point_labels(pred["membership"],pool[actor["choices"][name]])
            methods[f"V23{name}"] = {"values":packed(levels,"u1"),"representation":"J-Long",
                                    "anchor":b["methods"]["P2"]["anchor"],
                                    "measuredAssigned":int(np.count_nonzero(levels)),"measuredTotal":len(levels)}
            finger[name] = point_signature(pred["vertex_index"],levels)
        layers = {k:graph_layer(actor["arms"][k]["state"]) for k in ("J0","J5")}
        layers["J0"]["groups"] = actor["arms"]["J0"]["hypotheses"]
        audit = []
        for view in actor["arms"]["J5"]["audit"]:
            audit.append({"mode":view["mode"],"reason":view["reason"],"identity_verified":view["identity_verified"],
                          "regions":[{"id":a["id"],"center":np.asarray(a["center"])*AXIS,"cost":a["cost"],
                                      "corroborating_views":a["verified_views"],
                                      "local":np.asarray([v["nearest_vertex_mm"] for v in a["views"]])*AXIS}
                                     for a in view["sacrum"]]})
        response = {"case":sid,"methods":methods,"choices":actor["choices"],"reason":actor["reason"],
                    "views":layers,"audit":audit,"nodePart":{i:n["part"] for i,n in nodes.items()}}
        evidence = {"case":sid,"modes":ev["identity"]["modes"],
                    "views":{k:graph_layer(ev["oracle"][k]) for k in ("O5","O6")},
                    "oracleLumbar":{k:ev["selection"][k]["lumbar"] for k in ("O1","O4","O5","O6")}}
        a_path = case/"correspondence-actor.js"
        e_path = case/"correspondence-evaluator.js"
        js(a_path,"SONO_CORRESPONDENCE_ACTOR",json_value(response))
        js(e_path,"SONO_CORRESPONDENCE_EVALUATOR",json_value(evidence))
        fingerprints[sid] = {"dataset":route["V23"],"vertices":len(xyz),"maps":finger,
                             "actor_sha256":file_sha256(a_path),"evaluator_sha256":file_sha256(e_path)}
    if len(fingerprints)!=44:
        raise ValueError("Incomplete review population")
    js(target/"configurations.js","SONO_CONFIGS",config)
    instructions = ("# Joint landmark association review\n\nOpen **viewer/index.html**. "
                    "Choose **V23 · Joint landmark association** under Reconstruction. "
                    "Use **Anatomical factor graph** to compare V22 and V23 associations, "
                    "select a measured cluster and inspect its two belief distributions. "
                    "Reference adds evaluator-only ideal correspondence and mode identities. "
                    "Recorded B-mode and the existing L5/S1 margin colors are available in Scan.\n")
    for path in (target/"START_HERE.md",out/"review"/"START_HERE.md"):
        path.write_text(instructions)
    receipt(out/"review"/"manifest.json",{"cases":fingerprints,"viewer_config":file_sha256(target/"configurations.js"),
        "viewer_js":file_sha256(target/"viewer.js"),"lock":file_sha256(out/"interface_lock.json")})
    print("Verified 44 exact geometries, V23 assignments and separated evaluator layers",flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("action",choices=("viewer","package"))
    p.add_argument("--destination",type=Path)
    a = p.parse_args()
    if a.action=="viewer":
        viewer(a.root,a.out)
    else:
        package(a.out,RELEASE,PROTOCOL,"PHASE1_MODEL_B_V23*",destination=a.destination)
