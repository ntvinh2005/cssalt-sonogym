"""Add V22 inspection layers to the existing V21 Pipeline Replay."""

import argparse
from base64 import b64decode
import os
from pathlib import Path
from shutil import copy2, copytree

import numpy as np

from run_stage1_confirmation import file_sha256, read_json
from .stage1_landmark_v6_data import check, sealed
from .stage1_landmark_v164_actor import point_labels, point_signature
from .stage1_landmark_v21 import PROTOCOL as V21, scene
from .stage1_landmark_v21_review import AXIS
from .stage1_landmark_v22 import PROTOCOL, measured_edges, verify_lock
from .stage1_landmark_v20_review import package
from .stage1_landmark_v81_data import json_value, receipt
from .stage1_model_a_v3_review import UI, js, packed, read_js

RELEASE = "MODEL_B_V22_LANDMARK_CONDITIONED_GRAPH_REVIEW.zip"


def viewer(root, out):
    verify_lock(out)
    source = root/read_json(PROTOCOL)["v21"]/"review"/"viewer"
    target = out/"review"/"viewer"
    target.mkdir(parents=True,exist_ok=True)
    for name in ("cases","isaac-sim"):
        if not (target/name).exists():
            copytree(source/name,target/name,copy_function=os.link)
    for p in source.iterdir():
        if p.is_file():
            copy2(p,target/p.name)
    copy2(UI/"viewer.js",target/"viewer.js")
    cfg = read_js(source/"configurations.js","SONO_CONFIGS")
    cfg["labels"]["V22"] = "V22 · Landmark-conditioned graph"
    cfg["propagation"] = {"V22":True}
    cfg["factor"]["V22"] = True
    cfg["methods"].update({f"V22{key}":[label,details] for key,label,details in (
        ("P0","R2 original map","Frozen same-representation baseline"),
        ("P1","V21 joint map","Sealed landmark diagnostic on the original detector fold"),
        ("P6","V22 guarded map","Landmark-conditioned inference with uncertainty checks"))})
    audit = {}
    v21 = read_json(V21)
    for sid in sorted(cfg["cases"]):
        actor_file = out/"actor"/f"{sid}.json"
        actor = sealed(actor_file)
        ev = sealed(out/"evaluator"/f"{sid}.json")
        check(actor_file, ev["actor_sha256"])
        v20,pred,card,_,pool,nodes,_,_,digest = scene(root,v21,sid)
        if digest != actor["v20_actor"]:
            raise ValueError(f"Wrong candidate archive for {sid}")
        cfg["cases"][sid].append("V22")
        routed = cfg["routes"][sid]
        routed["V22"] = routed["V21"]
        folder = target/"cases"/sid
        data = read_js(folder/f'{routed["V22"]}.js',"SONO_CASE")
        np.testing.assert_array_equal(np.frombuffer(b64decode(data["vertex"]),dtype="<u4"),pred["vertex_index"])
        np.testing.assert_array_equal(np.frombuffer(b64decode(data["xyz"]),dtype="<f4").reshape(-1,3),pred["xyz_mm"])
        methods, signatures = {}, {}
        for arm in ("P0","P1","P6"):
            levels = point_labels(pred["membership"],pool[actor["choices"][arm]])
            signatures[arm] = point_signature(pred["vertex_index"],levels)
            methods[f"V22{arm}"] = {"values":packed(levels,"u1"),"representation":"J-Long",
                                    "anchor":data["methods"]["P2"]["anchor"],
                                    "measuredAssigned":int(np.count_nonzero(levels)),
                                    "measuredTotal":len(levels)}
        known = {f["sequence"]:f["lane"] for f in data["frames"]}
        detector = actor["detector"]
        frames = {}
        for item in detector.get("accepted",[]):
            if known.get(item["frame"]) != item["lane"]:
                raise ValueError(f"Wrong ultrasound frame or lane for {sid}: {item['frame']}")
            frames[item["frame"]] = {"uv":item["uv"],"world":np.asarray(item["world"])*AXIS,
                                      "score":item["score"],"lane":item["lane"]}
        graph = actor["state"]
        edges = measured_edges(root,sid,v20,card,v21)
        candidates = {str(i):row for i,row in actor["scores"]["P5"].items()
                      if i in {str(ident) for ident in actor["choices"].values()}}
        obs = actor["observations"]
        layer = {"case":sid,"methods":methods,"selected":actor["choices"],"reason":actor["reason"],
                 "scores":candidates,"stress":actor["stress"],"graph":graph,"nodes":nodes,
                 "edges":[{"nodes":edge["nodes"],"distribution":edge["probabilities"]} for edge in edges],
                 "landmark":{"availability":detector["availability"],"scope":detector["scope"],
                             "frames":frames,"dispersion":detector.get("dispersion"),
                             "modes":[{**m,"center":np.asarray(m["center"])*AXIS} for m in detector.get("modes",[])],
                             "endpoints":np.asarray(obs[0]["endpoints"])*AXIS if len(obs)==1 else None}}
        js(folder/"propagation-actor.js","SONO_PROPAGATION_ACTOR",json_value(layer))
        evidence = {"case":sid,"selected":{k:ev["selection"][k] for k in ("P0","P1","P6","O1","Ideal_P6","Observed_P6")}}
        js(folder/"propagation-evaluator.js","SONO_PROPAGATION_EVALUATOR",json_value(evidence))
        audit[sid] = {"dataset":routed["V22"],"vertices":len(pred["vertex_index"]),"maps":signatures,
                      "actor_sha256":file_sha256(folder/"propagation-actor.js"),
                      "evaluator_sha256":file_sha256(folder/"propagation-evaluator.js")}
    if len(audit)!=44:
        raise ValueError("Incomplete review population")
    js(target/"configurations.js","SONO_CONFIGS",cfg)
    text = ("# V22 landmark-conditioned graph review\n\n"
            "Open **viewer/index.html** from the extracted ZIP. In Reconstruction choose "
            "**V22 · Landmark-conditioned graph**. In Number select the R2, V21 joint or V22 guarded map. "
            "Open **Anatomical factor graph** and choose a node to inspect association evidence, "
            "initial levels, propagated levels and the display path. Scan shows available C1 margins "
            "in orange and violet. Reference loads the separate evaluator landmarks and scores.\n")
    for filename in (out/"review"/"START_HERE.md",target/"START_HERE.md"):
        filename.write_text(text)
    receipt(out/"review"/"manifest.json",{"cases":audit,"reasoning_lock":file_sha256(out/"reasoning_lock.json"),
                                         "viewer_config":file_sha256(target/"configurations.js")})
    print("Verified all 44 viewer geometries, point maps and detector frame routes",flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("action",choices=("viewer","package"))
    p.add_argument("--destination",type=Path)
    a = p.parse_args()
    if a.action=="viewer":
        viewer(a.root,a.out)
    else:
        package(a.out,RELEASE,PROTOCOL,"PHASE1_MODEL_B_V22*",destination=a.destination)
