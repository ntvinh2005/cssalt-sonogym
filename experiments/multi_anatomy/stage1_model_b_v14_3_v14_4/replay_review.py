"""Display the archived replay observations through the existing WebGL viewer."""

import base64
import html
import json
from pathlib import Path

import numpy as np

from run_stage1_confirmation import file_sha256
from workflows.multi_anatomy.stage1_landmark_v6_data import check,sealed
from workflows.multi_anatomy.stage1_landmark_v81_data import receipt
from workflows.multi_anatomy.stage1_landmark_v92_evaluate import npz
from workflows.multi_anatomy.stage1_multilane_review import cameras,encode


def layer(xyz,origin,name,color,level=None,size=3):
    return {"xyz":encode(xyz,"<f4"),"origin":origin,"count":len(xyz),"name":name,"color":color,"alpha":.9,
            "size":size,**({"level":encode(np.where(level>0,32-level,0),"u1")} if level is not None else {})}


def publish_replay(out):
    template=Path("workflows/multi_anatomy/stage1_multilane_viewer.html").read_text().replace(
        "Float32Array.from(decode(l.xyz,Int16Array),v=>v/10)",
        "Float32Array.from(decode(l.xyz,Float32Array),(v,i)=>v-l.origin[i%3])").replace(
        "Rendering uses quantized points; inspect the PLY files for the original coordinates.",
        "Coordinates use the original measured float32 arrays.").replace(
        "Anatomy · evaluator only","Vertebral level").replace(
        "S1 orange, L5 teal, L4 blue","L5 teal, L4 blue, L3 gold, L2 lavender, L1 lime")
    reviewed={}
    for folder in sorted((out/"replay").glob("*/")):
        if not (folder/"evaluation.sha256").exists():
            continue
        sid=folder.name
        trace=sealed(folder/"request.json")
        layers={}
        references={}
        origin=npz(folder/"actor/D0.npz")["xyz_mm"].mean(axis=0).tolist()
        for arm,color in (("D0",[.41,.65,1]),("D1",[.90,.65,.28]),("D2",[.30,.82,.64]),("D3",[.66,.68,.72])):
            path=folder/"actor"/f"{arm}.npz"
            card=sealed(path.with_suffix(".json"))
            check(path,card["sha256"])
            data=npz(path)
            key="A_fused" if arm=="D0" else arm
            layers[key]=layer(data["xyz_mm"],origin,f"{arm} numbered measured map",color,data["level"])
            np.testing.assert_array_equal(np.frombuffer(base64.b64decode(layers[key]["xyz"]),dtype="<f4").reshape(-1,3),
                                          data["xyz_mm"])
            overlay=npz(folder/"evaluator"/f"{arm}.npz")["reference_level"]
            q=overlay>0
            references[f"{arm}_reference"]=layer(data["xyz_mm"][q],origin,f"{arm} evaluator reference",[.55,.55,.55],overlay[q])
            if arm=="D0":
                xyz=np.asarray(list(card["contacts"].values()),dtype=np.float32).reshape(-1,3)
                layers["initial_contacts"]=layer(xyz,origin,"Initial synchronized probe contacts",[.6,.7,.85],size=4)
            if arm in ("D1","D2"):
                added=npz(folder/"actor"/f"{arm}_revealed.npz")["xyz_mm"]
                layers[f"{arm}_revealed"]=layer(added,origin,f"{arm} newly revealed Model A returns",color,size=2)
                original=set(trace["initial_valid_contacts"])
                xyz=np.array([v for k,v in card["contacts"].items() if k not in original],dtype=np.float32).reshape(-1,3)
                layers[f"{arm}_contacts"]=layer(xyz,origin,f"{arm} selected stations with returned poses",color,size=5)
        wanted=np.asarray(trace["trigger"].get("requested_xyz_mm",[]),np.float32).reshape(-1,3)
        layers["requests"]=layer(wanted,origin,"D2 planned requests, including failed stations",[1.,.4,.3],size=6)
        target=trace["trigger"].get("region_robot_xy_mm")
        if target is not None:
            layers["disputed"]=layer(np.asarray([[*target,origin[2]]],np.float32),origin,
                                    "Disputed region shown at the measured cloud mean depth",[1.,.3,.45],size=8)
        folder=out/"review"/"replay"/sid
        folder.mkdir(parents=True,exist_ok=True)
        manifest={}
        for mode,extra in (("actor",{}),("evaluator",references)):
            title=f"{sid} V14.4 {mode} replay"
            page=template.replace("<title>","<title>"+title+" · ",1)
            note=html.escape(f'D0 initial; D1 ordinary; D2 targeted; D3 all archived. '
                 f'Trigger {trace["trigger"]["trigger"]}. {len(trace["D2"])} matched supplementary attempts. '
                 'Explicitly select the anatomy color mode to see level. Raw indices and XYZ are in the actor NPZ.')
            page=page.replace("</body>",f"<p>{note}</p></body>")
            data={sid:{"layers":{**layers,**extra},
                       "cameras":{k:v.tolist() for k,v in cameras(np.array([[0,0,-1],[1,0,0],[0,-1,0]])).items()}}}
            payload=folder/f"{mode}.html"
            payload.write_text(page.replace("__DATA__",json.dumps(data,separators=(",",":"))))
            manifest[mode]=file_sha256(payload)
        reviewed[sid]=manifest
    destination=out/"review"/"replay"
    destination.mkdir(parents=True,exist_ok=True)
    for mode in ("actor","evaluator"):
        links="".join(f'<li><a href="{html.escape(sid)}/{mode}.html">{html.escape(sid)}</a></li>' for sid in reviewed)
        (destination/f"index_{mode}.html").write_text(
            f'<!doctype html><meta charset="utf-8"><title>V14.4 {mode} replay</title><h1>V14.4 {mode} replay</h1><ul>{links}</ul>')
    receipt(out/"review/replay_manifest.json",reviewed)
