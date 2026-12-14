"""Review side recovery and measured graph changes in SonoGym Pipeline Replay."""

import argparse
from pathlib import Path
from shutil import copy2, copytree

import numpy as np

from run_stage1_confirmation import file_sha256
from .stage1_landmark_v6_data import check, sealed
from .stage1_landmark_v20_review import package
from .stage1_landmark_v24_review import feature_plot
from .stage1_landmark_v25_1_review import geometry
from .stage1_landmark_v25_review import link_or_copy
from .stage1_landmark_v26 import phase_cases, upstream
from .stage1_landmark_v29_metrics import compare_fixed, fields
from .stage1_landmark_v29_review import overlay
from .stage1_landmark_v30 import PROTOCOL, original
from .stage1_landmark_v30_evaluate import verified
from .stage1_landmark_v81_data import json_value, receipt
from .stage1_landmark_v92_evaluate import npz
from .stage1_model_a_v3_review import UI, js, packed, read_js

RELEASE="MODEL_B_V30_GEOMETRIC_EVIDENCE_REVIEW.zip"
MODES={"Selected":"V30-Selected","E0":"V30-E0","JLong":"V30-JLong"}
METHODS={"P2":"original","V30S0":"S0","V30S1":"S1","V30S2":"S2"}


def graph_view(d,clusters):
    edges=d["edges"]
    graph=np.asarray([[clusters[i]["center"],clusters[j]["center"]] for i,j in edges],np.float32)
    return {**d,"segments":packed(graph,"<f4")}


def layer(root,out,v17,plan,fold,sid,model,base,folder):
    a,stamp=verified(out,"held",model,fold,sid)
    pred,card,_,_,_=original(root,out,v17,plan,model,fold,sid,"held")
    zipcode=out/"evaluator"/model/fold/f"{sid}.npz"
    score=sealed(zipcode.with_suffix(".json"))
    check(zipcode,score["arrays"])
    truth=npz(zipcode)
    xyz,clusters,graph=geometry(base,pred,card)
    np.testing.assert_array_equal(a["vertex_index"],truth["vertex_index"])
    np.testing.assert_array_equal(a["vertex_index"],pred["vertex_index"])
    assert score["actor"]==stamp["arrays"]
    route=MODES[model]
    p=pred["probability"]
    top=np.argsort(-p,axis=1,kind="stable")[:,:2]
    raw=card["numbering"]["anchor"]
    anchor=np.array(raw["anchor_xyz"])*[-1,1,1] if raw["valid"] and raw.get("anchor_xyz") else None
    methods,recovered,grades,panels={},{},{},{}
    for key,arm in METHODS.items():
        side=a["original"][:,2] if arm=="original" else a[arm]
        methods[key]={"values":packed(pred["level"],"u1"),"representation":"J-Long",
                      "side":packed(side,"i1"),"anchor":anchor,
                      "measuredAssigned":int((pred["level"]>0).sum()),"measuredTotal":len(xyz)}
        recovered[key]=packed((a["S0"]<0)&(side>=0)&np.isin(pred["semantic"],(0,1)) if arm.startswith("S") else
                              np.zeros(len(side),bool),"u1")
        archive={k:truth[f"fixed_{n}"] for k,n in (("part","part"),("owner","level"),("side","side"))}
        _,_,_,components,_,good=compare_fixed(truth["fixed_index"],fields(pred["semantic"],pred["level"],side),archive)
        np.testing.assert_array_equal(good,truth[arm])
        z=score["views"][arm]
        grades[key]={"joint":z["lumbar"],"denominator":z["lumbar_den"],"part":z["part"],"side":z["side"],
                     "level":z["level"],"jointOracle":z["partition_oracle"],
                     "error":packed(overlay({**truth,f"{arm}_matched_components":components},arm),"u1")}
        panels[key]={"embedding":"J-Long","clusters":clusters,"registration":[],"regionCount":sum(
            q["valid"] for q in card["anchors"]),"rawEdge":raw["s"] if raw["valid"] else None,
            "selectedEdge":raw["s"] if raw["valid"] else None,"selectedSource":raw.get("source")}
    actor_graph={k:graph_view(v,clusters) for k,v in stamp["graph"].items()}
    public={**base,"variant":route,"methods":methods,"representations":{"J-Long":{
                "membership":packed(pred["membership"],"<i4"),"semantic":packed(pred["semantic"],"u1")}},
            "graph":packed(graph,"<f4"),"graphDetails":{"edges":card["edges"],"probability":card["probabilities"]["learned"]},
            "representationAudit":{"case":sid,"arms":panels,"numbering":True,"recovered":recovered["V30S1"],
              "features":{"J-Long":packed(feature_plot(pred["embedding"]),"<f4")},
              "confidence":{"J-Long":packed(p.max(1),"<f4")}},
            "jointIdentity":{"frame":stamp["frame"],"frameVariant":"B2","probability":packed(p,"<f4"),
                "alternatives":packed(top,"u1"),"superpoint":packed(pred["membership"],"<i4"),
                "distance":packed(a["local"][:,1],"<f4"),"uncertainty":packed(a["uncertainty"],"<f4"),
                "landmark":stamp["upstream"].get("landmark",{}).get("status","archived measured Sacrum"),
                "margins":[],"sideRecovery":{"restored":recovered,"graphs":actor_graph}}}
    evaluation={"id":sid,"variant":route,
                "owner":packed(np.where(truth["native_owner"]>0,truth["native_owner"],0),"u1"),
                "jointIdentity":grades,"sideRecovery":{"G1":graph_view(score["oracle_G1"],clusters)
                                                       if score["oracle_G1"] else None}}
    ap,ep=(folder/f"{route}{suffix}.js" for suffix in ("","-evaluation"))
    js(ap,"SONO_CASE",json_value(public))
    js(ep,"SONO_EVALUATION",json_value(evaluation))
    return {"actor":file_sha256(ap),"evaluator":file_sha256(ep),"vertices":len(xyz),"methods":list(methods)}


def viewer(root,out):
    v17,plan=upstream(root)
    previous=out.parent/"sonogym-v29"/"review"/"viewer"
    dst=out/"review"/"viewer"
    dst.mkdir(parents=True,exist_ok=True)
    for directory in ("cases","isaac-sim"):
        if not (dst/directory).exists():
            copytree(previous/directory,dst/directory,copy_function=link_or_copy)
    for p in previous.iterdir():
        if p.is_file():
            copy2(p,dst/p.name)
    copy2(UI/"viewer.js",dst/"viewer.js")
    page=(UI/"index.html").read_text()
    marker="<!-- review-configurations -->"
    if page.count(marker)!=1:
        raise ValueError("Missing Pipeline Replay configurations marker")
    (dst/"index.html").write_text(page.replace(marker,'<script defer src="configurations.js"></script>'))
    config=read_js(previous/"configurations.js","SONO_CONFIGS")
    config["methods"].update({"V30S0":["V30 · Geometric side","V29 geometry"],
                              "V30S1":["V30 · Legacy fill","Fill unresolved side only"],
                              "V30S2":["V30 · Supported fill","Neighbor-supported recovery"]})
    config["sideRecoveryRouting"]={"modes":list(MODES.values()),"methods":list(METHODS),"default":MODES["Selected"]}
    manifest={}
    for fold,sid in phase_cases(plan,"held"):
        folder=dst/"cases"/sid
        manifest[sid]={}
        for model,mode in MODES.items():
            a2=model!="E0"
            source=config["routes"][sid]["V25_1_D1"] if a2 else "E0"
            shell=read_js(folder/f"{source}.js","SONO_CASE")
            config["labels"][mode]=f"V30 · { {'Selected':'V27 primary','E0':'Archived E0','JLong':'J-Long/S1'}[model]}"
            config["cases"][sid].append(mode)
            config["routes"][sid][mode]=mode
            manifest[sid][mode]=layer(root,out,v17,plan,fold,sid,model,shell,folder)
    js(dst/"configurations.js","SONO_CONFIGS",config)
    note="""# V30 offline review

Open **viewer/index.html** and choose one of the three V30 reconstructions.
Use **Method** to compare the original side, geometric side, legacy fill
and supported fill. The **Representation audit** displays side uncertainty
and restored vertices. On the primary reconstruction, **Graph** and the
**Anatomical graph** selector show the tested measured tracks and edges.
**Reference** separately loads fixed joint errors and the perfect-side
graph diagnostic.
"""
    (dst/"START_HERE.md").write_text(note)
    (out/"review"/"START_HERE.md").write_text(note)
    receipt(out/"review"/"manifest.json",{"cases":manifest,"configuration":file_sha256(dst/"configurations.js")})
    print("V30 offline view",len(manifest),"cases and three arm-local representations",flush=True)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("root",type=Path)
    parser.add_argument("out",type=Path)
    parser.add_argument("action",choices=("viewer","package"))
    a=parser.parse_args()
    if a.action=="viewer":
        viewer(a.root,a.out)
    else:
        package(a.out,RELEASE,PROTOCOL,"PHASE1_MODEL_B_V30*",extra=("e0_offsets","generated","generated_eval"))


if __name__=="__main__":
    main()
