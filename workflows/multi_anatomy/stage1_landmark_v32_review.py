"""Extend the calibrated replay with the exact fallback and measured alternatives."""

import argparse
from pathlib import Path
from shutil import copy2,copytree

import numpy as np

from run_stage1_confirmation import file_sha256
from .stage1_landmark_v6_data import check,sealed
from .stage1_landmark_v17_data import measured
from .stage1_landmark_v20_review import package
from .stage1_landmark_v24_review import feature_plot
from .stage1_landmark_v25_1_review import geometry
from .stage1_landmark_v25_review import link_or_copy
from .stage1_landmark_v26 import phase_cases,upstream
from .stage1_landmark_v29_evaluate import reference
from .stage1_landmark_v29_metrics import compare_fixed,diagnostics,fields
from .stage1_landmark_v29_review import overlay
from .stage1_landmark_v31_evaluate import fixed_index
from .stage1_landmark_v31_review import route_shell
from .stage1_landmark_v31_side import frame_controls,old_official
from .stage1_landmark_v32 import PROTOCOL
from .stage1_landmark_v81_data import json_value,receipt
from .stage1_landmark_v92_evaluate import npz
from .stage1_model_a_v3_review import UI,js,packed,read_js

RELEASE="MODEL_B_V32_OPERATION_95_REVIEW.zip"
MODES={"V32-E0":"E0-S1","V32-Official":"Official-S1","V32-Repair":"B3"}
LABELS={"V32-E0":"V32 · Exact E0 + S1 fallback","V32-Official":"V32 · Official R2/G0 candidates",
        "V32-Repair":"V32 · B3 grouping diagnostic"}


def layer(root,out,v17,plan,fold,sid,folder,route,mode,truth):
    old=out.parent/"sonogym-v31"
    source=out/("repairs" if mode=="B3" else "inventory")/fold/sid/f"{mode}.npz"
    card=sealed(source.with_suffix(".json"))
    check(source,card["sha256"])
    a=npz(source)
    e03=out.parent/"sonogym-v30"/"actor"/"held"/"E0"/fold/f"{sid}.npz"
    if mode=="Official-S1":
        pred,raw,native_nodes,anchors,numbering,_=old_official(root,v17,plan,fold,sid)
        pred={**pred,"semantic":a["part"],"membership":a["membership"]}
        graph={"edges":[],"probabilities":{"learned":[]},"nodes":native_nodes,"anchors":anchors,"numbering":numbering}
        side_file=old/"controls"/f"{sid}.npz"
        pin=sealed(side_file.with_suffix(".json"))
        check(side_file,pin["arrays"])
        coords=npz(side_file)
        frame=pin["frames"]["full"]
        local,unc=coords["local"],coords["uncertainty"]
        shell=route_shell(folder,["V31-Official","E0"],a["xyz_mm"])
    elif mode=="B3":
        path=Path(card["source"]["source"])
        check(path/"actor.json",card["source"]["hash"])
        graph=sealed(path/"actor.json")
        check(path/"prediction.npz",graph["sha256"])
        pred=npz(path/"prediction.npz")
        raw,_,_=measured(Path(graph["reconstruction_dir"]))
        prior=sealed(out.parent/"sonogym-v29"/"priors"/f"{fold}.json")
        old_card=sealed(old/"actors"/"held"/fold/sid/"B0-12.json")
        _,frames,local,unc=frame_controls(pred,raw,graph["nodes"],graph["anchors"],prior)
        frame=frames["full"]
        shell=route_shell(folder,["V31-A2"],a["xyz_mm"])
    else:
        path=Path(card["source"]["source"])
        check(path/"actor.json",card["source"]["actor_hash"])
        graph=sealed(path/"actor.json")
        check(path/"prediction.npz",graph["sha256"])
        pred=npz(path/"prediction.npz")
        stamp=sealed(e03.with_suffix(".json"))
        check(e03,stamp["arrays"])
        coords=npz(e03)
        frame=stamp["frame"]
        local,unc=coords["local"],coords["uncertainty"]
        shell=route_shell(folder,["V30-E0","E0"],a["xyz_mm"])
    np.testing.assert_array_equal(pred["xyz_mm"],a["xyz_mm"])
    np.testing.assert_array_equal(pred["vertex_index"],a["vertex"])
    np.testing.assert_array_equal(pred["membership"],a["membership"])
    np.testing.assert_array_equal(pred["semantic"],a["part"])
    xyz,clusters,edges=geometry(shell,pred,graph)
    methods={"V32Emit":0}
    def pick(label,predicate):
        for k,r in enumerate(card["records"]):
            if k and predicate(r) and not np.array_equal(a["levels"][k],a["levels"][0]):
                methods[label]=k
                return
    pick("V32S2",lambda r:r.get("is_S2",False) or r["rank"]==1)
    if mode=="Official-S1":
        pick("V32Archive",lambda r:r["id"]=="official-E5")
    if mode=="B3":
        pick("V32Local",lambda r:r["id"].startswith("local-"))
    options={}; panels={}; grades={}; restored={}
    idx=fixed_index(xyz,truth)
    mark=np.zeros(len(xyz),bool)
    changes=card.get("diagnostics") or []
    for event in changes:
        if "vertex" in event:
            mark[event["vertex"]]=True
        elif event["operation"] in ("split","merge"):
            mark |= a["membership"]==event["after"]
    p=pred["probability"]
    packed_mark=packed(mark,"u1")
    for met,k in methods.items():
        r=card["records"][k]
        level=a["levels"][k]
        anchor=r["anchor"]
        at=np.array(anchor["anchor_xyz"])*[-1,1,1] if anchor and anchor["valid"] and anchor["anchor_xyz"] is not None else None
        options[met]={"values":packed(level,"u1"),"representation":"J-Long","side":packed(a["side"],"i1"),
                        "anchor":at,"measuredAssigned":int((level>0).sum()),"measuredTotal":len(xyz)}
        panels[met]={"embedding":"J-Long","clusters":clusters,"registration":[],"candidateId":r["id"],
                        "candidateCount":len(card["records"]),"rank":r["rank"],"score":r.get("score"),
                        "selectedSource":anchor["source"] if anchor else None,"selectedEdge":anchor["s"] if anchor else None,
                        "regionCount":len(graph["anchors"]),"repairEvidence":{
                           "readmitted":sum(bool(e.get("readmitted")) for e in changes),
                           "semantic_changes":sum("vertex" in e and e["from_part"]!=e["to_part"] for e in changes),
                           "splits":sum(e.get("operation")=="split" for e in changes),
                           "merges":sum(e.get("operation")=="merge" for e in changes),
                           "local_assignments":len(r.get("changes",{}))}}
        restored[met]=packed_mark
        pred_fields=fields(a["part"],level,a["side"])
        infos,_,_=diagnostics(idx,pred_fields,a["membership"],truth)
        comp=compare_fixed(idx,pred_fields,truth)[3]
        error=overlay({"vertex_index":a["vertex"],"fixed_index":idx,"fixed_part":truth["part"],
                       f"{met}_matched_components":comp},met)
        grades[met]={"joint":infos["lumbar"],"denominator":infos["lumbar_den"],"part":infos["part"],
                    "side":infos["side"],"level":infos["level"],"jointOracle":infos["partition_oracle"],"error":packed(error,"u1")}
    pub={**shell,"variant":route,"defaultMethod":"V32Emit","methods":options,"representations":{"J-Long":{
        "membership":packed(a["membership"],"<i4"),"semantic":packed(a["part"],"u1")}},
        "graph":packed(edges,"<f4"),"graphDetails":{"edges":graph["edges"],"probability":graph["probabilities"]["learned"]},
        "representationAudit":{"case":sid,"arms":panels,"numbering":True,"recovered":packed_mark,
            "features":{"J-Long":packed(feature_plot(pred["embedding"]),"<f4")} if "embedding" in pred else {},
            "confidence":{"J-Long":packed(p.max(1),"<f4")}},
        "jointIdentity":{"frame":frame,"frameVariant":"B2","probability":packed(p,"<f4"),
            "alternatives":packed(np.argsort(-p,axis=1,kind="stable")[:,:2],"u1"),
            "superpoint":packed(a["membership"],"<i4"),"distance":packed(local[:,1],"<f4"),
            "uncertainty":packed(unc,"<f4"),"landmark":"Measured Sacrum and archived candidate anchors","margins":[],
            "sideRecovery":{"restored":restored,"graphs":{}}}}
    owner=np.zeros(len(xyz),np.uint8)
    covered=(idx>=0)&(truth["part"]<3)
    owner[idx[covered]]=truth["owner"][covered]
    ap,ep=(folder/f"{route}{s}.js" for s in ("","-evaluation"))
    js(ap,"SONO_CASE",json_value(pub))
    js(ep,"SONO_EVALUATION",json_value({"id":sid,"variant":route,"owner":packed(owner,"u1"),"jointIdentity":grades}))
    return {"actor":file_sha256(ap),"evaluation":file_sha256(ep),"modes":list(methods),"vertices":len(xyz)}


def viewer(root,out):
    v17,plan=upstream(root)
    previous=out.parent/"sonogym-v31"/"review"/"viewer"
    dst=out/"review"/"viewer"
    dst.mkdir(parents=True,exist_ok=True)
    for d in ("cases","isaac-sim"):
        if not (dst/d).exists():
            copytree(previous/d,dst/d,copy_function=link_or_copy)
    for file in previous.iterdir():
        if file.is_file():
            copy2(file,dst/file.name)
    copy2(UI/"viewer.js",dst/"viewer.js")
    page=(UI/"index.html").read_text()
    (dst/"index.html").write_text(page.replace("<!-- review-configurations -->",'<script defer src="configurations.js"></script>'))
    c=read_js(previous/"configurations.js","SONO_CONFIGS")
    c["labels"].update(LABELS)
    c["methods"].update({k:[v,"V32"] for k,v in (("V32Emit","Emitted whole map"),("V32S2","Original S2 top"),
                        ("V32Archive","Archived complete alternate"),("V32Local","Measured local repair"))})
    c["v32Routing"]={"modes":list(MODES),"default":"V32-E0"}
    manifest={}
    for fold,sid in phase_cases(plan,"held"):
        folder=dst/"cases"/sid
        truth,_=reference(v17,sid)
        manifest[sid]={route:layer(root,out,v17,plan,fold,sid,folder,route,name,truth)
                         for route,name in MODES.items()}
        c["cases"][sid].extend(MODES)
        c["routes"][sid].update({mode:mode for mode in MODES})
    js(dst/"configurations.js","SONO_CONFIGS",c)
    note="""# V32 offline review

Open **viewer/index.html** and choose a V32 reconstruction. The E0 view
preserves the exact study fallback. The official view exposes an archived
comparison. The B3 mode shows a diagnostic grouping and eligible displayed
local changes. Use **Representation audit** for readmission and partition
counts. The **Reference** control separately loads fixed joint errors.
"""
    (dst/"START_HERE.md").write_text(note)
    (out/"review"/"START_HERE.md").write_text(note)
    receipt(out/"review"/"manifest.json",{"cases":manifest,"configuration":file_sha256(dst/"configurations.js")})
    print("V32 viewer manifests",len(manifest),flush=True)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path);p.add_argument("out",type=Path)
    p.add_argument("action",choices=("viewer","package"))
    a=p.parse_args()
    if a.action=="viewer":
        viewer(a.root,a.out)
    else:
        package(a.out,RELEASE,PROTOCOL,"PHASE1_MODEL_B_V32*",extra=("inventory","repairs","round1","nested","observation",
                "training-gate","scores","repair-scores","pilot/plans","pilot/actor-a2","pilot/capture-receipts"))


if __name__=="__main__":
    main()
