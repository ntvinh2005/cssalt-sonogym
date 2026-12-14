"""Render sealed trials and registered echo support in Pipeline Replay."""

import argparse
from base64 import b64decode
from pathlib import Path
from shutil import copy2, copytree

import numpy as np

from run_stage1_confirmation import file_sha256
from .stage1_landmark_v6_data import check, sealed
from .stage1_landmark_v164_actor import point_labels
from .stage1_landmark_v20_review import package
from .stage1_landmark_v24_review import feature_plot
from .stage1_landmark_v25_1_review import geometry
from .stage1_landmark_v25_review import link_or_copy
from .stage1_landmark_v26 import phase_cases, upstream
from .stage1_landmark_v29_evaluate import reference
from .stage1_landmark_v29_metrics import compare_fixed, diagnostics, fields
from .stage1_landmark_v29_review import overlay
from .stage1_landmark_v31_data import PROTOCOL, load
from .stage1_landmark_v31_evaluate import fixed_index
from .stage1_landmark_v31_side import old_official
from .stage1_landmark_v81_data import json_value, receipt
from .stage1_landmark_v92_evaluate import npz
from .stage1_model_a_v3_review import UI, js, packed, read_js

RELEASE = "MODEL_B_V31_OBSERVATION_AWARE_ANATOMY_REVIEW.zip"


def route_shell(folder, templates, xyz):
    for source in dict.fromkeys(templates):
        path = folder/f"{source}.js"
        if not path.exists():
            continue
        page = read_js(path,"SONO_CASE")
        frozen = np.frombuffer(b64decode(page["xyz"]),dtype="<f4").reshape(-1,3)
        if np.array_equal(frozen,xyz):
            return page
    raise ValueError(f"No exact calibrated replay geometry for {folder.name}")


def write_modes(folder,sid,mode,base,p,actor,a,stamp,obs,truth,evaluation,methods,sequence=None):
    xyz, clusters, graph = geometry(base,p,actor)
    probability = p["probability"]
    names = ("original","S0","S1","S2","consensus")
    s1 = a["S1"]
    level = p["level"]
    assoc = actor["numbering"]["anchor"]
    anchor = (np.asarray(assoc["anchor_xyz"])*[-1,1,1]).tolist() if assoc["valid"] and assoc.get("anchor_xyz") else None
    parts = []
    for key, side in zip(("V31Legacy","V31Geometry","V31Fill","V31Supported","V31Consensus"),names,strict=True):
        parts.append((key,level,a[side],actor.get("selected_id")))
    candidates = {c["identity"]:c for c in actor["inventory"]}
    ranked = [c for c in candidates.values() if c.get("rank")==1]
    if ranked:
        best = ranked[0]
        numbered = point_labels(p["membership"],{int(i):v for i,v in best["completed"].items()})
        parts.append(("V31Top",numbered,s1,best["identity"]))
    sheets, panels, extras, grades = {},{},{},{}
    ix = fixed_index(xyz,truth)
    fixed = {"fixed_index":ix,"fixed_part":truth["part"],"vertex_index":p["vertex_index"]}
    for key,z,side,cid in parts:
        sheets[key] = {"values":packed(z,"u1"),"side":packed(side,"i1"),"representation":"J-Long",
                       "anchor":anchor if key!="V31Top" else None,
                       "measuredAssigned":int((z>0).sum()),"measuredTotal":len(xyz)}
        record = candidates.get(cid,{})
        panels[key] = {"embedding":"J-Long","clusters":clusters,"registration":[],
                       "candidateCount":len(candidates),"rank":record.get("rank"),
                       "score":record.get("score"),"candidateId":cid,
                       "selectedSource":assoc.get("source"),"selectedEdge":assoc.get("s"),"regionCount":len(actor["anchors"])}
        extras[key] = packed((a["S0"]<0)&np.isin(p["semantic"],(0,1))&(side>=0),"u1")
        d, correctness, _ = diagnostics(ix,fields(p["semantic"],z,side),p["membership"],truth)
        pinned = methods.get(key)
        if pinned:
            np.testing.assert_array_equal(correctness,evaluation[pinned])
        components = compare_fixed(ix,fields(p["semantic"],z,side),truth)[3]
        grades[key] = {"joint":d["lumbar"],"denominator":d["lumbar_den"],"part":d["part"],"side":d["side"],
                       "level":d["level"],"jointOracle":d["partition_oracle"],
                       "error":packed(overlay({**fixed,f"{key}_matched_components":components},key),"u1")}
    sequence = sequence or {}
    public_obs = None
    if obs is not None:
        np.testing.assert_array_equal(obs["xyz"],xyz)
        # Echo CSR gives the exact original frame IDs behind a selected measured vertex.
        raw = obs["raw_order"]
        public_obs = {"repeats":packed(obs["repeats"],"<u4"),"lanes":packed(obs["lanes"],"<u2"),
                      "diversity":packed(obs["direction_diversity"],"<f4"),"rms":packed(obs["correspondence_rms_mm"],"<f4"),
                      "ptr":packed(obs["raw_ptr"],"<u4"),"frames":packed(obs["raw_frame"][raw],"<u4"),
                      "sequence":sequence.get("paths",[]) if mode=="V31-Sequence" else [],
                      "status":sequence.get("landmark_status","") if mode=="V31-Sequence" else "",
                      "verifiedImageVertices":int(obs["view_mask"].any(1).sum())}
    public = {**base,"variant":mode,"defaultMethod":"V31Fill","methods":sheets,"representations":{"J-Long":{
               "membership":packed(p["membership"],"<i4"),"semantic":packed(p["semantic"],"u1")}},
              "graph":packed(graph,"<f4"),"graphDetails":{"edges":actor["edges"],"probability":actor["probabilities"]["learned"]},
              "representationAudit":{"case":sid,"arms":panels,"numbering":True,"recovered":extras["V31Fill"],
                 "features":{"J-Long":packed(feature_plot(p["embedding"]),"<f4")} if "embedding" in p else {},
                 "confidence":{"J-Long":packed(probability.max(1),"<f4")}},
              "jointIdentity":{"frame":stamp["frames"]["full"],"frameVariant":"B2","probability":packed(probability,"<f4"),
                 "alternatives":packed(np.argsort(-probability,axis=1,kind="stable")[:,:2],"u1"),
                 "superpoint":packed(p["membership"],"<i4"),"distance":packed(a["local"][:,1],"<f4"),
                 "uncertainty":packed(a["unc"] if "unc" in a else a["uncertainty"],"<f4"),
                 "margins":[],"landmark":sequence.get("landmark_status","Measured Sacrum"),
                 "sideRecovery":{"restored":extras,"graphs":{}},"observation":public_obs}}
    a_path,e_path = [folder/f"{mode}{s}.js" for s in ("","-evaluation")]
    js(a_path,"SONO_CASE",json_value(public))
    owner = np.zeros(len(xyz),np.uint8)
    seen = (ix>=0)&(truth["part"]<3)
    owner[ix[seen]] = truth["owner"][seen]
    js(e_path,"SONO_EVALUATION",json_value({"id":sid,"variant":mode,"owner":packed(owner,"u1"),"jointIdentity":grades}))
    return {"actor":file_sha256(a_path),"evaluator":file_sha256(e_path),"vertices":len(xyz),
            "methods":list(sheets),"observations":obs is not None}


def viewer(root,out):
    v17,plan = upstream(root)
    last = out.parent/"sonogym-v30"
    previous = last/"review"/"viewer"
    dst = out/"review"/"viewer"
    dst.mkdir(parents=True,exist_ok=True)
    for dirname in ("cases","isaac-sim"):
        if not (dst/dirname).exists():
            copytree(previous/dirname,dst/dirname,copy_function=link_or_copy)
    for p in previous.iterdir():
        if p.is_file():
            copy2(p,dst/p.name)
    copy2(UI/"viewer.js",dst/"viewer.js")
    page = (UI/"index.html").read_text()
    (dst/"index.html").write_text(page.replace("<!-- review-configurations -->",'<script defer src="configurations.js"></script>'))
    cfg = read_js(previous/"configurations.js","SONO_CONFIGS")
    cfg["methods"].update({k:[label,"V31"] for k,label in (
        ("V31Legacy","Legacy side"),("V31Geometry","Geometric side"),("V31Fill","Geometric side + legacy fill"),
        ("V31Supported","Neighbor-supported fill"),("V31Consensus","Leave-lane-out agreement"),("V31Top","S2 top + geometric side"))})
    locked = sealed(out/"selection.json")
    selected = f'{locked["representation"]}-{locked["pass"]}'
    modes = {"V31-A2":"V31 · Frozen E3", "V31-Trained":f"V31 · {selected} diagnostic",
             "V31-Official":"V31 · Official R2/G0", "V31-Sequence":"V31 · Measured sweep paths"}
    cfg["labels"].update(modes)
    cfg["observationRouting"] = {"modes":list(modes),"default":"V31-A2"}
    manifest = {}
    for fold,sid in phase_cases(plan,"held"):
        folder = dst/"cases"/sid
        templates = cfg["routes"][sid].copy()
        a2 = templates["V25_1_D1"]
        baseline = read_js(folder/f"{a2}.js","SONO_CASE")
        data,_ = load(out,"held",fold,sid)
        truth,_ = reference(v17,sid)
        e = out/"evaluation"/"held"/fold/f"{sid}.npz"
        scored = sealed(e.with_suffix(".json"))
        check(e,scored["arrays"])
        evaluation = npz(e)
        entries = {}
        for mode,name in (("V31-A2","B0-12"),("V31-Trained",selected)):
            path = out/"actors"/"held"/fold/sid/f"{name}.npz"
            stamp = sealed(path.with_suffix(".json"))
            check(path,stamp["arrays"])
            a = npz(path)
            d = Path(stamp["actor_source"])
            check(d/"actor.json",stamp["actor_sha256"])
            actor = sealed(d/"actor.json")
            check(d/"prediction.npz",actor["sha256"])
            pred = npz(d/"prediction.npz")
            entries[mode] = write_modes(folder,sid,mode,baseline,pred,actor,a,stamp,data,truth,evaluation,
                       {"V31Geometry":f"{name}-S0","V31Fill":name,"V31Supported":f"{name}-S2",
                        "V31Consensus":f"{name}-consensus"})
        p,_,_,_,numbering,_ = old_official(root,v17,plan,fold,sid)
        path = out/"controls"/f"{sid}.npz"
        stamp = sealed(path.with_suffix(".json"))
        check(path,stamp["arrays"])
        a = npz(path)
        legacy = route_shell(folder,["E0",*templates.values()],p["xyz_mm"])
        actor = {"numbering":numbering,"edges":[],"inventory":[],"anchors":[],
                 "probabilities":{"learned":[]}}
        entries["V31-Official"] = write_modes(folder,sid,"V31-Official",legacy,p,actor,a,stamp,None,truth,evaluation,
            {key:f"Official-{name}" for key,name in zip(("V31Legacy","V31Geometry","V31Fill","V31Supported","V31Consensus"),
                                                 ("original","S0","S1","S2","consensus"),strict=True)})
        sequence = stamp["controls"]["Selected"]
        if sequence["paths"]:
            from .stage1_landmark_v30 import original
            p,actor,_,_,_ = original(root,last,v17,plan,"Selected",fold,sid,"held")
            path = last/"actor"/"held"/"Selected"/fold/f"{sid}.npz"
            old = sealed(path.with_suffix(".json"))
            check(path,old["arrays"])
            a = npz(path)
            a["original"] = a["original"][:,2]
            a["consensus"] = a["S0"]
            entries["V31-Sequence"] = write_modes(folder,sid,"V31-Sequence",baseline,p,actor,a,
                                        {"frames":{"full":old["frame"]}},data,truth,evaluation,
                                        {"V31Fill":"V30Primary+S1"},sequence=sequence)
        cfg["cases"][sid].extend(entries)
        cfg["routes"][sid].update({n:n for n in entries})
        manifest[sid] = entries
    js(dst/"configurations.js","SONO_CONFIGS",cfg)
    note = """# V31 offline review

Open **viewer/index.html**. Choose a V31 reconstruction and select the
measured map or the S2 top. Open **Representation audit** and select a
vertex to inspect actual echo frame IDs, lane count and registration
spread. The official R2/G0 mode shows the geometry-only side transfer on
its own measured vertices. Where available, the sweep mode shows measured
Model C-conditioned path hypotheses. Enable **Reference** to load
evaluator-only fixed joint identity errors.
"""
    (dst/"START_HERE.md").write_text(note)
    (out/"review"/"START_HERE.md").write_text(note)
    receipt(out/"review"/"manifest.json",{"cases":manifest,"configuration":file_sha256(dst/"configurations.js")})
    print("Verified viewer alignment",len(manifest),"cases",flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("root",type=Path);p.add_argument("out",type=Path)
    p.add_argument("action",choices=("viewer","package"))
    a=p.parse_args()
    if a.action=="viewer":
        viewer(a.root,a.out)
    else:
        package(a.out,RELEASE,PROTOCOL,"PHASE1_MODEL_B_V31*",extra=("actors","anatomy","controls","training","relation","evaluation","observation/held"))


if __name__ == "__main__":
    main()
