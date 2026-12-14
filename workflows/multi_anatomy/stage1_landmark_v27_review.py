"""Export the held decisions into Pipeline Replay and generate all-case heatmaps."""

import argparse
import csv
from pathlib import Path
from shutil import copy2, copytree

import numpy as np

from run_stage1_confirmation import file_sha256
from .stage1_landmark_v6_data import check, sealed
from .stage1_landmark_v81_data import json_value, receipt
from .stage1_landmark_v92_evaluate import npz
from .stage1_landmark_v13_evaluate import maps
from .stage1_landmark_v164_actor import point_labels
from .stage1_landmark_v20_review import package
from .stage1_landmark_v23 import AXIS
from .stage1_landmark_v25_review import link_or_copy
from .stage1_landmark_v26 import phase_cases, upstream
from .stage1_landmark_v26_review import payload
from .stage1_landmark_v27 import PRIMARY, PROTOCOL
from .stage1_model_a_v3_review import UI, js, packed, read_js

RELEASE = "MODEL_B_V27_ROBUST_JOINT_REASONING_REVIEW.zip"


def layer(root,out,source,folder,route,model,fold,sid,arm):
    location = out/"held"
    proposal = sealed(location/"actor"/model/fold/f"{sid}.json")
    evaluated = sealed(location/"evaluator"/model/fold/f"{sid}.json")
    choice = (proposal[arm] or proposal["G0"])
    source_path = Path(proposal["source"])
    card = sealed(source_path/"actor.json")
    check(source_path/"actor.json",proposal["source_sha256"])
    check(source_path/"prediction.npz",card["sha256"])
    prediction = npz(source_path/"prediction.npz")
    member = prediction["membership"]
    output = choice["numbering"]
    levels,_,side,_ = maps(prediction,output)
    v17,_ = upstream(root)
    e = v17/"evaluation"/f"{sid}.npz"
    check(e,sealed(e.with_suffix(".json"))["reference_sha256"])
    r = npz(e)
    selected = sealed(v17/"fitting"/f"{fold}.json")["selected"]
    ref = {k:r[f"{selected}_reference_{field}"] for k,field in (("owner","level"),("part","part"),("side","side"))}
    q = (ref["owner"]>0)&np.isin(ref["part"],(0,1,2))
    ref["qualified"] = q
    np.testing.assert_array_equal(prediction["vertex_index"],r[f"{selected}_vertex_index"])
    inv = proposal["inventory"] if arm=="G1" else card["inventory"]
    card = {**card,"inventory":inv,"numbering":output,"selected_id":choice["id"],
            "p2":{**card["p2"],str(choice["id"]):choice["p2"]}}
    stats = {**evaluated["arms"][arm],"native_den":evaluated["native_den"],"oracle":evaluated["cluster"],
             "unclustered":int((q&(member<0)).sum()),
             "candidate_oracle":evaluated["expanded" if arm=="G1" else "original"],
             "raw_anchor_mm":card["anchors"][0]["s"] if card["anchors"][0]["valid"] else None,
             "measurement_anchor_regions":sum(a["valid"] for a in card["anchors"])}
    pred = {**prediction,"level":levels,"side":side}
    public, truth = payload(source,pred,card,ref,stats,route,member,route,sid)
    public["representationAudit"]["recovered"] = packed(levels!=prediction["level"],"u1")
    public["jointAudit"] = {"top":choice["top"],"compatible":proposal["s2_compatible"],
                           "fallback":proposal["experimental_fallback"] if arm=="G1" else None,
                           "landmarkStatus":proposal["landmark"]["status"],
                           "margins":[(np.asarray(x["endpoints"])*AXIS).tolist()
                                      for x in proposal["landmark"].get("observations",[])],
                           "trials":[{k:v for k,v in t.items() if k in ("trial","admission","gap","certified","anchor")}
                                     for t in proposal["solver"]] if arm=="G1" else []}
    original_panel = public["representationAudit"]["arms"]["P2"]
    original_panel["actorEvidence"] = proposal["evidence"][str(choice["id"])]
    candidates = {c["identity"]:c for c in inv}
    option_ids = [choice["top"]]
    if arm=="G1":
        option_ids.extend(t["candidate"] for t in proposal["solver"] if "candidate" in t)
    options = list(dict.fromkeys(option_ids))
    for index,cid in enumerate(options):
        c = candidates[cid]
        key = "V27RawTop" if index==0 else f"V27Proposal{index}"
        labels = {int(i):v for i,v in c["completed"].items()}
        points = point_labels(member,labels)
        anchors = [p["anchor"] for p in c["provenance"] if p.get("anchor") is not None]
        anchor = card["anchors"][anchors[0]].get("anchor_xyz") if anchors else None
        public["methods"][key] = {"values":packed(points,"u1"),"representation":"J-Long","side":packed(side,"i1"),
                                 "anchor":anchor,"measuredAssigned":int((points>0).sum()),"measuredTotal":len(member)}
        public["representationAudit"]["arms"][key] = {**original_panel,"candidateId":cid,
              "rank":c.get("rank"),"score":c.get("score"),"reason":"Candidate preview",
              "actorEvidence":proposal["evidence"][str(cid)]}
        truth["numberingAudit"]["arms"][key] = {**truth["numberingAudit"]["arms"]["P2"],
                                              "actual":int((q&(points==ref["owner"])).sum())}
    actor_file, evaluator_file = (folder/f"{route}{suffix}.js" for suffix in ("","-evaluation"))
    js(actor_file,"SONO_CASE",json_value(public))
    js(evaluator_file,"SONO_EVALUATION",json_value(truth))
    return {"actor":file_sha256(actor_file),"evaluator":file_sha256(evaluator_file),
            "vertices":len(member),"choices":len(options)}


def heatmaps(out,models):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    with (out/"results"/"per_anatomy.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
    for model in models:
        r = {(x["sid"],x["arm"]):x for x in rows if x["model"]==model}
        cases = sorted({sid for sid,arm in r},key=lambda s:(r[s,"G0"]["cohort"],s))
        fig, axes = plt.subplots(1,2,figsize=(17,11),layout="constrained")
        for ax, ids in zip(axes,(cases[:22],cases[22:]),strict=True):
            values, labels = [], []
            for sid in ids:
                base,new = r[sid,"G0"],r[sid,"G1"]
                den = int(base["native_den"])
                counts = [int(base["native"]),int(new["native"]),int(base["candidate_G0"]),
                          int(new["candidate_G1"]),int(new["cluster"])]
                a = [100*v/den for v in counts]
                delta = a[1]-a[0]
                passed = 10*counts[1]>9*den
                values.append([*a,np.clip(50+delta,0,100),100*passed])
                labels.append([*(f"{x:.1f}" for x in a),f"{delta:+.1f}","Yes" if passed else "No"])
            color = ax.imshow(values,vmin=0,vmax=100,cmap="cividis",aspect="auto")
            ax.set_yticks(range(len(ids)),ids,fontsize=8)
            ax.set_xticks(range(7),["G0 actual","G1 actual","G0 pool","G1 pool","Cluster","Δ pp",">90%"],fontsize=8)
            for j,row in enumerate(labels):
                for i,label in enumerate(row):
                    ax.text(i,j,label,ha="center",va="center",fontsize=8,color="black" if values[j][i]>55 else "white")
        fig.colorbar(color,ax=axes,shrink=.70,label="Accuracy (%). Δ uses a centered color scale.")
        fig.suptitle(f"V27 {model} · all 44 anatomy cases · native level-only accuracy",fontsize=15)
        fig.savefig(out/"results"/f"heatmap-{model}.png",dpi=150)
        plt.close(fig)


def viewer(root,out):
    _, plan = upstream(root)
    control = sealed(out/"capacity.json")["selected"]
    source = out.parent/"sonogym-v25-1"/"review"/"viewer"
    dest = out/"review"/"viewer"
    dest.mkdir(parents=True,exist_ok=True)
    for k in ("cases","isaac-sim"):
        if not (dest/k).exists():
            copytree(source/k,dest/k,copy_function=link_or_copy)
    for p in source.iterdir():
        if p.is_file():
            copy2(p,dest/p.name)
    copy2(UI/"viewer.js",dest/"viewer.js")
    config = read_js(source/"configurations.js","SONO_CONFIGS")
    config["methods"] = {**config.get("methods",{}),"V27RawTop":["V27 · S2 top","candidate before P2"],
                         **{f"V27Proposal{i}":[f"V27 · proposal {i}","bounded structural candidate"]
                            for i in range(1,7)}}
    modes = [(m,g,f"V27-{m}-{g}") for m in (PRIMARY,control) for g in ("G0","G1")]
    manifest = {}
    for fold,sid in phase_cases(plan,"held"):
        folder = dest/"cases"/sid
        original = read_js(folder/f"{config['routes'][sid]['V25_1_D1']}.js","SONO_CASE")
        manifest[sid] = {}
        for model,arm,route in modes:
            config["labels"][route] = f"V27 · {'V25.1 S1' if model==PRIMARY else model+' S1'} · {arm}"
            config["cases"][sid].append(route)
            config["routes"][sid][route] = route
            manifest[sid][route] = layer(root,out,original,folder,route,model,fold,sid,arm)
    config["jointRouting"] = {"modes":[r for _,_,r in modes],"default":"V27-Selected-G1",
                              "G2":"Ineligible · no split-compatible ranker archive",
                              "G3":"Ineligible · no split-compatible ranker archive"}
    js(dest/"configurations.js","SONO_CONFIGS",config)
    note = """# V27 standalone review

Open **viewer/index.html**. Use Reconstruction to compare V27 G0 and G1 on
V25.1/S1 and the high-capacity control. Select P2 for emission, S2 top for
the pre-acceptance candidate, or a structural proposal for its measured map.
The Representation audit provides score components. Graph displays the
arm-local E2 edges and the eligible structured Model C margins in 3D.
Reference loads evaluator-only overlays. G2 and G3 are ineligible because
the matching nested ranking archives are unavailable.
"""
    (dest/"START_HERE.md").write_text(note)
    (out/"review"/"START_HERE.md").write_text(note)
    receipt(out/"review"/"manifest.json",{"cases":manifest,"config":file_sha256(dest/"configurations.js"),
                                         "ineligible":["G2","G3"]})
    heatmaps(out,(PRIMARY,control))
    print("Verified all 176 V27 payloads against measured geometry and sealed actor output",flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("stage",choices=("viewer","package"))
    a=p.parse_args()
    if a.stage=="viewer":
        viewer(a.root,a.out)
    else:
        package(a.out,RELEASE,PROTOCOL,"PHASE1_MODEL_B_V27*",("baseline","fitting","held"))
