"""Export candidate decisions and references through the existing reviewer."""

import argparse
from pathlib import Path
from shutil import copy2, copytree

import numpy as np

from run_stage1_confirmation import file_sha256
from .stage1_landmark_v6_data import check, sealed
from .stage1_landmark_v81_data import json_value, receipt
from .stage1_landmark_v92_evaluate import npz
from .stage1_landmark_v13_evaluate import maps
from .stage1_landmark_v20_review import package
from .stage1_landmark_v23 import AXIS
from .stage1_landmark_v25_review import link_or_copy
from .stage1_landmark_v26 import phase_cases, upstream
from .stage1_landmark_v26_review import payload
from .stage1_landmark_v28_capacity import MODEL, PROTOCOL
from .stage1_landmark_v28_decisions import MODELS
from .stage1_model_a_v3_review import UI, js, packed, read_js

RELEASE = "MODEL_B_V28_RELIABLE_ANATOMICAL_DECISIONS_REVIEW.zip"
NAMES = {"Selected":"V25.1/S1","E4":"E4/S1",MODEL:"J-Long/S1"}


def candidate_view(c, anchors, prior):
    conditions=c.get("P2_conditions",{})
    possible=[p["anchor"] for p in c["provenance"] if p.get("anchor") is not None]
    anchor=anchors[possible[0]].get("anchor_xyz") if possible else None
    keys=("conditions","failed","unavailable","failed_applicable","anchor_status","S2_comparison","S2_delta",
          "risk_score","anchor_gains","mean_edge_probability_change")
    return {"id":c["identity"],"levels":c["completed"],"score":c.get("score"),"rank":c.get("rank"),
            "p2Reason":conditions.get("terminal_reason",prior.get("reason")),
            "support":{"filled":c["filled"],"reassigned":c["reassigned"],"removed":c["removed"]},
            "gates":{k:conditions[k] for k in keys if k in conditions},
            "families":sorted({p["family"] for p in c["provenance"]}),"anchor":anchor,
            "measured":{k:c.get("to_D0",{}).get(k) for k in
                        ("jaccard","relative","without_strongest","landmark","minimum_landmark_margin","contradictory_triangles")}}


def layer(out,source,folder,route,model,fold,sid,view,ref):
    trace=sealed(out/"traces"/"held"/model/fold/f"{sid}.json")
    evaluation=sealed(out/"evaluation"/"held"/model/fold/f"{sid}.json")
    path=Path(trace["graph_source"])
    check(path/"actor.json",trace["graph_sha256"])
    old=sealed(path/"actor.json")
    check(path/"prediction.npz",old["sha256"])
    pred=npz(path/"prediction.npz")
    if view=="G0":
        inventory=old["inventory"]
        choice=old["selected_id"]
        numbering=old["numbering"]
        rank_top=next((c["identity"] for c in inventory if c.get("rank")==1),0)
        grade={"native":evaluation["original_native"],"candidate_oracle":evaluation["original_candidate"]}
        reason=old["p2"][str(choice)]["reason"]
    else:
        inventory=trace["inventory"]
        choice=trace[view]
        numbering=trace[f"{view}_numbering"]
        rank_top=trace["S2"]
        grade={**evaluation["methods"][view],"candidate_oracle":evaluation["expanded_candidate"]}
        reason=inventory[choice]["P2_conditions"]["terminal_reason"] if view=="D0" else (
            "D1 accepted on measured landmark and edge evidence" if trace["D1_policy"]["accepted"]
            else "D1 retained P2")
    member=pred["membership"]
    level,_,side,_=maps(pred,numbering)
    q=ref["qualified"]
    stats={**grade,"native_den":int(q.sum()),"oracle":evaluation["cluster"],
           "unclustered":int((q&(member<0)).sum()),
           "raw_anchor_mm":old["anchors"][0]["s"] if old["anchors"][0]["valid"] else None,
           "measurement_anchor_regions":sum(a["valid"] for a in old["anchors"])}
    card={**old,"inventory":inventory,"numbering":numbering,"selected_id":choice,
          "p2":{**old["p2"],str(choice):{"reason":reason}}}
    public,truth=payload(source,{**pred,"level":level,"side":side},card,ref,stats,route,member,route,sid)
    public["representationAudit"]["recovered"]=packed((level>0)&(pred["level"]==0),"u1")
    public["decisionAudit"]={"view":view,"selected":choice,"top":rank_top,
        "candidates":{c["identity"]:candidate_view(c,old["anchors"],old["p2"].get(str(c["identity"]),{}))
                      for c in inventory},
        "guard":trace["D1_policy"] if view=="D1" else None}
    observation=trace["landmark"]
    public["jointAudit"]={"top":rank_top,"trials":[],"landmarkStatus":observation["status"],
        "margins":[(np.asarray(x["endpoints"])*AXIS).tolist() for x in observation.get("observations",[])]}
    public["methods"]["V28Preview"]={**public["methods"]["P2"]}
    public["representationAudit"]["arms"]["V28Preview"]={**public["representationAudit"]["arms"]["P2"]}
    truth["numberingAudit"]["decisionUtility"]={str(c["identity"]):evaluation["utility"][str(c["identity"])] for c in inventory}
    actor,evaluator=(folder/f"{route}{suffix}.js" for suffix in ("","-evaluation"))
    js(actor,"SONO_CASE",json_value(public))
    js(evaluator,"SONO_EVALUATION",json_value(truth))
    return {"points":len(level),"map_count":len(inventory),"actor":file_sha256(actor),"evaluator":file_sha256(evaluator)}


def heatmaps(out,plan):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    for model in MODELS:
        rows=[sealed(out/"evaluation"/"held"/model/f/f"{s}.json") for f,s in phase_cases(plan,"held")]
        ordered=sorted(rows,key=lambda r:(r["cohort"],r["sid"]))
        fig,axes=plt.subplots(1,2,figsize=(17,11),layout="constrained")
        for ax,split in zip(axes,(ordered[:22],ordered[22:]),strict=True):
            data, tags = [], []
            for r in split:
                n=r["native_den"]
                m=r["methods"]
                counts=[r["original_native"],m["D0"]["native"],m["D1"]["native"],
                        m["best_S2_P2"]["native"],m["best_unrestricted"]["native"],r["cluster"]]
                values=[100*k/n for k in counts]
                gt=10*m["D1"]["native"]>9*n
                data.append([*values,100*gt])
                tags.append([*(f"{x:.1f}" for x in values),"Yes" if gt else "No"])
            image=ax.imshow(data,aspect="auto",vmin=0,vmax=100,cmap="cividis")
            ax.set_xticks(range(7),["Original","D0","D1","Best S2/P2","Pool oracle","Cluster",">90%"],fontsize=8)
            ax.set_yticks(range(len(split)),[r["sid"] for r in split],fontsize=8)
            for j,line in enumerate(tags):
                for i,value in enumerate(line):
                    ax.text(i,j,value,ha="center",va="center",fontsize=8,
                            color="black" if data[j][i]>55 else "white")
        fig.colorbar(image,ax=axes,shrink=.70,label="Native level correctness (%)")
        fig.suptitle(f"V28 {NAMES[model]} · all 44 development-exposed anatomies",fontsize=15)
        fig.savefig(out/"results"/f"heatmap-{model}.png",dpi=150)
        plt.close(fig)


def viewer(root,out):
    v17,plan=upstream(root)
    original=out.parent/"sonogym-v25-1"/"review"/"viewer"
    dest=out/"review"/"viewer"
    dest.mkdir(parents=True,exist_ok=True)
    for k in ("cases","isaac-sim"):
        if not (dest/k).exists():
            copytree(original/k,dest/k,copy_function=link_or_copy)
    for p in original.iterdir():
        if p.is_file():
            copy2(p,dest/p.name)
    copy2(UI/"viewer.js",dest/"viewer.js")
    page=(UI/"index.html").read_text()
    marker="<!-- review-configurations -->"
    if page.count(marker)!=1:
        raise ValueError("Expected the Pipeline Replay configuration marker")
    (dest/"index.html").write_text(page.replace(marker,'<script defer src="configurations.js"></script>'))
    config=read_js(original/"configurations.js","SONO_CONFIGS")
    config["methods"]={**config.get("methods",{}),"V28Preview":["V28 · Candidate preview","measured candidate before acceptance"]}
    modes=[(model,arm,f"V28-{model}-{arm}") for model in MODELS
           for arm in (("G0","D0","D1") if model==MODEL else ("D0","D1"))]
    manifest={}
    for fold,sid in phase_cases(plan,"held"):
        folder=dest/"cases"/sid
        source=read_js(folder/f"{config['routes'][sid]['V25_1_D1']}.js","SONO_CASE")
        path=v17/"evaluation"/f"{sid}.npz"
        check(path,sealed(path.with_suffix(".json"))["reference_sha256"])
        a=npz(path)
        selected=sealed(v17/"fitting"/f"{fold}.json")["selected"]
        ref={k:a[f"{selected}_reference_{name}"] for k,name in (("owner","level"),("part","part"),("side","side"))}
        ref["qualified"]=(ref["owner"]>0)&np.isin(ref["part"],(0,1,2))
        manifest[sid]={}
        for model,arm,route in modes:
            config["labels"][route]=f"V28 · {NAMES[model]} · {arm}"
            config["cases"][sid].append(route)
            config["routes"][sid][route]=route
            manifest[sid][route]=layer(out,source,folder,route,model,fold,sid,arm,ref)
    config["decisionRouting"]={"modes":[r for _,_,r in modes],"default":"V28-JLong-D1"}
    js(dest/"configurations.js","SONO_CONFIGS",config)
    note="""# V28 standalone review

Open **viewer/index.html** and choose V28 under Reconstruction. J-Long G0
uses the original pool. D0 uses original S2 and P2 on the expanded pool.
D1 offers the same S2 proposal only when the affirmative evidence checks
pass. Open Representation audit to choose a specific candidate, inspect its
P2 conditions and preview its measured map. Reference loads correctness
separately. D2 and D3 are ineligible because independent nested ranking
inventories are unavailable.
"""
    (dest/"START_HERE.md").write_text(note)
    (out/"review"/"START_HERE.md").write_text(note)
    receipt(out/"review"/"manifest.json",{"cases":manifest,"config":file_sha256(dest/"configurations.js")})
    heatmaps(out,plan)
    print("Exported all 44 scenes with seven V28 modes and independent evaluator data",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("action",choices=("viewer","package"))
    a=p.parse_args()
    if a.action=="viewer":
        viewer(a.root,a.out)
    else:
        package(a.out,RELEASE,PROTOCOL,"PHASE1_MODEL_B_V28*",("baseline","held","traces","evaluation"))
