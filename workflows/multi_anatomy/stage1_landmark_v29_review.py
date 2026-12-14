"""Overlay measured joint-identity predictions on the existing Pipeline Replay."""

import argparse
from pathlib import Path
from shutil import copy2, copytree

import numpy as np

from run_stage1_confirmation import file_sha256
from .stage1_landmark_v6_data import check, sealed
from .stage1_landmark_v20_review import package
from .stage1_landmark_v24_review import clusters, feature_plot
from .stage1_landmark_v25_1_review import geometry
from .stage1_landmark_v25_review import link_or_copy
from .stage1_landmark_v26 import phase_cases, upstream
from .stage1_landmark_v29 import source
from .stage1_landmark_v29_data import PROTOCOL
from .stage1_landmark_v81_data import json_value, receipt
from .stage1_landmark_v92_evaluate import npz
from .stage1_model_a_v3_review import UI, js, packed, read_js

RELEASE = "MODEL_B_V29_JOINT_ANATOMICAL_REASONING_REVIEW.zip"
MODES = {m:f"V29-{m}-A4" for m in ("Selected","JLong")}
CHOICES = {"P2":("A0","Frozen map"),"V29A1":("A1","Geometric side"),
           "V29A2":("A2","Side and local superpoints"),"V29A3":("A3","Template on G0 clusters"),
           "V29A4":("A4","Template with revisable units"),"V29A4G":("A4G","Evidence-gated map")}
TRACK = ("Left TP","Right TP","Left SAP","Right SAP","SP")


def world_slots(frame, para, arrays, labels):
    x = arrays["local"][:,0]
    grid = np.linspace(x.min(),x.max(),len(frame["points"]))
    center = np.asarray(frame["points"])
    right = np.asarray(frame["right"])
    posterior = np.asarray(frame["posterior"])
    assigned = np.bincount(labels,minlength=26)
    result = []
    for j,(s,u,d) in enumerate(para):
        k = min(max(int(np.searchsorted(grid,s)),1),len(grid)-1)
        proportion = (s-grid[k-1])/max(1e-9,grid[k]-grid[k-1])
        blend = lambda m:m[k-1]+proportion*(m[k]-m[k-1])
        point = blend(center)+u*blend(right)+d*blend(posterior)
        result.append({"id":j,"level":j//5+1,"family":TRACK[j%5],"center":point,"matched":int(assigned[j])})
    return result


def overlay(archive,arm):
    fixed = archive["fixed_index"]
    lumbar = (archive["fixed_part"]<3) & (fixed>=0)
    ix = fixed[lumbar]
    fields = archive[f"{arm}_matched_components"][lumbar]
    part,level,side=fields.T
    status = np.where(~part,4,np.where(~side,3,np.where(~level,2,1)))
    projected = np.zeros(len(archive["vertex_index"]),np.uint8)
    np.maximum.at(projected,ix,status)
    return projected


def layer(root,out,v17,plan,fold,sid,model,src,folder):
    route = MODES[model]
    act = out/"actor"/model/fold/f"{sid}.npz"
    ev = out/"evaluator"/model/fold/f"{sid}.npz"
    stamp = sealed(act.with_suffix(".json"))
    grades = sealed(ev.with_suffix(".json"))
    a, truth = npz(act),npz(ev)
    check(act,stamp["arrays_sha256"])
    check(ev,grades["arrays_sha256"])
    pred,card,_ = source(root,out,v17,plan,"held",model,fold,sid)
    xyz,_,graph = geometry(src,pred,card)
    np.testing.assert_array_equal(a["vertex_index"],truth["vertex_index"])
    np.testing.assert_array_equal(a["vertex_index"],pred["vertex_index"])
    frame = stamp["frames"][stamp["chosen_frame"]]
    p = pred["probability"]
    top = np.argsort(-p,axis=1,kind="stable")[:,:2]
    methods,reps,panels,evaluations = {},{},{},{}
    for key,(arm,label) in CHOICES.items():
        z = a[arm]
        member = a.get(f"member_{arm}",a["member_A0"])
        reps[key] = {"membership":packed(member,"<i4"),"semantic":packed(z[:,0],"u1")}
        status = stamp["alternatives"].get("A4" if arm=="A4G" else arm)
        index = None
        template = []
        accept = status and status["accepted"]
        if status:
            for i,t in enumerate(status["trials"]):
                start = t["start"]
                template.append({"id":i,"anchor":start["anchor"],"mode":start["mode"],
                         "energy":t["objective"],"slots":world_slots(frame,t["slots"],a,t["labels"]),
                         "selected":i==status["selected"],"absolute":status["absolute"] and i==status["selected"]})
            if arm!="A4G" or accept:
                index = status["trials"][status["selected"]]["start"]["anchor"] if status["absolute"] else None
        raw_anchor = card["numbering"]["anchor"]
        anchor = card["anchors"][index] if index is not None else (
            {"valid":False} if arm in ("A3","A4") else raw_anchor)
        methods[key] = {"values":packed(z[:,1],"u1"),"representation":key,"side":packed(z[:,2],"i1"),
                        "anchor":(np.array(anchor["anchor_xyz"])*[-1,1,1] if anchor.get("valid") and anchor.get("anchor_xyz") else None),
                        "measuredAssigned":int((z[:,1]>0).sum()),"measuredTotal":len(z)}
        records = clusters(xyz,member)
        panels[key] = {"embedding":"J-Long","clusters":records,
                       "reason":status["guard"] if arm=="A4G" else status["reason"] if status else label,
                       "regionCount":sum(i["valid"] for i in card["anchors"]),
                       "rawEdge":raw_anchor["s"] if raw_anchor["valid"] else None,
                       "selectedEdge":anchor["s"] if anchor["valid"] else None,
                       "selectedSource":anchor.get("source"),"registration":template}
        g = grades["scores"][arm]
        evaluations[key] = {"joint":g["lumbar"],"denominator":g["lumbar_den"],
            "part":g["part"],"side":g["side"],"level":g["level"],"candidate":g.get("candidate_oracle"),
            "jointOracle":g["partition_oracle"],"error":packed(overlay(truth,arm),"u1")}
    public = {**src,"variant":route,"methods":methods,"representations":reps,
              "graph":packed(graph,"<f4"),"graphDetails":{"edges":card["edges"],"probability":card["probabilities"]["learned"]},
              "representationAudit":{"case":sid,"arms":panels,"numbering":True,
                 "recovered":packed((a["A4"][:,1]>0)&(a["A0"][:,1]==0),"u1"),
                 "features":{"J-Long":packed(feature_plot(pred["embedding"]),"<f4")},
                 "confidence":{"J-Long":packed(p.max(1),"<f4")}},
              "jointIdentity":{"frame":frame,"frameVariant":stamp["chosen_frame"],"units":stamp["partition_units"],
                 "probability":packed(p,"<f4"),"alternatives":packed(top,"u1"),
                 "superpoint":packed(a["superpoint"],"<i4"),"distance":packed(a["local"][:,1],"<f4"),
                 "uncertainty":packed(a["side_uncertainty_mm"],"<f4"),
                 "landmark":stamp["source"].get("landmark",{}).get("status","unavailable"),
                 "margins":[(np.asarray(x["endpoints"])*[-1,1,1]).tolist()
                            for x in stamp["source"].get("landmark",{}).get("observations",[])],
                 "localRecoveries":len(stamp["local_moves"]),"fork":model},
              "checkpointRoute":{"arm":model,"sha256":stamp["checkpoint"]}}
    evaluation = {"id":sid,"variant":route,
                  "owner":packed(np.where(truth["native_owner"]>0,truth["native_owner"],0),"u1"),
                  "part":packed(truth["native_part"],"i1"),"side":packed(truth["native_side"],"i1"),
                  "jointIdentity":evaluations}
    a_dest,e_dest=(folder/f"{route}{suffix}.js" for suffix in ("","-evaluation"))
    js(a_dest,"SONO_CASE",json_value(public))
    js(e_dest,"SONO_EVALUATION",json_value(evaluation))
    return {"points":len(xyz),"arms":list(CHOICES),"actor":file_sha256(a_dest),"evaluator":file_sha256(e_dest)}


def heatmaps(v17,plan,out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import TwoSlopeNorm

    del v17
    for model in MODES:
        cases = [sealed(out/"evaluator"/model/f/f"{s}.json") for f,s in phase_cases(plan,"held")]
        cases.sort(key=lambda r:(r["cohort"],r["sid"]))
        fig,axes = plt.subplots(1,2,figsize=(18,12),layout="constrained")
        for ax,rs in zip(axes,(cases[:22],cases[22:]),strict=True):
            cells=[]
            for r in rs:
                a,b = (r["scores"][k] for k in ("A0","A4"))
                n = b["lumbar_den"]
                cells.append([100*k/n for k in (b["part"],b["side"],b["level"],a["lumbar"],b["lumbar"],
                    b["partition_oracle"],b["candidate_oracle"],b["lumbar"]-a["lumbar"])])
            v = np.array(cells)
            im=ax.imshow(v[:,:7],vmin=0,vmax=100,cmap="cividis",aspect="auto",extent=(-.5,6.5,len(rs)-.5,-.5))
            ax.imshow(v[:,7:],cmap="RdBu",norm=TwoSlopeNorm(vmin=-100,vcenter=0,vmax=100),aspect="auto",
                      extent=(6.5,7.5,len(rs)-.5,-.5))
            ax.set_xlim(-.5,7.5)
            ax.set_xticks(range(8),["Part","Side","Level","A0 joint","A4 joint","Joint unit\noracle","Joint pool\noracle","Joint Δ\n(pp)"],fontsize=8)
            ax.set_yticks(range(len(rs)),[r["sid"] for r in rs],fontsize=8)
            for j,line in enumerate(v):
                for k,value in enumerate(line):
                    ax.text(k,j,f"{value:+.1f}" if k==7 else f"{value:.1f}",ha="center",va="center",fontsize=7,
                            color="black" if value>52 or (k==7 and abs(value)<55) else "white")
        fig.colorbar(im,ax=axes,shrink=.65,label="Percent on fixed lumbar domain")
        fig.suptitle(f"V29 fixed lumbar joint identity · {model}")
        fig.savefig(out/"results"/f"heatmap-{model}.png",dpi=155)
        plt.close(fig)


def viewer(root,out):
    v17,plan=upstream(root)
    original=out.parent/"sonogym-v25-1"/"review"/"viewer"
    dest=out/"review"/"viewer"
    dest.mkdir(parents=True,exist_ok=True)
    for folder in ("cases","isaac-sim"):
        if not (dest/folder).exists():
            copytree(original/folder,dest/folder,copy_function=link_or_copy)
    for p in original.iterdir():
        if p.is_file():
            copy2(p,dest/p.name)
    copy2(UI/"viewer.js",dest/"viewer.js")
    page=(UI/"index.html").read_text()
    marker="<!-- review-configurations -->"
    if page.count(marker)!=1:
        raise ValueError("Missing replay config marker")
    (dest/"index.html").write_text(page.replace(marker,'<script defer src="configurations.js"></script>'))
    config=read_js(original/"configurations.js","SONO_CONFIGS")
    config["methods"].update({k:[f"V29 · {a} · {label}",label] for k,(a,label) in CHOICES.items() if k!="P2"})
    config["jointIdentityRouting"]={"modes":list(MODES.values()),"methods":list(CHOICES),"default":MODES["Selected"]}
    manifest={}
    for fold,sid in phase_cases(plan,"held"):
        folder=dest/"cases"/sid
        src=read_js(folder/f"{config['routes'][sid]['V25_1_D1']}.js","SONO_CASE")
        manifest[sid]={}
        for model,route in MODES.items():
            config["labels"][route]=f"V29 · {'V27 primary' if model=='Selected' else 'J-Long/S1 control'}"
            config["cases"][sid].append(route)
            config["routes"][sid][route]=route
            manifest[sid][route]=layer(root,out,v17,plan,fold,sid,model,src,folder)
    js(dest/"configurations.js","SONO_CONFIGS",config)
    note="""# V29 standalone review

Open **viewer/index.html**. Use Reconstruction to choose a V29 representation
and Method to switch between the original map, geometric side, local units,
and the two template experiments. Representation audit exposes the point
probability vector, local side uncertainty and the alternate initializations.
Enable Graph to show the measured contours of the local frame and template
slots. Hollow slots have no measured assignment. Reference loads the
fixed-domain evaluation overlay separately.
"""
    (dest/"START_HERE.md").write_text(note)
    (out/"review"/"START_HERE.md").write_text(note)
    receipt(out/"review"/"manifest.json",{"cases":manifest,"config":file_sha256(dest/"configurations.js")})
    heatmaps(v17,plan,out)
    print("Exported 44 cases with separate actor and fixed evaluator overlays",flush=True)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("root",type=Path)
    parser.add_argument("out",type=Path)
    parser.add_argument("action",choices=("viewer","package"))
    args=parser.parse_args()
    if args.action=="viewer":
        viewer(args.root,args.out)
    else:
        package(args.out,RELEASE,PROTOCOL,"PHASE1_MODEL_B_V29*",extra=("baseline","fitting_actor","priors"))


if __name__=="__main__":
    main()
