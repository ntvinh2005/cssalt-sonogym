"""Render verified dataset coverage, optimization and semantic predictions."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
import numpy as np

from run_stage1_confirmation import file_sha256, read_json, validate_seal, write_json, write_seal
from .stage1_landmark_review import CAMERAS
from .stage1_landmark_v51_data import audit_plane_footprint
from .stage1_landmark_v5_evaluate import choose
from .stage1_landmark_v5_quality import COLORS
from .stage1_landmark_v5_review import comparison
from .stage1_multilane_clouds import read_cloud
from .stage1_multilane_review import encode
from .stage1_scaled_review import viewer_layer

NAMES=("TP","SAP","SP","Sacrum","Other")


def historical_diagnosis(v5,out):
    files={}
    for seed in (61,113,257):
        path=v5/"models"/f"S2-{seed}"
        validate_seal(path/"frozen.json")
        seal=read_json(path/"frozen.json")
        if file_sha256(path/"checkpoint.pt")!=seal["checkpoint_sha256"]:
            raise ValueError("Historical checkpoint changed")
        history=read_json(path/"history.json")
        files[str(seed)]={"checkpoint_sha256":seal["checkpoint_sha256"],
                          "history_sha256":file_sha256(path/"history.json"),
                          "selected_epoch":seal["selected_epoch"],"historical_optimizer_steps":6*seal["epochs"],
                          "predicted_distribution_by_epoch":[np.array(h["calibration"]["confusion"]).sum(0).tolist() for h in history],
                          "macro_F1_by_epoch":[h["calibration"]["macro_F1"] for h in history],
                          "loss_by_epoch":[h["loss"] for h in history]}
    path=out/"historical_diagnosis.json"
    write_json(path,{"failed_seeds":files,"recorded":["training aggregate loss","calibration class confusion"],
                     "not_recorded":["fitting class recall","calibration cross entropy","per-block gradients and updates","per-step learning rate"],
                     "original_learning_rate_from_configuration":.0015})
    write_seal(path)


def distribution(bundle,out):
    names=list(bundle["sessions"])
    shape=[bundle["sessions"][a] for a in names]
    count=np.array([[s["counts"][n]["points"] for n in NAMES] for s in shape])
    fig,(ax,ar)=plt.subplots(2,1,figsize=(11,8),layout="constrained")
    for c,n in enumerate(NAMES):
        ax.bar(names,count[:,c],bottom=count[:,:c].sum(1),label=n,color=COLORS[c])
    ax.plot(names,[v["fused_points"] for v in shape],c="k",marker=".",label="All fused points")
    ax.tick_params(axis="x",rotation=25)
    ax.legend(ncol=3)
    ax.set(ylabel="Fused vertices",title="V5 admitted labels and recovered laminar Other")
    fit=[s for s in shape if s["role"]=="training"]
    original=np.array([[r["counts"][n]["points"] for n in NAMES[:4]] for r in fit])
    weights=np.minimum(4,np.sqrt(original.sum(0).max()/original.sum(0)))
    weighted=(original*weights)
    effective=np.column_stack(((weighted/weighted.sum(1,keepdims=True)).mean(0),np.full(4,.25)))
    x=np.arange(4)
    ar.bar(x-.17,effective[:,0],width=.33,label="Historical weighted loss")
    ar.bar(x+.17,effective[:,1],width=.33,label="Equal classes per anatomy")
    ar.set(xticks=x,xticklabels=NAMES[:4],ylabel="Mean loss weight share",ylim=(0,.6),title="Six fitting anatomies, one cloud per step")
    ar.legend()
    fig.savefig(out/"supervision_distribution.png",dpi=145);plt.close(fig)
    fig,ax=plt.subplots(figsize=(9,4.4),layout="constrained")
    values=[np.concatenate([r["counts"][n]["region_sizes"] for r in fit]) for n in NAMES]
    ax.boxplot(values,labels=NAMES,showfliers=False)
    ax.set(yscale="log",title="Supervised component size before region balancing",ylabel="Measured labelled vertices")
    fig.savefig(out/"region_contribution.png",dpi=145);plt.close(fig)
    row={}
    for case,original_row,weighted_row in zip(fit,original,weighted):
        per={}
        for i,k in enumerate(NAMES[:4]):
            sizes=np.asarray(case["counts"][k]["region_sizes"],float)
            factors=(sizes.sum()/len(sizes))/sizes
            per[k]={"points":int(original_row[i]),"historical_weight_share":float(weighted_row[i]/weighted_row.sum()),
                    "class_balanced_share":.25,"region_count":len(sizes),"region_balanced_share_within_class":1/len(sizes),
                    "per_point_region_reweight_p10_p50_p90":np.quantile(factors,[.1,.5,.9]).tolist()}
        row[case["anatomy"]]={"steps_per_six_steps":1,"classes":per}
    path=out/"effective_contributions.json"
    write_json(path,row)
    write_seal(path)


def optimization(out):
    stores={key.name:read_json(key/"history.json") for key in sorted((out/"models").iterdir())
            if (key/"frozen.json").exists()}
    fit_hist={key.name:read_json(key/"history.json") for key in sorted((out/"overfit").iterdir())}
    fig,axs=plt.subplots(2,2,figsize=(12,8),layout="constrained")
    for key,h in stores.items():
        x=[r["step"] for r in h]
        line,=axs[0,0].plot(x,[r["training_macro_F1"] for r in h],label=key)
        axs[0,1].plot(x,[r["metrics"]["calibration"]["macro_F1"] for r in h],c=line.get_color())
        axs[1,0].plot(x,[r["step_loss"] for r in h],c=line.get_color())
    for key,h in fit_hist.items():
        axs[1,1].plot([r["step"] for r in h],[r["training_macro_F1"] for r in h],label=key)
    for ax,title in zip(axs.ravel(),("Fitting anatomy macro","s1365 calibration macro","Optimizer-step loss","Single s0010 cloud overfit")):
        ax.set_title(title)
        ax.set_xlabel("Optimizer steps")
        ax.grid(alpha=.15)
    axs[0,0].legend(fontsize=8,ncol=2);axs[1,1].legend(fontsize=8)
    fig.savefig(out/"optimization_steps.png",dpi=145);plt.close(fig)

    for key in ("R0-61","R1-61","R2-61","E1-61","E2-61"):
        if key not in stores:continue
        h=stores[key]
        x=[z["step"] for z in h]
        n=len(h[0]["metrics"]["calibration"]["predicted_all"])
        mats=np.array([z["metrics"]["calibration"]["predicted_all"] for z in h])
        fig,axs=plt.subplots(2,3,figsize=(14,7.5),layout="constrained")
        for i,name in enumerate(NAMES[:n]):
            values=[z["metrics"]["calibration"]["classes"][str(i)]["F1"] for z in h]
            fit=[np.mean([u["classes"][str(i)]["F1"] or 0. for c,u in z["metrics"].items() if c!="calibration"]) for z in h]
            axs[0,0].plot(x,values,c=COLORS[i],label=name)
            axs[0,1].plot(x,fit,c=COLORS[i],label=name)
        axs[0,2].stackplot(x,(mats/mats.sum(1,keepdims=True)).T,colors=COLORS[:n])
        for block in sorted(set().union(*(z["gradient_l2"].keys() for z in h))):
            axs[1,0].plot(x,np.maximum(1e-12,[z["gradient_l2"].get(block,0.) for z in h]),label=block)
            axs[1,1].plot(x,np.maximum(1e-12,[z["update_l2"].get(block,0.) for z in h]),label=block)
        axs[1,2].plot(x,[z["metrics"]["calibration"]["confidence_percentiles"][1] for z in h])
        for ax,title in zip(axs.ravel(),("Calibration F1","Fitting F1","Predicted class proportions",
                                       "Gradient norm","Parameter update norm","Median max confidence")):
            ax.set_title(title);ax.set_xlabel("Optimizer steps");ax.grid(alpha=.12)
        axs[1,0].set_yscale("log");axs[1,1].set_yscale("log")
        axs[0,0].legend(fontsize=8);axs[1,0].legend(fontsize=7,ncol=2)
        fig.suptitle(key)
        fig.savefig(out/f"{key}_optimization.png",dpi=140);plt.close(fig)


def evaluation_figures(ev,out):
    selected=ev["calibration_selected"]
    models=[k for k in ("V5-S1",selected,"E0-61","E1-61","E2-61") if k in ev["arms"]]
    fig,axs=plt.subplots(1,len(models),figsize=(3.4*len(models),4.2),layout="constrained",squeeze=False)
    for ax,key in zip(axs.ravel(),models):
        source="historical_four" if key.startswith(("R","V5")) else "revised"
        m=np.array(ev["arms"][key]["pooled"][source]["point_weighted"]["confusion"])
        normalized=m/np.maximum(1,m.sum(1,keepdims=True))
        im=ax.imshow(normalized,cmap="Blues",norm=Normalize(0,1))
        for i,j in np.ndindex(m.shape):
            ax.text(j,i,str(m[i,j]),ha="center",va="center",c="white" if normalized[i,j]>.55 else "black",fontsize=8)
        labs=list(NAMES[:m.shape[0]])
        ax.set(xticks=np.arange(len(labs)+1),xticklabels=[*labs,"?"],
               yticks=np.arange(len(labs)),yticklabels=labs,title=key)
        ax.tick_params(axis="x",rotation=35)
    fig.colorbar(im,ax=list(axs.ravel()),shrink=.8,label="Reference-class fraction")
    fig.savefig(out/"confusion.png",dpi=145);plt.close(fig)

    fig,ax=plt.subplots(figsize=(9,4),layout="constrained")
    y=list(ev["neighborhoods"])
    for r,c in zip((4,8,16),COLORS):
        d=[ev["neighborhoods"][s][str(r)] for s in y]
        ax.plot(y,[k["median_max_distance_legacy_mm"] for k in d],c=c,ls="--",marker=".",label=f"V5 {r} mm")
        ax.plot(y,[k["median_max_distance_radius_mm"] for k in d],c=c,marker="o",label=f"V5.1 {r} mm")
    ax.set(ylabel="Median maximum sampled distance (mm)",title="Physical coverage before and after radius sampling")
    ax.legend(ncol=3,fontsize=9)
    fig.savefig(out/"radius_coverage.png",dpi=145);plt.close(fig)

    fig,(ax,ar)=plt.subplots(1,2,figsize=(11,4.2),layout="constrained")
    keys=[k for k in ("V5-S1",selected,"E0-61","E1-61","E2-61") if k in ev["arms"]]
    x=np.arange(len(keys))
    for j,case in enumerate(("s1082","s1336")):
        values=[ev["arms"][k]["pooled"]["historical_four"]["per_anatomy"][case]["macro_F1"] for k in keys]
        matched=[]
        for k in keys:
            sessions=[s for s in ev["arms"][k]["sessions"].values() if s["anatomy"]==case]
            n=sum(p["matches"] for s in sessions for p in s["regions_historical"].values())
            t=sum(p["reference"] for s in sessions for p in s["regions_historical"].values())
            matched.append(n/t)
        ax.bar(x+(j-.5)*.36,values,width=.34,label=case)
        ar.bar(x+(j-.5)*.36,matched,width=.34,label=case)
    for panel,title in ((ax,"Anatomy macro F1"),(ar,"Matched part-region recall")):
        panel.set(xticks=x,xticklabels=keys,title=title,ylim=(0,1))
        panel.tick_params(axis="x",rotation=20)
        panel.legend(fontsize=9)
    fig.savefig(out/"anatomy_and_regions.png",dpi=145);plt.close(fig)


def review(source,v5,prior,out):
    for n in ("dataset","evaluation","prediction_seal"):
        validate_seal(out/f"{n}.json")
    d,ev,p=(read_json(out/f"{n}.json") for n in ("dataset","evaluation","prediction_seal"))
    selected=p["selected_recovery_for_robustness"]
    model_order=[k for k in (selected,"V5-S1","R0-61","R1-61","R2-61","R2-region-61","E0-61","E1-61","E2-61")
                 if k in p["arms"]]
    model_order=list(dict.fromkeys(model_order))
    scenes={}
    side_rows=[]
    for sid,s in d["sessions"].items():
        actor=source/"actor"/sid
        cloud=read_cloud(actor/"A_fused.npz")
        raw=read_cloud(actor/"A_raw.npz")
        refdir=prior/"matched/clouds"/sid/"evaluator"
        origin=np.asarray(read_json(refdir/"metrics.json")["home_robot_base_mm"])
        with np.load(out/"labels"/f"{sid}.npz",allow_pickle=False) as z:
            revised,original,coarse,fine,quality,reviewed=(z[k] for k in ("fused_revised","fused_original","fused_coarse",
                                                                         "fused_fine","fused_quality","fused_review_source"))
            level,side=z["fused_level"],z["fused_side"]
        for code in range(27,32):
            for hand,description in ((0,"L"),(1,"R"),(-1,"unknown")):
                for part in (0,1,4):
                    take=(revised==part)&(level==code)&(side==hand)
                    side_rows.append({"anatomy":s["anatomy"],"session":sid,"role":s["role"],"level":f"L{32-code}",
                                      "side":description,"class":NAMES[part],"points":int(take.sum()),
                                      "frames":len(np.unique(cloud["frame"][take])),"lanes":len(np.unique(cloud["lane"][take]))})
        primary=viewer_layer(cloud,"Fused measured points",[.43,.70,.81],origin,cap=len(revised))
        primary.update(semanticReference=encode(revised+1,"u1"),semanticOriginal=encode(original+1,"u1"),
                       semanticCoarse=encode(coarse+1,"u1"),semanticFine=encode(np.where(fine==3,4,fine)+1,"u1"),
                       semanticQuality=encode(np.where(reviewed>=0,6,quality),"u1"))
        layers={"A_fused":primary,"raw":viewer_layer(raw,"Raw measured points (display sample)",[.43,.68,.75],origin)}
        layers["CT_ref"]=viewer_layer(read_cloud(refdir/"ct_reference_surface.npz"),
                                      "CT reference surface · evaluator",[.64,.67,.70],origin)
        layers["CT_ref"].update(offline=True,alpha=.38)
        predictions,visuals={},{}
        for key in model_order:
            a=p["arms"][key]
            if sid not in a["sessions"]:continue
            path=out/"predictions"/f"{key}-{sid}.npz"
            if file_sha256(path)!=a["sessions"][sid]["sha256"]:
                raise ValueError("Changed prediction payload")
            with np.load(path,allow_pickle=False) as z:
                prob=z["probability"]
            pred=choose(prob,a["threshold"])
            errors=np.where((revised<0)|(revised>=prob.shape[1]),0,
                           np.where(pred<0,3,np.where(pred==revised,1,2)))
            model_color={"semanticPred":encode(pred+1,"u1"),"semanticConfidence":encode(np.rint(prob.max(1)*255),"u1"),
                         "semanticError":encode(errors,"u1")}
            cluster=out/"regions"/f"{key}-{sid}.npy"
            if cluster.exists():
                model_color["semanticRegion"]=encode(np.load(cluster,allow_pickle=False),"<u2")
            predictions[key]=model_color
            if key in {selected,"V5-S1","E1-61","E2-61"}:visuals[key]=pred
        if visuals:
            comparison(cloud["xyz_mm"]-origin,sid,revised,visuals,out)
        points=np.column_stack([cloud[k] for k in ("frame","lane","pixel_row","pixel_col")]).astype(int).tolist()
        scenes[sid]={"session_label":f"{sid} · {s['role']}","layers":layers,"landmarks":[],"pointSources":points,
                     "cameras":{k:m.tolist() for k,m in CAMERAS.items()},
                     "v5":{"predictions":predictions,"cloud_sha256":s["cloud_sha256"]}}
    template=Path(__file__).with_name("stage1_multilane_viewer.html").read_text().replace(
        "Phase 1 ultrasound surfaces","Model B V5.1 recovery")
    (out/"semantic_recovery.html").write_text(template.replace("__DATA__",json.dumps(scenes,separators=(",",":"))))
    with (out/"side_level_distribution.csv").open("w",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(side_rows[0]))
        writer.writeheader()
        writer.writerows(side_rows)
    historical_diagnosis(v5,out)
    distribution(d,out)
    optimization(out)
    evaluation_figures(ev,out)
    audit_plane_footprint(source,v5,prior,out)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("source","v5","prior","out"):
        p.add_argument(k,type=Path)
    a=p.parse_args()
    review(a.source,a.v5,a.prior,a.out)
