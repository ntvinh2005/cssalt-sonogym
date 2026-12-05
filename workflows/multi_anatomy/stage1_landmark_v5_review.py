"""Render matched semantic predictions and offline labels on measured geometry."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
from scipy.spatial import cKDTree

from run_stage1_confirmation import file_sha256, read_json, validate_seal, write_json, write_seal
from .stage1_landmark_review import CAMERAS
from .stage1_landmark_v3_inputs import held_evidence
from .stage1_landmark_v5_evaluate import choose
from .stage1_landmark_v5_model import CONFIG
from .stage1_landmark_v5_quality import COLORS
from .stage1_multilane_clouds import read_cloud
from .stage1_multilane_review import encode
from .stage1_scaled_review import viewer_layer


def comparison(xyz,session,truth,predictions,out):
    colors=np.array(["#363f49",*COLORS])
    views={"Measured geometry":None,"Offline CT transfer":truth,**predictions}
    fig,axes=plt.subplots(1,len(views),figsize=(3.3*len(views),6.5),layout="constrained",sharex=True,sharey=True)
    uv=xyz@CAMERAS["posterior"][:2].T
    for ax,(title,labels) in zip(axes,views.items()):
        color="#7c8992" if labels is None else colors[labels+1]
        ax.scatter(*uv.T,s=2,c=color,alpha=.8)
        ax.set_title(title)
        ax.set_aspect("equal")
        ax.set_xlabel("Robot-base projection (mm)")
    axes[0].set_ylabel("Robot-base projection (mm)")
    legend=[Line2D([],[],marker="o",linestyle="None",color=c,label=k) for k,c in
            zip(("Unknown","TP","SAP","SP","Sacrum","Other"),colors)]
    fig.legend(handles=legend,ncol=6,loc="outside lower center")
    fig.suptitle(f"{session} · identical fused measured vertices")
    fig.savefig(out/f"{session}_semantic_comparison.png",dpi=140)
    plt.close(fig)


def histories(out,evaluation):
    fig,(loss,f1)=plt.subplots(1,2,figsize=(12,4.4),layout="constrained")
    for key in evaluation["arms"]:
        history=read_json(out/"models"/key/"history.json")
        line,=loss.plot([x["epoch"] for x in history],[x["loss"] for x in history],label=key)
        f1.plot([x["epoch"] for x in history],[x["calibration"]["macro_F1"] for x in history],c=line.get_color())
    loss.set(xlabel="Epoch",ylabel="Weighted cross-entropy")
    f1.set(xlabel="Epoch",ylabel="Calibration macro F1")
    loss.legend(ncol=2,fontsize=8)
    fig.savefig(out/"learning_curves.png",dpi=140)
    plt.close(fig)


def geometry_distribution(cloud,truth,meta):
    xyz=cloud["xyz_mm"]
    # Only use well-populated and locally planar neighborhoods for orientation.
    query=np.linspace(0,len(xyz)-1,min(1800,len(xyz)),dtype=int)
    distance,index=cKDTree(xyz).query(xyz[query],k=24,workers=1)
    local=xyz[index]-xyz[index].mean(1,keepdims=True)
    eigen,axes=np.linalg.eigh(local.transpose(0,2,1)@local/len(index[0]))
    valid=(distance[:,-1]<=8)&(eigen[:,1]>1.0)&(eigen[:,0]<.35*eigen[:,1])
    stats={}
    for c in range(5):
        labels=truth==c
        take=valid&(truth[query]==c)
        summaries={}
        if labels.any():
            summaries={"observed_robot_base_extent_mm":np.ptp(xyz[labels],axis=0).tolist(),
                       "density_by_observation_count_p10_p50_p90":np.quantile(cloud["observations"][labels],[.1,.5,.9]).tolist(),
                       "provenance_frames":len(np.unique(cloud["frame"][labels])),
                       "provenance_lanes":len(np.unique(cloud["lane"][labels]))}
        stats[str(c)]={**summaries,"normal_samples":int(take.sum()),
                       "absolute_posterior_normal_axis_p10_p50_p90":np.quantile(abs(axes[take,2,0]),[.1,.5,.9]).tolist() if take.any() else []}
    return {"role":meta["role"],"anatomy":meta["anatomy"],"geometry_by_class":stats}


def review(source,v2,prior,out):
    for name in ("inventory","readiness","prediction_seal","evaluation"):
        validate_seal(out/f"{name}.json")
    inventory=read_json(out/"inventory.json")
    evaluation=read_json(out/"evaluation.json")
    receipt=read_json(out/"prediction_seal.json")
    old=read_json(v2/"predictions.json")
    cfg=read_json(CONFIG)
    scenes={}
    distributions={}
    principal=f"S2-{cfg['principal_seed']}"
    best_available=[k for k in (principal,"S0-61","S1-61","S2-common-61","S3-61") if k in evaluation["arms"]]
    for session,meta in inventory["sessions"].items():
        d=source/"actor"/session
        cloud=read_cloud(d/"A_fused.npz")
        raw=read_cloud(d/"A_raw.npz")
        xyz=cloud["xyz_mm"]
        refdir=prior/"matched/clouds"/session/"evaluator"
        origin=np.asarray(read_json(refdir/"metrics.json")["home_robot_base_mm"])
        with np.load(out/"labels"/f"{session}.npz",allow_pickle=False) as z:
            truth,quality=z["fused_label"],z["fused_quality"]
        distributions[session]=geometry_distribution(cloud,truth,meta)
        pcloud=viewer_layer(cloud,"Fused measured points",[.43,.70,.81],origin,cap=len(xyz))
        pcloud.update(semanticReference=encode(truth+1,"u1"),semanticQuality=encode(quality,"u1"))
        layers={"A_fused":pcloud,"raw":viewer_layer(raw,"Raw measured points (display sample)",[.43,.68,.75],origin)}
        layers["CT_ref"]=viewer_layer(read_cloud(refdir/"ct_reference_surface.npz"),"CT reference surface · evaluator",
                                      [.64,.67,.70],origin)
        layers["CT_ref"].update(offline=True,alpha=.38)
        predictions={}
        if meta["role"]=="evaluation":
            pcloud["semanticV2"]=encode(held_evidence(v2,old,session)["part"].argmax(1)+1,"u1")
            views={}
            for arm in best_available:
                model=evaluation["arms"][arm]["receipt"]
                path=out/"predictions"/f"{arm}-{session}.npz"
                if file_sha256(path)!=receipt[arm]["sessions"][session]["sha256"]:
                    raise ValueError("Prediction payload changed")
                with np.load(path,allow_pickle=False) as z:
                    p=z["probability"]
                code=choose(p,model["threshold"])
                target=np.array([-1,*model["classes"]])[code+1]
                eval_mask=np.isin(truth,model["classes"])
                error=np.where(eval_mask,np.where(target<0,3,np.where(target==truth,1,2)),0)
                region=np.load(out/"region_predictions"/f"{arm}-{session}.npy",allow_pickle=False)
                predictions[arm]={"semanticPred":encode(target+1,"u1"),
                                  "semanticConfidence":encode(np.rint(p.max(1)*255),"u1"),
                                  "semanticRegion":encode(region,"<u2"),"semanticError":encode(error,"u1")}
                if arm in (principal,"S0-61","S1-61","S2-common-61"):
                    views[arm]=target
            comparison(xyz-origin,session,truth,views,out)
        points=np.column_stack([cloud[k] for k in ("frame","lane","pixel_row","pixel_col")]).astype(int).tolist()
        scenes[session]={"session_label":f"{session} · {meta['role']}","layers":layers,"landmarks":[],
                         "pointSources":points,"cameras":{k:v.tolist() for k,v in CAMERAS.items()},
                         "v5":{"predictions":predictions,"cloud_sha256":meta["cloud_sha256"]}}
    template=Path(__file__).with_name("stage1_multilane_viewer.html").read_text().replace("Phase 1 ultrasound surfaces","Model B V5 semantic segmentation")
    (out/"semantic_segmentation.html").write_text(template.replace("__DATA__",json.dumps(scenes,separators=(",",":"))))
    shapes={}
    for c,record in inventory["anatomies"].items():
        geometry=record["observed_mask_geometry"]
        centers=np.asarray([geometry[f"L{i}"]["ras_center_mm"] for i in range(1,6)])
        spacing=np.linalg.norm(np.diff(centers,axis=0),axis=1)
        dz=centers[-1,2]-centers[0,2]
        line=centers[0,:2]+((centers[:,2]-centers[0,2])/dz)[:,None]*(centers[-1,:2]-centers[0,:2])
        shapes[c]={"L1_to_L5_adjacent_median_center_spacing_mm":spacing.tolist(),
                   "maximum_center_deviation_from_L1_L5_chord_mm":float(np.max(np.linalg.norm(centers[:,:2]-line,axis=1)))}
    path=out/"geometry_distribution.json"
    write_json(path,{"sessions":distributions,"whole_level_centers_offline":shapes,
                     "orientation_criterion":"24 neighbors within 8 mm, middle covariance eigenvalue >1 mm², smallest <35% of middle"})
    write_seal(path)
    histories(out,evaluation)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("source","v2","prior","out"):
        p.add_argument(name,type=Path)
    a=p.parse_args()
    review(a.source,a.v2,a.prior,a.out)
