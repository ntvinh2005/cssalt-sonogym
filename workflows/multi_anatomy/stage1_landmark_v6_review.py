"""Extend the V5.1 measured-cloud review and export blinded boundary panels."""

import argparse
import json
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial import cKDTree

from run_stage1_confirmation import file_sha256, read_json
from .stage1_landmark_v51_data import native_inputs, sample_panel
from .stage1_landmark_v5_evaluate import choose
from .stage1_landmark_v6_data import PROTOCOL, check, read_samples, sealed
from .stage1_landmark_v6_train import freeze
from .stage1_multilane_clouds import read_cloud
from .stage1_multilane_review import encode

VIEWER=Path("workflows/multi_anatomy/stage1_multilane_viewer.html")
NAMES=("Unknown","TP","SAP","SP","Sacrum","Other")


def proposal_panels(source,v5,v51,prior,out):
    manifest=sealed(out/"dataset.json")
    inventory=sealed(v5/"inventory.json")
    dep=sealed(source/"model_a_dependencies.json")
    rng=np.random.default_rng(read_json(PROTOCOL)["review_seed"])
    chosen={}
    for sid in ("s0010","s1365","s1082","s1082_recovery","s1336"):
        r=manifest["sessions"][sid]
        f=out/"labels"/f"{sid}.npz"
        check(f,r["labels_sha256"])
        with np.load(f,allow_pickle=False) as archive:
            z={k:archive[k] for k in ("native","instance","owner_ijk","semantic","source_level","valid_ray_owner","boundary","near_other_owner","side")}
        cloud=read_cloud(source/"actor"/sid/"A_fused.npz")
        x=cloud["xyz_mm"]
        rows=[]
        qualified=(z["valid_ray_owner"]>0)&(z["semantic"]<0)
        sap=z["valid_ray_owner"]>0
        sap &= z["native"]==6
        for name,code in (("lamina_SAP",3),("IAP_SAP",7),("unknown_boundary",0)):
            mask=qualified & (z["native"]==code) if code else qualified & (z["boundary"]|z["near_other_owner"])
            if code:
                nearby=cKDTree(x[sap]).query(x)[0] if sap.any() else np.full(len(x),np.inf)
                mask &= nearby<=6
            pool=np.flatnonzero(mask)
            for idx in rng.choice(pool,min(len(pool),2),replace=False):
                patch=np.flatnonzero((np.linalg.norm(x-x[idx],axis=1)<=4)&(z["native"]==z["native"][idx])&
                                    (z["source_level"]==z["source_level"][idx])&qualified)
                rows.append(dict(id=f"{sid}-{name}-{len(rows)}",index=int(idx),native=int(z["native"][idx]),
                                 ijk=z["owner_ijk"][idx].tolist(),level=int(z["source_level"][idx]),part=name,
                                 side=int(z["side"][idx]),patch_indices=patch.tolist(),pool=len(pool)))
        if not rows:
            continue
        info={**inventory["anatomies"][r["anatomy"]],"case":r["anatomy"]}
        root=prior/"matched"/"clouds"/sid/"evaluator"
        c,sim,sg,_,native,_,_,_=native_inputs(source,info,read_json(root/"metrics.json"))
        public=Path(dep["sessions"][sid]["inference_public"])
        check(public/"ultrasound.npz",read_json(source/"actor"/sid/"actor.json")["public_ultrasound_sha256"])
        with np.load(public/"ultrasound.npz",allow_pickle=False) as a:
            images=a["ultrasound"]
        fig,ax=plt.subplots(len(rows),5,figsize=(12,1.95*len(rows)),squeeze=False,layout="constrained")
        native_ct=np.asarray(c.dataobj)
        for row,axes in zip(rows,ax):
            sample_panel(c,sg,sim,native_ct,native,cloud,images,row,axes)
        fig.suptitle(sid+" · native references and recorded B-mode · blinded to model predictions",fontsize=13)
        fig.savefig(out/f"{sid}_boundary_review.png",dpi=112)
        plt.close(fig)
        chosen[sid]={"role":r["role"],"proposals":rows}
    freeze(out/"boundary_panels.json",dict(sessions=chosen,seed=read_json(PROTOCOL)["review_seed"],
           dataset_sha256=file_sha256(out/"dataset.json"),selection="stratified from evaluator boundaries without reading model predictions"))


def error_colors(ref,pred,score):
    out=np.zeros(len(ref),np.uint8)
    matched={j["reference"]:j["prediction"] for j in score["matches"]["0.5"]}
    known=(ref>=0)|(ref==-2)
    for k in np.unique(pred[pred>=0]):
        ix=pred==k
        if not np.any(known&ix):
            continue
        positive=[r for r in np.unique(ref[ix]) if r>=0 and np.sum(ix&(ref==r))>=max(12,.15*np.sum(ref==r))]
        if len(positive)>1:
            out[ix&known]=2
        else:
            for rid in positive:
                peers=[q for q in np.unique(pred[ref==rid]) if q>=0 and np.sum((ref==rid)&(pred==q))>=max(12,.15*np.sum(ref==rid))]
                color=3 if len(peers)>1 else 1 if matched.get(rid)==k else 4
                out[ix&(ref==rid)]=color
            out[ix&known&(out==0)]=4
    out[known&(pred<0)]=4
    return out


def instance_rgb(labels):
    phi=(labels+1)*.61803398875*2*np.pi
    rgb=.62+.29*np.cos(phi[:,None]+np.arange(3)*2*np.pi/3)
    rgb[labels<0]=[.24,.27,.31]
    rgb[labels==-2]=[.60,.48,.73]
    return rgb


def static_comparison(out,sid,coords,reference,predictions):
    choices=("I0","I0-S","I1-61","I2-61","I3-61")
    fig,ax=plt.subplots(3,len(choices)+2,figsize=(19.8,11),squeeze=False,layout="constrained")
    items=[("Measured",None),("Reference (offline)",reference),*((k,predictions[k]) for k in choices)]
    x,y,z=coords.T
    views=((y,-x),(z,-x),(.84*y+.54*z,-.91*x+.25*y-.15*z))
    for row,(u,v) in enumerate(views):
        for col,(name,l) in enumerate(items):
            panel=ax[row,col]
            panel.scatter(u,v,c=instance_rgb(l) if l is not None else "#7b8793",s=1.8,linewidth=0)
            if row==0:
                panel.set_title(name)
            if col==0:
                panel.set_ylabel(("Posterior","Lateral","Oblique")[row]+" (mm)")
            panel.set_aspect("equal");panel.grid(alpha=.15)
    fig.suptitle(sid+" · measured posterior surfaces · anonymous instances",fontsize=14)
    fig.savefig(out/f"{sid}_instance_comparison.png",dpi=130)
    plt.close(fig)


def embeddings(out,sid,ref,model,sealed_arrays):
    e=sealed_arrays["embedding"]
    xy=(e-e.mean(0))@np.linalg.svd(e-e.mean(0),full_matrices=False)[2][:2].T
    fig,panels=plt.subplots(1,2,figsize=(9,4),layout="constrained")
    for panel,name,labels in zip(panels,("Actor clusters","Reference (offline)"),(sealed_arrays["instance"],ref)):
        panel.scatter(*xy.T,c=instance_rgb(labels),s=2,linewidth=0)
        panel.set(title=name,xlabel="PC1",ylabel="PC2")
    fig.suptitle(f"{sid} · {model} · per-cloud embedding PCA")
    fig.savefig(out/f"{sid}_embedding_PCA.png",dpi=135)
    plt.close(fig)


def render(source,v51,out):
    d,records=read_samples(source,out,{"training","calibration","evaluation"},with_labels=True)
    ev=sealed(out/"evaluation.json")
    ps=sealed(out/"prediction_seal.json")
    pkg=read_json(v51/"prediction_seal.json")
    base=(v51/"semantic_recovery.html").read_text()
    inherited=json.loads(re.search(r'<script id="dataset" type="application/json">(.*?)</script>',base,re.S)[1])
    scenes={}
    for sid in ("s0010","s1365","s1082","s1082_recovery","s1336"):
        scene=inherited[sid]
        semantic=scene["v5"]
        semantic["predictions"]={k:semantic["predictions"][k] for k in ("E1-61","R2-61")}
        if semantic["cloud_sha256"]!=d["sessions"][sid]["cloud_sha256"]:
            raise ValueError("V5.1 scene changed measured cloud")
        rec=records[sid]
        ref=rec["instance"]
        primary=scene["layers"]["A_fused"]
        assert len(ref)==primary["count"]==len(scene["pointSources"])
        primary["instanceReference"]=encode(np.where(ref>=0,ref+1,np.where(ref==-2,7,0)),"<u2")
        with np.load(v51/"predictions"/f"E1-61-{sid}.npz",allow_pickle=False) as z:
            parts=choose(z["probability"],pkg["arms"]["E1-61"]["threshold"])
        outputs={}
        pred={}
        for arm,e in ps["arms"].items():
            file=out/"predictions"/f"{arm}-{sid}.npz"
            check(file,e["sessions"][sid]["sha256"])
            with np.load(file,allow_pickle=False) as zz:
                z={k:zz[k] for k in ("instance","confidence","embedding","semantic_probability") if k in zz.files}
            p,conf=z["instance"],z["confidence"]
            pred[arm]=p
            m=ev["arms"][arm]["sessions"][sid]
            outputs[arm]=dict(instancePred=encode(p+1,"<u2"),instanceConfidence=encode(np.rint(conf*255),"u1"),
                instanceErrors=encode(error_colors(ref,p,m),"u1"),unassigned=int((p<0).sum()),
                composition=[dict(id=int(i)+1,points=int((p==i).sum()),semantics=np.bincount(parts[p==i]+1,minlength=6).tolist())
                             for i in np.unique(p[p>=0])])
            if arm=="I3-61":
                pred_sem=choose(z["semantic_probability"],pkg["arms"]["E1-61"]["threshold"])
                semantic["predictions"]["I3-61"]={"semanticPred":encode(pred_sem+1,"u1"),
                     "semanticConfidence":encode(np.rint(z["semantic_probability"].max(1)*255),"u1")}
            if arm==ps["calibration_selected_learned"]:
                embeddings(out,sid,ref,arm,z)
        scene["v6"]={"predictions":outputs}
        scenes[sid]=scene
        static_comparison(out,sid,rec["xyz"],ref,pred)
    training_curves(out)
    template=VIEWER.read_text()
    html=template.replace("__DATA__",json.dumps(scenes,separators=(",",":")).replace("</","<\\/"))
    (out/"instance_segmentation.html").write_text(html)


def training_curves(out):
    fig,ax=plt.subplots(1,3,figsize=(14,4.2),layout="constrained")
    for path in sorted((out/"models").glob("*/history.json")):
        h=read_json(path)
        steps=[r["step"] for r in h]
        ax[0].plot(steps,[r["validation"]["metrics"]["scores"]["0.5"]["PQ"] for r in h],marker=".",label=path.parent.name)
        ax[1].plot(steps,[r["fit_embedding"]["between_min"] for r in h],marker=".")
        ax[2].semilogy(steps,[max(r["update"]["gradient_l2"].get("embedding",0),1.e-8) for r in h],marker=".")
    for a,label in zip(ax,("Calibration observed PQ at IoU 0.50","Minimum fitting centroid distance","Instance-head gradient norm")):
        a.set(xlabel="Optimizer updates",ylabel=label)
        a.grid(alpha=.2)
    ax[0].legend(fontsize=8)
    fig.savefig(out/"training_diagnostics.png",dpi=145)
    plt.close(fig)


def score_review(v51,out,decisions_path):
    panels=sealed(out/"boundary_panels.json")
    decisions=read_json(decisions_path)
    check(out/"boundary_panels.json",decisions["panel_sha256"])
    sem=sealed(v51/"prediction_seal.json")
    selected=sem["arms"]["E1-61"]
    names={}
    for sid,r in panels["sessions"].items():
        p=v51/"predictions"/f"E1-61-{sid}.npz"
        check(p,selected["sessions"][sid]["sha256"])
        with np.load(p,allow_pickle=False) as z:
            f=z["probability"]
        for c in r["proposals"]:
            key=c["id"]
            decision=decisions["decisions"][key]
            i=c["index"]
            names[key]=dict(session=sid,partition=r["role"],measured_index=i,native_proposal=c["native"],
                           stratum=c["part"],decision=decision,actor_argmax=NAMES[int(f[i].argmax())+1],
                           actor_confidence=float(f[i].max()),above_actor_threshold=bool(f[i].max()>=selected["threshold"]))
    freeze(out/"boundary_findings.json",dict(panel_sha256=decisions["panel_sha256"],reviewer=decisions["reviewer"],
           decisions_sha256=file_sha256(decisions_path),rows=names,
           scope="reference-only review completed and frozen before joining actor outputs; no labels changed"))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for k in ("source","v5","v51","prior","out"):
        parser.add_argument(k,type=Path)
    parser.add_argument("stage",choices=("panels","render","score"))
    parser.add_argument("--decisions",type=Path)
    a=parser.parse_args()
    if a.stage=="panels":
        proposal_panels(a.source,a.v5,a.v51,a.prior,a.out)
    elif a.stage=="render":
        render(a.source,a.v51,a.out)
    else:
        score_review(a.v51,a.out,a.decisions)
