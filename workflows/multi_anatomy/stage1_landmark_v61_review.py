"""Render region association using the measured-point V6 viewer."""

import argparse
from base64 import b64decode
import json
from itertools import combinations
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial import cKDTree

from run_stage1_confirmation import file_sha256
from .stage1_landmark_v6_data import check, read_samples, sealed
from .stage1_landmark_v6_review import error_colors, instance_rgb
from .stage1_landmark_v6_train import freeze
from .stage1_multilane_review import encode

VIEWER=Path("workflows/multi_anatomy/stage1_multilane_viewer.html")


def figures(out,sid,xyz,truth,pred,reg,arms,selected_geometry,learned):
    method=("I0-S","G1","G2","G3")
    if learned:
        method=(*method,learned)
    fig,axs=plt.subplots(3,3+len(method),figsize=(3*(3+len(method)),10),squeeze=False,layout="constrained")
    x,y,z=(xyz-xyz.mean(0)).T
    views=((y,-x),(z,-x),(.84*y+.54*z,-.91*x+.25*y-.15*z))
    layers=[("Measured",None),("Oracle reference",truth),("Proposals",reg),*((k,pred[k]) for k in method)]
    for j,(u,v) in enumerate(views):
        for ax,(name,labels) in zip(axs[j],layers):
            ax.scatter(u,v,c=instance_rgb(labels) if labels is not None else "#8d9dab",s=1.7,linewidth=0)
            ax.set_aspect("equal")
            ax.grid(alpha=.18)
            if j==0:
                ax.set_title(name)
        axs[j,0].set_ylabel(("Posterior","Lateral","Oblique")[j]+" (mm)")
    fig.suptitle(f"{sid} · measured geometry, disjoint proposals and final anonymous instances")
    fig.savefig(out/f"{sid}_region_comparison.png",dpi=120)
    plt.close(fig)

    f,ax=plt.subplots(1,2,figsize=(12,4.2),layout="constrained")
    for a,name in zip(ax,(selected_geometry,learned or "G3")):
        data=arms[name]
        for l,p,c in zip(("TP","SAP","SP","Other","Combined"),data["profile"],("#2482c4","#e17729","#239a58","#90959a","#272a33")):
            a.plot(data["longitudinal_mm"],p,label=l,c=c)
        for peak in data["profile_peaks_mm"]:
            a.axvline(peak,ls=":",c="#55585f",alpha=.7)
        a.set(title=f"{name} · {len(data['profile_peaks_mm'])} peaks, {len(data['changes'])} split/merge decisions",
              xlabel="Relative cranial coordinate (mm)",ylabel="Weighted proposal evidence")
        a.legend()
    f.savefig(out/f"{sid}_profiles.png",dpi=145)
    plt.close(f)


def representative(out,sid,xyz,region,data,ref,offline,metrics):
    evidence=[]
    selected=data["arms"]["G2"]["alternatives"]
    matched={v["reference"]:v["prediction"] for v in metrics["matches"]["0.5"]}
    owner={}
    for i,r in enumerate(data["regions"]):
        info=r["offline"]
        if info["reliable_lumbar"]>=6 and info["dominant_fraction"]>=.85:
            owner[i]=int(max(info["owner_counts"],key=info["owner_counts"].get))
    decoded={
        i:int(a["final"]) for i,a in enumerate(selected) if i in owner and a["final"]>=0
    }
    for name in ("same_owner_disconnected_TP_SP","adjacent_owners_merged","same_owner_split"):
        for a,b in combinations(decoded,2):
            y,z=owner[a],owner[b]
            u,v=decoded[a],decoded[b]
            if name=="adjacent_owners_merged":
                if u!=v or abs(int(offline[ref==y][0])-int(offline[ref==z][0]))!=1:
                    continue
            elif name=="same_owner_split":
                if y!=z or u==v:
                    continue
            elif y!=z or u!=v or matched.get(y)!=u or {data["regions"][q]["part"] for q in (a,b)}!={0,2}:
                continue
            i,j=np.flatnonzero(region==a),np.flatnonzero(region==b)
            gap=float(cKDTree(xyz[i]).query(xyz[j])[0].min())
            if name=="same_owner_disconnected_TP_SP" and gap<=4:
                continue
            evidence.append(({"type":name,"proposal_ids":[a,b],"reference_owners":[y,z],"assigned_groups":[u,v],
                             "minimum_gap_mm":gap},i,j))
            break
    if data["arms"]["G3"]["changes"]:
        event=data["arms"]["G3"]["changes"][0]
        before=np.flatnonzero([a["initial"]==event["old"] for a in data["arms"]["G3"]["alternatives"]])
        i=np.flatnonzero(np.isin(region,event["regions"]))
        j=np.flatnonzero(np.isin(region,np.setdiff1d(before,event["regions"])))
        if len(i) and len(j):
            evidence.append(({"type":"G3_"+event["kind"],"proposal_ids":event["regions"],
                              "minimum_gap_mm":float(cKDTree(xyz[i]).query(xyz[j])[0].min())},i,j))
    if evidence:
        fig,panels=plt.subplots(1,len(evidence),figsize=(4.2*len(evidence),5),layout="constrained",squeeze=False)
        p=xyz-xyz.mean(0)
        for ax,(record,i,j) in zip(panels.ravel(),evidence):
            ax.scatter(p[:,1],-p[:,0],c="#c0c6ce",s=1.2)
            ax.scatter(p[i,1],-p[i,0],c="#2178ba",s=10)
            ax.scatter(p[j,1],-p[j,0],c="#e77932",s=10)
            ax.set_title(record["type"].replace("_"," "),fontsize=10)
            ax.set_aspect("equal")
            ax.set(xlabel="Lateral (mm)",ylabel="Cranial (mm)")
        fig.suptitle(sid+" · verified examples and observed correction decisions")
        fig.savefig(out/f"{sid}_association_examples.png",dpi=135)
        plt.close(fig)
    return [x for x,_,_ in evidence]


def render(source,v6,out):
    receipt=sealed(out/"prediction_seal.json")
    ev=sealed(out/"evaluation.json")
    check(out/"prediction_seal.json",ev["predictions_sha256"])
    proposals=sealed(out/"proposal_evaluation.json")
    _,rows=read_samples(source,v6,{"training","evaluation","calibration"},with_labels=True)
    check(v6/"instance_segmentation.html",json.loads((v6/"viewer_test.json").read_text())["html_sha256"])
    previous=(v6/"instance_segmentation.html").read_text()
    scene=json.loads(re.search(r'<script id="dataset" type="application/json">(.*?)</script>',previous,re.S)[1])
    examples={}
    for sid,s in scene.items():
        r=rows[sid]
        file=out/"actor"/f"{sid}.npz"
        check(file,receipt["sessions"][sid]["arrays_sha256"])
        details=out/"actor"/f"{sid}_regions.json"
        check(details,receipt["sessions"][sid]["regions_sha256"])
        data=sealed(details)
        s["v61"]=data
        primary=s["layers"]["A_fused"]
        display=np.frombuffer(b64decode(primary["xyz"]),dtype="<i2").reshape(-1,3)/10
        origin=np.median(r["xyz"]-display,axis=0)
        for a,b in zip(data["regions"],proposals[sid]["split"]["details"]):
            a["offline"]=b
            a["view_center"]=(np.array(a["center"])-origin).tolist()
        past=s["v6"]["predictions"]
        s["v6"]["predictions"]={k:past[k] for k in ("I0","I0-S")}
        s["v5"]["predictions"]={k:s["v5"]["predictions"][k] for k in ("E1-61","R2-61")}
        preds={}
        with np.load(v6/"predictions"/f"I0-S-{sid}.npz",allow_pickle=False) as old:
            preds["I0-S"]=old["instance"]
        with np.load(file,allow_pickle=False) as z:
            region=z["region"]
            primary["regionProposal"]=encode(region+1,"<u2")
            qual=proposals[sid]["split"]["details"]
            quality=np.r_[0,[2 if a["mixed"] else 1 if a["reliable_lumbar"]>=6 else 0 for a in qual]]
            primary["regionMixed"]=encode(quality[region+1],"u1")
            parts=np.where(z["E1"].max(1)>=.55,z["E1"].argmax(1),-1)
            for k,g in data["arms"].items():
                p,c=z[k],z[k+"_confidence"]
                initial=np.r_[-1,z[k+"_region_initial"]][region+1]
                pp=np.zeros(len(p),np.uint8)
                for item in g["changes"]:
                    pp[np.isin(region,item["regions"])]=1 if item["kind"]=="split" else 2
                pp[z[k+"_refined"]]=3
                for i,a in enumerate(g["alternatives"]):
                    if a["final"]>=0 and not np.any((region==i)&(p>=0)):
                        a.update(final=-1,reason="insufficient accepted point support for the instance")
                metrics=ev["arms"][k]["sessions"][sid]
                s["v6"]["predictions"][k]={
                    "instancePred":encode(p+1,"<u2"),"instanceConfidence":encode(np.rint(c*255),"u1"),
                    "initialInstance":encode(initial+1,"<u2"),"regionChanges":encode(pp,"u1"),
                    "instanceErrors":encode(error_colors(r["instance"],p,metrics),"u1"),
                    "unassigned":int((p<0).sum()),
                    "composition":[{"id":int(j)+1,"points":int((p==j).sum()),
                                    "semantics":np.bincount(parts[p==j]+1,minlength=6).tolist()} for j in np.unique(p[p>=0])]}
                preds[k]=p
            figures(out,sid,r["xyz"],r["instance"],preds,region,data["arms"],ev["geometry_selected"],ev["learned_selected"])
            examples[sid]=representative(out,sid,r["xyz"],region,data,r["instance"],r["owner_level"],ev["arms"]["G2"]["sessions"][sid])
    freeze(out/"association_examples.json",examples)
    html=VIEWER.read_text().replace("__DATA__",json.dumps(scene,separators=(",",":")).replace("</","<\\/"))
    (out/"region_association.html").write_text(html)
    print("viewer",file_sha256(out/"region_association.html"),len(scene),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("source","v6","out"):
        p.add_argument(k,type=Path)
    a=p.parse_args()
    render(a.source,a.v6,a.out)
