"""Reuse the measured V7 atlas for observed order, transition evidence and comparisons."""

import argparse
from copy import deepcopy
import json
from pathlib import Path
import re

import matplotlib.pyplot as plt
import numpy as np

from run_stage1_confirmation import file_sha256, read_json
from .stage1_landmark_v6_data import check, read_samples, sealed
from .stage1_landmark_v61_study import raw_sources
from .stage1_landmark_v7_study import PROTOCOL as V7, reference
from .stage1_landmark_v7_review import (
    LEVEL, SEMANTIC, actor_scene, atlas_payload, export_maps, mode, raw_views,
)
from .stage1_landmark_v71_study import inputs, verify
from .stage1_multilane_review import encode

DETAILS={"s1365","s1336","s1082","s1082_recovery"}


def actor_evidence(d,a,base,arr,comparison):
    old_regions=base["region_id"]
    score=d["arms"]["B0"]
    anchors={}
    for k,q in d["anchor_comparisons"].items():
        if "anchor_xyz" in q:
            p=np.asarray(q["anchor_xyz"])*[-1,1,1]
            anchors[k]={"position":p.tolist(),"valid":q["valid"],"reason":q["reason"]}
    wide=np.array([q["upper"][0]-q["lower"][0]>26 for q in score["regions"]])
    wide_points=(old_regions>=0)&wide[np.maximum(old_regions,0)] if len(wide) else np.zeros(len(old_regions),bool)
    recovered=wide_points&(base["level"]==0)&(arr["width_only_level"]>0)
    marker=np.zeros(len(old_regions),np.uint8)
    marker[a.get("excluded",[])]=2
    marker[a["vertices"]]=1
    return {"anchors":anchors,"support":encode(marker,"u1"),
            "baseline_regions":encode(old_regions+1,"<u2"),"baseline_level":encode(base["level"],"u1"),
            "relative":encode(arr["relative"],"<u2"),"numbered_after_width_repair":encode(recovered,"u1"),
            "comparison":comparison,"comparison_level":encode(arr["calibration_comparator_level"],"u1")}


def panels(out,sid,coord,scene,arr,old,prob,error,method="V7.1",baseline="V7",suffix="before_after"):
    v=scene["v7"]
    full=sid in DETAILS
    views=("posterior","lateral","oblique") if full else ("posterior",)
    fig,axes=plt.subplots(len(views),5,figsize=(15,4.6*len(views)),squeeze=False,
                          layout="constrained",facecolor="white")
    top=("Frozen R2 semantic surfaces",f"{baseline} absolute map",f"{method} relative positions",f"{method} absolute map","Offline identity errors")
    prediction=[SEMANTIC[prob.argmax(1)+1],mode(LEVEL,old["part"],old["level"])]
    pal=plt.get_cmap("tab20")
    rel=pal((arr["relative"]%20)/20)[:,:3]
    rel[arr["relative"]==0]=[.72,.74,.76]
    rel[arr["part"]==3]=SEMANTIC[4]
    palette=np.array([[.76,.77,.79],[.2,.66,.4],[.93,.27,.22],[.91,.65,.16]])
    prediction.extend((rel,mode(LEVEL,arr["part"],arr["level"]),palette[error]))
    for row,(view,axs) in enumerate(zip(views,axes)):
        projection=np.asarray(scene["cameras"][view])[:2]
        xy=coord@projection.T
        for col,ax in enumerate(axs):
            ax.scatter(*xy.T,c=prediction[col],s=1.5,linewidth=0,alpha=.93,rasterized=True)
            ax.set_aspect("equal");ax.set_xticks([]);ax.set_yticks([])
            for spine in ax.spines.values():spine.set_color("#d2d8df")
            if row==0: ax.set_title(top[col],fontsize=10)
            if col==0: ax.set_ylabel(view.capitalize())
        colors={"historic":"#dc4c36","R2":"#713bb1","E1":"#276a9d","consensus":"#2a805a"}
        for name,q in v["recovery"]["anchors"].items():
            z=np.asarray(q["position"])@projection.T
            axs[2].scatter(*z,facecolor="none",edgecolor=colors[name],s=45,lw=1.4)
            axs[2].annotate(name,z,xytext=(4,3),textcoords="offset points",fontsize=7,color=colors[name])
        labeled=[]
        for q in sorted(v["regions"],key=lambda q:-q["count"]):
            if q["level"]<=0 or q["side"]<0:
                continue
            pos=np.asarray(q["anchor_view_mm"])@projection.T
            if any(np.linalg.norm(pos-z)<14 for z in labeled):
                continue
            axs[3].annotate(q["identity"].replace("_"," "),pos,xytext=(4,3),textcoords="offset points",fontsize=7,
                            bbox={"fc":"white","ec":"none","alpha":.88,"pad":1.})
            labeled.append(pos)
    fig.suptitle(f"{sid} · measured ultrasound surfaces · {v['recovery']['arm']}",fontsize=14)
    fig.savefig(out/f"{sid}_{suffix}.png",dpi=160)
    plt.close(fig)


def profile_figure(out,sid,data,reference_note,previous_positions=(),method="V7.2",baseline="V7.1 B4"):
    fig,(ax,seq)=plt.subplots(2,1,figsize=(11,5.6),layout="constrained",sharex=True)
    for k in ("R2","E1"):
        a=data["anchor_comparisons"][k]
        if a.get("profiles"):
            z=np.asarray(a["profiles"])
            ax.plot(z[:,0],z[:,1]/max(z[:,1].max(),1),label=f"{k} measured support")
            ax.plot(z[:,0],z[:,2]/max(z[:,2].max(),1),linestyle=":",label=f"{k} lateral span")
        if a.get("support_interval_mm"):
            ax.axvspan(*a["support_interval_mm"],alpha=.09)
        if "s" in a:
            ax.axvline(a["s"],alpha=.7)
    for name,k in (("V7 edge","edge"),("Reference observed edge","reference_edge")):
        z=reference_note["historic"].get(k)
        if z is not None:
            ax.axvline(z,color="black",linestyle="--" if k=="edge" else "-.",label=name)
    ax.legend(fontsize=8,ncols=3);ax.set_ylabel("Normalized observed support")
    d=data["arms"][data["display_arm"]]
    for i,(k,t) in enumerate(d["sequences"].items()):
        for q in t["observations"]:
            seq.scatter(q["position_mm"],i,c="#126797" if q["relative"] else "#8c9298",s=14)
    seq.set_yticks(list(range(len(d["sequences"]))),list(d["sequences"]))
    for i,x in enumerate(d["relative_positions_mm"]):
        seq.axvline(x,color="#2b7855",alpha=.55)
        seq.text(x,1.02,f"V{i+1}",transform=seq.get_xaxis_transform(),fontsize=7,ha="center")
    if previous_positions:
        for i,x in enumerate(previous_positions):
            seq.axvline(x,color="#b95534",alpha=.6,linestyle="--",label=f"{baseline} positions" if i==0 else None)
        for i,x in enumerate(d["sequence_trace"]["initial_positions_mm"]):
            seq.scatter(x,-.55,marker="D",color="#183b68",s=18,label=f"{method} primary positions" if i==0 else None)
        seq.plot([],[],color="#2b7855",label=f"{method} final positions")
        seq.legend(fontsize=8,ncols=3,loc="lower left",bbox_to_anchor=(0,1.16))
    seq.set_xlabel("Longitudinal measured coordinate (mm; cranial increases to the right)")
    fig.suptitle(f"{sid} · edge evidence and complementary anatomical observations",fontsize=12)
    fig.savefig(out/f"{sid}_anchor_sequences.png",dpi=160)
    plt.close(fig)


def render(source,v6,old,out):
    cfg=read_json(V7)
    cal=verify(old,out); seal=sealed(out/"predictions.json"); eval=sealed(out/"evaluation.json")
    check(out/"predictions.json",eval["predictions_sha256"])
    check(out/"calibration.json",eval["calibration_sha256"])
    old_seal=sealed(old/"predictions.json")
    _,samples=read_samples(source,v6,{"training","calibration","evaluation"},True)
    original=old/"anatomical_spine_map.html"
    check(original,read_json(old/"viewer_test.json")["html_sha256"][original.name])
    scenes=json.loads(re.search(r'<script id="dataset" type="application/json">(.*?)</script>',original.read_text(),re.S)[1])
    assert set(scenes)==set(samples)
    template=Path(__file__).with_name("stage1_multilane_viewer.html").read_text()
    js=Path(__file__).with_name("stage1_landmark_v7_viewer.js").read_text()
    gate="Calibration gate passed" if cal["calibration_gate_passed"] else "Calibration gate failed"
    template=template.replace("/* V7_VIEWER_EXTENSION */",js).replace("Phase 1 ultrasound surfaces","V7.1 measured spine anatomical map")
    template=template.replace("<body>",'<body class="anatomicalMap">').replace(
        "drag to rotate · scroll to zoom","drag to rotate · Shift-drag to pan · scroll to zoom")
    arm=cal["b4"]
    template=template.replace("</header>",f'<p>{gate}. Displayed map {arm} · relative positions and conditional numbering.</p></header>')
    template=template.replace("Counting sequences and sacral edge","Counting sequences and comparison anchors")
    actor={}
    for sid,r in samples.items():
        art=out/"actor"/f"{sid}.npz"
        note=art.with_suffix(".json")
        h=seal["sessions"][sid]
        check(art,h["npz"]);check(note,h["json"])
        d=sealed(note); current=d["arms"][arm];d["display_arm"]=arm
        raw=raw_sources(source,sid,r)
        with np.load(art,allow_pickle=False) as z:
            np.testing.assert_array_equal(r["xyz"],z["xyz_mm"])
            np.testing.assert_array_equal(z["vertex_index"],np.arange(len(r["xyz"])))
            arr={k.split("__")[1]:z[k] for k in z.files if k.startswith(arm+"__")}
            base={k.split("__")[1]:z[k] for k in z.files if k.startswith("B0__")}
            arr["calibration_comparator_level"]=z[cal["selected"]+"__level"]
            arr["width_only_level"]=z["B1-whole__level"]
        observed=np.asarray(raw["map"])
        good=np.flatnonzero(observed>=0)
        id_by_source=arr["region_id"][observed[good]]
        for i,q in enumerate(current["regions"]):
            ids=good[id_by_source==i]
            q["frames"]=np.unique(raw["frame"][ids]).tolist()
            q["lanes"]=np.unique(raw["lane"][ids]).tolist()
        assert d["cloud_sha256"]==scenes[sid]["v5"]["cloud_sha256"]==r["row"]["cloud_sha256"]
        p=inputs(old,old_seal,sid,r)["R2-61"]
        coords=r["xyz"]-np.array(d["origin_mm"])
        display={**cal,"selected":arm}
        current["compared_level_arrays"]={"calibration_comparator_level":cal["selected"],"width_only_level":"B1-whole"}
        known=export_maps(out,sid,r,arr,current,seal,display)
        item=eval["sessions"][sid][arm]["region_identity"]["by_region"]
        ref_by={a["region"]:a["reference"] for a in item}
        payload=atlas_payload(current,arr,known,cfg,raw,ref_by)
        payload["recovery"]={**actor_evidence(d,current["anchor"],base,arr,cal["selected"]),"arm":arm,
            "relative_centers":current["relative_positions_mm"],"numberings":current["numbering_hypotheses"],
            "transition_reason":current["transition_reason"],"alignments":current["alignment_alternatives"]}
        l,part,s,_,sac,joint=reference(r)
        index=np.where(joint,l*31+(part+1)*5+s+1,0)
        correct=np.where(sac,arr["part"]==3,(l==arr["level"])&(part==arr["part"])&(s==arr["side"]))
        error=np.where(~joint,0,np.where(correct,1,np.where(known,2,3)))
        payload["offline"]={"identity":encode(index,"<u2"),"error":encode(error,"u1")}
        scene=scenes[sid]
        scene["v7"]=payload
        actor[sid]=actor_scene(scene)
        panels(out,sid,coords,scene,arr,base,p,error)
        if sid in DETAILS:
            profile_figure(out,sid,d,eval["sessions"][sid]["edges"])
        print("exported",sid,len(coords),flush=True)
    for name,s in (("anatomical_spine_map",scenes),("anatomical_spine_map_actor",actor)):
        content=template.replace("__DATA__",json.dumps(s,separators=(",",":")).replace("</","<\\/"))
        if name.endswith("_actor"):
            content=content.replace('<option value="evaluator">Offline evaluator</option>',"")
        f=out/f"{name}.html"
        f.write_text(content)
        print(name,file_sha256(f),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ("source","v6","old","out"):
        parser.add_argument(key,type=Path)
    a=parser.parse_args()
    render(a.source,a.v6,a.old,a.out)
