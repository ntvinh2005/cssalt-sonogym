"""Review the archived scan anatomy, fit and hypotheses on measured clouds."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from run_stage1_confirmation import file_sha256, read_json, validate_seal, write_json
from .stage1_landmark_review import CAMERAS, grayscale
from .stage1_landmark_v2_data import grouped_rows, public_cloud
from .stage1_landmark_v2_review import source_gallery
from .stage1_landmark_v3_inputs import frozen_inputs
from .stage1_landmark_v4_audit import EXPERIMENT, fixed_basis
from .stage1_landmark_v4_geometry import local_frame
from .stage1_multilane_clouds import read_cloud
from .stage1_multilane_review import encode
from .stage1_scaled_review import viewer_layer


def line_display(line, origin, basis, home):
    if line is None:
        return None
    tangent=np.array(line["tangent"])
    local=np.asarray(line["origin"])+np.array(line["bounds"])[:,None]*tangent
    right=np.array([1.,0.,0.])-tangent*tangent[0]/(tangent@tangent)
    right/=np.linalg.norm(right)
    uncertainty=line["uncertainty_mm"]*right
    convert=lambda pts:(pts@basis+origin-home).tolist()
    return {"center":convert(local),"uncertainty":[convert(local-uncertainty),convert(local+uncertainty)]}


def anatomy_figure(path,points,actor,values,truth,origin,basis):
    fig,(ax,side)=plt.subplots(1,2,figsize=(10,7),constrained_layout=True,sharex=True,sharey=True)
    ax.scatter(*points[:,:2].T,s=1,c="#bdc6ca",rasterized=True)
    colors=np.array(["#8265c9","#d27e5d","#75aa8c","#c6c8c9"])
    state=values["geometric_side"]
    side.scatter(*points[:,:2].T,s=1,c=colors[np.where(state<0,3,state)],rasterized=True)
    for panel in (ax,side):
        for i,p in enumerate(actor["sp"],1):
            u,t,_=p["point"]
            panel.scatter(u,t,s=33,c="#148053")
            panel.annotate(str(i),(u,t),xytext=(4,0),textcoords="offset points",fontsize=8)
        for row in truth:
            if row["annotation_reviewed"] and row["landmark"].endswith("_SP"):
                u,t,_=(np.array(row["reference_base_mm"])-origin)@basis.T
                panel.scatter(u,t,s=55,marker="+",c="black",linewidths=1.4)
        line=actor["midline"]
        if line is not None:
            t=np.asarray(line["bounds"])
            r=np.asarray(line["origin"])[0]+np.asarray(line["tangent"])[0]*t
            panel.plot(r,t,c="#20794a",lw=2)
            panel.fill_betweenx(t,r-line["uncertainty_mm"],r+line["uncertainty_mm"],color="#7abe80",alpha=.25)
        if len(values["anchor"]):
            panel.scatter(*points[values["anchor"],:2].T,c="#cd66ab",s=2,alpha=.58)
        panel.set_aspect("equal")
        panel.set_xlabel("Relative anatomical right (mm)")
        panel.grid(alpha=.18)
    ax.set(ylabel="Relative cranial direction (mm)",title="Anonymous SP and caudal cortex proposals")
    side.set_title("Geometric side and midline uncertainty")
    fig.suptitle(path.stem+" | Offline. Plus marks a reviewed SP cap; gray is unknown.")
    fig.savefig(path,dpi=150)
    plt.close(fig)


def transition_gallery(archives,out):
    fig,axes=plt.subplots(2,5,figsize=(13.5,7),constrained_layout=True)
    for ax,(session,public,ref,frame) in zip(axes.ravel(),archives):
        with np.load(public/"ultrasound.npz",allow_pickle=False) as raw:
            image=grayscale(raw["ultrasound"][frame])
        ax.imshow(image,cmap="gray",origin="upper",aspect="auto")
        r2=read_cloud(ref)
        for code,color in ((25,"#f472c6"),(26,"#ffc05a"),(27,"#67ead1")):
            hit=(r2["frame"]==frame)&(r2["level"]==code)
            ax.scatter(r2["pixel_col"][hit],r2["pixel_row"][hit],s=4,c=color)
        ax.set_title(f"{session} · frame {frame}",fontsize=9)
        ax.set_xticks([]);ax.set_yticks([])
    fig.suptitle("Offline inspection of archived B-mode | qualified rays: sacrum pink, S1 gold, L5 teal")
    fig.savefig(out/"sacral_echo_review.png",dpi=150)
    plt.close(fig)


def review(v1,v2,prior,out):
    audit,_=frozen_inputs(v1,v2)
    for name in ("observability","calibration","predictions","evaluation"):
        validate_seal(out/f"{name}.json")
    obs=read_json(out/"observability.json")
    pred=read_json(out/"predictions.json")
    evaluation=read_json(out/"evaluation.json")
    if evaluation["prediction_sha256"]!=file_sha256(out/"predictions.json"):
        raise ValueError("Review evaluation digest differs")
    cal=read_json(out/"calibration.json")
    basis=fixed_basis(read_json(EXPERIMENT/"orientation.json"))
    destination=out/"review"
    destination.mkdir(exist_ok=True)
    source_refs=grouped_rows(v1)
    scenes={}
    previews=[]
    historical_v1=read_json(v1/"held_out_predictions.json")["sessions"]
    historical_v2=read_json(v2/"predictions.json")["sessions"]
    for session,actor in pred["sessions"].items():
        cloud,home_xyz,home=public_cloud(v1,audit["sessions"][session],session)
        points,origin=local_frame(cloud["xyz_mm"],basis)
        ref_dir=prior/"matched/clouds"/session/"evaluator"
        with np.load(out/"actor"/f"{session}.npz",allow_pickle=False) as data:
            attributes={k:data[k] for k in data.files}
        probability=attributes["part"]
        part=probability.argmax(1)+1
        part[probability.max(1)<.65]=0
        name="Measured nested Model A cloud"
        measured=viewer_layer(cloud,name,[.31,.69,.90],home,cap=len(points))
        measured.update(part=encode(part,"u1"),sidePred=encode(attributes["geometric_side"]+1,"u1"),
                        partConfidence=encode(np.rint(probability.max(1)*255),"u1"),
                        uncertainty=encode((part>0)&(attributes["geometric_side"]>=0),"u1"),
                        confidence=encode(np.rint(np.clip(cloud["score"],0,1)*255),"u1"))
        instances=np.zeros(len(points),int)
        if len(actor["sp"])>=2:
            centers=np.array([x["point"][1] for x in actor["sp"]])
            supported=(points[:,1]>=centers[0])&(points[:,1]<=centers[-1])
            instances[supported]=(abs(points[supported,1,None]-centers[None]).argmin(1)+1)
        measured["instance"]=encode(instances,"u1")
        layers={"A_fused":measured}
        for key,color in (("CT",[.57,.59,.65]),("R2",[.65,.76,.62])):
            file="ct_reference_surface" if key=="CT" else "R2_fused"
            layers[key]=viewer_layer(read_cloud(ref_dir/f"{file}.npz"),key+" offline reference",color,home)
            layers[key].update(offline=True,alpha=.64)
        if len(attributes["anchor"]):
            indices=attributes["anchor"]
            layers["caudal_patch"]=viewer_layer({"xyz_mm":cloud["xyz_mm"][indices]},
                               "Exploratory caudal cortex samples",[.86,.41,.69],home)
        positive=defaultdict(list)
        def public_vertex(ix,label):
            frame=int(cloud["frame"][ix])
            positive[frame].append((label,ix))
            return {"xyz":home_xyz[ix].tolist(),"frame":frame,"title":label}
        peaks=[public_vertex(row["index"],f"Anonymous SP proposal {i+1}") for i,row in enumerate(actor["sp"])]
        anchor=None if actor["sacrum"] is None else public_vertex(actor["sacrum"]["representative"],"Caudal cortex hypothesis")
        landmarks=[]
        refs={}
        for row in source_refs[session]:
            name=row["landmark"]
            group=name.split("_")[1]
            if row["annotation_reviewed"]:
                refs[name]=row["reference_home_mm"]
                landmarks.append({"id":name,"group":group,"reference_only":True,
                    "reference_home_mm":row["reference_home_mm"],"reference_base_mm":row["reference_base_mm"],
                    "reference_radius_mm":row["annotation"]["region_radius_mm"]})
            calls={"V4-S":actor["calls"].get(name)}
            if session in historical_v1:
                calls["B1"]=historical_v1[session]["B1"].get(name)
                calls["V2-C"]=historical_v2[session]["arms"]["V2-C"]["calls"].get(name)
            for method,call in calls.items():
                value=call or {"accepted":False,"reason":"deferred identity"}
                if value["accepted"]:
                    i=value.get("cloud_index",value.get("top_index"))
                    public_vertex(i,f"{method} {name}, accepted")
                elif method=="V4-S" and "top_index" in value:
                    public_vertex(value["top_index"],f"{method} {name}, rejected")
                reason=", ".join(value.get("gate_failures",[])) or value.get("reason") or value.get("failure_reason") or "frozen decision"
                if value["accepted"] and "xyz_home_mm" not in value:
                    value={**value,"xyz_home_mm":(np.array(value["xyz_base_mm"])-home).tolist()}
                landmarks.append({**value,"id":name,"group":group,"predictor":method,"reason":reason,
                                  **({"error_reference":refs[name]} if name in refs else {})})
        base=np.mean(home_xyz,axis=0)
        axes=[{"start":base.tolist(),"end":(base+22*axis).tolist(),"title":title}
              for axis,title in zip(basis,("Right","Cranial","Posterior"))]
        offset={r["landmark"]:r["reference_home_mm"] for r in source_refs[session]
                if r["annotation_reviewed"] and r["landmark"].endswith("_SP")}
        ct_line=[offset[k] for k in ("L5_SP","L4_SP")] if set(offset)=={"L4_SP","L5_SP"} else None
        entry=audit["sessions"][session]
        public=Path(entry["inference_public"])
        checked=read_json(v1/"actor"/session/"actor.json")
        if file_sha256(public/"ultrasound.npz")!=checked["public_ultrasound_sha256"]:
            raise ValueError("Raw frames changed")
        gallery=source_gallery(destination/session,public,cloud,positive)
        inspections=obs["sessions"][session]["evaluator_inspection_frames"]
        if inspections:
            previews.append((session,public,ref_dir/"R2_raw.npz",inspections[0]))
        source_points=zip(*(cloud[k].astype(int).tolist() for k in ("frame","lane","pixel_row","pixel_col")),
            np.array(["unknown","TP","SAP","SP"])[part].tolist(),
            ["unknown"]*len(points),np.array(["unknown","L","R","near midline"])[attributes["geometric_side"]+1].tolist(),
            instances.tolist())
        scored=evaluation["sessions"][session]
        counted=actor["counting"]
        states=("Absolute level hypothesis accepted" if counted["absolute_accepted"] else "Absolute L4/L5 unresolved",
                f"{len(peaks)} anonymous SP proposals",
                *counted["reasons"],
                *[f"Vertex {row['vertex']}: {row['if_consecutive']} if consecutive or {row['if_first_missing']} if first instance missing"
                  for row in counted["tentative"]])
        scenes[session]={"session_label":f"{session} · {entry['source_role']}",
                         "cameras":{k:b.tolist() for k,b in CAMERAS.items()},"layers":layers,
                         "landmarks":landmarks,"gallery":gallery,"pointSources":list(source_points),
                         "v4":{"sp":peaks,"midline":line_display(actor["midline"],origin,basis,home),"sacrum":anchor,
                              "axes":axes,"counting_status":states[0],
                              "offline":{"midline":ct_line,"details":[
                                  f"Offline sacral echo frames: {obs['sessions'][session]['surface']['sacrum']['echo']['frames']}",
                                  f"Offline sacral proposal precision: {scored['sacrum_hypothesis']['precision']}",
                                  f"Offline reviewed SP localization support: {scored['instance_oracles']['strict_SP_regions_containing_actor_proposal']}"]}}}
        scenes[session]["v4"]["detail_notes"]=list(states[1:])
        if entry["source_role"]=="evaluation":
            anatomy_figure(destination/f"{session}_midline.png",points,actor,attributes,source_refs[session],origin,basis)
    transition_gallery(previews,destination)
    template=Path(__file__).with_name("stage1_multilane_viewer.html").read_text()
    (destination/"reconstruction.html").write_text(template.replace("Phase 1 ultrasound surfaces","Model B V4 geometry and observability")
                                                 .replace("__DATA__",json.dumps(scenes,separators=(",",":"))))
    write_json(destination/"receipt.json",{"sessions":{s:{"points":len(d["pointSources"]),"sources":len(d["gallery"])}
                                                       for s,d in scenes.items()},"observed_echo_frame_panels":len(previews),
               "actor_prediction_sha256":file_sha256(out/"predictions.json")})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("v1","v2","prior","out"):
        p.add_argument(key,type=Path)
    args=p.parse_args()
    review(args.v1,args.v2,args.prior,args.out)
