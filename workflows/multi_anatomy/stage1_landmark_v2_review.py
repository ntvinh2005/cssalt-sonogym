"""Render Model B V2 review from sealed predictions and recorded ultrasound."""

import argparse
from collections import defaultdict
from html import escape
import json
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np

from run_stage1_confirmation import file_sha256, read_json, read_jsonl, validate_seal, write_json
from .stage1_landmark_review import CAMERAS, grayscale
from .stage1_landmark_v2_data import LEVELS, PARTS, SIDES, grouped_rows, identity, public_cloud
from .stage1_multilane_clouds import read_cloud
from .stage1_multilane_review import encode
from .stage1_scaled_review import viewer_layer

COLORS = {"TP":"#58aeff","SAP":"#ffad77","SP":"#5fde8e"}


def exposed_classes(factors):
    part = factors["part"].argmax(1) + 1
    part[factors["part"].max(1) < .5] = 0
    level = factors["level"].argmax(1) + 1
    level[abs(factors["level"][:,0]-factors["level"][:,1]) < .10] = 0
    side = factors["side"].argmax(1) + 1
    side[factors["side"].max(1) < .5] = 0
    groups = factors["groups"][factors["point_region"]] + 1
    return {"part":part, "levelPred":level, "sidePred":side, "instance":groups,
            "partConfidence":np.rint(factors["part"].max(1)*255),
            "uncertainty":(part>0)&(level>0)&(side>0)}


def source_gallery(directory, public, cloud, frames):
    directory.mkdir(exist_ok=True)
    if not frames:
        return {}
    metadata=read_jsonl(public/"frames.jsonl")
    with np.load(public/"ultrasound.npz",allow_pickle=False) as payload:
        ultrasound=payload["ultrasound"]
    entries={}
    for frame, selected in sorted(frames.items()):
        meta=metadata[frame]
        if meta["frame_sequence"] != frame:
            raise ValueError("Overlay does not refer to recorded B-mode frame")
        img=cv2.cvtColor(grayscale(ultrasound[frame]),cv2.COLOR_GRAY2BGR)
        img=cv2.resize(img,None,fx=3,fy=3,interpolation=cv2.INTER_NEAREST)
        for i in np.flatnonzero(cloud["frame"]==frame):
            cv2.circle(img,(int(cloud["pixel_col"][i])*3,int(cloud["pixel_row"][i])*3),2,(219,183,80),-1)
        pins=[]
        for label,i in selected:
            pixel=(int(cloud["pixel_col"][i]),int(cloud["pixel_row"][i]))
            cv2.circle(img,(pixel[0]*3,pixel[1]*3),8,(101,225,250),2)
            pins.append(f"<li>{escape(label)} at row {pixel[1]}, column {pixel[0]}</li>")
        page=directory/f"frame_{frame:04d}.html"
        cv2.imwrite(str(page.with_suffix(".png")),img)
        keys=("frame_sequence","lane_id","simulation_time_s","snapshot_identity",
              "actor_base_to_ee_position_m","actor_base_to_ee_rotation_columns",
              "calibrated_image_origin_robot_base_mm","calibrated_contact_robot_base_mm")
        pose={k:meta.get(k) for k in keys}
        page.write_text(f"""<!doctype html><html lang="en"><meta charset="utf-8"><title>Recorded frame {frame}</title>
<style>body{{background:#131d27;color:#e8edf2;font:16px system-ui;margin:2rem}}a{{color:#71bffa}}</style>
<h1>Recorded frame {frame}</h1><p>Blue points mark contributing fused vertices. Yellow rings mark selected candidates.</p>
<img src="{page.with_suffix(".png").name}" alt="Recorded B-mode frame with measured point markers">
<ul>{''.join(pins)}</ul><pre>{escape(json.dumps(pose,indent=2))}</pre>
<a href="../reconstruction.html">Return to the 3D review</a></html>""")
        entries[str(frame)] = f"{directory.name}/{page.name}"
    return entries


def comparison_strip(path, xyz, calls, adjudicated):
    camera = CAMERAS["posterior"][:2]
    cloud = xyz@camera.T
    fig, axs = plt.subplots(1,2,figsize=(10,6),sharex=True,sharey=True,facecolor="#10171e")
    for ax,(arm,rows) in zip(axs, calls.items()):
        ax.set_facecolor("#10171e")
        ax.scatter(*cloud.T,s=2,c="#7895a2",alpha=.45,rasterized=True)
        for name, call in rows.items():
            if not call["accepted"]:
                continue
            group = PARTS[identity(name)[0]]
            pred=np.asarray(call["xyz_home_mm"])@camera.T
            ax.scatter(*pred,s=95,marker="o",facecolors="none",edgecolors=COLORS[group],linewidths=1.8)
            ax.annotate(name,pred,xytext=(4,5),textcoords="offset points",color=COLORS[group],fontsize=8)
            if name in adjudicated:
                target=np.asarray(adjudicated[name])@camera.T
                ax.plot(*np.stack((pred,target)).T,c="white",linewidth=.8,alpha=.7,linestyle="--")
                ax.scatter(*target,s=30,c="white",marker="+")
        ax.set(xlabel="Robot-base projection (mm)",aspect="equal")
        ax.set_title(arm,color="#edf2f4",weight="bold")
        ax.tick_params(colors="#9cb2c5",labelsize=8)
        ax.xaxis.label.set_color("#9cb2c5")
        ax.grid(alpha=.2)
    fig.suptitle(f"{path.stem.replace('_comparison','')}   |   Offline review, '+' denotes the provisional CT reference",
                 color="#edf2f4",fontsize=11)
    fig.savefig(path,dpi=160,bbox_inches="tight",facecolor=fig.get_facecolor())
    plt.close(fig)


def review(source, prior, out):
    for name in ("input_audit","predictions","evaluation"):
        validate_seal(out/f"{name}.json")
    audit=read_json(out/"input_audit.json")
    predicted=read_json(out/"predictions.json")
    baseline=read_json(source/"held_out_predictions.json")["sessions"]
    destination=out/"review"
    destination.mkdir(exist_ok=True)
    data={}
    for session,record in predicted["sessions"].items():
        entry=audit["sessions"][session]
        cloud,xyz,home=public_cloud(source,entry,session)
        science=record["arms"]["V2-C"]
        prediction_path=out/"predictions"/f"{session}_V2-C.npz"
        if file_sha256(prediction_path)!=science["prediction_sha256"]:
            raise ValueError("Point probabilities do not match the frozen prediction")
        with np.load(prediction_path,allow_pickle=False) as archive:
            probabilities={k:archive[k] for k in archive.files}
        transformed=exposed_classes(probabilities)
        measured=viewer_layer(cloud,"Nested Model A fused surface",[.31,.69,.90],home,cap=len(xyz))
        measured.update({key:encode(value,"u1") for key,value in transformed.items()})
        measured["confidence"]=encode(np.rint(np.clip(cloud["score"],0,1)*255),"u1")
        directory=prior/"matched/clouds"/session/"evaluator"
        layers={"A_fused":measured}
        for key,color in (("CT",[.56,.59,.65]),("R2",[.45,.79,.55])):
            filename="ct_reference_surface" if key=="CT" else "R2_fused"
            layers[key]=viewer_layer(read_cloud(directory/f"{filename}.npz"),f"{key} offline reference",color,home)
            layers[key].update(offline=True,alpha=.55)
        frames=defaultdict(list)
        nodes=[]
        def annotate_source(i,label):
            frame=int(cloud["frame"][i])
            frames[frame].append((label,i))
            return frame
        for j,i in enumerate(probabilities["nodes"]):
            part=list(("Unknown",)+PARTS)[int(transformed["part"][i])]
            level=list(("Unknown",)+LEVELS)[int(transformed["levelPred"][i])]
            group=int(probabilities["groups"][j])+1
            nodes.append({"xyz":xyz[i].tolist(),"description":f"{part}, level {level}, group {group or 'unassigned'}",
                          "frame":annotate_source(i,f"Graph region {j+1}")})
        edges=[]
        for i in range(len(nodes)):
            for j in range(i+1,len(nodes)):
                same,a,b=probabilities["edges"][i,j]
                if same>=.55:
                    edges.append([i,j,"same"])
                elif max(a,b)>=.65:
                    edges.append([i,j,"ordered"])
        audit_rows=grouped_rows(source)[session]
        references={row["landmark"]:row for row in audit_rows if row["annotation_reviewed"]}
        calls={"B1":baseline[session]["B1"],"V2-C":science["calls"]}
        landmarks=[]
        for row in audit_rows:
            name=row["landmark"]
            group=PARTS[identity(name)[0]]
            if name in references:
                landmarks.append({"group":group,"id":name,"reference_only":True,
                                  "reference_home_mm":row["reference_home_mm"],"reference_base_mm":row["reference_base_mm"],
                                  "reference_radius_mm":row["annotation"]["region_radius_mm"]})
            for arm,current in calls.items():
                value=current.get(name,{"accepted":False,"reason":"identity lacks matched localization calibration"})
                reason=value.get("failure_reason") or value.get("reason") or "confidence or NONE"
                landmark={**value,"id":name,"group":group,"predictor":arm,"reason":reason}
                if landmark["accepted"] and name in references:
                    landmark["error_reference"]=row["reference_home_mm"]
                landmarks.append(landmark)
                index=value.get("cloud_index",value.get("top_index"))
                if index is not None:
                    annotate_source(index,arm+" "+name+(" accepted" if value["accepted"] else " rejected"))
        public=Path(entry["inference_public"])
        hash_expected=read_json(source/"actor"/session/"actor.json")["public_ultrasound_sha256"]
        if file_sha256(public/"ultrasound.npz")!=hash_expected:
            raise ValueError("Recorded B-mode checksum changed")
        gallery=source_gallery(destination/session,public,cloud,frames)
        vocab=(("Unknown",)+PARTS,("Unknown",)+LEVELS,("Unknown","Left","Right","Midline"))
        cols=zip(*(cloud[k].astype(int).tolist() for k in ("frame","lane","pixel_row","pixel_col")),
                 *(np.asarray(v,dtype=object)[transformed[k].astype(int)].tolist()
                   for v,k in zip(vocab,("part","levelPred","sidePred"))),
                 transformed["instance"].astype(int).tolist())
        data[session]={"cameras":{key:v.tolist() for key,v in CAMERAS.items()},"layers":layers,
                       "graph":{"nodes":nodes,"edges":edges},"landmarks":landmarks,"pointSources":list(cols),
                       "gallery":gallery}
        comparison_strip(destination/f"{session}_comparison.png",xyz,calls,
                         {name:r["reference_home_mm"] for name,r in references.items()})
    template = Path(__file__).with_name("stage1_multilane_viewer.html").read_text()
    template = template.replace("Phase 1 ultrasound surfaces","Phase 1 anatomical landmark review")
    (destination/"reconstruction.html").write_text(template.replace("__DATA__",json.dumps(data,separators=(",",":"))))
    write_json(destination/"viewer_receipt.json",{"sessions":{s:{"points":v["layers"]["A_fused"]["count"],
               "recorded_frames_in_gallery":len(v["gallery"]),"predicted_regions":len(v["graph"]["nodes"])}
               for s,v in data.items()},"source_prediction_sha256":file_sha256(out/"predictions.json")})


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("source","prior","out"):
        parser.add_argument(name,type=Path)
    args=parser.parse_args()
    review(args.source,args.prior,args.out)
