"""Create fixed-scale scientific figures and an offline interactive cloud viewer."""

import argparse
import base64
import json
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial import cKDTree

from run_stage1_confirmation import read_json, read_jsonl, write_json
from .stage1_multilane_clouds import read_cloud

LEVELS = {"S1":26,"L5":27,"L4":28}
PALETTE = {
    "R0_fused": ([.95,.55,.24], "Central lane, fused"),
    "R3_raw": ([.70,.51,.94], "Ultrasound only, raw"),
    "R3_fused": ([.35,.76,1.], "Ultrasound only, fused"),
    "R1_fused": ([.98,.77,.43], "Oracle first-visible, fused"),
    "R2_fused": ([.32,.84,.62], "Oracle echo-supported, fused"),
    "ct_reference_surface": ([.64,.66,.70], "Offline CT reference"),
    "trajectory": ([.95,.38,.57], "Executed contacts"),
}


def cameras(rotation):
    lateral, depth, cranial = rotation.T
    oblique = (lateral+depth)/np.sqrt(2)
    return {"posterior":np.stack([lateral,cranial,-depth]),
            "lateral":np.stack([-depth,cranial,-lateral]),
            "oblique":np.stack([(lateral-depth)/np.sqrt(2),cranial,-oblique])}


def encode(array, dtype):
    return base64.b64encode(np.asarray(array,dtype=dtype).tobytes()).decode("ascii")


def geometry_review(path, metrics, scans, ref, ultrasound):
    rotation = np.asarray(metrics["native_to_base_rotation"])
    translation = np.asarray(metrics["native_to_base_translation_mm"])
    xyz = ref["xyz_mm"]
    labels = ref["level"]
    in_plane = np.zeros(len(xyz),bool)
    in_fov = in_plane.copy()
    for item in scans:
        if "lane_id" not in item:
            continue
        r = np.asarray(item["actor_base_to_ee_rotation_columns"])
        offset = xyz - np.asarray(item["calibrated_image_origin_robot_base_mm"])
        ids = np.flatnonzero(np.abs(offset @ r[:,1]) <= .75)
        in_plane[ids] = True
        coords = offset[ids] @ r[:,[0,2]]
        within = ((coords >= [-37.5,0]) & (coords <= [37,99.5])).all(axis=1)
        in_fov[ids[within]] = True
    nearest_sample = cKDTree(ultrasound["xyz_mm"]).query(ultrasound["xyz_mm"],k=2)[0][:,1] if len(ultrasound["xyz_mm"])>1 else []
    result = {}
    for level,number in LEVELS.items():
        ids = labels==number
        result[level] = {
            "ct_reference_voxel_representatives":int(ids.sum()),
            "within_0_75_mm_of_an_acquired_plane":int((ids&in_plane).sum()),
            "within_an_acquired_plane_but_outside_image_fov":int((ids&in_plane&~in_fov).sum()),
            "within_an_acquired_plane_and_image_fov":int((ids&in_fov).sum()),
        }
    blocked = read_jsonl(path/"raster_commands.jsonl")
    home = (np.asarray(metrics["home_robot_base_mm"])-translation) @ rotation
    contacts = (np.array([row["calibrated_contact_robot_base_mm"] for row in scans if "lane_id" in row])-translation) @ rotation
    planned = np.array([[row["lateral_mm"],row["longitudinal_mm"]] for row in blocked])
    abbr = np.array([row["valid"] for row in blocked])
    fig, ax=plt.subplots(figsize=(6.5,6))
    ax.scatter(*planned[~abbr].T,s=5,color="#bbb",label="Unacquired planned samples")
    ax.scatter(*(contacts[:,[0,2]]-home[[0,2]]).T,s=7,color="#1b779e",label="Executed contacts with B-mode")
    ax.set(xlim=(-50,50),ylim=(-100,100),xlabel="Lateral from actual Home (mm)",
           ylabel="Longitudinal from actual Home (mm)",title=metrics["patient"])
    ax.set_aspect("equal")
    ax.legend(loc="lower center",fontsize=7)
    fig.tight_layout()
    return result, float(np.median(nearest_sample)) if len(nearest_sample) else None, fig


def visuals(campaign, selected):
    viewer = {}
    result = campaign/"review"
    result.mkdir(exist_ok=True)
    supplemental = {}
    for patient in selected:
        base=campaign/"clouds"/patient
        if not (base/"evaluator/metrics.json").is_file():
            continue
        metrics=read_json(base/"evaluator/metrics.json")
        capture=campaign/"acquisitions"/f"{patient}_raster"
        home=np.asarray(metrics["home_robot_base_mm"])
        camera=cameras(np.asarray(metrics["native_to_base_rotation"]))
        layers={}
        rendered={}
        scans=read_jsonl(capture/"public/frames.jsonl")
        for key, (color,name) in PALETTE.items():
            folder = base / ("actor" if key.startswith(("R0","R3")) else "evaluator")
            if key=="trajectory":
                data={"xyz_mm":np.array([r["calibrated_contact_robot_base_mm"] for r in scans]),
                      "lane":np.array([r.get("lane_id",0) for r in scans])}
            else:
                data=read_cloud(folder/f"{key}.npz")
            encoded=np.rint((data["xyz_mm"]-home)*10)
            if len(encoded) and np.abs(encoded).max()>32767:
                raise ValueError("viewer coordinate exceeds encoding range")
            layer={"xyz":encode(encoded,"<i2"),"count":len(encoded),"name":name,"color":color,
                   "alpha":.32 if key=="ct_reference_surface" else .92,"size":3 if key=="trajectory" else 2.2}
            if "lane" in data:
                layer["lane"]=encode(data["lane"],"u1")
            if "level" in data:
                layer["level"]=encode(data["level"],"u1")
            if key.endswith("_fused"):
                error=base/"evaluator"/f"{key}_surface_error_mm.npy"
                if error.is_file():
                    d=np.load(error)
                    layer["error"]=encode(np.clip(d*10,0,65535),"<u2")
            layers[key]=layer
            rendered[key]=data
        viewer[patient]={"cameras":{k:v.tolist() for k,v in camera.items()},"layers":layers}
        keys=("R0_fused","R3_raw","R3_fused","R1_fused","R2_fused","ct_reference_surface")
        fig,axes=plt.subplots(len(keys),3,figsize=(10.5,16))
        for j,(view,r) in enumerate(camera.items()):
            for i,key in enumerate(keys):
                ax=axes[i,j]
                data=rendered[key]
                xyz=(data["xyz_mm"]-home)@r.T
                ix=np.linspace(0,len(xyz)-1,min(len(xyz),18000),dtype=int)
                ax.scatter(xyz[ix,0],xyz[ix,1],s=.55,color=PALETTE[key][0],alpha=.78)
                ax.set(xlim=(-100,100),ylim=(-115,115),aspect="equal")
                if i==0:
                    ax.set_title(view.capitalize())
                if j==0:
                    ax.set_ylabel(PALETTE[key][1]+" (mm)",fontsize=8)
                if i!=len(keys)-1:
                    ax.set_xticklabels([])
        fig.suptitle(f"{patient} | Common physical scale | CT shown separately")
        fig.tight_layout()
        fig.savefig(result/f"{patient}_surface_views.png",dpi=135)
        plt.close(fig)
        fov,density,fig=geometry_review(capture, metrics, scans, rendered["ct_reference_surface"],rendered["R3_fused"])
        fig.savefig(result/f"{patient}_executed_trajectory.png",dpi=150)
        plt.close(fig)
        supplemental[patient]={"plane_fov_reference_samples":fov,"R3_median_nearest_neighbor_mm":density}
    template=Path(__file__).with_name("stage1_multilane_viewer.html").read_text()
    if not viewer:
        raise RuntimeError("no evaluated clouds available")
    (result/"reconstruction.html").write_text(template.replace("__DATA__",json.dumps(viewer,separators=(",",":"))))
    write_json(result/"fov_and_sampling_density.json",supplemental)
    patient=next(iter(viewer))
    capture=campaign/"acquisitions"/f"{patient}_raster"
    frames=read_jsonl(capture/"public/frames.jsonl")
    with np.load(capture/"public/ultrasound.npz",allow_pickle=False) as source:
        images=source["ultrasound"]
    name=result/f"{patient}_chronological_bmode.mp4"
    writer=cv2.VideoWriter(str(name),cv2.VideoWriter_fourcc(*"mp4v"),18,(420,440))
    if not writer.isOpened():
        raise RuntimeError("could not create video")
    for image,row in zip(images,frames):
        low,high=np.quantile(image,[.05,.98])
        gray=(255*np.clip((image-low)/max(high-low,1e-6),0,1)).astype(np.uint8)
        panel=cv2.resize(cv2.cvtColor(gray,cv2.COLOR_GRAY2BGR),(285,380))
        canvas=np.zeros((440,420,3),np.uint8)
        canvas[:380,67:352]=panel
        label=f"{patient}   frame {row['frame_sequence']}   lane {row.get('lane_id','Home')}   {row['phase']}"
        cv2.putText(canvas,label,(12,407),cv2.FONT_HERSHEY_SIMPLEX,.5,(230,230,230),1,cv2.LINE_AA)
        cv2.putText(canvas,"Recorded B-mode in producer order",(12,428),cv2.FONT_HERSHEY_SIMPLEX,.46,(190,190,190),1)
        writer.write(canvas)
    writer.release()
    reader=cv2.VideoCapture(str(name))
    decoded=0
    while reader.read()[0]:
        decoded += 1
    reader.release()
    if decoded!=len(frames):
        raise ValueError("video decode count differs from the capture")
    write_json(result/"video_receipt.json",{"patient":patient,"filename":name.name,"decoded_frames":decoded,"playback_fps":18})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("campaign",type=Path)
    p.add_argument("patients",nargs="+")
    args=p.parse_args()
    visuals(args.campaign,args.patients)
