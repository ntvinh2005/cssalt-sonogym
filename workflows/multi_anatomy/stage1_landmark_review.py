"""Build offline interactive views and causal replays from recorded ultrasound."""

import argparse
import base64
from collections import defaultdict
import json
from pathlib import Path

import cv2
import numpy as np

from run_stage1_confirmation import read_json, read_jsonl, validate_seal, write_json
from .stage1_multilane_actor import public_frames
from .stage1_multilane_clouds import read_cloud, voxel_indices
from .stage1_multilane_review import cameras, encode
from .stage1_scaled_review import viewer_layer

# Fixed robot-base display convention shared by all cases and actor/evaluator modes.
AXES = np.array([[0.,0.,-1.],[1.,0.,0.],[0.,-1.,0.]])
CAMERAS = cameras(AXES)
CAM = CAMERAS["oblique"][:2]
MASK_COLORS = {"SP": (220,163,228), "TP": (171,232,117), "SAP": (127,185,249)}
BMODE_FIRST = (24,144)
BMODE_SIZE = (290,386)
FRAME_W, FRAME_H = 1050, 624


def render_viewer(prior,study,output,audit,pred):
    sources=read_json(study/"model_a_dependencies.json")["sessions"]
    scenes={}
    for session,entry in sources.items():
        public=Path(entry["inference_public"])
        rows=read_jsonl(public/"frames.jsonl")
        home=np.array(rows[0]["calibrated_contact_robot_base_mm"])
        layers={}
        for kind in ("raw","fused"):
            name=f"A_{kind}"
            cloud=read_cloud(study/"actor"/session/f"{name}.npz")
            layer=viewer_layer(cloud,f"Model A, {kind}",[.29,.72,1.],home)
            layer["confidence"]=encode(np.rint(np.clip(cloud["score"][np.linspace(
                0,len(cloud["score"])-1,min(len(cloud["score"]),55000),dtype=int)],0,1)*255),"u1")
            layers[name]=layer
            if kind=="raw":
                raw=cloud
        for arm,color in [("R1",[.78,.52,.85]),("R2",[.31,.81,.55]),("CT",[.62,.64,.68])]:
            directory=prior/"matched/clouds"/session/"evaluator"
            filename=f"{arm}_fused" if arm != "CT" else "ct_reference_surface"
            layer=viewer_layer(read_cloud(directory/f"{filename}.npz"),f"{arm} · offline reference",color,home)
            layer.update(offline=True,alpha=.53 if arm=="CT" else .84)
            layers[arm]=layer
        contacts={"xyz_mm":np.array([m["calibrated_contact_robot_base_mm"] for m in rows[1:]]),
                  "lane":np.array([m["lane_id"] for m in rows[1:]])}
        layers["trajectory"]=viewer_layer(contacts,"Executed contacts at recorded frames",[.98,.44,.64],home)
        landmarks=[]
        for record in audit[session]:
            name=record["landmark"]
            model_call=pred.get(session,{}).get("B1",{}).get(name,{"accepted":False,"reason":"outside held-out inference"})
            item={"id":name,"group":record["annotation"]["kind"],**model_call}
            if model_call["accepted"]:
                voxel=voxel_indices([model_call["xyz_base_mm"]],1.5)[0]
                source_mask=np.all(voxel_indices(raw["xyz_mm"],1.5)==voxel,axis=1)
                item["source_frame_lanes"]=np.unique(np.column_stack(
                    (raw["frame"][source_mask],raw["lane"][source_mask])),axis=0).tolist()
            if record["annotation_reviewed"]:
                item.update(reference_home_mm=record["reference_home_mm"],
                            reference_base_mm=record["reference_base_mm"],
                            reference_radius_mm=record["annotation"]["region_radius_mm"],
                            reference_observability=record["observability"])
            landmarks.append(item)
        scenes[session]={"cameras":{k:v.tolist() for k,v in CAMERAS.items()},"layers":layers,"landmarks":landmarks}
    template=Path(__file__).with_name("stage1_multilane_viewer.html").read_text()
    template=template.replace("Phase 1 ultrasound surfaces","Phase 1 ultrasound landmarks")
    (output/"reconstruction.html").write_text(template.replace("__DATA__",json.dumps(scenes,separators=(",",":"))))


def load_replay(study,session,entry):
    public=Path(entry["inference_public"])
    frames=[(m,img) for m,img,_ in public_frames(public)]
    baseline=frames[0][0]
    home=np.array(baseline["calibrated_contact_robot_base_mm"])
    observations=frames[1:]
    raw=read_cloud(study/"actor"/session/"A_raw.npz")
    ids=np.array([m["frame_sequence"] for m,_ in observations])
    if not np.all(np.isin(raw["frame"],ids)) or np.any(np.diff(raw["frame"])<0):
        raise ValueError("Model A points do not match public replay order")
    offsets=np.searchsorted(raw["frame"],np.r_[ids,ids[-1]+1])
    geometry=raw["xyz_mm"]-home
    contacts=np.array([m["calibrated_contact_robot_base_mm"] for m,_ in observations])-home
    return observations,raw,geometry,contacts,offsets


def grayscale(image):
    low,high=np.quantile(image,[.05,.95])
    return np.uint8(np.clip((image-low)/max(high-low,1e-6),0.,1.)*255)


def screen(xyz):
    pts=xyz@CAM.T
    return np.rint(np.column_stack((687+pts[:,0]*2.7,343-pts[:,1]*2.38))).astype(int)


def record_mp4(output,session,observations,raw,xyz,contacts,offsets,calls):
    viewport=screen(xyz)
    contact_px=screen(contacts)
    accumulated=np.full((FRAME_H,FRAME_W,3),(25,22,20),np.uint8)
    for x in range(380,1040,80):
        cv2.line(accumulated,(x,105),(x,555),(41,35,33),1)
    for y in range(105,560,75):
        cv2.line(accumulated,(380,y),(1023,y),(41,35,33),1)
    video=output/f"{session}_scan_replay.mp4"
    fps=24
    writer=cv2.VideoWriter(str(video),cv2.VideoWriter_fourcc(*"mp4v"),fps,(FRAME_W,FRAME_H))
    if not writer.isOpened():
        raise RuntimeError("could not open MP4 encoder")
    written=0

    def text(img,t,xy,size=.5,ink=(231,234,235)):
        cv2.putText(img,t,xy,cv2.FONT_HERSHEY_SIMPLEX,size,ink,1,cv2.LINE_AA)

    def screen_frame(i):
        meta,image=observations[i]
        assembled=accumulated.copy()
        show=cv2.cvtColor(grayscale(image),cv2.COLOR_GRAY2BGR)
        for p in range(offsets[i],offsets[i+1]):
            cv2.circle(show,(int(raw["pixel_col"][p]),int(raw["pixel_row"][p])),1,(47,228,248),-1)
        x,y=BMODE_FIRST
        w,h=BMODE_SIZE
        assembled[y:y+h,x:x+w]=cv2.resize(show,(w,h))
        text(assembled,f"{session}  /  Recorded raster replay",(24,39),.95)
        text(assembled,f"Frame {meta['frame_sequence']} of {len(observations)}   Lane {meta['lane_id']}   Sim time {meta['simulation_time_s']:.2f} s",(24,79),.52)
        text(assembled,"Recorded B-mode + Model A pixels",(24,122),.57)
        text(assembled,"Progressive measured cloud  /  oblique robot-base view",(379,122),.57)
        text(assembled,f"{offsets[i+1]:,} points through this frame  |  pink: executed contact samples",(379,572),.49)
        x0,y0=contact_px[i]
        cv2.circle(assembled,(int(x0),int(y0)),6,(195,160,255),1,cv2.LINE_AA)
        cv2.rectangle(assembled,(24,596),(1024,605),(67,56,56),-1)
        cv2.rectangle(assembled,(24,596),(24+int(1000*(i+1)/len(observations)),605),(205,155,74),-1)
        return assembled

    for i in range(len(observations)):
        for px,py in viewport[offsets[i]:offsets[i+1]]:
            if 377<=px<FRAME_W and 124<=py<548:
                cv2.circle(accumulated,(int(px),int(py)),1,(200,129,56),-1)
        a,b=contact_px[i]
        if 377<=a<FRAME_W and 125<=b<548:
            cv2.circle(accumulated,(int(a),int(b)),1,(167,108,218),-1)
        if i%3==0 or i==len(observations)-1:
            panel=screen_frame(i)
            writer.write(panel)
            written+=1
            if i==0 or i==(len(observations)//6)*3:
                cv2.imwrite(str(output/f"{session}_{'start' if i==0 else 'progressive'}.png"),panel)
    final=screen_frame(len(observations)-1)
    cv2.rectangle(final,(8,128),(352,552),(26,23,20),-1)
    text(final,"Landmark inference after final frame",(24,157),.54)
    accepted=sum(r["accepted"] for r in calls.values())
    if not accepted:
        text(final,"No accepted landmarks",(24,180),.52,(134,171,249))
    for j,(name,row) in enumerate(calls.items()):
        y=207+j*28
        label=f"{name}   {row['confidence']:.3f}" if row["accepted"] else f"{name}   abstained"
        color=MASK_COLORS[name.split("_")[1]]
        text(final,label,(24,y),.53,color)
        if row["accepted"]:
            px,py=screen(np.array([row["xyz_home_mm"]]))[0]
            if 365<=px<FRAME_W-50 and 122<=py<550:
                cv2.circle(final,(int(px),int(py)),6,color,2,cv2.LINE_AA)
                text(final,name,(int(px)+8,int(py)-6),.63,color)
    cv2.imwrite(str(output/f"{session}_landmarks.png"),final)
    for i in range(4*fps):
        writer.write(final)
        written+=1
    writer.release()
    reader=cv2.VideoCapture(str(video))
    n=0
    while reader.read()[0]:
        n+=1
    reader.release()
    if n!=written:
        raise ValueError("MP4 frame decode count differs from encoded replay")
    return {"session":session,"filename":video.name,"frames":written,"fps":fps,
            "recorded_source_frames":len(observations),"scan_playback_stride":3,"accepted":accepted,
            "trajectory":"public executed pose samples, no synthetic simulator camera"}


def render_replay(study,output,pred):
    deps=read_json(study/"model_a_dependencies.json")["sessions"]
    scenes,receipts={},[]
    for session in ("s1336","s1082_recovery"):
        observations,raw,xyz,contact,offsets=load_replay(study,session,deps[session])
        calls=pred[session]["B1"]
        receipts.append(record_mp4(output,session,observations,raw,xyz,contact,offsets,calls))
        images=[]
        for meta,image in observations:
            success,enc=cv2.imencode(".jpg",grayscale(image),[cv2.IMWRITE_JPEG_QUALITY,78])
            if not success:
                raise ValueError("could not encode recorded B-mode frame")
            images.append([meta["frame_sequence"],meta["lane_id"],meta["simulation_time_s"],base64.b64encode(enc).decode("ascii")])
        scenes[session]={"frames":images,"offsets":offsets.tolist(),"xyz":encode(np.rint(xyz*10),"<i2"),
                         "contacts":contact.tolist(),"row":encode(raw["pixel_row"],"u1"),
                         "col":encode(raw["pixel_col"],"u1"),"camera":CAM.tolist(),"landmarks":calls,
                         "video":receipts[-1]["filename"]}
    template=Path(__file__).with_name("stage1_landmark_replay.html").read_text()
    (output/"scan_replay.html").write_text(template.replace("__DATA__",json.dumps(scenes,separators=(",",":"))))
    write_json(output/"replay_receipts.json",receipts)


def review(prior,study):
    sources=[study/"held_out_predictions.json",study/"observability.json",study/"model_a_dependencies.json"]
    for p in sources: validate_seal(p)
    calls=read_json(sources[0])["sessions"]
    observations=defaultdict(list)
    for row in read_json(sources[1])["rows"]:
        observations[row["session"]].append(row)
    output=study/"review"
    output.mkdir(exist_ok=True)
    render_viewer(prior,study,output,observations,calls)
    render_replay(study,output,calls)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("prior",type=Path)
    p.add_argument("study",type=Path)
    args=p.parse_args()
    review(args.prior,args.study)
