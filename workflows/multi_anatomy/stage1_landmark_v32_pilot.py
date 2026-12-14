"""Matched, pose-guarded simulation pilot with measured-only waypoint selection."""

import argparse
from copy import deepcopy
from pathlib import Path

import numpy as np
import yaml
from scipy.spatial import cKDTree

from run_stage1_confirmation import file_sha256,read_json,read_jsonl
from .stage1_landmark_v6_data import check,sealed
from .stage1_landmark_v19_evaluate import write_csv
from .stage1_landmark_v26 import phase_cases,upstream
from .stage1_landmark_v29_evaluate import reference
from .stage1_landmark_v31_data import observation_public
from .stage1_landmark_v32 import PROTOCOL
from .stage1_landmark_v81_data import emit,receipt


def source(root,sid):
    return root/"stage1-model-b-v10-1-20261207"/"cases"/sid


def matched_rows(rows, achieved, sacrum_axial, middle, cap):
    """Use only archived successfully achieved commands and predicted Sacrum geometry."""
    mapped={r["id"]:r for r in rows if not r.get("static_skip_reason")}
    options={r["raster_waypoint_id"]:np.asarray(r["calibrated_image_origin_robot_base_mm"],float)
             for r in achieved if r.get("raster_waypoint_id") in mapped and r["contact_ok"]}
    if len(options)<cap:
        raise ValueError("Too few original successful raster poses")
    remaining=set(options)
    count=cap//3
    picks=[]
    for group,lateral,longitudinal in (("transition",0.,32.),("transverse",0.,57.),("articular",18.,53.)):
        ranked=sorted(remaining,key=lambda k:(abs(abs(options[k][1]-middle)-lateral)+
                                               .24*abs(options[k][0]-(sacrum_axial-longitudinal)),k))
        by_lane={}
        for k in ranked:
            by_lane.setdefault(mapped[k]["lane"],[]).append(k)
        # Prefer a continuous same-lane sweep for the transition arm.
        if group=="transition":
            lane=min(by_lane,key=lambda l:(len(by_lane[l])<count,ranked.index(by_lane[l][0]),l))
            sequence=by_lane[lane][:count]
            sequence+= [k for k in ranked if k not in sequence][:count-len(sequence)]
        else:
            sequence=ranked[:count]
        sequence.sort(key=lambda k:(mapped[k]["lane"],-options[k][0]))
        remaining.difference_update(sequence)
        picks.extend((group,deepcopy(mapped[k])) for k in sequence)
    return picks


def prepare(root,out,v17,plan,cfg):
    original=out.parent/"sonogym-v31"
    held={s:f for f,s in phase_cases(plan,"held")}
    pilot_fold="fold-2"
    candidates=[]
    for role,required in (("fit",5),("inner",3)):
        available=[]
        for s in plan["splits"][pilot_fold][role]:
            archive=source(root,s)/"prepared"/"schedule"/f"{s}_raster"/"actor_capture.yaml"
            if not archive.exists():
                continue
            rec=sealed(original/"controls"/f"{s}.json")
            # Stratify only using measured C1 availability. Held numbers are never consulted.
            available.append((rec["controls"]["Selected"]["landmark_status"]=="accepted landmark",s))
        available.sort()
        if len(available)<required:
            raise ValueError("Existing measured command receipts cannot support the locked pilot role")
        if len(available)>required:
            available=[available[i] for i in np.rint(np.linspace(0,len(available)-1,required)).astype(int)]
        candidates.extend((role,s) for _,s in available)
    status=[]
    for role,sid in candidates:
        src=source(root,sid)
        native=src/"prepared"/"schedule"/f"{sid}_raster"
        protocol=native/"actor_capture.yaml"
        preparation=sealed(src/"preparation.json")
        for n in ("actor_capture.yaml","guidance.yaml"):
            check(native/n,preparation["files"][str((native/n).relative_to(src))])
        p=yaml.safe_load(protocol.read_text())
        guidance=yaml.safe_load((native/"guidance.yaml").read_text())
        old=read_jsonl(src/"acquisitions"/f"{sid}_raster"/"public"/"frames.jsonl")
        _,pose=observation_public(root,plan,sid)
        keys={str(k):i for i,k in enumerate(pose["image_sha256"])}
        join=[(r,keys[r["frame_sha256"]]) for r in old if r["frame_sha256"] in keys]
        if len(join)<32:
            raise ValueError("Insufficient pose hash matches for public registration")
        for r,i in join:
            np.testing.assert_allclose(pose["origin"][i],r["calibrated_image_origin_robot_base_mm"],atol=.001,rtol=0)
            np.testing.assert_allclose(pose["basis"][i],r["actor_base_to_ee_rotation_columns"],atol=1e-5,rtol=0)
        actor=sealed(original/"actors"/"held"/held[sid]/sid/"B0-12.json")
        file=Path(actor["actor_source"])/"actor.json"
        check(file,actor["actor_sha256"])
        anchor=sealed(file)["numbering"]["anchor"]
        if anchor["valid"]:
            sacrum=-anchor["s"]; lateral=anchor["anchor_xyz"][1]
        else:
            origins=pose["origin"]
            sacrum=float(np.quantile(origins[:,0],.85));lateral=float(np.median(origins[:,1]))
        poses=matched_rows(p["raster"]["waypoints"],[r for r,_ in join],sacrum,lateral,
                           cfg["pilot_extra_frames_per_arm"])
        lo,hi=np.asarray(guidance["sim"]["patient_xz_range"])[:,2]
        for arm in ("raster","complementary"):
            q=deepcopy(p)
            scope=[]
            for k,(view,row) in enumerate(poses):
                r=deepcopy(row)
                a=r["target"][2]
                if arm=="complementary" and view!="transition":
                    if view=="transverse":
                        step=np.pi/2
                    else:
                        step=np.deg2rad(cfg["pilot_pose_angle_deg"])
                    a=a+step if a+step<=hi else a-step
                    a=float(a)
                    if not lo<=a<=hi:
                        raise ValueError("Matched alternate pose exceeds frozen mechanical yaw bounds")
                scope.append({"original_waypoint":r["id"],"view":view,"target":r["target"][:2]+[a]})
                r.update(id=k,lane=k//(len(poses)//3),target=r["target"][:2]+[a])
                q["raster"]["waypoints"][k]=r
            q["raster"]["waypoints"]=q["raster"]["waypoints"][:len(poses)]
            q["raster"]["lane_consecutive_failure_cap"]=min(4,q["raster"]["lane_consecutive_failure_cap"])
            q["geometry"]["longitudinal_scan"]["maximum_action_steps_per_session"]=min(
                    1800,q["geometry"]["longitudinal_scan"]["maximum_action_steps_per_session"])
            q["sessions"][0]["session_id"]=f"{sid}-{arm}"
            q["sessions"][0]["split"]="development"
            q["sessions"]=q["sessions"][:1]
            d=out/"pilot"/"plans"/sid/arm
            d.mkdir(parents=True,exist_ok=True)
            path=d/"protocol.yaml";path.write_text(yaml.safe_dump(q))
            path.with_suffix(".sha256").write_text(file_sha256(path)+"  protocol.yaml\n")
            receipt(d/"plan.json",{"case":sid,"arm":arm,"role":role,"pilot_fold":pilot_fold,
                 "protocol":file_sha256(path),"source_protocol":file_sha256(protocol),
                 "package":str(src/"packages"/sid),"guidance":str(native/"guidance.yaml"),
                 "source_capture":str(src/"acquisitions"/f"{sid}_raster"),
                 "actor_anchor_checkpoint":actor["checkpoint"],"matched_public_pose_rows":len(join),
                 "predicted_sacrum":anchor["valid"],"physical_targets":scope})
            status.append({"case":sid,"arm":arm,"role":role,"path":str(d),"waypoints":len(scope)})
    receipt(out/"pilot"/"plan.json",{"roles":status,"frames_cap":cfg["pilot_extra_frames_per_arm"],
             "metric_scope":"Pilot only. Fixed geometry and measured evidence; no new level labels were used in planning."})
    print("Locked acquisition",[(p,s) for p,s in candidates],flush=True)


def actor_eval(root,out,case,arm):
    """Project frozen A2 observations in the verified public robot-base frame."""
    import torch
    from .stage1_model_a_v3 import configuration
    from .stage1_model_a_v2 import columns,model_for,raw_cloud
    from .stage1_multilane_actor import public_frames
    from .stage1_multilane_clouds import fuse
    v17,plan=upstream(root)
    d=out/"pilot"/"captures"/case/arm
    if not (d/"public/ultrasound.npz").exists():
        return
    c=sealed(out/"pilot"/"plans"/case/arm/"plan.json")
    old=read_jsonl(Path(c["source_capture"])/"public"/"frames.jsonl")[0]
    public=list(public_frames(d/"public"))
    if not public:
        return
    home=public[0][0]
    translation=np.linalg.norm(np.asarray(home["calibrated_contact_robot_base_mm"])-old["calibrated_contact_robot_base_mm"])
    eligible=[(r,i,s) for r,i,s in public if "lane_id" in r]
    if not eligible:
        return
    fold=dict((s,f) for f,s in phase_cases(plan,"held"))[case]
    a2=plan["model_a"][fold]
    path=root/"stage1-model-a-v3-20261211"/"fits"/fold/"A2"/"checkpoint.pt"
    check(path,a2["checkpoint"])
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(1)
    model=model_for("MA3").to(device).eval()
    model.load_state_dict(torch.load(path,weights_only=True,map_location=device))
    from .stage1_learned_surface import normalize
    # Match the original A2 training array, including its stored float16 precision.
    images=normalize(np.stack([i for _,i,_ in eligible])).numpy().astype(np.float16).astype(np.float32)
    class PublicImages:
        def batch(self,index):
            return torch.from_numpy(images[index]).to(device),None
    rays={"origin":np.asarray([s.image_origin_mm for _,_,s in eligible]),
          "basis":np.asarray([s.rotation for _,_,s in eligible]),
          "frame":np.asarray([r["frame_sequence"] for r,_,_ in eligible]),
          "lane":np.asarray([r["lane_id"] for r,_,_ in eligible])}
    config=configuration()
    res=columns(model,PublicImages(),np.arange(len(eligible)),config)
    raw=raw_cloud(rays,res,a2["threshold"],config)
    cloud=fuse(raw,config["voxel_mm"])
    dest=out/"pilot"/"actor-a2"/case/f"{arm}.npz"
    sha=emit(dest,xyz=cloud["xyz_mm"],normals=rays["basis"][:,:,1],origins=rays["origin"],
             frame=rays["frame"],view=rays["lane"],
             waypoint=np.asarray([r["raster_waypoint_id"] for r,_,_ in eligible]),
             raw_xyz=raw["xyz_mm"],raw_frame=raw["frame"])
    receipt(dest.with_suffix(".json"),{"sha256":sha,"frames":len(eligible),"vertices":len(cloud["xyz_mm"]),
            "checkpoint":a2["checkpoint"],"threshold":a2["threshold"],"home_difference_mm":float(translation),
            "normalization":"Frozen F7 per-frame normalization at archived float16 precision",
            "pose_source":file_sha256(d/"public/frames.jsonl"),"planned_role":c["role"]})


def score(root,out,v17,plan):
    rows=[]
    paired={}
    for c in sealed(out/"pilot"/"plan.json")["roles"]:
        sid,arm=c["case"],c["arm"]
        cap=out/"pilot"/"captures"/sid/arm
        q=read_json(cap/"summary.json") if (cap/"summary.json").exists() else {}
        path=out/"pilot"/"actor-a2"/sid/f"{arm}.npz"
        row={"case":sid,"role":c["role"],"arm":arm,"planned":c["waypoints"],"captured":q.get("valid_raster_samples",0),
             "capture_status":q.get("status","NO_RECEIPT"),"registered":False,
             "correspondence_gain":None,"joint_measured_echo_witness_gain":None}
        if path.exists():
            stamp=sealed(path.with_suffix(".json"))
            check(path,stamp["sha256"])
            new=np.load(path)
            n=new["normals"]
            row.update(frames=stamp["frames"],vertices=stamp["vertices"],home_difference_mm=stamp["home_difference_mm"],
                       normal_span_deg=float(np.rad2deg(np.arccos(np.min(np.clip(abs(n@n.T),0,1))))))
            # Public pose receipts from the old raster are in the same calibrated robot base.
            # A loose home check guards gross reset differences without treating tracked jitter as new anatomy.
            if stamp["home_difference_mm"]<=2. and len(new["xyz"]):
                fold=dict((s,f) for f,s in phase_cases(plan,"held"))[sid]
                path0=out/"inventory"/fold/sid/"E3-S1.npz"
                check(path0,sealed(path0.with_suffix(".json"))["sha256"])
                old=np.load(path0)
                truth,_=reference(v17,sid)
                idx=truth["part"]<3
                d0=cKDTree(old["xyz_mm"]).query(truth["xyz"][idx])[0]
                d1=cKDTree(new["xyz"]).query(truth["xyz"][idx])[0]
                types=np.bincount(new["view"],minlength=3)
                row.update(registered=True,correspondence_gain=int(((d0>2.)&(d1<=2.)).sum()),
                           previously_measured_reobserved=int(((d0<=2.)&(d1<=2.)).sum()),
                           transition_frames=int(types[0]),transverse_target_frames=int(types[1]),
                           articular_target_frames=int(types[2]))
                paired.setdefault(sid,{})[arm]=(row,{k:new[k] for k in ("frame","waypoint","raw_xyz","raw_frame")},
                                                d0,truth["xyz"][idx])
            new.close()
        rows.append(row)
    for arms in paired.values():
        if len(arms)!=2:
            continue
        same=np.intersect1d(arms["raster"][1]["waypoint"],arms["complementary"][1]["waypoint"])
        for row,observed,d0,ref in arms.values():
            common_frames=observed["frame"][np.isin(observed["waypoint"],same)]
            raw=observed["raw_xyz"][np.isin(observed["raw_frame"],common_frames)]
            d=cKDTree(raw).query(ref)[0] if len(raw) else np.full(len(ref),np.inf)
            row.update(matched_waypoints=len(same),matched_correspondence_gain=int(((d0>2.)&(d<=2.)).sum()),
                       matched_previously_measured_reobserved=int(((d0<=2.)&(d<=2.)).sum()))
    write_csv(out/"pilot"/"results.csv",rows)
    receipt(out/"pilot"/"result.json",{"rows":rows,"joint_benchmark_advanced":False,
            "scope":"Additional measured echo coverage only. No pilot evidence used to select a held complete map."})


def main():
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path);p.add_argument("out",type=Path)
    p.add_argument("action",choices=("prepare","actor","score"))
    p.add_argument("--case");p.add_argument("--arm")
    p.add_argument("--shard",type=int,default=0);p.add_argument("--workers",type=int,default=1)
    a=p.parse_args();v17,plan=upstream(a.root);cfg=read_json(PROTOCOL)
    if a.action=="prepare":
        prepare(a.root,a.out,v17,plan,cfg)
    elif a.action=="actor":
        if a.case:
            actor_eval(a.root,a.out,a.case,a.arm)
        else:
            roles=sealed(a.out/"pilot"/"plan.json")["roles"]
            for r in roles[a.shard::a.workers]:
                actor_eval(a.root,a.out,r["case"],r["arm"])
    else:
        score(a.root,a.out,v17,plan)


if __name__=="__main__":
    main()
