"""Audit archived anatomical visibility and the shared setup orientation."""

import argparse
from collections import Counter
import csv
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy.spatial.transform import Rotation
import yaml

from run_stage1_confirmation import file_sha256, read_json, read_jsonl, validate_seal, write_json, write_seal
from .stage1_landmark_v2_data import exact_ray_level, grouped_rows, identity, make_supervision, public_cloud
from .stage1_landmark_v3_inputs import frozen_inputs
from .stage1_multilane_clouds import read_cloud

EXPERIMENT = Path("experiments/multi_anatomy/stage1_model_b_v4")
SCENE = Path("source/spinal_surgery/spinal_surgery/scenes/cfgs/robotic_US_scene.yaml")
CODES = {"sacrum":25,"S1":26,"L5":27,"L4":28,"L3":29,"L2":30,"L1":31}
BASES = ("right_robot_base","cranial_robot_base","posterior_robot_base")


def fixed_basis(convention):
    basis=np.array([convention[k] for k in BASES],dtype=float)
    if not np.allclose(basis@basis.T,np.eye(3),atol=1e-6) or np.linalg.det(basis)<0:
        raise ValueError("Orientation must declare a right-handed basis")
    return basis


def level_geometry(cloud, take, axes, resolution):
    xyz=cloud["xyz_mm"][take]@axes.T
    if not len(xyz):
        return {"returns":0,"frames":0,"lanes":0,"bounds_mm":None,"longest_axial_gap_mm":None}
    rows=np.unique(np.floor(xyz[:,1]/resolution).astype(int))
    return {"returns":len(xyz),"frames":len(np.unique(cloud["frame"][take])),
            "lanes":len(np.unique(cloud["lane"][take])),
            "bounds_mm":np.stack([xyz.min(0),xyz.max(0)]).tolist(),
            "intersected_cranial_bins":len(rows),"longest_axial_gap_mm":int(max(np.diff(rows),default=1)-1)*resolution}


def native_audit(v1,v2,prior,out):
    v2_audit,_=frozen_inputs(v1,v2)
    cfg=read_json(EXPERIMENT/"orientation.json")
    scene=yaml.safe_load(SCENE.read_text())
    expected=np.array(cfg["ras_to_robot_base"],dtype=float)
    if (scene["patient"]["euler_yxz"]!=cfg["scene_euler_yxz_deg"] or
            not np.allclose(Rotation.from_euler("yxz",scene["patient"]["euler_yxz"],degrees=True).as_matrix(),expected,atol=1e-6)):
        raise ValueError("Fixed setup convention differs from scene")
    axes=fixed_basis(cfg)
    rows=grouped_rows(v1)
    schedule=prior/"matched/prepared/boundary_audit.json"
    boundary=read_json(schedule)
    sessions={}
    names=v2_audit["landmarks"]
    inventory={}
    for session,entry in v2_audit["sessions"].items():
        case=entry["anatomy"]
        cloud,_,_=public_cloud(v1,entry,session)
        source=Path(entry["inference_public"])
        acquisition=source.parent
        receipt=read_json(v1/"actor"/session/"actor.json")
        if file_sha256(source/"ultrasound.npz")!=receipt["public_ultrasound_sha256"]:
            raise ValueError(f"{session}: archived B-mode hash changed")
        public=read_jsonl(source/"frames.jsonl")
        private=read_jsonl(acquisition/"privileged/annotations.jsonl")
        if len(private)!=len(public) or any(
                (a["frame_sequence"],a["frame_sha256"],a["session_id"]) !=
                (b["frame_sequence"],b["frame_sha256"],b["session_id"]) for a,b in zip(public,private)):
            raise ValueError(f"{session}: public and offline frame identity mismatch")
        directory=prior/"matched/clouds"/session/"evaluator"
        metrics=read_json(directory/"metrics.json")
        if file_sha256(directory/"R2_raw.npz")!=entry["r2_sha256"]:
            raise ValueError("Qualified echoes changed")
        anatomy=case if case in boundary else session
        if anatomy not in inventory:
            path=Path(boundary[anatomy]["native_label"])
            if file_sha256(path)!=metrics["reference_asset_sha256"]:
                raise ValueError(f"{anatomy}: CT mask differs from archive")
            vol=nib.load(path)
            lab=np.asarray(vol.dataobj)
            bins=np.bincount(lab.ravel().astype(np.uint8),minlength=256)
            inventory[anatomy]={"source":str(path),"sha256":metrics["reference_asset_sha256"],
                                "axcodes":nib.aff2axcodes(vol.affine),
                                "label_voxels":{name:int(bins[code]) for name,code in CODES.items()}}
        offline_axes=np.array(metrics["native_to_base_rotation"],dtype=float)
        error=float(np.degrees(Rotation.from_matrix(expected.T@offline_axes).magnitude()))
        orientation=inventory[anatomy]["axcodes"]==("R","A","S") and error<=cfg["maximum_offline_audit_error_deg"]
        if not orientation:
            raise ValueError(f"{session}: public setup cannot be applied consistently to this cohort")
        r1,r2=(read_cloud(directory/f"{arm}_raw.npz") for arm in ("R1","R2"))
        raw=read_cloud(v1/"actor"/session/"A_raw.npz")
        raw_level=exact_ray_level(raw,r2)
        fused_level=exact_ray_level(cloud,r2)
        _,part,_,_=make_supervision(rows[session],cloud,r2,names)
        scan_frames=public[1:]
        plane_counts=[{int(k):int(v) for k,v in n["raw_label_pixel_counts"].items()} for n in private[1:]]
        surface={}
        for label,number in CODES.items():
            frames=[s for s,pixels in zip(scan_frames,plane_counts) if pixels.get(number,0)>0]
            surface[label]={"labelled_in_ct_voxels":inventory[anatomy]["label_voxels"][label],
                            "plane_frames":len(frames),"plane_lanes":len({f["lane_id"] for f in frames}),
                            "first":level_geometry(r1,r1["level"]==number,axes,cfg["profile_bin_mm"]),
                            "echo":level_geometry(r2,r2["level"]==number,axes,cfg["profile_bin_mm"]),
                            "reconstructed_raw":level_geometry(raw,raw_level==number,axes,cfg["profile_bin_mm"]),
                            "reconstructed_fused":level_geometry(cloud,fused_level==number,axes,cfg["profile_bin_mm"])}
        def transition(lower,upper):
            both=sorted(set(r2["frame"][r2["level"]==lower]) & set(r2["frame"][r2["level"]==upper]))
            return {"cointersecting_frames":sum(p.get(lower,0)>0 and p.get(upper,0)>0 for p in plane_counts),
                    "echo_cooccurrence_frames":len(both),
                    "echo_cooccurrence_lanes":len({public[int(i)]["lane_id"] for i in both})}
        reviewed={r["landmark"]:{"reviewed":r["annotation_reviewed"],"observability":r["observability"],
                                  "eligible_same_ray":int((part==identity(r["landmark"])).all(axis=1).sum())}
                  for r in rows[session]}
        candidates=[f for f,c in zip(scan_frames,plane_counts) if c.get(25,0)>0 and c.get(26,0)>0 and c.get(27,0)>0]
        diagnostic_frames=(candidates or [f for f,c in zip(scan_frames,plane_counts) if c.get(25,0)>0])
        sample=sorted(diagnostic_frames,key=lambda f:(abs(f["lane_id"]-7),abs(f["frame_sequence"]-len(public)/2)))[:1]
        sessions[session]={"case":case,"role":entry["source_role"],"orientation_provenance":"shared setup only",
                           "orientation_offline_angle_error_deg":error,"public_probe_pose_and_frame_hash_verified":True,
                           "acquired_frames":len(scan_frames),"observed_lanes":len({m["lane_id"] for m in scan_frames}),
                           "fused_vertices":len(cloud["xyz_mm"]),
                           "native_levels_verified":list(CODES),"counting_anatomical_variant_review":"not established by labelled lumbar masks",
                           "surface":surface,"transitions":{"sacrum_S1":transition(25,26),"S1_L5":transition(26,27),"L5_L4":transition(27,28)},
                           "reviewed_caps":reviewed,"evaluator_inspection_frames":[f["frame_sequence"] for f in sample]}
        sp=[name for name in ("L4_SP","L5_SP") if reviewed[name]["observability"]=="OBSERVED_SUPPORTED"]
        right=[name for name,v in reviewed.items() if name.endswith("_R") and v["observability"]=="OBSERVED_SUPPORTED"]
        left=[name for name,v in reviewed.items() if name.endswith("_L") and v["observability"]=="OBSERVED_SUPPORTED"]
        print(session,len(scan_frames),"sacrum qualified and fused",surface["sacrum"]["echo"]["frames"],
              surface["sacrum"]["reconstructed_fused"]["returns"],"S1/L5 mixed",transition(26,27)["echo_cooccurrence_frames"],
              "SP",sp,"bilateral",len(left),len(right),flush=True)
    result=out/"observability.json"
    write_json(result,{"sessions":sessions,"ct_assets":inventory,"orientation_declaration":cfg,
                       "orientation_sha256":file_sha256(EXPERIMENT/"orientation.json"),
                       "v2_inputs_sha256":file_sha256(v2/"input_audit.json"),
                       "remarks":"Plane incidence and echo-supported surfaces are offline evidence. Neither verifies recognition or consecutive counting."})
    write_seal(result)
    with (out/"observability.csv").open("w",newline="") as stream:
        writer=csv.writer(stream)
        writer.writerow(["session","level","CT voxels","plane frames","R1 first-visible frames","R2 echo frames",
                         "R2 echo lanes","nested Model A fused vertices","nested Model A same-ray frames"])
        for session,entry in sessions.items():
            for label,m in entry["surface"].items():
                writer.writerow([session,label,m["labelled_in_ct_voxels"],m["plane_frames"],m["first"]["frames"],m["echo"]["frames"],
                                 m["echo"]["lanes"],m["reconstructed_fused"]["returns"],m["reconstructed_fused"]["frames"]])


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ("v1","v2","prior","out"):
        parser.add_argument(key,type=Path)
    args=parser.parse_args()
    native_audit(args.v1,args.v2,args.prior,args.out)
