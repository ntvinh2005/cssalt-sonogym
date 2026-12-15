"""Qualify physical event labels independently of the Model A echo model."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import gaussian_filter1d, maximum_filter1d

from run_stage1_confirmation import file_sha256
from .stage1_landmark_v5_data import BONE_CODES
from .stage1_landmark_v6_data import check, sealed
from .stage1_landmark_v19_evaluate import write_csv
from .stage1_landmark_v33_capture import jsonl
from .stage1_landmark_v34_counting import GAP, SACRUM
from .stage1_landmark_v34_observations import (capture_files, detector, event_labels, first_returns, rotation_angles)
from .stage1_landmark_v81_data import emit, receipt
from .stage1_landmark_v92_evaluate import npz
from .stage1_model_c_v35_capture import PROTOCOL, V15

LABELS = ("SACRUM","GAP","BONE")


def acoustic_at_first(images, raw, cfg):
    """Use B-mode contrast to adjudicate native first surfaces.

    Evaluator-only. The acoustic window is detected from real rendered pixel
    intensities. Raw anatomy identifies which of those returns can be certified.
    """
    anatomical = np.isin(raw,BONE_CODES)
    first = anatomical.argmax(axis=1)
    scale = np.quantile(images,(.05,.95),axis=(1,2))
    smooth = gaussian_filter1d((images.astype(np.float32)-scale[0,:,None,None])/
                               np.maximum(scale[1]-scale[0],1e-6)[:,None,None],.7,axis=1)
    peak = smooth == maximum_filter1d(smooth,3,axis=1)
    f,c = np.indices(first.shape)
    measured = np.zeros(first.shape,dtype=bool)
    for shift in range(-3,4):
        row = (first+shift).clip(5,images.shape[1]-4)
        value = smooth[f,row,c]
        proximal = value-(smooth[f,row-2,c]+smooth[f,row-4,c])/2
        measured |= (abs(row-first)<=3) & peak[f,row,c] & (value>=cfg["acoustic_relative_echo"]) & (
                     proximal>=cfg["acoustic_proximal_contrast"])
    return first, measured & anatomical.any(axis=1)


def geometry_trials(scan, geometry):
    """Count chords crossing finite acoustic support before echo qualification."""
    output = np.zeros((len(scan["valid"]),len(geometry)),dtype=np.bool_)
    for i,(origin,basis) in enumerate(zip(scan["position"],scan["rotation"],strict=True)):
        if not scan["valid"][i]:
            continue
        for j,chords in enumerate(geometry.values()):
            local = (chords-origin)@basis
            cross = (local[:,0,1]*local[:,1,1]<0)
            fov = (abs(local[:,:,0]).max(1)<27)&(local[:,:,2].min(1)>3)&(local[:,:,2].max(1)<75)
            output[i,j] = np.any(cross&fov)
    return output


def scan_data(path, arm, schedule):
    mode = "direct" if arm=="direct" else "sweep"
    public_image,private_raw,pose_manifest,private_pose = capture_files(path,mode)
    if not all(p.is_file() for p in (public_image,private_raw,pose_manifest,private_pose)):
        return None
    bank = npz(public_image)["ultrasound"]
    raw = npz(private_raw)["raw_labels"]
    if bank.shape!=raw.shape:
        raise ValueError("Registered image and first-interface archives disagree")
    positions = np.zeros((len(bank),3))
    rotations = np.tile(np.eye(3),(len(bank),1,1))
    valid = np.zeros(len(bank),bool)
    qualify = np.zeros(len(bank),bool)
    lane = np.zeros(len(bank),int)
    trajectory = yaml_data(schedule)
    requests = trajectory["raster"]["direct_pose_targets" if arm=="direct" else "waypoints"]
    tilt = np.full(len(bank),np.nan)
    if arm=="direct":
        for row in jsonl(pose_manifest):
            if not row["valid"]:
                continue
            i = row["frame"]
            positions[i],rotations[i],lane[i] = row["image_origin_mm"],row["image_rotation"],row["sweep"]
            valid[i] = row["registration_error_mm"]<=.005 and bank[i].std()>1e-8
            qualify[i] = valid[i]
        tilt[valid]=rotation_angles(rotations[valid,:,1],np.array([1.,0.,0.]))
    else:
        records = {r["raw_label_archive_index"]:r for r in jsonl(private_pose)}
        for row in jsonl(pose_manifest):
            if "lane_id" not in row:
                continue
            i = row["image_archive_index"]
            p = records[i]
            positions[i],rotations[i],lane[i] = row["calibrated_image_origin_robot_base_mm"],row["actor_base_to_ee_rotation_columns"],row["lane_id"]
            tilt[i] = rotation_angles(rotations[i,:,1],np.array([1.,0.,0.]))
            valid[i] = (row["action_accepted"] and row["contact_ok"] and row["image_valid"] and row["workspace_ok"]
                        and tilt[i]<=10.)
            qualify[i] = valid[i] and p["public_plane_lattice_error_mm"]<=.02 and p["raw_to_acoustic_bone_mismatch_pixels"]==0
    if not np.allclose(np.swapaxes(rotations[valid],1,2)@rotations[valid],np.eye(3),atol=2e-5):
        raise ValueError("Invalid position basis")
    ids=np.flatnonzero(valid)
    scan=dict(ultrasound=bank[ids],position=positions[ids],rotation=rotations[ids],lane=lane[ids],
              frame=ids, tilt_deg=tilt[ids],valid=valid[ids])
    receipt_data=dict(image=file_sha256(public_image),public_poses=file_sha256(pose_manifest),
                      calibration=file_sha256(private_pose),native_first=file_sha256(private_raw),
                      commands=len(requests),valid=len(ids))
    return scan,raw[ids],qualify[ids],receipt_data


def yaml_data(path):
    import yaml
    return yaml.safe_load(path.read_text())


def panels(out, samples):
    """Render actual B-mode and record classes, views, and echo/geometry audit."""
    page=Image.new("RGB",(4*225,((len(samples)+3)//4)*240),"#161c23")
    pen=ImageDraw.Draw(page)
    for i,(case,arm,f,im,event,ordinal,hits,det,pose) in enumerate(samples):
        x,y=(i%4)*225,(i//4)*240
        lo,hi=np.quantile(im,[.05,.98])
        pix=np.uint8(np.clip((im-lo)/max(hi-lo,1e-6),0,1)*255)
        page.paste(Image.fromarray(pix).convert("RGB"),(x+30,y+17))
        for row,col in hits[:50]:
            pen.ellipse((x+30+col-2,y+17+row-2,x+30+col+2,y+17+row+2),outline="#73e6ae")
        name=LABELS[event] if event>=0 else "AMBIGUOUS" if event==-2 else "UNKNOWN"
        pen.text((x+8,y+3),f"{case} {arm} {f} {name} {ordinal}",fill="white")
        pen.text((x+8,y+218),f"MA echo {'agrees' if det else 'unconfirmed'} | pass {pose}",fill="#c1d1dd")
    out.mkdir(parents=True,exist_ok=True)
    page.save(out/"annotation_panel.png")


def one(root, v33, plan_root, out, cfg, entry, preview=False):
    case,arm=entry["case"],entry["arm"]
    phase="preflight" if case in cfg["preflight"] else "full"
    path=plan_root/phase/case/arm
    schedule=plan_root/"plans"/case/arm/"protocol.yaml"
    check(schedule,entry["protocol"])
    inputs=scan_data(path,arm,schedule)
    if inputs is None:
        return dict(case=case,role=entry["role"],arm=arm,planned=entry["requests"],valid=0,status="missing_acquisition"),[]
    scan,raw,v,source=inputs
    if not len(v):
        return dict(case=case,role=entry["role"],arm=arm,planned=entry["requests"],valid=0,status="no_valid_plane"),[]
    dest=out/case/arm
    sha=emit(dest/"observations.npz",**scan)
    # Seal the measured actor inputs before opening any reference labels.
    receipt(dest/"observations.json",dict(arrays=sha,**{k:source[k] for k in ("image","public_poses","commands","valid")},
                                        role=entry["role"],mode=arm))
    p=root/V15/"annotations"/f"{case}.npz"
    card=sealed(p.with_suffix(".json"))
    check(p,card["arrays_sha256"])
    landmarks=npz(p)
    geometry={k:landmarks[f"geometry_{k}"] for k in range(27,32)}
    geometry_hits=geometry_trials(scan,geometry)
    assumed=acoustic_at_first(scan["ultrasound"],raw,cfg)
    event,ordinal,audit,pts,levels,frames=event_labels(raw,assumed,v,scan["position"],scan["rotation"],geometry)
    image_echo=assumed[1].sum(axis=1)
    ma_event=np.full(len(v),-3,dtype=int)
    model_a_sig=None
    if preview or arm=="sweep":
        depth,accepted,model_a_sig,_=detector(scan["ultrasound"],v33)
        ma_event,_,_,_,_,_=event_labels(raw,(depth,accepted),v,scan["position"],scan["rotation"],geometry)
    # The two routes remain separate. Model A only supplies a comparison target here.
    truth_path=dest/"supervision.npz"
    truth=emit(truth_path,event=event,ordinal=ordinal,chart_crossing=geometry_hits,
               visible_columns=image_echo,registered=v,ma_event=ma_event,
               echo_points=pts,echo_owner=levels,echo_frame=frames)
    observed=sorted(np.unique(ordinal[event==GAP]).tolist())
    eligible=observed==list(range(1,6)) and bool(np.sum(event==SACRUM)>1)
    rows=dict(case=case,role=entry["role"],arm=arm,planned=entry["requests"],valid=len(v),
              registered=int(v.sum()),anatomy_candidates=int(geometry_hits.any(axis=1).sum()),
              echo_supported=int((image_echo>=8).sum()),sacrum=int((event==SACRUM).sum()),
              gap_frames=int((event==GAP).sum()),bone=int((event==2).sum()),qualified=int((event>=0).sum()),
              ambiguous=int((event==-2).sum()),unknown=int((event==-1).sum()),
              distinct_events=len(observed),complete=eligible,model_a_gap=int((ma_event==GAP).sum()) if model_a_sig else None,
              status="measured")
    receipt(dest/"supervision.json",dict(arrays=truth,measurements=sha,proxy=card["arrays_sha256"],
                 source=source,model_a_comparator=model_a_sig,reference_event_windows=audit,summary=rows))
    samples=[]
    if preview:
        for y in (SACRUM,GAP,2,-2,-1):
            ids=np.flatnonzero(event==y)
            if y==GAP:
                keep=[int(np.flatnonzero((event==GAP)&(ordinal==code))[0]) for code in observed]
                if len(keep):
                    keep += [int(i) for i in np.flatnonzero((event==GAP)&(ordinal==ordinal[keep[0]]))[1:2]]
            else:
                keep=ids[:1].tolist()
            for i in keep:
                samples.append((case,arm,i,scan["ultrasound"][i],event[i],ordinal[i],
                                audit[i]["windows"],ma_event[i]==GAP or ma_event[i]==event[i],scan["lane"][i]))
    return rows,samples


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("root","v33","acquisition","out"):
        parser.add_argument(name,type=Path)
    parser.add_argument("--preview",action="store_true")
    args=parser.parse_args()
    cfg=json.loads(PROTOCOL.read_text())
    plan=sealed(args.acquisition/"capture_plan.json")
    rows,samples=[],[]
    for entry in plan["entries"]:
        if args.preview and entry["case"] not in cfg["preflight"]:
            continue
        if not args.preview and entry["case"] in cfg["preflight"]:
            old=args.out/entry["case"]/entry["arm"]/"supervision.json"
            if old.is_file():
                rows.append(sealed(old)["summary"])
                continue
        record,panel=one(args.root,args.v33,args.acquisition,args.out,cfg,entry,args.preview)
        rows.append(record)
        samples+=panel
        print(record,flush=True)
    if samples:
        panels(args.out,samples)
    for case,msg in plan["missing"].items() if not args.preview else ():
        rows.append(dict(case=case,role="held",arm="direct",planned=0,valid=0,status=msg))
    args.out.mkdir(parents=True,exist_ok=True)
    write_csv(args.out/("preflight.csv" if args.preview else "coverage.csv"),rows)
    receipt(args.out/("preflight.json" if args.preview else "dataset.json"),
            dict(records=rows,plan=file_sha256(args.acquisition/"capture_plan.json"),
                 lineage="Whole acquisition roles fixed before evaluation. No Model A inputs or Model B inputs to C4."))


if __name__=="__main__":
    main()
