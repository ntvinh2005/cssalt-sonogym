"""Cache synchronized B-mode and separately qualified two-margin annotations."""

import argparse
from collections import Counter
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy.spatial import cKDTree

from run_stage1_confirmation import file_sha256, read_json, read_jsonl
from .stage1_landmark_v5_data import sample_semantic
from .stage1_landmark_v6_data import check, sealed
from .stage1_landmark_v81_data import emit, receipt
from .stage1_landmark_v92_evaluate import npz
from .stage1_landmark_v11_data import actor, sources
from .stage1_landmark_v144 import ArchiveBank
from .stage1_landmark_v145 import ARCHIVE
from .stage1_landmark_v150 import chart_sources
from .stage1_multilane_actor import public_frames
from .stage1_multilane_clouds import read_cloud
from .stage1_multilane_evaluate import SPACING
from .stage1_synchronization import PIXEL_MM

SPEC = Path("experiments/multi_anatomy/stage1_model_c_v15_2/protocol.json")
V150 = "stage1-model-b-v15-0-20261209"
CASE_LABELS = ("ambiguous","positive","L4-L5","other lumbar gap","sacral","TP","SAP","SP","other negative")
SHAPE = (200,150)


def split(root,out):
    cfg=read_json(SPEC)
    source=root/"stage1-model-b-v13-4b-20261208/inventory.json"
    row=sealed(source)["folds"][cfg["fold"]]
    fit,held=sorted(row["fit"]),sorted(row["validation"])
    cal=cfg["calibration"]
    if len(fit)!=21 or len(held)!=7 or "s1391" not in held or set(fit)&set(held) or not set(cal)<=set(fit):
        raise ValueError("Unexpected original grouped anatomy split")
    path=out/"split.json"
    card={"train":sorted(set(fit)-set(cal)),"calibration":cal,"held":held,"fold_fit":fit,
          "source_split_sha256":file_sha256(source),"protocol_sha256":file_sha256(SPEC)}
    if path.exists() and sealed(path)!=card:
        raise ValueError("Archived experiment split changed")
    receipt(path,card)


def transform(local,origin,basis):
    """Project image column and row coordinates using the archived calibration."""
    uv=np.asarray(local,dtype=float)
    w=np.stack([(uv[...,0]-SHAPE[1]//2)*PIXEL_MM,np.zeros_like(uv[...,0]),uv[...,1]*PIXEL_MM],axis=-1)
    return w@basis.T+origin


def image_coordinates(xyz,origin,basis):
    local=(xyz-origin)@basis
    uv=local[..., [0,2]]/PIXEL_MM
    uv[...,0]+=SHAPE[1]//2
    return uv,local[...,1]


def windows(frames,lane,station,direction,time):
    output=np.full((len(frames),5),-1,dtype=np.int32)
    maximum_gap=read_json(SPEC)["frame_gap_s"]
    for i in range(2,len(frames)-2):
        ix=np.arange(i-2,i+3)
        if (np.all(lane[ix]==lane[i]) and np.all(direction[ix]==direction[i])
                and np.all(np.diff(frames[ix])==1) and np.all(np.diff(station[ix])==1)
                and np.max(np.diff(time[ix]))<=maximum_gap):
            output[i]=ix
    return output


def public_data(root,out,sid):
    path=out/"public"/f"{sid}.npz"
    if path.with_suffix(".json").exists():
        check(path,sealed(path.with_suffix(".json"))["sha256"])
        return
    source=root/"stage1-model-b-v10-1-20261207"
    row,_=actor(source,sources(source),sid)
    public=Path(row["public_acquisition"])
    original=sealed(root/ARCHIVE/"replay_inventory.json")[sid]
    if str(public)!=original["public"] or original["cohort"]!="D28":
        raise ValueError("Public acquisition identity changed")
    for k in ("frames","ultrasound"):
        name=f"{k}.jsonl" if k=="frames" else f"{k}.npz"
        check(public/name,row["acquisition_receipt"][f"public_{k}_sha256"])
    commands=read_jsonl(public.parent/"raster_commands.jsonl")
    valid={r["frame_sequence"]:r for r in commands if r["valid"]}
    images,meta=[],[]
    for m,img,obs in public_frames(public):
        f=m["frame_sequence"]
        if "lane_id" not in m:
            continue
        s=valid[f]
        if s["lane"]!=m["lane_id"] or s["id"]!=m["raster_waypoint_id"] or m["pixel_resolution_mm"]!=PIXEL_MM:
            raise ValueError("Archived image, station and pose disagree")
        uv=np.array([[0.,0.],[75.,40.],[149.,199.]])
        v=np.asarray(obs.rotation)
        origin=np.asarray(obs.image_origin_mm)
        if not np.isclose(np.linalg.det(v),1,atol=1e-7):
            raise ValueError("Left-handed image pose")
        mapped=transform(uv,origin,v)
        np.testing.assert_allclose(mapped,obs.interface_points_mm(uv[:,0],uv[:,1]),rtol=0,atol=1e-9)
        project,normal=image_coordinates(mapped,origin,v)
        np.testing.assert_allclose(project,uv,rtol=0,atol=1e-5)
        np.testing.assert_allclose(normal,0,rtol=0,atol=1e-5)
        pix=np.asarray(img,dtype=np.float32)
        lo,hi=np.quantile(pix,[.01,.995])
        u=np.clip((pix-lo)/max(hi-lo,1e-6),0.,1.)
        images.append(np.rint(u*255).astype(np.uint8))
        meta.append((f,s["lane"],s["id"],str(s.get("direction","")),obs.simulation_time_s,origin,v))
    frame,lane,station,direction,time,origin,basis=map(np.asarray,zip(*meta))
    if set(frame)!=set(valid):
        raise ValueError("Valid station list is incomplete")
    seq=windows(frame,lane,station,direction,time)
    digest=emit(path,images=np.asarray(images),frame=frame,lane=lane,station=station,time=time,
                origin=origin,basis=basis,windows=seq)
    receipt(path.with_suffix(".json"),{"sha256":digest,"public":str(public),"actor":str(row["actor"]),
                                  "input_hashes":row["acquisition_receipt"],"frames":len(frame),
                                  "complete_windows":int((seq[:,0]>=0).sum()),"projection":"0.5 mm calibrated robot base"})


def clear_of_image(pos, normal, clearance_mm):
    """Each segment must miss at least one side of the expanded finite image slab."""
    margin = clearance_mm / PIXEL_MM
    outside = ((pos[...,0]<-margin).all(axis=1) |
               (pos[...,0]>SHAPE[1]-1+margin).all(axis=1) |
               (pos[...,1]<-margin).all(axis=1) |
               (pos[...,1]>SHAPE[0]-1+margin).all(axis=1) |
               (normal>clearance_mm).all(axis=1) | (normal< -clearance_mm).all(axis=1))
    return bool(len(pos) and np.all(outside))


def labels_for_case(root,out,sid):
    cfg=read_json(SPEC)
    dest=out/"annotations"/f"{sid}.npz"
    if dest.with_suffix(".json").exists():
        saved=sealed(dest.with_suffix(".json"))
        check(dest,saved["sha256"])
        if saved.get("negative_geometry")=="finite image slab":
            return
    source=root/"stage1-model-b-v10-1-20261207"
    row,_=actor(source,sources(source),sid)
    bank=ArchiveBank(row)
    archive=sealed(root/V150/"observability"/sid/"inventory.json")
    label,seg,metrics,reg,_=chart_sources(root,sid,bank)
    ray_path=metrics.with_name("R1_raw.npz")
    check(ray_path,archive["path_sha256"]["reference_r1_sha256"])
    check(Path(row["actor"])/"A_raw.npz",archive["path_sha256"]["raw_model_a_sha256"])
    rays=read_cloud(ray_path)
    vox=np.floor((rays["xyz_mm"]-reg["native_to_base_translation_mm"])@np.array(reg["native_to_base_rotation"])/SPACING).astype(int)
    volume,semantic=nib.load(label),nib.load(seg)
    part=sample_semantic(vox,volume.affine,np.asarray(semantic.dataobj),np.linalg.inv(semantic.affine))
    public=npz(out/"public"/f"{sid}.npz")
    np.testing.assert_array_equal(public["frame"],[r["frame"] for r in archive["frames"]])
    chords=np.asarray(archive["reference_support"]["posterior_pairs_robot_mm"])
    category=np.zeros(len(public["frame"]),dtype=np.uint8)
    uv=np.full((len(category),2,2),np.nan)
    xyz=np.full((len(category),2,3),np.nan)
    residual=np.full((len(category),2),np.nan)
    echo_uv=np.full((len(category),2,2),np.nan)
    reason=[]
    for i,f in enumerate(archive["frames"]):
        g=f["gaps"]["27"]
        frame=f["frame"]
        ray=np.flatnonzero(rays["frame"]==frame)
        observed=np.flatnonzero(bank.raw["frame"]==frame)
        rxyz=rays["xyz_mm"][ray]
        pos,normal=image_coordinates(chords,public["origin"][i],public["basis"][i])
        if g["near"]:
            if min(g["predicted_echo_hits"])<2 or len(observed)<2:
                reason.append("weak or missing paired echo")
                continue
            in_view=((pos>=0)&(pos<=np.array(SHAPE[::-1])-1)).all((1,2))
            candidates=np.flatnonzero(in_view&(np.max(np.abs(normal),axis=1)<=SPACING/2))
            if not len(candidates):
                reason.append("both margins do not lie within the plane tolerance and finite image")
                continue
            mdist=cKDTree(bank.raw["xyz_mm"][observed]).query(rxyz)[0]
            good=mdist<=3.
            viable=[]
            for j in candidates:
                near=[np.flatnonzero(good & (rays["level"][ray]==code) &
                                     ((part[ray]==3) if code==27 else True) &
                                     (np.linalg.norm(rxyz-q,axis=1)<=6.))
                      for code,q in zip((27,26),chords[j],strict=True)]
                if min(len(np.unique(rays["pixel_col"][ray[r]])) for r in near)<2:
                    continue
                viable.append((j,near))
            if not viable:
                reason.append("no two-margin first-hit/Model A correspondence")
                continue
            points=[j for j,_ in viable]
            spread=np.max(np.linalg.norm((pos[points,None]-pos[None,points])*PIXEL_MM,axis=-1))
            if spread>cfg["annotation_pair_spread_mm"]:
                reason.append("incompatible margin projections")
                continue
            j,near=min(viable,key=lambda t:(np.max(np.abs(normal[t[0]])),t[0]))
            category[i]=1
            uv[i]=pos[j]
            xyz[i]=chords[j]
            residual[i]=np.abs(normal[j])
            for side,r in enumerate(near):
                ri=ray[r[np.argmin(np.linalg.norm(rxyz[r]-chords[j,side],axis=1))]]
                echo_uv[i,side]=[rays[k][ri] for k in ("pixel_col","pixel_row")]
            reason.append("supported two margins")
        elif not clear_of_image(pos,normal,cfg["negative_clearance_mm"]):
            reason.append("near-plane or cropped view")
        else:
            other=[r for k,r in f["gaps"].items() if k!="27" and r["near"] and min(r["first_hits"])>=2]
            if other:
                category[i]=2 if f["gaps"]["28"]["near"] and min(f["gaps"]["28"]["first_hits"])>=2 else 3
            elif np.isin(rays["level"][ray],[25,26]).sum()>=max(8,len(ray)*.60):
                category[i]=4
            else:
                parts=Counter(part[ray][np.isin(rays["level"][ray],range(27,32))])
                measured=[(value,code) for code,value in parts.items() if code in (4,5,6)]
                top,code=max(measured,default=(0,0))
                category[i]={5:5,6:6,4:7}.get(code,8) if top>=max(8,len(ray)*.5) else 8
            reason.append("transition outside buffered finite image slab")
    counts=lambda c:{name:int((c==i).sum()) for i,name in enumerate(CASE_LABELS)}
    stamp=emit(dest,category=category,uv=uv,xyz=xyz,residual_mm=residual,echo_uv=echo_uv)
    receipt(dest.with_suffix(".json"),{"sha256":stamp,"negative_geometry":"finite image slab","all":counts(category),
          "complete_window":counts(category[public["windows"][:,0]>=0]),"reasons":dict(Counter(reason)),
          "reason_by_frame":reason,"source_inventory_sha256":file_sha256(root/V150/"observability"/sid/"inventory.json")})
    print(sid,counts(category[public["windows"][:,0]>=0]),flush=True)


def prepare(root,out,sid,stage):
    d=sealed(out/"split.json")
    if stage=="fit" and sid in d["fold_fit"]:
        public_data(root,out,sid)
        labels_for_case(root,out,sid)
    elif stage=="held-public" and sid in d["held"]:
        sealed(out/"policy.json")
        public_data(root,out,sid)
    elif stage=="held-labels" and sid in d["held"]:
        sealed(out/"integration_freeze.json")
        sealed(out/"inference_freeze.json")
        labels_for_case(root,out,sid)
    else:
        raise PermissionError("Anatomy outside the requested frozen experiment stage")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("stage",choices=("split","fit","held-public","held-labels"))
    p.add_argument("anatomy",nargs="?")
    a=p.parse_args()
    if a.stage=="split":
        split(a.root,a.out)
    else:
        prepare(a.root,a.out,a.anatomy,a.stage)
