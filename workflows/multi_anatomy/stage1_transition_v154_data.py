"""Qualify local posterior margin pairs on the frozen ultrasound archive."""

import argparse
from collections import Counter
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy.spatial import cKDTree

from run_stage1_confirmation import file_sha256, read_json
from .stage1_landmark_v5_data import sample_semantic
from .stage1_landmark_v6_data import check, sealed
from .stage1_landmark_v81_data import emit, receipt
from .stage1_landmark_v11_data import actor, sources
from .stage1_landmark_v138_graph import cohorts
from .stage1_landmark_v144 import ArchiveBank
from .stage1_landmark_v145 import ARCHIVE
from .stage1_landmark_v150 import GAPS, chart_sources, reference_regions
from .stage1_landmark_v151 import SOURCE
from .stage1_multilane_clouds import read_cloud
from .stage1_multilane_evaluate import SPACING
from .stage1_transition_v152_data import PIXEL_MM, SHAPE, clear_of_image, image_coordinates

SPEC = Path("experiments/multi_anatomy/stage1_model_b_v15_4/protocol.json")
STATUS = ("reference unavailable","outside plane","cropped margins","insufficient first hits",
          "insufficient paired echoes","ambiguous pair","supported")


def counts_for_pairs(pairs, xyz, levels, parts, columns, matched, upper, lower, distance):
    first, echo = [], []
    for side,level in enumerate((upper,lower)):
        eligible = (levels==level)&((parts==3) if side==0 else True)
        near = (np.linalg.norm(pairs[:,side,None]-xyz[None,:],axis=-1)<=distance) & eligible
        first.append(np.array([len(np.unique(columns[ids])) for ids in near]))
        echo.append(np.array([len(np.unique(columns[ids&matched])) for ids in near]))
    return np.min(first,axis=0),np.min(echo,axis=0)


def choose_pair(chords,pos,normal,first,echo,span):
    strong = np.flatnonzero((first>=2)&(echo>=2))
    if not len(strong):
        return 3 if not np.any(first>=2) else 4,None
    points = pos[strong]
    if np.max(np.linalg.norm(points[:,None]-points[None,:],axis=-1))*PIXEL_MM>span:
        return 5,None
    i = min(strong,key=lambda j:(np.max(np.abs(normal[j])),j))
    return 6,(chords[i],pos[i],normal[i])


def audit(root,out,sid,role,source_card,plan):
    dest=out/"annotations"/f"{sid}.json"
    if dest.with_suffix(".sha256").exists():
        saved=sealed(dest)
        if saved["protocol_sha256"]==file_sha256(out/"protocol.json"):
            check(dest.with_suffix(".npz"),saved["arrays_sha256"])
            return
        raise ValueError("An existing annotation used another protocol")
    baseline=root/"stage1-model-b-v10-1-20261207"
    reference=root/"stage1-model-b-v11-1-20261207" if role=="retrospective" else baseline
    row,_=actor(reference,sources(baseline),sid)
    bank=ArchiveBank(row)
    p=root/SOURCE/"observability"/sid/"inventory.json"
    old=sealed(p)
    if str(bank.public)!=source_card["public"] or old["public"]!=str(bank.public):
        raise ValueError("Archived session changed")
    hashes=old["path_sha256"]
    if hashes["model_a_sha256"]!=source_card["checkpoint"]:
        raise ValueError("Model A checkpoint differs")
    for name,key in (("ultrasound.npz","public_images_sha256"),("frames.jsonl","public_poses_sha256")):
        check(bank.public/name,hashes[key])
    check(Path(row["actor"])/"A_raw.npz",hashes["raw_model_a_sha256"])
    label,seg,metric,reg,_=chart_sources(root,sid,bank)
    ray_path=metric.with_name("R1_raw.npz")
    check(ray_path,hashes["reference_r1_sha256"])
    rays=read_cloud(ray_path)
    vol,sem=nib.load(label),nib.load(seg)
    volume=np.asarray(vol.dataobj,dtype=np.uint8)
    subtypes=np.asarray(sem.dataobj,dtype=np.uint8)
    rotation,translation=np.array(reg["native_to_base_rotation"]),np.array(reg["native_to_base_translation_mm"])
    regions,_,_,lamina=reference_regions(volume,vol.affine,subtypes,sem.affine,rotation,translation)
    if old["reference_support"] is not None:
        np.testing.assert_allclose(regions["27"],old["reference_support"]["posterior_pairs_robot_mm"],atol=1e-9,rtol=0)
    vox=np.floor((rays["xyz_mm"]-translation)@rotation/SPACING).astype(int)
    bounded=((vox>=0)&(vox<volume.shape)).all(1)
    vox=vox.clip(0,np.array(volume.shape)-1)
    parts=sample_semantic(vox,vol.affine,subtypes,np.linalg.inv(sem.affine))
    parts[~bounded|(volume[tuple(vox.T)]!=rays["level"])]=0
    frames,lane,station,origins,bases=(np.array([f[k] for f in old["frames"]])
        for k in ("frame","lane","station","origin_mm","rotation"))
    if any(np.any(np.diff(f)<0) for f in (rays["frame"],bank.raw["frame"])):
        raise ValueError("Unordered frame index")
    if len(frames)!=old["valid_stations"] or len(np.unique(frames))!=len(frames):
        raise ValueError("Archived valid frames changed")
    shape=(len(frames),len(GAPS))
    uv=np.full((*shape,2,2),np.nan)
    xyz=np.full((*shape,2,3),np.nan)
    residual=np.full((*shape,2),np.nan)
    status=np.zeros(shape,dtype=np.uint8)
    clear=np.zeros(shape,dtype=bool)
    isolated=np.zeros(len(frames),dtype=bool)
    limits=plan["geometry_mm"]
    for i,f in enumerate(frames):
        r=slice(*np.searchsorted(rays["frame"],[f,f+1]))
        m=slice(*np.searchsorted(bank.raw["frame"],[f,f+1]))
        rxyz=rays["xyz_mm"][r]
        detected=bank.raw["xyz_mm"][m]
        matched=cKDTree(detected).query(rxyz)[0]<=limits["echo"] if len(detected) else np.zeros(len(rxyz),bool)
        ray_levels=rays["level"][r]
        isolated[i]=(sum(matched)>=8 and len(np.unique(ray_levels[matched]))==1)
        for j,(upper,lower) in enumerate(GAPS):
            k=str(upper)
            points=regions[k]
            if not len(points):
                continue
            pos,normal=image_coordinates(points,origins[i],bases[i])
            clear[i,j]=clear_of_image(pos,normal,limits["negative_clearance"])
            in_plane=np.max(np.abs(normal),axis=1)<=limits["plane"]
            finite=((pos>=0)&(pos<=np.array(SHAPE[::-1])-1)).all((1,2))
            ids=in_plane&finite
            if not np.any(ids):
                status[i,j]=2 if np.any(in_plane) else 1
                continue
            first,echo=counts_for_pairs(points[ids],rxyz,ray_levels,parts[r],rays["pixel_col"][r],
                                       matched,upper,lower,limits["margin"])
            state,candidate=choose_pair(points[ids],pos[ids],normal[ids],first,echo,limits["ambiguity"])
            status[i,j]=state
            if candidate is not None:
                xyz[i,j],uv[i,j],residual[i,j]=candidate
    supported=status==6
    qualified=~clear
    masks=np.column_stack((supported[:,0]|clear[:,0],supported[:,1:].any(1)|clear[:,1:].all(1)))
    # Region-level ambiguity is separate from the frame-level negative mask.
    mixed=supported.sum(1)>=2
    no_transition=clear.all(1)
    file_hash=emit(dest.with_suffix(".npz"),frame=frames,lane=lane,station=station,uv=uv,xyz=xyz,
                   residual_mm=residual,status=status,class_mask=masks,clear=clear,isolated_echo=isolated&no_transition,
                   **{f"geometry_{k}":v for k,v in regions.items()})
    stats={}
    for j,(upper,_) in enumerate(GAPS):
        key=str(upper)
        stats[key]={"proxy_pairs":len(regions[key]),
          "archived_plane_crossings":sum(f["gaps"][key]["plane"] for f in old["frames"]),
          "archived_fov_crossings":sum(f["gaps"][key]["fov"] for f in old["frames"]),
          "both_margins_near_plane":int((status[:,j]>=2).sum()),
          "both_margins_in_fov":int((status[:,j]>=3).sum()),
          "paired_first_hits":int((status[:,j]>=4).sum()),
          "paired_model_a_echoes":int((status[:,j]>=5).sum()),
          "annotated":int(supported[:,j].sum()),"annotations_by_lane":dict(Counter(lane[supported[:,j],].tolist())),
          "rejection_counts":dict(zip(STATUS,np.bincount(status[:,j],minlength=len(STATUS)),strict=True))}
    receipt(dest,{"anatomy":sid,"role":role,"frames":len(frames),"multi_transition_frames":int(mixed.sum()),
                  "mixed_types_frames":int((supported[:,0]&supported[:,1:].any(1)).sum()),
                  "ordinary_positive_frames":int(supported[:,1:].any(1).sum()),
                  "negative_frames":int(no_transition.sum()),"isolated_echo_negatives":int((isolated&no_transition).sum()),
                  "frame_type_masked":(len(frames)-masks.sum(0)).tolist(),
                  "potential_or_near":qualified.sum(0).tolist(),"transition":stats,"upper_lamina_counts":lamina,
                  "arrays_sha256":file_hash,"old_inventory_sha256":file_sha256(p),
                  "protocol_sha256":file_sha256(out/"protocol.json"),"inputs":hashes,"public":str(bank.public)})
    print(role,sid,len(frames),supported.sum(0).tolist(),flush=True)


def shard(root,out,index,nshards):
    _,_,groups=cohorts(root)
    scope=sorted((s,k) for k,ids in groups.items() for s in ids)
    manifest=sealed(root/ARCHIVE/"replay_inventory.json")
    if len(scope)!=44 or {s for s,_ in scope}!=manifest.keys():
        raise ValueError("Expected exactly the exposed archive")
    plan=sealed(out/"protocol.json")
    if plan!=read_json(SPEC):
        raise ValueError("Protocol changed after sealing")
    for sid,role in scope[index::nshards]:
        audit(root,out,sid,role,manifest[sid],plan)


def summarize(root,out):
    _,inv,roles=cohorts(root)
    plan=sealed(out/"protocol.json")
    cards={s:sealed(out/"annotations"/f"{s}.json") for ids in roles.values() for s in ids}
    total=sum(x["frames"] for x in cards.values())
    if len(cards)!=44 or total!=37405:
        raise ValueError("Expected the exact archived frame domain")
    fitting={}
    for fold in plan["diagnostic_folds"]:
        ids=inv["folds"][int(fold[-1])]["fit"]
        ordinary=sum(cards[s]["ordinary_positive_frames"]>=plan["minimum_ordinary_frames_per_anatomy"] for s in ids)
        levels={str(k):sum(cards[s]["transition"][str(k)]["annotated"]>0 for s in ids) for k,_ in GAPS[1:]}
        adequate=ordinary>=plan["minimum_fitting_anatomies"] and sum(
            n>=plan["minimum_anatomies_per_type"] for n in levels.values())>=plan["minimum_types"]
        fitting[fold]={"passes":adequate,"anatomies_with_minimum_ordinary_frames":ordinary,"ordinary_level_support":levels,"fit":ids}
    distribution={}
    for j,(key,_) in enumerate(GAPS):
        distances=[]
        for s in cards:
            with np.load(out/"annotations"/f"{s}.npz",allow_pickle=False) as f:
                good=f["status"][:,j]==6
                pairs=f["xyz"][good,j]
                distances.extend(np.linalg.norm(pairs[:,0]-pairs[:,1],axis=1))
        distribution[str(key)]={"length_mm_quantiles":np.quantile(distances,[0,.1,.5,.9,1]).tolist() if distances else [],
                                "observations":len(distances)}
    receipt(out/"observability.json",{"frames":total,"fitting":fitting,"geometry":distribution,
        "source_annotations":{s:file_sha256(out/"annotations"/f"{s}.json") for s in cards}})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("shard",type=int)
    args=p.parse_args()
    if args.shard==-1:
        plan=read_json(SPEC)
        if (args.out/"protocol.sha256").exists() and sealed(args.out/"protocol.json")!=plan:
            raise ValueError("Protocol changed after sealing")
        receipt(args.out/"protocol.json",plan)
    elif args.shard==-2:
        summarize(args.root,args.out)
    else:
        shard(args.root,args.out,args.shard,4)
