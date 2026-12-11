"""Verify the original ray-to-image supervision on the exposed raster archive."""

from pathlib import Path
from time import perf_counter

import nibabel as nib
import numpy as np
import yaml

from run_stage1_confirmation import file_sha256, read_json, read_jsonl
from .stage1_landmark_v6_data import check,sealed
from .stage1_landmark_v81_data import receipt
from .stage1_landmark_v11_data import actor,sources
from .stage1_landmark_v138_graph import cohorts
from .stage1_landmark_v144 import ArchiveBank
from .stage1_landmark_v150 import chart_sources,pose_check
from .stage1_learned_labels import BASELINE,IGNORE,supervision
from .stage1_learned_surface import normalize
from .stage1_multilane_actor import public_frames
from .stage1_multilane_clouds import fuse,image_points,read_cloud,stack
from .stage1_multilane_evaluate import SOURCE_MAP,SPACING

SCAN="stage1-model-b-v16-1-20261210"
OBS="stage1-model-b-v15-0-20261209"
BASE="stage1-model-b-v16-4-20261211"
LANDMARK="stage1-3d-landmark-detection-20261204"
SPEC=Path("experiments/multi_anatomy/stage1_model_a_v2/protocol.json")
ARMS=("MA1","MA2","MA3")
STAGES=("fold-0","fold-1","fold-2","fold-3","historical")


def cases(root):
    _,original,groups=cohorts(root)
    ids={sid:role for role,group in groups.items() for sid in group}
    scan=sealed(root/SCAN/"scan_archive.json")
    assert set(ids)==set(scan) and len(ids)==44
    return ids,original,groups,scan


def source_case(root,sid,role):
    dev=root/"stage1-model-b-v10-1-20261207"
    source=root/"stage1-model-b-v11-1-20261207" if role=="retrospective" else dev
    return actor(source,sources(dev),sid)[0]


def grouped_splits(original,groups):
    result={}
    for stage in STAGES:
        if stage=="historical":
            pool, held=groups["D28"],groups["calibration"]+groups["retrospective"]
        else:
            fold=original["folds"][int(stage[-1])]
            pool,held=fold["fit"],fold["validation"]
        # Reserve two fitting-side anatomies for each independent decision.
        rng=np.random.default_rng(164021+STAGES.index(stage))
        ordered=rng.permutation(sorted(pool)).tolist()
        split={"fit":ordered[4:],"selection":ordered[:2],"calibration":ordered[2:4],"held":sorted(held)}
        if len(set().union(*map(set,split.values())))!=sum(map(len,split.values())):
            raise ValueError("Anatomy split overlap")
        result[stage]=split
    return result


def rows_for_case(root,out,sid,role,scan):
    started=perf_counter()
    dest=out/"supervision"/sid
    if (dest/"seal.sha256").is_file():
        seal=sealed(dest/"seal.json")
        for name,digest in seal["files"].items():
            check(dest/name,digest)
        return seal
    row=source_case(root,sid,role)
    bank=ArchiveBank(row)
    inventory=sealed(root/OBS/"observability"/sid/"inventory.json")
    assert str(bank.public)==scan["public"]==inventory["public"]
    paths=inventory["path_sha256"]
    label,_,transform,registration,_=chart_sources(root,sid,bank)
    capture=bank.public.parent
    private=capture/"privileged"
    for file,key in ((private/"raw_labels.npz","private_label_sha256"),
            (private/"annotations.jsonl","private_pose_sha256"),
            (bank.public/"ultrasound.npz","public_images_sha256"),(bank.public/"frames.jsonl","public_poses_sha256")):
        check(file,paths[key])
    check(transform.with_name("R1_raw.npz"),paths["reference_r1_sha256"])
    rays,echoes=(read_cloud(transform.with_name(f"{a}_raw.npz")) for a in ("R1","R2"))
    vol=np.asarray(nib.load(label).dataobj,dtype=np.uint8)
    rotation=np.asarray(registration["native_to_base_rotation"])
    offset=np.asarray(registration["native_to_base_translation_mm"])
    labels=np.load(private/"raw_labels.npz",allow_pickle=False)["raw_labels"]
    notes=read_jsonl(private/"annotations.jsonl")
    cfg=read_json(BASELINE)
    rules_path=Path(cfg["echo_rule_source"])
    rules=read_json(rules_path)
    bone=np.isin(np.arange(256),[int(k) for k,v in yaml.safe_load(SOURCE_MAP.read_text()).items() if int(v)==13])
    old=Path(row["actor"])
    stamp=sealed(old/"actor.json")
    check(old/"columns.npz",stamp["files"]["columns.npz"])
    with np.load(old/"columns.npz",allow_pickle=False) as data:
        archived={k:data[k] for k in data.files}
    frame_list=[]; images=[]; targets=[]; refs=[]; hashes=[]; origins=[]; axes=[]; lanes=[]; exact=[]
    ignored={}
    u,v=np.meshgrid((np.arange(150)-75)*.5,np.arange(200)*.5)
    for m,image,obs in public_frames(bank.public):
        fid=m["frame_sequence"]
        pose_check(m,notes[fid],obs,rotation,offset)
        if "lane_id" not in m:
            continue
        i=len(frame_list)
        assert int(archived["frame"][i])==fid and str(archived["image_sha256"][i])==m["frame_sha256"]
        basis=rotation.T@np.asarray(obs.rotation)
        origin=(np.asarray(obs.image_origin_mm)-offset)@rotation
        lattice=(origin+u[...,None]*basis[:,0]+v[...,None]*basis[:,2])/SPACING
        bound=np.array(vol.shape)-1
        inside=((lattice>=0)&(lattice<=bound)).all(2)
        index=np.clip(lattice,0,bound).astype(int)
        plane=labels[fid]
        agrees=vol[tuple(np.moveaxis(index,-1,0))]==plane
        hit=bone[plane]&inside
        r1=slice(*np.searchsorted(rays["frame"],[fid,fid+1]))
        # Search sorted receipts below when computing fixed-domain statistics.
        cols=np.flatnonzero(hit.any(0))
        np.testing.assert_array_equal(rays["pixel_col"][r1],cols)
        np.testing.assert_array_equal(rays["pixel_row"][r1],hit.argmax(0)[cols])
        r2=slice(*np.searchsorted(echoes["frame"],[fid,fid+1]))
        support=np.isin(np.arange(150),echoes["pixel_col"][r2])
        np.testing.assert_array_equal(echoes["pixel_row"][r2],hit.argmax(0)[support])
        target,reference,reason=supervision(image,hit,inside,agrees,support,rules,cfg["oracle_echo_match_depth_pixels"])
        for k,count in reason.items():
            ignored[k]=ignored.get(k,0)+count
        pred=archived["row"][i]; conf=archived["confidence"][i]; none=archived["none"][i]
        selected=np.flatnonzero((conf>=stamp["threshold"])&(conf>none))
        exact.append(image_points(obs,pred[selected],selected,conf[selected],m))
        frame_list.append(fid); images.append(image); targets.append(target); refs.append(reference)
        hashes.append(m["frame_sha256"]); origins.append(obs.image_origin_mm); axes.append(obs.rotation); lanes.append(m["lane_id"])
    assert len(frame_list)==inventory["valid_stations"]==len(archived["row"])
    raw=stack(exact)
    for k in raw:
        np.testing.assert_array_equal(raw[k],bank.raw[k])
    for k,values in fuse(raw,1.5).items():
        np.testing.assert_array_equal(values,bank.full[k])
    dest.mkdir(parents=True,exist_ok=True)
    # Mapped image arrays are normalized with the original F7 routine, in bounded batches.
    image_array=np.lib.format.open_memmap(dest/"images.npy",mode="w+",dtype="float16",shape=(len(images),1,200,150))
    for k in range(0,len(images),32):
        image_array[k:k+32]=normalize(np.stack(images[k:k+32])).numpy().astype("float16")
    image_array.flush()
    del image_array
    target=np.asarray(targets)
    np.savez_compressed(dest/"rays.npz",target=target,interface=refs,frame=frame_list,lane=lanes,
        image_sha256=hashes,origin=origins,basis=axes,baseline_row=archived["row"],
        baseline_confidence=archived["confidence"],baseline_none=archived["none"])
    candidates=[f for f in (root/LANDMARK/"model_a").glob("F*/frozen.json")
                if file_sha256(f)==stamp["model_seal_sha256"]]
    if len(candidates)!=1:
        raise ValueError(f"{sid}: unrecognized archived Model A checkpoint")
    ckpt=candidates[0]
    lineage=sealed(ckpt)
    assert lineage["checkpoint_sha256"]==row["Model_A"]["checkpoint_sha256"]
    check(ckpt.with_name("checkpoint.pt"),lineage["checkpoint_sha256"])
    seal={"anatomy":sid,"cohort":role,"public":str(bank.public),"cloud_archive":str(old),
        "baseline_threshold":stamp["threshold"],"baseline_checkpoint":lineage["checkpoint_sha256"],
        "baseline_fit":lineage["training_side"],"baseline_fold":lineage["fold"],
        "frames":len(target),"positive":int(((target>=0)&(target<200)).sum()),
        "none":int((target==200).sum()),"ignore":int((target==IGNORE).sum()),"ignored_reasons":ignored,
        "matched_echo_rays":len(echoes["xyz_mm"]),"geometric_rays":len(rays["xyz_mm"]),
        "source_hashes":{**paths,"r2_sha256":file_sha256(transform.with_name("R2_raw.npz")),
                         "echo_rules_sha256":file_sha256(rules_path),"reference_conversion_sha256":file_sha256(SOURCE_MAP)},
        "exact_baseline_raw_and_fused":True,"seconds":perf_counter()-started,
        "files":{name:file_sha256(dest/name) for name in ("images.npy","rays.npz")}}
    receipt(dest/"seal.json",seal)
    print("Verified raster and supervision",sid,seal["frames"],seal["positive"],seal["baseline_fold"],flush=True)
    return seal


def prepare(root,out,shard,workers):
    ids,original,groups,scan=cases(root)
    splits=grouped_splits(original,groups)
    for sid in sorted(ids)[shard::workers]:
        rows_for_case(root,out,sid,ids[sid],scan[sid])
    if workers==1:
        seal_data(root,out)


def seal_data(root,out):
    ids,original,groups,_=cases(root)
    rows={sid:sealed(out/"supervision"/sid/"seal.json") for sid in ids}
    receipt(out/"dataset.json",{"cases":rows,"splits":grouped_splits(original,groups),
        "protocol_sha256":file_sha256(SPEC),"frame_count":sum(v["frames"] for v in rows.values())})
