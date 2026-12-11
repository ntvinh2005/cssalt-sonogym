"""Package a local replay from the sealed, exposed SonoGym archives."""

import argparse
from base64 import b64encode
from collections import defaultdict
import json
from pathlib import Path
from shutil import copyfile
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile

import numpy as np
from PIL import Image

from scan_calibration import calibration

from run_stage1_confirmation import file_sha256
from workflows.multi_anatomy.stage1_landmark_v6_data import check, fusion_membership, sealed
from workflows.multi_anatomy.stage1_landmark_v13_evaluate import maps
from workflows.multi_anatomy.stage1_landmark_v138_graph import cohorts, items
from workflows.multi_anatomy.stage1_landmark_v138_run import archived_actor, release
from workflows.multi_anatomy.stage1_landmark_v144 import ArchiveBank, VOXEL
from workflows.multi_anatomy.stage1_landmark_v151 import STAGES, load_stage
from workflows.multi_anatomy.stage1_landmark_v92_evaluate import npz
from workflows.multi_anatomy.stage1_multilane_actor import public_frames
from workflows.multi_anatomy.stage1_multilane_clouds import fuse

SOURCE = Path(__file__).resolve().parent
V141 = "stage1-model-b-v14-1-20261208"
V152 = "stage1-model-b-v15-2-20261209"
V155 = "stage1-model-b-v15-5-20261210"
SHEET_COLS = 8
SHEET_ROWS = 6
WIDTH, HEIGHT = 150, 200
SHEET_SIZE = SHEET_COLS * SHEET_ROWS

METHOD_TEXT = {
    "A1": ["J-Long + V14.1 A1", "Research configuration"],
    "R2": ["R2/G0", "Official retained method"],
    "H0": ["R2/H0", "Scientific reference"],
    "C1": ["C1/U3 · V15.2", "Experimental · 7 held-out cases"],
    "M0": ["M0 + S2 · V15.4", "Experimental · expanded candidate pool"],
}


def write(path, data, prefix=""):
    path.write_text(prefix+json.dumps(data,ensure_ascii=False,separators=(",",":"))+
                    (";\n" if prefix else "\n"),encoding="utf-8")


def packed(values, dtype):
    return b64encode(np.ascontiguousarray(values,dtype=dtype).tobytes()).decode("ascii")


def case_source(root, role, num, base, subject, row, scene, actors, saved, sources):
    folder=root/V141/num
    a1=folder/"actor"/f"{subject}.json"
    check(a1,sealed(folder/"actor_freeze.json")["actors"][subject])
    a1_config=sealed(a1)
    path=base/"graph"/subject/"prediction.npz"
    sources["J-Long"]=check(path,a1_config["prediction_sha256"])
    jl=npz(path)
    official_folder=release(root,"5a")/(num if role=="D28" else f"locked/{role}")
    official_actor=archived_actor(official_folder,subject)["R2"]["rules"]
    sources["R2-numbering"]=file_sha256(official_folder/"actor"/f"{subject}.json")
    sources["A1-numbering"]=file_sha256(a1)
    for prediction in (jl,actors["R2"]):
        np.testing.assert_array_equal(scene["xyz"],prediction["xyz_mm"])
        np.testing.assert_array_equal(scene["vertex_index"],prediction["vertex_index"])
    np.testing.assert_array_equal(scene["vertex_index"],saved["vertex_index"])
    np.testing.assert_array_equal(jl["membership"],saved["membership"])
    aligned = {"A1":(jl,a1_config["arms"]["A1"]["numbering"]),
               "R2":(actors["R2"],official_actor["S5-K50"]),"H0":(actors["R2"],official_actor["H0"])}
    out = {}
    for key,(pred,numbering) in aligned.items():
        out[key] = (maps(pred,numbering)[0],numbering["anchor"].get("anchor_xyz")
                    if numbering["anchor"]["valid"] else None)
    np.testing.assert_array_equal(out["R2"][0],saved["R2"])
    extra = {
        "C1":(root/V152/"review"/"maps"/"measured"/f"{subject}.npz","B2_U3_5","B0"),
        "M0":(root/V155/"maps"/num/f"{subject}_archived_emissions.npz","archived_M0_S2","A1"),
    }
    for key,(p,layer,base_layer) in extra.items():
        if (key=="C1" and num!="fold-1") or not p.is_file():
            continue
        example=npz(p)
        if layer not in example:
            continue
        for field in ("xyz_mm","vertex_index","membership"):
            np.testing.assert_array_equal(example[field],jl[field])
        np.testing.assert_array_equal(example[base_layer],out["A1"][0])
        out[key]=(example[layer],None)
        sources[key]=file_sha256(p)
    return {"J-Long":jl,"R2":actors["R2"]},out


def acquisition(bank, folder):
    frames, lanes = [], []
    tile = Image.new("L",(WIDTH*SHEET_COLS,HEIGHT*SHEET_ROWS))
    raw=bank.raw
    if np.any(np.diff(raw["frame"])<0):
        raise ValueError("Model A returns are not in archived acquisition order")
    valid = {q["frame_sequence"]:v for v,q in bank.commands.items() if q["valid"]}
    frame_to_index={}
    projection_max=0.
    for meta,img,obs in public_frames(bank.public):
        if "lane_id" not in meta:
            continue
        fid=meta["frame_sequence"]
        lane=meta["lane_id"]
        station=valid[fid]
        if station!=meta["raster_waypoint_id"] or lane!=bank.commands[station]["lane"]:
            raise ValueError("Station, lane and synchronized pose disagree")
        if meta["pixel_resolution_mm"] != .5:
            raise ValueError("Unrecognized raster calibration")
        fi=len(frames)
        frame_to_index[fid]=fi
        offset=fi%SHEET_SIZE
        pictures=np.rint(np.clip(img,0.,16.)*(255./16.)).astype(np.uint8)
        tile.paste(Image.fromarray(pictures),((offset%SHEET_COLS)*WIDTH,(offset//SHEET_COLS)*HEIGHT))
        if offset==SHEET_SIZE-1 or len(frames)+1==len(valid):
            tile.save(folder/f"scan-{fi//SHEET_SIZE}.webp",lossless=True,method=0)
            tile=Image.new("L",tile.size)
        lo,hi=np.searchsorted(raw["frame"],[fid,fid+1])
        if hi>lo:
            sample=obs.interface_points_mm(raw["pixel_col"][lo:hi].astype(int),raw["pixel_row"][lo:hi].astype(int))
            projection_max=max(projection_max,float(np.linalg.norm(sample-raw["xyz_mm"][lo:hi],axis=1).max()))
            if not np.all(raw["lane"][lo:hi]==lane):
                raise ValueError("Raw Model A lane does not match synchronized frame")
        plane=obs.interface_points_mm([0,WIDTH-1,WIDTH-1,0],[0,0,HEIGHT-1,HEIGHT-1])
        frames.append({"sequence":fid,"station":station,"lane":lane,"time":obs.simulation_time_s,
                       "contact":obs.contact_mm,"plane":plane.tolist(),"start":int(lo),"end":int(hi)})
        if not lanes or lanes[-1]["lane"]!=lane:
            lanes.append({"lane":lane,"from":fi,"through":fi})
        else:
            lanes[-1]["through"]=fi
    if len(frames)!=len(valid) or set(raw["frame"])-set(frame_to_index):
        raise ValueError("Incomplete synchronized frame export")
    if projection_max>.001:
        raise ValueError("Archived Model A pixels do not reproduce the measured positions")
    return frames,lanes,projection_max


def case(root, viewer, row, scene, actors, subject, stage, state, old):
    role,base,split,_,_,_,_,_=state
    saved=npz(split/"S2"/"evaluator"/f"{subject}.npz")
    checks={
        "Model-A":row["Model_A"]["checkpoint_sha256"],
        "raw":file_sha256(Path(row["actor"])/"A_raw.npz"),
        "fused":row["cloud_sha256"],
        "frames":row["acquisition_receipt"]["public_frames_sha256"],
        "ultrasound":row["acquisition_receipt"]["public_ultrasound_sha256"],
        "point-evaluation":file_sha256(split/"S2"/"evaluator"/f"{subject}.npz"),
    }
    representations,variants=case_source(root,role,stage,base,subject,row,scene,actors,saved,checks)
    bank=ArchiveBank(row)
    np.testing.assert_array_equal(bank.full["xyz_mm"],scene["xyz"])
    raw=bank.raw
    restored=fuse(raw,VOXEL)
    for field in bank.full:
        np.testing.assert_array_equal(bank.full[field],restored[field])
    visits=fusion_membership(raw,bank.full,VOXEL)
    pair_path=Path(row["raw_to_fused_path"])
    checks["provenance"]=check(pair_path,row["raw_to_fused_sha256"])
    pair=npz(pair_path)
    if "map" in pair:
        np.testing.assert_array_equal(visits,pair["map"])
    elif "raw_to_fused" in pair:
        np.testing.assert_array_equal(visits,pair["raw_to_fused"])
    else:
        raise ValueError(f"Unrecognized correspondence structure {pair.keys()}")
    folder=viewer/"cases"/subject
    folder.mkdir(parents=True,exist_ok=True)
    frames,lanes,projection_max=acquisition(bank,folder)
    target=saved["target"]
    owner=saved["owner"]
    details={}
    for method,(values,anchor) in variants.items():
        info={"correct":int(np.sum(target&(values==owner))),"qualified":int(target.sum()),
              "assigned":int(np.sum(target&(values>0)))}
        if method=="A1" and info["correct"]!=old["original"]["score"]["domains"]["target_semantic"]["correct"]:
            raise ValueError(f"{subject}: numbering counts changed")
        details[method]={**info,"anchor":anchor,"values":packed(values,"u1"),
                         "representation":"R2" if method in ("R2","H0") else "J-Long"}
    if subject=="s1391" and details["C1"]["correct"]!=884:
        raise ValueError("s1391 C1/U3 recovery must be 884")
    if subject=="s1233" and details["M0"]["correct"]!=844:
        raise ValueError("s1233 M0 and S2 recovery must be 844")
    data={"id":subject,"cohort":role,"stage":stage,"frames":frames,"lanes":lanes,"columns":SHEET_COLS,
          "perSheet":SHEET_SIZE,"pointCount":len(scene["xyz"]),"rawCount":len(raw["frame"]),
          "xyz":packed(scene["xyz"],"<f4"),"vertex":packed(scene["vertex_index"],"<u4"),
          "rawXYZ":packed(raw["xyz_mm"],"<f4"),"rawRow":packed(raw["pixel_row"],"<u2"),
          "rawCol":packed(raw["pixel_col"],"<u2"),"rawScore":packed(raw["score"],"<f4"),
          "rawVoxel":packed(visits,"<u4"),
          "representations":{k:{"membership":packed(v["membership"],"<i4"),"semantic":packed(v["semantic"],"u1")}
                             for k,v in representations.items()},
          "methods":details}
    write(folder/"case.js",data,"window.SONO_CASE=")
    safe_owner=np.where(target,owner,0)
    write(folder/"evaluation.js",{"id":subject,"owner":packed(safe_owner,"u1")},"window.SONO_EVALUATION=")
    compact={k:{a:v[a] for a in ("correct","qualified","assigned")} for k,v in details.items()}
    summary={"id":subject,"cohort":role,"frames":len(frames),"lanes":len(lanes),"raw":len(raw["frame"]),
             "points":len(scene["xyz"]),"methods":compact,"projection_max_mm":projection_max,"sha256":checks}
    write(folder/"provenance.json",summary)
    print(stage,subject,len(frames),len(raw["frame"]),len(scene["xyz"]),round(projection_max,6),flush=True)
    return summary


def export(root,out,shard,shards,only=None):
    viewer=out/"viewer"
    archive,inventory,groups=cohorts(root)
    allowed=[s for group in groups.values() for s in group]
    selected=set(allowed[shard::shards]) if only is None else {only}
    if not selected<=set(allowed):
        raise PermissionError("Replay scope is limited to the 44 exposed anatomies")
    for stage in STAGES:
        state=load_stage(root,stage)
        role=state[0]
        subjects=set(state[4]["validation"])&selected
        if not subjects:
            continue
        test=sealed(root/V155/"evaluation"/f"{stage}.json")
        for subject,row,scene,actors,_ in items(root,archive,role,subjects):
            case(root,viewer,row,scene,actors,subject,stage,state,test[subject])


def assemble(root, out):
    viewer=out/"viewer"
    cases=[json.loads(p.read_text()) for p in sorted(viewer.glob("cases/*/provenance.json"))]
    cohort_counts=defaultdict(int)
    totals=defaultdict(int)
    for row in cases:
        cohort_counts[row["cohort"]]+=1
        for method,data in row["methods"].items():
            totals[row["cohort"],method]+=data["correct"]
            totals[row["cohort"],method,"q"]+=data["qualified"]
    if dict(cohort_counts)!={"D28":28,"calibration":4,"retrospective":12}:
        raise ValueError(f"Missing archive cases {dict(cohort_counts)}")
    frames=sum(row["frames"] for row in cases)
    if frames!=37405 or any(not {"A1","R2","H0"}<=row["methods"].keys() for row in cases):
        raise ValueError("Archived acquisition and required method coverage must be exact")
    for a,n,den in (("D28",30353,34023),("calibration",5928,6268),("retrospective",11609,14083)):
        if (totals[a,"A1"],totals[a,"A1","q"])!=(n,den):
            raise ValueError("A1 cohort counts disagree")
    if [totals[a,"R2"] for a in ("D28","retrospective")]!=[28358,11633]:
        raise ValueError("R2/G0 cohort counts disagree")
    if sum("C1" in c["methods"] for c in cases)!=7 or sum(c["methods"].get("C1",{}).get("correct",0) for c in cases)!=7979:
        raise ValueError("C1/U3 held results disagree")
    for name in ("index.html","viewer.css","viewer.js","fusion.js","scan-display.js","START_HERE.md","DISPLAY_AUDIT.md"):
        copyfile(SOURCE/name,viewer/name)
    isaac=viewer/"isaac-sim"
    if isaac.is_dir():
        copyfile(SOURCE/"ISAAC_START_HERE.md",isaac/"START_HERE.md")
    index=[{k:v for k,v in row.items() if k not in ("sha256","projection_max_mm")} for row in cases]
    write(viewer/"index-data.js",{"cases":index,"methods":METHOD_TEXT,"frameCount":frames},"window.SONO_INDEX=")
    write(viewer/"audit.json",{"cases":cases,"valid_raster_frames":frames,"cohorts":dict(cohort_counts),
          "totals":[[list(k),v] for k,v in totals.items()],
          "max_projection_check_mm":max(c["projection_max_mm"] for c in cases)})
    calibration(root,viewer)
    print("Assembled",len(cases),"cases and",frames,"frames",flush=True)


def package(out, isaac_only=False):
    viewer=out/"viewer"
    folder=viewer/"isaac-sim" if isaac_only else viewer
    sources={p.relative_to(folder).as_posix():p for p in folder.rglob("*") if p.is_file() and p.name!="SHA256SUMS"}
    if isaac_only:
        if len(list(folder.glob("*.usd")))!=44:
            raise ValueError("The Isaac Sim archive requires all 44 scenes")
    else:
        for name in ("export.py","export.sbatch","export_usd.py","usd.sbatch","viewer.css",
                     "viewer.js","index.html","fusion.js","scan-display.js","scan_calibration.py","verify_scan.js","verify_archive.py","check.mjs","ISAAC_START_HERE.md","START_HERE.md"):
            sources["reproduction/"+name]=SOURCE/name
    if not isaac_only and (out/"verification").is_dir():
        for item in sorted((out/"verification").iterdir()):
            if item.is_file() and item.suffix in (".png", ".json", ".log"):
                sources["verification/"+item.name]=item
    if (out/"verification.txt").exists():
        sources["verification.txt"]=out/"verification.txt"
    sums={name:file_sha256(path) for name,path in sorted(sources.items())}
    (folder/"SHA256SUMS").write_text("".join(f"{digest}  {name}\n" for name,digest in sums.items()))
    dest=out/("SONOGYM_ISAAC_SIM_REPLAY_44.zip" if isaac_only else "SONOGYM_PIPELINE_REPLAY_44.zip")
    pending=dest.with_suffix(".pending.zip")
    with ZipFile(pending,"w",ZIP_DEFLATED,compresslevel=3) as z:
        z.write(folder/"SHA256SUMS","SHA256SUMS")
        for name,path in sorted(sources.items()):
            z.write(path,name,compress_type=ZIP_STORED if path.suffix==".webp" else ZIP_DEFLATED)
    from hashlib import sha256
    with ZipFile(pending) as z:
        for name,want in sums.items():
            with z.open(name) as f:
                digest=sha256()
                for chunk in iter(lambda:f.read(1024*1024),b""):
                    digest.update(chunk)
                if digest.hexdigest()!=want:
                    raise ValueError(f"Archive verification failed for {name}")
    pending.replace(dest)
    dest.with_suffix(".zip.sha256").write_text(f"{file_sha256(dest)}  {dest.name}\n")
    print(dest, dest.stat().st_size,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("action",choices=("export","assemble","package","isaac-package"))
    p.add_argument("--shard",type=int,default=0)
    p.add_argument("--shards",type=int,default=1)
    p.add_argument("--only")
    a=p.parse_args()
    if a.action=="export":
        export(a.root,a.out,a.shard,a.shards,a.only)
    elif a.action=="assemble":
        assemble(a.root,a.out)
    else:
        package(a.out,a.action=="isaac-package")
