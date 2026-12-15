"""Audit archive plane coverage per E0 endpoint without adding graph edges."""

import argparse
import csv
from pathlib import Path
from time import perf_counter
import os

import numpy as np
from scipy.spatial import cKDTree

from run_stage1_confirmation import file_sha256
from .stage1_landmark_v6_data import check,sealed
from .stage1_landmark_v34_repair import read_map
from .stage1_landmark_v81_data import receipt
from .stage1_landmark_v92_evaluate import npz
from .v36_surface import A3,existing,public_pose


def group_rows(case,route,groups,match,frame,lane,echo_hash,raw_count,error):
    for group in groups:
        take=match==group
        yield dict(case=case,route=route,cluster=int(group),available=True,matched_echoes=int(take.sum()),
                   distinct_frames=len(set(frame[take].tolist())),distinct_lanes=len(set(lane[take].tolist())),
                   total_echoes=raw_count,max_pixel_reprojection_mm=error,source_hash=echo_hash)


def run(root,work,result,revision):
    start=perf_counter()
    a=sealed(result/"full/actor_seal.json")
    data=sealed(root/A3/"dataset.json")
    rows=[]
    for case in sorted(a):
        pose,source=public_pose(root,case,data)
        base,_,_,native,stamps=existing(root,work,case,pose)
        raw,xyz,fuse,frame,error,member=native
        groups=np.unique(member[(member>=0)&(base["part"]<3)])
        rows.extend(group_rows(case,"archived longitudinal raster",groups,member[fuse],raw["frame"],raw["lane"],
                               stamps["raw"],len(fuse),error))
        p=work/"sonogym-v34/observations"/case
        tree=cKDTree(xyz)
        for filename,tag in (("direct_public_echoes.npz","complementary"),("sweep_public_echoes.npz","robot-transverse")):
            path=p/filename
            if not path.is_file():
                rows.extend(dict(case=case,route=tag,cluster=int(g),available=False) for g in groups)
                continue
            card=sealed(path.with_suffix(".json"))
            check(path,card["arrays"])
            z=npz(path)
            q=z["arm"]==tag
            zz=z["xyz"][q]
            x=z["origin"][q]+(z["pixel_col"][q].astype(float)-75)[:,None]*.5*z["rotation"][q,:,0]
            x+=z["pixel_row"][q,None]*.5*z["rotation"][q,:,2]
            error=float(np.linalg.norm(x-zz,axis=1).max(initial=0))
            if error>.001:
                raise ValueError(f"Transverse provenance mismatch: {case} {tag}")
            distance,j=tree.query(zz,k=2)
            same=member[j[:,0]]==member[j[:,1]]
            valid=(distance[:,0]<=2)&(same|(distance[:,1]-distance[:,0]>=.25))
            rows.extend(group_rows(case,tag,groups,np.where(valid,member[j[:,0]],-1),z["frame"][q],z["lane"][q],
                                   card["arrays"],len(zz),error))
    p=result/"CLUSTER_PLANE_COVERAGE.csv"
    with p.open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    receipt(result/"coverage_execution.json",dict(revision=revision,job=os.getenv("SLURM_JOB_ID"),
            seconds=perf_counter()-start,rows=len(rows),sha256=file_sha256(p)))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for key in ("root","work","result"):
        p.add_argument(key,type=Path)
    p.add_argument("revision")
    args=p.parse_args()
    run(args.root,args.work,args.result,args.revision)
