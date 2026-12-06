"""Render prediction-blinded source panels for independent annotation review."""

import argparse
from pathlib import Path
from time import perf_counter

import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np

from run_stage1_confirmation import file_sha256
from .stage1_landmark_v51_data import sample_panel
from .stage1_landmark_v6_data import check, sealed
from .stage1_landmark_v81_data import receipt
from .stage1_multilane_clouds import read_cloud


def review_panels(data, historical, v5, sessions, remaining=False):
    output = data/"privileged"/("review_remaining" if remaining else "review_panels")
    output.mkdir(parents=True,exist_ok=True)
    inv = sealed(data/"anatomy_inventory.json")["anatomies"]
    hist = sealed(v5/"inventory.json")["anatomies"]
    ancestry = sealed(historical/"model_a_dependencies.json")["sessions"]
    for case in sessions:
        start = perf_counter()
        path = data/"privileged/references"/f"{case}.npz"
        row = sealed(path.with_suffix(".json"))
        check(path,row["references_sha256"])
        role = row["role"]
        if role not in ("training","calibration","new_training","historical_validation"):
            raise ValueError(f"Case outside development review: {case}")
        if case in hist:
            assets = {Path(p).name:Path(p) for p in hist[case]["assets"]}
            ct,sim = map(nib.load,(assets["ct.nii.gz"],assets["combined_label_map.nii.gz"]))
            sub = nib.load(historical/"ct_semantic"/f"{case}.nii.gz")
            public = Path(ancestry[case]["inference_public"])
        else:
            ct = nib.load(inv[case]["crop"]["native_ct"])
            sim = nib.load(inv[case]["processed_labels"])
            sub = nib.load(data/"privileged/ct_semantic"/f"{case}.nii.gz")
            public = data/"acquisitions"/f"{case}_raster"/"public"
        cloud=read_cloud(Path(row["actor"])/"A_fused.npz")
        with np.load(path,allow_pickle=False) as z:
            arrays = dict(z)
        with np.load(public/"ultrasound.npz",allow_pickle=False) as z:
            images=z["ultrasound"]
        ds = []
        rng = np.random.default_rng(680+int(case[1:]))
        for part in (0,1,2,3):
            known = np.flatnonzero((arrays["semantic"]==part)&(arrays["r2_index"]>=0)&(arrays["owner_level"]>0))
            if len(known):
                ds.append(("automatic",part,int(rng.choice(known))))
            possible = np.flatnonzero(arrays.get("proposed_part",np.full(len(cloud["xyz_mm"]),-1))==part)
            if len(possible):
                ds.extend(("boundary_candidate",part,int(i)) for i in rng.choice(possible,size=min(2,len(possible)),replace=False))
        for reason in (3,8,9):
            at=np.flatnonzero((arrays["unresolved_reason"]==reason)&(arrays["r2_index"]>=0))
            if len(at):
                ds.append(("unresolved",-1,int(rng.choice(at))))
        if remaining:
            archived=sealed(data/"privileged/review_panels"/f"{case}.json")
            excluded={r["vertex"] for r in archived["candidates"].values()}
            ds=[("boundary_candidate",int(part),i) for i,part in enumerate(arrays["proposed_part"])
                if part>=0 and i not in excluded]
        ctdata=np.asarray(ct.dataobj)
        subdata=np.asarray(sub.dataobj,dtype=np.uint8)
        for first in range(0,len(ds),14):
            batch=ds[first:first+14]
            stem=f"{case}-{first//14:02d}" if remaining else case
            fig,axes=plt.subplots(len(batch),5,figsize=(13,2.2*len(batch)),squeeze=False,layout="constrained")
            candidates={}
            for j,((kind,part,i),axes_row) in enumerate(zip(batch,axes),first):
                name=f"{case}-{j:02d}"
                point={"id":name,"index":i,"ijk":arrays["owner_ijk"][i],"native":"source",
                       "level":int(arrays["owner_level"][i]),"patch_indices":[i]}
                sample_panel(ct,sub,sim,ctdata,subdata,cloud,images,point,axes_row)
                axes_row[0].set_title(name,fontsize=9)
                candidates[name]={"vertex":i,"sampling_stratum":kind,"proposed_part":part,
                                  "source_frame":int(cloud["frame"][i]),"source_lane":int(cloud["lane"][i]),
                                  "owner_level":int(arrays["owner_level"][i]),"processed_ijk":point["ijk"]}
            png=output/f"{stem}.png"
            fig.savefig(png,dpi=130)
            plt.close(fig)
            receipt(output/f"{stem}.json",{"anatomy":case,"candidates":candidates,"png_sha256":file_sha256(png),
                                           "prediction_blinded":True,"render_seconds_since_case_start":perf_counter()-start})
        print(case,len(ds),round(perf_counter()-start,2),flush=True)



if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("data","source","v5"):
        p.add_argument(k,type=Path)
    p.add_argument("cases",nargs="+")
    p.add_argument("--remaining",action="store_true")
    a=p.parse_args()
    review_panels(a.data,a.source,a.v5,a.cases,a.remaining)
