"""Summarize supervision diversity and create evidence for offline review."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import nibabel as nib
import numpy as np

from run_stage1_confirmation import file_sha256, read_json, validate_seal, write_json, write_seal
from .stage1_landmark_v2_data import grouped_rows
from .stage1_landmark_v5_data import PROTOCOL, sample_semantic
from .stage1_multilane_clouds import read_cloud

COLORS = ["#42a5e8","#fc973b","#51b668","#a46add","#aeb7c1"]
HEX = ListedColormap(["#222a30",*COLORS])
NATIVE = ListedColormap(["black","#aeb7c1","#aeb7c1","#aeb7c1","#51b668","#42a5e8","#fc973b","#aeb7c1"])


def quality_figures(source,out,study):
    labels = study["classes"]
    cases = list(study["sessions"])
    data = [study["sessions"][case] for case in cases]
    counts = np.array([[a["counts"]["fused"][str(c)]["points"] for c in range(5)] for a in data])
    fig,(ax,dens) = plt.subplots(2,1,figsize=(11,9),layout="constrained")
    x = np.arange(len(cases))
    for c,name in enumerate(labels):
        ax.bar(x,counts[:,c],bottom=counts[:,:c].sum(1),color=COLORS[c],label=name)
    ax.plot(x,[a["counts"]["fused"]["vertices"] for a in data],c="k",marker=".",label="All measured vertices")
    ax.set(ylabel="Fused measured points",xticks=x,xticklabels=cases,title="Provisional CT-transferred labels")
    ax.legend(ncol=3,fontsize=9)
    for j,r in enumerate((4,8,16)):
        q = [a["counts"]["fused"]["all_points_neighbors"][str(r)] for a in data]
        v = np.array(q)
        dens.errorbar(x+(j-1)*.13,v[:,1],yerr=[v[:,1]-v[:,0],v[:,2]-v[:,1]],marker=".",label=f"{r} mm")
    dens.set(yscale="log",xticks=x,xticklabels=cases,ylabel="Measured neighbors",
             title="Neighborhood count median and 10th–90th percentiles")
    dens.legend()
    fig.savefig(out/"distribution.png",dpi=140)
    plt.close(fig)

    manifest = read_json(source/"model_a_dependencies.json")["sessions"]
    receipts=[]
    for session,a in study["sessions"].items():
        cloud=read_cloud(source/"actor"/session/"A_fused.npz")
        with np.load(out/"labels"/f"{session}.npz",allow_pickle=False) as payload:
            semantic,quality,owner=(payload[key] for key in ("fused_label","fused_quality","fused_owner_ijk"))
        ct_sources=study["anatomies"][a["anatomy"]]["assets"]
        ct_path, mask_path = (next(p for p in ct_sources if p.endswith(name)) for name in ("/ct.nii.gz","/combined_label_map.nii.gz"))
        native,sim=nib.load(ct_path),nib.load(mask_path)
        seg=nib.load(source/"ct_semantic"/f"{a['anatomy']}.nii.gz")
        ct=np.asarray(native.dataobj)
        seg_volume=np.asarray(seg.dataobj,dtype=np.uint8)
        public=Path(manifest[session]["inference_public"])
        with np.load(public/"ultrasound.npz",allow_pickle=False) as z:
            ultrasound=z["ultrasound"]
        fig, axes = plt.subplots(5,5,figsize=(13,11),layout="constrained")
        for cls in range(5):
            for ax in axes[cls]: ax.set_axis_off()
            candidates=np.flatnonzero(semantic==cls)
            if not len(candidates):
                axes[cls,0].set_title(labels[cls]+" · no points")
                continue
            desired=np.min(np.unique(quality[candidates]))
            if 5 in quality[candidates]:
                desired=5
            picks=candidates[quality[candidates]==desired]
            # Keep selection deterministic and independent of V5 inference.
            point=int(picks[len(picks)//2])
            frame=int(cloud["frame"][point])
            ras = nib.affines.apply_affine(sim.affine,owner[point])
            center = np.rint(nib.affines.apply_affine(np.linalg.inv(native.affine),ras)).astype(int)
            if np.any(center<0) or np.any(center>=ct.shape):
                raise ValueError("Anchor is outside native CT")
            receipts.append({"anatomy":a["anatomy"],"session":session,"class":labels[cls],"index":point,
                             "quality":int(quality[point]),"frame":frame,"RAS_mm":ras.tolist()})
            for axis in range(3):
                plane_axes=[i for i in range(3) if i!=axis]
                ranges=[np.arange(max(0,center[k]-31),min(ct.shape[k],center[k]+32)) for k in plane_axes]
                grid=np.meshgrid(*ranges,indexing="ij")
                idx=np.empty((grid[0].size,3),int)
                idx[:,axis]=center[axis]
                for j,k in enumerate(plane_axes):idx[:,k]=grid[j].ravel()
                img=ct[tuple(idx.T)].reshape(grid[0].shape)
                mask=sample_semantic(idx,native.affine,seg_volume,np.linalg.inv(seg.affine)).reshape(img.shape)
                ax=axes[cls,axis]
                ax.imshow(img.T,cmap="gray",origin="lower",vmin=-150,vmax=800)
                ax.imshow(np.ma.masked_equal(mask.T,0),cmap=NATIVE,vmin=0,vmax=7,alpha=.32,origin="lower")
                ax.scatter(center[plane_axes[0]]-ranges[0][0],center[plane_axes[1]]-ranges[1][0],
                           c="white",s=65,marker="+")
                ax.set_title(f"{labels[cls]} · {('sagittal','coronal','axial')[axis]}",fontsize=8)
            image=ultrasound[frame].squeeze()
            axes[cls,3].imshow(image,cmap="gray",origin="upper")
            axes[cls,3].scatter(cloud["pixel_col"][point],cloud["pixel_row"][point],c=COLORS[cls],marker="+",s=60)
            axes[cls,3].set_title(f"Archived B-mode · frame {frame}",fontsize=8)
            xyz=cloud["xyz_mm"]-cloud["xyz_mm"][point]
            take=np.linalg.norm(xyz,axis=1)<23
            color=np.array(["#454e57",*COLORS])[semantic[take]+1]
            axes[cls,4].scatter(xyz[take,1],-xyz[take,0],c=color,s=3)
            axes[cls,4].scatter(0,0,c="black",s=45,marker="+")
            axes[cls,4].set_aspect("equal")
            axes[cls,4].set_title("Measured patch · posterior view",fontsize=8)
        fig.suptitle(f"{session} · offline CT, archived B-mode and measured points")
        fig.savefig(out/f"{session}_labels.png",dpi=125)
        plt.close(fig)
    write_json(out/"inspection_samples.json",receipts)


def gate(out,review):
    validate_seal(out/"inventory.json")
    cfg, data = read_json(PROTOCOL),read_json(out/"inventory.json")
    if data["protocol_sha256"] != file_sha256(PROTOCOL):
        raise ValueError("Transfer protocol changed after the audit")
    if review["inventory_sha256"] != file_sha256(out/"inventory.json"):
        raise ValueError("Review does not refer to the frozen inventory")
    ready={}
    for i,name in enumerate(data["classes"]):
        stats = {}
        support = {}
        for role in data["partition"]:
            sessions=[a for a in data["sessions"].values() if a["role"]==role]
            support[role]=sorted({a["anatomy"] for a in sessions if
                      a["counts"]["fused"][str(i)]["points"] >= cfg["minimum_fused_points_per_anatomy"] and
                      a["counts"]["fused"][str(i)]["frames"] >= cfg["minimum_frames_per_anatomy"]})
            stats[role] = {"raw":sum(a["counts"]["raw"][str(i)]["points"] for a in sessions),
                           "fused":sum(a["counts"]["fused"][str(i)]["points"] for a in sessions),
                           "populated_anatomies":sorted({a["anatomy"] for a in sessions if a["counts"]["fused"][str(i)]["points"]}),
                           "qualifying_anatomies":support[role],
                           "uncertain_fused":sum(a["counts"]["fused"][str(i)]["ambiguous"] for a in sessions)}
        fit = [s for s in data["sessions"].values() if s["role"]=="training"]
        caps = [a["cap_concordance"].get(str(i),{}) for a in fit]
        checked = sum(c.get("overlap",0) for c in caps)
        correct = sum(c.get("agree",0) for c in caps)
        concordance = correct/checked if checked else None
        witnesses = sum(c.get("overlap",0)>=cfg["minimum_reviewed_cap_overlap_per_anatomy"] for c in caps)
        good_quality = review["eligible_automatic"][name] and (i==3 or i==4 or
                        (witnesses >= cfg["minimum_cap_overlap_fitting_anatomies"] and
                         concordance is not None and concordance >= cfg["minimum_cap_agreement"]))
        if not good_quality:
            status = "LABEL QUALITY BLOCKED"
        elif len(support["training"]) < cfg["minimum_fitting_anatomies"]:
            status = "UNDERREPRESENTED" if support["training"] else "INSUFFICIENT OBSERVATION"
        elif len(support["calibration"]) < cfg["minimum_calibration_anatomies"]:
            status = "CALIBRATION BLOCKED"
        else:
            status = "READY FOR PILOT"
        ready[name]={"status":status,"counts":stats,"fitting_cap_concordance":concordance,
                     "fitting_cap_agreement":correct,"fitting_cap_overlap":checked,
                     "fitting_anatomies_with_cap_overlap":witnesses,"review_note":review["notes"][name]}
    rows = read_json(out/"distribution.json")
    side_level = {}
    for name in ("TP","SAP"):
        side_level[name] = {}
        for role in data["partition"]:
            subset=[r for r in rows if r["class"]==name and r["role"]==role and r["representation"]=="fused" and r["points"]]
            side_level[name][role]={f"{l}_{s}":{"anatomies":sorted({r["anatomy"] for r in subset if r["level"]==l and r["side"]==s}),
                                               "points":sum(r["points"] for r in subset if r["level"]==l and r["side"]==s)}
                                     for l in ("L1","L2","L3","L4","L5") for s in ("L","R")}
    outcome={"protocol_sha256":file_sha256(PROTOCOL),"inventory_sha256":file_sha256(out/"inventory.json"),
             "class_readiness":ready,"side_level":side_level,"review":review,
             "trainable_classes":[c for c in data["classes"] if ready[c]["status"]=="READY FOR PILOT"]}
    write_json(out/"readiness.json",outcome)
    write_seal(out/"readiness.json")
    print(json.dumps({c:(q["status"],q["fitting_cap_agreement"],q["fitting_cap_overlap"]) for c,q in ready.items()}))


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("source",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--review",type=Path)
    a=p.parse_args()
    if a.review:
        gate(a.out,read_json(a.review))
    else:
        validate_seal(a.out/"inventory.json")
        quality_figures(a.source,a.out,read_json(a.out/"inventory.json"))
