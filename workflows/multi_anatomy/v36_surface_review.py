"""Reuse static measured-cloud and calibrated B-mode panels for selected outcomes."""

import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .stage1_landmark_v6_data import sealed
from .stage1_landmark_v29_evaluate import reference
from .v36_surface import A3,V17,a2,existing,public_pose

BLUE="#247184"
ORANGE="#d57825"
GREEN="#157647"


def selections(rows):
    def connect(r):
        return r["B1_state"]=="connected"
    def close(r):
        return r["G0_state"]=="connected"
    predicates=(
        ("same_connection",lambda r:r["category"]=="same" and connect(r)),
        ("adjacent_separation",lambda r:r["category"]=="adjacent" and r["B1_state"]=="no supported path"),
        ("missing_surface",lambda r:r["category"]=="same" and r["B1_state"]=="unknown" and r["availability"]!="unmapped endpoint"),
        ("false_connection",lambda r:r["category"]=="adjacent" and connect(r)),
        ("incremental_example",lambda r:close(r)!=(r["category"]=="same") and (
            r["category"]=="same" and connect(r) or r["category"]=="adjacent" and r["B1_state"]=="no supported path")),
        ("unchanged_example",lambda r:r["category"]=="same" and close(r) and connect(r)),
    )
    used=set()
    for label,condition in predicates:
        eligible=[r for r in rows if r["category"] in ("same","adjacent") and condition(r)]
        ordered=sorted(eligible,key=lambda r:(r["route"]!="E0",not r["in_matched"],
                          (r["case"],r["i"],r["j"]) in used,r["center_mm"],r["pair"]))
        if ordered:
            chosen=ordered[0]
            used.add((chosen["case"],chosen["i"],chosen["j"]))
            yield label,chosen
        else:
            yield label,None


def cloud(ax,xyz,member,i,j,path,u,v,owners=None):
    region=(member==i)|(member==j)
    center=np.median(xyz[region],axis=0)
    near=np.linalg.norm(xyz-center,axis=1)<55
    ax.scatter(xyz[near,u],xyz[near,v],s=1,color="#bbc3c5",rasterized=True,label="measured")
    for k,col in ((i,BLUE),(j,ORANGE)):
        take=(member==k)
        ax.scatter(xyz[take,u],xyz[take,v],s=4,color=col,label=f"cluster {k}")
    if len(path):
        q=xyz[path]
        ax.plot(q[:,u],q[:,v],"-o",lw=1.2,ms=3,color=GREEN,label="measured path")
    if owners is not None:
        for a in sorted(set(owners[region].tolist())-{0}):
            q=xyz[region&(owners==a)]
            ax.scatter(q[:,u],q[:,v],s=10,facecolors="none",edgecolors=f"C{a+1}",label=f"reference owner {a}")
    dims=("longitudinal x","lateral y","depth z")
    ax.set(xlabel=dims[u]+" (mm)",ylabel=dims[v]+" (mm)",aspect="equal")
    ax.legend(fontsize=7,loc="best")


def render(root,work,out,rows,cfg,actor_dir):
    folder=out/"examples"
    folder.mkdir(exist_ok=True)
    dataset=sealed(root/A3/"dataset.json")
    manifest=[]
    for label,r in selections(rows):
        if r is None:
            manifest.append(dict(example=label,status="No qualified example"))
            continue
        case,route,i,j=(r[k] for k in ("case","route","i","j"))
        card=sealed(actor_dir/"actor"/f"{case}.json")
        pair=next(z for z in card["pairs"][route] if (z["i"],z["j"])==(i,j))
        pose,_=public_pose(root,case,dataset)
        base,_,_,e0,_=existing(root,work,case,pose)
        source=e0 if route=="E0" else a2(work,case,base,pose)[0]
        raw,xyz,index,frame,_,member=source
        arm=pair["arms"]["B1"]
        path=arm["path"]
        hits=np.asarray(arm["witness_hits"],int)
        images=np.load(root/A3/"supervision"/case/"images.npy",mmap_mode="r")
        point_ids=np.flatnonzero(np.isin(member[index],(i,j)))
        using=hits if len(hits) else point_ids
        f,n=np.unique(frame[using],return_counts=True)
        picks=f[np.argsort(-n)[:2]]
        fig,axes=plt.subplots(2,2,figsize=(9,7),constrained_layout=True)
        cloud(axes[0,0],xyz,member,i,j,path,0,1)
        cloud(axes[0,1],xyz,member,i,j,path,0,2)
        for ax,k in zip(axes[1],picks):
            im=np.asarray(images[k]).squeeze()
            ax.imshow(im,cmap="gray",vmin=0,vmax=max(.001,float(np.quantile(im,.99))))
            active=using[frame[using]==k]
            ax.scatter(raw["pixel_col"][active],raw["pixel_row"][active],s=10,
                       edgecolors=GREEN if len(hits) else BLUE,facecolors="none",linewidth=.7)
            examples="path echo hits" if len(hits) else "endpoint echoes"
            ax.set(title=f"Archived frame {pose['frame'][k]} · lane {pose['lane'][k]} · {examples}",
                   xlabel="image column",ylabel="image row")
        for ax in axes[1,len(picks):]:
            ax.set_axis_off()
        fig.suptitle(f"{case} · {route} · {i} / {j} · {arm['state']}")
        fig.savefig(folder/f"{label}_measured.png",dpi=125)
        plt.close(fig)
        truth,_=reference(root/V17,case)
        owner=truth["E0_reference_level"]
        fig,ax=plt.subplots(figsize=(6.4,4.2),constrained_layout=True)
        cloud(ax,base["xyz_mm"],base["membership"],i,j,path if route=="E0" else [],0,1,owner)
        fig.suptitle(f"Evaluator only · {case} · {r['category']} · owner {r['owner_i']} / {r['owner_j']}")
        fig.savefig(folder/f"{label}_evaluator.png",dpi=125)
        plt.close(fig)
        manifest.append(dict(example=label,status="rendered",case=case,route=route,i=i,j=j,
            b1_frames=arm["frames"],b1_lanes=arm["lanes"],b1_intermediate=arm["intermediates"],
            diagnostic_frames=" ".join(map(str,pose["frame"][picks])),
            measured_png=f"examples/{label}_measured.png",evaluator_png=f"examples/{label}_evaluator.png"))
    with (out/"EXAMPLES.csv").open("w",newline="") as f:
        c=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in manifest for k in r)),lineterminator="\n")
        c.writeheader()
        c.writerows(manifest)
