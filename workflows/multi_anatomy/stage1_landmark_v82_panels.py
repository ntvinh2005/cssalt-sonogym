"""Render sealed patch montages using source anatomy and archived ultrasound only."""

import argparse
from pathlib import Path
from time import perf_counter

import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import nibabel as nib
import numpy as np

from run_stage1_confirmation import file_sha256
from .stage1_landmark_v5_data import sample_semantic
from .stage1_landmark_v6_data import check, sealed
from .stage1_landmark_v81_data import receipt
from .stage1_landmark_v82 import PARTS, paths
from .stage1_multilane_clouds import read_cloud

PALETTE=ListedColormap(["black","#b5bfcd","#cfa570","#83dbeb","#57b64d","#2a76cb","#f98f2c","#d178c5"])


def rank(p):
    distance=p.get("adjacent_owner_distance_mm")
    priority=0 if p["part"] in (1,2) and distance is not None and distance<=8 else 1 if p["part"] in (1,2) else 2
    return (not p["review_only"],priority,-len(p["vertices"]),p["id"])


def plot_patch(axes, entry, ct, seg, sim, cloud, echo, images, z, grids, caption=None):
    at=np.asarray(entry["vertices"],int)
    xyz=cloud["xyz_mm"]
    points=nib.affines.apply_affine(np.linalg.solve(ct.affine,sim.affine),z["source_voxel"][at])
    center=np.rint(np.median(points,axis=0)).astype(int)
    inv=np.linalg.inv(seg.affine)
    tiers=z["tier"][at]
    colors=np.where(tiers==2,"#82ffff","#ffcf52")
    for axis, ax in enumerate(axes[:3]):
        dims=[i for i in range(3) if i!=axis]
        window=[np.arange(max(0,center[k]-19),min(ct.shape[k],center[k]+20)) for k in dims]
        mesh=np.meshgrid(*window,indexing="ij")
        ijk=np.empty((mesh[0].size,3),int)
        ijk[:,axis]=center[axis]
        ijk[:,dims]=np.column_stack([v.ravel() for v in mesh])
        shape=mesh[0].shape
        native=grids[0][tuple(ijk.T)].reshape(shape)
        sub=sample_semantic(ijk,ct.affine,grids[1],inv).reshape(shape)
        ax.imshow(native.T,cmap="gray",origin="lower",vmin=-120,vmax=950)
        ax.imshow(np.ma.masked_equal(sub.T,0),cmap=PALETTE,origin="lower",vmin=0,vmax=7,alpha=.35)
        xy=points[:,dims]-np.array([v[0] for v in window])
        mask=np.abs(points[:,axis]-center[axis])<=1.5/nib.affines.voxel_sizes(ct.affine)[axis]
        ax.scatter(*xy[mask].T,facecolors="none",edgecolors=colors[mask],s=17,linewidths=.75)
        ax.set(xlim=(-.5,shape[0]-.5),ylim=(-.5,shape[1]-.5))
        ax.set_title(("Sagittal","Coronal","Axial")[axis],fontsize=8)
    order=at[np.argsort(cloud["frame"][at],kind="stable")]
    chosen=np.unique(order[np.linspace(0,len(order)-1,min(len(order),2),dtype=int)])
    for i,ax in enumerate(axes[3:5]):
        if i>=len(chosen):
            continue
        v=chosen[i]; q=z["r2_index"][v]
        frame=int(cloud["frame"][v]); lane=int(cloud["lane"][v])
        col=int(cloud["pixel_col"][v]); depth=int(cloud["pixel_row"][v])
        ax.imshow(images[frame].squeeze(),cmap="gray")
        take=at[cloud["frame"][at]==frame]
        ax.scatter(cloud["pixel_col"][take],cloud["pixel_row"][take],s=13,facecolors="none",edgecolors="#ffcf52")
        ax.scatter(int(echo["pixel_col"][q]),int(echo["pixel_row"][q]),s=30,marker="+",c="#6dffe5")
        ax.set(xlim=(max(-.5,col-23),min(149.5,col+23)),ylim=(min(199.5,depth+22),max(-.5,depth-23)))
        ax.set_title(f"Echo {frame} · lane {lane}",fontsize=8)
    d=xyz-np.mean(xyz[at],axis=0)
    local=np.linalg.norm(d,axis=1)<=21
    for ax,name,xy in zip(axes[5:],("Posterior","Lateral","Oblique"),
                          (d[:,[1,0]],d[:,[2,0]],np.column_stack(((d[:,1]+d[:,2])/np.sqrt(2),d[:,0])))):
        ax.scatter(xy[local,0],-xy[local,1],s=1.5,c="#a3adb8",alpha=.45,rasterized=True)
        ax.scatter(xy[at,0],-xy[at,1],s=11,c="#bd4f12",rasterized=True)
        ax.set_aspect("equal")
        ax.set_title(name,fontsize=8)
    for ax in axes:
        ax.set_axis_off()
    if caption is None:
        name=PARTS[entry["part"]]; hand={0:"L",1:"R",2:"midline"}[entry["side"]]
        caption=f"{entry['id']} · L{32-entry['owner']} {name} {hand} · {len(at)} points"
    axes[0].set_ylabel(entry["id"])
    axes[5].text(.0,-.09,caption,
                 transform=axes[5].transAxes,fontsize=8,ha="left")
    return {"sample_vertices":chosen,"source_frames":np.unique(cloud["frame"][at]),
            "source_lanes":np.unique(cloud["lane"][at]),"fewer_view_points":int((tiers==1).sum()),
            "multi_view_points":int((tiers==2).sum())}


def render(base, out, sid, page_limit=None):
    start=perf_counter()
    row,ct_path,sim_path,seg_path,public,echo,_=paths(base,sid)
    path=out/"privileged/evidence"/f"{sid}.npz"
    audit=sealed(path.with_suffix(".json"))
    check(path,audit["evidence_sha256"])
    with np.load(path,allow_pickle=False) as f:
        z=dict(f)
    ct,sg,sim=map(nib.load,(ct_path,seg_path,sim_path))
    grids=(np.asarray(ct.dataobj),np.asarray(sg.dataobj,dtype=np.uint8))
    cloud=read_cloud(Path(row["actor"])/"A_fused.npz")
    r2=read_cloud(echo/"R2_raw.npz")
    with np.load(public/"ultrasound.npz",allow_pickle=False) as f:
        images=f["ultrasound"]
    dest=out/"privileged/panels"/sid
    dest.mkdir(parents=True,exist_ok=True)
    queue=sorted(audit["patches"],key=rank)
    stop=len(queue) if page_limit is None else min(len(queue),7*page_limit)
    for first in range(0,stop,7):
        rows=queue[first:first+7]
        fig,axs=plt.subplots(len(rows),8,figsize=(17,2.45*len(rows)),squeeze=False)
        fig.subplots_adjust(left=.02,right=.99,bottom=.04,top=.95,wspace=.06,hspace=.39)
        items={}
        for axes,q in zip(axs,rows):
            items[q["id"]]={**q,**plot_patch(axes,q,ct,sg,sim,cloud,r2,images,z,grids)}
        fig.suptitle(f"{sid} · CT source labels and exact measured returns · yellow: lower view support · cyan: multi-view",
                     y=.985,fontsize=12)
        image=dest/f"patches-{first//7:03d}.png"
        fig.savefig(image,dpi=115)
        plt.close(fig)
        receipt(image.with_suffix(".json"),{"case":sid,"prediction_blinded":True,"evidence_sha256":audit["evidence_sha256"],
                     "panel_sha256":file_sha256(image),"patches":items,"elapsed_seconds":perf_counter()-start})
    print(sid,len(queue),round(perf_counter()-start,2),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("base",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("cases",nargs="+")
    p.add_argument("--page-limit",type=int)
    a=p.parse_args()
    for case in a.cases:
        render(a.base,a.out,case,a.page_limit)
