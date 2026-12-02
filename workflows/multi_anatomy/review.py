"""Render CT, meshes, calibrated planes and actual recorded ultrasound for review."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
import pyvista as pv


def anatomy(root, output, ct_path=None):
    image = nib.load(ct_path or root/"ct.nii.gz")
    vol = np.asarray(image.dataobj, dtype=np.float32)
    seg = np.asarray(nib.load(root/"combined_label_map.nii.gz").dataobj, dtype=np.uint8)
    center = np.rint(np.argwhere(np.isin(seg,(27,28))).mean(0)).astype(int)
    spec = [("Sagittal",0,(1,2)),("Coronal",1,(0,2)),("Axial",2,(0,1))]
    affine = image.affine
    spacing = np.asarray(image.header.get_zooms()[:3])
    path = root/"body.stl"
    surface = pv.read(path if path.exists() else root/"combined_wrapwrap.stl")
    fig = plt.figure(figsize=(13,7.5),layout="constrained")
    for j,(name,axis,dims) in enumerate(spec,1):
        ax = fig.add_subplot(2,3,j)
        data = np.take(vol,center[axis],axis=axis).T
        label = np.take(seg,center[axis],axis=axis).T
        extent = [-.5*spacing[dims[0]],(data.shape[1]-.5)*spacing[dims[0]],
                  -.5*spacing[dims[1]],(data.shape[0]-.5)*spacing[dims[1]]]
        ax.imshow(data,origin="lower",cmap="gray",vmin=-350,vmax=650,extent=extent)
        for value,color in ((28,"#65c7eb"),(27,"#ff9c6e")):
            b = label==value
            if b.any():
                ax.contour(b.astype(float),levels=[.5],colors=[color],extent=extent,linewidths=.65)
        mesh_cut = surface.slice(normal=np.eye(3)[axis],origin=center)
        pts = mesh_cut.points
        if len(pts):
            ax.scatter(pts[:,dims[0]]*spacing[dims[0]],pts[:,dims[1]]*spacing[dims[1]],
                       s=.4,color="#99d68c",alpha=.7)
        x = extent[0]+10
        y = extent[2]+10
        ax.plot([x,x+30],[y,y],c="white",lw=2)
        ax.text(x,y+4,"30 mm",color="white",fontsize=8)
        ax.set(title=f"{name} · CT / mesh contour",xlabel="Local mm",ylabel="Local mm")
    ax = fig.add_subplot(234,projection="3d")
    points = nib.affines.apply_affine(affine,surface.points[::max(1,len(surface.points)//15000)])
    ax.scatter(*points.T,s=.25,alpha=.35,c="#567f96")
    ax.set(title="Available inferred body surface",xlabel="R (mm)",ylabel="A (mm)",zlabel="S (mm)")
    ax.set_box_aspect(np.maximum(np.ptp(points,axis=0),1.))
    ax = fig.add_subplot(235,projection="3d")
    for level,color in (("L4","#2789ae"),("L5","#d07342")):
        p = nib.affines.apply_affine(affine,pv.read(root/f"vertebrae_{level}.stl").points[::3])
        ax.scatter(*p.T,s=1.8,alpha=.7,color=color,label=level)
    ax.view_init(12,-92)
    ax.set(title="L4/L5 vertebral surfaces",xlabel="R (mm)",ylabel="A (mm)",zlabel="S (mm)")
    ax.legend(loc="upper left")
    ax = fig.add_subplot(236,projection="3d")
    xform_file=root/"transforms.json"
    if xform_file.exists():
        t = json.loads(xform_file.read_text())
        placement = np.asarray(t["patient_to_world_m"]) @ np.asarray(t["index_to_patient_m"])
        world = 1000*nib.affines.apply_affine(placement,surface.points[::100])
        ax.scatter(*world.T,s=.55,alpha=.3)
        sample = np.asarray(t["posterior_skin_anchor_world_m"])*1000
        ax.scatter(*sample,s=50,label="Posterior skin anchor")
        ax.legend(loc="upper left", fontsize=8)
        ax.set(title="Configured rigid simulator placement",xlabel="X (mm)",ylabel="Y (mm)",zlabel="Z (mm)")
    else:
        ax.set_axis_off()
    fig.suptitle(f"{root.name} · L4 cyan · L5 orange · body contour green")
    fig.savefig(output,dpi=155)
    plt.close(fig)


def ultrasound(root, output):
    with np.load(root/"imaging_plane_review.npz",allow_pickle=False) as data:
        images, labels, planes = (data[k] for k in ("bmode","labels","plane_ras_mm"))
    val = json.loads((root/"smoke_validation.json").read_text())
    selected = [next((r["frame"] for r in val["metrics"] if r["valid"] and r["view"]==phase),None)
                for phase in ("transverse","oblique","longitudinal")]
    selected = [i for i in selected if i is not None]
    if not selected:
        return
    fig=plt.figure(figsize=(11,len(selected)*3.3),layout="constrained")
    for j,i in enumerate(selected):
        b=images[i]
        for k in (1,2):
            ax=fig.add_subplot(len(selected),3,3*j+k)
            ax.imshow(b,cmap="gray",vmin=np.percentile(b,3),vmax=np.percentile(b,99))
            if k==2:
                for v,color in ((27,"#ffa565"),(28,"#66c8ea")):
                    mask=labels[i]==v
                    if mask.any() and not mask.all():
                        ax.contour(mask,levels=[.5],colors=[color],linewidths=.6)
            ax.plot([8,28],[187,187],c="white",lw=2)
            ax.text(8,182,"10 mm",color="white",fontsize=7)
            ax.set(title=("Raw B-mode" if k==1 else "Offline L4/L5 contours")+f" · frame {i}")
            ax.axis("off")
        ax=fig.add_subplot(len(selected),3,3*j+3,projection="3d")
        p=planes[i]
        ax.plot_surface(*p[::10,::10].transpose(2,0,1),alpha=.45,color="#50a4b1")
        near=np.isin(labels[i],(27,28))
        pts=p[near][::max(1,int(near.sum()//550))]
        if len(pts):
            ax.scatter(*pts.T,s=3,color="#df8138",label="L4/L5 pixels")
        ax.set(title=f"Achieved {val['metrics'][i]['view']} plane",xlabel="R (mm)",ylabel="A (mm)",zlabel="S (mm)")
    fig.suptitle(f"{val['case_id']} · privileged infrastructure smoke")
    fig.savefig(output,dpi=165)
    plt.close(fig)


def cohort(root, output):
    """Compare one verified acquisition per view from each patient ledger."""
    cases = sorted(p for p in root.iterdir() if (p/"smoke_validation.json").exists())
    views = ("transverse", "oblique", "longitudinal")
    fig, axes = plt.subplots(len(views), len(cases), squeeze=False,
                             figsize=(3*len(cases), 9), layout="constrained")
    for col, patient in enumerate(cases):
        receipt = json.loads((patient/"smoke_validation.json").read_text())
        if not receipt["pass"]:
            raise ValueError(f"unverified cohort capture: {patient.name}")
        with np.load(patient/"imaging_plane_review.npz", allow_pickle=False) as data:
            images = data["bmode"]
        for row, view in enumerate(views):
            frame = next(f["frame"] for f in receipt["metrics"] if f["valid"] and f["view"] == view)
            image = images[frame]
            lower, upper = np.percentile(image, [3, 99])
            ax = axes[row, col]
            ax.imshow(image, cmap="gray", vmin=lower, vmax=upper)
            ax.plot([8, 28], [187, 187], color="white", lw=2)
            ax.text(8, 182, "10 mm", color="white", fontsize=7)
            ax.set_title(f"{patient.name} / {view}")
            ax.axis("off")
    fig.suptitle("Measured B-mode views from the SonoGym infrastructure pilot")
    fig.savefig(output, dpi=160)
    plt.close(fig)


def video(root, output):
    import cv2
    capture=root/"capture"
    with np.load(root/"imaging_plane_review.npz") as data:
        frames=data["bmode"]
    size=(1040,540)
    writer=cv2.VideoWriter(str(output),cv2.VideoWriter_fourcc(*"mp4v"),3,size)
    if not writer.isOpened():
        raise RuntimeError("could not open MP4 writer")
    try:
        for i,b in enumerate(frames):
            jpg=cv2.imread(str(capture/"camera"/f"{i:03d}.jpg"))
            if jpg is None:
                raise ValueError(f"camera file missing for actual frame {i}")
            canvas=np.zeros((size[1],size[0],3),np.uint8)
            canvas[38:518,0:690]=cv2.resize(jpg,(690,480))
            lo,hi=np.percentile(b,[3,99])
            gray=np.uint8(np.clip((b-lo)/max(hi-lo,1.e-8)*255,0,255))
            canvas[70:470,720:1020]=cv2.cvtColor(cv2.resize(gray,(300,400)),cv2.COLOR_GRAY2BGR)
            cv2.putText(canvas,f"{root.name}  |  privileged infrastructure check  |  acquired frame {i}",(15,27),
                        cv2.FONT_HERSHEY_SIMPLEX,.67,(236,236,236),1,cv2.LINE_AA)
            writer.write(canvas)
    finally:
        writer.release()
    dec=cv2.VideoCapture(str(output))
    count=0
    try:
        while True:
            ok,image=dec.read()
            if not ok:
                break
            if image.shape[:2]!=size[::-1]:
                raise RuntimeError("video dimensions changed")
            count+=1
    finally:
        dec.release()
    if count!=len(frames):
        raise RuntimeError("video frame count differs from the acquisition")
    print(output,count)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("kind",choices=("anatomy","ultrasound","video","cohort"))
    p.add_argument("root",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--legacy-ct",type=Path)
    a=p.parse_args()
    if a.kind=="anatomy":
        anatomy(a.root,a.output,a.legacy_ct)
    else:
        {"ultrasound":ultrasound,"video":video,"cohort":cohort}[a.kind](a.root,a.output)
