"""Private examples from deterministic annotated samples, using measured physical scoring."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial import cKDTree

from real import evaluation_module


def active(array,j,raster):
    row,score,none=(array[k][j] for k in ("row","confidence","none"))
    col=np.arange(len(row))
    include=(score>=float(array["gate"]))&(score>none)&raster.valid[row,col]
    return raster.prediction(row[include],col[include])


def score(reference,points):
    if not len(points):
        return 0.
    a=(cKDTree(reference).query(points)[0]<=1).mean()
    b=(cKDTree(points).query(reference)[0]<=1).mean()
    return float(2*a*b/(a+b)) if a+b else 0.


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("run","cache","external","v4","data"):
        p.add_argument("--"+name,type=Path,required=True)
    args=p.parse_args()
    _,ev,_,_=evaluation_module(args.v4/"experiments/multi_anatomy/stage1_model_a_v4/vendor/cavalcanti_v3.py",args.external)
    ev.DATA=args.data
    d=json.loads((args.cache/"manifest.json").read_text())
    cohorts={x["scan"]:x["modality"] for x in d["scans"]}
    raster={m:ev.Raster(m) for m in ("handheld","robotic")}
    extremes={}
    for f in sorted((args.run/"fits/native5").glob("fold_*/predictions_private/*.npz")):
        scan=f.stem
        mod=cohorts[scan]
        grid=raster[mod]
        base=args.run/"fits/center"/f.parents[1].name/"predictions_private"/f.name
        ctxt=args.run/"context"/scan
        src=args.cache/scan
        if not (ctxt/"frames.npy").is_file() or not base.is_file():
            continue
        with np.load(ctxt/"contract.npz") as meta:
            valid=meta["valid"][:,[3,4]].all(1)
        neighbors=np.load(ctxt/"frames.npy",mmap_mode="r")
        image=np.load(src/"images.npy",mmap_mode="r")
        with np.load(src/"reference.npz") as raw, np.load(f) as new, np.load(base) as old:
            np.testing.assert_array_equal(new["index"],old["index"])
            samples=np.flatnonzero(valid[new["index"]])
            if not len(samples):
                continue
            choice=samples[np.unique(np.linspace(0,len(samples)-1,min(8,len(samples)),dtype=int))]
            for i in choice:
                index=new["index"][i]
                a,b=raw["offsets"][index:index+2]
                truth=raw["points"][a:b]
                predicted=active(old,i,grid),active(new,i,grid)
                delta=score(truth,predicted[1])-score(truth,predicted[0])
                for label in ("high","low"):
                    key=(mod,label)
                    current=extremes.get(key)
                    if current is None or (delta>current[0] if label=="high" else delta<current[0]):
                        stack=[neighbors[index,3].copy(),image[index].copy(),image[index].copy(),neighbors[index,4].copy()]
                        origin=grid.spacing*grid.offset
                        coords=[(v-origin)/grid.scale for v in (truth,*predicted)]
                        extremes[key]=(delta,stack,coords)
    target=args.run/"visualizations_private"
    target.mkdir(exist_ok=True)
    for (mod,label),(delta,stack,coords) in extremes.items():
        truth,old,new=coords
        fig,axes=plt.subplots(1,4,figsize=(12,3.3),layout="constrained")
        for ax,im,title,point in zip(axes,stack,("Previous raw frame","Center only","Native five","Next raw frame"),
                                    (None,old,new,None),strict=True):
            ax.imshow(im,cmap="gray",vmin=0,vmax=1)
            if point is not None:
                ax.scatter(truth[::8,1],truth[::8,0],s=1,c="#34d2df")
                ax.scatter(point[:,1],point[:,0],s=5,c="#f4774c")
            ax.set(xlim=(28,122),ylim=(151,-1),title=title)
            ax.axis("off")
        fig.suptitle(f"{mod.title()} {label} example on normalized physical raster, Δ F1 {delta:+.2f}")
        fig.savefig(target/f"{mod}_{label}.png",dpi=145)
        plt.close(fig)


if __name__=="__main__":
    main()
