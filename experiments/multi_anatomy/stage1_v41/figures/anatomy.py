"""Plot measured anatomy, qualified reference, and fixed-bin gains/damage separately."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import numpy as np

from experiments.multi_anatomy.stage1_v39.structure.archives import arrays, index_for, score, verified_arrays

LEVELS = ListedColormap(["#bebebe","#352a87","#087fb6","#0ba28f","#a5bf40","#ed7426"])
CHANGES = ListedColormap(["#e1e3e9","#16836b","#c43651","#596084"])
CASES = ("s1391","s1372","s0461")


def panel(axis,xyz,value,palette,vmax,title):
    axis.scatter(xyz[:,0],xyz[:,1],c=value,cmap=palette,vmin=0,vmax=vmax,s=4,linewidths=0,rasterized=True)
    axis.set_title(title,fontsize=9)
    axis.set_aspect("equal")
    axis.set_xlabel("Longitudinal [mm]")
    axis.set_ylabel("Lateral [mm]")
    axis.grid(alpha=.12)


def visual(args,case):
    actor = arrays(args.v40/"global_vertebra/cache/actor"/f"{case}.npz")
    qualified,_ = verified_arrays(args.reference/f"{case}.npz","reference_sha256")
    index = index_for(actor["xyz"],qualified)
    np.testing.assert_array_equal(index,qualified["E0_fixed_index"])
    valid = (qualified["part"]<3)
    original = actor["levels"]
    _,_,baseline = score(actor,original,index,qualified)
    if args.local and (args.local/"held"/f"{case}.npz").exists():
        candidate = arrays(args.local/"held"/f"{case}.npz")
        measured = candidate[args.local_method+"_level"]
        side = candidate[args.local_method+"_side"]
        label = args.local_method.replace("_"," ")
    else:
        candidate_names = list(args.pointnet.glob(f"centered/*/{case}_held.npz"))
        if len(candidate_names)!=1:
            raise ValueError("PointNet archive does not identify a unique held prediction")
        measured = arrays(candidate_names[0])["clean"]
        side = actor["side"]
        label="translation-normalized PointNet"
    _,_,predicted=score(actor,measured,index,qualified,side)
    change = np.select((~baseline&predicted,baseline&~predicted,baseline&predicted),(1,2,3),default=0)
    fig,axes = plt.subplots(2,2,figsize=(10,7),layout="constrained")
    take = (actor["part"]<3)
    panel(axes[0,0],actor["xyz"][take],original[take],LEVELS,5,"V34 labels on measured points")
    panel(axes[0,1],actor["xyz"][take],measured[take],LEVELS,5,label.capitalize()+" on the same points")
    panel(axes[1,0],qualified["xyz"][valid],qualified["owner"][valid],LEVELS,5,"Reference bins used only in scoring")
    panel(axes[1,1],qualified["xyz"][valid],change[valid],CHANGES,3,"Recovered, damaged and preserved fixed joint bins")
    legend = [plt.Line2D([],[],marker="o",linestyle="none",color=CHANGES(v/3.),label=s)
              for v,s in enumerate(("Incorrect in both","Recovered","Damaged","Correct in both"))]
    axes[1,1].legend(handles=legend,frameon=False,fontsize=8)
    fig.suptitle(f"Simulation anatomy {case}")
    fig.savefig(args.output/f"{case}_measured_and_fixed.png",dpi=150,facecolor="white")
    plt.close(fig)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("v40","reference","pointnet","output"):
        parser.add_argument("--"+name,type=Path,required=True)
    parser.add_argument("--local",type=Path)
    parser.add_argument("--local-method",default="local_image")
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    for case in CASES:
        visual(args,case)


if __name__=="__main__":
    main()
