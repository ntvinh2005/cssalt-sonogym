"""Render private highest and lowest held-scan examples for each protocol."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def f1(count):
    predictions, hits, localized, references = count
    p=hits/max(predictions,1)
    r=localized/max(references,1)
    return 2*p*r/max(p+r,1e-10)


def panels(cache, output, factors, predictions, result):
    scan=result["scan"]
    cached=cache/scan
    images=np.load(cached/"images.npy",mmap_mode="r")
    with np.load(cached/"reference.npz") as z:
        points,offset,valid=z["points"],z["offsets"],z["valid"]
    with np.load(predictions/f"{scan}.predictions.npz") as pred:
        i=len(pred["indices"])//2
        frame=pred["indices"][i]
        row,confidence,none=(pred[k][i] for k in ("row","confidence","none"))
        keep=valid[row,np.arange(len(row))]&(confidence>=float(pred["threshold"]))&(confidence>none)
    x0=389*factors[scan]["spacing_native_yx_mm"][1]/2-37.5
    ref=points[offset[frame]:offset[frame+1]]
    fig,axes=plt.subplots(1,2,figsize=(8,4),sharex=True,sharey=True)
    for ax in axes:
        ax.imshow(images[frame],cmap="gray",extent=[x0-.25,x0+74.75,99.75,-.25])
        ax.set(xlabel="Lateral position (mm)", ylabel="Depth (mm)", ylim=(73,0))
    axes[0].scatter(ref[:,1],ref[:,0],s=.5,c="#65dcf4")
    axes[0].set_title("Marked reference surface")
    cols=np.flatnonzero(keep)
    axes[1].scatter(x0+.5*cols,.5*row[cols],s=3,c="#ffd576")
    axes[1].set_title("Frozen held-scan candidate")
    fig.tight_layout()
    fig.savefig(output,dpi=150)
    plt.close(fig)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("artifact",type=Path)
    p.add_argument("cache",type=Path)
    args=p.parse_args()
    choices=json.loads((args.artifact/"nested_architecture_private.json").read_text())
    factors={r["scan"]:r for r in json.loads((args.cache/"manifest.json").read_text())["scans"]}
    groups=defaultdict(list)
    for selected in choices:
        location=args.artifact/"fits/common"/selected["architecture"]/f"fold{selected['fold']:02d}_n7_r0_scratch"
        card=json.loads((location/"complete.json").read_text())
        for score in card["outer"]:
            groups[score["protocol"]].append((f1(score["counts"][card["threshold_index"]]),location,score))
    output=args.artifact/"held_examples_private"
    output.mkdir(exist_ok=True)
    for protocol,group in groups.items():
        ranked=sorted(group,key=lambda row:row[0])
        for name,row in (("lowest",ranked[0]),("highest",ranked[-1])):
            panels(args.cache,output/f"{protocol}_{name}.png",factors,row[1],row[2])


if __name__=="__main__":
    main()
