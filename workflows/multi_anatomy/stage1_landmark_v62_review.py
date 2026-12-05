"""Extend the V6.1 viewer with directly comparable vertebral hypotheses."""

import argparse
import json
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from run_stage1_confirmation import file_sha256, read_json
from .stage1_landmark_v61_geometry import pair_features, pair_scores, propose
from .stage1_landmark_v61_study import review_data
from .stage1_landmark_v6_data import check, read_samples, sealed
from .stage1_landmark_v6_review import error_colors, instance_rgb
from .stage1_multilane_review import encode
from .stage1_landmark_v62_audit import V61, reference_medians

VIEWER=Path("workflows/multi_anatomy/stage1_multilane_viewer.html")
MAIN=("H0","H1","H2","H3","H4")


def draw_profile(out,sid,hypotheses,ref):
    fig,axes=plt.subplots(3,2,figsize=(13,9),layout="constrained")
    parts=np.array(hypotheses["region_part"])
    raw=np.array(hypotheses["raw_votes_mm"])
    corrected=np.array(hypotheses["corrected_votes_mm"])
    colors=("#1479b8","#df782b","#23975a")
    ax=axes.ravel()[0]
    for part,(name,color) in enumerate(zip(("TP","SAP","SP"),colors)):
        q=parts==part
        ax.scatter(raw[q],np.full(q.sum(),2*part+1),s=15,facecolors="none",edgecolors=color,label=name+" raw")
        ax.scatter(corrected[q],np.full(q.sum(),2*part),s=10,color=color,label=name+" corrected")
    for x in ref:
        ax.axvline(x,c="#b053aa",ls=":",lw=.9)
    ax.set(title="Measured proposal votes and offline medians",yticks=[])
    ax.legend(ncol=3,fontsize=7)
    for ax,arm in zip(axes.ravel()[1:],MAIN):
        h=hypotheses["arms"][arm]
        curve=np.array(h["curves"][-1])
        if len(curve):
            ax.plot(h["bins"],curve/max(curve.max(),1.e-8),c="#1b718d")
        for x in ref:
            ax.axvline(x,c="#b053aa",ls=":",lw=.9)
        for q in h["decisions"]:
            ax.axvline(q["position_mm"],c="#3169b0" if q["confirmed"] else "#c9433b",lw=1.,
                       ls="-" if q["confirmed"] else "--")
        ax.set(title=f"{arm} · {len(h['peaks'])} accepted peaks",ylabel="Normalized profile")
    for ax in axes[-1]:
        ax.set_xlabel("Relative cranial coordinate (mm)")
    fig.suptitle(f"{sid} · actor profiles and evaluator medians")
    fig.savefig(out/f"{sid}_hypotheses.png",dpi=145)
    plt.close(fig)


def draw_instances(out,sid,r,assignments):
    fig,axes=plt.subplots(2,6,figsize=(18,8),layout="constrained")
    x,y,z=(r["xyz"]-r["xyz"].mean(0)).T
    arrays=[("Offline reference",r["instance"]),*[(k,assignments[k]) for k in MAIN]]
    for j,longitudinal in enumerate((y,z)):
        for ax,(key,values) in zip(axes[j],arrays):
            ax.scatter(longitudinal,-x,c=instance_rgb(values),s=1.8,linewidth=0)
            ax.grid(alpha=.2)
            ax.set_aspect("equal")
            if j==0:
                ax.set_title(key)
        axes[j,0].set_ylabel(("Posterior","Lateral")[j]+" (mm)")
    fig.suptitle(sid+" · identical measured XYZ and fixed G2 association")
    fig.savefig(out/f"{sid}_instances.png",dpi=135)
    plt.close(fig)


def render(source,v6,v61,out):
    receipt=sealed(out/"prediction_seal.json")
    ev=sealed(out/"evaluation.json")
    check(out/"prediction_seal.json",ev["predictions_sha256"])
    parent=sealed(v61/"calibration.json")
    prior=parent["geometry_prior"]
    basis=np.array(parent["basis"])
    cfg=read_json(V61)
    _,rows=read_samples(source,v6,{"training","evaluation","calibration"},with_labels=True)
    old=v61/"region_association.html"
    check(old,read_json(v61/"viewer_test.json")["html_sha256"])
    scenes=json.loads(re.search(r'<script id="dataset" type="application/json">(.*?)</script>',old.read_text(),re.S)[1])
    for sid,scene in scenes.items():
        stamp=receipt["sessions"][sid]
        f=out/"actor"/f"{sid}_hypotheses.json"
        p=out/"actor"/f"{sid}.npz"
        check(f,stamp["hypotheses_sha256"])
        check(p,stamp["arrays_sha256"])
        assert scene["v5"]["cloud_sha256"]==stamp["cloud_sha256"]
        note=sealed(f)
        r=rows[sid]
        past=scene["v6"]["predictions"]
        scene["v6"]["predictions"]={k:past[k] for k in ("I0-S","G2")}
        with np.load(p,allow_pickle=False) as z:
            reg=propose(r["xyz"],z["E1"],z["foreground"],cfg,basis)
            np.testing.assert_array_equal(reg.point_region,z["region"])
            affinity=pair_scores(reg,pair_features(reg),prior)
            _,ref=reference_medians(reg,r["instance"])
            color=np.where(z["E1"].max(1)>=.55,z["E1"].argmax(1),-1)
            for key,item in note["arms"].items():
                estimate,c=z[key],z[key+"_confidence"]
                m=ev["arms"][key]["sessions"][sid]
                scene["v6"]["predictions"][key]={
                    "instancePred":encode(estimate+1,"<u2"),"instanceConfidence":encode(np.rint(c*255),"u1"),
                    "instanceErrors":encode(error_colors(r["instance"],estimate,m),"u1"),"unassigned":int((estimate<0).sum()),
                    "composition":[{"id":int(k)+1,"points":int((estimate==k).sum()),
                                     "semantics":np.bincount(color[estimate==k]+1,minlength=6).tolist()}
                                    for k in np.unique(estimate[estimate>=0])]}
                final=z[key+"_region"].copy()
                for i,idx in enumerate(reg.vertices):
                    if np.all(estimate[idx]<0):
                        final[i]=-1
                curves=np.array(item["curves"])
                if len(curves)==1:
                    curves=np.vstack((np.zeros((4,curves.shape[1])),curves))
                scene["v61"]["arms"][key]=review_data(reg,{"affinity":affinity,"regions":final,
                    "initial":z[key+"_region"],"rank":z[key+"_rank"],"profile":curves,"bins":np.array(item["bins"]),
                    "peaks":np.array(item["peaks"]),"changes":[],"refined":np.empty(0,bool)},r["xyz"].mean(0,dtype=float))
            scene["v62"]={**note,"offline_reference_mm":ref.tolist()}
            draw_profile(out,sid,note,ref)
            draw_instances(out,sid,r,{key:z[key] for key in MAIN})
    document=VIEWER.read_text().replace("__DATA__",json.dumps(scenes,separators=(",",":")).replace("</","<\\/"))
    final=out/"vertebral_hypotheses.html"
    final.write_text(document)
    print("viewer",file_sha256(final),len(scenes),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ("source","v6","v61","out"):
        p.add_argument(arg,type=Path)
    a=p.parse_args()
    render(a.source,a.v6,a.v61,a.out)
