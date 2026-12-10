"""Review prespecified fitting annotations before the optimization gate opens."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from run_stage1_confirmation import file_sha256, read_json
from workflows.multi_anatomy.stage1_landmark_v6_data import check, sealed
from workflows.multi_anatomy.stage1_landmark_v81_data import receipt
from workflows.multi_anatomy.stage1_landmark_v92_evaluate import npz
from workflows.multi_anatomy.stage1_transition_v152_data import CASE_LABELS, SPEC
from workflows.multi_anatomy.stage1_transition_v152_model import load_case

AUDIT_CASES = ("s0010","s0513","s1267","s1405")


def audit(out):
    split=sealed(out/"split.json")
    cards={}
    for role in ("train","calibration"):
        cards[role]={}
        for sid in split[role]:
            f=out/"annotations"/f"{sid}.npz"
            r=sealed(f.with_suffix(".json"))
            check(f,r["sha256"])
            cards[role][sid]={"annotation_sha256":r["sha256"],"eligible":r["complete_window"],"all":r["all"],
                               "public_sha256":sealed(out/"public"/f"{sid}.json")["sha256"]}
    total={k:sum(a["eligible"]["positive"] for a in v.values()) for k,v in cards.items()}
    cases={k:sum(a["eligible"]["positive"]>0 for a in v.values()) for k,v in cards.items()}
    cfg=read_json(SPEC)
    g=cfg["gate"]
    passed=total["train"]>=g["minimum_training_centers"] and cases["train"]>=g["minimum_training_anatomies"] and (
        cases["calibration"]>=g["minimum_calibration_anatomies"])
    folder=out/"review"
    folder.mkdir(exist_ok=True)
    fig,axes=plt.subplots(len(AUDIT_CASES),6,figsize=(13,9),layout="constrained")
    manifest={}
    for row,sid in enumerate(AUDIT_CASES):
        if sid not in split["train"]:
            raise ValueError("Annotation review crossed the fitting partition")
        a=load_case(out,sid)
        f=sealed(out/"public"/f"{sid}.json")
        with np.load(Path(f["public"])/"ultrasound.npz",allow_pickle=False) as stream:
            original=stream["ultrasound"][a["frame"]]
        q=a["windows"][:,0]>=0
        def example(mask):
            ix=np.flatnonzero(q&mask)
            return ix[len(ix)//2] if len(ix) else None
        p=example(a["category"]==1)
        hard=example(a["category"]==2)
        weak=example(a["category"]==0)
        neighbor = None if p is None else a["windows"][p,3]
        for j,(k,title) in enumerate(((p,"Clean"),(p,"Margins + heatmaps"),(p,"Echo correspondence"),
                                      (neighbor,"Next station"),(hard,"L4–L5"),(weak,"Ambiguous"))):
            ax=axes[row,j]
            ax.set_axis_off()
            if k is None:
                continue
            ax.imshow(original[k],cmap="gray",aspect="equal")
            ax.set_title(f"{sid} {a['frame'][k]} · {title}",fontsize=8)
            if j==1:
                p1,p2=a["uv"][k]
                ax.plot([p1[0],p2[0]],[p1[1],p2[1]],c="white",lw=.8)
                for v,color in zip((p1,p2),("#f4b843","#38dcc8"),strict=True):
                    for r in (3.,6.):
                        ax.add_patch(plt.Circle(v,r,fill=False,color=color,lw=1.))
            elif j==2:
                ax.scatter(*a["echo_uv"][k].T,facecolors="none",edgecolors="#ffad60",s=30)
        manifest[sid]={"positive":int(a["frame"][p]) if p is not None else None,
                       "L4-L5":int(a["frame"][hard]) if hard is not None else None,
                       "ambiguous":int(a["frame"][weak]) if weak is not None else None}
    path=folder/"fitting_annotations.png"
    fig.savefig(path,dpi=125)
    plt.close(fig)
    receipt(out/"supervision_audit.json",{"statistical_gate":passed,"positive_centers":total,
        "positive_anatomies":cases,"cases":cards,"examples":manifest,"review_sha256":file_sha256(path),
        "categories":CASE_LABELS})
    print(total,cases,passed,manifest)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("out",type=Path)
    p.add_argument("--accept-reviewed",help="Record the completed fitting-only visual review")
    args=p.parse_args()
    if args.accept_reviewed is None:
        audit(args.out)
    else:
        f=args.out/"supervision_audit.json"
        inspected=sealed(f)
        check(args.out/"review/fitting_annotations.png",inspected["review_sha256"])
        if not inspected["statistical_gate"]:
            raise ValueError("Fitting supervision gate failed")
        receipt(args.out/"supervision_gate.json",{"passed":True,"audit_sha256":file_sha256(f),
                                                  "review_notes":args.accept_reviewed})
