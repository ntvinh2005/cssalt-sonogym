"""Extend the measured-surface review with structured candidates and offline ceilings."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import re

import matplotlib.pyplot as plt
import numpy as np

from run_stage1_confirmation import file_sha256, read_json, validate_seal, write_json
from .stage1_landmark_review import CAMERAS
from .stage1_landmark_v2_data import public_cloud
from .stage1_landmark_v2_review import COLORS, source_gallery
from .stage1_landmark_v3_inputs import frozen_inputs


def figures(path, xyz, prediction, scored, oracle):
    camera = CAMERAS["posterior"][:2]
    surface=xyz@camera.T
    fig, axes=plt.subplots(1,2,figsize=(11,6),sharex=True,sharey=True,constrained_layout=True)
    for arm,ax in zip(("V3-R","V3-J"),axes):
        ax.scatter(*surface.T,s=2,c="#778b97",alpha=.30,rasterized=True)
        for name,c in prediction["arms"][arm]["calls"].items():
            pool=prediction["candidates"][name]
            if not c["selected"] or not pool:
                continue
            group=name.split("_")[1]
            x=c["xyz_home_mm"]@camera.T
            row=scored[arm,name]
            color=COLORS[group]
            ax.scatter(*x,s=75,color=color,marker="o" if c["accepted"] else "x",
                       facecolors="none" if c["accepted"] else color,linewidths=1.7)
            suffix=(" ✓" if row["strict_accepted"] else " ×") if c["accepted"] else " (rejected)"
            ax.annotate(name+suffix,x,xytext=(5,6),textcoords="offset points",fontsize=8)
            rank=oracle[name]["distinct_retrieval"]["8"]["strict_rank"]
            if rank and rank <= len(pool):
                correct=pool[rank-1]["xyz_home_mm"]@camera.T
                ax.scatter(*correct,s=32,marker="+",color="black",linewidths=1.2)
                ax.plot([x[0],correct[0]],[x[1],correct[1]],color=color,alpha=.55,linestyle="--")
        ax.set_title(arm)
        ax.set_aspect("equal")
        ax.set_xlabel("Lateral projection (mm)")
        ax.grid(alpha=.16)
    axes[0].set_ylabel("Longitudinal projection (mm)")
    fig.suptitle(path.stem+"  |  Offline comparison. Plus marks the highest-ranked verified candidate.")
    fig.savefig(path,dpi=165)
    plt.close(fig)


def curves(path, metrics):
    fig,axes=plt.subplots(1,2,figsize=(10,4),constrained_layout=True)
    for arm,scores in metrics["risk_coverage"].items():
        values=[r for r in scores if r["precision"] is not None]
        axes[0].plot([r["supported_recall"] for r in values],[r["precision"] for r in values],".-",label=arm)
        axes[1].plot([r["accepted_reviewed"] for r in values],[r["verified"] for r in values],".-",label=arm)
    axes[0].set(xlabel="Recall on supported landmarks",ylabel="Precision among reviewed accepts")
    axes[1].set(xlabel="Retrospective acceptance budget",ylabel="Verified landmark localizations")
    for ax in axes:
        ax.legend(fontsize=8);ax.grid(alpha=.25)
    fig.suptitle("Matched cohorts, diagnostic curves only")
    fig.savefig(path,dpi=165)
    plt.close(fig)


def write_review(v1,v2,prior,out):
    audit,_=frozen_inputs(v1,v2)
    for name in ("predictions","evaluation","oracle_diagnosis"):
        validate_seal(out/f"{name}.json")
    prediction=read_json(out/"predictions.json")
    scored=read_json(out/"evaluation.json")
    oracle=read_json(out/"oracle_diagnosis.json")
    if scored["predictions_sha256"]!=file_sha256(out/"predictions.json"):
        raise ValueError("Viewer evaluation does not correspond to sealed predictions")
    existing=(v2/"review/reconstruction.html").read_text()
    data=json.loads(re.search(r'<script id="dataset" type="application/json">(.*?)</script>',existing,re.S)[1])
    output=out/"review"
    output.mkdir(exist_ok=True)
    receipts={}
    for session,record in prediction["sessions"].items():
        item=data[session]
        entry=audit["sessions"][session]
        cloud,xyz,_=public_cloud(v1,entry,session)
        if item["layers"]["A_fused"]["count"]!=len(xyz):
            raise ValueError("Viewer geometry does not match the measured vertex indices")
        references={l["id"]:l for l in item["landmarks"] if l.get("reference_only")}
        diagnosis={row["landmark"]:row for row in oracle["opportunities"] if row["session"]==session}
        evaluation={(row["method"],row["landmark"]):row for row in scored["rows"] if row["session"]==session}
        frames=defaultdict(list)
        for name,pool in record["candidates"].items():
            for c in pool:
                frames[c["frame"]].append((f"{name}, V2-C spatial candidate {c['rank']}",c["index"]))
        for arm in ("V3-R","V3-J"):
            for name,c in record["arms"][arm]["calls"].items():
                if c["selected"]:
                    frames[c["frame"]].append((f"{arm} {name}: "+("accepted" if c["accepted"] else "rejected"),c["index"]))
                ref=references.get(name)
                item["landmarks"].append({**c,"id":name,"group":name.split("_")[1],"predictor":arm,
                                          "reason":c["failure_reason"],
                                          **({"error_reference":ref["reference_home_mm"]} if ref else {})})
        for l in item["landmarks"]:
            if l.get("predictor") in ("B1","V2-C") and l["accepted"]:
                ix=l.get("cloud_index", l.get("top_index"))
                frames[l["frame"]].append((f"{l['predictor']} {l['id']}",ix))
        public=Path(entry["inference_public"])
        source=read_json(v1/"actor"/session/"actor.json")
        if file_sha256(public/"ultrasound.npz")!=source["public_ultrasound_sha256"]:
            raise ValueError("Recorded ultrasound changed")
        item["gallery"]=source_gallery(output/session,public,cloud,frames)
        item["v3"]={"candidates":record["candidates"],"arms":record["arms"],"oracle":diagnosis}
        figures(output/f"{session}_assignments.png",xyz,record,evaluation,diagnosis)
        receipts[session]={"measured_points":len(xyz),"recorded_source_pages":len(item["gallery"]),
                           "candidate_vertices":sum(len(r) for r in record["candidates"].values())}
    curves(output/"risk_coverage.png",scored)
    template=Path(__file__).with_name("stage1_multilane_viewer.html").read_text()
    (output/"reconstruction.html").write_text(template.replace("Phase 1 ultrasound surfaces","Model B V3 anatomical assignments")
                                                 .replace("__DATA__",json.dumps(data,separators=(",",":"))))
    write_json(output/"receipt.json",{"sessions":receipts,"prediction_sha256":file_sha256(out/"predictions.json")})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ("v1","v2","prior","out"):
        p.add_argument(arg,type=Path)
    args=p.parse_args()
    write_review(args.v1,args.v2,args.prior,args.out)
