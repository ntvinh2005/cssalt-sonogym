"""Export case tables and the existing measured-map viewer for the oracle study."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from experiments.multi_anatomy.stage1_model_b_v14_3_v14_4.replay_review import layer
from workflows.multi_anatomy.stage1_landmark_v6_data import check, sealed
from workflows.multi_anatomy.stage1_landmark_v81_data import emit, receipt
from workflows.multi_anatomy.stage1_landmark_v13_data import reference_data
from workflows.multi_anatomy.stage1_landmark_v13_evaluate import maps
from workflows.multi_anatomy.stage1_landmark_v131_evaluate import reference_domains
from workflows.multi_anatomy.stage1_landmark_v138_graph import cohorts, items
from workflows.multi_anatomy.stage1_landmark_v141 import directories
from workflows.multi_anatomy.stage1_landmark_v142 import frozen_actor
from workflows.multi_anatomy.stage1_landmark_v92_evaluate import npz
from workflows.multi_anatomy.stage1_multilane_review import cameras


def export_shift(out, result):
    """Preserve the exact maps for any accepted localization-error replacement."""
    root=out.parent
    archive,inventory,_=cohorts(root)
    for role,data in result.items():
        changed={sid: [(arm,value) for arm,value in row["arms"].items()
                      if arm.startswith("O2/") and value["accepted"]] for sid,row in data["cases"].items()}
        selected=[sid for sid,arms in changed.items() if arms]
        if not selected:
            continue
        for sid,_,_,_,args in items(root,archive,role,selected):
            fold=next((i for i,v in enumerate(inventory["folds"]) if sid in v["validation"]),None)
            base,_,_=directories(root,role,fold)
            stage=root/"stage1-model-b-v14-2-20261208"/(f"fold-{fold}" if role=="D28" else role)
            card=frozen_actor(stage,sealed(stage/"actor_freeze.json"),sid)
            path=base/"graph"/sid/"prediction.npz"
            check(path,card["prediction_sha256"])
            actor=npz(path)
            ref=reference_data(args)
            target=reference_domains(ref)["target_semantic"]
            original=maps(actor,card["arms"]["B0"]["numbering"])[0]
            variations={}
            for arm,outcome in changed[sid]:
                completed=card["pool"][outcome["index"]]["completed"]
                labels=np.zeros_like(original)
                for member,level in completed.items():
                    labels[actor["membership"]==int(member)] = level
                if int(np.sum(target & (labels==ref["owner"]))) != outcome["score"]["domains"]["target_semantic"]["correct"]:
                    raise ValueError("Measured perturbation map differs from archived evaluation")
                variations[arm]=labels
            emit(out/"numbering_sensitivity"/f"{sid}.npz",xyz_mm=actor["xyz_mm"],vertex_index=actor["vertex_index"],
                 membership=actor["membership"],A1=original,reference_level=np.where(target,ref["owner"],0),
                 **{k.replace("/","_"):v for k,v in variations.items()})


def export(out):
    result=sealed(out/"oracle_results.json")
    export_shift(out,result)
    cases=[sealed(p) for p in sorted((out/"observability").glob("*/inventory.json"))]
    frame_count=0
    degrees,paired=[],[]
    summaries={}
    with (out/"per_anatomy.csv").open("w",newline="") as file:
        w=csv.writer(file)
        w.writerow(["anatomy","cohort","attempted","valid","chords","exact_fov","near_plane_fov","paired_first_hit",
                    "paired_model_a","qualified","O0_correct","O1_correct","O1_observed_correct","O3_correct","perfect",
                    "O1_accepted","O1_observed_accepted","A1_damaged","R2_damaged"])
        for card in cases:
            sid,role=card["anatomy"],card["cohort"]
            old=result[role]["cases"][sid]
            values=card["counts"]
            q,ideal,obs=(old["arms"][k] for k in ("O0","O1","O1-observed"))
            counts=[a["score"]["domains"]["target_semantic"] for a in (q,ideal,obs)]
            w.writerow([sid,role,card["attempted_stations"],card["valid_stations"],
                       card["reference_support"]["pair_count"] if card["reference_support"] else 0,
                       *[values[k] for k in ("fov","near","paired_first_hits","paired_model_a_hits")],
                       counts[0]["qualified"],*[a["correct"] for a in counts],
                       old["O3"]["target_correct"] if old["O3"] else 0,old["perfect"],ideal["accepted"],obs["accepted"],
                       ideal["transitions"]["A1"]["damaged"],ideal["transitions"]["R2"]["damaged"]])
            frame_count+=card["valid_stations"]
            degrees+= [f["normal_angle_to_lateral_deg"] for f in card["frames"]]
            paired += [(f["normal_angle_to_lateral_deg"],abs(f["lateral_mm"]))
                       for f in card["frames"] if min(f["gaps"]["27"]["predicted_echo_hits"])>=2]
            summaries[sid]={"valid":card["valid_stations"],"ref":card["reference_support"] is not None,**values}
    angles=np.array(degrees)
    pairs=np.array(paired).reshape(-1,2)
    values=("plane","fov","near","paired_first_hits","paired_model_a_hits")
    receipt(out/"observability_summary.json",{"anatomies":len(cases),"valid_frames":frame_count,
            "attempted":sum(c["attempted_stations"] for c in cases),
            "reference_anatomies":sum(r["ref"] for r in summaries.values()),
            "coverage_anatomies":{k:sum(bool(r[k]) for r in summaries.values()) for k in values},
            "coverage_frames":{k:sum(r[k] for r in summaries.values()) for k in values},
            "angle_quantiles_deg":np.quantile(angles,[0,.25,.5,.75,.95,1]),
            "angle_bins_deg":np.histogram(angles,[0,15,30,60,90.001])[0],
            "paired_angle_bins_deg":np.histogram(pairs[:,0],[0,15,30,60,90.001])[0],
            "paired_lateral_offset_bins_mm":np.histogram(pairs[:,1],[0,4.5,18,np.inf])[0],
            "per_anatomy":summaries})
    template=Path("workflows/multi_anatomy/stage1_multilane_viewer.html").read_text().replace(
        "Float32Array.from(decode(l.xyz,Int16Array),v=>v/10)",
        "Float32Array.from(decode(l.xyz,Float32Array),(v,i)=>v-l.origin[i%3])").replace(
        "Rendering uses quantized points; inspect the PLY files for the original coordinates.",
        "The measured XYZ and vertex indices are in the sealed numbering NPZ files.").replace(
        "Anatomy · evaluator only","Vertebral level")
    scenes={}
    for path in sorted((out/"numbering_review").glob("*.npz")):
        a=npz(path)
        xyz=a["xyz_mm"]
        o=xyz.mean(0).tolist()
        ly={}
        for key,display,color in (
                ("A1","A1 baseline",[.42,.57,.78]),("ideal","O1 ideal reference region",[.39,.75,.55]),
                ("observed","O1 acquisition-compatible subset",[.50,.74,.67]),
                ("best_available","O3 whole-candidate ceiling",[.72,.49,.77]),
                ("reference_level","Qualified evaluation labels",[.64,.64,.64])):
            ly["A_fused" if key=="A1" else key]=layer(xyz,o,display,color,a[key])
        changed=a["A1"]!=a["ideal"]
        ly["changed"]=layer(xyz[changed],o,"Changed by ideal Oracle",[1.,.55,.30],a["ideal"][changed])
        scenes[path.stem]={"layers":ly,"cameras":{k:v.tolist() for k,v in
                                cameras(np.array([[0,0,-1],[1,0,0],[0,-1,0]])).items()}}
    for path in sorted((out/"numbering_sensitivity").glob("*.npz")):
        a=npz(path)
        xyz=a["xyz_mm"]
        o=xyz.mean(0).tolist()
        ly={"A_fused":layer(xyz,o,"A1 baseline",[.42,.57,.78],a["A1"]),
            "reference":layer(xyz,o,"Qualified evaluation labels",[.64,.64,.64],a["reference_level"])}
        for key in (k for k in a if k.startswith("O2_")):
            ly[key]=layer(xyz,o,key.replace("_"," ")+" mm",[.85,.42,.29],a[key])
        scenes[path.stem+" · localization error"]={"layers":ly,"cameras":{k:v.tolist() for k,v in
                                cameras(np.array([[0,0,-1],[1,0,0],[0,-1,0]])).items()}}
    view=out/"review"/"numbering_evaluator.html"
    view.write_text(template.replace("__DATA__",json.dumps(scenes,separators=(",",":"))).replace(
        "</body>","<p>Evaluator-only. O1 uses the geometry-derived reference, and O3 uses evaluator labels "
        "to select the best existing candidate. Each layer retains the same original measured vertices.</p></body>"))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("out",type=Path)
    export(p.parse_args().out)
