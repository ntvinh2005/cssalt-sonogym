"""Export factorial metrics, paired uncertainty, and selected measured maps."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from experiments.multi_anatomy.stage1_model_b_v14_3_v14_4.replay_review import layer
from workflows.multi_anatomy.stage1_landmark_v6_data import sealed
from workflows.multi_anatomy.stage1_landmark_v81_data import receipt
from workflows.multi_anatomy.stage1_landmark_v92_evaluate import npz
from workflows.multi_anatomy.stage1_landmark_v134a_evaluate import paired_targets, summary
from workflows.multi_anatomy.stage1_landmark_v151 import STAGES, comparability, cohort, study_settings
from workflows.multi_anatomy.stage1_multilane_review import cameras

ARMS = ("U0","U1","U2","U3")
SCENARIOS = ("ideal-information","acquisition-compatible")
TARGET = "target_semantic"


def counts(row):
    return row["score"]["domains"][TARGET]


def metrics(arm, baseline, rows):
    cases={sid:r["score"] for sid,r in rows.items()}
    old={sid:r["score"] for sid,r in baseline.items()}
    m=summary(cases)
    points=m["domains"][TARGET]
    transitions={b:{c:sum(r["transitions"][b][c] for r in rows.values()) for c in ("preserved","gained","damaged")}
                 for b in ("A1","R2")}
    catastrophe=[s for s,r in rows.items() if counts(r)["correct"]<.2*counts(r)["qualified"]
                 <= counts(baseline[s])["correct"]]
    recovery=[s for s,r in rows.items() if counts(baseline[s])["correct"]<.2*counts(r)["qualified"]
              <= counts(r)["correct"]]
    return {"correct":points["correct"],"qualified":points["qualified"],"assigned":points["assigned"],
            "accuracy":points["overall_accuracy"],"assigned_accuracy":points["assigned_accuracy"],
            "assignment_coverage":points["assignment_coverage"],"part_level_correct":points["part_level_correct"],
            "L5_correct":m["anchor"]["L5_start_correct"],"L5_eligible":m["anchor"]["L5_eligible"],
            "shifts":m["engineering"]["rates"]["global_shift_rate"]["numerator"],
            "shift_eligible":m["engineering"]["rates"]["global_shift_rate"]["denominator"],
            "strict":m["structures"]["numbered_50"],"coverage75":m["structures"]["numbered_75"],
            "eligible_structures":m["structures"]["qualified"],
            "new_catastrophes":" ".join(catastrophe),"recovered_catastrophes":" ".join(recovery),
            **{f"{b}_{k}":v for b,t in transitions.items() for k,v in t.items()},
            "A1_damage_fraction":transitions["A1"]["damaged"]/max(1,transitions["A1"]["damaged"]+transitions["A1"]["preserved"]),
            "R2_damage_fraction":transitions["R2"]["damaged"]/max(1,transitions["R2"]["damaged"]+transitions["R2"]["preserved"]),
            **{f"paired_{k}":v for k,v in paired_targets(cases,old,seed=1510)["target_overall"].items()}}


def evaluate_grid(out,datasets):
    settings=study_settings()
    design={"A1":("A1","ideal",[0,0,0],[0,0,0]),**settings}
    all_rows,per_case,contrast = [],[],[]
    for role,data in datasets.items():
        ids=sorted(data)
        baseline={s:data[s][1]["evaluated_maps"]["A1"] for s in ids}
        cache={}
        for scenario in SCENARIOS:
            available=lambda s: scenario==SCENARIOS[0] or data[s][0]["observed"]
            for key,(arm,center,delta,radius) in design.items():
                pattern=tuple(data[s][0]["decisions"].get(key) if available(s) else None for s in ids)
                selected={s:data[s][1]["evaluated_maps"]["A1" if i is None else str(i)]
                          for s,i in zip(ids,pattern,strict=True)}
                if pattern not in cache:
                    cache[pattern]=metrics(arm,baseline,selected)
                contained=bool(np.all(np.abs(delta)<=radius))
                all_rows.append({"cohort":role,"scenario":scenario,"condition":key,"arm":arm,
                                 "center":center,"bias_mm":delta,"radii_mm":radius,"contains_reference":contained,
                                 "accepted":sum(i is not None for i in pattern),"retained":sum(i is None for i in pattern),
                                 "positive":sum(counts(selected[s])["correct"]>counts(baseline[s])["correct"] for s in ids),
                                 "negative":sum(counts(selected[s])["correct"]<counts(baseline[s])["correct"] for s in ids),
                                 **cache[pattern]})
                for s,i in zip(ids,pattern,strict=True):
                    v = selected[s]
                    score = v["score"]
                    per_case.append({"cohort":role,"scenario":scenario,"anatomy":s,"condition":key,
                                     "candidate_rank":i+1 if i is not None else None,
                                     **{k:counts(v)[k] for k in ("correct","assigned","qualified","part_level_correct")},
                                     "L5_correct":score["L5_first_correct"],"shift":score["target_shift"]["shift"],
                                     "strict":score["numbered_50"],"coverage75":score["numbered_75"],
                                     **{f"{b}_{k}":a for b,t in v["transitions"].items() for k,a in t.items()}})
                if arm in ("U2","U3"):
                    point_term = f"{'U0' if arm=='U2' else 'U1'}/{center}"
                    cases={}
                    for s,i in zip(ids,pattern,strict=True):
                        point=data[s][0]["decisions"][point_term] if available(s) else None
                        if point is None and i is None:
                            continue
                        keypoint="A1" if point is None else str(point)
                        point_gain=counts(data[s][1]["evaluated_maps"][keypoint])["correct"]-counts(baseline[s])["correct"]
                        robust_gain=counts(selected[s])["correct"]-counts(baseline[s])["correct"]
                        cases[s]={"point_rank":None if point is None else point+1,
                                  "robust_rank":None if i is None else i+1,"point_net":point_gain,"robust_net":robust_gain}
                    if cases:
                        contrast.append({"cohort":role,"scenario":scenario,"condition":key,"contains_reference":contained,
                                         "point_vs_robust":cases})
    write_csv(out/"cohort_metrics.csv",all_rows)
    write_csv(out/"per_anatomy.csv",per_case)
    nominal = {"A1","U0/ideal","U1/ideal","U2/ideal/longitudinal/5","U3/ideal/longitudinal/5"}
    write_csv(out/"nominal_per_anatomy.csv",[r for r in per_case if r["scenario"]==SCENARIOS[0]
                                                     and r["condition"] in nominal])
    receipt(out/"comparisons.json",contrast)
    return all_rows


def write_csv(path,rows):
    with path.open("w",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def plot(out, results, data):
    rect=out/"review"
    rect.mkdir(exist_ok=True)
    fig,grid=plt.subplots(2,2,figsize=(11.5,8.3),layout="constrained")
    x=(-15,-10,-5,-2,0,2,5,10,15)
    radii=[0,2,5,10,15]
    for arm, role, ax in zip(("U2","U3","U2","U3"),("D28","D28","retrospective","retrospective"),grid.flat,strict=True):
        values = {(z["bias_mm"][0],z["radii_mm"][0]):z for z in results
                  if z["arm"]==arm and z["cohort"]==role and z["scenario"]==SCENARIOS[0]
                  and (z["center"]=="ideal" or z["center"].startswith("cranial/"))
                  and "/longitudinal/" in z["condition"]}
        image = np.array([[values[(d,r)]["A1_gained"]-values[(d,r)]["A1_damaged"] for d in x] for r in radii])
        ax.imshow(image,cmap="RdBu",vmin=-1500,vmax=1500,aspect="auto")
        for j,r in enumerate(radii):
            for i,d in enumerate(x):
                z=values[(d,r)]
                ax.text(i,j,f"{image[j,i]:+d}"+(" *" if z["new_catastrophes"] else ""),ha="center",va="center",fontsize=8)
        ax.set(xticks=range(len(x)),xticklabels=x,yticks=range(len(radii)),yticklabels=radii,
               xlabel="Signed cranial bias (mm)",ylabel="Longitudinal uncertainty radius (mm)",title=f"{role} · {arm}")
    fig.suptitle("Net change in correct points from A1, ideal-information scenario\n* New catastrophic case")
    fig.savefig(rect/"displacement_vs_uncertainty.png",dpi=145)
    plt.close(fig)
    fig,grid=plt.subplots(2,2,figsize=(9,6),layout="constrained")
    for sid,role,index,centers in (("s1391","D28",14,("ideal","cranial/-5","cranial/+5")),
                                   ("s0344","retrospective",13,("ideal","cranial/+10","cranial/+15"))):
        card=data[role][sid][0]
        row=0 if sid=="s1391" else 1
        for center in centers:
            coords=[card["scores"][f"{center}/{r},0,0"][str(index)] for r in radii]
            for column,(f,limit) in enumerate((("gain",.5),("cost",2.5))):
                ax=grid[row,column]
                ax.plot(radii,[v[f] for v in coords],marker="o",label=center)
                ax.axhline(limit,color=".55",lw=1,ls="--")
                ax.set(title=f"{sid} candidate rank {index+1} · {f}",xlabel="Uncertainty radius (mm)")
                ax.legend(frameon=False)
    fig.savefig(rect/"diagnostic_candidate_curves.png",dpi=145)
    plt.close(fig)


def viewer(out):
    folder=out/"review"
    template=Path("workflows/multi_anatomy/stage1_multilane_viewer.html").read_text().replace(
        "Float32Array.from(decode(l.xyz,Int16Array),v=>v/10)",
        "Float32Array.from(decode(l.xyz,Float32Array),(v,i)=>v-l.origin[i%3])").replace(
        "Anatomy · evaluator only","Vertebral level")
    datasets = {"verification":{}, "evaluator":{}}
    camera={k:v.tolist() for k,v in cameras(np.array([[0,0,-1],[1,0,0],[0,-1,0]])).items()}
    for p in sorted((folder/"measured").glob("*.npz")):
        data=npz(p)
        xyz=data["xyz_mm"]
        origin=xyz.mean(0).tolist()
        layers={"A_fused":layer(xyz,origin,"A1 baseline",[.36,.61,.80],data["A1"])}
        for k,labels in data.items():
            if k.startswith("candidate_"):
                layers[k]=layer(xyz,origin,k.replace("_"," "),[.29,.79,.54],labels)
        for mode,scenes in datasets.items():
            ref={"reference":layer(xyz,origin,"Qualified evaluator labels",[.68,.68,.74],data["reference_level"])} if mode=="evaluator" else {}
            scenes[p.stem]={"layers":{**layers,**ref},"cameras":camera}
    for mode,scenes in datasets.items():
        p=folder/f"{mode}.html"
        p.write_text(template.replace("__DATA__",json.dumps(scenes,separators=(",",":"))).replace("</body>",
                    "<p>Diagnostic L5–S1 oracle. Compare A1 with existing completed candidates. All layers use the original measured XYZ.</p></body>"))


def explain(out, data):
    """Expose gate failures and spatial decisions for the affected candidates."""
    designs=study_settings()
    rows={}
    for cases in data.values():
        for sid,(selection,evaluation) in cases.items():
            potential=selection["support"].get("candidates",{})
            if not potential:
                continue
            item={}
            for i in potential:
                index=int(i)
                settings={}
                for key,(arm,center,_,radius) in designs.items():
                    value=selection["scores"].get(f"{center}/{','.join(map(str,radius))}",{}).get(i)
                    reasons=comparability(selection["comparability"][index],arm in ("U0","U2"))
                    if value is None:
                        reasons.append("no eligible spatial comparison")
                    else:
                        if value["gain"]<.5:
                            reasons.append("gain below 0.5")
                        if value["cost"]>2.5:
                            reasons.append("worst cost above 2.5")
                    if not reasons and selection["decisions"][key]!=index:
                        reasons.append("outscored by an admissible candidate")
                    settings[key]={"selected":selection["decisions"][key]==index,"reasons":reasons,"spatial":value}
                item[str(index+1)]=settings
            rows[sid]=item
    receipt(out/"replacement_explanations.json",rows)


def export(out):
    data={}
    for stage in STAGES:
        role,_=cohort(stage)
        cases=sealed(out/"evaluator"/f"{stage}.json")
        data.setdefault(role,{}).update({sid:(sealed(out/"selection"/stage/f"{sid}.json"),v) for sid,v in cases.items()})
    values=evaluate_grid(out,data)
    explain(out,data)
    plot(out,values,data)
    viewer(out)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("out",type=Path)
    export(p.parse_args().out)
