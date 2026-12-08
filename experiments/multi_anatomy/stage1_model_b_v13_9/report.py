"""Summarize measured representation, numbering and optimizer evidence."""

import argparse
import csv
from pathlib import Path

import numpy as np
from matplotlib import pyplot as plt

from experiments.multi_anatomy.stage1_model_b_v13_8.report import cluster_row, number_row, table
from workflows.multi_anatomy.stage1_landmark_v6_data import sealed
from workflows.multi_anatomy.stage1_landmark_v81_data import receipt
from workflows.multi_anatomy.stage1_landmark_v134a_evaluate import paired_targets, summary
from workflows.multi_anatomy.stage1_landmark_v138_graph import cohorts
from workflows.multi_anatomy.stage1_landmark_v138_run import release
from workflows.multi_anatomy.stage1_landmark_v139_run import ARMS, DIAGNOSTIC, out_of_fold, training_pair

CLUSTERS=("J0","JH","R2","JH-R2",*ARMS)
PARTS=("TP","SAP","SP","Sacrum")


def loss_curves(out):
    paired=training_pair(out)
    fig, axes=plt.subplots(2,2,figsize=(9,6),layout="constrained")
    with (out/"loss.csv").open("w",newline="") as stream:
        writer=csv.writer(stream)
        writer.writerow(("arm","epoch","total","semantic","instance","pull","push","reg","hard"))
        for arm,row in paired.items():
            curve=np.asarray(row["history"]["joint"])
            for i,v in enumerate(curve,1):
                writer.writerow((arm,i,*v))
            for ax,column,title in zip(axes.flat,(0,1,2,6),("Joint","Semantic","Instance","Hard-pair"),strict=True):
                ax.plot(np.arange(1,len(curve)+1),curve[:,column],label=arm)
                ax.set(title=title,xlabel="Epoch",ylabel="Loss")
                ax.grid(alpha=.2)
    axes[0,0].legend()
    fig.savefig(out/"loss_curves.png",dpi=150)
    plt.close(fig)
    return paired


def semantics(cases,arm):
    counts={}
    for i,p in enumerate(PARTS):
        true, estimated, correct=(sum(r["semantic"][arm]["four_class"]["classes"][str(i)][k] for r in cases)
                                 for k in ("true","predicted","correct"))
        counts[p]={"true":true,"predicted":estimated,"correct":correct,
                   "precision":correct/estimated if estimated else None,
                   "recall":correct/true if true else None,
                   "F1":2*correct/(true+estimated) if true+estimated else None}
    return counts


def measured_representation(out,root,ids):
    existing=release(root,"8")
    rows={}
    for sid in ids:
        row=sealed(existing/"graph"/sid/"evaluation.json")
        new={a:sealed(out/a/"graph"/sid/"evaluation.json") for a in ARMS}
        rows[sid]={"clustering":{**row["clustering"],**{a:v["clustering"] for a,v in new.items()}},
                   "semantic":{**row["semantic"],**{a:v["semantic"] for a,v in new.items()}},
                   "perfect":{**row["perfect"],**{a:v["oracle"]["oracle_correct"] for a,v in new.items()}},
                   "JH_anchor":row["anchor"],"new":new}
    return rows


def number_cases(root,out,role):
    upstream=release(root,"6b")
    v135=release(root,"5a")
    v138=release(root,"8")
    sources=[f"fold-{i}" for i in range(4)] if role=="D28" else [f"locked/{role}"]
    archive={}
    for f in sources:
        for sid,record in sealed(upstream/f/"evaluation.json")["cases"].items():
            archive[sid]={a+"/G0":{"score":x["scores"]["E0"],"pool":x["pools"]["old"]["raw_best"],
                        "propagated_pool":x["pools"]["old"]["propagated_best"],
                        "raw_top":x["audit"]["ranking"]["E0"]["raw_correct"]} for a,x in record.items()}
        if role=="D28":
            s2=sealed(v135/f/"evaluation.json")["cases"]
            for sid,rec in s2.items():
                archive[sid].update({a+"/S2":{"score":v["scores"]["S2"],
                    "pool":v["domain_analysis"]["0"]["pool_best"],
                    "raw_top":v["domain_analysis"]["0"]["ranking"]["S2"]["raw_correct"]} for a,v in rec.items()})
    folders=sources if role=="D28" else [f"historical/{role}"]
    for f in folders:
        for sid,row in sealed(v138/f/"S2/evaluation.json")["cases"].items():
            archive[sid]["JH-R2/S2"]=row
    for a in ARMS:
        data=out_of_fold(out,a) if role=="D28" else sealed(out/a/f"historical/{role}/S2/evaluation.json")["cases"]
        for sid,row in data.items():
            archive[sid][a+"/S2"]=row
    return archive


def anchor_stats(clusters,numbers,ids,arm):
    traces=[clusters[s]["new"][arm] for s in ids]
    fitted=[numbers[s][arm+"/S2"] for s in ids]
    errors=[r["anchor_edge_error_mm"] for r in traces if r["anchor_edge_error_mm"] is not None]
    corrected=[v["predicted_anchor"]["s"]-r["fitting"]["reference_edge"]["s"]
               for r,v in zip(traces,fitted,strict=True) if v["predicted_anchor"]["valid"] and r["fitting"]["reference_edge"]["valid"]]
    anchors=[r["anchor"] for r in traces]
    profiles=[r["profiles_agreeing"] for r in anchors]
    return {"measured_valid":sum(r["valid"] for r in anchors),"corrected_valid":sum(x["predicted_anchor"]["valid"] for x in fitted),
            "no_number_candidates":sum(x["count_candidates"]==0 for x in fitted),
            "median_support_vertices":float(np.median([r["component_vertices"] for r in anchors])),
            "median_profile_agreement":float(np.median(profiles)),
            "raw_bias":float(np.median(errors)) if errors else None,
            "raw_mae":float(np.mean(abs(np.asarray(errors)))) if errors else None,
            "corrected_bias":float(np.median(corrected)) if corrected else None,
            "corrected_mae":float(np.mean(abs(np.asarray(corrected)))) if corrected else None}


def compile_results(root,out):
    _,inv,roles=cohorts(root)
    lock=sealed(out/"selection.json")
    train=loss_curves(out)
    tables={"instances":[],"semantic":[],"numbering":[],"anchors":[],"contrasts":[],"preservation":[]}
    measured={}
    diagnostic={}
    per=[]
    for role,ids in roles.items():
        clusters=measured_representation(out,root,ids)
        numbers=number_cases(root,out,role)
        if set(numbers)!=set(ids):
            raise ValueError("Archive and new arms disagree on evaluation membership")
        groups={role:ids}
        if role=="D28":
            groups|={a:inv["groups"][a] for a in ("D16","D12-Graph")}
        for label,subset in groups.items():
            ms=[clusters[s] for s in subset]
            graph={}
            numbers_by_arm={}
            anchor={}
            gt=[]
            st=[]
            at=[]
            pt=[]
            for arm in CLUSTERS:
                rows=[cluster_row(r,arm) for r in ms]
                counts={k:sum(q[k] for q in rows) for k in rows[0]}
                parts={p:[sum(cluster_row(r,arm,(p,))[k] for r in ms)
                          for k in ("matched_50","matched_75","reference")] for p in PARTS[:3]}
                sem=semantics(ms,arm)
                perfect=sum(r["perfect"][arm] for r in ms)
                graph[arm]={**counts,"parts":parts,"semantics":sem,"perfect":perfect}
                gt.append([arm,f'{counts["matched_50"]}/{counts["reference"]} · {counts["matched_75"]}/{counts["reference"]}',
                     *(f"{a}/{q} · {b}/{q}" for a,b,q in parts.values()),counts["fragmented"],
                     counts["duplicate_pure_predictions"],counts["same_part_merges"],counts["cross_semantic_merges"],
                     counts["unsupported"],f"{perfect:,}"])
                st.append([arm,*(" · ".join(f'{d[k]:.1%}' if d[k] is not None else "—" for k in
                                           ("precision","recall","F1")) for d in sem.values())])
                if arm in ARMS:
                    anchor[arm]=anchor_stats(clusters,numbers,subset,arm)
                    at.append([arm,*[round(v,2) if isinstance(v,float) else v for v in anchor[arm].values()]])
                    traces=[r["new"][arm] for r in ms]
                    transition={k:sum(r["semantic_changes"]["JH"][k] for r in traces)
                                for k in ("preserved","gained","damaged")}
                    structure_transition={k:sum(len(r["structure_changes_vs_JH"][k]) for r in traces)
                                          for k in ("g0_matched_preserved","new_strict_recoveries","g0_matched_damaged")}
                    graph[arm]["semantic_vs_JH"]=transition
                    graph[arm]["structure_vs_JH"]=structure_transition
                    pt.append([arm,*transition.values(),*structure_transition.values(),
                               *np.round(np.median([r["confidence_quantiles"] for r in traces],axis=0),4)])
            jh_anchors=[r["JH_anchor"] for r in ms]
            jh_valid=sum(r["valid"] for r in jh_anchors)
            tables["instances"] += [f"**{label}**","",table(("Representation","Strict · 75%","TP","SAP","SP",
                   "Fragmented","Duplicates","Same-part merges","Cross-semantic merges","Unsupported","Perfect"),gt),""]
            tables["semantic"] += [f"**{label}**","",table(("Representation",*PARTS),st),""]
            tables["anchors"] += [f"**{label}**","",table(("Representation","Measured valid","Corrected valid",
                   "Empty pools","Median support","Median profile agreement","Raw signed median mm","Raw MAE mm",
                   "S1 signed median mm","S1 MAE mm"),at),"",
                   f"Archived JH and JH-R2 have identical measured Sacrum support with {jh_valid}/{len(subset)} valid anchors.",""]
            tables["preservation"] += [f"**{label}**","",table(("Representation","Semantic points preserved",
                   "Gained","Damaged","Strict structures preserved","Gained","Damaged",
                   "Confidence Q10","Q50","Q90"),pt),""]
            values=[]
            for m in numbers[subset[0]]:
                raw=[numbers[s][m] for s in subset]
                metrics=summary([r["score"] for r in raw])
                ret={"metrics":metrics,"pool":sum(r["pool"] for r in raw),"raw_top":sum(r["raw_top"] for r in raw),
                     "post_pool":sum(r["propagated_pool"] for r in raw) if all("propagated_pool" in r for r in raw) else None}
                if m.split("/")[0] in ARMS:
                    ret["preservation"]={a:{k:sum(r["transitions"][a][k] for r in raw)
                                               for k in ("gained","damaged","preserved")} for a in ("R2","JH")}
                    ret["rank_regret"]=ret["pool"]-ret["raw_top"]
                numbers_by_arm[m]=ret
                values.append([*number_row(m,ret),f'{metrics["exact_observed_chain"]}/{len(subset)}',
                               f'{metrics["domains"]["target_semantic"]["overall_accuracy_anatomy_macro"]:.1%}',
                               f'{metrics["domains"]["target_semantic"]["assignment_coverage"]:.1%}',
                               ret.get("preservation",{}).get("R2",{}).get("damaged","—")])
            tables["numbering"] += [f"**{label}**","",table(("Method","Correct / target","Correct / assigned","Correct part and level",
                          "Strict · 75%","L5","Shifts","Worst · median","Raw selected · raw pool · propagated pool",
                          "Perfect","Exact chain","Macro","Assigned coverage","R2 labels damaged"),values),""]
            contrasts={}
            for arm,control in (("J-Mixed","J-Long"),("J-Mixed-R2","J-Long-R2")):
                baseline=[control+"/S2","R2/G0"]
                if role=="D28":
                    baseline+=["R2/S2","JH/S2","JH-R2/S2"]
                for b in baseline:
                    a=arm+"/S2"
                    x,y=({s:numbers[s][m]["score"] for s in subset} for m in (a,b))
                    r=paired_targets(x,y,draws=10000,seed=6139)["target_overall"]
                    contrasts[f"{a} vs {b}"]=r
                    lo,hi=r["micro_95_interval"]
                    tables["contrasts"].append(f"| {label} | {a} vs {b} | {r['micro_difference']*100:+.2f} | {lo*100:+.2f} to {hi*100:+.2f} |")
            measured[label]={"clustering":graph,"numbering":numbers_by_arm,"anchors":anchor,
                             "JH_valid_anchors":jh_valid,"contrasts":contrasts}
        for sid in sorted(ids):
            z=numbers[sid]
            q=z["R2/G0"]["score"]["domains"]["target_semantic"]["qualified"]
            score=lambda a:z[a]["score"]["domains"]["target_semantic"]["correct"]
            strict=[cluster_row(clusters[sid],a)["matched_50"] for a in CLUSTERS]
            per.append([role,sid,q,*strict,*[score(m) for m in ("R2/G0","JH/G0",*(a+"/S2" for a in ARMS))]])
            if sid in DIAGNOSTIC:
                diagnostic[sid]={"role":role,"qualified":q,"numbering":z,
                    "structures":{a:k for a,k in zip(CLUSTERS,strict,strict=True)},
                    "perfect":clusters[sid]["perfect"],"semantic":semantics([clusters[sid]],"J-Mixed"),
                    "anchors":{"JH":clusters[sid]["JH_anchor"],
                               **{a:clusters[sid]["new"][a]["anchor"] for a in ARMS}}}
    header=("Cohort","Anatomy","Qualified",*[a+" strict" for a in CLUSTERS],"R2/G0","JH/G0",*[a+"/S2" for a in ARMS])
    with (out/"per_anatomy.csv").open("w",newline="") as stream:
        writer=csv.writer(stream)
        writer.writerow(header)
        writer.writerows(per)
    tables["per_anatomy"]=[table(header,per)]
    tables["contrasts"]=["| Cohort | Contrast | Correct-point difference (pp) | Paired 95% interval (pp) |",
                         "| --- | --- | --- | --- |",*tables["contrasts"]]
    for name,lines in tables.items():
        (out/f"{name}.md").write_text("\n".join(lines).rstrip()+"\n")
    receipt(out/"results.json",{"cohorts":measured,"diagnostics":diagnostic,"training":train,
           "retained":lock["retained"],"strongest_J_Mixed":lock["strongest_J_Mixed"],
           "anatomy_oracle":lock["frozen_anatomy_oracle"]})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    compile_results(a.root,a.out)
