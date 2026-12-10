"""Export the V15.5 decision, frozen rankings, and measured review panels."""

import argparse
import csv
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import matplotlib.pyplot as plt
import numpy as np

from run_stage1_confirmation import file_sha256
from workflows.multi_anatomy.stage1_landmark_v6_data import sealed
from workflows.multi_anatomy.stage1_landmark_v81_data import emit, receipt
from workflows.multi_anatomy.stage1_landmark_v92_evaluate import npz
from workflows.multi_anatomy.stage1_landmark_v134a_evaluate import paired_targets
from workflows.multi_anatomy.stage1_transition_v154_evaluate import points
from workflows.multi_anatomy.stage1_transition_v155 import AXIS, METHODS, SCENARIOS, STAGES, V152, V153, V154, ordered
from workflows.multi_anatomy.stage1_transition_v155_association import canonical

SPEC_DIR = Path(__file__).parent.relative_to(Path.cwd()) if Path(__file__).is_absolute() else Path(__file__).parent


def table(path, rows):
    keys = dict.fromkeys(k for row in rows for k in row)
    with path.open("w",newline="") as out:
        writer = csv.DictWriter(out,fieldnames=list(keys),lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def load_cases(out):
    return {sid:{**row,"stage":stage} for stage in STAGES
            for sid,row in sealed(out/"evaluation"/f"{stage}.json").items()}


def flatten_scores(record, original):
    report = record["score"]
    target = points(record)
    ratio = lambda a,b: a/b if b else 0.
    return {**{k:target[k] for k in ("qualified","correct","assigned","part_level_correct")},
        "accuracy":ratio(target["correct"],target["qualified"]),
        "assigned_accuracy":ratio(target["correct"],target["assigned"]),
        "coverage":ratio(target["assigned"],target["qualified"]),
        "strict":report["numbered_50"],"coverage_75":report["numbered_75"],
        "eligible_structures":report["eligible_instances"],"l5_correct":int(report["L5_first_correct"]),
        "l5_eligible":int(report["five_observed"]),"systematic_shift":int(bool(report["target_shift"]["shift"])),
        "catastrophic_new":int(target["correct"]<.2*target["qualified"]<=points(original)["correct"]),
        **{f"{ref}_{k}":v for ref,r in record["transitions"].items() for k,v in r.items()}}


def summarize(out, cases):
    per_anatomy = []
    association = []
    stress = []
    for sid,row in cases.items():
        head = {"anatomy":sid,"cohort":row["cohort"]}
        per_anatomy.append({**head,"scenario":"archived","arm":"A1","union_completed":row["best_union"],
                            "perfect":row["perfect"],**flatten_scores(row["original"],row["original"])})
        for scenario,item in row["scenarios"].items():
            association.append({**head,"scenario":scenario,**{k:v for k,v in item.items() if k not in ("arms","stress")},
                                "exact_repeats":item["observed_pairs"]-item["unique_pairs"]})
            for arm,row_arm in item["arms"].items():
                per_anatomy.append({**head,"scenario":scenario,"arm":arm,"union_completed":row["best_union"],
                    "union_raw":row["raw_union"],"perfect":row["perfect"],"regret":row_arm["regret"],
                    "best_rank":row_arm["rank"],"candidate_pairs":row_arm["pairwise"].get("all",{}).get("pairs",0),
                    "ranking_agreement":row_arm["agreement"],
                    **{f"{kind}_{key}":value for kind,pairs in row_arm["pairwise"].items() for key,value in pairs.items()},
                    **flatten_scores(row_arm["point_evaluation"],row["original"])})
            for perturbation,methods in item["stress"].items():
                for arm,m in methods.items():
                    stress.append({**head,"scenario":scenario,"perturbation":perturbation,"arm":arm,
                        **{k:v for k,v in m.items() if k not in ("top5","pairwise")}})
    for stage in STAGES:
        for row in sealed(out/"merge_audit"/"evaluator"/f"{stage}.json"):
            stress.append({"cohort":cases[row["anatomy"]]["cohort"],"perturbation":"merge touching",
                           **{k:v for k,v in row.items() if k not in ("top5","pairwise")}})
    table(out/"per_anatomy_discrimination.csv",per_anatomy)
    table(out/"association_inventory_evaluator.csv",association)
    table(out/"stress_by_anatomy.csv",stress)
    aggregates = []
    bounds = []
    for cohort in ("D28","calibration","retrospective"):
        members={sid:r for sid,r in cases.items() if r["cohort"]==cohort}
        original={sid:r["original"]["score"] for sid,r in members.items()}
        for scenario in ("archived",*SCENARIOS):
            for arm in (("A1",) if scenario=="archived" else METHODS):
                selections = [r for r in per_anatomy if (r["cohort"],r["scenario"],r["arm"])==(cohort,scenario,arm)]
                mean = lambda key: np.mean([r[key] for r in selections if r.get(key) is not None]) if any(
                    r.get(key) is not None for r in selections) else None
                totals={k:sum(r[k] for r in selections) for k in
                    ("correct","assigned","qualified","strict","coverage_75","eligible_structures","l5_correct",
                     "l5_eligible","systematic_shift","catastrophic_new","A1_damaged","A1_gained","A1_preserved",
                     "R2_damaged","R2_gained","R2_preserved")}
                ranking={k:mean(k) for k in ("all_accuracy","same_support_accuracy","changed_support_accuracy",
                                            "ranking_agreement","regret")}
                rank=[r["best_rank"] for r in selections if r.get("best_rank") is not None]
                aggregates.append({"cohort":cohort,"scenario":scenario,"arm":arm,"anatomies":len(selections),
                    **totals,**ranking,"median_best_rank":np.median(rank) if rank else None,
                    "accuracy":totals["correct"]/totals["qualified"],
                    "assigned_accuracy":totals["correct"]/max(1,totals["assigned"]),
                    "coverage":totals["assigned"]/totals["qualified"],
                    "A1_damage_fraction":totals["A1_damaged"]/max(1,totals["A1_damaged"]+totals["A1_preserved"]),
                    "R2_damage_fraction":totals["R2_damaged"]/max(1,totals["R2_damaged"]+totals["R2_preserved"])})
                if scenario!="archived":
                    actual={s:r["scenarios"][scenario]["arms"][arm]["point_evaluation"]["score"] for s,r in members.items()}
                    bounds.append({"cohort":cohort,"scenario":scenario,"arm":arm,
                                   "diagnostic_top_vs_A1":paired_targets(actual,original)})
    table(out/"cohort_metrics.csv",aggregates)
    receipt(out/"paired_bootstrap.json",bounds)
    inventory = []
    for sid,row in cases.items():
        inventory.append({"anatomy":sid,"cohort":row["cohort"],"qualified":row["qualified"],"A1":points(row["original"])["correct"],
            "archived_M0_S2":row["archive_s2_correct"],"A1_pool_completed":row["A1_ceiling"]["completed"],
            "union_candidates":row["num_candidates"],"union_raw":row["raw_union"],"union_completed":row["best_union"],
            "perfect":row["perfect"],**row["archived_ceiling"]})
    table(out/"ceilings.csv",inventory)
    totals = []
    for scenario in SCENARIOS:
        for arm in ("T0","T2","T3"):
            for perturbation in sorted({r["perturbation"] for r in stress}):
                rs = [r for r in stress if (r["scenario"],r["arm"],r["perturbation"])==(scenario,arm,perturbation)]
                totals.append({"scenario":scenario,"arm":arm,"perturbation":perturbation,"anatomies":len(rs),"merged_anatomies":sum(r.get("merged",False) for r in rs),
                    "any_score_change":sum(r["max_score_change"]>1e-10 for r in rs),
                    "maximum_score_change":max(r["max_score_change"] for r in rs),
                    **{k:sum(r[k] for r in rs) for k in ("changed_score_order","reversed","candidate_pairs","top_changed")}})
    table(out/"stress_summary.csv",totals)
    totals = {s:{"groups":sum(r["groups"] for r in association if r["scenario"]==s),
                 "identities":sum(r["physical"] for r in association if r["scenario"]==s),
                 "anatomies_with_fragmentation":sum(r["fragmented"]>0 for r in association if r["scenario"]==s)}
              for s in SCENARIOS}
    if [tuple(totals[s][k] for k in ("groups","identities")) for s in SCENARIOS]!=[(392,169),(201,147)]:
        raise ValueError("V15.4 evaluator fragmentation counts changed")
    if totals["B1"]["anatomies_with_fragmentation"]!=44:
        raise ValueError("V15.4 ideal fragmentation extent changed")
    receipt(out/"association_reproduction.json",totals)


def heatmap(out,cases):
    ids=sorted(cases,key=lambda s:(cases[s]["cohort"],s))
    columns = (("A1 emitted","Archived M0 S2 emitted"),
               ("B2 T0 top","B2 T1 top","B2 T2 top","B2 T3 top"),
               ("A1 pool","Collected union","Perfect Cluster"))
    values = ([(points(r["original"])["correct"],r["archive_s2_correct"]) for r in map(cases.get,ids)],
              [[r["scenarios"]["B2"]["arms"][k]["correct"] for k in METHODS[1:]] for r in map(cases.get,ids)],
              [(r["A1_ceiling"]["completed"],r["best_union"],r["perfect"]) for r in map(cases.get,ids)])
    fig, axs=plt.subplots(1,3,figsize=(13,14),sharey=True,layout="constrained",
                          gridspec_kw={"width_ratios":[2,4,3]})
    for ax,cols,num,title in zip(axs,columns,values,("Archived emissions","Diagnostic rankings","Evaluator ceilings"),strict=True):
        a=np.asarray(num)/np.array([cases[s]["qualified"] for s in ids])[:,None]
        image=ax.imshow(a,aspect="auto",cmap="viridis",vmin=0,vmax=1)
        ax.set_xticks(range(len(cols)),cols,rotation=27,ha="right")
        ax.set_title(title)
        for i,j in np.ndindex(a.shape):
            ax.text(j,i,str(num[i][j]),ha="center",va="center",fontsize=6,
                    color="black" if a[i,j]>.66 else "white")
    axs[0].set_yticks(range(len(ids)),ids,fontsize=8)
    fig.colorbar(image,ax=axs,shrink=.7,label="Correct fraction of qualified points")
    fig.savefig(out/"anatomy_heatmap.png",dpi=155)
    plt.close(fig)


def local_plot(path, cloud, panels):
    fig=plt.figure(figsize=(5*len(panels),5),layout="constrained")
    for i,(title,groups,colors) in enumerate(panels,1):
        ax=fig.add_subplot(1,len(panels),i,projection="3d")
        ids=cloud["membership"]>=0
        ax.scatter(*(cloud["xyz_mm"][ids]*AXIS).T,c=cloud["membership"][ids],s=.9,alpha=.14,cmap="tab20")
        for group,color in zip(groups,colors,strict=True):
            for p in group["pairs"]:
                ax.plot(*np.asarray(p).T,marker=".",ms=3,color=color,lw=1)
        ax.set(xlabel="Cranial (mm)",ylabel="Lateral (mm)",zlabel="Posterior (mm)",title=title)
    fig.savefig(path,dpi=150,bbox_inches="tight",pad_inches=.18)
    plt.close(fig)


def case_panels(root,out,cases):
    plan=sealed(out/"protocol.json")
    scale=np.asarray(sealed(root/V154/"protocol.json")["association_scale_mm"])
    ranks=[]
    paths={name:out/"review"/name for name in ("anonymous","evaluator")}
    for folder in paths.values():
        folder.mkdir(parents=True,exist_ok=True)
    palette=plt.get_cmap("tab20")
    for sid in plan["cases"]:
        case=cases[sid]
        stage=case["stage"]
        card=sealed(out/"anonymous"/stage/f"{sid}.json")
        evaluator=sealed(out/"identity_evaluator"/stage/f"{sid}.json")
        maps=npz(out/"maps"/stage/f"{sid}.npz")
        eval_maps=npz(out/"maps"/stage/f"{sid}_evaluator.npz")
        np.testing.assert_array_equal(maps["vertex_index"],eval_maps["vertex_index"])
        s2=[h["union_s2"] for h in card["candidates"]]
        for scenario, item in card["scenarios"].items():
            scores={"S2":s2,**item["scores"],"T1":evaluator[scenario]["T1"]}
            for arm,values in scores.items():
                for rank,i in enumerate(ordered(values,s2,plan["comparison_epsilon"]),1):
                    h=card["candidates"][i]
                    ranks.append({"anatomy":sid,"scenario":scenario,"arm":arm,"rank":rank,"id":i,
                        "anchor":h["anchor_index"],"raw":case["raw_utility"][i],"completed":case["candidate_utility"][i],
                        "point_utility":case["candidate_utility"][i]/case["qualified"],"compatibility":values[i],
                        "S2":s2[i],"raw_clusters":len(h["labels"]),"completed_clusters":len(h["completed"]),
                        "original_archive":h["archives"][0]["source"]})
            top=case["scenarios"][scenario]["arms"]["T3"]["top"]
            if top is None:
                continue
            groups=item["groups"]
            score=item["details"][top]
            labels=lambda n:[palette(i%20) for i in range(n)]
            by_geometry=canonical([{**g,"pairs":np.asarray(g["pairs"])} for g in groups],scale)
            slot_colors=lambda a:[palette(2*i) if i is not None else "#a9a9a9" for i in a]
            local_plot(paths["anonymous"]/f"{sid}_{scenario}_pairs.png",maps,[
                (f"T0 · {len(groups)} anonymous groups",groups,labels(len(groups))),
                (f"T3 · local assignments for map {top}",by_geometry,slot_colors(score["T3"]["assigned"]))])
            refs=[g for _,g in evaluator[scenario]["reference_groups"]]
            local_plot(paths["evaluator"]/f"{sid}_{scenario}_identity.png",maps,[
                (f"T0 · {len(groups)} anonymous groups",groups,labels(len(groups))),
                (f"T1 diagnostic · {len(refs)} physical transitions",refs,labels(len(refs)))])
            winning=case["scenarios"][scenario]["arms"]["T0"]["top"]
            best=max(range(len(case["candidate_utility"])),key=case["candidate_utility"].__getitem__)
            chosen=list(dict.fromkeys([i for i in (case["baseline_index"],winning,best) if i is not None]))
            if sid=="s1405":
                chosen=list(dict.fromkeys([*chosen,*[case["candidate_utility"].index(n) for n in (773,892,896)]]))
            fig,axes=plt.subplots(1,len(chosen),figsize=(3.3*len(chosen),4),squeeze=False,layout="constrained")
            for ax,i in zip(axes[0],chosen,strict=True):
                matrix=np.asarray(item["details"][i]["T0"])
                if matrix.size:
                    im=ax.imshow(matrix,vmin=0,vmax=1,cmap="magma",aspect="auto")
                    ax.set(xlabel="Observation group",ylabel="Candidate adjacent pair")
                ax.set_title(f'Map {i} · {case["candidate_utility"][i]} correct')
            fig.savefig(paths["evaluator"]/f"{sid}_{scenario}_compatibility.png",dpi=135)
            plt.close(fig)
        layers={"A1 archived":maps["A1"],"B2 T0 diagnostic":maps["B2_T0_diagnostic_top"],
                "B2 T3 diagnostic":maps["B2_T3_diagnostic_top"],"Union ceiling":eval_maps["diagnostic_union_ceiling"]}
        actual = {}
        if sid=="s1391":
            p=root/V152/"review/maps/measured/s1391.npz"
            actual["C1_U3_5"]=npz(p)["B2_U3_5"]
        if sid=="s1233":
            p=root/V154/"maps/study/retrospective/s1233.npz"
            actual["archived_M0_S2"]=npz(p)["B1_M0_S2"]
        if actual:
            saved=npz(p)
            for k in ("xyz_mm","vertex_index","membership"):
                np.testing.assert_array_equal(maps[k],saved[k])
            layers.update(actual)
            emit(out/"maps"/stage/f"{sid}_archived_emissions.npz",
                 **{k:maps[k] for k in ("xyz_mm","vertex_index","membership","A1")},**actual)
        fig,axes=plt.subplots(1,len(layers),figsize=(3.15*len(layers),4.4),layout="constrained")
        xyz=maps["xyz_mm"]*AXIS
        target=eval_maps["qualified"]
        for ax,(name,levels) in zip(axes,layers.items(),strict=True):
            ax.scatter(xyz[:,1],xyz[:,0],s=1,c="#b0b0b0",alpha=.14)
            ax.scatter(xyz[target,1],xyz[target,0],s=3,c=levels[target],cmap="turbo",vmin=0,vmax=5)
            correct=int(np.sum(target & (levels==eval_maps["reference_level"])))
            ax.set(title=f"{name}\n{correct}/{case['qualified']} correct",xlabel="Lateral (mm)",ylabel="Cranial (mm)")
        fig.savefig(paths["evaluator"]/f"{sid}_measured_maps.png",dpi=135)
        plt.close(fig)
    table(out/"diagnostic_candidate_rankings.csv",ranks)


def package(root,out):
    files={SPEC_DIR/"START_HERE.md":"START_HERE.md"}
    for pattern in ("workflows/multi_anatomy/*v155*.py","workflows/multi_anatomy/stage1_transition_v154_oracle.py",
                    "docs/research/PHASE1_MODEL_B_V15_5_*","tests/test_stage1_transition_v155.py",
                    "hpg/jobs/stage1_model_b_v15_5.sbatch",str(SPEC_DIR/"*.py"),str(SPEC_DIR/"*.json")):
        files.update({p:str(p) for p in Path().glob(pattern) if p.is_file()})
    for pattern in ("*.json","*.sha256","*.csv","*.png","*.txt","*.psv","*.log","anonymous/**/*",
                    "identity_evaluator/**/*","evaluation/**/*","maps/**/*","review/**/*","timing/**/*","merge_audit/**/*"):
        files.update({p:str(p.relative_to(out)) for p in out.glob(pattern)
                      if p.is_file() and not p.name.startswith("MODEL_B_V15_5_REVIEW")})
    source_files = {"V15.4":[root/V154/k for k in ("protocol.json","observation_freeze.json","observability.json",
                     "reproduction.json","association_audit_evaluator.csv")]+[root/V154/"fit"/f"{s}.json" for s in STAGES],
                    "V15.3":[root/V153/"protocol.json",root/V153/"detector_reproduction.json"],
                    "V15.2":[root/V152/"policy.json",root/V152/"inference_freeze.json",root/V152/"integration_freeze.json"]}
    for p in (root/V154/"observations").glob("*/*"):
        if p.is_file():
            files[p]=f"sealed_sources/V15.4/{p.relative_to(root/V154)}"
    for label, paths in source_files.items():
        files.update({p:f"sealed_sources/{label}/{p.name}" for p in paths})
    sums=out/"SHA256SUMS"
    names=sorted(files,key=files.get)
    sums.write_text("".join(f"{file_sha256(p)}  {files[p]}\n" for p in names))
    target=out/"MODEL_B_V15_5_REVIEW.zip"
    with ZipFile(target,"w",ZIP_DEFLATED,compresslevel=3) as outzip:
        outzip.write(sums,sums.name)
        for p in names:
            outzip.write(p,files[p])
    target.with_suffix(".zip.sha256").write_text(f"{file_sha256(target)}  {target.name}\n")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("out",type=Path)
    parser.add_argument("action",choices=("review","tables","panels","package"))
    a=parser.parse_args()
    if a.action in ("review","tables","panels"):
        cases=load_cases(a.out)
        if len(cases)!=44:
            raise ValueError("Incomplete exposed cohort")
        if a.action!="panels":
            summarize(a.out,cases)
        if a.action=="review":
            heatmap(a.out,cases)
        if a.action!="tables":
            case_panels(a.root,a.out,cases)
    else:
        package(a.root,a.out)


if __name__=="__main__":
    main()
