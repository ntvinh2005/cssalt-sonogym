"""Write cohort and anatomy tables with separate measured predictions and ceilings."""

import argparse
import csv
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from run_stage1_confirmation import file_sha256
from workflows.multi_anatomy.stage1_landmark_v6_data import sealed
from workflows.multi_anatomy.stage1_landmark_v81_data import receipt
from workflows.multi_anatomy.stage1_landmark_v134a_evaluate import paired_targets, summary
from workflows.multi_anatomy.stage1_landmark_v151 import STAGES


def table(path,rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def domain(record):
    return record["score"]["domains"]["target_semantic"]


def diagnostic_table(out):
    rows=[]
    for stage in STAGES:
        for sid,row in sealed(out/"diagnostics"/f"{stage}.json").items():
            if "diagnosis" not in row:
                continue
            d=row["diagnosis"]
            tracks=list(d["track"].values())
            paths=lambda stage: sum(t["stage"][stage]["best"] for t in tracks)
            rows.append({"anatomy":sid,"stage":stage,"qualified":row["qualified"],"A1":row["A1"],
              "perfect":row["perfect"],"impurity_or_unrepresented":d["cluster_impurity_or_unrepresented"],
              "untracked_oracle":d["untracked_cluster_oracle"],
              "track_eligible_oracle":sum(t["eligible_cluster_oracle"] for t in tracks),
              "pure_same_track_inversions":sum(len(t["pure_order_inversions"]) for t in tracks),
              **{"per_track_"+name:paths(name) for name in ("pre_track_output_cap","forward","backward",
                    "independent_alignment_options","repaired_alignment_options")},
              "retained_alignments":d["relative_alignments"],"legal_starts":len(d["legal_starts"]),
              "before_final_alignment_beam":d["best_before_final_alignment_beam"],
              "before_sacrum":d["best_before_sacrum"],"after_sacrum":d["best_after_sacrum"],
              "after_start_cap":d["best_after_start_cap"],"G0_raw":row["raw"],"G0_completed":row["completed"]})
    table(out/"diagnostics.csv",rows)


def aggregate(out):
    damage_limit=sealed(out/"protocol.json")["damage_limit"]
    modes={}
    files={}
    for mode in ("ideal","detector"):
        existing=[out/"evaluation"/mode/f"{stage}.json" for stage in STAGES
                  if (out/"evaluation"/mode/f"{stage}.sha256").exists()]
        if not existing:
            continue
        datasets={s:r for p in existing for s,r in sealed(p).items()}
        files.update({str(p.relative_to(out)):file_sha256(p) for p in existing})
        modes[mode]=datasets
    grouped={}
    inventory=[]
    emissions=[]
    for mode,datasets in modes.items():
        for sid,r in datasets.items():
            for arm,d in {"G0":r["G0"],**r["arms"]}.items():
                inventory.append({"scope":mode,"anatomy":sid,"cohort":r["cohort"],
                    "qualified":r["qualified"],"perfect":r["perfect"],"A1":domain(r["original"])["correct"],
                    "method":arm,"raw_ceiling":d["raw"],"completed_ceiling":d["completed"],
                    "gap_remaining":r["perfect"]-d["completed"],"gain_over_G0":d["completed"]-r["G0"]["completed"],
                    "feature_changed":d.get("feature_audit",{}).get("changed"),
                    **d.get("stages",{}),
                    **{f"{policy}_correct":domain(rec)["correct"] for policy,rec in d.get("choices",{}).items()}})
            for arm,d in r["arms"].items():
                for policy,rec in d["choices"].items():
                    point=domain(rec)
                    scores=rec["score"]
                    emissions.append({"scope":mode,"anatomy":sid,"cohort":r["cohort"],"generator":arm,"policy":policy,
                        "qualified":point["qualified"],"assigned":point["assigned"],"correct":point["correct"],
                        "L5_correct":scores["anchor"]["L5_start_correct"] if "L5_start_correct" in scores["anchor"] else scores["L5_first_correct"],
                        "systematic_shift":scores["domain_systematic_shifts"]["target_semantic"],
                        "strict_structures":scores["numbered_50"],"eligible_structures":scores["eligible_instances"],
                        **{f"{base}_{k}":v for base,transition in rec["transitions"].items()
                           for k,v in transition.items()}})
        for group in sorted({r["cohort"] for r in datasets.values()}):
            rows={s:r for s,r in datasets.items() if r["cohort"]==group}
            baseline={s:r["original"] for s,r in rows.items()}
            group_result={"anatomies":len(rows),"qualified":sum(r["qualified"] for r in rows.values()),
                "perfect":sum(r["perfect"] for r in rows.values()),"arms":{}}
            for arm in ("G0",*next(iter(rows.values()))["arms"]):
                arm_rows={s:(r["G0"] if arm=="G0" else r["arms"][arm]) for s,r in rows.items()}
                policies={"A1":baseline} if arm=="G0" else {
                    policy:{s:d["choices"][policy] for s,d in arm_rows.items()}
                    for policy in next(iter(arm_rows.values()))["choices"]}
                values={}
                for policy,cases in policies.items():
                    reports={s:r["score"] for s,r in cases.items()}
                    a1_scores={s:r["score"] for s,r in baseline.items()}
                    transitions={key:{f:sum(r["transitions"][key][f] for r in cases.values())
                        for f in ("gained","damaged","preserved")} for key in ("A1","R2")}
                    catastrophic=[s for s,r in cases.items() if domain(r)["correct"]<.2*domain(r)["qualified"]
                                  and domain(baseline[s])["correct"]>=.2*domain(baseline[s])["qualified"]]
                    guards={key:{"damage_fraction":d["damaged"]/max(1,d["preserved"]+d["damaged"]),
                                 "passed":d["damaged"]<=damage_limit*(d["preserved"]+d["damaged"])}
                            for key,d in transitions.items()}
                    values[policy]={"score":summary(reports),
                        "preservation_guards":guards,"transitions":transitions,"new_catastrophic":catastrophic,
                        "paired_vs_A1":paired_targets(reports,a1_scores)}
                group_result["arms"][arm]={"raw":sum(d["raw"] for d in arm_rows.values()),
                    "completed":sum(d["completed"] for d in arm_rows.values()),"emitted":values,
                    "ceilings_by_anatomy":{s:d["completed"] for s,d in arm_rows.items()}}
            grouped[f"{mode}/{group}"]=group_result
    table(out/"per_anatomy.csv",inventory)
    table(out/"emissions.csv",emissions)
    result={"input_hashes":files,"cohorts":grouped}
    receipt(out/"results.json",result)
    return modes


def heatmap(out,data):
    cases=sorted(data,key=lambda s:(data[s]["cohort"]!="D28",data[s]["cohort"],s))
    labels=["A1 actual","G1 S2","G2 S2","G1 U2","G1 U3","G2 U2","G2 U3",
            "G0 ceiling","G1 control ceiling","G1 ideal ceiling","G2 control ceiling","G2 ideal ceiling","Cluster ceiling"]
    fig,(a,b)=plt.subplots(1,2,figsize=(15,15),gridspec_kw={"width_ratios":[7,6]},layout="constrained")
    rows=[]
    for s in cases:
        r=data[s]
        d=r["arms"]
        rows.append([domain(r["original"])["correct"],*(domain(d[arm]["choices"][policy])["correct"]
                     for arm,policy in (("ideal/G1","S2"),("ideal/G2","S2"),("ideal/G1","U2/5"),
                          ("ideal/G1","U3/5"),("ideal/G2","U2/5"),("ideal/G2","U3/5"))),
                     r["G0"]["completed"],*(d["ideal/"+m]["completed"] for m in
                         ("G1-control","G1","G2-control","G2")),r["perfect"]])
    values=np.array(rows)/np.array([data[s]["qualified"] for s in cases])[:,None]
    for ax,start,stop,title in ((a,0,7,"Emitted numbering"),(b,7,13,"Evaluator ceilings")):
        im=ax.imshow(values[:,start:stop],cmap="viridis",vmin=0,vmax=1,aspect="auto")
        ax.set_xticks(range(stop-start),labels[start:stop],rotation=40,ha="right")
        ax.set_yticks(range(len(cases)),cases if ax==a else [])
        ax.set_title(title)
        for i in range(len(cases)):
            for j in range(start,stop):
                ax.text(j-start,i,str(rows[i][j]),ha="center",va="center",fontsize=6,
                        color="black" if values[i,j]>.65 else "white")
    fig.colorbar(im,ax=[a,b],label="Fraction of qualified points correct",shrink=.6)
    fig.suptitle("V15.3 · 44 exposed anatomies · counts on the frozen point domain")
    fig.savefig(out/"anatomy_heatmap.png",dpi=170)
    plt.close(fig)


def map_panel(out):
    figure_dir=out/"map_panels"
    figure_dir.mkdir(exist_ok=True)
    for p in sorted((out/"maps").glob("*/*/*.npz")):
        if p.stem.endswith("_evaluator"):
            continue
        with np.load(p,allow_pickle=False) as a, np.load(p.with_name(p.stem+"_evaluator.npz"),allow_pickle=False) as b:
            np.testing.assert_array_equal(a["vertex_index"],b["vertex_index"])
            xyz=a["xyz_mm"]
            approach=[k for k in b.files if k.endswith("_ceiling") and k!="original_ceiling"]
            variants=[("A1 actual",a["A1"])]
            if "original_ceiling" in b:
                variants.append(("Archived candidate ceiling",b["original_ceiling"]))
            variants.extend((f"{k.replace('_ceiling','')} · ceiling",b[k]) for k in approach)
            variants.extend((f"{k} · emitted",a[k]) for k in a.files if k not in {"A1","xyz_mm","vertex_index","membership"})
            distinct=[]
            for name,labels in variants:
                if distinct and any(np.array_equal(labels,old) and ("ceiling" in name)==("ceiling" in title)
                                    for title,old in distinct):
                    continue
                distinct.append((name,labels))
            ncol=min(4,len(distinct))
            fig,axes=plt.subplots((len(distinct)+ncol-1)//ncol,ncol,figsize=(3.5*ncol,3.6*((len(distinct)+ncol-1)//ncol)),
                                  squeeze=False,layout="constrained")
            for ax in axes.flat:
                ax.set_visible(False)
            for ax,(name,levels) in zip(axes.flat,distinct):
                ax.set_visible(True)
                ax.scatter(xyz[:,1],-xyz[:,0],c=np.nan_to_num(levels),s=2,cmap="tab10",vmin=0,vmax=9)
                ax.set(title=name,xlabel="Lateral (mm)",ylabel="Cranial (mm)",aspect="equal")
            fig.suptitle(f"{p.stem} · Original measured vertices · level 0 is unassigned")
            fig.savefig(figure_dir/f"{p.parents[1].name}-{p.stem}.png",dpi=125)
            plt.close(fig)


def package(out):
    study=Path("experiments/multi_anatomy/stage1_model_b_v15_3")
    source_patterns=("docs/research/PHASE1_MODEL_B_V15_3_*.md","workflows/multi_anatomy/*v153*.py",
                     "workflows/multi_anatomy/stage1_landmark_v134a_ordinal.py","tests/test_stage1_landmark_v153.py",
                     str(study/"*.py"),str(study/"*.json"),str(study/"*.sbatch"))
    files={str(study/"START_HERE.md"): "START_HERE.md"}
    for pattern in source_patterns:
        files.update({str(p):str(p) for p in Path().glob(pattern) if p.is_file()})
    for pattern in ("*.json","*.sha256","*.csv","*.png","*.txt","*.psv","*.log","logs/*","reproduction/*",
                    "diagnostics/*","actors/**/*","evaluation/**/*","maps/**/*","map_panels/*"):
        files.update({str(p):str(p.relative_to(out)) for p in out.glob(pattern)
                      if p.is_file() and not p.name.startswith("MODEL_B_V15_3_REVIEW")})
    ordered=sorted(files,key=files.get)
    inventory=out/"SHA256SUMS"
    inventory.write_text("".join(f"{file_sha256(Path(p))}  {files[p]}\n" for p in ordered))
    target=out/"MODEL_B_V15_3_REVIEW.zip"
    with ZipFile(target.with_suffix(".tmp"),"w",ZIP_DEFLATED,compresslevel=3) as z:
        z.write(inventory,inventory.name)
        for path in ordered:
            z.write(path,files[path])
    with ZipFile(target.with_suffix(".tmp")) as z:
        if z.testzip() or len(z.namelist())!=len(ordered)+1:
            raise ValueError("Incomplete review archive")
    target.with_suffix(".tmp").replace(target)
    digest=file_sha256(target)
    target.with_suffix(".zip.sha256").write_text(f"{digest}  {target.name}\n")
    print(digest,len(ordered))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("out",type=Path)
    p.add_argument("stage",choices=("diagnostics","tables","package"))
    args=p.parse_args()
    if args.stage=="diagnostics":
        diagnostic_table(args.out)
    elif args.stage=="tables":
        diagnostic_table(args.out)
        modes=aggregate(args.out)
        if len(modes["ideal"])!=44:
            raise ValueError("Heatmap requires 44 anatomies")
        heatmap(args.out,modes["ideal"])
        map_panel(args.out)
    else:
        package(args.out)
