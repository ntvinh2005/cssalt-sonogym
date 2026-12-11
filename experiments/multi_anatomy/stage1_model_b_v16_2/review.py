"""Publish measured-index comparisons and extend the V16.1 offline viewer."""

import argparse
import json
import shutil
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import matplotlib.pyplot as plt
import numpy as np

from run_stage1_confirmation import file_sha256
from experiments.multi_anatomy.stage1_model_b_v15_5.review import table
from workflows.multi_anatomy.stage1_landmark_v6_data import check, sealed
from workflows.multi_anatomy.stage1_landmark_v81_data import json_value, receipt
from workflows.multi_anatomy.stage1_landmark_v92_evaluate import npz
from workflows.multi_anatomy.stage1_landmark_v131_evaluate import paired_interval
from workflows.multi_anatomy.stage1_landmark_v151 import STAGES
from workflows.multi_anatomy.stage1_landmark_v162_decode import ARMS
from workflows.multi_anatomy.stage1_landmark_v162_evaluate import arm_summary
from workflows.multi_anatomy.stage1_landmark_v162_relation import MODES
from workflows.multi_anatomy.stage1_landmark_v162_reproduce import V161
from workflows.multi_anatomy.stage1_transition_v155 import source_case

HERE=Path("experiments/multi_anatomy/stage1_model_b_v16_2")
VIEW=Path("experiments/multi_anatomy/stage1_model_b_v16_1")
COHORTS=("D28","calibration","retrospective")
REPORT=Path("docs/research")
EDGE_NAMES=["Absolute longitudinal displacement / spacing","Absolute lateral displacement / spacing",
            "Absolute posterior displacement / spacing","Log extent","Longitudinal overlap / spacing",
            "Corrected gap / spacing","Minimum reliability","Same side","Opposite side",
            "Same minus adjacent geometric density","Adjacent minus distant geometric density",
            "TP–TP","TP–SAP","TP–SP","SAP–SAP","SAP–SP","SP–SP",
            "Signed longitudinal displacement / spacing","Signed lateral displacement / spacing",
            "Signed posterior displacement / spacing","Expected signed offset","Same track",
            "Log support i / 5","Log support j / 5","Reliability i","Reliability j","Median confidence i",
            "Median confidence j","i TP","i SAP","i SP","j TP","j SAP","j SP"]


def load(out):
    return {sid:(stage,row) for stage in STAGES
            for sid,row in sealed(out/"evaluation"/f"{stage}.json").items()}


def ratio(a,b):
    return a/b if b else None


def tables(out, cases):
    per, cohort, grouping, solvers, relations, confidence, confusion = ([] for _ in range(7))
    pr=sealed(out/"protocol.json")
    paired={}
    def target(x):
        return x["score"]["domains"]["target_semantic"]
    for sid, (stage,r) in sorted(cases.items()):
        lead={"anatomy":sid,"cohort":r["cohort"],"stage":stage,"qualified":r["qualified"]}
        for arm,x in r["arms"].items():
            s=x["score"]
            per.append({**lead,"arm":arm,"correct":target(x)["correct"],"assigned":target(x)["assigned"],
                        "part_level":target(x)["part_level_correct"],"strict":s["numbered_50"],"high_coverage":s["numbered_75"],
                        "L5_correct":s["L5_first_correct"],"L5_eligible":s["five_observed"],
                        "shift":s["target_shift"]["shift"],"shift_informative":s["target_shift"]["informative"],
                        **{k:x[k] for k in ("candidate_count","raw_ceiling","propagated_ceiling","union_ceiling",
                                           "raw_selected","selected_completed","regret","disposition")},
                        **{f"{b}_{k}":v for b,stats in x["damage"].items() for k,v in stats.items()},
                        "perfect_cluster":r["perfect_cluster"],"frozen_union":r["union"],
                        "perfect_relation_sacrum":r["perfect_relation_sacrum"],
                        "perfect_relation_ideal":r["perfect_relation_ideal"],
                        "predicted_relative_ideal":r["relative"].get(arm,{}).get("ideal_correct")})
        for arm,g in r["relative"].items():
            grouping.append({**lead,"arm":arm,**{k:v for k,v in g.items() if k not in ("ideal_labels","strata")},
                             **{f"{kind}_{col}":v for kind, stats in g["strata"].items()
                                for col,v in zip(("qualified","covered","exact"),stats,strict=True)}})
        solvers.append({**lead,**r["solver"]})
    for role in COHORTS:
        records={s:r for s,(_,r) in cases.items() if r["cohort"]==role}
        paired[role]={}
        old={s:target(x["arms"][ARMS[0]]) for s,x in records.items()}
        for arm in ARMS:
            m=arm_summary(records,arm)
            x=m["measure"]["domains"]["target_semantic"]
            pct=[target(v["arms"][arm])["correct"]/v["qualified"] for v in records.values()]
            structures=m["measure"]["structures"]
            stats=m["engineering"]["rates"]
            cohort.append({"cohort":role,"arm":arm,"anatomies":len(records),
                **{k:m[k] for k in ("qualified","correct","assigned","net","raw_ceiling","propagated_ceiling",
                                     "union_ceiling","regret","new_catastrophes")},
                "coverage":ratio(m["assigned"],m["qualified"]),"assigned_accuracy":ratio(m["correct"],m["assigned"]),
                "micro_accuracy":ratio(m["correct"],m["qualified"]),"macro_accuracy":float(np.mean(pct)),
                "worst_accuracy":min(pct),"median_accuracy":float(np.median(pct)),
                "part_level":x["part_level_correct"],"strict":structures["numbered_50"],"high_coverage":structures["numbered_75"],
                "l5_correct":stats["l5_start_accuracy"]["numerator"],"l5_eligible":stats["l5_start_accuracy"]["denominator"],
                "shifted":stats["global_shift_rate"]["numerator"],"shift_informative":stats["global_shift_rate"]["denominator"],
                "engineering_pass":m["engineering"]["pass"],"improved_anatomies":len(m["improved"]),
                **{f"{b}_{k}":v for b,stats in m["damage"].items() for k,v in stats.items()}})
            paired[role][arm]=paired_interval({s:target(v["arms"][arm]) for s,v in records.items()},
                                  old,"correct","qualified",draws=pr["bootstrap_replicates"],seed=pr["bootstrap_seed"])
        for method in MODES:
            examples=[r["relations"]["estimators"][method] for r in records.values()]
            cm=np.asarray([r["confusion"] for r in examples])
            sums=cm.sum(0)
            support=sums.sum(axis=1)
            total=support.sum()
            accuracy=[np.mean(x.diagonal()[x.sum(1)>0]/x.sum(1)[x.sum(1)>0]) for x in cm if x.sum()]
            cq,cu=([p for r in examples for p in r[f"{kind}_confidence"]] for kind in ("qualified","unqualified"))
            bins=np.sum([r["confidence_bins"] for r in examples],axis=0)
            ece=abs(bins[:,1]-bins[:,2]).sum()/total
            info={"cohort":role,"estimator":method,"qualified_edges":int(total),
                  "unqualified_edges":len(cu),"exact":int(np.trace(sums)),
                  "accuracy":np.trace(sums)/total,"macro_balanced":np.mean(accuracy),
                  "negative_log_likelihood":sum(r["nll_sum"] for r in examples)/total,"ece":ece,
                  "qualified_median_confidence":np.median(cq),"unqualified_median_confidence":np.median(cu)}
            for kind,indices in (("same_level",[4]),("adjacent",[3,5]),("distant",[0,1,2,6,7,8])):
                info[f"{kind}_support"]=support[indices].sum()
                info[f"{kind}_exact"]=sums.diagonal()[indices].sum()
            for kind in ("same_track","cross_track"):
                info[f"{kind}_support"],info[f"{kind}_exact"]=np.sum([r[kind] for r in examples],axis=0)
            relations.append(info)
            for i,j in np.ndindex(sums.shape):
                confusion.append({"cohort":role,"estimator":method,"reference_offset":i-4,
                                  "predicted_offset":j-4,"count":sums[i,j]})
            for k,(n,hit,p) in enumerate(bins):
                confidence.append({"cohort":role,"estimator":method,"kind":"bin","boundary":k/10,
                                   "qualified":int(n),"correct":int(hit),"accuracy":ratio(hit,n),
                                   "mean_confidence":ratio(p,n),"coverage":ratio(n,total)})
            for t in examples[0]["confidence_trials"]:
                n,hit=np.sum([r["confidence_trials"][t] for r in examples],axis=0)
                confidence.append({"cohort":role,"estimator":method,"kind":"at_least","boundary":t,
                                   "qualified":int(n),"correct":int(hit),"accuracy":ratio(hit,n),
                                   "mean_confidence":None,"coverage":ratio(n,total)})
    for name,rows in (("per_anatomy",per),("per_cohort",cohort),("relative_grouping",grouping),
                      ("solvers",solvers),("relations",relations),("confidence",confidence),("confusion",confusion)):
        table(out/f"{name}.csv",rows)
    receipt(out/"paired_bootstrap.json",paired)


def payload(path, symbol):
    text=path.read_text()
    prefix="window."+symbol+"="
    if not text.startswith(prefix):
        raise ValueError(f"Unexpected archived payload {path}")
    return json.loads(text[len(prefix):].strip().removesuffix(";"))


def emit_js(path, symbol, data):
    path.write_text("window."+symbol+"="+json.dumps(json_value(data),separators=(",",":"),allow_nan=False)+";\n")


def viewer(root,out,cases):
    source=root/V161/"review"/"viewer"
    dest=out/"review"/"viewer"
    folder=dest/"cases"
    folder.mkdir(parents=True,exist_ok=True)
    shutil.copyfile(source/"catalog.js",dest/"catalog.js")
    html=(VIEW/"viewer.html").read_text().replace('<script defer src="viewer.js"></script>',
            '<script defer src="viewer.js"></script>\n<script defer src="graph-review.js"></script>')
    html=html.replace("SonoGym anatomy review","SonoGym V16.2 graph review")
    (dest/"index.html").write_text(html)
    js=(VIEW/"viewer.js").read_text()
    js=js.replace("    detail();\n  } catch (error)","    detail();\n    window.SONO_GRAPH?.caseChanged();\n  } catch (error)",1)
    js=js.replace('  if (!row) return;','  window.SONO_GRAPH?.nodeChanged(row);\n  if (!row) return;',1)
    js=js.replace('  const legend = $("legend");','  window.SONO_GRAPH?.draw({project,line,dots,ctx});\n  const legend = $("legend");',1)
    (dest/"viewer.js").write_text(js)
    shutil.copyfile(HERE/"graph-review.js",dest/"graph-review.js")
    for sid,(stage,row) in cases.items():
        files=out/"actor"/stage
        card=source_case(files,sid,sealed(files/"seal.json"))
        p=out/"evaluated_maps"/f"{sid}.npz"
        check(p,row["map_sha256"])
        arrays=npz(p)
        actor=payload(source/"cases"/f"{sid}-actor.js","SONO_ACTOR")
        ref=payload(source/"cases"/f"{sid}-evaluator.js","SONO_EVALUATOR")
        for field,key in (("vertex","vertex_index"),("membership","membership"),("level",ARMS[0])):
            np.testing.assert_array_equal(actor[field],arrays[key])
        relative={}
        for arm in ARMS[1:4]:
            options=card["arms"][arm]["relative"]
            relative[arm]={i:[k,v] for k,r in enumerate(options[0] if options else []) for i,v in r}
        actor["v162"]={"edges":card["edges"],"predictions":card["probabilities"],"features":card["features"],
                       "feature_names":EDGE_NAMES,"relative":relative,"solver":card["solver"],
                       "anchors":[{"s":r.get("s"),"valid":r["valid"],"vertices":r.get("vertices",[])}
                                   for r in card["anchors"]],
                       "threshold":card["threshold"],"rejection":card["diagnostics"][ARMS[2]]["edge_disposition"],
                       "outcome":card["arms"][ARMS[4]]["disposition"],
                       "levels":{arm:arrays[arm] for arm in ARMS[1:]}}
        ref["v162"]={"offsets":row["relations"]["target_offset"],
                     "reference_level":np.where(arrays["qualified"],arrays["reference_owner"],0),
                     "gained":arrays["gained"],"damaged":arrays["damaged"],
                     "ideal":{a:[r["ideal_labels"].get(str(i),0) for i in arrays["membership"]]
                              for a,r in row["relative"].items()}}
        emit_js(folder/f"{sid}-actor.js","SONO_ACTOR",actor)
        emit_js(folder/f"{sid}-evaluator.js","SONO_EVALUATOR",ref)


def plots(out,cases):
    folder=out/"review"/"figures"
    folder.mkdir(parents=True,exist_ok=True)
    data=sorted(cases.items(),key=lambda p:(p[1][1]["cohort"],p[0]))
    rows=[]
    for _,(_,r) in data:
        n=r["qualified"]
        rows.append(np.array([r["arms"][a]["score"]["domains"]["target_semantic"]["correct"] for a in ARMS]+
                     [r["perfect_relation_sacrum"],r["arms"][ARMS[4]]["union_ceiling"],r["perfect_cluster"]])/n)
    m=np.array(rows)
    fig,ax=plt.subplots(figsize=(10,13))
    im=ax.imshow(m,cmap="viridis",vmin=0,vmax=1,aspect="auto")
    ax.set_xticks(range(8),["R0","R1","R2","R3","R4","E2\nrelation oracle","Augmented\npool oracle","Perfect\ncluster"])
    ax.set_yticks(range(len(data)),[s for s,_ in data],fontsize=8)
    for (i,j),v in np.ndenumerate(m):
        ax.text(j,i,f"{100*v:.0f}",ha="center",va="center",fontsize=7,color="white" if v<.64 else "#192936")
    ax.set_title("Qualified-point accuracy | actor outputs and evaluator-only ceilings")
    fig.colorbar(im,ax=ax,shrink=.6)
    fig.tight_layout()
    fig.savefig(folder/"all_44_accuracy.png",dpi=160)
    plt.close(fig)


def package(out):
    paths=[p for pattern in ("*.csv","*.json","*.sha256","*.log") for p in out.glob(pattern)
           if not p.name.endswith(".zip.sha256")]
    for name in ("reproduction","actor","evaluation","evaluated_maps","review"):
        paths.extend(p for p in (out/name).rglob("*") if p.is_file())
    files=[(p,p.relative_to(out)) for p in paths]
    include=[*HERE.glob("*"),*REPORT.glob("PHASE1_MODEL_B_V16_2*"),
             *Path("workflows/multi_anatomy").glob("stage1_landmark_v162*.py"),
             Path("workflows/multi_anatomy/stage1_landmark_v160_graph.py"),
             Path("hpg/jobs/stage1_model_b_v16_2.sbatch"),Path("tests/test_stage1_landmark_v162.py"),
             VIEW/"viewer.html",VIEW/"viewer.js",VIEW/"verify_viewer.js"]
    files += [(p,Path("reproduction")/p) for p in include if p.is_file() and p.name!="START_HERE.md"]
    files.append((HERE/"START_HERE.md",Path("START_HERE.md")))
    archive=out/"MODEL_B_V16_2_REVIEW.zip"
    with ZipFile(archive,"w",ZIP_DEFLATED) as z:
        z.writestr("SHA256SUMS","".join(f"{file_sha256(p)}  {name.as_posix()}\n" for p,name in files))
        for p,name in files:
            z.write(p,name)
    (out/"MODEL_B_V16_2_REVIEW.zip.sha256").write_text(f"{file_sha256(archive)}  {archive.name}\n")


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root",type=Path)
    cli.add_argument("out",type=Path)
    cli.add_argument("action",choices=("review","package"))
    a=cli.parse_args()
    if a.action=="review":
        cases=load(a.out)
        if len(cases)!=44:
            raise ValueError("Expected the 44 original exposed cases")
        tables(a.out,cases)
        viewer(a.root,a.out,cases)
        plots(a.out,cases)
        src=a.root/V161/"detector_reproduction.json"
        verify=sealed(src)
        receipt(a.out/"C1_U3_comparator.json",{"source_sha256":file_sha256(src),"totals":verify["totals"],
                                              "s1391":verify["cases"]["s1391"]})
    else:
        package(a.out)


if __name__=="__main__":
    main()
