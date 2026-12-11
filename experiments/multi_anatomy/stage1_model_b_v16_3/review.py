"""Extend the V16.2 offline viewer and export the V16.3 evaluation receipts."""

import argparse
import csv
from pathlib import Path
import shutil
from zipfile import ZipFile, ZIP_DEFLATED

import matplotlib.pyplot as plt
import numpy as np

from experiments.multi_anatomy.stage1_model_b_v16_2.review import COHORTS, VIEW, emit_js, load, payload, ratio
from run_stage1_confirmation import file_sha256
from workflows.multi_anatomy.stage1_landmark_v6_data import check, sealed
from workflows.multi_anatomy.stage1_landmark_v81_data import receipt
from workflows.multi_anatomy.stage1_landmark_v92_evaluate import npz
from workflows.multi_anatomy.stage1_landmark_v131_evaluate import paired_interval
from workflows.multi_anatomy.stage1_landmark_v163_evaluate import HIST, paired_domains, stats
from workflows.multi_anatomy.stage1_landmark_v163_study import H0, H1R3, H2, H3, H4, V162
from workflows.multi_anatomy.stage1_transition_v155 import source_case

HERE = Path("experiments/multi_anatomy/stage1_model_b_v16_3")
REPORT = Path("docs/research")


def table(path, rows):
    if rows:
        keys = list(dict.fromkeys(k for row in rows for k in row))
        with path.open("w",newline="") as stream:
            writer = csv.DictWriter(stream,fieldnames=keys)
            writer.writeheader()
            writer.writerows(rows)


def target(x):
    return x["score"]["domains"]["target_semantic"]


def tables(root,out,cases):
    per,cohort,relative,solvers,components,violations,candidates = ([] for _ in range(7))
    plan = sealed(out/"protocol.json")
    paired = {}
    for sid,(stage,row) in sorted(cases.items()):
        audit = sealed(out/"structural_audit"/f"{stage}.json")[sid]
        folder = out/"actor"/stage
        data = source_case(folder,sid,sealed(folder/"seal.json"))
        context = {"anatomy":sid,"cohort":row["cohort"],"stage":stage,"qualified":row["qualified"]}
        violations.extend({**context,**v,"direct":v["probabilities_i_to_j"] is not None}
                          for v in audit["violations"])
        for arm,x in row["arms"].items():
            counts = target(x)
            s = x["score"]
            solver = row["solvers"].get(arm,{})
            per.append({**context,"arm":arm,"correct":counts["correct"],"assigned":counts["assigned"],
                        "part_level":counts["part_level_correct"],"strict":s["numbered_50"],
                        "high_coverage":s["numbered_75"],"L5_correct":s["L5_first_correct"],
                        "L5_eligible":s["five_observed"],"shift":s["target_shift"]["shift"],
                        "shift_informative":s["target_shift"]["informative"],
                        **{k:v for k,v in x.items() if k not in ("score","damage")},
                        **{f"{b}_{k}":v for b,d in x["damage"].items() for k,v in d.items()},
                        "perfect_cluster":row["perfect_cluster"],"frozen_union":row["union"],
                        "perfect_relation_sacrum":row["perfect_relation_sacrum"],
                        "perfect_relation_ideal":row["perfect_relation_ideal"],
                        "predicted_relative_ideal":row["relative"].get(arm,{}).get("ideal_correct"),
                        "selected_graph":row["selected_graph"] if arm==H4 else None,
                        "incumbent":solver.get("incumbent"),"certified":solver.get("certified")})
            product = data["arms"][arm]
            raw = {str(sorted(p["labels"].items())) for p in product["pool"]}
            complete = {str(sorted(p["completed"].items())) for p in product["pool"]}
            candidates.append({**context,"arm":arm,"relative_count":len(product.get("relative",[])),
                               "absolute_candidate_count":len(product["pool"]),"distinct_raw":len(raw),
                               "distinct_completed":len(complete),"raw_ceiling":x["raw_ceiling"],
                               "propagated_ceiling":x["propagated_ceiling"],"disposition":x["disposition"]})
        for arm,d in row["relative"].items():
            relative.append({**context,"arm":arm,**{k:v for k,v in d.items() if k not in ("ideal_labels","strata")}})
        for arm,d in row["solvers"].items():
            solvers.append({**context,"arm":arm,**{k:v for k,v in d.items() if k not in (
                "active_edges","removed_edges","principal_slots","iterations")},
                "iterations":len(d.get("iterations",[])),
                "invalid_relaxed_incumbents":sum("invalid_pairs" in i for i in d.get("iterations",[])),
                "active_edges":len(d.get("active_edges",[])) if arm!=H1R3 else None,
                "removed_edges":len(d.get("removed_edges",[])) if arm!=H1R3 else None})
        for arm, records in data["constrained"].items():
            measured = records if arm=="archive_forest" else records["components"]
            evaluator = row["component_evaluator"][arm]
            for index,(a,b) in enumerate(zip(measured,evaluator,strict=True)):
                components.append({**context,"arm":arm,"component":index+1,
                    "size":len(a["nodes"]),**{k:v for k,v in a.items() if k!="starts"},**b})
    grouped = {}
    for role in COHORTS:
        entries = {s:r for s,(_,r) in cases.items() if r["cohort"]==role}
        grouped[role] = stats(entries)
        paired[role] = {}
        for arm, m in grouped[role].items():
            subset = {s:r for s,r in entries.items() if arm in r["arms"]}
            pct = [target(r["arms"][arm])["correct"]/r["qualified"] for r in subset.values()]
            measures = m["measure"]
            rates = m["engineering"]["rates"]
            cohort.append({"cohort":role,"arm":arm,"anatomies":len(subset),
                **{k:m[k] for k in ("qualified","correct","assigned","net","raw_ceiling","propagated_ceiling",
                                     "union_ceiling","regret","new_catastrophes")},
                "coverage":ratio(m["assigned"],m["qualified"]),"assigned_accuracy":ratio(m["correct"],m["assigned"]),
                "micro_accuracy":ratio(m["correct"],m["qualified"]),"macro_accuracy":float(np.mean(pct)),
                "worst_accuracy":min(pct),"median_accuracy":float(np.median(pct)),
                "part_level":measures["domains"]["target_semantic"]["part_level_correct"],
                "strict":measures["structures"]["numbered_50"],"high_coverage":measures["structures"]["numbered_75"],
                "l5_correct":rates["l5_start_accuracy"]["numerator"],"l5_eligible":rates["l5_start_accuracy"]["denominator"],
                "shifted":rates["global_shift_rate"]["numerator"],"shift_informative":rates["global_shift_rate"]["denominator"],
                "engineering_pass":m["engineering"]["pass"],"improved_anatomies":len(m["improved"]),
                **{f"{b}_{k}":v for b,d in m["damage"].items() for k,v in d.items()},
                **{f"relative_{k}":v for k,v in (m["relative"] or {}).items()},
                **{f"solver_{k}":v for k,v in m.get("solver",{}).items()}})
            control = H1R3 if arm in (H2,H3) else H0
            a,b = paired_domains(entries,arm,H0)
            paired[role][arm] = {"A1":paired_interval(a,b,"correct","qualified",draws=plan["bootstrap_replicates"],
                                                     seed=plan["bootstrap_seed"])}
            if control!=H0:
                a,b = paired_domains(entries,arm,control)
                paired[role][arm]["V162-R3"] = paired_interval(a,b,"correct","qualified",
                    draws=plan["bootstrap_replicates"],seed=plan["bootstrap_seed"])
    for filename, rows in (("per_anatomy",per),("per_cohort",cohort),("relative_grouping",relative),
                           ("solvers",solvers),("components",components),("ordering_violations",violations),
                           ("candidate_inventory",candidates)):
        table(out/f"{filename}.csv",rows)
    receipt(out/"paired_bootstrap.json",paired)
    receipt(out/"cohort_metrics.json",grouped)
    receipt(out/"comparison_sources.json",{**{s:file_sha256(out/f"{s}.json") for s in (
        "baseline_lock","reproduction_lock","fitting_lock","development_predictions",
        "historical_predictions","development","protocol")},
        "V16.2_source":V162,
        "C1_U3_separate_comparator_sha256":file_sha256(root/V162/"C1_U3_comparator.json"),
        "anatomies":sorted(cases),"clinical_validation":"NOT_ESTABLISHED"})


def viewer(root,out,cases):
    source = root/V162/"review"/"viewer"
    dest = out/"review"/"viewer"
    folder = dest/"cases"
    folder.mkdir(parents=True,exist_ok=True)
    for name in ("catalog.js","viewer.js","graph-review.js"):
        shutil.copyfile(source/name,dest/name)
    html = (source/"index.html").read_text().replace("V16.2 graph review","V16.3 graph review")
    html = html.replace('<script defer src="graph-review.js"></script>',
        '<script defer src="graph-review.js"></script>\n<script defer src="constrained-review.js"></script>')
    (dest/"index.html").write_text(html)
    shutil.copyfile(HERE/"constrained-review.js",dest/"constrained-review.js")
    for sid,(stage,row) in cases.items():
        files = out/"actor"/stage
        card = source_case(files,sid,sealed(files/"seal.json"))
        audit = sealed(out/"structural_audit"/f"{stage}.json")[sid]
        arrays_path = out/"evaluated_maps"/f"{sid}.npz"
        check(arrays_path,row["map_sha256"])
        arrays = npz(arrays_path)
        actor = payload(source/"cases"/f"{sid}-actor.js","SONO_ACTOR")
        ref = payload(source/"cases"/f"{sid}-evaluator.js","SONO_EVALUATOR")
        for field,key in (("vertex","vertex_index"),("membership","membership"),("level",H0)):
            np.testing.assert_array_equal(actor[field],arrays[key])
        actor["v163"] = {"maps":{arm:arrays[arm] for arm in HIST if arm in arrays},
            "constrained":{arm:{"components":r["components"],"solver":{k:v for k,v in r["solver"].items()
                if k not in ("iterations","principal_slots","active_edges","removed_edges")},
                "active_edges":r["solver"].get("active_edges",r.get("active_edges",[])),
                "removed_edges":r["solver"].get("removed_edges",[])}
                for arm,r in card["constrained"].items() if arm!="archive_forest"},
            "original_violations":audit["violations"],"selected_graph":card["selected_graph"],
            "outcome":card["arms"][H4]["disposition"],
            "nodes":{r["id"]:{k:r[k] for k in ("track","s_common","reliability","point_count")} for r in card["nodes"]}}
        ref["v163"] = {"gained":arrays["gained"],"damaged":arrays["damaged"],
            "preserved":arrays["qualified"] & (arrays[H0]==arrays["reference_owner"]) &
                         (arrays[H4]==arrays["reference_owner"]),
            "ideal":{arm:[r["ideal_labels"].get(str(i),0) for i in arrays["membership"]]
                     for arm,r in row["relative"].items() if arm!=H1R3}}
        emit_js(folder/f"{sid}-actor.js","SONO_ACTOR",actor)
        emit_js(folder/f"{sid}-evaluator.js","SONO_EVALUATOR",ref)


def plot(out,cases):
    folder = out/"review"/"figures"
    folder.mkdir(parents=True,exist_ok=True)
    rows = sorted(cases.items(),key=lambda p:(COHORTS.index(p[1][1]["cohort"]),p[0]))
    values = np.asarray([[target(r["arms"][arm])["correct"]/r["qualified"] if arm in r["arms"] else np.nan
                          for arm in HIST]+[r["relative"][H2]["ideal_correct"]/r["qualified"],
                          r["arms"][H4]["union_ceiling"]/r["qualified"]] for _,(_,r) in rows])
    fig,ax = plt.subplots(figsize=(11,13))
    im = ax.imshow(values,vmin=0,vmax=1,cmap="viridis",aspect="auto")
    ax.set(xticks=range(len(HIST)+2),xticklabels=[a.removeprefix("V163-") for a in HIST]+
           ["H2 ideal\ntranslation","H4 augmented\nceiling"],yticks=range(len(rows)),
           yticklabels=[s for s,_ in rows],title="Qualified-point accuracy | actor arms and evaluator diagnostics")
    ax.tick_params(axis="y",labelsize=8)
    for (i,j),v in np.ndenumerate(values):
        ax.text(j,i,"–" if np.isnan(v) else f"{100*v:.0f}",ha="center",va="center",
                fontsize=7,color="white" if v<.62 else "#18323e")
    fig.colorbar(im,ax=ax,shrink=.6)
    fig.tight_layout()
    fig.savefig(folder/"all_44_accuracy.png",dpi=150)
    plt.close(fig)


def package(out):
    paths = [p for pattern in ("*.csv","*.json","*.sha256","*.log") for p in out.glob(pattern)
             if not p.name.endswith(".zip.sha256")]
    for name in ("reproduction","structural_audit","fitting","actor","evaluation","evaluated_maps","review"):
        paths.extend(p for p in (out/name).rglob("*") if p.is_file())
    files = [(p,p.relative_to(out)) for p in paths]
    include = [*HERE.glob("*"),*REPORT.glob("PHASE1_MODEL_B_V16_3*"),
               *Path("workflows/multi_anatomy").glob("stage1_landmark_v163*.py"),
               *(Path("workflows/multi_anatomy")/f"stage1_landmark_{s}.py" for s in
                 ("v160_graph","v162_decode","v162_evaluate")),
               Path("hpg/jobs/stage1_model_b_v16_3.sbatch"),Path("tests/test_stage1_landmark_v163.py"),
               VIEW/"verify_viewer.js"]
    files += [(p,Path("reproduction")/p) for p in include if p.is_file() and p.name!="START_HERE.md"]
    files.append((HERE/"START_HERE.md",Path("START_HERE.md")))
    files.sort(key=lambda el:el[1])
    archive = out/"MODEL_B_V16_3_REVIEW.zip"
    with ZipFile(archive,"w",ZIP_DEFLATED) as z:
        z.writestr("SHA256SUMS","".join(f"{file_sha256(p)}  {name.as_posix()}\n" for p,name in files))
        for p,name in files:
            z.write(p,name)
    archive.with_suffix(".zip.sha256").write_text(f"{file_sha256(archive)}  {archive.name}\n")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root",type=Path)
    cli.add_argument("out",type=Path)
    cli.add_argument("action",choices=("review","package"))
    a = cli.parse_args()
    if a.action=="review":
        cases = load(a.out)
        if len(cases)!=44:
            raise ValueError("Expected the original 44 exposed cases")
        tables(a.root,a.out,cases)
        viewer(a.root,a.out,cases)
        plot(a.out,cases)
    else:
        package(a.out)


if __name__=="__main__":
    main()
