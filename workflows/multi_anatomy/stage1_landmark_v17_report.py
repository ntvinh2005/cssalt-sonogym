"""Report matched-domain anatomy results, upstream lineage and promotion."""

import csv
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from run_stage1_confirmation import read_json
from .stage1_landmark_v6_data import check,sealed
from .stage1_landmark_v81_data import receipt
from .stage1_landmark_v131_evaluate import paired_interval
from .stage1_landmark_v17_actor import fold_for
from .stage1_landmark_v17_data import FOLDS,SPEC,archived_lineage,paths
from .stage1_multilane_clouds import read_cloud

REPORT=Path("docs/research/PHASE1_MODEL_B_V17_REPORT.md")
COHORTS=("D28","calibration","retrospective")
ARMS=("E0","E1","E2","E3","E4","E5","E5-control","E-selected-frozen","X2","X3","X4")
PARTS=("TP","SAP","SP","Sacrum")
CASES=("s0519","s1379","s1391","s1123","s1372","s1233","s0727","s1395","s1405","s0720","s0058","s0344","s0763")


def csv_out(path,rows):
    with path.open("w",newline="") as fd:
        writer=csv.DictWriter(fd,list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def row_for(sid,cohort,arm,value,baseline):
    n=value["native"]
    f=value["fixed"]
    clusters=value["representation"]["parts"]
    change=value["shared"]["E0"]
    graph=value["graph"]
    h2=graph["groups"].get("V163-H2",{})
    return {"anatomy":sid,"cohort":cohort,"arm":arm,**f,
            "native_correct":n["numbering"]["correct"],"native_qualified":n["numbering"]["qualified"],
            "native_assigned":n["numbering"]["assigned"],"native_part_level":n["numbering"]["part_level_correct"],
            "native_part_level_side":n["part_level_side"],"native_joint_qualified":n["joint_qualified"],
            **{k:change[k] for k in ("lumbar_gained","lumbar_damaged","lumbar_preserved")},
            **{f"shared_{k}":change[k] for k in ("gained","damaged","preserved")},
            "cluster_oracle":n["perfect"],"candidate_oracle":n["candidate"],
            "cluster_gap":n["numbering"]["qualified"]-n["perfect"],"generation_gap":n["perfect"]-n["candidate"],
            "selection_gap":n["candidate"]-n["numbering"]["correct"],
            "strict_matches":sum(q["matched_50"] for q in clusters.values()),
            "high_matches":sum(q["matched_75"] for q in clusters.values()),
            "reference_instances":sum(q["reference"] for q in clusters.values()),
            "numbered_50":n["structures"]["numbered_50"],"numbered_75":n["structures"]["numbered_75"],
            "numbered_eligible":n["structures"]["eligible_instances"],
            "fragments":n["fragmented"],"merges":n["merged"],"center_error_mm":n["cluster_center_error_mm"],
            **{f"{p}_{key}":n["by_part"][str(i)][key] for i,p in enumerate(PARTS)
               for key in ("f1","precision","recall","tp","fp","fn")},
            "anchor_error_mm":n["anchor"]["absolute_error_mm"],"eligible_l5":n["stable_l5"],
            "h2_ideal":h2.get("ideal_translation_correct",0),
            "h2_measured":h2.get("measured_translation_correct",0),
            "h2_legal_translations":h2.get("legal_translations",0),
            "h2_admissible_translations":h2.get("admissible_translations",0),
            "systematic_shift":n["shift"],"qualified_edges":graph["qualified"],"signed_correct":graph["correct"],
            "actor_edges":graph["edges"],"actor_candidates":len(graph["candidates"]),
            "new_catastrophe":bool(f["lumbar_correct"]<.2*f["lumbar_support"]<=baseline["lumbar_correct"]),
            "checkpoint_sha256":value["model_b"]}


def aggregate(block):
    sum_fields=("support","full_identity","lumbar_support","lumbar_correct","lumbar_reconstructed",
                "native_correct","native_qualified","native_assigned","native_part_level","native_part_level_side",
                "strict_matches","high_matches","reference_instances","numbered_50","numbered_75","numbered_eligible",
                "shared_gained","shared_damaged","shared_preserved","lumbar_gained","lumbar_damaged","lumbar_preserved",
                "cluster_oracle","candidate_oracle","cluster_gap","generation_gap","selection_gap",
                "fragments","merges","qualified_edges","signed_correct","actor_edges","actor_candidates",
                "h2_ideal","h2_measured","h2_legal_translations","h2_admissible_translations")
    t={k:sum(r[k] for r in block) for k in sum_fields}
    t.update(anatomies=len(block),cohort=block[0]["cohort"],arm=block[0]["arm"],
             native_assigned_accuracy=t["native_correct"]/max(1,t["native_assigned"]),
             native_assignment_coverage=t["native_assigned"]/t["native_qualified"],
             preservation=t["shared_preserved"]/max(1,t["shared_preserved"]+t["shared_damaged"]),
             lumbar_preservation=t["lumbar_preserved"]/max(1,t["lumbar_preserved"]+t["lumbar_damaged"]),
             new_catastrophic=";".join(r["anatomy"] for r in block if r["new_catastrophe"]),
             median_lumbar_accuracy=float(np.median([r["lumbar_correct"]/r["lumbar_support"] for r in block])),
             worst_lumbar_accuracy=min(r["lumbar_correct"]/r["lumbar_support"] for r in block),
             native_anatomy_macro=float(np.mean([r["native_correct"]/r["native_qualified"] for r in block])),
             l5_eligible=sum(r["eligible_l5"] is not None for r in block),
             l5_correct=sum(r["eligible_l5"] is True for r in block),
             shifted=sum(bool(r["systematic_shift"]) for r in block))
    anchor_errors=[r["anchor_error_mm"] for r in block if r["anchor_error_mm"] is not None]
    t.update(scorable_sacrum_anchors=len(anchor_errors),
             median_sacrum_error_mm=float(np.median(anchor_errors)) if anchor_errors else None)
    for name in PARTS:
        for key in ("precision","recall","f1"):
            t[f"{name}_macro_{key}"]=float(np.mean([r[f"{name}_{key}"] for r in block]))
        tp,fp,fn=(sum(r[f"{name}_{k}"] for r in block) for k in ("tp","fp","fn"))
        t[f"{name}_pooled_f1"]=2*tp/max(1,2*tp+fp+fn)
    return t


def training(out):
    population=[]
    for stage in (*FOLDS,"final"):
        card=sealed(out/"fitting"/f"{stage}.json")
        for arm,fit in card["arms"].items():
            for domain in {"E2":("D0",),"E3":("D1",),"E4":("D0","D1")}[arm]:
                samples=[sealed(out/"targets"/stage/domain/f"{s}.json") for s in fit["fit"]]
                count=lambda key:sum(sum(x[key]) if isinstance(x[key],list) else x[key] for x in samples)
                population.append({"stage":stage,"arm":arm,"domain":domain,"anatomies":len(samples),
                    "reconstructions":len(samples),"unique_points":count("measured_points"),
                    "qualified_semantic":count("semantic_points"),"qualified_instance":count("instance_points"),
                    "ignored":count("ignored"),"minimum_scene_points":min(q["measured_points"] for q in samples),
                    "maximum_scene_points":max(q["measured_points"] for q in samples),
                    **{p+"_instances":sum(q["instances"][i] for q in samples) for i,p in enumerate(PARTS[:3])},
                    **fit["exposure"][domain],"passes":fit["passes"],"updates":fit["updates"],
                    "seconds":fit["seconds"],"peak_gpu_bytes":fit["peak_gpu_bytes"],"job":fit["job"],
                    "checkpoint":fit["checkpoint"]})
    return population


def final_datasets(root,out,plan):
    for sid in sorted(plan["splits"]["final"]["fit"]):
        for domain in ("D0","D1"):
            target=sealed(out/"targets"/"final"/domain/f"{sid}.json")
            folder=paths(root,out,"final",sid,domain)
            receipt_=sealed(folder/"actor.json")
            check(folder/"actor.json",target["cloud_receipt"])
            check(folder/"A_fused.npz",receipt_["files"]["A_fused.npz"])
            xyz=read_cloud(folder/"A_fused.npz")["xyz_mm"]
            nearest,_=cKDTree(xyz).query(xyz,k=2)
            q1,median,q3=np.quantile(nearest[:,1],[.25,.5,.75])
            yield {"anatomy":sid,"domain":domain,"measured_points":len(xyz),"ignored":target["ignored"],
                   "nearest_q25_mm":q1,"nearest_median_mm":median,"nearest_q75_mm":q3,
                   "cloud_receipt":target["cloud_receipt"],
                   **{p+"_qualified":n for p,n in zip(PARTS,target["semantic_points"],strict=True)},
                   **{p+"_instances":n for p,n in zip(PARTS[:3],target["instances"],strict=True)}}


def plots(out,results,totals):
    import matplotlib.pyplot as plt

    fig,axs=plt.subplots(2,2,figsize=(12,8),sharex=True,sharey=True)
    for ax,f in zip(axs.flat,FOLDS,strict=True):
        for a in ("E2","E3","E4"):
            rows=[q for q in sealed(out/"fits"/f/a/"history.json") if q["validation"]]
            ax.plot([q["updates"] for q in rows],[q["validation"]["score"] for q in rows],"-o",label=a)
        ax.set(title=f,xlabel="Optimizer updates",ylabel="Fitting-side representation score")
        ax.legend()
    fig.tight_layout()
    fig.savefig(results/"learning_curves.png",dpi=160)
    plt.close(fig)
    fig,axs=plt.subplots(1,2,figsize=(12,4))
    for c in COHORTS:
        for ax,n,d in zip(axs,("full_identity","lumbar_correct"),("support","lumbar_support"),strict=True):
            ax.plot(ARMS[:6],[100*totals[c,a][n]/totals[c,a][d] for a in ARMS[:6]],"-o",label=c)
            ax.set(ylabel="Correct fixed bins (%)",xlabel=n)
            ax.legend()
    fig.tight_layout()
    fig.savefig(results/"fixed_domains.png",dpi=160)
    plt.close(fig)


def run(root,out):
    plan=sealed(out/"plan.json")
    check(SPEC,plan["protocol"])
    spec=read_json(SPEC)
    recipe=sealed(out/"final_recipe.json")
    dest=out/"results"
    dest.mkdir(exist_ok=True)
    lineage=archived_lineage(root,plan)
    control=sealed(out/"adaptation"/"E5-control"/"final.json")
    if sorted(control["fit_sources"])!=lineage["eligible_control_fit"]:
        raise ValueError("Downstream-only control used an inherited archive dependency")
    receipt(dest/"archived_jlong_lineage.json",lineage)
    data={s:sealed(out/"evaluation"/f"{s}.json") for s in sorted(plan["cases"])}
    people=[row_for(s,r["cohort"],a,q,r["arms"]["E0"]["fixed"]) for s,r in data.items() for a,q in r["arms"].items()]
    selected_frozen={}
    for sid, row in data.items():
        selected=sealed(out/"fitting"/f"{fold_for(plan,sid)}.json")["selected"]
        selected_frozen[sid]=selected
        people.append(row_for(sid,row["cohort"],"E-selected-frozen",row["arms"][selected],row["arms"]["E0"]["fixed"]))
    groups={(c,a):{r["anatomy"]:r for r in people if r["cohort"]==c and r["arm"]==a} for c in COHORTS for a in ARMS}
    totals={k:aggregate(list(v.values())) for k,v in groups.items() if v}
    for c,p in zip(COHORTS,((45058,42794),(7221,7424),(20103,20303)),strict=True):
        assert tuple(totals[c,a]["full_identity"] for a in ("E0","E1"))==p
    intervals=[{"cohort":c,"arm":a,"baseline":b,"metric":n,**paired_interval(
                  groups[c,a],groups[c,b],n,d,draws=spec["bootstrap_draws"],seed=spec["bootstrap_seed"])}
               for c in COHORTS for a,b in (("E3","E1"),("E4","E1"),("E5","E1"),("E5","E0"),("E5","E-selected-frozen"),("E5-control","E1"))
               if groups[c,a] for n,d in (("full_identity","support"),("lumbar_correct","lumbar_support"))]
    csv_out(dest/"per_anatomy.csv",people)
    csv_out(dest/"per_cohort.csv",list(totals.values()))
    csv_out(dest/"training_exposure.csv",training(out))
    csv_out(dest/"final_training_datasets.csv",list(final_datasets(root,out,plan)))
    csv_out(dest/"paired_bootstrap.csv",intervals)
    csv_out(dest/"semantic_confusion.csv",[
        {"cohort":c,"arm":a,"reference":PARTS[i],"actor":(*PARTS,"Other")[j],"points":int(x[i,j])}
        for c,a in totals for x in [sum(np.asarray(data[s]["arms"][selected_frozen[s] if a=="E-selected-frozen" else a]["representation"]["confusion"])
                                        for s in groups[c,a])] for i in range(4) for j in range(5)])
    csv_out(dest/"candidate_diagnostics.csv",[
        {"anatomy":s,"cohort":r["cohort"],"arm":a,"selected":x["id"]==q["graph"]["selected_candidate"],
         **x,"sources":";".join(x["sources"]),"decision":(x["decision"] or {}).get("reason")}
        for s,r in data.items() for a,q in r["arms"].items() for x in q["graph"]["candidates"]])
    csv_out(dest/"official_controls.csv",[{"cohort":c,"original_correct":n,"original_qualified":d,
        "v3_native_correct":sum(r["official_v3_native"]["correct"] for r in data.values() if r["cohort"]==c),
        "v3_native_qualified":sum(r["official_v3_native"]["qualified"] for r in data.values() if r["cohort"]==c)}
        for c,n,d in zip(COHORTS,(28358,6014,11633),(34023,6268,14083),strict=True)])
    plots(out,dest,totals)

    gate={c:{"full_delta":totals[c,"E5"]["full_identity"]-totals[c,"E0"]["full_identity"],
             "lumbar_delta":totals[c,"E5"]["lumbar_correct"]-totals[c,"E0"]["lumbar_correct"],
             "preservation":totals[c,"E5"]["preservation"],"new_catastrophic":totals[c,"E5"]["new_catastrophic"]}
          for c in COHORTS}
    promote=(gate["D28"]["full_delta"]>0 and gate["D28"]["lumbar_delta"]>0 and
             all(r["full_delta"]>=0 and r["lumbar_delta"]>=0 and r["preservation"]>=spec["preservation"]
                 and not r["new_catastrophic"] for r in gate.values()))
    receipt(dest/"promotion.json",{"gate":gate,"promoted":promote,"selected_training_arm":recipe["selected"]})
    report(out,totals,recipe,plan,gate,promote,data,intervals)
    for src,suffix in (("per_anatomy","END_TO_END_PER_ANATOMY"),("per_cohort","PER_COHORT")):
        REPORT.with_name(f"PHASE1_MODEL_B_V17_{suffix}.csv").write_bytes((dest/f"{src}.csv").read_bytes())
    print("V17 decision",promote,gate,flush=True)


def report(out,totals,recipe,plan,gate,promote,data,intervals):
    rate=lambda x:f"{100*x:.2f}%"
    lines=["# Phase 1 Model B V17 — Full-D28 training and reconstruction adaptation","",
           "## Decision","",f"**{'PROMOTION CRITERIA PASSED' if promote else 'RETAIN ARCHIVED CHAMPION'}**","",
           "Model A V3 A2 stayed frozen. All 44 anatomies have development exposure. Clinical validation remains "
           "NOT_ESTABLISHED. Phase 1 remains open. Phase 2 stayed outside scope.","",
           "## Baseline and lineage","",
           "E0 and E1 reuse the sealed V3 actors. The evaluator reproduced their native and fixed-domain scores from the "
           "original vertex arrays case by case. Each outer fold used 17 Model B fitting cases, four inner cases and seven "
           "outer-held cases. Its A2 checkpoint learned from the same 17 fitting cases and used the same four inner cases "
           "for checkpoint and confidence selection. Fitting scenes therefore have in-sample upstream A2 geometry. "
           "The seven held cases are excluded from all these upstream dependencies. The final model trained on all 28 D28 "
           "anatomies using their A2 out-of-fold reconstructions. Historical actors used the frozen full-D28 A2 checkpoint. "
           "D0 retains archived F1–F7 geometry and its dependency overlaps. D0 and mixed cross-validation are development-exposed "
           "pipeline controls. Neither historical cohort contributed new fitting data.",
           "",f"Full-D28 Model A A2 checkpoint SHA-256 **{plan['model_a']['final']['checkpoint']}**.","",
           "## Model B architecture and schedule","",
           "The 74,648-parameter J-Long implementation retained 4, 8 and 16 mm physical neighborhoods, a 96-channel local "
           "representation, global average and maximum contexts, the 288→96→56 context MLP, four classes and eight embedding "
           "dimensions. AdamW used 0.0003 in the encoder and 0.0005 in the instance head. The established loss uses "
           "class-balanced semantic cross-entropy and four times the qualified instance objective with pull, push, center "
           "regularization and hard pairs. E2, E3 and E4 use the same scratch initialization policy and update budget. "
           "Mixed training alternates full measured scenes, with one variant per fitting anatomy per pass.","",
           "| Stage | E2 selected pass / updates | E3 selected pass / updates | E4 selected pass / updates |",
           "|---|---:|---:|---:|"]
    for s in (*FOLDS,"final"):
        r=sealed(out/"fitting"/f"{s}.json")
        cells=[f"{(q['best'] or {'pass':q['passes']})['pass']} / {q['updates']:,}" for q in [r["arms"][a] for a in ("E2","E3","E4")]]
        lines.append("| "+" | ".join([s,*cells])+" |")
    best=sealed(out/"fitting"/"final.json")["arms"][recipe["selected"]]
    lines.extend(["",f"The historical recipe selected **{recipe['selected']}** from the mean fitting-side representation score and "
                  f"used {best['updates']:,} updates over {best['passes']} full-D28 passes in {best['seconds']/60:.1f} GPU minutes. "
                  f"Checkpoint SHA-256 **{best['checkpoint']}**. Fitting curves, dataset counts, scene exposures and resource receipts "
                  "are included. Archived-to-new comparisons change data and optimization together. The within-arm learning "
                  "curves hold data constant across update counts.","",
                  "## Representation metrics","",
                  "E2 trained on archived clouds. E3 trained on A2. E4 mixed both under the matched schedule. X2, X3 and X4 "
                  "are inference-only cross-domain controls. All arms use the frozen G0 decoder.","",
                  "| Cohort | Arm | TP F1 | SAP F1 | SP F1 | Sacrum F1 | Strict | High coverage | Fragmented / merged |",
                  "|---|---|---:|---:|---:|---:|---:|---:|---:|"])
    for (c,a),r in totals.items():
        lines.append(f"| {c} | {a} | "+" | ".join(rate(r[f"{p}_macro_f1"]) for p in PARTS)+
                     f" | {r['strict_matches']}/{r['reference_instances']} | {r['high_matches']}/{r['reference_instances']} "
                     f"| {r['fragments']}/{r['merges']} |")
    lines.extend(["","## Numbering and preservation","",
                  "The frozen arms regenerate measured Sacrum, A1, E2 edges, signed predictions, H2/H3, S2 and P2. "
                  "Fixed-domain bins retain missing reconstructions and unresolved labels in the denominator. Shared physical "
                  "support intersects reconstructed bins within 2 mm. Native results use the eligible vertices of each cloud. "
                  "The paired bootstrap resamples anatomies on common physical domains.","",
                  "| Cohort | Arm | Full fixed identity | Lumbar fixed identity | Native numbering | Shared gain / damage vs E0 | Preservation | New catastrophic lumbar cases |",
                  "|---|---|---:|---:|---:|---:|---:|---|"])
    for (c,a),r in totals.items():
        lines.append(f"| {c} | {a} | {r['full_identity']:,}/{r['support']:,} | {r['lumbar_correct']:,}/{r['lumbar_support']:,} "
                     f"| {r['native_correct']:,}/{r['native_qualified']:,} | {r['shared_gained']:,} / {r['shared_damaged']:,} "
                     f"| {rate(r['preservation'])} | {r['new_catastrophic'] or 'None'} |")
    lines.extend(["","## Adaptation and attribution","",
                  "E5 preserves G0, graph topology rules, H2/H3 algorithms, and the P2 acceptance rule. It uses established fitting "
                  "code for family priors, Sacrum bias, signed classification and S2. Outer adaptation uses four omitted Model B "
                  "actors. The full historical E5 fit uses 28 out-of-fold predictions. E5-control changes only downstream parameters "
                  "of the archived Model B on A2 for the 16 historical cases. It fits on the 12 D28 cases omitted from J-Long "
                  "training. The source receipts include all inherited R2/M1 dependencies and the historical selection case "
                  "outside the 44-case roster. Each D28 held fold overlaps archived J-Long lineage, so the split-isolated control "
                  "is historical only. "
                  "Differences between fitted cases and upstream procedures limit factorial attribution. E-selected-frozen "
                  "uses the exact Model B weights used by E5 with frozen numbering. The official R2/G0 controls are "
                  "in official_controls.csv on their respective native domains.","",
                  "| Stage | Upstream B | Fit count | Geometry | Anchor | Relations | Ranker |",
                  "|---|---|---:|---|---|---|---|"])
    for f,a in [*((f,"E5") for f in (*FOLDS,"final")),("final","E5-control")]:
        q=sealed(out/"adaptation"/a/f"{f}.json")
        lines.append(f"| {f} | {q['selected']} | {len(q['fit_sources'])} | "+" | ".join(
            q["changes"][k] for k in ("geometry","anchor","relation","rank"))+" |")
    lines.extend(["","### Matched effect estimates","",
                  "| Cohort | Comparison | Fixed full delta | Fixed lumbar delta |",
                  "|---|---|---:|---:|"])
    for c in COHORTS:
        for a,b in (("E-selected-frozen","E1"),("E5","E-selected-frozen"),("E5-control","E1"),("E5","E0")):
            if (c,a) not in totals:
                continue
            x,y=totals[c,a],totals[c,b]
            lines.append(f"| {c} | {a} vs {b} | {x['full_identity']-y['full_identity']:+,} "
                         f"| {x['lumbar_correct']-y['lumbar_correct']:+,} |")
    lines.extend(["","| E5 vs E0 | Fixed outcome | Difference and anatomy-bootstrap 95% CI (percentage points) |",
                  "|---|---|---:|"])
    for r in intervals:
        if (r["arm"],r["baseline"])==("E5","E0"):
            low,high=r["micro_95_interval"]
            lines.append(f"| {r['cohort']} | {r['metric']} | {100*r['micro_difference']:+.2f} "
                         f"[{100*low:+.2f}, {100*high:+.2f}] |")
    lines.extend(["","## Oracle decomposition","",
                  "Oracle comparisons use each arm's native measured vertices. These successive gaps do not establish independent "
                  "causal effects. The evaluator also records ideal translations of the predicted relative groups and compares "
                  "them to their measured translations.","",
                  "| Cohort | Arm | Representation gap | Generation gap | Selection gap | Signed offsets correct / qualified |",
                  "|---|---|---:|---:|---:|---:|"])
    for (c,a),r in totals.items():
        if a in ARMS[:7]:
            lines.append(f"| {c} | {a} | {r['cluster_gap']:,} | {r['generation_gap']:,} | {r['selection_gap']:,} "
                         f"| {r['signed_correct']:,}/{r['qualified_edges']:,} |")
    lines.extend(["","## Difficult cases","",
                  "| Anatomy | E1 actual / candidate / cluster | E3 | E4 | E5 | E5 fixed lumbar |",
                  "|---|---:|---:|---:|---:|---:|"])
    for sid in CASES:
        arms=data[sid]["arms"]
        counts=" | ".join(f"{n['numbering']['correct']:,} / {n['candidate']:,} / {n['perfect']:,}"
                          for n in [arms[a]["native"] for a in ("E1","E3","E4","E5")])
        f=arms["E5"]["fixed"]
        lines.append(f"| {sid} | {counts} | {f['lumbar_correct']}/{f['lumbar_support']} |")
    lines.append("")
    for sid in CASES:
        r=data[sid]["arms"]["E5"]
        f,n,g=r["fixed"],r["native"],r["graph"]
        best=max(g["candidates"],key=lambda q:q["correct"])
        selected=next(q for q in g["candidates"] if q["id"]==g["selected_candidate"])
        relative=g["groups"].get("V163-H2")
        lines.append(f"- **{sid}**. E5 reconstructed {f['lumbar_reconstructed']}/{f['lumbar_support']} fixed lumbar bins. "
                     f"The native cluster-to-candidate gap was {n['perfect']-n['candidate']}. The selected map trailed the best "
                     f"admitted candidate by {best['correct']-n['numbering']['correct']} points. That candidate's S2 rank was "
                     f"{best['rank']}. Selected decision was {(selected['decision'] or {}).get('reason','unavailable')}. "
                     +(f"H2 ideal and measured translations recovered {relative['ideal_translation_correct']} and "
                       f"{relative['measured_translation_correct']} points, respectively." if relative else "H2 supplied no relative map."))
    lines.extend(["","## Observation update","",
                  "The s0058 audit added the archived A4 observations to the same original coordinates and reused each "
                  "checkpoint across the two point sets. The receipts trace shared-point embedding changes, cluster correspondence, "
                  "Sacrum motion, graph size and candidate decisions. They also count correctly rejoined and newly fragmented "
                  "same-instance pairs, repaired and introduced cross-instance overlaps, and center errors against a fixed "
                  "reference. These are comparative observations with the complete J-Long model.","",
                  "| Weights | Added points | Changed original semantic labels | Changed original levels | Correct levels gained / damaged |",
                  "|---|---:|---:|---:|---:|"])
    for a,r in sealed(out/"observation_update"/"s0058.json").items():
        lines.append(f"| {a} | {r['points_added']} | {r['semantic']['changed']} | {r['numbering']['changed']} "
                     f"| {r['numbering']['gained']} / {r['numbering']['damaged']} |")
    lines.extend(["","## Advancement","",
                  "E5 must improve both fixed domains on D28, preserve at least 99% of previously correct shared labels in "
                  "each cohort, avoid historical cohort declines, and cause zero new lumbar catastrophes. A catastrophe "
                  "crosses below 20% fixed lumbar correctness from at least 20%.",
                  "","| Cohort | E5 full delta | E5 lumbar delta | Preservation | New catastrophes |",
                  "|---|---:|---:|---:|---|"])
    for c,r in gate.items():
        lines.append(f"| {c} | {r['full_delta']:+,} | {r['lumbar_delta']:+,} | {rate(r['preservation'])} "
                     f"| {r['new_catastrophic'] or 'None'} |")
    d28={a:totals["D28",a] for a in ("E0","E1","E2","E3","E4","E5","E-selected-frozen","X2")}
    milestones={a:[sealed(out/"fits"/f/a/"history.json")[35]["validation"]["score"] for f in FOLDS]
                for a in ("E2","E3","E4")}
    fit_cards={f:sealed(out/"fitting"/f"{f}.json") for f in FOLDS}
    budget=[]
    for a,early in milestones.items():
        later=[fit_cards[f]["arms"][a]["best"]["score"] for f in FOLDS]
        budget.append(f"{a} {100*np.mean(early):.2f}% at 612 updates and {100*np.mean(later):.2f}% "
                      f"at the selected checkpoints")
    lines.extend(["","## Hypothesis outcomes","",
                  "| Hypothesis | Controlled observation |",
                  "|---|---|",
                  f"| H1 expanded Model B supervision | E2 vs E0 on archived D28 geometry changed fixed lumbar correctness "
                  f"by {d28['E2']['lumbar_correct']-d28['E0']['lumbar_correct']:+,} bins. The contrast includes scratch "
                  "initialization and a larger optimization budget. |",
                  f"| H2 adaptation to A2 geometry | E3 vs X2 on identical A2 geometry changed SAP macro F1 from "
                  f"{rate(d28['X2']['SAP_macro_f1'])} to {rate(d28['E3']['SAP_macro_f1'])} and strict matched "
                  f"instances from {d28['X2']['strict_matches']} to {d28['E3']['strict_matches']}. |",
                  f"| H3 mixed geometry | E4 vs E3 on identical A2 geometry changed SAP macro F1 by "
                  f"{100*(d28['E4']['SAP_macro_f1']-d28['E3']['SAP_macro_f1']):+.2f} points and fixed lumbar correctness "
                  f"by {d28['E4']['lumbar_correct']-d28['E3']['lumbar_correct']:+,} bins. See X3 and X4 for archived-cloud "
                  "transfer. |",
                  "| H4 optimization budget | "+". ".join(budget)+". These are inner model-selection measurements. |",
                  f"| H5 representation to numbering | New Model B with frozen numbering changed the D28 native candidate "
                  f"ceiling from {d28['E1']['candidate_oracle']:,} to {d28['E-selected-frozen']['candidate_oracle']:,} "
                  f"and selected correct points from {d28['E1']['native_correct']:,} to "
                  f"{d28['E-selected-frozen']['native_correct']:,} on the same A2 domain. |",
                  f"| H6 downstream adaptation | E5 vs the same V17 checkpoints with frozen numbering changed D28 fixed "
                  f"lumbar correctness by {d28['E5']['lumbar_correct']-d28['E-selected-frozen']['lumbar_correct']:+,} bins. "
                  "The historical E5-control gives the archived Model B contrast. |"])
    gap=max(("cluster_gap","generation_gap","selection_gap"),key=totals["D28","E5"].get)
    target={"cluster_gap":"improve instance support on the matched measured points",
            "generation_gap":"test the measured evidence available to candidate generation",
            "selection_gap":"test independent measured evidence for competing absolute assignments"}[gap]
    lines.extend(["","## Recommendation","",
                  f"The largest remaining D28 E5 diagnostic gap is {gap.replace('_',' ')} "
                  f"at {totals['D28','E5'][gap]:,} points. The next bounded experiment should {target}. "
                  "Replacing official R2/G0 requires its separate promotion protocol.","",
                  "The review ZIP contains learning curves, all point-aligned actor and evaluator receipts, "
                  "the calibrated offline viewer and the SHA-256 inventory. Open viewer/index.html after extraction.",""])
    REPORT.write_text("\n".join(lines))


if __name__=="__main__":
    import sys
    root,out=sys.argv[1:]
    run(Path(root),Path(out))
