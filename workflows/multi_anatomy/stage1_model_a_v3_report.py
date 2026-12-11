"""Summarize V3 reconstruction, transfer availability and matched physical results."""

from pathlib import Path
from statistics import median

import numpy as np

from .stage1_landmark_v6_data import sealed
from .stage1_landmark_v131_evaluate import paired_interval
from .stage1_landmark_v92_evaluate import npz
from .stage1_model_a_v2_review import table
from .stage1_model_a_v3 import ARMS, FOLDS, configuration
from .stage1_model_a_v3_review import V2


COHORTS=("D28","calibration","retrospective")
CASES=("s1372","s1233","s0727","s1395","s1391","s1123","s1405","s0720","s0058","s1379")
REPORT=Path("docs/research/PHASE1_MODEL_A_V3_REPORT.md")


def reconstruction(geo,choice):
    r=geo["reconstruction"][choice]
    columns=r["2d"]["emitted"]
    reference=r["3d"]
    stats={"detector":choice,"positive":r["2d"]["loss"]["verified_echo"],**columns,
           "none_specificity":r["2d"]["operating"]["none_specificity"],"ignore_rate":r["2d"]["ignore_rate"],
           "outliers":reference["outliers_5"],"points":reference["points"],
           "point_distance_median_mm":reference["point_distance_median_mm"],
           "point_distance_p90_mm":reference["point_distance_p90_mm"]}
    for domain in ("echo","first_hit","full","lumbar_echo"):
        stats.update({f"{domain}_{k}":v for k,v in reference[domain].items()})
    return stats


def e2e(geo,arm):
    item=geo["e2e"][arm]
    native=item["native"]
    return {"detector":item["reconstruction"],**item["fixed"],**native["numbering"],**native["structures"],
            **{k:native[k] for k in ("candidate","perfect","fragmented","merged","shift","part_level_side")},
            "known_edges":item["relations"]["qualified"],"correct_edges":item["relations"]["correct"],
            **{f"semantic_{part}_f1":pair["f1"] for part,pair in native["by_part"].items()},
            "official_fixed_full":item.get("official_fixed_correct"),
            "official_native_correct":item.get("official_native",{}).get("correct"),
            "official_native_qualified":item.get("official_native",{}).get("qualified")}


def totals(rows,fields):
    return {k:sum(x.get(k,0) for x in rows.values()) for k in fields}


def analyze(root,out):
    data={p.stem:sealed(p) for p in sorted((out/"evaluation").glob("s*.json"))}
    if len(data)!=44:
        raise ValueError("End-to-end evaluation needs all 44 cases")
    v2={s:sealed(root/V2/"evaluation"/f"{s}.json") for s in data}
    for sid,row in data.items():
        previous=v2[sid]["e2e"]["E0"]["fixed"]
        if any(row["e2e"]["E0"]["fixed"][key]!=previous[key] for key in previous):
            raise ValueError(f"Baseline fixed evaluation differs: {sid}")
    rec_rows=[]
    e2e_rows=[]
    rec_table={}
    e2e_table={}
    cfg=configuration()
    for cohort in COHORTS:
        cases={s:r for s,r in data.items() if r["cohort"]==cohort}
        for arm in ("MA0",*ARMS,"A4","Scratch"):
            current={s:reconstruction(r,r["e2e"]["E1"]["reconstruction"] if arm=="Scratch" else arm)
                     for s,r in cases.items() if arm=="Scratch" or arm in r["reconstruction"]}
            if not current:
                continue
            rec_rows.extend({"anatomy":s,"cohort":cohort,"arm":arm,**x} for s,x in current.items())
            baseline={s:reconstruction(cases[s],"MA0") for s in current}
            kwargs={"draws":cfg["bootstrap_replicates"],"seed":cfg["bootstrap_seed"]}
            ci=paired_interval(current,baseline,"echo_within_2","echo_count",**kwargs)
            key=("echo_within_2","echo_count","lumbar_echo_within_2","lumbar_echo_count","echo_previously",
                 "echo_lost","echo_recovered","points","outliers","matched","accepted_known","positive")
            ts=totals(current,key)
            base=totals(baseline,key)
            f1=lambda item:2*item["matched"]/(item["accepted_known"]+item["positive"])
            coverage=ts["echo_within_2"]/ts["echo_count"]
            retain=1-ts["echo_lost"]/ts["echo_previously"]
            outlier=ts["outliers"]/ts["points"]
            lumbar=ts["lumbar_echo_within_2"]/ts["lumbar_echo_count"]
            rec_table[cohort,arm]={"cohort":cohort,"arm":arm,"cases":len(current),**ts,
                  "f1":f1(ts),"precision":ts["matched"]/ts["accepted_known"],"recall":ts["matched"]/ts["positive"],
                  "baseline_f1_matched":f1(base),"echo_coverage":coverage,"echo_preservation":retain,
                  "outlier_rate":outlier,"lumbar_coverage":lumbar,
                  "macro_none_spec":float(np.mean([r["none_specificity"] for r in current.values()])),
                  "median_case_depth_p90_mm":median(x["depth_p90"] for x in current.values() if x["depth_p90"] is not None),
                  "pass_reconstruction":(ci["micro_difference"]>=cfg["model_a_min_coverage_gain"]
                     and retain>=cfg["model_a_preserved_echo_target"]
                     and outlier<=base["outliers"]/base["points"]+cfg["model_a_max_outlier_increase"]
                     and f1(ts)>=f1(base) and lumbar>=base["lumbar_echo_within_2"]/base["lumbar_echo_count"]+
                         cfg["model_a_min_lumbar_change"]),**ci}
        for arm in ("E0","E1","E3","E4"):
            current={s:e2e(r,arm) for s,r in cases.items() if arm in r["e2e"]}
            if not current:
                continue
            baseline={s:e2e(cases[s],"E0") for s in current}
            ci=paired_interval(current,baseline,"full_identity","support",draws=cfg["bootstrap_replicates"],
                               seed=cfg["bootstrap_seed"])
            cats=[s for s,x in current.items() if x["lumbar_correct"]*5<x["lumbar_support"] and
                  baseline[s]["lumbar_correct"]*5>=baseline[s]["lumbar_support"]]
            e2e_rows.extend({"anatomy":s,"cohort":cohort,"arm":arm,
                              "archived_p2_correct":cases[s]["archived_E0"]["correct"],
                              "v2_full":v2[s]["e2e"]["E1"]["fixed"]["full_identity"],**x} for s,x in current.items())
            keys=("correct","qualified","assigned","part_level_side","support","full_identity","lumbar_correct",
                  "lumbar_support","shared_preserved","shared_damaged","shared_gained","lumbar_shared_preserved",
                  "lumbar_shared_damaged","lumbar_shared_gained","candidate","perfect","eligible_instances",
                  "numbered_50","numbered_75","known_edges","correct_edges")
            e2e_table[cohort,arm]={"cohort":cohort,"arm":arm,"cases":len(current),**totals(current,keys),
                 "median_native_accuracy":median(r["correct"]/r["qualified"] for r in current.values()),
                 "new_catastrophic_lumbar":";".join(cats),
                 **{k:sum(x[k] for x in current.values() if x[k] is not None)
                    for k in ("official_fixed_full","official_native_correct","official_native_qualified") if arm!="E0"},
                 **{f"semantic_{i}_macro_f1":float(np.mean([x[f"semantic_{i}_f1"] for x in current.values()]))
                    for i in range(4)},**ci}
            row=e2e_table[cohort,arm]
            row["shared_preservation"]=row["shared_preserved"]/max(1,row["shared_preserved"]+row["shared_damaged"])
    for label,rows in (("RECONSTRUCTION_PER_ANATOMY",rec_rows),("RECONSTRUCTION_BY_COHORT",list(rec_table.values())),
                       ("END_TO_END_PER_ANATOMY",e2e_rows),("END_TO_END_BY_COHORT",list(e2e_table.values()))):
        table(REPORT.with_name(f"PHASE1_MODEL_A_V3_{label}.csv"),rows)
    return data,rec_table,e2e_table


def learning_curves(out):
    from matplotlib import pyplot as plt
    review=out/"review"
    review.mkdir(exist_ok=True)
    curves=[]
    fig,axes=plt.subplots(2,2,figsize=(10,7),layout="constrained")
    for path in sorted((out/"fits").glob("*/*/seal.json")):
        card=sealed(path)
        history=sealed(path.with_name("history.json"))
        label=f"{card['stage']} {card['arm']}"
        series={"loss":[],"f1":[],"echo_coverage":[],"outliers":[]}
        for event in history:
            validation=event["validation"] or {}
            curves.append({"stage":card["stage"],"arm":card["arm"],"epoch":event["epoch"],"updates":event["updates"],
                          "loss":event["loss"],**{k:validation.get(k) for k in ("f1","echo_coverage","outliers")}})
            series["loss"].append((event["updates"],event["loss"]))
            for key in ("f1","echo_coverage","outliers"):
                if key in validation:
                    series[key].append((event["updates"],validation[key]))
        for ax,(key,values) in zip(axes.ravel(),series.items(),strict=True):
            if values:
                x,y=zip(*values)
                ax.plot(x,y,label=label)
            ax.set_title(key.replace("_"," "))
            ax.set_xlabel("Optimizer updates")
    axes[0,0].legend(fontsize=6,ncol=2)
    fig.savefig(review/"learning_curves.png",dpi=140)
    plt.close(fig)
    table(review/"learning_curves.csv",curves)


def additive_audit(out,data):
    rows=[]
    for sid,case in data.items():
        if "E4" not in case["e2e"]:
            continue
        b=out/"pipeline"/"E0"/sid
        a=out/"pipeline"/"E4"/sid
        old=sealed(b/"actor.json")
        new=sealed(a/"actor.json")
        p=npz(b/"prediction.npz")
        q=npz(a/"prediction.npz")
        n=len(p["xyz_mm"])
        np.testing.assert_array_equal(p["xyz_mm"],q["xyz_mm"][:n])
        delta=np.linalg.norm(p["embedding"]-q["embedding"][:n],axis=1)
        before=old["numbering"]["anchor"]
        after=new["numbering"]["anchor"]
        base=case["e2e"]["E0"]["fixed"]
        changed=case["e2e"]["E4"]["fixed"]
        rows.append({"anatomy":sid,"cohort":case["cohort"],"preserved_original_vertices":n,
                     "new_vertices":len(q["xyz_mm"])-n,
                     "original_vertices_with_semantic_changes":int((p["semantic"]!=q["semantic"][:n]).sum()),
                     "original_vertices_with_level_changes":int((p["level"]!=q["level"][:n]).sum()),
                     "embedding_l2_median":float(np.median(delta)),
                     "original_clusters":int(len(np.unique(p["membership"][p["membership"]>=0]))),
                     "additive_clusters":int(len(np.unique(q["membership"][q["membership"]>=0]))),
                     "original_edge_count":len(old["edges"]),"additive_edge_count":len(new["edges"]),
                     "original_anchor_valid":before["valid"],"additive_anchor_valid":after["valid"],
                     "anchor_displacement_mm":float(np.linalg.norm(np.asarray(before["anchor_xyz"])-
                         np.asarray(after["anchor_xyz"]))) if before["valid"] and after["valid"] else None,
                     "original_candidates":len(old["inventory"]),"additive_candidates":len(new["inventory"]),
                     "fixed_lumbar_delta":changed["lumbar_correct"]-base["lumbar_correct"],
                     "fixed_lumbar_shared_damage":changed["lumbar_shared_damaged"]})
    if rows:
        table(REPORT.with_name("PHASE1_MODEL_A_V3_ADDITIVE_SHARED_POINT_AUDIT.csv"),rows)
    return rows


def report(root,out):
    data,rec,results=analyze(root,out)
    learning_curves(out)
    changed=additive_audit(out,data)
    final=sealed(out/"final_plan.json")
    pct=lambda x:f"{100*x:.2f}%"
    lines=["# Phase 1 Model A V3","## Decision",
           "This campaign compared full-frame training, a wider detector, split-compatible fine-tuning, and a preservation-aware additive reconstruction screen.",
           "All 44 scans have development exposure. The final full-D28 models reserve calibration and retrospective anatomies for evaluation only.",
           "## Data and training",
           "The 44-anatomy archive contains 37,405 synchronized frames. D28 supplies 23,942 frames, 2,198,608 POSITIVE columns, 992,181 NONE columns and 400,511 IGNORE columns.",
           "Each epoch traversed all distinct fitting frames once. The masked categorical cross-entropy weighted each anatomy inversely by its frame count.",
           "The original U-Net has 23,570 parameters. The wider V2 U-Net has 46,382 parameters. Scratch learning rate began at 0.001 and transfer began at 0.0002. AdamW used identical image normalization and the same per-column target. Learning rates halved after epochs 12 and 24.",
           "The inner 17-anatomy fits used two separate selection and calibration anatomies. Their held predictions are scored on each outer fold's seven omitted anatomies. Split-local fits were carried through to the outer comparison so both scratch architectures use matched data exposure.",
           "Transfer lineage is disjoint from each inner split and outer holdout. Fold 3's fitting-side holdouts were reassigned before evaluation to leave all F7 dependencies in the fit. Fine-tuning is unavailable on folds 1 and 2.",
           "Fitting curves were checked at every six passes. Extension from 18 to 36 required the frozen incremental F1 or echo-coverage criterion. The final model schedule and operating threshold came from D28 cross-fitted evidence, then both final models used all 28 D28 anatomies. Threshold transfer from cross-fitted models to the final weights adds uncertainty.",
           "| Stage | Arm | Fit anatomies | Frames per pass | Passes | Examples | Updates | Init | Threshold |",
           "|---|---|---:|---:|---:|---:|---:|---|---:|"]
    for path in sorted((out/"fits").glob("*/*/seal.json")):
        m=sealed(path)
        lines.append(f'| {m["stage"]} | {m["arm"]} | {len(m["split"]["fit"])} | {m["fitting"]["frames"]:,} | {m["epochs"]} | {m["examples_processed"]:,} | {m["updates"]:,} | {m["initialization"] or "Scratch"} | {m["threshold"]:.2f} |')
    lines += ["## Reconstruction","Echo coverage samples are shared across reconstructions. Preserved support uses the set of echo bins covered by the archived reconstruction. First-hit, full-surface and lumbar-qualified metrics and per-case results are in the CSVs.",
              "| Cohort | Arm | Cases | Echo F1 | Covered at 2 mm | Baseline support preserved | Outliers >5 mm | Qualified lumbar coverage |",
              "|---|---|---:|---:|---|---:|---:|---:|"]
    for (cohort,arm),r in rec.items():
        lines.append(f'| {cohort} | {arm} | {r["cases"]} | {pct(r["f1"])} | {r["echo_within_2"]:,}/{r["echo_count"]:,} | {pct(r["echo_preservation"])} | {pct(r["outlier_rate"])} | {pct(r["lumbar_coverage"])} |')
    lines += [f'Cross-fitted D28 evidence selected **{final["scratch"]}** for the full-D28 scratch fit.',
              f'{final["complementary_cases"]} D28 anatomies supplied enough complementary scratch support to screen the additive rule. The rule yielded material new support in {final["additive_positive_cases"]} anatomies. Downstream additive reconstruction was {"enabled" if final["additive"] else "gated off"}.',
              "The additive rule accepts otherwise-unmeasured candidate rays only with calibrated independent-lane corroboration. It appends only previously unoccupied voxels and retains archived raw returns and fused representatives.",
              "## End-to-end",
              "E0 is the exact archived routing and V16.4 P2. E1 is selected V3 scratch, E3 is V3 fine-tuning where compatible, and E4 is the conditional additive arm. J-Long, G0, A1, E2, signed relations, H2/H3, S2 and P2 were held fixed. The A1 fallback and R2/G0 comparison on each new cloud were recomputed on that cloud.",
              "| Cohort | Arm | Cases | Native correct / qualified | Fixed identity | Fixed lumbar identity | Shared gain | Shared damage | Shared preservation | New lumbar failures |",
              "|---|---|---:|---|---|---|---:|---:|---:|---|"]
    for (cohort,arm),e in results.items():
        lines.append(f'| {cohort} | {arm} | {e["cases"]} | {e["correct"]:,}/{e["qualified"]:,} | {e["full_identity"]:,}/{e["support"]:,} | {e["lumbar_correct"]:,}/{e["lumbar_support"]:,} | {e["shared_gained"]:,} | {e["shared_damaged"]:,} | {pct(e["shared_preservation"])} | {e["new_catastrophic_lumbar"] or "—"} |')
    lines += ["Original R2/G0 native counts are 28,358/34,023, 6,014/6,268 and 11,633/14,083 for D28, calibration and retrospective.",
              "| Cohort | Reconstruction | Official native correct / qualified | Official fixed identity | Scratch or transfer fixed difference vs matched archived P2 (95% interval) |",
              "|---|---|---|---|---|"]
    for (cohort,arm),e in results.items():
        if arm=="E0":
            continue
        lo,hi=(100*x for x in e["micro_95_interval"])
        lines.append(f'| {cohort} | {arm} | {e["official_native_correct"]:,}/{e["official_native_qualified"]:,} | '
                     f'{e["official_fixed_full"]:,}/{e["support"]:,} | {100*e["micro_difference"]:+.2f} [{lo:+.2f}, {hi:+.2f}] pp |')
    lines += ["Anatomy-paired bootstrap intervals are reported with the cohort tables. A catastrophic change is a fixed lumbar accuracy crossing below 20% from at least 20%. Partial transfer coverage is evaluated on its matched subset.",
              "## Difficult cases","| Anatomy | Arm | Fixed identity | Fixed lumbar | Selected native correct | Candidate oracle | Cluster oracle | Shared damage |",
              "|---|---|---|---|---:|---:|---:|---:|"]
    for sid in CASES:
        for arm in data[sid]["e2e"]:
            e=e2e(data[sid],arm)
            lines.append(f'| {sid} | {arm} | {e["full_identity"]}/{e["support"]} | {e["lumbar_correct"]}/{e["lumbar_support"]} | {e["correct"]} | {e["candidate"]} | {e["perfect"]} | {e["shared_damaged"]} |')
    lines += ["The interpretations below compare measured availability, representation, candidate availability and realized selection. "
              "They do not assign causation when stages remain confounded."]
    for sid in CASES:
        now=data[sid]
        e=e2e(now,"E1")
        base=e2e(now,"E0")
        recon=reconstruction(now,e["detector"])
        before=reconstruction(now,"MA0")
        constraints=[]
        if recon["lumbar_echo_within_2"]<before["lumbar_echo_within_2"]:
            constraints.append("lumbar support declined before Model B")
        if e["shift"]:
            constraints.append(f"the emitted numbering has a systematic {e['shift']:+d} shift")
        counts={"cluster representation":e["qualified"]-e["perfect"],
                "candidate availability":e["perfect"]-e["candidate"],
                "candidate selection":max(0,e["candidate"]-e["correct"])}
        bottleneck=max(counts,key=counts.get)
        if counts[bottleneck]:
            constraints.append(f"the largest native oracle gap is {bottleneck} ({counts[bottleneck]} points)")
        lines.append(f'- **{sid}**. Qualified lumbar echo cover {before["lumbar_echo_within_2"]} → {recon["lumbar_echo_within_2"]}. '
                     f'Fixed lumbar identity {base["lumbar_correct"]} → {e["lumbar_correct"]}. '
                     +(". ".join(x[0].upper()+x[1:] for x in constraints)+"." if constraints else "No native oracle gap was measured."))
    selected=rec["D28","Scratch"]
    baseline=rec["D28","MA0"]
    lines += ["## Interpretation",
              f'The D28 scratch detector reached {pct(selected["f1"])} echo F1 against {pct(baseline["f1"])} for the archived routing and {pct(selected["echo_coverage"])} fixed echo coverage against {pct(baseline["echo_coverage"])}. V2 detector arms reached 87.93–91.14% echo F1 with 510 updates per D28 fit. The V3 curves expose when added optimization improves fitting-side performance. Differences also include unique full-frame exposure and the prespecified learning-rate schedule.',
              f'The prespecified scratch reconstruction gate {"passed" if selected["pass_reconstruction"] else "failed"}. The fixed D28 full-identity scratch difference was {100*results["D28","E1"]["micro_difference"]:+.2f} percentage points.',
              "Clinical validation remains NOT_ESTABLISHED. Phase 1 remains open and Phase 2 is outside scope."]
    gates={}
    for variant,detector in (("E1","Scratch"),("E3","A3"),("E4","A4")):
        pairs=[(rec[c,detector],results[c,variant]) for c in COHORTS
               if (c,detector) in rec and (c,variant) in results]
        gates[variant]=len(pairs)==len(COHORTS) and all(
            r["pass_reconstruction"] and e["micro_difference"]>0 and e["shared_preservation"]>=.99
            and not e["new_catastrophic_lumbar"] for r,e in pairs)
    lines.append("### Preservation decision")
    lines.append("The joint gate checks fixed reconstruction coverage, echo preservation, outlier tolerance, lumbar coverage, "
                 "matched F1, fixed full-identity improvement and at least 99% shared-label preservation without a new lumbar catastrophe.")
    for variant,passed in gates.items():
        lines.append(f'- **{variant}**. Joint gate {"passed" if passed else "did not pass"}.')
    if not any(gates.values()):
        lines.append("Retain the archived Model A routing with V16.4 P2. The official R2/G0 configuration and V14.1 A1 fallback remain in place.")
    if ("D28","A4") in rec:
        lines.append("Additive geometry retains every original measured observation and voxel representative. Downstream semantic and numbering "
                     "inference may still change because the whole cloud is processed together.")
    rejected=[]
    for sid,row in data.items():
        for arm in row["e2e"]:
            card=sealed(out/"pipeline"/arm/sid/"actor.json")
            for generator,items in card.get("invalid_graph_candidates",{}).items():
                rejected.extend({"anatomy":sid,"arm":arm,"generator":generator,**item} for item in items)
    if rejected:
        table(out/"review"/"rejected_graph_candidates.csv",rejected)
        lines += ["## Frozen graph admission on new geometry",
                  f'The original V16.4 inventory assertion stopped an initial actor shard. During the resumed run, {len(rejected)} '
                  'rejected candidate records were created and excluded by the exact existing graph admission predicates before assembly. '
                  'Ranking, thresholds and the original A1 fallback were unchanged. Previously sealed actor outputs were reused.']
    if changed:
        most=min(changed,key=lambda r:r["fixed_lumbar_delta"])
        lines += ["## How additive geometry affects the frozen Model B",
                  f'Original coordinates and index order were verified for {len(changed)} additive maps. '
                  f'The largest fixed lumbar decline was {most["anatomy"]} ({most["fixed_lumbar_delta"]:+,} bins). '
                  f'That run added {most["new_vertices"]} points and changed semantic predictions at '
                  f'{most["original_vertices_with_semantic_changes"]} original points. '
                  f'The global pipeline also changed {most["original_vertices_with_level_changes"]} original point levels. '
                  'The additive audit records embedding distance, cluster and graph counts, anchor displacement and candidate counts for each case.']
    budgets=sealed(out/"d28_budget_diagnostic.json")
    lines += ["## Optimization controls on matched D28 anatomy folds",
              "All entries use the same 0.53 column threshold. V2 selected checkpoints are drawn from the six-epoch campaign. V3 at 6 and 18 epochs uses the same full-frame training recipe, so the change between those rows isolates training duration within V3.",
              "| Detector | Epoch | Anatomy-macro F1 | Pooled F1 |",
              "|---|---:|---:|---:|"]
    for arm,epoch in (("MA1",6),("MA3",6),("A1",6),("A1",18),("A2",6),("A2",18)):
        rr=[r for r in budgets if r["arm"]==arm and r["epoch"]==epoch]
        pooled=2*sum(x["matched"] for x in rr)/sum(
            2*x["matched"]+x["wrong_depth_on_positive"]+x["accepted_on_negative"]+x["missed_positives"] for x in rr)
        lines.append(f'| {arm} | {epoch} | {pct(float(np.mean([r["f1"] for r in rr])))} | {pct(pooled)} |')
    table(out/"review"/"held_training_budget.csv",budgets)
    # Keep Markdown rows contiguous while separating sections from prose.
    text=[]
    for i,line in enumerate(lines):
        if i and not (line.startswith("|") and lines[i-1].startswith("|")):
            text.append("")
        text.append(line)
    REPORT.write_text("\n".join(text)+"\n")
    print(REPORT,flush=True)


if __name__=="__main__":
    import sys
    report(*(Path(v) for v in sys.argv[1:]))
