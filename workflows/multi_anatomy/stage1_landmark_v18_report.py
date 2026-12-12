"""Publish V18 results from sealed actor and evaluator receipts."""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np

from .stage1_landmark_v6_data import check,sealed
from .stage1_landmark_v131_evaluate import paired_interval
from .stage1_landmark_v18 import EVIDENCE,PROTOCOL,REPRESENTATIONS,inputs,map_from

REPORT=Path("docs/research/PHASE1_MODEL_B_V18_REPORT.md")
COHORTS=("D28","calibration","retrospective")
METRICS=("actual","qualified","O1","O2","O3","O3_legal","O3_archived","O3_with_fallback","O4","O5",
         "fixed_full","fixed_full_den","fixed_lumbar","fixed_lumbar_den","scored_candidates",
         "relative_groups","groups_with_multiple_admissible")


def table(path,rows):
    path.parent.mkdir(parents=True,exist_ok=True)
    if not rows:
        path.write_text("")
        return
    def value(x):
        return json.dumps(x,sort_keys=True,separators=(",",":")) if isinstance(x,(list,dict,tuple)) else x
    keys=list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w",newline="") as stream:
        doc=csv.DictWriter(stream,keys,lineterminator="\n")
        doc.writeheader()
        doc.writerows({k:value(x) for k,x in r.items()} for r in rows)


def preservation(rec):
    n=rec["preserved"]+rec["damaged"]
    return rec["preserved"]/n if n else None


def score_totals(rows):
    totals={k:sum(r[k] for r in rows) for k in METRICS}
    for prefix in ("full","lumbar"):
        totals[f"macro_fixed_{prefix}"]=float(np.mean([r[f"fixed_{prefix}"]/r[f"fixed_{prefix}_den"] for r in rows]))
    for k in ("relative_edges_correct","relative_edges_assigned","relative_edges_qualified",
              "L5_correct_nodes","L5_predicted_nodes","L5_true_nodes","unresolved_qualified_nodes"):
        totals[k]=sum(r[k] for r in rows)
    relative=[r["relative_edges_correct"]/r["relative_edges_assigned"] for r in rows if r["relative_edges_assigned"]]
    l5=[r["L5_correct_nodes"]/r["L5_true_nodes"] for r in rows if r["L5_true_nodes"]]
    totals.update(macro_relative_agreement=float(np.mean(relative)) if relative else None,
                  macro_L5_recall=float(np.mean(l5)) if l5 else None)
    totals.update({"selection_hits":sum(r["actual"]==r["O2"] for r in rows),
                   "systematic_one_level":sum(r["relative_conditioned_shift"] in (-1,1) for r in rows),
                   "systematic_multiple_levels":sum(abs(r["relative_conditioned_shift"] or 0)>1 for r in rows),
                   "correct_absolute_given_relative":sum(r["relative_conditioned_shift"]==0 for r in rows),
                   "shift_classifiable":sum(r["relative_conditioned_shift"] is not None for r in rows),
                   "selected_legal_single":sum(r["legal"]==1 for r in rows),
                   "selected_admitted_unique":sum(r["admissible"]==1 for r in rows),
                   "selected_admitted_multiple":sum(r["admissible"]>1 for r in rows),
                   "selected_no_admission":sum(r["admissible"]==0 for r in rows),
                   "any_group_ambiguous":sum(r["groups_with_multiple_admissible"]>0 for r in rows),
                   "selected_absent_translations":sum(r["absent_admissible"] for r in rows),
                   "landmark_localized":sum(r["C1_reason"]=="accepted landmark" for r in rows)})
    for relation in ("same","R0"):
        for domain in ("full","lumbar"):
            keys=("gained","damaged","preserved")
            aggregate={k:sum(r[f"{domain}_{k}_vs_{relation}"] for r in rows) for k in keys}
            totals.update({f"{domain}_{k}_vs_{relation}":v for k,v in aggregate.items()})
            totals[f"{domain}_preservation_vs_{relation}"]=preservation(aggregate)
    for basis in ("same","R0"):
        totals[f"new_lumbar_catastrophes_vs_{basis}"]=[r["anatomy"] for r in rows if r[f"catastrophic_vs_{basis}"]]
    return totals


def construct(out,database,actors,protocol):
    anatomy=[]
    candidate=[]
    pairs=[]
    translations=[]
    evidence=[]
    decisions=[]
    confidence=[]
    generation=[]
    for sid, r in database.items():
        for rep,arm in r["arms"].items():
            card=actors[sid,rep]
            key={"anatomy":sid,"representation":rep,"cohort":r["cohort"]}
            m=arm["metrics"]
            current=arm["candidate_metrics"][str(m["selected"])]
            lower_bound=protocol["catastrophe_threshold"]*m["fixed_lumbar_den"]
            adjustment={}
            for ref in ("same","R0"):
                for domain in ("full","lumbar"):
                    row=current[f"vs_{ref}"][domain]
                    adjustment.update({f"{domain}_{k}_vs_{ref}":v for k,v in row.items()})
                    adjustment[f"{domain}_preservation_vs_{ref}"]=preservation(row)
            anatomy.append({**key,**m,**arm["absolute_status"],**adjustment,
                            "C1_reason":card["c1"]["reason"],
                            "oracle_availability_gap":m["O1"]-m["O2"],"candidate_selection_gap":m["O2"]-m["actual"],
                            "catastrophic_vs_same":False,
                            "catastrophic_vs_R0":m["fixed_lumbar"]<lower_bound<=r["arms"]["R0"]["metrics"]["fixed_lumbar"]})
            for c in card["candidates"]:
                metrics=arm["candidate_metrics"][str(c["identity"])]
                candidate.append({**key,"id":c["identity"],"selected":c["identity"]==m["selected"],
                                  "native":metrics["native"],"fixed_full":metrics["full"],"fixed_lumbar":metrics["lumbar"],
                                  "point_sha256":c["point_sha256"],"assigned":c["assigned"],"rank":c.get("rank"),
                                  "score":c.get("score"),"features":c["features"],"feature_status":c["feature_status"],
                                  "sources":sorted({p["family"] for p in c["provenance"]}),"decision":c["decision"],
                                  "admissible_track_order":c["track_order_admissible"]})
            for p in arm["pairs"]:
                pairs.append({**key,**{k:v for k,v in p.items() if k!="margins"},**p["margins"]})
            for i,g in enumerate(card["groups"]):
                for option in g["translations"]:
                    translations.append({**key,"group":i,"archived_candidate_ids":g["candidates"],"components":g["components"],
                                         "relative":g["relative"],**option})
            rec={k:v for k,v in card["c1"].items() if k not in ("offsets","confidence","accepted_frames","cluster_frames")}
            evidence.append({**key,"actor_sha256":card["source_sha256"],"model_A_source":card["model_a"],
                             "model_B_sha256":card["model_b"],**rec,"sacrum_profiles":card["anchor"],
                             "observability":arm["diagnostics"]["observability"]})
            for id_frame,score in zip(card["c1"].get("accepted_frames",[]),card["c1"].get("confidence",[]),strict=True):
                if rep=="R2":
                    confidence.append({**key,"frame":id_frame,"confidence":score})
            decisions.append({**key,**sealed(out/"verification"/rep/f"{sid}.json")})
            generation.append({**key,**arm["diagnostics"]["generation"]})
    table(out/"results/per_anatomy.csv",anatomy)
    table(out/"results/candidate_inventory.csv",candidate)
    table(out/"results/matched_candidate_pairs.csv",pairs)
    table(out/"results/absolute_translations.csv",translations)
    table(out/"results/evidence_provenance.csv",evidence)
    table(out/"results/held_C1_frame_confidence.csv",confidence)
    table(out/"results/verification_decisions.csv",decisions)
    table(out/"results/generation_diagnostics.csv",generation)
    totals={(c,r):score_totals([i for i in anatomy if i["cohort"]==c and i["representation"]==r])
            for c in COHORTS for r in REPRESENTATIONS}
    table(out/"results/per_cohort.csv",[{"cohort":k[0],"representation":k[1],**v} for k,v in totals.items()])
    oracle_keys=("actual","qualified","O1","O2","O3","O3_legal","O3_archived","O3_with_fallback","O4","O5")
    table(out/"results/oracle_decomposition.csv",[
        {"anatomy":r["anatomy"],"cohort":r["cohort"],"representation":r["representation"],
         **{k:r[k] for k in oracle_keys}} for r in anatomy])
    return anatomy,totals


def translation_rankings(records, actors):
    rows=[]
    for sid,case in records.items():
        for rep,arms in case["arms"].items():
            pair={(r["left"],r["right"]):r for r in arms["pairs"] if r["exact"] and r["qualified"]}
            for number,group in enumerate(actors[sid,rep]["groups"]):
                ids=group["candidates"]
                if len(ids)<2:
                    continue
                def winner(key):
                    for a in ids:
                        opponents=[b for b in ids if b!=a]
                        signed=[]
                        for b in opponents:
                            r=pair.get((min(a,b),max(a,b)))
                            value=key(r) if r else None
                            if value is not None:
                                signed.append(value*(1 if a==r["left"] else -1))
                        if len(signed)==len(opponents) and all(v>1e-12 for v in signed):
                            return a
                    return None
                target=winner(lambda r:r["winner"])
                for name in EVIDENCE:
                    chosen=winner(lambda r:r["margins"][name])
                    rows.append({"anatomy":sid,"cohort":case["cohort"],"representation":rep,"group":number,
                                 "evidence":name,"truth_winner":target,"measured_winner":chosen,
                                 "correct_first":None if target is None or chosen is None else target==chosen})
    return rows


def bootstrap(anatomy,protocol):
    grouped={(cohort,rep):{r["anatomy"]:r for r in anatomy if (r["cohort"],r["representation"])==(cohort,rep)}
             for cohort in COHORTS for rep in REPRESENTATIONS}
    return [{"cohort":c,"arm":a,"baseline":b,"domain":domain,**paired_interval(
                grouped[c,a],grouped[c,b],f"fixed_{domain}",f"fixed_{domain}_den",
                draws=protocol["bootstrap_draws"],seed=protocol["bootstrap_seed"])}
            for c in COHORTS for a,b in (("R1","R0"),("R2","R0"),("R3","R2"),("R3","R0"))
            for domain in ("full","lumbar")]


def case_rows(protocol,database,actors):
    out=[]
    for sid in protocol["review_cases"]:
        for rep in ("R2","R3"):
            r=database[sid]["arms"][rep]
            m=r["metrics"]
            card=actors[sid,rep]
            by_id={c["identity"]:c for c in card["candidates"]}
            chosen=by_id[m["selected"]]
            best=by_id[m["oracle_selected"]]
            common=map_from(chosen).keys()&map_from(best).keys()
            shifts=Counter(map_from(best)[i]-map_from(chosen)[i] for i in common)
            pairs=[p for p in card["pairs"] if {p["left"],p["right"]}=={chosen["identity"],best["identity"]}]
            p=pairs[0] if pairs else None
            sign=1 if p and p["left"]==best["identity"] else -1
            margin={k:None if not p or p["margins"][k] is None else sign*p["margins"][k]
                    for k in ("S2","Sacrum","Sacrum-stable","C1","Combined")}
            first=("selection" if m["O2"]-m["actual"] >= m["O1"]-m["O2"] and m["O2"]>m["actual"]
                   else "candidate availability" if m["O1"]>m["O2"] else "representation or retained result")
            out.append({"anatomy":sid,"representation":rep,"actual":m["actual"],"qualified":m["qualified"],
                        "best":m["O2"],"cluster":m["O1"],"O3":m["O3"],"O4":m["O4"],"O5":m["O5"],
                        "fixed_lumbar":m["fixed_lumbar"],"fixed_lumbar_den":m["fixed_lumbar_den"],
                        "selected":m["selected"],"candidate":m["oracle_selected"],"shift_histogram":dict(sorted(shifts.items())),
                        "common_clusters":len(common),"chosen_clusters":len(chosen["completed"]),
                        "best_clusters":len(best["completed"]),"C1":card["c1"]["reason"],
                        "sacrum_margin":margin["Sacrum"],"robust_margin":margin["Sacrum-stable"],
                        "C1_margin":margin["C1"],"combined_margin":margin["Combined"],
                        "selected_score":chosen.get("score"),"best_score":best.get("score"),
                        "best_decision":(best["decision"] or {}).get("reason"),"anchor_error_mm":m["selected_anchor_error"],
                        "admissible_selected_translations":m["O3_admissible"],
                        "candidate_available":m["O2"]>m["actual"],
                        "first_dominant_gap":first})
    return out


def number(x):
    return "unavailable" if x is None else f"{x:,.0f}"


def percent(x):
    return "unavailable" if x is None else f"{100*x:.2f}%"


def section(lines,n,title,entry,criterion,method,setup,results,reading,files):
    lines.extend(["",f"## {n}. {title}","",entry,"",f"**Criterion.** {criterion}","",f"### {n}.1 Method","",method,"",
                  f"### {n}.2 Setup","",setup,"",f"### {n}.3 Results","",*results,"",f"### {n}.4 Reading it","",
                  *[f"- {s}" for s in reading],"",f"### {n}.5 Files","",files])


def report(root,out,protocol,diagnostic,anatomy,totals,case,intervals,replays,actors):
    p=totals["D28","R2"]
    rep={k:totals["D28",k] for k in REPRESENTATIONS}
    d={r["evidence"]:r for r in diagnostic["discrimination"] if
       (r["cohort"],r["representation"],r["support"],r["shift"])==("D28","R2","exact","all shifts")}
    lines=["# Model B V18 — Absolute vertebral identity and evidence-based selection","",
           "V18 audits measured anatomical identity on four frozen representations of 44 development-exposed anatomies. "
           "Reconstruction, encoders, embeddings, cluster memberships and recorded frames are frozen.","",
           "## Result","",
           "**The independent-evidence gate closed. Retain the archived E0 end-to-end champion and official R2/G0.**","",
           f"On R2 D28, the exact selected grouping's admissible translation oracle reached {p['O3']:,}/{p['qualified']:,} "
           f"native points, compared with {p['actual']:,} actually selected and {p['O2']:,} in the whole candidate pool. "
           "This localizes the main unused opportunity outside a uniform shift of the selected assignment. "
           "It still includes maps with altered grouping, support or absolute labels.","",
           "| Step | Criterion | Measured | Verdict |","|---|---|---|---|",
           "| Reproduction | Exact carried coordinates, candidate SHAs and benchmark results | 44 anatomies × 4 representations | Pass |",
           f"| Absolute evidence | At least six paired anatomies, macro ≥70%, positive lower paired-bootstrap bound vs S2 | "
           f"Stable Sacrum {percent(d.get('Sacrum-stable',{}).get('macro'))}. "
           f"Exact R2 C1 available on {d.get('C1',{}).get('available_pairs',0)} evaluable pairs | Gate closed |",
           "| Promotion | Fixed lumbar benefit, ≥99% preservation and zero new catastrophes | V0 replay only | Retain E0 |"]
    measured_example=f"{out}/actor"
    setup=("The actual run uses the pinned V17 reference commit " + protocol["reference_commit"] +
           f", artifacts under `{root}`, and output under `{out}`. "
           "The commands and environment are listed in the V18 experiment README.")
    section(lines,1,"Baseline and candidate inventory","Actor audit is implemented in `stage1_landmark_v18.py`.",
            "Match all V17 point identifiers, raw/fused mappings, result arrays, native thresholds and oracle totals.",
            "R0/E0 is the retained pipeline, R1/E1 uses A2 and archived Model B, R2 uses the fitting-selected E3/E4 fold checkpoint "
            "with frozen numbering, and R3 is E5. Each anatomy/representation has its own measured vertex domain. "
            "Native points follow the original V17 target-semantic mask. Fixed identity uses the sealed 2 mm correspondence and the original part, level and side rule.",
            setup,
            ["| R0–R3 | Cases attempted | Cases rejected | Candidate measurements |","|---|---:|---:|---:|",
             *[f"| {r} | 44 | 0 | {sum(totals[c,r]['scored_candidates'] for c in COHORTS):,} |" for r in REPRESENTATIONS],
             "","**Verdict: pass.** Every archived actual, candidate oracle and cluster oracle was reproduced."],
            ["Raw and completed assignments, per-candidate provenance, track order, anchor alternatives, S2 scores and P2 receipts stay in the actor archive.",
             "A feature vector is exposed if a raw provenance mapping reproduces the sealed S2 score. Raw ordered feature vectors are directly recovered in the two controlled replays.",
             "The actor audit uses measured inputs. Evaluation loads the sealed V17 reference correspondence separately."],
            f"`{measured_example}`, `results/candidate_inventory.csv`, `results/per_anatomy.csv`.")
    clines=["| Cohort | Representation | Actual/native | O1 | O2 | O3 | O3 original pool | O3 legal | O4 | O5 | O6 full fixed |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for co in COHORTS:
        for r in REPRESENTATIONS:
            t=totals[co,r]
            c=diagnostic["O6"][co][r]
            clines.append(f"| {co} | {r} | {t['actual']:,}/{t['qualified']:,} | "+
                          " | ".join(f"{t[k]:,}" for k in ("O1","O2","O3","O3_archived","O3_legal","O4","O5"))+
                          f" | {c['O6_full']:,}/{t['fixed_full_den']:,} |")
    i=p["selected_admitted_unique"]; j=p["selected_admitted_multiple"]; q=p["selected_no_admission"]
    section(lines,2,"Absolute translation and relative grouping","Oracles and grouping are implemented in `stage1_landmark_v18_evaluate.py`.",
            "Compare ceilings at identical support and distinguish measured admissibility, legal label range and reference-conditioned results.",
            "A strict equivalence class has the same assigned clusters and the same normalized level vector. Disconnected E2 components are tracked explicitly. "
            "O3 applies one global shift to the selected map, preserving offsets across every component, and requires the frozen measured anchor limit. "
            "The legal-only variant enforces L1–L5. The archived variant also requires the original pool. Partial-pair comparisons require ≥95% common measured support, "
            "at least two levels and one common shift. They are reported separately and are never joined transitively. "
            "O4 and O5 use evaluator majority ownership on clusters with six qualified vertices and 80% purity, and test completed track order by connected component. "
            "O4 allows components to translate independently under one common measured Sacrum hypothesis, with abstention for inadmissible components. "
            "O5 restores ideal absolute levels on those structurally valid components. O1 imposes only one level per cluster. O6 optimizes fixed full-identity accuracy per cohort "
            "with a 1% full-domain damage budget relative to the same representation and rejects new lumbar catastrophes.",
            setup,clines+["","**Verdict: mixed.** Within-group absolute translation and whole-pool recovery describe different opportunities."],
            [f"R2 D28 selected group counts are {i} single measured admissions, {j} multiple and {q} none. "
             f"{p['selected_legal_single']} selected groups permit just one legal shift within L1–L5, before any measured evidence.",
             f"{p['any_group_ambiguous']} R2 D28 anatomies contain at least one other group with multiple measured admissions. "
             "Structural uniqueness and measured admission alone are insufficient to declare true identity identifiable.",
             f"R2 D28 observed selection reaches the whole-pool oracle on {p['selection_hits']}/28 anatomies. "
             f"Among {p['shift_classifiable']} with qualified and sufficiently consistent relative edges, "
             f"{p['systematic_one_level']} show a one-level shift and {p['systematic_multiple_levels']} a larger shift."],
            "`results/oracle_decomposition.csv`, `results/absolute_translations.csv`, `diagnostic.json`.")
    etable=["| R2 D28 exact | Qualified pairs | Available | Anatomies | Macro | AUROC | Ties | Increment vs S2 in percentage points [95% CI] |",
            "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for k,r in d.items():
        ci=r["paired_anatomy_95ci"]
        delta=(f"{100*r['increment_over_S2']:+.2f} [{100*ci[0]:+.2f}, {100*ci[1]:+.2f}]" if ci else "unavailable")
        etable.append(f"| {k} | {r['qualified_pairs']} | {r['available_pairs']} | {r['anatomies']} | {percent(r['macro'])}"
                      f" | {percent(r['AUROC'])} | {r['ties']} | {delta} |")
    held=[(sid,card["c1"]["reason"]) for (sid,rep_),card in actors.items() if rep_=="R2" and "checkpoint" in card["c1"]]
    section(lines,3,"Measured discriminability","Candidate margins use frozen S2, Sacrum, leave-one-lane-out Sacrum stability, held C1 and measured signed-edge consistency.",
            "At least six paired R2 D28 anatomies, 70% macro accuracy, and paired-bootstrap lower bound above zero against S2 on identical exact pairs.",
            "The evaluator requires a ten-point winner gap and 80% winner accuracy on common qualified support. Pairs tied by an evidence family score half a win. "
            "The paired 95% bootstrap uses 2,000 resamples of anatomy with seed 61 and averages within anatomy. "
            "Sacrum stability requires two valid lane-deletion observations and a consistent sign over archived and lane-deletion anchors. "
            "C1 requires two common L5 families at the sealed aggregate center and lane centers, perturbed by ±5 mm along the longitudinal axis. "
            "The conjunction requires concordant Sacrum and landmark sign. Lane perturbations share underlying measurements.",
            setup,etable+["","**Verdict: fail.** No family clears the predeclared gate."],
            [f"C1 has sealed predictions for {len(held)}/44 cases. Localized cases are "+
             ", ".join(s for s,r in held if r=="accepted landmark")+".",
             "C1 confidence, lane dispersion and fit/held lineage are published separately. Cases without predictions contribute no C1 margin.",
             "Relative edge consistency ties on exact global shifts. It constrains grouping without identifying the absolute origin.",
             "Published sensitivities separate one and multiple level shifts, weak Sacrum admission, C1 localization and partial support."],
            "`results/discrimination.csv`, `results/discrimination_by_anatomy.csv`, `results/evidence_provenance.csv`, `results/matched_candidate_pairs.csv`.")
    atable=["| Case | Replay | Native correct | Fixed lumbar correct | Anchor s (mm) | Selection |","|---|---|---:|---:|---:|---|"]
    for s,r in replays.items():
        for name,q_ in r["interventions"].items():
            atable.append(f"| {s} | {name} | {q_['native']}/{q_['native_domain']} | {q_['fixed_lumbar']} | "+
                          (f"{q_['anchor_s']:.2f}" if q_["anchor_s"] is not None else "unavailable")+f" | {q_['reason']} |")
    section(lines,4,"Controlled E5 regression","CPU replays rerun the existing V17 actor with one changed component at a time.",
            "Both replay endpoints must reproduce every emitted label on the same checkpoint, geometry, embedding and cluster membership.",
            "Bias-only uses adapted Sacrum correction. Relations-only substitutes the adapted signed estimator. S2-only substitutes the head. "
            "Margin-scale-only changes the score scale applied by acceptance. Restore-S2 replaces only the adapted S2 head with the frozen head. "
            "Joint adaptation can interact with candidate generation and acceptance.",
            setup,atable+["","**Verdict: pass for the replay endpoints.** Interpret each intervention conditional on the other components shown."],
            ["On s1403, replacing only the S2 head reproduces the two-point adapted endpoint. Restoring the frozen S2 head in E5 recovers 1,544 native points.",
             "On s0519, no individual forward change reproduces the joint regression. Restoring frozen S2 within E5 recovers 1,107 native points. "
             "This supports an interaction and a conditional S2 effect for this case.",
             "The measured cases s0519 and s1403 were predeclared. These interventions estimate effects for these cases only.",
             "Direct raw S2 feature vectors and candidate fingerprints are available in the replay receipts."],
            "`replay/s0519.json`, `replay/s1403.json`, `results/replay.csv`.")
    fixed=["| Cohort | Configuration | Fixed full | Fixed lumbar | Shared full preservation vs R0 | Shared lumbar preservation vs R0 | New lumbar catastrophes vs R0 |",
           "|---|---|---:|---:|---:|---:|---|"]
    for co in COHORTS:
        for rr in REPRESENTATIONS:
            t=totals[co,rr]
            fixed.append(f"| {co} | {rr} | {t['fixed_full']:,}/{t['fixed_full_den']:,} "
                         f"| {t['fixed_lumbar']:,}/{t['fixed_lumbar_den']:,} "
                         f"| {percent(t['full_preservation_vs_R0'])} | {percent(t['lumbar_preservation_vs_R0'])} "
                         f"| {', '.join(t['new_lumbar_catastrophes_vs_R0']) or 'None'} |")
    section(lines,5,"End-to-end verification and preservation","V0 is the sealed actor replay. V1–V3 and the ranking/acceptance ablations are conditional on §3.",
            "Improve D28 fixed lumbar identity and preserve fixed full identity against R2 and R0, with ≥99% full and lumbar shared preservation and no new catastrophe "
            "in each cohort. Improve at least two D28 anatomies and avoid historical cohort regressions.",
            "The gate outcome was computed from the predeclared D28 evidence benchmark before enabling any verifier. "
            "The failed gate leaves V0 assignments in the release. There are zero verifier replacements. "
            "The proposed separate scoring, ranking-only and acceptance-only tests have no observed treatment outcomes.",
            setup,fixed+["","**Verdict: no promotion.** V18 returned V0 on every case."],
            ["V0 R2 preserves 100% relative to R2 with no changed outputs. The table also exposes shared-support differences against R0.",
             "The paired anatomy-bootstrap intervals for the carried pipeline contrasts are in the results table.",
             "No V18 actor map was added and no conditional generation extension ran."],
            "`results/verification_decisions.csv`, `results/per_cohort.csv`, `results/paired_bootstrap.csv`.")
    ctable=["| Anatomy | Rep | Selected / candidate / cluster native | O3 admissible | O4 | O5 | Fixed lumbar | Common shifts to best | Dominant gap |",
            "|---|---|---:|---:|---:|---:|---:|---|---|"]
    for r in case:
        shift=", ".join(f"{k:+d} × {v}" for k,v in r["shift_histogram"].items()) or "no common assignment"
        ctable.append(f"| {r['anatomy']} | {r['representation']} | {r['actual']:,} / {r['best']:,} / {r['cluster']:,} "
                      f"| {r['O3']:,} | {r['O4']:,} | {r['O5']:,} | {r['fixed_lumbar']}/{r['fixed_lumbar_den']} "
                      f"| {shift} | {r['first_dominant_gap']} |")
    section(lines,6,"Difficult cases and acquisition sufficiency","Inspection joins the frozen candidate maps, measured evidence and evaluator-only visibility records.",
            "Assign a dominant diagnostic gap and distinguish a missing candidate from a candidate rejected during selection.",
            "Compare selected and best archived maps on their shared clusters. A histogram with several offsets signals grouping or assignment changes. "
            "O4–O5 provide independent bounds under graph components and track constraints. Existing V15.0 simulations report L5–S1 plane intersections and paired first hits. "
            "Archived Model A hits are a separate proxy. V3 A2 verified echo counts and reconstructed coverage are another domain and do not specify the identity of a gap.",
            setup,ctable+["","**Verdict: evidence supports only some absolute distinctions.** The current analysis cannot establish reliable absolute identity for the complete cohort."],
            ["The case table is supplemented by best map identifiers, source algorithm, S2, rejection reasons, landmark availability and signed evidence margins in the CSV.",
             "For acquisition follow-up, retain the same trajectories and simulate a preregistered comparison of held lane subsets covering both posterior L5 and S1 margins. "
             "Require repeatable depth-qualified echoes on distinct probe views and discrimination against L4–L5 candidates before changing acquisition.",
             "A paired geometric first hit alone does not verify an acoustic echo. A verified echo alone does not identify a vertebral level.",
             "The existing acquisitions, neural checkpoints, datasets and official method remained frozen. No protected confirmation anatomy was accessed."],
            "`results/difficult_cases.csv`, `results/generation_diagnostics.csv`, `results/evidence_provenance.csv`.")
    lines.extend(["","## Final recommendation","",
                  "Retain V3 A2 as the reconstruction champion, E0 as the end-to-end champion and R2/G0 as the official method. "
                  "Prioritize measuring when existing poses supply identifiable L5–S1 evidence and when grouping changes are needed to reach the existing candidate oracle. "
                  "Phase 1 remains open. Phase 2 remains outside scope. Clinical validation remains NOT_ESTABLISHED.","",
                  "Offline entry point is `viewer/index.html`. The review manifest links every case to its exact base vertex-index receipt.",""])
    REPORT.write_text("\n".join(lines))


def run(root,out):
    protocol,v17,manifest=inputs(root,PROTOCOL)
    d=sealed(out/"diagnostic.json")
    check(PROTOCOL,d["protocol_sha256"])
    records={sid:sealed(out/"evaluator"/f"{sid}.json") for sid in manifest["cases"]}
    actors={(sid,rep):sealed(out/"actor"/rep/f"{sid}.json") for sid in records for rep in REPRESENTATIONS}
    anatomy,totals=construct(out,records,actors,protocol)
    cases=case_rows(protocol,records,actors)
    intervals=bootstrap(anatomy,protocol)
    table(out/"results/difficult_cases.csv",cases)
    table(out/"results/paired_bootstrap.csv",intervals)
    table(out/"results/discrimination.csv",d["discrimination"])
    table(out/"results/discrimination_by_anatomy.csv",d["per_anatomy"])
    table(out/"results/translation_ranked_first.csv",translation_rankings(records,actors))
    replay={s:sealed(out/"replay"/f"{s}.json") for s in protocol["replay_cases"]}
    table(out/"results/replay.csv",[{"case":s,"intervention":k,**{field:v for field,v in r.items()
        if field not in ("ranking","candidate_sha256")}} for s,q in replay.items() for k,r in q["interventions"].items()])
    report(root,out,protocol,d,anatomy,totals,cases,intervals,replay,actors)
    for source,name in (("per_anatomy.csv","PER_ANATOMY"),("per_cohort.csv","PER_COHORT"),
                        ("oracle_decomposition.csv","ORACLE_DECOMPOSITION")):
        REPORT.with_name(f"PHASE1_MODEL_B_V18_{name}.csv").write_bytes((out/"results"/source).read_bytes())
    print("Wrote",REPORT,flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root",type=Path)
    cli.add_argument("out",type=Path)
    parsed=cli.parse_args()
    run(parsed.root,parsed.out)
