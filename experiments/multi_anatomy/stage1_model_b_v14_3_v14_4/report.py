"""Summarize absolute verification and the matched archive replay."""

import argparse
from pathlib import Path

import numpy as np

from experiments.multi_anatomy.stage1_model_b_v13_8.report import rate,table
from workflows.multi_anatomy.stage1_landmark_v6_data import sealed
from workflows.multi_anatomy.stage1_landmark_v81_data import receipt
from workflows.multi_anatomy.stage1_landmark_v92_evaluate import npz
from workflows.multi_anatomy.stage1_landmark_v143 import ARMS,summarize
from workflows.multi_anatomy.stage1_landmark_v144 import PILOT,VOXEL


def numbered(row):
    m=row["metrics"]
    t=m["domains"]["target_semantic"]
    e=m["engineering"]["rates"]
    s=m["structures"]
    fields=[rate(e[k]["numerator"],e[k]["denominator"]) for k in ("l5_start_accuracy","global_shift_rate")]
    delta=row["transitions"]["A1"]
    low,high=row["paired"]["micro_95_interval"]
    return [rate(t["correct"],t["qualified"]),rate(t["correct"],t["assigned"]),*fields,
            f'{s["numbered_50"]}/{s["qualified"]} · {s["numbered_75"]}/{s["qualified"]}',
            row["accepted"],delta["gained"],delta["damaged"],row["transitions"]["R2"]["damaged"],
            len(row["new_catastrophes"]),f"{100*low:+.2f} to {100*high:+.2f}"]


def correct(row):
    return row["score"]["domains"]["target_semantic"]["correct"]


def verify_report(out,docs):
    lock=sealed(out/"development.json")
    cohorts={"D28":lock["cases"],**{r:sealed(out/r/"evaluation.json")["cases"] for r in ("calibration","retrospective")}}
    result={r:summarize(c) for r,c in cohorts.items()}
    overview=[]
    all_rows=[]
    for r,c in cohorts.items():
        stats=result[r]
        overview += [f"**{r}**","",table(("Arm","Correct / target","Correct / assigned","L5 starts","Shifts","Strict · 75%",
            "Replaced","A1 gained","A1 damaged","R2/G0 damaged","New catastrophic","Paired 95% pp"),
            [[a,*numbered(stats[a])] for a in ARMS]),"",
            f'All arms have a raw Candidate-Pool Oracle of {stats["C0"]["raw_oracle"]:,} and a propagated Oracle of '
            f'{stats["C0"]["propagated_oracle"]:,}.',""]
        for sid,x in sorted(c.items()):
            all_rows.append([r,sid,x["C0"]["score"]["domains"]["target_semantic"]["qualified"],
                             *[correct(x[a]) for a in ARMS]])
    diagnosis=sealed(out/"diagnosis.json")
    information=[[s,r["shift"],r["groups"],f'{r["relative_agreement"]:.1%}',f'{r["dominant_fraction"]:.1%}',
                  f'{r["shared_support"]:.1%}',f'{r["omitted_fraction"]:.2%}',
                  ", ".join(f'{a["first_gain"]:+.3f}' for a in r["anchors"]) or "—",
                  ", ".join(f'{a["multi_gain"]:+.3f}' for a in r["anchors"]) or "—"] for s,r in diagnosis.items()]
    text=f"""# Phase 1 Model B V14.3

Common-support comparisons isolate absolute identity from unmatched observations. The experiment reuses the exact A1 inventory, relative tracks, Sacrum anchors, S2 scores and cautiously completed maps.

## Result

**Retain {lock['selected']} as the J-Long research candidate and {lock['official']} as the official method.** C1 and C2 both preserve the 30,353 correct D28 A1 labels. Neither recovers s1391.

## 1. Absolute verification on shared measured clusters

**Criterion.** Advance only with improved micro and macro accuracy, preserved numbered structure recovery, no added catastrophic failures, all engineering thresholds and at most 1% loss of A1-correct points. Apply a separate 1% preservation guard and the existing advancement criteria against R2/G0.

### 1.1 Method

Compare two whole archived hypotheses on clusters present in both. Require at least two groups, 75% same-group pair Jaccard, 80% weighted dominant shift, 60% shared reliability relative to the larger hypothesis, and at most 25% omitted baseline reliability. Each informative group needs 0.30 measured reliability. Reuse the existing 4-point and 0.12 cluster reliability floors. C1 scores the identical first shared group using the archived anchor residual function. C2 averages Huber losses across reliability-weighted shared groups. The fitted start-profile implementation already collects every qualified observed level in each fitting anatomy, so the robust level-specific statistics are directly applicable. Sparse profiles use the archived L5 gap and spacing with a 12% per-gap spacing variability floor. Family offsets remain those of the original relative-track implementation. Shared Sacrum uncertainty is retained in each normalized term and never reduced by group count.

The proposed replacement must pass the original anchor gate on its archived anchor. An advantage must hold on all comparable, independently supported anchors where at least one candidate is admissible on their shared caudal group. Return the exact A1 map when evidence is insufficient or conflicting. Accepted predictions use an existing cautiously completed whole map with its original anchor provenance.

### 1.2 Setup

| Item | Value |
| --- | --- |
| Base | `6760a958c2f5a7c8964409b858e5054e12368c05` |
| Fold scope | 28 out-of-fold development, four historical calibration, twelve retrospective |
| Margin trials | 0.2, 0.4 and 0.6 on the original grouped inner validation folds. Maximize positive gain with preservation, with higher thresholds preferred on ties. |
| Selected margins | C1 and C2 use 0.6 on all four held folds and on historical evaluation |
| Engineering | Overall ≥80%, assigned-only ≥90%, eligible L5 ≥80%, systematic shifts ≤10% |
| Uncertainty | 10,000 anatomy-bootstrap draws, seed 143 |
| Execution | Four CPUs on `anest-dept`, job `54697857` |
| Reproduction | [Exact commands](../../experiments/multi_anatomy/stage1_model_b_v14_3_v14_4/REPRODUCE.md) |

### 1.3 Results

**Neither absolute verification arm changes a held-out map.**

{chr(10).join(overview)}
{table(("Anatomy","Dominant level shift","Shared groups","Group agreement","Dominant weight","Shared support",
        "Omitted baseline support","First-group gain","Multi-group gain"),information)}

### 1.4 Reading it

- On s1391, the 884-correct candidate has four informative shared groups. The first group favors the alternative by 0.574 normalized residual units, below the frozen 0.6 threshold. The mean robust advantage across the four groups is about 0.008. The three more cranial groups individually favor the original labels. The proposed replacement also omits 25.09% of baseline reliability. Multi-group evidence does not resolve this shift.
- On s1123 and s1372 the best available completed maps have materially different grouping. The comparison cannot isolate their absolute identities on an adequately concordant set of groups.
- On s1233 the common clusters already have the same absolute identity. The better whole map changes coverage and other local associations, which a systematic-shift verification cannot settle.
- The absolute residuals share the same anchor and backbone spacing model. Multiple groups can reveal local inconsistency, while their spatial redundancy limits independent absolute information.

### 1.5 Files

`diagnosis.json` records matching support, omitted IDs and the anchor-specific residuals. `development.json` freezes the choice before historical scoring. The review contains four exact measured C0, C1 and C2 map sets.

## Per-anatomy correct counts

{table(("Cohort","Anatomy","Qualified points",*ARMS),all_rows)}

R2/H0 remains the scientific reference. All cohorts retain development exposure. Phase 1 remains open, Phase 2 is outside scope, and clinical validation is `NOT_ESTABLISHED`.
"""
    (docs/"PHASE1_MODEL_B_V14_3_REPORT.md").write_text(text)
    receipt(out/"verification_results.json",result)


def replay_report(out,docs):
    inv=sealed(out/"replay_inventory.json")
    rows={}
    for role,subjects in PILOT.items():
        for sid in subjects:
            p=out/"replay"/sid/"evaluation.json"
            if p.exists():
                rows[sid]=sealed(p)
    chosen=[s for s,r in rows.items() if r["matched_attempts"]]
    which=[]
    current=sum(r["arms"]["D0"]["initial"]["correct"] for r in rows.values())
    damage=sum(r["arms"]["D2"]["original_damaged"] for r in rows.values())
    fixed_delta=0
    initial_delta=0
    stat=[]
    for sid,r in rows.items():
        d=r["arms"]
        old=lambda a:d[a]["initial"]["correct"]
        fixed_delta+=old("D2")-old("D1")
        initial_delta+=old("D2")-old("D0")
        if r["matched_attempts"] and old("D2")>old("D1") and d["D2"]["new"]["qualified"]>0:
            which.append(sid)
        for a,m in d.items():
            staves=[rate(m[k]["correct"],m[k]["qualified"]) for k in ("initial","new","all")]
            budget=r["matched_attempts"] if a in ("D1","D2") else "all" if a=="D3" else 0
            stat.append([sid,r["role"],r["trigger"] or "—",a,budget,m["valid_supplement_frames"],*staves,
                    m["qualified_voxels"],m["original_preserved"],m["original_damaged"],
                    f'{m["valid_anchor"]} · {m["anchor_profiles"]}',m["correct_L5"] if m["L5_observed"] else "—",
                    f'{m["seconds"]:.2f}'])
    go=initial_delta>0 and fixed_delta>0 and len(which)>=2 and damage<=.01*current
    release={"passed":go,"D2_minus_D1_initial":fixed_delta,"D2_minus_D0_initial":initial_delta,
             "initial_correct_damage":damage,"initial_baseline_correct":current,"benefiting_anatomies":which,
             "matched_triggered_anatomies":chosen,"analyses":rows}
    sample=out/"replay/s0703"
    d0,d2=[npz(sample/"actor"/f"{method}.npz") for method in ("D0","D2")]
    truth=npz(sample/"evaluator/D0.npz")
    np.testing.assert_array_equal(d0["raw_index"],truth["stable_raw_indices"])
    was=truth["qualified"]&(truth["raw_reference"]==d0["level"][d0["raw_to_fused"]])
    matched=np.searchsorted(d2["raw_index"],d0["raw_index"][was])
    np.testing.assert_array_equal(d2["raw_index"][matched],d0["raw_index"][was])
    diff=d2["level"][d2["raw_to_fused"][matched]]-truth["raw_reference"][was]
    values,counts=np.unique(diff,return_counts=True)
    release["s0703_targeted_shift_counts"]=dict(zip(values.tolist(),counts.tolist(),strict=True))
    receipt(out/"replay_decision.json",release)
    fields=next(iter(inv.values()))["files"]
    inventory=[[k,sum(r["files"][k] for r in inv.values()),len(inv)] for k in fields]
    accounted=[[s,r["role"],r["initial_valid_frames"],r["matched_attempts"],r["trigger"] or "—"]
               for s,r in rows.items()]
    numbers=table(("Anatomy","Cohort","Trigger","Arm","Extra attempts","Valid extra frames","Initial correct",
                   "New correct","Expanded correct","Qualified voxels","Correct initial preserved","Correct initial damaged",
                   "Anchor valid · profiles","Correct eligible L5","CPU s"),stat)
    aggregate=[]
    for a in ("D0","D1","D2","D3"):
        results=[r["arms"][a] for r in rows.values()]
        counts=lambda field:rate(*(sum(r[field][k] for r in results) for k in ("correct","qualified")))
        aggregate.append([a,counts("initial"),counts("new"),sum(r["valid_supplement_frames"] for r in results),
                          sum(r["original_preserved"] for r in results),sum(r["original_damaged"] for r in results)])
    text=f"""# Phase 1 Model B V14.4

Offline, one-round rescan replay compares targeted stations with raster continuation on the same archived acquisition. The pilot uses the frozen V14.3-selected numbering policy, Model A frame-level returns, the J-Long checkpoint and the existing G0 decoder.

## Result

**Offline gate {'passes' if go else 'fails'}.** Compared with raster continuation, targeted replay changes correct initial qualified raw returns by {fixed_delta:+,}. It changes them by {initial_delta:+,} versus the initial scan and damages {damage:,}/{current:,} initially correct returns. {len(which)} anatomies have both newly revealed qualified support and more correct initial returns than raster continuation.

## 1. Archived acquisition and measured replay

**Criterion.** Verify synchronized B-mode, pose/calibration records, station success and failure receipts, frozen frame-level Model A returns and raw-to-fused correspondence. Compare D1 and D2 at equal attempted station cost and require D2 to improve initial evidence quality against D0 and D1, show useful targeted benefits in at least two anatomies, and damage at most 1% of initially correct returns.

### 1.1 Method

Withhold lanes whose ID is 1 modulo 3. Fuse only Model A returns belonging to valid initial stations at the original {VOXEL} mm resolution. Rerun frozen recognition, clustering and numbering from those measurements. Initial observations alone determine Sacrum, absolute shift and relative association triggers. Convert a disputed region to planned station coordinates via an affine fit on observed synchronized contacts. Rank unrevealed stations by proximity and pose diversity. Request at most 32 stations once. D1 reveals the same number in raster order, including failed attempts. If no request triggers, both arms retain the initial map at zero cost. D3 uses all archived observations after the requests are sealed.

The archive broker holds withheld returns and station success flags. The targeting function receives only planned nominal station coordinates, observed initial contacts and initial derived anatomy. Supplementary returns first become available after the selected station IDs are recorded. The live setup in the archived acquisition used inherited simulator contact and transit assistance.

Full replay verifies original Model A fusion XYZ. A stable raw return ID maps to its original qualified full-raster voxel label and to its representative in each newly fused result. Initial-domain comparisons use the identical raw return IDs across arms. The added and expanded domains have their own denominators and are reported separately. This is a repeated-observation metric with voxel-projected qualification. Fused vertex indices can differ across acquisitions. Correct L5 requires a first group labeled L5 whose projected qualified support is predominantly L5.

### 1.2 Setup

Five prespecified exposed anatomies include three D28 development sessions and two retrospective diagnostic sessions. Their image and pose checksums and frozen Model A raw cache hashes are verified. Model A output from each valid frame is replayed once from the original archive. J-Long and G0 rerun independently on each reconstructed map. Replay job `54699603` uses three CPUs on `anest-dept`. Inventory job `54698683` sealed all 44 rows and stopped while printing a counter. Replay resumed from that sealed inventory. [Reproduce the run](../../experiments/multi_anatomy/stage1_model_b_v14_3_v14_4/REPRODUCE.md).

{table(("Archive component","Available","Exposed sessions"),inventory)}

{table(("Anatomy","Cohort","Valid initial frames","Matched attempts","Trigger"),accounted)}

### 1.3 Results

{table(("Arm", "Correct initial raw returns", "Correct new raw returns", "Valid extra frames",
        "Previously correct preserved", "Previously correct damaged"),aggregate)}

{numbers}

### 1.4 Reading it

- The four triggered cases received 128 attempts per arm. Targeted returns provided only 222 new qualified raw observations, versus 2,267 for ordinary replay. Targeted accuracy on shared initially observed returns fell sharply.
- **s0703** triggered on competing Sacrum evidence despite 8,883/9,683 correct initial returns. Targeted acquisition recovered 29 frames and zero new qualified target returns, then reduced initial correctness to 91. Of the 8,883 formerly correct returns, 8,862 shifted by one level. Ordinary replay achieved 8,899 correct with the same 32 attempts.
- **s1123** achieved 947/4,413 initially and emitted no request. It had a valid anchor with three agreeing profiles. D3 raised comparable correct returns to 1,771. The trigger missed a low-quality result even though the full bank contained useful evidence.
- **s1391** triggered on absolute ambiguity. D2 preserved four correct initial returns compared with zero for D1 and added 44 qualified returns, all numbered incorrectly. This is the only targeted advantage over D1 on the original domain and leaves the initial failure unresolved.
- **s1233** gained five correct initial returns with D2 and lost 1,866 previously correct assignments. Ordinary replay gained 479 net. **s1372** stayed at five initial correct returns with both policies. The full archive reaches 623 on its fixed initial domain, showing that the tested small targeted batch failed to recover evidence available elsewhere in the archive.
- {'The live branch requires its verified guarded controller and matched cost.' if go else 'The live branch remains gated off. The evidence comes from archive replay.'}

### 1.5 Files

`replay_inventory.json` inventories public artifacts. `replay_decision.json` records the offline gate and the per-anatomy results. The actor and evaluator review pages show initial coverage, disputed target, planned requests, returned contacts, newly revealed measurements and the updated maps with original measured XYZ retained in the NPZ files.

Phase 1 remains open. All cohorts retain development exposure. Phase 2 is outside scope and clinical validation is `NOT_ESTABLISHED`.
"""
    (docs/"PHASE1_MODEL_B_V14_4_REPORT.md").write_text(text)
    print("Replay gate",go,"gain against D1",fixed_delta,"gain against D0",initial_delta,
          "damage",damage,"of",current,"benefiting",which,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    docs=Path(__file__).resolve().parents[3]/"docs/research"
    verify_report(a.out,docs)
    replay_report(a.out,docs)
