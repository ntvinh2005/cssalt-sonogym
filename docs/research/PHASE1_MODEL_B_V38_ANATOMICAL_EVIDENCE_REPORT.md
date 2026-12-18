# Phase 1 Model B V38 · Anatomical evidence expansion

**V38 retained the safeguarded V34 output at 23,272 / 28,138 fixed lumbar joint bins (82.71%).** Expanded anatomy and registered image relationships each gained and lost zero fixed bins. Frozen shape evidence produced an unrestricted gain of 27 bins with no damage on one anatomy. A matched diagnostic found evidence of better partial-shape discrimination than some geometric controls, with no demonstrated gain over available E2 on their shared pairs.

| Branch | Decisive outcome | Decision |
|---|---|---|
| A · Expanded anatomy | 18,854 provisionally qualified IAP vertices and 64,548 lamina vertices. Zero distinct, repeatedly observed facet relationships survived 3D attribution. | **NO-GO** for acquisition or expanded-semantic learning on this evidence |
| B · Image-level ownership | Three unique verified 3D cluster relationships survived. All three were already consistent with the emitted map. | **NO-GO** for image-relationship learning on the current archive |
| C · Measured shape | 40 qualified matched endpoints supported scoring. Semantic surface AUROC 0.925 versus 0.895 for centroid/extent. The single unrestricted improvement was +27 bins. | **LIMITED GO** for an independent frozen-shape confirmation with a prespecified endpoint set |

The original archive is development-exposed. The selected held anatomy IDs are a provenance stratum within that archive. Phase 1 remains open. Clinical validation remains `NOT_ESTABLISHED`.

## 1. Reproduce the benchmark and delimit the interventions

**Criterion.** Reproduce all archived counts and both physical domains at 2 mm. Make decisions using measured joint identity and source-specific interventions.

### 1.1 Method

V5/V5.1 admitted reviewed lamina examples to Other. Experiment A instead tracks fine native types and requires an attributable signed relationship. V6/V6.1/V6.2, V9/V9.1 and V37 learned ownership, affinities or center offsets. V38 uses image-registered surface observations and pair-specific morphological evidence. V15.2/V15.4/V15.5 addressed transition recognition and paired margins. Their transition-label role differs from direct facet attribution. V31 used local image descriptors and V35 frame-level gap classes. Experiment B relates separately observed cortical regions in the original registered images. V16.2–V16.4, V19/V20, V27 and V32 provided relation, structural, and preservation controls. V29 used centroid, extent and spacing templates. Experiment C tests detailed posterior surfaces and a measured-ray contradiction penalty. V30 and V33/V34 established the fixed geometry and local repair constraints. Pre-V36 and V36 showed respectively the limitations of available landmarks and physical connectivity. V38 tests explicit evidence and a narrow local translation. [V37 report](PHASE1_MODEL_B_V37_HIERARCHICAL_INSTANCE_REPORT.md) · [V36 matched benchmark](V36_PILOT_SURFACE_CONNECTIVITY_REPORT.md) · [Shape-completion motivation](https://doi.org/10.1007/s11548-024-03126-x)

The owner-provided `MBB_POC_MEDICAL_TECHNICAL_REFERENCE_v1.0.md` informs the anatomical distinctions. The pinned Spine_Subregions V1 mapping assigns 3 to lamina, 6 to SAP and 7 to IAP. These codes are separate from processed lumbar owner codes 27–31.

### 1.2 Setup

| Item | Value |
|---|---|
| Starting revision | `5e987d8a444b67388d23314b13d1253cc781b434` |
| Executed archive | `archive-source.tar.gz`, original source `a6300a13e667033223bd6b3df3f95d5ab8be6f64`, SHA-256 `8b7fb406d7021490078e8734b92136017402940a9f18ff30dc2aedf5d52bca54` |
| Fixed inputs | Sealed `sonogym-v32/inventory`, V34 repair, V37 audit maps and the V17 fixed reference |
| Observed archive | `artifacts/stage1-model-a-v3-20261211/supervision/<case>` plus calibrated E0 raw and fused observations |
| Shape library | 30 posterior surfaces from six fitting-only sources excluded from all eight comparison anatomies |
| Unused source anatomies | V34 prepared CT crops for s0477 and s0859. No V38 qualified observed relationship came from those crops. |

The development benchmark is Track D. Track H fitting, validation and held assignments remain documented in the split receipt. Track H training was ineligible. The executables use the existing sonogym runtime. Section 4 gives the launch commands and accounting.

### 1.3 Results

| Configuration | Fixed lumbar joint bins |
|---|---:|
| Archived E0 | 19,679 |
| V30 E0 + S1 | 23,220 |
| V34 incumbent | 23,272 |
| V37 O1 · measured ordering and Sacrum | 25,317 |
| V37 O1 · exact relative offsets | 25,401 |
| V37 O2 · exact relative offsets | 25,515 |
| Perfect level with incumbent part and side | 25,877 |

**Verdict. Reproduction passed.** Total lumbar and full-domain denominators are 28,138 and 82,788 across 44 anatomies. The V37 O1 improvement of 2,045 bins remains an evaluator upper bound on the grouping mechanism. The net gains required to reach the specified 85% and 90% milestones are 646 and 2,053.

### 1.4 Reading it

- The incumbent's mean accuracy across the lowest 11 anatomies is **47.47%**, its 25th percentile is **79.97%**, and its worst is **0%**. It has 25 anatomies above 90% and 2 below 20%.
- No previously unused anatomy contributed to the interventions.

### 1.5 Files

[Baseline and anatomy counts](PHASE1_MODEL_B_V38_BASELINE.csv) · [Stage 1 seal and donor lineage](PHASE1_MODEL_B_V38_STAGE1.json)

## 2. A and B · Can observed relationships reach existing 3D clusters?

**Criterion.** Advance on independently attributable evidence, approximately 300 net recoverable bins across at least three anatomies, or a credible independent signal for a specific additional view.

### 2.1 Method

A compares the same calibrated frame and pixel against the archived first-physical-hit ray, R2 echo witness and observed E0 measurement. Depth and proximity gates are three pixel rows and 1.51 mm. A 1.5 mm native boundary check and fused-witness conflict check are applied separately. The anatomical labels are provisional engineering annotations. Facet faces are screened within 0.8–6 mm for same-side, opposing orientations and coherent cranial-to-caudal direction. The A-O1 to A-O4 ladder checks visible fine semantics, confirmed relative type, verified measured correspondence and immediate same-vertebra information. Reference ownership qualifies visible endpoints inside the evaluator.

B proposes regions from the original cortical pixels before opening reference subtype and owner. The window extends by up to two frames from the same lane within a 5 mm pose difference. A complementary observation requires locations within 18 mm and planes separated by at least 60 degrees. The original binding uses the reconstructed measurement. Verified binding additionally requires unambiguous reference-compatible clusters, at least two contributing measured vertices, and at least two supporting frames for a signed constraint. Signed components are solved with the fixed Sacrum residual limit of 3.0, margin 0.5 and strongly supported retained boundary edges.

### 2.2 Setup

A and B use all 44 archived anatomies and the exact incumbent point and part/side representations. The actor proposal bundle is sealed before reference grading, and the evaluator writes its separate receipt. This is a perfect-relationship diagnostic. B-I/B-S/B-M models and matched B-G/B-P training were gated on a demonstrated relationship and therefore remain outside the executed sample.

### 2.3 Results

| Qualification stage | Lamina | IAP |
|---|---:|---:|
| First-visible rays | 568,727 | 197,010 |
| Reference echo and first-hit agreement | 509,001 | 166,770 |
| Actual measured echo rows | 481,528 | 154,664 |
| Provisionally qualified fused vertices | 64,548 | 18,854 |
| Anatomies with at least one qualified vertex | 44 | 44 |

| Evidence and attribution | Full archive result |
|---|---:|
| A · recorded facet candidates / reference-consistent direction | 1,229 / 423 |
| A · candidates with any measured facing support | 6 |
| A · candidates with repeated support and two distinct verified clusters | 0 |
| B · proposed / qualified cortical regions | 315,881 / 103,307 |
| B · single-image / nearby-window observation records | 32,827 / 62,092 |
| B · complementary observation records | 0 |
| B · original combined binding, raw directed constraints / deduplicated signed constraints | 5,519 / 3,103 |
| B · verified combined binding, directed constraints / deduplicated signed constraints | 6 / 3 across s0010, s1391 and s1404 |
| A-O1 through A-O4 · fixed joint gain / damage | 0 / 0 for each |
| B combined, original or verified · fixed joint gain / damage | 0 / 0 for both |

**Verdict. A and B fail the archive advancement gate.** The one repeatedly observed facing candidate on s0915 binds both surfaces to cluster 27 and cannot establish a relative constraint. The three unique B-verified constraints were already satisfied by V34. The original temporal binding changed 65 labels and gained one correct level bin, with zero incremental joint bins. Records include repeat views and alternative bindings. They are not counts of independent anatomical relations.

### 2.4 Reading it

- A demonstrates provisional single-surface visibility. No eligible facet articulation corrects a measured grouping error. The native boundary screen recorded zero rejections in the released lamina/IAP counters. These candidates require independent anatomical boundary review before use as fine-class supervision.
- B demonstrates a source-image and 3D attribution bottleneck. The archive does not estimate whether a trained full-image model can improve pairwise discrimination over V31 features. The limited verified pairs and absence of downstream headroom fail the prerequisite for that training.
- No A/B acquisition ran. No existing result identified a specific missing extra view with credible demonstrated downstream utility.

### 2.5 Files

[Per-anatomy visibility](PHASE1_MODEL_B_V38_VISIBILITY.csv) · ZIP `stage1/facets.csv`, `stage1/images.csv` and the per-case provenance files.

## 3. C · Does measured morphology improve matched discrimination?

**Criterion.** Establish matched discrimination beyond geometry and E2. Demonstrate measurable downstream gains on enough anatomies to justify more than a frozen diagnostic.

### 3.1 Method

The fitting-only library contains individually sampled posterior surfaces with native subtype and registered normals. The one-vertebra and adjacent hypotheses use the same measured endpoint clouds, fixed scale, shared translation degrees of freedom, and yaw grid −8/0/+8 degrees. The adjacent hypothesis adds the same template shifted by frozen lumbar spacing. The four comparators measure centroid/extent, dense shape, shape constrained by subtype, and the latter with a 4 mm-scaled proximal contradiction penalty. A proximal prediction is eligible only on a checked ray with an observed deeper echo. The fit target is measured geometry. The hypothetical surfaces remain separate.

The initial actor-selected panel preferentially treated missing E2 probabilities as 0.5 and produced 144 pairs, all with missing E2 coverage and unqualified for reference discrimination. Its unrestricted downstream proposal is retained in the record. The continuation uses the existing V36 E0 matched-pair manifest for the same eight anatomies. V36 matched geometry and observational coverage in the existing protocol. The fitter receives the distinct endpoint IDs, freezes its scores, and opens reference relation targets afterward. This is an evaluator-defined benchmark and is not an estimate of prospective pair selection. Bootstrap intervals resample anatomy means over the 20 matched sets.

### 3.2 Setup

Six library donors and all eight comparison IDs are pinned in the protocol. The frozen-code matched source is `7cadabc8ec19ee0e859d586730091b2b80fc795e`, SHA-256 `7267813bea0f42b5625ef961e62e0b526db2e0ce4f38eea6d08b1b2ab5febb3a`. The V36 E0 matched sample has 20 same-vertebra and 20 adjacent-vertebra pairs. All 40 support both visibility-aware hypothesis scores. E2 is available on 12 pairs, comprising 9 same and 3 adjacent. Only one matched set has E2 on both members, which is insufficient for an anatomy-level paired interval against E2.

### 3.3 Results

| Score | AUROC on 40 matched pairs | Average precision | AUROC on 12 E2-supported pairs |
|---|---:|---:|---:|
| Centroid/extent | 0.895 | 0.880 | 0.852 |
| Dense shape | 0.775 | 0.776 | 0.630 |
| Shape constrained by subtype | **0.925** | **0.929** | **0.926** |
| Shape with visibility checks | 0.915 | 0.922 | 0.852 |
| Distance | 0.500 | 0.560 | 0.444 |
| Longitudinal distance | 0.528 | 0.547 | 0.593 |
| V36 surface connectivity | 0.556 | 0.584 | 0.611 |
| E2 | — | — | **0.926** |

**Verdict. Limited evidence for frozen semantic shape, with the downstream gate unmet.** The detailed subtype arm improves pooled AUROC over the centroid/extent score on matched archive cases and ties E2 where the two can be compared. The ray penalty reduced pooled AUROC relative to the subtype arm. Its anatomy-macro matched concordance delta relative to centroid/extent is +0.083, with a 95% anatomy-bootstrap interval of 0.000–0.208. Against the subtype arm the same matched-set statistic is +0.021 with interval 0.000–0.063. The difference in statistics presents no reliable incremental ray benefit. The fixed downstream result belongs to the initial sealed actor-selected proposal, not the evaluator-defined matched comparison.

### 3.4 Reading it

- The best follow-up is one frozen subtype-shape comparison against E2 and centroid/extent on prespecified, independently attributable E2-covered and uncovered pairs. Apply its signed claims to the existing local decoder before considering any new shape model.
- The matched result concerns partial posterior surfaces. It does not quantify benefit for other anatomies, acquisition conditions or clinical observations.

### 3.5 Files

[Matched shape metrics](PHASE1_MODEL_B_V38_MATCHED_SHAPE.csv) · ZIP `matched/actor.json`, `matched/pairs.csv` and `matched/paired.csv`.

## 4. Fixed downstream output, verification and release

**Criterion.** Require positive fixed joint benefit on adequate anatomy support, intact boundary and anchor constraints, and all incumbent comparator preservation gates.

### 4.1 Method

The local decoder translates only supported components and leaves unresolved components at their incumbent levels. The fixed benchmark is graded on identical measured support. Comparator losses and support changes remain separate. Official R2/G0 must satisfy its own shared-label preservation criterion.

### 4.2 Setup

| Slurm job | Allocation and executed work |
|---|---|
| 55802623 | Cancelled before allocation after a failed write on the full Blue filesystem |
| 55802647 | 4 CPU cores for 2 min 56 s · complete archive |
| 55925368 | 4 CPU cores for 33 s · frozen matched shape comparison |
| 55925895 | 4 CPU cores for 28 s · first reviewer build exposed a missing optional V34 side overlay |
| 55926034 | 4 CPU cores for 25 s · 489 regression tests passed and Chromium verified all release controls |
| GPU acquisition or learning | 0 seconds · no new checkpoint |

The maintenance-delayed run completed at 20:51 local time on December 17. The pre-maintenance checkout was ephemeral. Its exact six V38 files were recovered from the verified archived source and committed to the V37 base. Original job provenance continues to refer to the archived full source and digest. The release branch additionally includes the matched diagnostic and visual review.

```bash
run=/orange/lampotan/shared/vinhnguyen1/sonogym-v38
root=/blue/lampotan/share/vinhnguyen1/cssalt-sonogym/artifacts
runtime=/blue/lampotan/share/vinhnguyen1/cssalt-sonogym-runtime
work=/orange/lampotan/shared/vinhnguyen1
cd /blue/lampotan/share/vinhnguyen1/cssalt-sonogym
sbatch --parsable --job-name=sonogym-v38-archive --output="$run/logs/archive-%j.out" \
  hpg/jobs/stage1_landmark_v38_archive.sbatch "$runtime" "$run/archive-source.tar.gz" "$root" "$work" "$run/stage1"
sbatch --parsable --job-name=sonogym-v38-matched --output="$run/logs/matched-%j.out" \
  hpg/jobs/stage1_landmark_v38_matched.sbatch "$runtime" "$run/matched-source.tar.gz" "$root" "$work" "$run/matched"
```

These are the resolved job invocations. Both jobs are complete. The archived source and outputs remain on Orange; job computation ran on Slurm-local scratch. [UF HiPerGator computation policy](https://docs.rc.ufl.edu/quickstart/computation/)

### 4.3 Results

| Output | Lumbar joint | Full joint | Gain / damage vs V34 | Improved | Lowest 11 mean | 25th percentile |
|---|---:|---:|---:|---:|---:|---:|
| Exact and safeguarded V34 | 23,272 / 28,138 | 75,975 / 82,788 | 0 / 0 | 0 | 47.47% | 79.97% |
| A and B unrestricted interventions | 23,272 / 28,138 | 75,975 / 82,788 | 0 / 0 | 0 | 47.47% | 79.97% |
| C unrestricted shape | 23,299 / 28,138 | 76,002 / 82,788 | 27 / 0 | 1 | 47.56% | 82.13% |

| C unrestricted comparator | Shared lumbar recall | Shared full recall | Lumbar gain / damage |
|---|---:|---:|---:|
| V34 | 23,272/23,272 | 75,975/75,975 | 27 / 0 |
| V30 E0 + S1 | 23,220/23,220 | 75,923/75,923 | 79 / 0 |
| Archived E0 | 19,679/19,679 | 72,382/72,382 | 3,620 / 0 |
| R2/G0 | 18,552/19,112 | 71,168/72,288 | 4,747 / 560 |

**Verdict. No pipeline promotion.** C moved s0762 from 602/760 to 629/760 with unchanged part, side and measured coordinates. All 27 fixed gains came from this case. The gain leaves 2,018 of the 2,045 original V37 O1 headroom bins in the unrestricted comparison. The safeguard retains all 2,045 original headroom bins. C retains 97.07% of previously correct shared R2/G0 lumbar bins and 98.45% full bins, below the 99% simultaneous gate. No new catastrophic outcomes appeared. The count above 90% remains 25/44 and worst remains zero for all outputs. There was no trial of combined evidence because independent contributions were not established.

### 4.4 Reading it

- Preserve all existing official and research roles. Joint-label accuracy on the unchanged benchmark governs promotion.
- The compact review includes s0010, s0915 and s0762. Chromium checked the measured B-mode, fitted hypotheses, separate evaluator layer and unrestricted s0762 map. Source B-mode, evaluator annotations, fitted-shape predictions and the unrestricted numbering on the measured s0762 map are shown separately.
- The package contains the frozen outputs, raw result tables, split and source hashes. Native CT tri-planar review and anatomy-separated temporal learning were not executed.

### 4.5 Files

[Downstream summary and preservation](PHASE1_MODEL_B_V38_DOWNSTREAM.csv) · [Per-anatomy, per-arm scoring](PHASE1_MODEL_B_V38_FIXED.csv). Open **viewer/index.html#s0762** in `MODEL_B_V38_ANATOMICAL_EVIDENCE_REVIEW.zip`.
