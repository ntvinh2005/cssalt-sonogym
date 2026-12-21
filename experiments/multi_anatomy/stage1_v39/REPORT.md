# V39 scientific decision

V39 combines frozen reconstruction, grouping, shape and detector diagnostics. All reported anatomy comparisons across the original 44 cases and all Cavalcanti replays are development results.

## Result

**The best measured anatomical change is a small development-set gain. No anatomical arm clears the required advancement gates.**

| Stage | Historical result | V39 result | Absolute change | Paired 95% CI | Preservation / decision |
|---|---:|---:|---:|---:|---|
| I0 to side-only I3 | 23,272 / 28,138 | 23,316 / 28,138 | +44, +0.156 pp | +0.011 to +0.340 pp | 0 lumbar damage vs V34; official-history gate fails |
| I0 to V34 with local E4 evidence | 23,272 / 28,138 | 23,276 / 28,138 | +4, +0.014 pp | +0.004 to +0.028 pp | 0 lumbar damage vs V34; negligible effect |
| I0 to local E4 evidence and I3 | 23,272 / 28,138 | 23,320 / 28,138 | +48, +0.171 pp | +0.028 to +0.358 pp | 0 lumbar damage vs V34; below milestones and official-history gate |
| C1 fragment grouping with longitudinal cues and incumbent fallback | 23,272 / 28,138 | 17,954 / 28,138 | −5,318, −18.90 pp | −30.54 to −8.60 pp | 5,576 previously correct bins lost; stop this decoder |
| C1 adding E2 and incumbent fallback | 23,272 / 28,138 | 17,623 / 28,138 | −5,649, −20.08 pp | −31.88 to −9.45 pp | 5,907 previously correct bins lost; stop this decoder |
| C2 held-view discrimination | V38 visible-shape AUC 1.00 | Articulated held-view AUC 0.625 | −0.375 AUC on the same 9 comparisons | Insufficient positive pairs | One same-vertebra pair; no downstream validation |
| D additional archived views | 0 / 3 qualified validation routes complete | 0 added gap ordinals in 4 matched case pairs | 0 new ordinals | Small archived panel | Failed archived-view gate for new acquisition |

## 1. Historical reproduction — are the frozen denominators and errors correct?

**Criterion.** Reproduce archived measurements with the exact masks, coordinates and 2 mm matching rule.

### 1.1 Method

Verify V34 input kits and archive digests. Independently recompute nearest fixed-domain matches and assert equality with the archived E0 match indices. Rescore per-field and joint correctness. Verify the same data in independent structural, side and integration evaluation paths.

### 1.2 Setup

| Input | Identifier |
|---|---|
| Historical V34 actor and reference | Original 44 development-exposed anatomies in V17/V34 archive, 28,138 lumbar bins and 82,788 full bins |
| Structural replay | Slurm 56183517, [reproduction commands](structure/README.md) |
| Laterality replay | Slurm 56183356, [reproduction commands](coordinator/REPORT.md) |
| Integrated replay | Slurm 56184277, [reproduction commands](reconstruction/REPORT.md) |

### 1.3 Results

V34 reproduces 23,272 / 28,138 lumbar and 75,975 / 82,788 full correctness. Anatomy macro is 81.44%, median 91.17%, lower quartile 79.97%, weakest-quartile mean 47.47% and worst zero. Twenty-five anatomies are above 90%, and two are below 20%.

| Disjoint lumbar error | V34 bins |
|---|---:|
| Correspondence missing | 528 |
| Level only | 2,605 |
| Side only | 647 |
| Part only | 113 |
| More than one wrong field | 973 |
| Total | 4,866 |

The five specified problematic anatomies account for 1,881 / 2,605 level-only errors and reach 898 / 3,251 joint correctness. The other 39 reach 22,374 / 24,887. The five IDs were used as diagnostic references, never for actor routing. The side-only panel of s1029 and s0461 reproduces 248 errors and zero level-only errors.

**Verdict.** Historical endpoint, error decomposition, and poor-case concentration reproduce exactly.

### 1.4 Reading it

- Level-only mistakes account for over half the baseline error.
- More measured detector returns are insufficient evidence of a better endpoint. D28 historical coverage 17,268 to 17,482 coincides with a joint drop from 12,607 to 10,226 with the earlier V16.4 pipeline.
- At s0058, swapping only E4's level labels onto the identical E0 geometry caused the full 445-bin loss. This is a measured stage intervention.

### 1.5 Files

| File | Contents |
|---|---|
| [Structural report](structure/README.md) | Fixed replays, provenance, candidate menus and uncertainty |
| [Reconstruction report](reconstruction/REPORT.md) | Geometry, semantic, instance and numbering propagation |
| [Defect ledger](DEFECTS.md) | Code findings and test scope |

## 2. Recoverability — where does observable evidence run out?

**Criterion.** Reach 25,325 with historical safeguards before classifier investment. Treat every oracle as evaluator-only.

### 2.1 Method

Exact replays of emitted and rejected candidate inventories, constrained selection and staged fragment, missing-slot, mixed ownership and side interventions. The separate shared-support point-unit relaxation uses reference field labels only in the evaluator. Test actor-only longitudinal grouping and an independently fitted two-body shape model on archived lanes.

### 2.2 Setup

| Input | Identifier |
|---|---|
| Intervention ladder | 56183517 |
| Grouping and view availability | 56183680 |
| Gated two-body held-view fitting | 56184268 |
| Existing acquisitions | [Model C archive and route analysis](acquisition/REPORT.md) |

### 2.3 Results

| Evaluator-only intervention | Unrestricted correct | E0+S1 constrained correct |
|---|---:|---:|
| Already emitted maps | 24,635 | 24,180 |
| Restricted shared fragments, unresolved allowed | 25,411 | 25,411 |
| Contiguous shift of an already numbered region | 24,470 | 24,470 |
| All archived eligible and rejected candidates | 26,095 | 25,356 |
| Independent measured point level with incumbent part and side | 25,875 | 25,875 |
| Measured point level and side jointly | 26,559 | 26,559 |

Archived-candidate limits are 25,142 against archived E0 and 25,401 against official R2/G0 separately. The original simultaneous preservation constraints are infeasible under this tested inventory. For same-support interventions, the anchor gate alone can rule out the retained S1 anchor at s0014 where the archived official anchor has lower evaluator error. The result identifies the required change in anchor evidence and support. It does not establish that every possible representation fails.

**Verdict.** Most useful headroom is structural, with Sacrum association and instance ownership still limiting deployable recovery. Neither grouping nor two-body fitting qualifies for scaling.

### 2.4 Reading it

- Some groups are owner-pure while absolute assignments fail. The observable actor's tested partition escapes fragmentation mechanically yet chose five occupied positions on every case and remained far below the incumbent.
- Independent held-ray predictions succeeded on nine of 37 lane-eligible endpoint comparisons, across five anatomies and just one positive pair. The two-body result does not supersede the historical geometry comparators.
- Pure numbering renames preserve the forward image prediction for identical physical geometry. Additional images must change the observable anchor association or distinguish different geometry to resolve such cases.
- Model C failed to link existing routes even where the evaluator could see qualified observations. None of four archived complementary sweeps added a new qualified ordinal. No simulator acquisition or real robot run was performed.

### 2.5 Files

| File | Contents |
|---|---|
| [Structural report](structure/README.md) | Full capacity table, optimization constraints and archived lane comparisons |
| [Acquisition report](acquisition/REPORT.md) | Observability, route failure decomposition and replay artifacts |

## 3. Integration — does measured local evidence change the endpoint?

**Criterion.** Isolated changes improve the same fixed-domain endpoint, retain support, and clear the historical safeguards before promotion.

### 3.1 Method

Use the same 44 V34 cases to compare I0, I3 geometric laterality, local admission of previously corroborated E4 points on V34, and the same local admission after I3. Retain original measured coordinates and maps. Evaluate 10,000 paired anatomy draws.

### 3.2 Setup

The 4-way run uses 56184277. The local admission arm uses already recorded A4-supported E4 additions, retained independently from the V34 incumbent. The strict original-detector-only I2 design and detector-changing I1/I4/I6 cell require different actor data. There is no valid fully crossed integrated promotion result. See [the executed command and per-case evidence](reconstruction/REPORT.md).

### 3.3 Results

The best replay reaches 23,320 / 28,138 (82.88%). Local E4 contributes four correct lumbar bins with or without the side repair, showing no gain interaction under this test. Full correctness is 76,021 / 82,788, with 48 recovered and two damaged bins. E0+S1 and archived E0 safeguards pass while official R2/G0 preservation and anchors fail. There are 4,818 remaining lumbar errors, including 526 without correspondence. Eight cases improve and two remain below 20%. The 85%, 90% and stretch milestones require 598, 2,005 and 2,680 more correct bins respectively.

**Verdict.** The gain justifies reporting an isolated geometric effect. It remains too small and insufficiently preserved for a new incumbent.

### 3.4 Reading it

- The largest actual benefit is 44 bins from geometric laterality. The stable reconstruction path contributes four additional correct bins.
- The positive paired interval describes the 44 development cases. No independent anatomy confirmation was run.
- Under the current evidence, deprioritize full-cloud rebuilds for minor additions, forced ordinal allocation, the tested fragment decoder and broad shape reranking with weak held-view support. Continue documenting abstentions and wrong-case damage.

### 3.5 Files

| File | Contents |
|---|---|
| [Reconstruction and integration report](reconstruction/REPORT.md) | Four-arm metrics, matching, preservation, representative figure path |
| [Laterality report](coordinator/REPORT.md) | Raw-lane input boundary, ablations and per-anatomy evidence |

## 4. Sim-to-real — can frozen alternate depths recover useful returns?

**Criterion.** Improve the exploratory V4 A real reference by 10 percentage points on perpendicular robot and handheld scans, with a comparable clean-simulation degradation of no more than one percentage point.

### 4.1 Method

For all seven checkpoints reproduce the same fixed preprocessing and 0.45 decoder, then compare valid raster top-1, maximum physical window mass, and three and five separated local peaks. Keep candidate recall separate from precision and F1 of emitted returns. Compare a within-image dynamic program for the same admitted columns using continuity, with and without local echo morphology. Source frames, valid raster and coordinates are shared with the original evaluator. The fixed physical spacing and allowed candidate depths are set before reranking. The original zero-shot files and checkpoint decision remain untouched.

### 4.2 Setup

| Run | Identifier |
|---|---|
| Seven frozen A1 checkpoint inference and rescoring | 56183326 then 56183327, original 16 held scans from eight subjects across protocols |
| V4 A A2 within-image alternatives | 56184352, eight disjoint simulator anatomy samples of 48 frames each, and original 16 held scans |
| Bootstrap | 10,000 paired draws over subject or anatomy |
| Source and receipts | [Model A audit, commands and output manifest](model_a/README.md) |

### 4.3 Results

| V4 A operating method | Robot perpendicular precision / recall / F1 at 1 mm | Handheld precision / recall / F1 at 1 mm |
|---|---:|---:|
| Frozen operational | 21.42 / 63.03 / 31.79% | 20.82 / 67.58 / 31.66% |
| All five candidates emitted | 6.79 / 78.25 / 12.48% | 6.37 / 78.52 / 11.76% |
| Continuity only | 23.14 / 56.09 / 32.55% | 22.04 / 60.17 / 32.04% |
| Continuity with morphology | 23.54 / 52.12 / 32.18% | 22.33 / 54.80 / 31.47% |

Continuity changes F1 by +0.76 pp [95% CI +0.36 to +1.15] on six robot subjects and +0.37 pp [−0.03 to +0.79] on six handheld subjects. The fixed pilot simulation sample changes by −0.25 pp on four historical anatomies and +0.001 pp on four additional V4 anatomies. The operating and candidate-window checks reproduced the archived surface score. The top-1 admission ceiling computed from 1 mm recall is 76.41% robot and 80.23% handheld under ideal deletion. That bound needs a new observable way to distinguish errors from useful points.

**Verdict.** A small robot surface effect comes with a recall penalty. The handheld interval crosses zero. Neither method reaches the sim-to-real target or warrants fitting from this evidence.

### 4.4 Reading it

- V4 A remains stronger than the matched V3 control in the archived real replay. The V4 C/D simulation distributions retain strong clean scores yet deteriorate markedly on real data.
- Alternative physical depths add some coverage, but many useful returns already exist at operational threshold. Unthresholded top-1 and window mass lower accuracy. Emitting multiple unfiltered peaks reduces precision much more than it improves recall.
- A1 verifies physical coordinates and quantifies padding effects. It does not establish how much padding alone causes the real gap.
- The raw human overlays, per-subject/scan comparisons and probability caches are in the ignored cluster output. They stay out of the public branch. The original benchmark stayed frozen throughout exploratory evaluation.

### 4.5 Files

| File | Contents |
|---|---|
| [Model A audit](model_a/README.md) | Frozen checkpoints, provenance, detector/depth measurements, deferrals |
| `artifacts/stage1-v39/model_a/a1_subjects.csv` and `a2_per_subject_private.csv` | Local per-subject tables |
| `artifacts/stage1-v39/model_a` | Local depth overlays, supervised renderer diagnostics and geometry logs |

## Research use

The fixed-domain reproduction, archived counterfactuals, simultaneous-preservation infeasibility and detector candidate/NONE diagnostic are appropriate for a reproducibility or failure-analysis report. Their inference scope is the studied cases and tested inventories. The geometric side gain and new real detector variants are exploratory. Independent anatomical confirmation, reliable absolute numbering on external scans, and clinical efficacy remain unproven.

## Independent-view handheld follow-up

The perpendicular-robot panel supplied a physically distinct in-plane view for only 107 of 5,363 sampled candidate points (2.00%). Zero of four tracking-qualified perpendicular sweeps pass the 20% coverage gate. Among six handheld subjects, four sweeps meet tracking and overlap gates. Two use the same single-image continuity fallback. The predeclared geometrical support checks allow ≥5 mm translation, ≥5° view-normal difference and ≤0.75 mm off-plane error, and preserve the original admitted-column envelope.

| Handheld comparison at 1 mm | Subjects | Operational F1 | Continuity F1 | Independent-view F1 | Change vs continuity [paired 95% CI] |
|---|---:|---:|---:|---:|---:|
| All sweeps with fallback | 6 | 31.66% | 32.04% | 31.86% | −0.183 pp [−0.295, −0.071] |
| Eligible tracking only | 4 | 29.87% | 29.94% | 29.67% | −0.274 pp [−0.376, −0.203] |

The calibrated round-trip and known out-of-plane rejection checks passed. The tested additional views reduced F1 relative to continuity in both cohorts. Coupled with the within-image recall loss and the lack of robot overlap, the result closes the gate on A3 consistency fitting and a new detector selection in V39. [Model A run and receipts](model_a/README.md)

## Execution ledger

Thirteen V39 Slurm jobs used 2,844 allocated CPU-seconds (0.790 CPU-hours) and 196 allocated GPU-seconds (0.054 L4-hours). Twelve exited successfully. Metadata inventory job 56183549 failed through a Python-version-specific hash API and was replaced by job 56183929. Scheduler time-interval reconciliation verifies a maximum of four concurrent CPUs and one GPU for the campaign. Allocation totals exclude short source checks and plotting commands outside Slurm. Software preflight used Python 3.10.22, NumPy 1.26.4 and SciPy 1.15.3 in the existing runtime. No training or acquisition jobs were submitted.

| Stage | Slurm jobs and dependencies |
|---|---|
| Frozen A1 | 56183326, then 56183327 after successful inference |
| Frozen A2 | 56184352 single-image, then 56185986 handheld held-view after review of the independently computed gate |
| C4 and B/D | 56183356 and 56183358 with one CPU each |
| Structural | 56183517 after those two end, then 56183680, then 56184268 after successful view preflight |
| Inventory, local overlay and integration | 56183549 inventory, 56183674 local overlay after the first inventory attempt and successful B replay, 56183929 inventory retry after the overlay, 56184277 integration after the retry |

[Slurm accounting export](coordinator/evidence/scheduler.psv)
