# V15.1 uncertainty-aware L5–S1 verification

This factorial study tests the omitted-support gate and spatial uncertainty independently against frozen A1 candidates on 44 exposed simulator anatomies. The reference geometry, measured arrays, cohort splits, fitted family offsets, S2 scores and completed maps come from V15.0 or the original sealed sources.

## Result

**The omitted-support gate blocks the measurable s1391 recovery. Worst-case verification retains that recovery at nominal centers with 2 and 5 mm uncertainty, but a biased center can still cause a catastrophic replacement.**

| Research question | Result | Decision |
|---|---|---|
| Does the support gate block a useful correction? | U1 selects the existing 884/885 map on s1391. At +15 mm cranial error, relaxed point verification also introduces catastrophic errors on s0358 and s1233. | The restraint has a measurable protective role. |
| Does uncertainty prevent landmark-induced shifts? | At +10 mm cranial error, 2 mm longitudinal uncertainty prevents the s0344 shift. At +15 mm error, 2 and 5 mm still admit it and 10 mm rejects it. | Protection depends on the location and size of the assumed region. |
| Is there useful recovery with preservation? | At the nominal center and radius 5 mm, U3 gains 884 D28 points with zero A1 damage. At 10 mm nominal uncertainty the recovery disappears. | There is a conditional range on the tested grid, supported by one already known case. |

## 1. Research questions, motivation and hypotheses

**Criterion.** The study tests the mechanisms before considering a detector. Meaningful recovery requires a positive gain, at least one recovered catastrophic map, no newly catastrophic maps and at most 1% damage to A1-correct points for the declared conditions. It must persist at nonzero uncertainty. The separate R2/G0 preservation requirement remains 1%.

### 1.1 Method

| Hypothesis | Empirical observation and mechanism | Intervention and isolation | Expected result and falsifier |
|---|---|---|---|
| H1 | The s1391 candidate gains 1.730 cost units but omits 25.093% baseline reliability. Measured quantity and correct anatomical identity can diverge. | U1 versus U0 at one center, or U3 versus U2 at fixed uncertainty, disables only the omitted-support gate. | The near-perfect candidate becomes selectable. A different gate or a higher scoring wrong candidate would falsify the proposed gating mechanism. |
| H2 | On s0344 a +10 mm cranial displacement changes gain from −2.427 to +0.511 and favors a catastrophic shift. | U2 versus U0 and U3 versus U1 change only the uncertainty test, with the same center, candidate inventory, weights and gate. | A competing identity that loses somewhere within the assumed region is rejected. Persistent harmful acceptance in that situation would falsify the test. |
| H3 | Score-based recovery and support-based protection conflict on the two diagnostic cases. | Compare the complete signed center grid and prespecified radii in both source-eligibility scenarios. | Recovery and preservation coincide at nonzero uncertainty in a declared range. A gain only at radius zero, or recurrent catastrophic errors within the range, would reject this result. |

### 1.2 Setup

| Item | Setting |
|---|---|
| Base | `f5009c10ff08bf80fa685906d0fbb9e4d0cbfe42` |
| Preregistered design | [protocol.json](../../experiments/multi_anatomy/stage1_model_b_v15_1/protocol.json) |
| Protocol SHA-256 | `eb4c633a95ce6230a346be6fafbb6dc58c436e8808dca1d45488c5317d01a103` |
| Frozen source | `artifacts/stage1-model-b-v15-0-20261209/oracle`, `observability`, `visual_review.json` and V14.2 candidate seals |
| Numbered cases | D28 in four archived folds, four calibration, twelve retrospective |
| Reproduction Slurm receipt | `54784709`, 4 CPUs, 38 s, exit `0:0` |
| Factorial Slurm receipt | `54784861`, 4 CPUs, 45 s, exit `0:0` |

Run from the repository checkout. Each stage completes before its dependent stage opens.

```bash
repo=/blue/lampotan/share/vinhnguyen1/cssalt-sonogym
out=$repo/artifacts/stage1-model-b-v15-1-20261209
runtime=${repo}-runtime
study=experiments/multi_anatomy/stage1_model_b_v15_1
mkdir -p "$out"
cp "$study/protocol.json" "$out/protocol.json"
sbatch --output="$out/reproduce-%j.log" "$study/audit.sbatch" "$runtime" "$repo/artifacts" "$out" reproduce
# After exact reproduction succeeds
sbatch --output="$out/factorial-%j.log" "$study/audit.sbatch" "$runtime" "$repo/artifacts" "$out" select evaluate
# After scoring succeeds
bash hpg/jobs/multi_anatomy_stage1_cpu.sbatch "$runtime" -m experiments.multi_anatomy.stage1_model_b_v15_1.report_data "$out"
bash hpg/jobs/multi_anatomy_stage1_cpu.sbatch "$runtime" -m unittest discover -s tests -p 'test_stage1_landmark*.py'
python3 -m experiments.multi_anatomy.stage1_model_b_v15_1.package "$out"
```

### 1.3 Results

**Verdict.** Reproduction passed on 44/44 cases. Archived V15.0 comparability, point scores, selections and scored evaluator outcomes match the rerun. U0 reproduces every original signed perturbation. Radius zero produces exactly the corresponding U0 or U1 decision. All ideal-information U0 maps equal A1.

| Cohort | Exact A1 correct | Completed candidate ceiling | Perfect cluster ceiling |
|---|---:|---:|---:|
| D28 | 30,353/34,023 | 31,937 | 33,509 |
| Calibration | 5,928/6,268 | 5,930 | 6,097 |
| Retrospective | 11,609/14,083 | 12,264 | 13,428 |

### 1.4 Reading it

- s1391's original spatial advantage matches +1.7303885 and omitted reliability matches 0.25092965.
- s0344 reproduces 3/1,462 correct at both +10 and +15 mm cranial displacement.
- The numerical ceilings use the unchanged completed candidates and cluster masks. Every selected candidate was checked against its exact cached completed map.

### 1.5 Files

`reproduction.json` links the six per-stage receipts. `selection_freeze.json` seals all selections before opening new evaluator outcomes. The protocol and all 337 passing regression tests accompany the package.

## 2. Controlled methodology and results

**Criterion.** Same frozen candidates and spatial compatibility across all four arms. Improvement and preservation are assessed within each cohort and each input condition.

### 2.1 Method

| Arm | Verification | Omitted-support constraint |
|---|---|---|
| A1 | Archived output | Archived output |
| U0 | V15.0 point estimate | 25% maximum |
| U1 | V15.0 point estimate | Disabled |
| U2 | Worst-case gain and cost over the declared region | 25% maximum |
| U3 | Worst-case gain and cost over the declared region | Disabled |

Only the omitted-support gate changes between columns. Retain a dominant nonzero shift, at least 75% relative agreement, 80% dominant shifted weight, 60% shared reliable support, two shared groups and two common L5 families. Reliability and each family's normalized weights stay fixed. Require minimum gain 0.5 and maximum cost 2.5. Rank accepted candidates by gain, then lower worst cost, then archived S2 score.

For the same measured groups, compare A1 and the alternative at the same position. Compute minimum gain and maximum alternative cost over the uncertainty region separately. The archived anatomical extent remains in the normalization. The hypothetical estimator uncertainty changes only the positions at which the existing cost is evaluated.

The normalized cost is a weighted sum of piecewise-linear terms on the three axes. The longitudinal and depth residuals change slope at measured coordinate minus fitted offset. The lateral residual uses unsigned lateral distance, so the measured lateral center and the fitted offsets to either side are breakpoints. Endpoints and all interior breakpoints give the exact axiswise extrema. Add those extrema over independent axes for the rectangular 3D result. Gain and cost need not attain their extrema at the same position. This certifies the stated cost over the chosen region, given the fixed proxy, weights and family geometry.

### 2.2 Setup

- Cross nominal and each original signed 2, 5, 10 and 15 mm displacement on three axes with all longitudinal radii 0, 2, 5, 10 and 15 mm. Four combined centers add `[+5,+2,−2]`, `[−5,+2,−2]`, `[+10,+5,−5]` and `[−10,+5,−5]` mm, in cranial, lateral and posterior order. At nominal and these four centers also test rectangular half-widths 2, 5, 10 and 15 mm on each axis.
- Run both the ideal-information scenario and the acquisition-compatible scenario. The latter supplies the proxy only to the six anatomies already marked visually plausible by V15.0. Retain exact A1 everywhere else. All 44 remain in both evaluation denominators.
- Use exact original measured vertices for preservation. A newly catastrophic map crosses from at least 20% accuracy to below 20% on the qualified target. Paired intervals resample anatomies with 10,000 draws and seed 1510, through the existing paired evaluator.

### 2.3 Results

In the table below, nominal robust arms use 5 mm longitudinal uncertainty. The rows apply identically to ideal-information and acquisition-compatible evaluation because the one nominal replacement belongs to the visually plausible subset.

| Cohort | Arms | Correct qualified points | Assigned-only accuracy | Coverage | Correct L5 | Systematic shifts | Strict / 75% structures | Replacements |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| D28 | A1, U0, U2 | 30,353/34,023 (89.21%) | 30,353/32,568 (93.20%) | 95.72% | 25/28 | 1/28 | 468/526 · 455/526 | 0 |
| D28 | U1, U3 | 31,237/34,023 (91.81%) | 31,237/32,568 (95.91%) | 95.72% | 26/28 | 0/28 | 479/526 · 466/526 | 1 |
| Calibration | All | 5,928/6,268 (94.58%) | 5,928/5,981 (99.11%) | 95.42% | 4/4 | 0/4 | 80/84 · 76/84 | 0 |
| Retrospective | All | 11,609/14,083 (82.43%) | 11,609/12,990 (89.37%) | 92.24% | 11/12 | 0/12 | 189/239 · 182/239 | 0 |

- Relative to A1, nominal U1 and U3 preserve all 30,353 formerly correct D28 labels, add 884 and damage zero. The paired micro gain is +2.60 percentage points, 95% interval [0.00, +8.53]. The macro gain is +3.57 points [0.00, +10.70]. Calibration and retrospective differences are zero with [0, 0] intervals because the emitted maps are identical.
- Relative to R2/G0, nominal U1/U3 preserve 27,454/28,358 correct D28 labels, gain 3,783 and damage 904 (3.19%). Calibration and retrospective damage is still 188/6,014 (3.13%) and 432/11,633 (3.71%). Those are inherited A1 losses and still exceed the separate official preservation guard.

| Ideal-information perturbation | U0 point with gate | U1 point without gate | U2 robust with gate | U3 robust without gate |
|---|---|---|---|---|
| +10 mm cranial, 2 mm radius for robust arms | s0344 drops 1,434 net | Same s0344 damage, s1391 gains 884 | s0344 retained | s0344 retained, s1391 gains 884 |
| +15 mm cranial, 5 mm radius for robust arms | s0344 drops 1,434 net | s0344 drops 1,434, s0358 drops 617, s1233 drops 765, s1391 gains 884 | s0344 still drops 1,434 | s0344 still drops 1,434, s1391 gains 884 |
| +15 mm cranial, 10 mm radius for robust arms | s0344 drops 1,434 net | Same as preceding U1 column | All maps retained | All maps retained |
| Nominal, 5 mm 3D half-width | No change | s1391 gains 884 | No change | s1391 gains 884 |
| Nominal, 10 mm 3D half-width | No change | s1391 gains 884 | No change | No change |

At +15 mm cranial displacement U1's two retrospective shifts damage **2,207** previously correct labels and gain eight. On D28, the same arm gains 884 and damages 617. Its positive net change of 267 would hide the s0358 collapse from 617/633 to 0. s1233 drops from 770/1,443 to 5. The acquisition-compatible scenario still admits the s1233 error at radius zero. s0344 and s0358 stay at A1 there because they are outside the provisional visual review subset.

Every catastrophic replacement in the grid occurs when the true proxy is outside the declared uncertainty region. At +15 mm cranial displacement, increasing radius from zero to 2 mm rejects s0358 and s1233 even though the proxy is still outside coverage. It does not reject s0344. The absence of newly catastrophic maps in the tested contained cases describes this cohort and these candidate pools.

![Longitudinal displacement versus uncertainty for D28 and retrospective, U2 and U3](assets/v15_1_displacement_vs_uncertainty.png)

**Verdict.** U3 recovers the one exposed case under modest uncertainty with exact preservation at nominal input. Conservative U2 protects some updates while leaving the available correct s1391 candidate rejected. No tested radius simultaneously preserves nominal recovery and eliminates harmful outcomes over the full error grid.

### 2.4 Reading it

- The **nominal 2 and 5 mm** longitudinal and 3D settings retain the s1391 gain. At nominal 10 and 15 mm they retain A1. The benefit is directional. With +5 mm cranial displacement, 5 mm longitudinal uncertainty retains it. At −5 mm displacement, the same radius rejects it.
- At the combined `[+5,+2,−2]` mm center with 5 mm 3D half-width, s1391 still passes with gain 1.615 and worst cost 1.270. At `[−5,+2,−2]` mm with the same half-width, gain is 0.011 and it fails. Both boxes contain the reference proxy.
- For robustness with the original 25% gate, recovery on s1391 fails at the same structural gate across all settings. Disabling that gate changes eligibility. Uncertainty then determines whether the admitted spatial evidence is sufficient.

### 2.5 Files

[Cohort and case summaries](PHASE1_MODEL_B_V15_1_PER_ANATOMY.csv) list the nominal result by anatomy. Full signed response curves, accepted and rejected issues, pairwise comparisons and gains versus losses are in `cohort_metrics.csv`, `per_anatomy.csv`, `replacement_explanations.json` and `comparisons.json`. Each comparison in these files uses the same parent anatomies for uncertainty intervals.

## 3. Mechanistic interpretation, limitations and decision

**Criterion.** Determine whether omitted support is genuine measured evidence and whether stable gains survive a defensible uncertainty assumption. Advancement also requires evidence beyond a single already exposed failure.

### 3.1 Method

Record actual raw and completed assignments before evaluator scoring. Compare cluster families, tracks, extents, XYZ, support lanes and original semantic probabilities. Inspect label ownership only in the separate evaluator record. For s0344 and s1391 inspect the same pre-existing alternative across the full radius sequence.

### 3.2 Setup

The map comparison reuses the existing viewer. `review/verification.html` contains archived geometry and the diagnostic oracle outputs, with evaluator point labels confined to `review/evaluator.html` and the measured evaluator NPZs. Original vertex positions, index order and memberships are preserved.

### 3.3 Results

On s1391, rank 15 is the only alternative selected in any condition. The raw comparison has 13 shared clusters, six baseline-only clusters and no alternative-only clusters. The completed comparison has 16 shared clusters, four baseline-only and no alternative-only clusters. Cautious propagation assigns clusters 26 and 27 again. The four left unnumbered are 14, 17, 18 and 24, the extra A1 L5 group.

| Cluster | A1 raw level | Track | Points | Reliability | Longitudinal extent | Lanes | Mean predicted part score | Reference ownership after the seal |
|---|---:|---|---:|---:|---:|---:|---:|---|
| 14 | L5 | SAP-A | 243 | 0.850 | 45.75 mm | 10 | 0.955 | 109 with coarse L5 ownership |
| 17 | L5 | SAP-A | 18 | 0.468 | 25.18 mm | 3 | 0.888 | Unresolved |
| 18 | L5 | SP | 170 | 0.940 | 32.86 mm | 4 | 0.899 | Unresolved |
| 24 | L5 | SP | 59 | 0.722 | 48.49 mm | 6 | 0.929 | 5 with coarse L5 ownership |
| 26 | L2 | SP | 18 | 0.432 | 25.04 mm | 6 | 0.820 | 16 with coarse L3 and 1 with L4 ownership |
| 27 | L2 | SP | 36 | 0.629 | 31.13 mm | 6 | 0.884 | 24 with coarse L3 ownership |

The extra group spans 10.79 mm between its family-corrected centers, covers SAP-A and SP with repeated lanes, and carries 2.980 of the 4.041 omitted reliability units. That supports real observed structures. Its L5 interpretation is weak under the independent spatial check. The four extra L5 clusters have individual costs from 2.026 to 3.463. **None of the six clusters contributes a qualified target point**, despite some having coarse L5 or L3 ownership. The 884-point benchmark gain therefore provides no evidence that these observations should be deleted or that the four omitted structures are spurious. Keep the geometry and treat the absolute label as uncertain.

![Certified gain and cost for the same s1391 and s0344 candidates](assets/v15_1_diagnostic_candidate_curves.png)

| Longitudinal radius | s1391 nominal gain / cost | s0344 +10 mm gain / cost | s0344 +15 mm gain / cost |
|---:|---:|---:|---:|
| 0 mm | 1.730 / 0.638 | 0.511 / 1.506 | 1.980 / 0.772 |
| 2 mm | 1.409 / 0.764 | −0.077 / 1.800 | 1.392 / 1.066 |
| 5 mm | 0.928 / 0.953 | −0.958 / 2.241 | 0.511 / 1.506 |
| 10 mm | 0.126 / 1.268 | −2.427 / 2.975 | −0.958 / 2.241 |
| 15 mm | −0.641 / 1.622 | −3.204 / 3.710 | −2.427 / 2.975 |

| Hypothesis | Supporting evidence | Contradicting evidence or limit | Verdict |
|---|---|---|---|
| H1 | Removing only the gate takes s1391 from 0 to 884/885 with the same spatial score. | The gate prevents s0358 and s1233 damage at +15 mm. Excluded measurements include repeated support and coarse L5 evidence. | Mechanism confirmed. Diagnostic removal is unsafe as a general policy. |
| H2 | +10 mm s0344 failure is rejected by radius 2 mm. +15 mm failures in s0358 and s1233 are also rejected by radius 2 mm. | At +15 mm s0344 still fails with radius 5 mm. The biased uncertainty interval still favors the same wrong map. | Confirmed within tested settings, with partial protection outside the region. |
| H3 | Nominal radius 2 and 5 mm give +884 with no A1 damage. Matched gains survive some displaced centers. | One known failed anatomy supplies the gain. At radius 10 mm nominal recovery disappears. Some reference-containing 3D boxes are too conservative. | Conditional feasibility, without evidence of generalization. |

### 3.4 Reading it

- **s1123** retains 368/1,125 under every arm and setting. Its fixed completed ceiling is 437/1,125. No selection rule can close the remaining gap to the 1,111-point Perfect Cluster Oracle in this inventory.
- **s1372** remains at 104/1,168. The 548-correct candidate differs substantially in relative grouping. **s1233** retains 770/1,443 at nominal input. Its 836-correct candidate shares the same L5 evidence, so spatial verification gives no nominal advantage. The new s1233 failure under biased relaxed verification concerns a different candidate.
- **Decision.** Retain the demonstrated mechanism as diagnostic evidence. Defer detector development and further optimization of this selection rule on the same exposed failures. A future study would need independent expert review of the transition proxy and image evidence, an estimate of both systematic localization bias and random error, and a support rule that can distinguish legitimate omitted observations from inappropriate absolute assignments. The tested radii are assumptions. No detector error calibration or clinical tolerance was measured.

### 3.5 Files

`selection/<cohort or fold>/<anatomy>.json` stores exact changed memberships and measured cluster evidence. `evaluator/<cohort or fold>.json` stores the separate qualification, ownership and scoring records. `review/measured` contains all four anatomies with a replacement in any setting. The ZIP includes `START_HERE.md`, both viewers, the figures and SHA-256 inventory.

V14.1 A1 remains the research configuration, R2/G0 the official retained method, and R2/H0 the scientific reference. Phase 1 remains open. Clinical validation remains `NOT_ESTABLISHED`.
