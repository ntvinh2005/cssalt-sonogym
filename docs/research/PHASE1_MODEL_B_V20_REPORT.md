# Phase 1 Model B V20 — Assignment-aware factor graph with redundancy control

This campaign reused the sealed V18 R2 representation and the full V19 candidate archive. It tested assignment-specific counterfactual evidence and a shared reliability budget, keeping reconstruction, neural representation, graph topology, signed probabilities and candidate maps frozen.

## Result

**Retain archived E0 and stop this line of selector optimization. V20 reduces the V19 top-map damage, but the emitted map recovers only 15 D28 lumbar bins in one anatomy and loses 19 retrospective lumbar bins.**

| Step | What was measured | Criterion | Measured | Verdict |
|---|---|---|---|---|
| Reproduction | Cases, maps, nodes, edges, descriptor vectors and oracle frontier | Exact archive | 44, 1,167, 2,136, 5,235, 2,136. Certified frontier reproduced | Pass |
| Matched support | Anatomy-macro pairs on identical assigned support | Improve over S2 | S3 55.65%, S2 77.08% | Fail |
| Assignment events | Correct vs incorrect additions | Compare on matched candidate-node events | Robust addition AUC 76.13%, precision 78.79%, recall 34.32% | Useful signal for additions |
| Redundancy | Incremental value of N0–N5 | Improved emitted candidate on fixed inventory | Six arms produced identical top-map accuracy in all cohorts | No demonstrated gain |
| Component | Fixed lumbar gain on multiple D28 cases, preservation and historical performance | Frozen gate | +15 D28 lumbar on one case, −19 retrospective | Fail |
| Pipeline | Promotion against E0 | Frozen gate | D28 −1,113 lumbar, 83.13% shared lumbar preservation, two catastrophes | Fail |

## 1. Reproduction and lineage — Did V20 use the same scenes and candidates?

`stage1_landmark_v20` verifies the archived geometry, cluster memberships, candidate maps, signed edges and the original graph energy. `stage1_landmark_v20_evaluate` reproduces the frozen frontier and comparator choices.

**Criterion.** Exact vertex and cluster correspondence, identical F0/F4/F5 and S2 choices, and matching objectives and gaps for all preservation-frontier solves.

### 1.0 Quantities

| Symbol | Definition | Source |
|---|---|---|
| `z_i` | Candidate assignment at cluster i, 0 for unresolved and 1–5 for lumbar level | V19 completed map |
| `q_i(l)` | Bounded support for trial level l with surrounding candidate assignments fixed | V20 counterfactual evidence |
| `m` | Minimum evidence margin 0.08 | Frozen V20 protocol |
| `w_i` | Single structure-quality attenuation, bounded to [0.75, 1] | N ablation |
| `N` | Measured graph nodes in the scene, fixed across candidates | E2 archive |
| `full`, `lumbar`, `native` | Correct fixed full identity bins, fixed lumbar-only bins and native qualified numbered vertices | V17/V19 evaluator |

### 1.1 Method

- Read original V19 actor and candidate manifests with file seals, preserve raw and completed maps and verify their emitted point hashes. F0 matches the archived array. Recompute F1, F4 and its factor terms using the original code, confirm ranking and replay F5. S1-accept uses the archived S2/P2 deployment decision, which is exactly S0 in this pool.
- Validate all 168-dimensional descriptors against V19’s sealed neural receipts. V20 reused all 44 outer and historical descriptor records. The targeted fitting audit in §3 uses the already archived V17 inner predictions and their matching checkpoints.
- Reuse the V19 evaluator-certified per-candidate correctness receipts and confirm unchanged reference correspondence from V17. Native node events are independently intersected with the exact qualified reference vertices. Evaluator data is opened only after actor decisions are sealed.
- Preserve the original four D28 folds and the final historical routing. No historical anatomy is used for V20 fitting or calibration. Model A/B, relation estimators, S2 and candidate-generation lineage are archived per stage. Historical confidence metrics reuse the legacy pipeline. All 44 anatomies have development exposure.

### 1.2 Setup

| Item | Resolved value |
|---|---|
| V19 reference commit | `41506061495ff4b1a623f0ee16bce19fe95e6b49` |
| V20 protocol SHA-256 | `7bc535ca13ca269d2659d688db46edac355f821b586c723f2971a53932868b3c` |
| Inputs | `artifacts/stage1-model-b-v19/{actor,inventory,neural,evaluator}`, V18 actor seals and V17 sealed fixed-domain NPZs |
| D28 jobs | Actor array 55383384, D28 lock 55383800 |
| Historical jobs | Actor array 55383812, evaluator 55383848, matched-ablation bootstrap export 55384373 |
| Reproduction commands | [Exact commands](../../experiments/multi_anatomy/stage1_model_b_v20/REPRODUCE.md) |

### 1.3 Results

| Cohort | Cases | Maps | Nodes | Edges | Verified neural vectors |
|---|---:|---:|---:|---:|---:|
| D28 | 28 | 772 | 1,376 | 3,377 | 1,376 |
| Calibration | 4 | 89 | 185 | 448 | 185 |
| Retrospective | 12 | 306 | 575 | 1,410 | 575 |

**Verdict.** All 44 inputs and all 1,167 candidate choices were verified on their original measured points. No candidate was generated or removed.

### 1.4 Reading it

- V19’s positive penalty for unresolved nodes rewards assignment expansion whenever it outweighs new contradictions. This mechanism can favor both correct and incorrect assignment.
- Exact comparator replay establishes the counterfactual experiment on frozen geometry.

### 1.5 Files

| File | Contents |
|---|---|
| `inventory/*.json` | Archived raw and completed assignment provenance |
| `neural/*.json` | Checkpoint-local 168-dimensional descriptor vectors |
| `review/lineage.json` | Model A/B routes, signed relation and S2 configuration dependencies |

## 2. Counterfactual assignment evidence — Does a particular level earn its assignment?

**Criterion.** On common measured support, compare discrimination with the original S2 and V19 F4 on the same pairs. Measure additions, reassignment and removal separately.

### 2.1 Method

- Partition measured nodes into unchanged, reassigned, added, removed and jointly unresolved. Counts include nodes and original physical vertices. S3 restricts both maps to shared assigned nodes. The relation and order masks are common, group differences require usable other-family support in both maps, and the anchor inventory is fixed. An unavailable comparison stays inconclusive. S3 gives pair-dependent preferences and emits no global ranking.
- Build `q_i(l) = 0.60 R_i(l) + 0.20 G_i(l) + 0.20 A_i(l)` for each L1–L5 trial. These are uncalibrated bounded evidence scores. The coefficients allocate one shared budget across overlapping geometry-derived signals.
- R transforms frozen signed-offset likelihood with a 0.001 floor and log reference 1/9, clipped to [−1, 1]. It pools correlated neighbor fragments by measured track and divides by the fixed incident track weight. Unavailable tracks consume no new evidence. Contradictory same-track order subtracts up to 0.25 beyond 0.65 times fitting spacing. Archived map eligibility stays fixed.
- G predicts the node’s corrected longitudinal location from at least two other observed families at the proposed level, excluding its own family. Bounded residual support uses 0.35 times fitting spacing. S4-3D reserves at most one quarter of that group budget for lateral/posterior proximity to observed same-track fragments. Missing families contribute zero. Extent and orientation remain descriptors.
- A uses the frozen standardized Sacrum gap calculation with an equal mixture of measured hypotheses deduplicated within 2 mm. The mixture is shared across the scene and held independent of individual node labels. Its perturbations test each plausible hypothesis and ± half archived uncertainty. Geometric relative terms are invariant to uniform shifts. C1 remains unavailable as a universal scoring source.
- Let `b_i` and `t_i` be the largest and second-largest entries in the node profile. The earned credit is `c_i = max(0, min(b_i, b_i − t_i) − m)`. Unresolved costs `c_i`. A resolved trial costs `max(0, −q_i(l) − m, b_i − q_i(l) − m)` minus `c_i` only at the strongest level. Ambiguous noncontradictory alternatives can tie unresolved. The scene energy is `sum_i w_i × cost_i(z_i) / N`. This aggregation uses the anatomical profiles once.
- S6 compares changes with context supplied by **unchanged** nodes and the measured anchor hypotheses. It removes the dominant relation track and tests anchor uncertainty. It requires an energy advantage of 0.01, no opposing matched-support advantage below −0.04, robust mean margin above 0.04 and at most 10% of changed vertex mass with a nonpositive lower margin. It considers the entire pool and selects the first admissible replacement or exact S0. The risk margin has no calibrated probability interpretation.

### 2.2 Setup

| Item | Resolved value |
|---|---|
| Primary score | S4 geometry quality, S5 predeclared N1 measured quality, S6 risk-aware N1 |
| Sample inclusion | Absolute native correctness difference at least 10 points on the indicated comparison domain |
| Event qualification | At least five native qualified points per changed node. A correct addition agrees with the plurality and covers at least half. Beneficial reassignment increases correct vertices. Appropriate removal loses zero correct vertices |
| Bootstrap | 10,000 paired anatomy resamples, seed 61 |
| Domain | S3 common-assigned correctness is computed separately from complete candidate correctness |

### 2.3 Results

| D28 pair target | Pairs | S2 macro | F4 macro | S3 macro | S4 macro |
|---|---:|---:|---:|---:|---:|
| Common assigned vertices | 6,278 | 69.75% | 64.66% | 74.27% | 71.94% |
| Identical assigned support | 320 | 77.08% | 63.36% | 55.65% | 53.91% |
| Grouping changes, common vertices | 5,900 | 69.35% | 64.53% | 74.01% | 71.10% |
| Exact uniform shift | 50 | 72.92% | 69.85% | 73.16% | 64.09% |
| Whole candidate | 7,819 | 74.93% | 72.51% | 69.94% on 7,216 informative pairs | 76.11% |

| D28 event | Qualified events | Robust AUC pooled / anatomy macro | S2 macro AUC | F4 macro AUC | Robust precision / recall pooled |
|---|---:|---:|---:|---:|---:|
| Addition | 623 | 76.13% / 76.91% | 57.08% | 56.30% | 78.79% / 34.32% |
| Reassignment | 3,128 | 55.29% / 71.45% | 67.74% | 64.14% | 4.96% / 1.15% |
| Removal | 1,416 | 61.39% / 38.24% | 50.37% | 55.07% | 12.12% / 1.32% |

**Verdict.** Hypothesis H1 is supported by reproducible expansion gains and damage. H2 is mixed. S3 improves the mixed-pool common-support point estimate but loses clearly on the exact same-support stratum. H3 is supported for the addition task, with weak operating precision or recall on reassignment and removal.

### 2.4 Reading it

- S3’s common-support macro delta against S2 is +4.52 pp, paired 95% interval [−7.50, +17.21]. On exactly identical support the delta is −21.43 pp [−38.54, −4.71].
- S4 has +1.19 pp whole-candidate macro discrimination versus S2 [−5.29, +10.17]. Its best native-candidate regret remains 4,116 points. S2 top-1 regret is 2,219.
- The robust addition test flags 104 correct and 28 incorrect events. These repeated candidate-node comparisons are not independent subjects. Across emitted D28 maps there is one qualified correct addition and three unqualified additions, no qualified harmful addition and 22 gained native points. Eleven removals had insufficient support for a binary event verdict and lost no qualified native correct point. The emitted maps changed five D28 candidate identities, with one fixed-lumbar improvement.
- Node reliability remains a structural attenuation. Similar reliability among correct and incorrect expansions is not evidence of a specific absolute identity.

### 2.5 Files

| File | Contents |
|---|---|
| [Matched pairs](PHASE1_MODEL_B_V20_MATCHED_PAIRS.csv) | Pooled and anatomy-macro discrimination, identical support, group and shift strata, paired deltas vs S2 and F4 |
| [Events](PHASE1_MODEL_B_V20_EVENTS.csv) | Node additions, reassignment and removal benchmarks |
| `actor/*.json` | Trial evidence, level costs, uncertainties, support partitions, actor rankings and decisions |

## 3. Redundancy — Which descriptor families contribute useful information?

**Criterion.** Incremental assignment discrimination and top-map value on the same frozen inventory. Predictability of a descriptor is descriptive and does not by itself justify exclusion.

### 3.1 Method

- The dependency graph identifies B-mode and poses as measured sources. Model A confidence derives from B-mode. XYZ derives from detected echoes and calibration. Model B shared 56 derives from XYZ, semantics from shared 56, and embedding from shared 56, semantic probabilities and XYZ. Pooled 168 uses the same shared 56. G0 depends on semantics, embeddings and XYZ. Signed edges, groups and Sacrum share geometry and some semantic inputs.
- N0 uses geometry quality. N1 adds acoustic contrast and view diversity. N2 adds semantic margin. N3 adds embedding coherence. N4 replaces explicit heads with a checkpoint-local normalized neural dispersion norm. N5 adds that summary to N3. Each arm averages quality signals and applies one bounded attenuation to the combined evidence profile. It never awards a separate quality credit for coverage.
- Use 16 split-compatible V17 inner scenes across four folds and 803 measured clusters for diagnostic redundancy. Verify Model A/B fitting dependencies exclude each fold’s outer holdout. Use scene-wise rank correlations and SVD. Predict one invariant scalar from the rest with fixed ridge penalty 1, equal anatomy weights and leave-one-inner-anatomy-out validation within each outer fold. This diagnostic has no assignment outcomes and selects no V20 parameter.
- N4 and N5 are fixed diagnostic arms. A learned cross-checkpoint descriptor classifier was ineligible under the available fitting sample. Raw 168-dimensional axes are never stacked across checkpoints.

### 3.2 Setup

| Item | Resolved value |
|---|---|
| Diagnostic job | 55383849, original V17 NVIDIA L4 checkpoint replay |
| Fitting-side population | 4 inner anatomies per fold, 16 fold-case routes, 803 nodes |
| Invariant summaries | Median semantic margin, inverse embedding dispersion, normalized neural dispersion, center precision, B-mode contrast, pose-cell diversity |
| Primary configuration | N1 fixed in protocol before held scoring |

### 3.3 Results

| D28 arm | Whole-candidate macro | Top native | Top fixed lumbar |
|---|---:|---:|---:|
| N0 geometry | 76.115% | 27,924 | 11,305 |
| N1 acoustic and acquisition | 76.068% | 27,924 | 11,305 |
| N2 semantic | 76.119% | 27,924 | 11,305 |
| N3 instance | 76.103% | 27,924 | 11,305 |
| N4 neural replacement | 76.033% | 27,924 | 11,305 |
| N5 neural addition | 76.082% | 27,924 | 11,305 |

| Fitting-side descriptor result | Across-scene median |
|---|---:|
| Embedding coherence vs neural dispersion, Spearman | 0.638 |
| Geometry precision vs embedding coherence, Spearman | 0.305 |
| Semantic margin vs neural dispersion, Spearman | 0.150 |
| Acoustic contrast vs pose diversity, Spearman | 0.039 |
| Neural entropy rank of 168 coordinates | 5.75 |
| Number of principal components for 90% variance | 6 |
| Fit-only leave-one-anatomy-out predictability of embedding coherence, R² | 0.388 |
| Fit-only predictability of neural dispersion, R² | 0.278 |
| Fit-only predictability of acoustic contrast, R² | −0.026 |

**Verdict.** H4 finds shared information, especially in embedding and pooled neural summaries. Only s0720 changes top candidate identity, with identical evaluated outcomes. No incremental assignment benefit from additional descriptors was established.

### 3.4 Reading it

- Shared variance is strongest within the learned representation branch. Low acoustic correlation indicates a distinct measured proxy, but its fixed attenuation did not improve selection.
- S4-3D loses 59 D28 lumbar bins versus S4 and gains 80 retrospective bins on its unrestricted top-map comparison. Lateral/posterior consistency in this form is insufficient for promotion.
- Removing a scoring input leaves its upstream influence on frozen G0 and signed relationships intact. These are conditional score ablations.

### 3.5 Files

| File | Contents |
|---|---|
| [Evidence dependency graph](../../experiments/multi_anatomy/stage1_model_b_v20/evidence_dependencies.json) | Directed source, descriptor and factor relationships |
| [Per-scene correlations](PHASE1_MODEL_B_V20_REDUNDANCY.csv) | Held-side outcome-free descriptor statistics |
| `fitting/fold-*.json` | Split-isolated diagnostics, checkpoint and cloud verification, descriptor-only predictability |

## 4. End-to-end and preservation — Does selection meet the component gate?

**Criterion.** Positive D28 lumbar gain on at least two anatomies, preserved full identity, at least 99% preservation in each scope, zero new catastrophes and no historical score decrease. Compare advancement against R2 and promotion against E0 separately.

### 4.1 Method

Use the existing V19 native and fixed domains. Unresolved or missing measurements remain in fixed-domain denominators. Recompute same-representation and E0 MILPs with simultaneous full/lumbar damage limits at 0, 0.25, 0.5 and 1%. Exclude every new case crossing below 20% fixed lumbar accuracy. Use paired anatomy bootstrap for accuracy intervals.

### 4.2 Setup

| Cohort | Fixed full denominator | Fixed lumbar denominator | V20 native denominator |
|---|---:|---:|---:|
| D28 | 51,113 | 17,592 | 35,401 |
| Calibration | 8,190 | 2,998 | 6,519 |
| Retrospective | 23,485 | 7,548 | 14,797 |

### 4.3 Results

| Arm | D28 native / full / lumbar correct | Calibration native / full / lumbar correct | Retrospective native / full / lumbar correct |
|---|---:|---:|---:|
| E0 retained | 30,506 / 45,058 / 12,607 | 5,934 / 7,221 / 2,198 | 11,625 / 20,103 / 4,874 |
| S0, S1-accept, S2-F5 | 28,652 / 43,920 / 11,479 | 6,079 / 7,393 / 2,262 | 12,208 / 20,733 / 5,129 |
| S1-top | 29,821 / 44,318 / 11,877 | 6,079 / 7,393 / 2,262 | 11,177 / 20,213 / 4,609 |
| S2-F4 | 27,398 / 43,351 / 10,910 | 6,104 / 7,409 / 2,278 | 11,044 / 20,146 / 4,542 |
| S4 and S5 | 27,924 / 43,746 / 11,305 | 6,153 / 7,436 / 2,305 | 10,984 / 20,139 / 4,535 |
| S4-3D | 27,821 / 43,687 / 11,246 | 6,153 / 7,436 / 2,305 | 11,164 / 20,219 / 4,615 |
| S6 emitted | 28,674 / 43,935 / 11,494 | 6,079 / 7,393 / 2,262 | 12,181 / 20,714 / 5,110 |

E0 native denominators are 33,796, 6,268 and 14,083, respectively.

| Cohort | S6 vs R2 full / lumbar gain and damage | S6 vs R2 full / lumbar preservation | S6 vs E0 full / lumbar preservation |
|---|---:|---:|---:|
| D28 | 15 / 0 in both scopes | 100% / 100% | 93.78% / 83.13% |
| Calibration | 0 / 0 in both scopes | 100% / 100% | 96.03% / 87.68% |
| Retrospective | 0 / 19 in both scopes | 99.91% / 99.63% | 97.27% / 91.34% |

**Verdict.** S6 fails component advancement on D28 multi-case benefit and retrospective regression. S6 has no new catastrophe vs R2. s1123 and s1379 remain new catastrophes vs E0. E0 promotion fails and no generation experiment was launched.

### 4.4 Reading it

- Relative to R2, the D28 fixed lumbar change is +0.085 pp, paired 95% interval [0.000, +0.269]. Retrospective is −0.252 pp [−0.758, 0.000].
- S4 reduces the unrestricted D28 lumbar damage from 1,682 in V19 F4 to 309. It also reduces gross gain from 1,113 to 135. s1029 still falls below 20%.
- S6 native assigned is 33,189 / 35,401 on D28 with 28,674 / 33,189 correct among assigned. Its candidate regret is 3,366. Calibration and retrospective regret are 85 and 659. The corresponding full candidate ceilings are 32,040, 6,164 and 12,840, and cluster ceilings are 33,955, 6,187 and 13,898.
- The D28 oracle frontier yields 12,730 lumbar bins at zero damage, 12,737 at 0.25%, and 12,797 at 0.5% and 1%. The 99% solution gains 1,357 and damages 39. S6 recovers **15 / 1,318 (1.14%)** of that net opportunity. The frozen inventory remains jointly infeasible for promotion against E0.
- S6 was selected by a fixed rule. The positive calibration top-map result is an unrestricted ablation.

### 4.5 Files

| File | Contents |
|---|---|
| [Per anatomy](PHASE1_MODEL_B_V20_PER_ANATOMY.csv) | Candidate identity, native coverage, top-3/top-5 oracle, regret and preservation |
| [Per cohort](PHASE1_MODEL_B_V20_PER_COHORT.csv) | Pooled, macro, median and worst-case scores plus paired intervals |
| [Oracle frontier](PHASE1_MODEL_B_V20_ORACLE_FRONTIER.csv) | Simultaneous full/lumbar preservation budgets and certificates |

## 5. Individual anatomy audit — Which decisions still fail?

**Criterion.** Trace the named cases to measured factors, assignments and independent evaluator outcomes. No case-specific scoring rule is used.

### 5.1 Method

For each S5 proposal report its candidate identity, node changes and matched assignment advantage on common measured support. Compare S0, corresponding V19 F4, S5 and emitted S6 native outcomes. The viewer and receipts expose per-node reliability, level profiles, factor components, perturbed evidence and event-level evaluator results.

### 5.2 Setup

The fixed proposal and the emitted S6 candidate may differ because the risk rule tests all scored candidates. The matched advantage is unavailable when common assignments do not change or informative common evidence is missing.

### 5.3 Results

| Case | S0 / F4 / S5 / S6 native | S5 added / reassigned / removed nodes | Matched advantage | S6 fixed lumbar gain / damage | S6 decision |
|---|---:|---:|---:|---:|---|
| s1379 | 4 / 1,621 / 4 / 4 | 3 / 0 / 2 | — | 0 / 0 | Evidence inconclusive |
| s1391 | 2 / 819 / 2 / 2 | 1 / 0 / 0 | — | 0 / 0 | Replaced candidate, no qualified gain |
| s0058 | 878 / 81 / 878 / 878 | 0 / 0 / 0 | — | 0 / 0 | Original minimum |
| s0344 | 1,493 / 556 / 556 / 1,493 | 14 / 21 / 0 | +0.185 | 0 / 0 | Evidence inconclusive |
| s1029 | 554 / 79 / 79 / 554 | 6 / 20 / 2 | +0.102 | 0 / 0 | Evidence inconclusive |
| s1361 | 1,558 / 187 / 1,558 / 1,558 | 0 / 0 / 0 | — | 0 / 0 | Original minimum |
| s1123 | 0 / 14 / 14 / 0 | 29 / 19 / 0 | −0.093 | 0 / 0 | Matched evidence opposes proposal |
| s1372 | 83 / 83 / 83 / 83 | 2 / 0 / 1 | — | 0 / 0 | Replaced candidate, unchanged fixed score |
| s1233 | 697 / 670 / 670 / 670 | 0 / 1 / 0 | +1.058 | 0 / 19 | Accepted harmful reassignment |
| s1405 | 898 / 898 / 887 / 898 | 0 / 0 / 12 | — | 0 / 0 | Evidence inconclusive |
| s0519 | 1,107 / 1,288 / 1,287 / 1,107 | 2 / 0 / 1 | — | 0 / 0 | Unsupported changed mass |
| s1403 | 1,544 / 1,544 / 1,544 / 1,544 | 0 / 1 / 0 | +1.018 | 0 / 0 | Different accepted candidate |
| s0720 | 804 / 804 / 804 / 804 | 0 / 1 / 1 | +0.672 | 0 / 0 | Evidence inconclusive |
| s1364 | 1,170 / 1,193 / 1,192 / 1,192 | 2 / 0 / 0 | — | 15 / 0 | Accepted recoverable addition |

**Verdict.** Selective evidence prevents the three new D28 V19 catastrophes, but fails to identify the large useful assignments and accepts harmful evidence at s1233.

### 5.4 Reading it

- The V19 proposals added 17 and 10 nodes at s1379 and s1391, and 20 and 14 at s0058 and s0344. All lowered V19’s unresolved cost. The V20 whole-map minimum eliminates the broad s0058 expansion while still favoring the damaging s0344 map. s0344’s anchor advantage +0.273 outweighs negative relationship and group differences. The robust external guard stops it.
- The harmful s1233 reassignment receives positive contributions from edge (+0.541), group (+0.214) and Sacrum (+0.302). Their agreement can coexist with a common failure because they reuse measured geometry. The perturbed margin remains positive and causes the false acceptance.
- s0519 contains a near-correct S5 alternative. The change-mass guard rejects it because unsupported measured vertices exceed the threshold despite a favorable median event margin.
- s1123 remains generation-limited. The sealed inventory offers 86 native points at best and only 42 / 687 fixed lumbar bins.

### 5.5 Files

Per-case `actor/*.json` and `evaluator/*.json` link candidate IDs, support partitions, all counterfactual levels, factor contributions, disagreement and exact gains and damage.

## 6. Execution and decision — What should be retained?

**Criterion.** Complete the reproducible study and the existing replay export, and stop on a failed gate.

### 6.1 Method

Extend the V19 inspector on the existing Pipeline Replay. V20 uses the exact original R2 geometry and a verified new labeling array. Actor payloads contain counterfactual evidence and source descriptions. The Reference control loads separate evaluator data.

### 6.2 Setup

Use the [reproduction instructions](../../experiments/multi_anatomy/stage1_model_b_v20/REPRODUCE.md) and the machine-readable lineage and plan hashes. Job IDs identify the executed arrays and reviewer export.

### 6.3 Results

The V20 actor used 193.8 summed CPU seconds on 44 cases. Fitting descriptor diagnostics completed in a single 41-second L4 job. The existing and new regression suite passed 93 tests. Viewer export job 55384376 verified all 44 measured geometries and V20 assignments. Chromium job 55384402 covered calibrated B-mode, playback, graph display, counterfactual node evidence and evaluator separation.

**Verdict.** Retain Model A V3 A2, archived E0 and official R2/G0. The bounded V20 campaign establishes a useful addition diagnostic and identifies inadequate reassignment discrimination. It does not justify further tuning of the same correlated factor scores.

### 6.4 Reading it

- Future scientific work can test an independent observation that resolves ambiguous absolute levels and validates consequential reassignments, with successful additions and hard negatives measured on the same support. Do not launch a generation campaign from this result.
- All 44 anatomies have development exposure. Clinical validation remains `NOT_ESTABLISHED`. Phase 1 remains open. Phase 2 stayed outside scope.

### 6.5 Files

The review release is `MODEL_B_V20_ASSIGNMENT_AWARE_GRAPH_REVIEW.zip`. Open `viewer/index.html` after extraction.
