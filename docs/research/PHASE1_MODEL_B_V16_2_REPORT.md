# Phase 1 Model B V16.2 — Learned relative anatomical graph reasoning

## Result

**V16.2 fails the research promotion gate.** The learned model predicts 956/973 qualified D28 signed offsets, compared with 900/973 from geometry. The integrated actor emits 30,396/34,023 correct versus 30,353/34,023 for A1. Its +43 net points combine 1,014 gains with 971 damaged A1-correct labels. This misses both the +171 net threshold and the 303-point damage limit.

| Comparison | Criterion | Measured result | Verdict |
|---|---|---|---|
| Frozen A1 and E2 | Exact original measured indices, maps, topology and comparator ceilings | All 44 reproduced. D28 augmented measured-anchor ceiling 32,692/34,023 | Pass |
| Signed estimation | Same qualified E2 edges | Exact accuracy 92.50% geometric and 98.25% learned | Improved edge prediction |
| Consistent grouping | Compare R2 and R3 on the fixed graph | 919 → 923 correct relations. All raw MILP incumbents fail the independent structural check | Limited gain |
| Actor integration | +171 net, ≤303 damaged, ≥2 improved cases, no new catastrophes, engineering gates | +43 net on eight improved anatomies, 971 damaged, no new catastrophes, engineering gates pass | Retain A1 |

## 1. Reproduction — Does the experiment preserve the V16.1 domain?

**Criterion.** Reproduce the A1 point maps, E2 topology, V15.5 candidate union, and measured and ideal E2 relative oracle before fitting or scoring V16.2.

### 1.1 Method

`stage1_landmark_v162_reproduce.py` joins the frozen V14.1 A1 and V16.1 measured-index receipts. It verifies each original vertex index, XYZ, G0 membership, qualification mask and emitted level. It reconstructs E2 from the original measured descriptors, geometric side, track assignments and fold priors. It recomputes the V15.5 union by scoring the sealed completed label inventory, then reruns the V16.1 signed relation and absolute translation oracles.

### 1.2 Setup

Input archives under `/blue/lampotan/share/vinhnguyen1/cssalt-sonogym/artifacts/` are V13.9 J-Long, V14.1 A1, V14.2 archived pools, V15.0 offsets, V15.2 C1, V15.5 candidate union, V16.0 graph settings, and V16.1 measured graphs and maps. The checkout starts at `6a6dd3ae1d22cb7dfba5291b14798986299cd045`. The protocol and job commands are in §2.2. The reproduction job is `55226045`, completed in 46 seconds on four CPUs.

### 1.3 Results

| Cohort | Qualified | A1 | Frozen union | E2 perfect relations + Sacrum | E2 perfect relations + ideal translation | Union + E2 measured-anchor oracle |
|---|---:|---:|---:|---:|---:|---:|
| D28 | 34,023 | 30,353 | 32,438 | 31,530 | 32,779 | 32,692 |
| Calibration | 6,268 | 5,928 | 5,930 | 5,913 | 5,913 | 5,983 |
| Retrospective | 14,083 | 11,609 | 12,277 | 12,432 | 12,432 | 12,975 |

**Verdict.** The 44-case reproduction passed. D28 E2 has 1,285 nodes, 3,110 edges and 973 qualified edges. Of these, 568 are same-level, 403 adjacent and two distant. Qualification leaves 30 connected components and one isolated qualified node.

### 1.4 Reading it

- Endpoint ownership qualification applies only to fitting and evaluation. The actor retains all measured E2 edges.
- The C1/U3 comparator retains its separately reproduced seven-case result, 7,979/8,372 and 884/885 on s1391. Its landmark never enters V16.2 actor inference.

### 1.5 Files

`reproduction/`, `reproduction_lock.json`, `C1_U3_comparator.json`.

## 2. Signed edge estimates — Does supervised fitting improve measured pair compatibility?

**Criterion.** Compare held estimators on the same E2 edge labels. Use inner fitting partitions for all tuning, confidence selection and calibration.

### 2.1 Method

Use signed offsets `delta_ij = level_j - level_i` over −4 through +4. The archived anatomical coordinate uses −X as the cranial direction. Increasing corrected longitudinal position therefore implies decreasing numerical level. The geometric estimator distributes the V14.1 same, adjacent and distant density scores across the compatible signed classes. Within each of these classes it uses the spacing-normalized expected offset and a Gaussian scale of 0.5 level spacings. The learned estimator uses regularized multinomial logistic regression with the archived geometric pair variables and signed longitudinal, lateral and depth differences. It also uses track agreement, support, semantic confidence, reliability and directional part combinations.

Fit both orientations and average the logits with the reversed counterpart. The reversal maps class `delta` to `-delta`. Fitting labels require at least three qualified points and at least 85% agreement on both level and part. Within each available edge population, give each parent equal weight and balance its observed signed classes. The primary learned estimator reserves 30% of fitted weight for additional measured pairs from the same fitting anatomies. The E2-only sensitivity uses the identical fixed features and original graph pairs. Unsupported signed classes retain finite probability mass. No outer held ownership affects features, weighting or calibration.

Each D28 outer fold uses 21 fitting and seven held anatomies. Three original 14/7 inner partitions evaluate penalties 0.05 and 0.15 and temperatures 0.75, 1, 1.5 and 2 by anatomy-macro NLL. The shared forest cutoff is the smallest tested confidence reaching 90% fitting-side precision for both estimators. All four folds select 0.55. Historical estimates fit only D28 and use parameters derived from the original inner scores.

### 2.2 Setup

The main job is `55226394`, completed in 3 minutes 9 seconds with exit 0 on four CPUs. Outer prediction hashes are sealed for all D28 cases before scoring them. Historical prediction and evaluation follow the D28 decision receipt. The archive stores fitting IDs, inner membership, priors, logistic coefficients, normalization and source hashes.

```bash
runtime=/blue/lampotan/share/vinhnguyen1/cssalt-sonogym-runtime
root=/blue/lampotan/share/vinhnguyen1/cssalt-sonogym/artifacts
out="$root/stage1-model-b-v16-2-20261211"
sbatch --job-name=sg-v162-repro --time=00:10:00 --output="$out/reproduce-%j.log" \
  hpg/jobs/stage1_model_b_v16_2.sbatch "$runtime" "$root" "$out" reproduce
# After reproduction_lock.json is sealed
sbatch --job-name=sg-v162-study --output="$out/study-%j.log" \
  hpg/jobs/stage1_model_b_v16_2.sbatch "$runtime" "$root" "$out" study
# After the study completes
sbatch --job-name=sg-v162-review --cpus-per-task=1 --time=00:15:00 --output="$out/review-%j.log" \
  hpg/jobs/multi_anatomy_stage1_cpu.sbatch "$runtime" \
  experiments/multi_anatomy/stage1_model_b_v16_2/review.py "$root" "$out" review
bash hpg/jobs/multi_anatomy_stage1_cpu.sbatch "$runtime" \
  -m unittest discover -s tests -p 'test_stage1_landmark_v1*.py'
bash hpg/jobs/multi_anatomy_stage1_cpu.sbatch "$runtime" \
  experiments/multi_anatomy/stage1_model_b_v16_2/review.py "$root" "$out" package
```

### 2.3 Results

| D28 E2 estimator | Exact / 973 | Anatomy-macro balanced | Same / 568 | Adjacent / 403 | Distant / 2 | NLL | Confidence-bin ECE |
|---|---:|---:|---:|---:|---:|---:|---:|
| Geometric | 900 (92.50%) | 86.72% | 562 | 338 | 0 | 0.505 | 0.294 |
| Learned, additional fitting pairs | 956 (98.25%) | 96.35% | 561 | 395 | 0 | 0.144 | 0.069 |
| Learned, E2-only fitting diagnostic | 957 (98.36%) | 96.75% | 561 | 396 | 0 | 0.097 | 0.032 |

**Verdict.** Learning improves signed local prediction on the qualified domain. The primary gain is within tracks, 370/377 versus 314/377. Geometric and learned both score 586/596 for cross-track or uncertain-track edges. Distant exact support remains too sparse to conclude improvement.

### 2.4 Reading it

- At the frozen 0.55 cutoff geometry retains 691/973 qualified edges at 680/691 exact. The learned estimator retains 965/973 at 949/965 exact.
- Learned median maximum probability is 0.934 on qualified and 0.803 on the 2,137 unqualified edges. E2-only fitting raises these medians to 0.973 and 0.896. The latter probabilities cannot be verified against qualified ownership.
- Exact geometric versus primary learned counts are 154 versus 164 out of 172 calibration edges and 359 versus 390 out of 415 retrospective edges. The E2-only counts are 166 and 390.
- Primary logistic heads use penalty 0.05 and temperature 0.75 in every fold. Additional fitting pairs provide class support but give no D28 gain over E2-only training. The estimator used for actor R2–R4 stays fixed.

### 2.5 Files

`actor/*/fitting.json`, `actor/*/seal.json`, `evaluation/`, `relations.csv`, `confusion.csv`, `confidence.csv`.

## 3. Relative decoding and absolute localization — Does edge accuracy survive graph reasoning?

**Criterion.** Compare the common forest and bounded global decoder on identical measured topology. Distinguish agreement on qualified edges, useful component grouping, and absolute anchoring.

### 3.1 Method

The forest adds high-confidence edges in deterministic order. It rejects inconsistent cycles, spans longer than four steps and clear same-track inversions across 0.65 fitting spacings. Multiple clusters can share a slot. Each component retains its own unknown translation and skips missing levels where supported.

R3 uses the V16.0 MILP with five relative slots or unresolved, weighted log-probability costs, fragment and degree normalization, reliability-weighted unresolved penalties and a soft same-track ordering penalty. HiGHS receives 30 seconds per anatomy, one thread and at most 24 relative hypotheses, including local alternatives. Each solution must pass the independent structural checks. If no independently admissible MILP-derived hypothesis remains, the already admissible learned forest can be emitted. Missing incumbents now return an explicit empty solution with absent value. No dummy relative assignment reaches candidate generation.

Use the frozen V16.0 legal L1–L5 translations, measured Sacrum residuals and anchor margin. The R1–R3 standalone maps commit individually preferred legal translations and abstain on unresolved components. R4 candidates may retain additional admissible translations across the shared measured anchor inventory. For diagnostics, score the best legal translation of each predicted component using evaluator point counts. A candidate component that already occupies five slots has only one legal translation, even in this diagnostic.

### 3.2 Setup

See §2.2. The solver retains the V16.0 30-second budget, 24-relative-hypothesis cap, 0.001 probability floor, 0.5 ordering cost and 3.0 unresolved cost. R4 ranks only graph hypotheses represented as ordinary cluster assignments with measured evidence.

### 3.3 Results

| D28 relative map | Covered qualified edges | Exact qualified edges | Cross-level edges covered | Components | Unresolved nodes | Correct with ideal translations | Correct with measured Sacrum |
|---|---:|---:|---:|---:|---:|---:|---:|
| R1 geometric forest | 882/973 | 840/973 | 338/405 | 128 | 186/1,285 | 26,904 | 22,940 |
| R2 learned forest | 955/973 | 919/973 | 388/405 | 55 | 7/1,285 | 24,472 | 23,183 |
| R3 global with admissible fallback | 955/973 | 923/973 | 388/405 | 52 | 6/1,285 | 24,712 | 23,423 |
| Perfect relative oracle | 973/973 | 973/973 | 405/405 | 30 | 751/1,285 | 32,779 | 31,530 |

**Verdict.** The learned forest preserves more qualified pair agreements, but component-level utility decreases when it joins more nodes and restricts feasible absolute translations. On the final R3 groups, ideal translations leave an 8,067-point gap to the E2 oracle with ideal translations. Measured Sacrum causes a further 1,289-point net loss relative to ideal translations of the same R3 groups.

### 3.4 Reading it

- All 44 MILPs return certified optima within the budget. The independent structural check rejects every principal incumbent. Four cases use admissible MILP-derived alternatives, including three on D28. The other 40 use the independently decoded learned forest. The observed limitation is a mismatch between the soft objective and the hard check, which additional solve time would not fix.
- D28 solves total 55.2 seconds, with a maximum of 8.49 seconds. Certified gaps are at numerical tolerance. The D28 R3 gain over R2 is +240 correct points with the same assigned count. It does not establish a gain for the unmodified MILP optima.
- On D28 R3 exactly preserves 40/51 qualified edges near same-track fragments, 599/631 in incomplete tracks and 343/377 within-track edges overall. It loses 33 of A1's correct qualified relative relations, versus 37 for R2 and 102 for R1.
- For s1391 the learned decoder keeps every qualified edge correct. It connects those clusters to a 29-node component spanning five slots. The qualified nodes require translation 2, while only translation 1 is legal and it fails the measured anchor residual. The graph produces no retained candidate on this case. This identifies component feasibility as an earlier failure than absolute-anchor selection.
- E2 perfect relations with measured Sacrum use only evaluator-qualified links. The measured actor's connected components include other nodes, so its assigned coverage and point denominator must be read separately from the oracle.

### 3.5 Files

`relative_grouping.csv`, `solvers.csv`, per-case relative and absolute candidate receipts under `actor/`, and `evaluated_maps/`.

## 4. Actor output and decision — Can frozen S2 use the graph safely?

**Criterion.** R4 requires ≥30,524/34,023 correct on D28, net +171, gains on at least two anatomies, at least 99% retained A1-correct labels, at most 303 damaged, no case newly below 20% and the four original engineering thresholds. Official R2/G0 replacement is checked independently.

### 4.1 Method

| Arm | Measured actor method |
|---|---|
| V162-R0 | Exact archived A1 |
| V162-R1 | Geometric signed edge estimates, deterministic forest and measured Sacrum |
| V162-R2 | Learned signed edge estimates, the same forest and measured Sacrum |
| V162-R3 | Learned signed estimates, bounded global inference with independently admissible fallback and measured Sacrum |
| V162-R4 | R3 candidates joined to the original A1 pool, frozen S2 and propagation with exact A1 fallback |

Use exact raw assignment keys for deduplication and recompute the common nine S2 features jointly for old and new candidates. The archived head normalization and coefficients, rank function, confidence scale and cautious propagation remain frozen. A new graph candidate must outrank the archived decision by the existing margin. Inconclusive comparisons, highest-ranked archived candidates and absent proposals emit exact A1. The broader frozen V15.5 pool appears only in the evaluator ceiling.

### 4.2 Setup

See §2.2. Score on the original measured vertex order and the fixed qualification masks. Use 2,000 paired anatomy bootstrap replicates and seed 61. A newly catastrophic case drops below the inherited 20% accuracy threshold from a baseline at or above that threshold.

### 4.3 Results

| Arm | D28 / 34,023 | Calibration / 6,268 | Retrospective / 14,083 | D28 gained | D28 damaged | D28 preserved |
|---|---:|---:|---:|---:|---:|---:|
| R0 | 30,353 | 5,928 | 11,609 | 0 | 0 | 30,353 |
| R1 | 22,940 | 4,302 | 5,889 | 327 | 7,740 | 22,613 |
| R2 | 23,183 | 6,061 | 10,906 | 1,333 | 8,503 | 21,850 |
| R3 | 23,423 | 6,061 | 10,906 | 1,335 | 8,265 | 22,088 |
| R4 | 30,396 | 6,061 | 11,454 | 1,014 | 971 | 29,382 |

| D28 metric | R0 | R4 |
|---|---:|---:|
| Overall accuracy | 89.21% | 89.34% |
| Assigned-only accuracy | 93.20% | 92.70% |
| Assignment coverage | 95.72% | 96.38% |
| Anatomy-macro accuracy | 88.64% | 88.64% |
| Correct part and level | 30,106 | 30,236 |
| Strict / high-coverage numbered instances | 468 / 455 | 469 / 457 |
| Correct eligible L5 starts | 25/28 | 25/28 |
| Systematic shifts | 1/28 | 2/28 |
| Worst / median | 0.00% / 97.20% | 0.00% / 97.65% |
| Completed pool ceiling | 31,937 | 32,012 |
| Completed ceiling after adding to the frozen V15.5 union | 32,438 | 32,513 |
| Ranking regret against its own pool | 1,584 | 1,616 |

**Verdict.** R4 fails net improvement and preservation. It preserves 29,382/30,353 A1-correct points (96.80%). The paired point-micro difference is +0.13 percentage points with a 95% interval of [−1.60, +1.67]. R4 improves eight D28 anatomies and meets the engineering thresholds with no newly catastrophic case. It accepts 15 D28 graph replacements and returns exact A1 in 13. R4 damages 1,341/28,358 points previously correct under official R2/G0.

The additional measured actor candidates add only 75 points to the diagnostic union ceiling, compared with +254 from the E2 measured-anchor oracle. S2 leaves 1,616 points of regret within its admitted pool. Both candidate generation and selection remain limiting.

### 4.4 Reading it

| Case | A1 / qualified | R3 ideal translation | R3 measured | R4 | Earliest measurable bottleneck |
|---|---:|---:|---:|---:|---|
| s1391 | 0/885 | 0 | 0 | 0 | Component spans five slots from mixed-support links, so the correct shift is illegal even though all 16 qualified edge offsets are exact. Separate C1/U3 stays 884. |
| s1372 | 104/1,168 | 116 | 116 | 116 | 15/24 signed offsets correct. Predicted relative grouping is far below the 886-point E2 oracle. |
| s1233 | 770/1,443 | 763 | 763 | 763 | 32/46 signed offsets correct. A consistent measured grouping remains below the 1,209-point perfect-relations ceiling. |
| s1405 | 763/1,436 | 536 | 536 | 536 | 26/32 signed offsets correct and one component has no legal measured start. S2 accepts the lower-utility assignment, gains 536 and damages all 763 previously correct labels. |
| s1123 | 368/1,125 | 368 | 368 | 368 | 17/17 qualified edge predictions are exact, but only 15 survive as exact relative assignments. Grouping leaves a 739-point gap to the 1,107-point E2 ideal oracle. The unchanged aggregate hides 199 gained and 199 damaged. |
| s0727 | 548/765 | 5 | 0 | 548 | V16.1 measured only 318/739 geometrically visible bins. Even the qualified-relation E2 oracle attains 444. The predicted spans make the loss worse and A1 fallback prevents a regression. |
| s1395 | 673/916 | 754 | 754 | 754 | V16.1 measured 342/598 visible bins. Useful measured support still allows 81 newly correct labels with zero damage, including clusters outside the qualified-relative oracle. |
| s0344 | 1,437/1,462 | 1,160 | 1,160 | 1,160 | All 47 qualified offsets correct. Component span permits a subgroup shift and S2 accepts it. This damages 277 previously correct labels. |
| s1379 | 1,858/1,916 | 1,866 | 1,866 | 1,858 | S2 selects an archived hypothesis. A1 fallback preserves every correct label despite an eight-point graph candidate opportunity. |
| s0519 | 1,088/1,236 | 1,235 | 1,235 | 1,235 | An admissible MILP-derived alternative is selected and recovers 147 points with zero damage. |

- The earliest repeated downstream limitation is **relative component construction and feasibility**. Qualified edge accuracy is high, while mixed-support links and the soft ordering objective create relative assignments that fail the anatomical check or useful absolute translation.
- S2 acceptance is an independent preservation bottleneck. s1405 accounts for 763 of the 971 D28 damaged points. The exact A1 fallback works where its frozen comparison rejects a graph change.
- The evidence supports one next controlled experiment. Put the existing anatomical ordering invariant directly inside the MILP and test whether certified solutions become independently admissible and improve the ideal-translation ceiling, with the same learned probabilities, anchors and S2.
- The research target is 32,322/34,023 D28 correct. The V16.2 oracle ceiling exceeds it, while the actual actor output does not reach it.

### 4.5 Files

`per_anatomy.csv`, `per_cohort.csv`, `paired_bootstrap.json`, `development.json`, `tests.log`, `viewer-verification.log`, `review/viewer/index.html`, and `review/figures/all_44_accuracy.png`.

The CPU regression suite passed 199 tests. Review job `55226910` completed in 35 seconds on one CPU. The existing Chromium workflow verifies that all 44 cases are selectable, measured indices align, evaluator files load only on request, and the new edge, relative-slot, Sacrum and preservation overlays render.

Keep V14.1 A1 as the retained research configuration, R2/G0 as the official method and R2/H0 as the scientific reference. C1/U3 remains experimental. All 44 anatomies have development exposure. Grouped held folds do not establish independent prospective generalization. Clinical validation is `NOT_ESTABLISHED`. Phase 1 remains open and Phase 2 remains outside scope.
