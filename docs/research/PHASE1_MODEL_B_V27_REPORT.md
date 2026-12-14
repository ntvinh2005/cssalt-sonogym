# Phase 1 Model B V27 — Robust joint anatomical generation and selection

V27 expands the candidate inventories of V25.1/S1 and one fitting-selected capacity control on A2 geometry. Both use frozen models. The scientific target is strictly above 90% native numbering on every anatomy.

## Result

V27's primary structural search adds 1,148 candidate-oracle points and raises the weakest candidate oracle from 13.94% to 51.49%. Emission adds five native correct points and one fixed lumbar bin across all 44 cases. Worst-case emitted accuracy remains 0%, lower-quartile accuracy remains 50.74%, and 30/44 cases strictly exceed 90%.

**Decision.** Keep the expanded search as a research generation component. Keep Model A V3 A2, E0 and official R2/G0 in their current roles. G2 and G3 are ineligible. No V27 pipeline clears the predeclared promotion criteria.

## 1. Reproduction and feasibility — where is the remaining capacity?

`stage1_landmark_v27_evaluate.prepare` locks dependency receipts and the measured protocol. `baseline_case` computes feasibility on the frozen graphs.

**Criterion.** Reproduce all 44 original output, candidate-oracle, cluster-oracle and fixed-domain counts for each active representation. Determine whether the new hard constraints remove otherwise correct assignments.

### 1.0 Quantities

| Quantity | Definition |
|---|---|
| Native | Correct vertebral level on original qualified measured lumbar points |
| Fixed full and lumbar | Correct part, level and side on archived physical bins |
| Above 90% | Strict integer test `10 * correct > 9 * denominator` |
| Tail | Mean accuracy of the lowest `ceil(n / 4)` anatomies |
| Cluster oracle | Maximum qualified native correctness over one level per measured cluster |
| Candidate oracle | Native correctness of the best complete generated map |
| Structural ceiling | Best native assignment under V27's hard precedence and minimum assigned support |
| Preservation | Previously correct full or lumbar bins preserved on shared measured support |
| Catastrophe | Crossing from at least 20% to below 20%, reported separately for native and fixed lumbar |

### 1.1 Method

- Read V25.1/D1 as the primary held G0, including its original geometry, measured membership, graph, signed probabilities and P2.
- Choose between E4/S1 and J-Long/S1 on V26 inner scenes comparable under J-Long's inherited dependencies. Count each anatomy once. Reuse the chosen E4/S1 CPU artifacts, including their sealed independent actor. Previously measured differences between CPU and GPU arrays are preserved in the source receipts. Each V27 end-to-end contrast is paired within a single represented cloud.
- V18's ideal relative/grouping controls use its qualified ownership subset and its archived ordering. The measured-anchor version admits absolute starts against one measured Sacrum hypothesis. The ideal absolute version uses ideal ownership on the qualifying groups. The exact V27 feasibility oracle uses full qualified ownership histograms and the new hard constraints. This upper bound is evaluator-only.
- The V25.1 route uses E4 on folds 1 and 2. E4's inherited A exposure overlaps outer-held cases on folds 0, 1 and 2 by one, three and two cases. Archived J-Long also has D28 overlap. E3 is the compatible V17 neural route across all four folds. The V27 principal and capacity contrasts preserve their registered checkpoint exposures. The frozen relative and S2 heads directly exclude the outer-held sets. Their inherited archived J-Long and Model A dependencies remain in `lineage.json`. No new training or cross-representation map selection takes place.

### 1.2 Setup

| Input | Resolved location |
|---|---|
| Base source | `3894c8df949df3c28b968e9143291a9204a3cd30` |
| `ROOT` | `/blue/lampotan/share/vinhnguyen1/cssalt-sonogym/artifacts` |
| `OUT` | `/orange/lampotan/shared/vinhnguyen1/sonogym-v27` |
| Primary | `$OUT/../sonogym-v25-1/actor/D1` |
| Capacity screen and CPU comparator | `$OUT/../sonogym-v26/{reassess,held,lineage.json}` |
| Physical references | `$ROOT/stage1-model-b-v17-20261211/evaluation` |
| Signed relationship head | `$ROOT/stage1-model-b-v16-2-20261211/actor/<stage>/fitting.json` |
| Protocol | `experiments/multi_anatomy/stage1_model_b_v27/protocol.json` |

```bash
python -m workflows.multi_anatomy.stage1_landmark_v27_evaluate "$ROOT" "$OUT" prepare
python -m workflows.multi_anatomy.stage1_landmark_v27 "$ROOT" "$OUT" baseline --workers 8 --shard "$SHARD"
```

The first baseline job `55635598` stopped at a nested spacing-field lookup. The corrected baseline job `55635651_0–7` evaluated all 44 anatomies for both representations.

### 1.3 Results

| All-44 matched representation | Actual | Existing candidate oracle | Ideal relative + measured anchor | Ideal relative + ideal anchor | Structural ceiling | Cluster oracle |
|---|---:|---:|---:|---:|---:|---:|
| V25.1/S1 | 47,893 | 51,599 | 50,513 | 53,517 | 54,441 | 54,441 |
| E4/S1 | 45,761 | 51,823 | 51,082 | 53,939 | 54,684 | 54,684 |
| V25.1/S1 cases above 90% | 30/44 | 32/44 | 35/44 | 37/44 | 37/44 | 37/44 |
| E4/S1 cases above 90% | 28/44 | 34/44 | 38/44 | 40/44 | 43/44 | 43/44 |

The native denominator is 56,717. E4 and J-Long reach 98.201% and 98.162% fitting-side macro cluster accuracy across six unique eligible anatomies and seven routes.

**Verdict.** All original outcomes reproduced. All 88 exact structural oracles certified and retain the cluster ceiling. The V18 ideal controls use a restricted set of qualified grouping nodes and can score below the original pool.

### 1.4 Reading it

- Seven primary cases and one E4 case remain representation-limited at the strict target.
- The primary s1123 ideal result is 0 with the provisioned measured anchors and 1,184 / 1,277 when absolute identity is ideal.
- E4's s1372 hard-constraint oracle reaches 1,130 / 1,206 with 531 already available in the original pool.
- The primary s1391 original candidate oracle is 891 / 919, compared with 2 emitted correct points.

### 1.5 Files

| File | Contents |
|---|---|
| `baseline/<model>/<fold>/<sid>.json` | Ranks, fallback, offset histograms, anchors and per-case feasibility certificates |
| `lineage.json`, `capacity.json`, `protocol_lock.json` | Split, checkpoint and protocol receipts |

## 2. Joint generation and fitting evidence — can measured evidence order the hypotheses?

`stage1_landmark_v27` uses the H2/H3 node MILP, frozen E2 likelihoods, joint Model C associations and unchanged S2/P2.

**Criterion.** Preserve all original candidate maps. Start with four solves per case. Permit six only if the additional solves improve fitted candidate availability on at least two distinct anatomies in the eligible fitting partition. A new selector requires a positive lower 95% paired discrimination bound over S2 on at least six informative fitting anatomies and a split-compatible nested ranking archive.

### 2.1 Method

- Choose one absolute state L1–L5 or unresolved per measured cluster. Use original E2 relationship costs including cross-track edges. Cap each resolved edge at its H3 uncertainty-based dropping cost. Widely separated same-track clusters get direct precedence when their longitudinal IQRs are disjoint and the gap is at least 1.5 fitted spacings. Segmented fragments, same vertebra, skipped levels and unresolved nodes stay eligible. Require at least two assigned nodes, or one for a single-node graph.
- Solve for up to two measured anchor hypotheses, a corroborated V23 L5/S1 association when available, and a null condition within the bounded candidate budget. A robust standardized Sacrum residual is normalized over node support with a total budget of 1 nat. A landmark uses at most 0.5 nat from that budget, divided over its measured anatomical group. Evaluate a one-spacing cranial shift of the paired observations as a wrong-gap proxy. Historical and fitting cases use no landmark route.
- Each solve has a four-second limit with feasible time-limited incumbents and recorded optimality bounds. Exclude previous support and resolved E2 signed-offset patterns, including uniform translations of those patterns. Run the original cautious completion, verify hard precedence again and deduplicate completed point-label maps.
- Recover the original raw provenance, S2 geometry features and rank features, then require exact old rank order and P2 output plus an absolute score tolerance of `1e-8`. Recompute S2's pool-dependent feature on the union. Use P2 unchanged with the generated family distinct, keeping the original measured fallback for incompatibilities.
- Rank diagnostic fitting pairs within anatomy. Retain pairs with at least two native percentage points of utility separation. Comparable support requires 95% measured-point Jaccard overlap. Weight each distinct anatomy equally and resample it 10,000 times with seed 61. Train no selector without disjoint fitting and validation inventories. The archived relation and S2 heads were fit on the outer fitting split and include the present inner cases. Other outer fits include the held anatomies of the current fold.

### 2.2 Setup

Six trials were evaluated, once, on 16 sealed fitting routes comprising 14 unique anatomies. Each fold's extension gate uses only its own four fitting-side validation scenes. Historical budgets use only the same D28 fitting study.

```bash
python -m workflows.multi_anatomy.stage1_landmark_v27 "$ROOT" "$OUT" fitting --workers 8 --shard "$SHARD"
python -m workflows.multi_anatomy.stage1_landmark_v27_evaluate "$ROOT" "$OUT" fitting --workers 8 --shard "$SHARD"
python -m workflows.multi_anatomy.stage1_landmark_v27_evaluate "$ROOT" "$OUT" lock-method
```

Solver job `55636202` wrote all 32 sealed actor receipts. Earlier job `55636141` failed while indexing a caudal level by cluster ID. The scoring portion of `55636202` hit a missing evaluator import after writing actors. Score-only job `55636480` recovered all receipts, and job `55636726` locked the method. A non-NumPy test fixture was corrected and regression job `55637060` passed.

### 2.3 Results

| Fitting representation | Existing candidate oracle | Four solves | Six solves | Improved routes | Native emitted change |
|---|---:|---:|---:|---:|---:|
| Selected/S1 | 19,029 | 19,826 | 19,826 | 4/16 | 0 |
| E4/S1 | 18,956 | 19,673 | 19,673 | 2/16 | 0 |

On primary comparable-support pairs, S2 has 70.91% preference accuracy across 1,495 paired decisions in 14 anatomies. Cross-track evidence reaches 61.73%, signed edges 56.05%, support 45.30% and measured Sacrum compatibility 58.64%. Relative to S2 the paired 95% interval for cross-track evidence is −26.09 to +8.97 percentage points. On 1,541 severe comparisons across 13 anatomies S2 reaches 73.08%. Its threshold contrast AUROC on qualifying pairs is 0.771. Fitting has zero eligible Model C pairs. No evidence family clears the locked incremental gate.

**Verdict.** Four solves were locked for every fold and the historical route. The extra budget contributes no fitting oracle gain. G2 and G3 are ineligible because neither measured incremental discrimination nor split-compatible nested training support is adequate.

### 2.4 Reading it

- Paired evidence comparisons use reference correctness only inside the evaluator.
- The novel search changes candidate availability before ranking. P2 is a separate stage.

### 2.5 Files

| File | Contents |
|---|---|
| `fitting/actor/`, `fitting/evaluator/` | Frozen evidence, paired utility measurements, solver bounds and provenance |
| `method_lock.json` | Fitting evidence, budget rule and selector eligibility |

## 3. Held evaluation — how much capacity survives ranking and acceptance?

`stage1_landmark_v27_evaluate.summarize` evaluates the end-to-end output and pooled, macro, median, worst and lower-quartile accuracy.

**Criterion.** Improve pooled, macro, worst and lower-quartile native accuracy and increase the all-44 count strictly above 90%. Require a positive lower paired macro bound, zero new 90% threshold failures and zero native or fixed lumbar catastrophes. Require at least 25 additional D28 fixed lumbar bins with a positive lower paired bound, at least 99% preservation in both fixed domains and no historical native or fixed regression. Protect selected anchors with zero losses and at most 2 mm increase in error. Report separately against G0, R2 and E0. The official R2/G0 protocol remains separate.

### 3.1 Method

G0 uses the archived generation and selector. G1 uses original plus new generation and unchanged selection. Report the S2 top and emitted P2 maps independently. E0 has a different native reconstruction and uses aligned fixed physical support for preservation comparisons. Oracle gaps locate the earliest observed limitation but do not isolate a causal mechanism.

### 3.2 Setup

D28, calibration and retrospective native denominators are 35,401, 6,519 and 14,797. Fixed full denominators are 51,113, 8,190 and 23,485. Fixed lumbar denominators are 17,592, 2,998 and 7,548.

```bash
python -m workflows.multi_anatomy.stage1_landmark_v27 "$ROOT" "$OUT" held --workers 12 --shard "$SHARD"
python -m workflows.multi_anatomy.stage1_landmark_v27_evaluate "$ROOT" "$OUT" held --workers 12 --shard "$SHARD"
python -m workflows.multi_anatomy.stage1_landmark_v27_evaluate "$ROOT" "$OUT" summary
```

### 3.3 Results

Held array `55642841_0–11` took 6:23 wall time on at most four CPUs. It and aggregate job `55642855` completed. The 44-case run was restarted at the verified locked method after Slurm rejected an aged dependency. The corrected regression job passed before the held array started.

| Representation / arm | Native pooled | Macro | Median | Worst | Tail | Above 90% | Below 20% | Candidate oracle | Candidate above 90% |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| V25.1/S1 G0 | 47,893/56,717 (84.442%) | 84.724% | 95.547% | 0.000% | 50.741% | 30/44 | 4 | 51,599/56,717 | 32/44 |
| V25.1/S1 G1 | 47,898/56,717 (84.451%) | 84.732% | 95.547% | 0.000% | 50.741% | 30/44 | 4 | 52,747/56,717 | 33/44 |
| E4/S1 G0 | 45,761/56,717 (80.683%) | 81.796% | 94.289% | 0.000% | 40.438% | 28/44 | 5 | 51,823/56,717 | 34/44 |
| E4/S1 G1 | 45,763/56,717 (80.687%) | 81.799% | 94.289% | 0.000% | 40.438% | 28/44 | 5 | 51,849/56,717 | 34/44 |
| R2 | 46,939/56,717 (82.760%) | 83.369% | 94.584% | 0.000% | 47.837% | 30/44 | 4 | 51,044/56,717 | 34/44 |
| E0 | 48,065/54,147 (88.768%) | 88.054% | 97.220% | 0.000% | 58.764% | 35/44 | 2 | 50,495/54,147 | 37/44 |


| Representation / arm | D28 native / full / lumbar | Calibration native / full / lumbar | Retrospective native / full / lumbar |
|---|---:|---:|---:|
| V25.1/S1 G0 | 29,064 / 44,086 / 11,645 | 6,168 / 7,445 / 2,314 | 12,661 / 20,920 / 5,316 |
| V25.1/S1 G1 | 29,064 / 44,086 / 11,645 | 6,168 / 7,445 / 2,314 | 12,666 / 20,921 / 5,317 |
| E4/S1 G0 | 28,432 / 43,674 / 11,286 | 6,348 / 7,197 / 2,105 | 10,981 / 20,103 / 4,663 |
| E4/S1 G1 | 28,432 / 43,674 / 11,286 | 6,348 / 7,197 / 2,105 | 10,983 / 20,104 / 4,664 |


The primary pool increases from 1,150 to 1,304 distinct case maps. E4 increases from 1,143 to 1,294. All 352 joint solves return an incumbent. HiGHS certifies 92/176 primary and 76/176 E4 trials. The summed per-scene actor times are 610 s and 663 s. S2 score, rank and original P2 compatibility pass on all 88 routes. Completed map deduplication retains all original maps.

| All-44 representation | Representation gap | G0 → G1 generation gap | G0 → G1 selection gap | G0 → G1 S2-top native | G0 → G1 emitted native |
|---|---:|---:|---:|---:|---:|
| V25.1/S1 | 2,276 | 2,842 → 1,694 | 3,706 → 4,849 | 45,706 → 43,923 | 47,893 → 47,898 |
| E4/S1 | 2,033 | 2,861 → 2,835 | 6,062 → 6,086 | 47,612 → 46,371 | 45,761 → 45,763 |

Primary candidate macro rises from 91.05% to 93.09%, candidate worst from 13.94% to 51.49%. E4 candidate macro rises from 91.49% to 91.54% and candidate worst remains 38.84%. E4's capacity still adds one high-capacity control, with a ceiling above 90% on 43/44. The primary gains 1,099 candidate points in D28 and 49 in retrospective. E4 gains 24 in D28 and two in retrospective.

Primary shared preservation against its own G0 is 72,450/72,451 full (99.999%) and 19,274/19,275 lumbar (99.995%). It gains two correct fixed labels and damages one in both scopes. E4 retains every previously correct shared label and gains one in both scopes. Neither creates a new native or fixed lumbar catastrophe against its own G0 or drops a previously successful anatomy below 90%. Selected-anchor losses are zero and the largest increase in selected anchor error is 0 mm for both. Primary G1 preserves 98.845% of R2 and 86.980% of E0 lumbar shared support. Against E0, the primary's fixed lumbar count is 403 lower. Existing E0-to-primary fixed catastrophes on s1123 and s1379 persist.

The primary paired all-44 native macro gain has a 95% interval of 0 to +0.023 percentage points. All new native correct points occur on s0912 (+4) and s1383 (+1). Fixed lumbar gains net one on s1383. E4 gains two native points and one fixed lumbar bin on s0912. There is no D28 emitted gain. The Model C association provides a usable hypothesis in 16/28 primary and 17/28 E4 D28 cases. The one-spacing wrong-gap proxy passes local association in two cases per representation, so local corroboration alone is insufficient. On 489 primary held matched pairs from 16 cases with usable landmark evidence, preference is 73.84% versus 71.77% for paired S2, with a difference interval of −11.80 to +15.80 percentage points.

### Difficult anatomy transitions

Each row follows native cluster capacity, candidate availability, S2 top and P2. Solver receipts include selected IDs, relative-edge correctness, candidate provenance, no-good trials and fallback reasons.

| Primary V25.1/S1 | Qualified | Cluster | G0 → G1 candidate oracle | G0 → G1 S2 top | G0 → G1 emitted |
|---|---:|---:|---:|---:|---:|
| s1372 | 1,206 | 1,039 | 621 → 621 | 2 → 2 | 2 → 2 |
| s1391 | 919 | 893 | 891 → 891 | 2 → 2 | 2 → 2 |
| s1123 | 1,277 | 1,193 | 178 → 1,172 | 15 → 15 | 0 → 0 |
| s1233 | 1,539 | 1,345 | 1,198 → 1,198 | 658 → 658 | 1,198 → 1,198 |
| s1405 | 1,492 | 1,342 | 1,075 → 1,075 | 805 → 805 | 805 → 805 |
| s0762 | 1,669 | 1,591 | 1,364 → 1,364 | 1,364 → 247 | 1,364 → 1,364 |
| s1395 | 960 | 843 | 809 → 809 | 734 → 734 | 809 → 809 |
| s1379 | 1,992 | 1,944 | 1,629 → 1,705 | 208 → 208 | 208 → 208 |
| s1029 | 578 | 558 | 558 → 558 | 555 → 555 | 555 → 555 |
| s0344 | 1,519 | 1,513 | 1,500 → 1,500 | 559 → 559 | 1,500 → 1,500 |


- **s1123:** New structural candidate 37 reaches 1,172 / 1,277 (91.78%), up from 178, but S2 ranks it 20th. The S2 top emits only 15 correct if accepted and P2 preserves A1's zero. The success of joint generation is specific to the primary representation in this comparison. E4's oracle remains 496.
- **s1391:** Candidate 5 reaches 891 / 919. It is eighth under primary S2 and seventh under E4 S2, with both emitted results at 2. The failure occurs after candidate generation.
- **s1372:** The primary ceiling itself is below the target. E4 has 1,130 / 1,206 structurally correctable points, yet generation still reaches only 531 and P2 emits 14. Ideal grouping with a measured anchor accounts for 1,112 points in the E4 evaluator-only control.
- **s1379:** Primary search raises the candidate ceiling by 76 and neither ranking nor emission gains. For E4, S2's best map has 1,942 / 1,992 correct points, and P2 emits only 2. This case distinguishes an acceptance bottleneck from missing candidates.
- **s1233, s1405, s1395:** The primary cluster ceilings are below 90%. s1233 retains its published 1,198-point recovery. E4 clears the representation threshold for s1233 and s1395 while its candidate ceilings stop at 916 and 859.
- **s0762:** Primary S2 top drops from 1,364 to 247 under expansion. Frozen P2 preserves the original 1,364. Candidate availability remains below the target on both representations.
- **s1029 and s0344:** Primary emitted scores stay at 555 and 1,500. P2 keeps the primary s0344 successful map while E4's s0344 remains at 137.

The frozen primary also has representation-limited s0727, s0928 and s1374. E4's remaining representation-limited case is s1374. E4's and J-Long's inherited training routes preclude an independent D28 generalization claim. J-Long/S1 and JointTarget/S1 metrics remain published frozen controls alongside R2 and E0.

**Verdict.** Candidate generation improves under the locked test. End-to-end advancement fails on D28 efficacy, lower-tail accuracy, the number above threshold and the paired improvement criterion. No selector passed the evidence and eligibility gate. Retain the generation study separately from the final pipeline decision.


### 3.4 Reading it

- Report representation, generation, selection and pipeline promotion as distinct decisions.
- All 44 anatomies are development-exposed. Clinical validation remains `NOT_ESTABLISHED`.

### 3.5 Files

| File | Contents |
|---|---|
| [Per-anatomy CSV](PHASE1_MODEL_B_V27_PER_ANATOMY.csv), [per-cohort CSV](PHASE1_MODEL_B_V27_PER_COHORT.csv) | Accuracy, thresholds, oracle gaps and preservation |
| [Evidence comparisons](PHASE1_MODEL_B_V27_EVIDENCE.csv), [decisions](PHASE1_MODEL_B_V27_ADVANCEMENT.json) | Paired preference gate and promotion decisions |
| [Solver receipts](PHASE1_MODEL_B_V27_SOLVER_RECEIPTS.csv) | All 352 held solve statuses, bounds, timings, admission and measured-input lineage |
| [Frozen controls](PHASE1_MODEL_B_V27_FROZEN_CONTROLS.csv) | E0, R2, V25.1/S1, E4/S1, J-Long/S1 and JointTarget/S1 by anatomy |
| [Primary heatmap](PHASE1_MODEL_B_V27_HEATMAP_PRIMARY.png), [E4 heatmap](PHASE1_MODEL_B_V27_HEATMAP_E4.png) | Actual, candidate, cluster, change and strict 90% status by anatomy |

## 4. Verification — can the review display the exact measured graph and emitted maps?

`stage1_landmark_v27_review` adds G0/G1, S2 top and bounded candidate preview options to the existing Pipeline Replay.

**Criterion.** Preserve measured geometry, acquisition, B-mode calibration, and arm-local graph and candidate metadata. Verify 44 case entries and independent evaluator loading. Package the review with CRC and SHA-256 verification.

### 4.1 Method

Use matching A2 vertices for all new graph and candidate layers. Show eligible structured Model C margin coordinates and Sacrum evidence. Keep evaluator-only candidate utility in references and receipts.

### 4.2 Setup

```bash
sbatch hpg/jobs/stage1_model_b_v27.sbatch "$RUNTIME" "$ROOT" "$OUT" tests
sbatch hpg/jobs/stage1_model_b_v27.sbatch "$RUNTIME" "$ROOT" "$OUT" viewer
sbatch hpg/jobs/stage1_model_b_v27.sbatch "$RUNTIME" "$ROOT" "$OUT" package
```

`RUNTIME=/blue/lampotan/share/vinhnguyen1/cssalt-sonogym-runtime`. Open `viewer/index.html`.

### 4.3 Results

The final regression job `55637060` passed 454 tests. The export and Chromium job `55642856` passed in 3:09, covering all 176 V27 graph views over the 44 original cases, measured vertex IDs, P2 and S2 map inspection and separate evaluator requests. Static checks covered 44 exact final clouds and 37,405 frame slots. Calibrated Scan checks covered five recorded cases, native atlas pixel equality, native and trapezoid modes, physical ticks, desktop and mobile rendering and playback. Both all-anatomy heatmaps are included.

The review archive is `/orange/lampotan/shared/vinhnguyen1/sonogym-v27/MODEL_B_V27_ROBUST_JOINT_REASONING_REVIEW.zip`. Its sibling `.zip.sha256` records the package digest. The packaging program verifies each ZIP entry's CRC and independently recomputes SHA-256 of the final file. The run retains its hashed Orange checkout for exact replay, including one evaluator blank-line formatting difference from the publication copy.

**Verdict.** The scientific receipts, actor/evaluator separation and all measured viewer payloads passed the specified regression and browser checks.

### 4.4 Reading it

- A2 reconstruction, E0 champion and R2/G0 retain their present status.
- Phase 1 remains open.

### 4.5 Files

| File | Contents |
|---|---|
| `MODEL_B_V27_ROBUST_JOINT_REASONING_REVIEW.zip` | Viewer, actor and evaluator receipts, report and manifests |
| `review/manifest.json`, `verification/browser-audit.json` | Vertex and browser verification |
| [Slurm receipts](PHASE1_MODEL_B_V27_JOBS.psv) | Job identifiers, recovery history, durations and exit states |
