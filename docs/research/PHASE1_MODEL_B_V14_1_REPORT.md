# Phase 1 Model B V14.1

This ablation tests alternative measured Sacrum regions and learned vertebral relations in the existing J-Long/S2 numbering path. J-Long weights, Model A, G0 memberships, measurements and original vertex indices are frozen.

## Result

**Decision: retain R2/G0.** A0 reproduces J-Long/S2 at 29,985/34,023 (88.1%) on D28. A1 reaches 30,353/34,023 (89.2%). A2 reaches 29,985/34,023 (88.1%).

## 1. Sacrum evidence

`stage1_landmark_v141` enumerates absolute starts from qualified measured support regions on the original J-Long ordinal alignments.

**Criterion.** Recover a numbering solution using measured evidence and the existing absolute residual limit. A1 isolates the anchor effect.

### 1.1 Method

Retain the existing connected components, continuous width and density runs, and 95th-percentile cranial edge. Group overlapping regions at probabilities 0.65, 0.75 and 0.85. Edges in the same group differ by at most the archived 14 mm stability interval. Require at least two agreeing thresholds and two recorded scan lanes for an alternative. Keep the original result and at most two alternatives, ordered by threshold agreement, lane count and measured support. Edges within 10 mm of a better-supported candidate count once. Correct every actor candidate with the archived S1 bias and uncertainty. Keep the same relative tracks and cached alignments. The evaluator-only reference edge uses the same absolute start enumeration for comparison.

### 1.2 Setup

The sealed J-Long cloud, raw Sacrum probabilities and measured lanes come from V13.9. The s1123 support audit runs before fitting or ranking any modified candidate. Its original raw edge is +42.59 mm and the qualified evaluator edge is −93.87 mm. The 10 mm band around the evaluator edge contains 967, 965 and 962 measured predicted Sacrum points at the three thresholds.

### 1.3 Results

**Verdict: the original estimator discards a stable measured region at the reference edge on s1123.**

| Raw edge mm | Error mm | Points | Scan lanes | Thresholds | Stable |
| --- | --- | --- | --- | --- | --- |
| -93.86 | +0.02 | 310 | 7 | 0.65, 0.75, 0.85 | True |
| -71.19 | +22.68 | 421 | 6 | 0.65, 0.75, 0.85 | True |
| 42.59 | +136.47 | 489 | 5 | 0.65, 0.75, 0.85 | True |
| 15.64 | +109.51 | 250 | 5 | 0.65, 0.75, 0.85 | True |

| s1123 anchor | Edge used, mm | Starts | Raw Oracle | Propagated Oracle |
| --- | --- | --- | --- | --- |
| original, S1 | +24.10 | 0 | 0 | 0 |
| measured alternative, S1 | −112.35 | 11 | 128 | 321 |
| measured alternative, S1 | −89.68 | 17 | 128 | 437 |
| evaluator reference edge | −93.87 | 16 | 128 | 368 |

On D28, 7/28 anatomies have an admitted alternative. A1 selects an alternative on 1/28. On s1123 A1 emits 368 correct points with corrected edge -89.68 mm.

### 1.4 Reading it

- Sacrum-region qualification uses spatial continuity and scan-lane support before the ordinal sequence is considered.
- The actor selects the second measured alternative. Its raw edge is −71.19 mm and S1 shifts it to −89.68 mm. S1 shifts the first alternative, whose raw edge is almost identical to the reference, to −112.35 mm.
- On s1123, A1's selected raw map has zero correct target points. Cautious propagation yields 368 correct and 727 incorrect out of 1,095 assigned. The measured-anchor propagated Oracle reaches 437 correct and the Perfect Oracle reaches 1,111. Most targets on this case remain incorrect after recovering an admissible measured anchor.
- References are used to score the independently generated actor result and the separately recorded Oracle.

### 1.5 Files

| File | Contents |
| --- | --- |
| `s1123_anchor_audit.json` | Measured support inventory and qualified evaluator edge |
| `fold-*/actor/*.json` | Independently supported regions, admitted anchors and frozen actor maps |
| `fold-*/evaluation.json` | Measured and evaluator-only anchor Oracles |

## 2. Anatomical instance relations

`stage1_landmark_v141_relation` learns same-vertebra, adjacent-vertebra and distant-vertebra relations.

**Criterion.** Improve anatomy-macro balanced accuracy over the archived fitted geometric densities on the existing grouped inner-validation partitions. Report original held-fold anatomy performance and preference agreement on matched candidate pairs.

### 2.1 Method

Train multinomial logistic regression with L2 coefficient 0.05. Inputs are normalized longitudinal, lateral and posterior displacement, longitudinal extent and overlap, the existing geometric evidence, part combination, geometric side and measured reliability. Require at least three qualified vertices and at least 85% agreement in both owner and part, using archived owner receipts. Each fitting anatomy contributes equal total weight and each observed relation within that anatomy contributes equally. Normalization and model parameters are fitted inside the split. Absolute identity is absent from the input features.

For A2, blend the same-versus-other relation contrast with the existing bounded geometric compatibility at equal weight in the original alignment search and the existing same-level verification feature. Keep ordering, gap options and search widths. Use the original propagation evidence.

### 2.2 Setup

Use the four V13.9 D28 splits of 21 fitting anatomies and seven held anatomies. Each fitting partition reuses its three archived 14/7 inner splits and fold-specific priors. Enable integration where inner balanced accuracy improves. The historical classifier fits D28 after the development lock with the same fixed method.

### 2.3 Results

**Verdict: learned evidence improves held pair classification and leaves D28 numbering unchanged.**

| Model | Held pairs | Anatomy-macro balanced accuracy | Same recall | Adjacent recall | Distant recall |
| --- | --- | --- | --- | --- | --- |
| geometry | 5142 | 92.5% | 889/913 (97.4%) | 1,708/1,889 (90.4%) | 2,225/2,340 (95.1%) |
| learned | 5142 | 95.0% | 887/913 (97.2%) | 1,755/1,889 (92.9%) | 2,282/2,340 (97.5%) |

Inner held anatomy balanced accuracy is 93.1% for geometry and 95.1% for logistic regression. The identical outer candidate pairs yield 68.8% utility-preference agreement from the old same-level feature and 69.7% from the blended feature across 9,206 comparisons with unequal utility.

### 2.4 Reading it

- Exact relative classes are measured only on clusters with qualified ownership.
- Relation evidence can distinguish grouping mistakes. Absolute numbering also depends on Sacrum and ordinal constraints.
- On s1391 the 884-point candidate stays available but falls from rank 15 to rank 17 under A2. The emitted map remains incorrect despite the average pair accuracy gain.

### 2.5 Files

| File | Contents |
| --- | --- |
| `fold-*/actor_freeze.json` | Outer coefficients, normalization and inner validation evidence |
| `results.json` | Held confusion tables and matched candidate-pair comparison |

## 3. Frozen numbering ablation

**Criterion.** Gain correct points on D28 with at most 1% damage to J-Long's correct labels and meet the four engineering targets. Replacement of R2/G0 also requires the archived R2/G0 accuracy, micro and macro, strict and high-coverage recovery, failure-count and 1% preservation criteria.

### 3.1 Method

Use only A0 (archived J-Long/S2), A1 (alternative anchors), A2 (learned relation) and, conditional on beneficial complementary D28 effects, A3 (both). All arms retain the existing ranker and cautious propagation. After deduplication, compute the competing-start feature for every candidate in the same comparison pool. A replacement must beat the old raw candidate by the frozen confidence margin. If the old candidate wins or the difference is inconclusive, return the exact archived map. Replay A0's raw ranking and emitted cluster levels, then verify the full measured label array and scored domains.

### 3.2 Setup

| Item | Value |
| --- | --- |
| Base commit | `19839ff8870e4fc5901822c7817577d090f10302` |
| Sealed input | `stage1-model-b-v13-9-20261208/J-Long` |
| Evaluation | D28 34,023 points, four calibration anatomies 6,268 points, twelve retrospective anatomies 14,083 points |
| Engineering targets | Overall ≥80%, assigned-only ≥90%, eligible L5 ≥80%, systematic shifts ≤10% |
| Intervals | 10,000 paired anatomy-bootstrap draws, seed 141 |
| Allocation | `anest-dept` with four CPUs. Job `54684604` completed in 67 seconds after actor reuse |
| Reproduction | [Exact commands](../../experiments/multi_anatomy/stage1_model_b_v14_1/REPRODUCE.md) |

### 3.3 Results

**Verdict: A1 improves J-Long with zero lost correct labels on D28. It exceeds the official R2/G0 damage guard.**

| Method | Correct / target | Correct / assigned | Correct part and level | Strict · 75% | L5 | Shifts | Worst · median | Raw selected · raw pool · propagated pool | Perfect | Coverage | Macro | Ranking regret | Correct A0 gained · lost | Correct R2/G0 lost | Paired vs A0 95% interval |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A0 | 29,985/34,023 (88.1%) | 29,985/31,811 (94.3%) | 29,738/34,023 (87.4%) | 465/526 · 453/526 | 25/28 (89.3%) | 2/28 (7.1%) | 0.0% · 97.2% | 29,942 · 31,250 · 31,500 | 33,509 | 93.5% | 87.5% | 1308 | 0 · 0 | 904 | +0.00 pp [+0.00, +0.00] |
| A1 | 30,353/34,023 (89.2%) | 30,353/32,568 (93.2%) | 30,106/34,023 (88.5%) | 468/526 · 455/526 | 25/28 (89.3%) | 1/28 (3.6%) | 0.0% · 97.2% | 29,942 · 31,378 · 31,937 | 33,509 | 95.7% | 88.6% | 1436 | 368 · 0 | 904 | +1.08 pp [+0.00, +3.52] |
| A2 | 29,985/34,023 (88.1%) | 29,985/31,811 (94.3%) | 29,738/34,023 (87.4%) | 465/526 · 453/526 | 25/28 (89.3%) | 2/28 (7.1%) | 0.0% · 97.2% | 29,942 · 31,250 · 31,500 | 33,509 | 93.5% | 87.5% | 1308 | 0 · 0 | 904 | +0.00 pp [+0.00, +0.00] |
| R2/G0 | 28,358/34,023 (83.3%) | 28,358/31,083 (91.2%) | 28,109/34,023 (82.6%) | 443/526 · 427/526 | 23/28 (82.1%) | 3/27 (11.1%) | 0.0% · 97.4% | 28,106 · 30,063 · 30,198 | 33,254 | 91.4% | 80.8% | 1957 | — | — | — |

A3 was gated off because A2 yielded zero D28 gain.

| Anatomy | Cohort | Qualified | A0 | A1 | A2 |
| --- | --- | --- | --- | --- | --- |
| s1123 | D28 | 1125 | 0 / 0 | 368 / 128 | 0 / 0 |
| s1391 | D28 | 885 | 0 / 884 | 0 / 884 | 0 / 884 |
| s0727 | retrospective | 765 | 548 / 548 | 548 / 548 | 548 / 548 |
| s1233 | retrospective | 1443 | 770 / 681 | 770 / 681 | 844 / 681 |
| s1372 | retrospective | 1168 | 104 / 506 | 104 / 506 | 104 / 506 |

Each diagnostic cell gives the final correct count followed by the raw Candidate-Pool Oracle.

### 3.4 Reading it

- Candidate-Pool Oracles compare complete maps at the raw and cautious propagation stages separately.
- A1 meets the J-Long improvement criterion, gains 368 points and preserves every previously correct J-Long label. It reduces systematic shifts from 2/28 to 1/28 and retains 25/28 correct eligible L5 starts. Worst-case accuracy stays at zero because s1391 remains unresolved by this evidence.
- A1 still loses 904/28,358 correct R2/G0 labels across D28, a 3.2% loss inherited from J-Long. The official retention criteria remain unmet.
- Historical cohorts have prior development exposure. Their outcomes follow the D28 lock.

The initial evaluation job `54683983` sealed all D28 actors and stopped when the scorer compared integer dictionary keys directly against archived JSON string keys. The continuation `54684604` canonicalized the scoring receipts and independently verified the original measured label arrays and all scoring domains. The first job logs remain in the ZIP.

| Method | Four calibration anatomies | Twelve retrospective anatomies | Retrospective paired vs A0 |
| --- | --- | --- | --- |
| A0 | 5,928/6,268 (94.6%) | 11,609/14,083 (82.4%) | +0.00 pp [+0.00, +0.00] |
| A1 | 5,928/6,268 (94.6%) | 11,609/14,083 (82.4%) | +0.00 pp [+0.00, +0.00] |
| A2 | 5,928/6,268 (94.6%) | 11,682/14,083 (83.0%) | +0.52 pp [-0.02, +1.58] |
| R2/G0 | 6,014/6,268 (95.9%) | 11,633/14,083 (82.6%) | — |

- On s1233, A2 adds 74 correct points and preserves all 770 previously correct points, including the correct caudal assignments. The raw Candidate-Pool Oracle stays at 681. The improvement occurs after candidate selection and propagation. Across the full retrospective cohort, A2 adds 79 correct points and damages six.
- On s1372, every arm stays at 104 correct, versus 506 in the raw pool and 1,077 under perfect assignment of the frozen memberships. Both candidate availability and selection remain limiting.
- On s0727, every arm stays at 548 correct, versus a 623-point Perfect Oracle out of 765 qualified points. Frozen membership accounts for 142 points of the gap and numbering for the other 75.
- The existing S2 head remained frozen. The learned arm adds no attainable correct points to the D28 raw or propagated pools, so a head refit was unnecessary for this ablation.

### 3.5 Files

| File | Contents |
| --- | --- |
| `development.json`, `results.json`, `per_anatomy.csv` | Freeze, full metrics, preservation and case results |
| `review/actor/index_actor.html`, `review/evaluator/index.html` | Exact-index before-and-after maps and separate evaluator layers |
| `MODEL_B_V14_1_REVIEW.zip.sha256` | Review archive checksum |

[Per-anatomy results](PHASE1_MODEL_B_V14_1_PER_ANATOMY.md)

All 321 Stage 1 landmark tests pass. The measured review verifies coordinate and vertex-index payloads and separate actor and evaluator views.

R2/H0 remains the scientific reference. Phase 1 is open, Phase 2 is outside scope and clinical validation is `NOT_ESTABLISHED`.

## 4. Caudal Sacrum region selection

**Verdict: select P0 among the single-region policies.**

### 4.1 Method

The archived vertebral frame uses cranial direction −X in measured coordinates, hence increasing longitudinal coordinate after applying the sign convention. P1 chooses the smallest longitudinal median of each independently supported region using all of its measured core points. It then uses that region's original 95th-percentile cranial edge. The same region must satisfy the original continuous width and density thresholds with two agreeing probability thresholds and two recorded scan lanes. Corresponding regions consolidate overlapping measured vertices within the shared stability interval. P2, when triggered, gives equal weight to min–max-normalized caudal position and point count times measured semantic confidence among those qualified regions. Neither policy moves the measured boundary before applying the archived S1 correction. The original anchor and map are retained when the preferred region is the original one or there is no qualified alternative.

### 4.2 Setup

P0 is the exact archived support-based map. P1 and P2 reuse the V14.1 actor region inventory, original J-Long tracks, original S2 ranker and absolute residual gate. P1 is preferred when it gains points, preserves at least 99% of correct P0 labels, meets the four engineering thresholds and introduces zero newly catastrophic anatomies. The equal-weight P2 comparison is conditional on P1 missing one of those criteria. D28 is sealed before historical policy scoring.

### 4.3 Results

**D28**

| Policy | Correct / qualified | Correct / assigned | L5 | Shifts | Gained | Damaged | Correct R2/G0 lost | New catastrophic cases | Paired 95% pp |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| P0 | 29,985/34,023 (88.1%) | 29,985/31,811 (94.3%) | 25/28 (89.3%) | 2/28 (7.1%) | 0 | 0 | 904 | 0 | +0.00 to +0.00 |
| P1 | 27,948/34,023 (82.1%) | 27,948/30,487 (91.7%) | 23/28 (82.1%) | 2/27 (7.4%) | 147 | 2184 | 2893 | 1 | -17.81 to +0.86 |
| P2 | 29,985/34,023 (88.1%) | 29,985/32,200 (93.1%) | 25/28 (89.3%) | 2/28 (7.1%) | 0 | 0 | 904 | 0 | +0.00 to +0.00 |

| Policy | Edge | Valid anchors | Qualified edge pairs | Mean absolute mm | Median absolute mm | Worst absolute mm | Within 5 mm | Within 10 mm | Within 20 mm |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| P0 | raw | 28 | 28 | 21.55 | 18.61 | 136.47 | 7.1% | 10.7% | 67.9% |
| P0 | corrected | 28 | 28 | 9.07 | 4.39 | 117.97 | 57.1% | 82.1% | 96.4% |
| P1 | raw | 28 | 28 | 14.67 | 15.73 | 24.33 | 14.3% | 21.4% | 82.1% |
| P1 | corrected | 28 | 28 | 6.99 | 4.36 | 40.13 | 57.1% | 75.0% | 96.4% |
| P2 | raw | 28 | 28 | 17.48 | 18.61 | 28.74 | 7.1% | 10.7% | 67.9% |
| P2 | corrected | 28 | 28 | 5.00 | 4.32 | 15.49 | 60.7% | 85.7% | 100.0% |

**calibration**

| Policy | Correct / qualified | Correct / assigned | L5 | Shifts | Gained | Damaged | Correct R2/G0 lost | New catastrophic cases | Paired 95% pp |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| P0 | 5,928/6,268 (94.6%) | 5,928/5,981 (99.1%) | 4/4 (100.0%) | 0/4 (0.0%) | 0 | 0 | 188 | 0 | +0.00 to +0.00 |
| P1 | 5,928/6,268 (94.6%) | 5,928/5,981 (99.1%) | 4/4 (100.0%) | 0/4 (0.0%) | 0 | 0 | 188 | 0 | +0.00 to +0.00 |
| P2 | 5,928/6,268 (94.6%) | 5,928/5,981 (99.1%) | 4/4 (100.0%) | 0/4 (0.0%) | 0 | 0 | 188 | 0 | +0.00 to +0.00 |

| Policy | Edge | Valid anchors | Qualified edge pairs | Mean absolute mm | Median absolute mm | Worst absolute mm | Within 5 mm | Within 10 mm | Within 20 mm |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| P0 | raw | 4 | 4 | 14.62 | 17.09 | 18.94 | 0.0% | 25.0% | 100.0% |
| P0 | corrected | 4 | 4 | 4.29 | 1.82 | 13.25 | 75.0% | 75.0% | 100.0% |
| P1 | raw | 4 | 4 | 14.62 | 17.09 | 18.94 | 0.0% | 25.0% | 100.0% |
| P1 | corrected | 4 | 4 | 4.29 | 1.82 | 13.25 | 75.0% | 75.0% | 100.0% |
| P2 | raw | 4 | 4 | 14.62 | 17.09 | 18.94 | 0.0% | 25.0% | 100.0% |
| P2 | corrected | 4 | 4 | 4.29 | 1.82 | 13.25 | 75.0% | 75.0% | 100.0% |

**retrospective**

| Policy | Correct / qualified | Correct / assigned | L5 | Shifts | Gained | Damaged | Correct R2/G0 lost | New catastrophic cases | Paired 95% pp |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| P0 | 11,609/14,083 (82.4%) | 11,609/12,990 (89.4%) | 11/12 (91.7%) | 0/12 (0.0%) | 0 | 0 | 432 | 0 | +0.00 to +0.00 |
| P1 | 10,737/14,083 (76.2%) | 10,737/12,916 (83.1%) | 10/12 (83.3%) | 1/12 (8.3%) | 0 | 872 | 1296 | 1 | -20.36 to +0.00 |
| P2 | 11,609/14,083 (82.4%) | 11,609/12,990 (89.4%) | 11/12 (91.7%) | 0/12 (0.0%) | 0 | 0 | 432 | 0 | +0.00 to +0.00 |

| Policy | Edge | Valid anchors | Qualified edge pairs | Mean absolute mm | Median absolute mm | Worst absolute mm | Within 5 mm | Within 10 mm | Within 20 mm |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| P0 | raw | 12 | 12 | 21.01 | 21.00 | 32.81 | 8.3% | 8.3% | 41.7% |
| P0 | corrected | 12 | 12 | 6.19 | 5.00 | 14.20 | 50.0% | 75.0% | 100.0% |
| P1 | raw | 12 | 12 | 21.26 | 21.00 | 32.81 | 8.3% | 8.3% | 41.7% |
| P1 | corrected | 12 | 12 | 9.54 | 5.54 | 45.58 | 50.0% | 66.7% | 91.7% |
| P2 | raw | 12 | 12 | 21.01 | 21.00 | 32.81 | 8.3% | 8.3% | 41.7% |
| P2 | corrected | 12 | 12 | 6.19 | 5.00 | 14.20 | 50.0% | 75.0% | 100.0% |

### 4.4 Reading it

| s1123 policy | Raw edge mm | S1 edge mm | Raw error mm | S1 error mm | Correct / qualified |
| --- | --- | --- | --- | --- | --- |
| P0 | +42.59 | +24.10 | +136.47 | +117.97 | 0/1,125 (0.0%) |
| P1 | -93.86 | -112.35 | +0.02 | -18.48 | 0/1,125 (0.0%) |
| P2 | -71.19 | -89.68 | +22.68 | +4.19 | 0/1,125 (0.0%) |

Longitudinal positions and continuous support intervals for the qualified s1123 regions.

| Region median mm | Longitudinal support mm | Cranial edge mm | Points | Thresholds | Lanes |
| --- | --- | --- | --- | --- | --- |
| -99.72 | -107.50 to -92.50 | -93.86 | 310 | 3 | [8, 9, 10, 11, 12, 13, 14] |
| -83.81 | -102.50 to -67.50 | -71.19 | 421 | 3 | [5, 6, 7, 8, 9, 10] |
| 3.24 | -17.50 to 17.50 | 15.64 | 250 | 3 | [5, 6, 7, 8, 9] |
| 14.10 | -12.50 to 47.50 | 42.59 | 489 | 3 | [10, 11, 12, 13, 14] |

- P1 chooses the raw edge closest to the qualified s1123 reference. Its S1 correction moves the edge past the reference by 18.48 mm and the single-anchor ranker labels zero points correctly. On s1379, P1 moves the corrected edge to −121.42 mm and loses all 1,858 correct P0 labels.
- P2 gives the best corrected mean and worst-case anchor errors on D28. It selects the same corrected s1123 edge as A1. The ranker with just that region's candidates emits zero correct labels there, while A1's larger inventory yields 368 after propagation. A closer anchor alone leaves the hypothesis-selection problem unresolved.
- P0 stays the default single-anchor policy. A1 retains the measured D28 numbering improvement relative to J-Long. R2/G0 remains the retained experimental method.

### 4.5 Files

`caudal/selection.json` contains the D28 decision. `caudal/results.json` contains held and historical metrics. The measured viewer includes the evaluated single-region policies.
