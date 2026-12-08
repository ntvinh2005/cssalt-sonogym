# Phase 1 Model B V13.8

JH-R2 applies the exact V12 R2 graph to frozen JH measurements and uses the retained V13.5-A numbering procedure. All comparisons use the 44 previously exposed anatomies.

**Decision.** Keep R2/G0. Exact R2 refinement improves JH structure
recovery and preserves the JH Sacrum measurements. JH-R2 fails the
D28 replacement criteria after the archived-head transfer and the
single measured-only refit.

## 1. Transfer the R2 graph to JH

`stage1_landmark_v138_graph` produces JH-R2 and scores the J0, R2, JH and JH-R2 factorial on the same measured vertices.

**Criterion.** Increase strict and high-coverage structure recovery and preserve measured geometry, the protected foreground and Sacrum support.

### 1.1 Method

Reuse the targeted V12 `heads/hard.npz` and all graph and partition settings in the frozen V11.2 protocol. Apply `build_graph`, `predict` and `refined(..., True)` with semantics enabled. The historical V12 JH-R arm used the preservation-oriented refinement policy. The JH-R2 arm uses R2.

Archived JH actors omit embeddings. Run the verified JH checkpoint once per cloud on CPU to reconstruct the missing embeddings. Retain the original JH probabilities, original G0 memberships, decoder foreground and protected semantics as inputs. Replay the same graph on one archived J0 calibration case and check the R2 arrays exactly. Recompute Sacrum evidence from the measured cloud and retained probabilities and require exact agreement between JH and JH-R2 before numbering. Report paired affinity quantiles on the nine specified cases.

### 1.2 Setup

| Item | Value |
| --- | --- |
| Base | `50f4e74498fbafcb2cd8d51982fbd99950cad197` |
| Artifact root | `/blue/lampotan/share/vinhnguyen1/cssalt-sonogym/artifacts/` |
| Graph head and JH checkpoint | `stage1-model-b-v12-20261207/with-target/heads/hard.npz` and `joint/JH/checkpoints/J1/checkpoint.pt` in the same release |
| Frozen policy | `experiments/multi_anatomy/stage1_model_b_v11_2/protocol.json` |
| Original measured folds | `stage1-model-b-v13-4b-20261208/inventory.json` |
| Job | `54668320`, four one-CPU Slurm array tasks on `anest-dept` |
| Commands | [Reproduce V13.8](../../experiments/multi_anatomy/stage1_model_b_v13_8/REPRODUCE.md) |

All 44 planned anatomies were evaluated.

### 1.3 Results

**Verdict: strict and high-coverage recovery improve on JH.**
On D28 strict recovery is 514/526 versus 510/526 and at 75%
coverage it is 487/526 versus 480/526. On retrospective anatomy,
strict recovery rises from 211/239 to 217/239 and high coverage
rises from 198/239 to 200/239. SAP supplies most of the gain.
Measured TP/SAP/SP classification changes by −5 correct points
on D28 and −3 on the retrospective cohort. Unsupported
clusters increase from 774 to 1,364 on D28 and from 382 to 650
retrospectively. Every case reaches the archived cap of 48
operations. The checked R2 calibration replay matches all arrays.
All 44 missing-embedding passes also reproduce the archived JH
probabilities exactly.

Across the nine diagnostic anatomies, the median across cases of
the within-case median embedding distance rises from 0.518 for J0
to 0.550 for JH. The corresponding affinities are 0.131 and 0.147.
These are feature distribution differences on each measured graph.

**D28**

| Representation | Strict · 75% | TP strict · 75% | SAP strict · 75% | SP strict · 75% | Fragmented | Duplicates | Same-part merges | Cross-semantic merges | Unsupported | TP/SAP/SP semantic recall | Perfect Oracle points |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| J0 | 506/526 · 489/526 | 217/224 · 210/224 | 168/176 · 161/176 | 121/126 · 118/126 | 7 | 9 | 3 | 3 | 740 | 33,085/34,023 (97.2%) | 33206 |
| R2 | 511/526 · 491/526 | 220/224 · 213/224 | 169/176 · 160/176 | 122/126 · 118/126 | 9 | 12 | 2 | 3 | 1309 | 33,095/34,023 (97.3%) | 33254 |
| JH | 510/526 · 480/526 | 220/224 · 208/224 | 167/176 · 156/176 | 123/126 · 116/126 | 7 | 13 | 2 | 4 | 774 | 33,245/34,023 (97.7%) | 33300 |
| JH-R2 | 514/526 · 487/526 | 220/224 · 209/224 | 170/176 · 160/176 | 124/126 · 118/126 | 8 | 17 | 2 | 2 | 1364 | 33,240/34,023 (97.7%) | 33365 |

JH-R2 preserves 509 strict JH matches, loses 1 and adds 5. It preserves 116,913 correctly classified measured points, damages 14 and corrects 9. Measured JH and JH-R2 Sacrum anchors are identical in all 28 cases with 28 valid anchors.

**calibration**

| Representation | Strict · 75% | TP strict · 75% | SAP strict · 75% | SP strict · 75% | Fragmented | Duplicates | Same-part merges | Cross-semantic merges | Unsupported | TP/SAP/SP semantic recall | Perfect Oracle points |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| J0 | 83/84 · 77/84 | 37/37 · 35/37 | 26/27 · 24/27 | 20/20 · 18/20 | 2 | 1 | 0 | 1 | 111 | 6,099/6,268 (97.3%) | 6073 |
| R2 | 83/84 · 79/84 | 37/37 · 37/37 | 26/27 · 24/27 | 20/20 · 18/20 | 1 | 2 | 0 | 1 | 194 | 6,103/6,268 (97.4%) | 6092 |
| JH | 79/84 · 74/84 | 37/37 · 34/37 | 24/27 · 23/27 | 18/20 · 17/20 | 2 | 2 | 3 | 2 | 110 | 6,140/6,268 (98.0%) | 6099 |
| JH-R2 | 80/84 · 75/84 | 37/37 · 34/37 | 25/27 · 24/27 | 18/20 · 17/20 | 2 | 2 | 3 | 1 | 212 | 6,141/6,268 (98.0%) | 6112 |

JH-R2 preserves 79 strict JH matches, loses 0 and adds 1. It preserves 18,593 correctly classified measured points, damages 0 and corrects 1. Measured JH and JH-R2 Sacrum anchors are identical in all 4 cases with 4 valid anchors.

**retrospective**

| Representation | Strict · 75% | TP strict · 75% | SAP strict · 75% | SP strict · 75% | Fragmented | Duplicates | Same-part merges | Cross-semantic merges | Unsupported | TP/SAP/SP semantic recall | Perfect Oracle points |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| J0 | 213/239 · 197/239 | 105/112 · 94/112 | 59/72 · 58/72 | 49/55 · 45/55 | 1 | 2 | 4 | 7 | 365 | 13,086/14,083 (92.9%) | 13217 |
| R2 | 217/239 · 200/239 | 105/112 · 95/112 | 63/72 · 60/72 | 49/55 · 45/55 | 1 | 4 | 4 | 7 | 624 | 13,085/14,083 (92.9%) | 13241 |
| JH | 211/239 · 198/239 | 104/112 · 96/112 | 56/72 · 55/72 | 51/55 · 47/55 | 4 | 2 | 3 | 5 | 382 | 13,277/14,083 (94.3%) | 13398 |
| JH-R2 | 217/239 · 200/239 | 105/112 · 96/112 | 62/72 · 57/72 | 50/55 · 47/55 | 5 | 3 | 3 | 5 | 650 | 13,274/14,083 (94.3%) | 13430 |

JH-R2 preserves 210 strict JH matches, loses 1 and adds 7. It preserves 52,112 correctly classified measured points, damages 6 and corrects 3. Measured JH and JH-R2 Sacrum anchors are identical in all 12 cases with 12 valid anchors.

Median edge features on the nine diagnostic anatomies follow. The full per-anatomy p10, p50 and p90 values are in the sealed graph receipts.

| Anatomy | Embedding J0 | Embedding JH | Embedding residual J0 | Embedding residual JH | Affinity J0 | Affinity JH |
| --- | --- | --- | --- | --- | --- | --- |
| s1029 | 0.4909 | 0.5319 | 0.312 | 0.3294 | 0.1762 | 0.1602 |
| s1373 | 0.5351 | 0.5575 | 0.3389 | 0.3313 | 0.1065 | 0.1046 |
| s0720 | 0.5406 | 0.5678 | 0.2778 | 0.3 | 0.1856 | 0.1771 |
| s1379 | 0.5331 | 0.5594 | 0.3065 | 0.323 | 0.1104 | 0.1061 |
| s0703 | 0.5362 | 0.55 | 0.3384 | 0.3392 | 0.1187 | 0.1204 |
| s1123 | 0.5173 | 0.5371 | 0.3294 | 0.3023 | 0.1312 | 0.1466 |
| s1391 | 0.5008 | 0.5642 | 0.3645 | 0.3437 | 0.1209 | 0.1101 |
| s1372 | 0.5153 | 0.5168 | 0.3398 | 0.3527 | 0.1401 | 0.1504 |
| s1233 | 0.5176 | 0.5232 | 0.3102 | 0.3284 | 0.1545 | 0.1728 |

### 1.4 Reading it

- Strict and high-coverage rows count original measured reference instances.
- Perfect Oracle counts assume ideal level assignment within frozen membership and do not measure actual numbering.
- R2 and JH-R2 use the same optimizer and input feature definitions. Their graph nodes and edges can differ because the J0 and JH actors differ.

### 1.5 Files

| File | Contents |
| --- | --- |
| `graph-*.json` | Frozen checkpoint, graph and partition hashes |
| `graph/<anatomy>/actor.json` | Sealed actor invariants, accepted operations and affinity quantiles |
| `graph/<anatomy>/evaluation.json` | Structure and semantic results |
| `graph/<anatomy>/perfect.npz` | Exact vertex-index evaluator Oracle mask |

## 2. Evaluate numbering and preservation

`stage1_landmark_v138_run` measures transferred numbering on the existing D28 folds and performs a single measured-only S2 refit if the transfer falls short.

**Criterion.** Advance JH-R2 only if measured D28 micro and macro accuracy improve over R2/G0, at most 1% of its correct labels are damaged, structure recovery and reliability are preserved, and the engineering targets pass.

### 2.1 Method

Fit JH-R2 spacing, anchor bias and anatomical relation statistics using only fitting parents for each split. Preserve the archived V13.5-A candidate generation, feature vectors and cautious or selective emission. Transfer each archived fold's frozen JH S5-K50 ranker and recompute its raw-score gap scale from fitting actors. Refit the measured-only S2 pairwise model once per outer fold if needed. Reuse the existing JH S2 penalty, three grouped inner splits and a small three-point cautious margin grid. Historic JH/G0 uses the V13.6-B diagnostic ensemble of four archived outer heads. After locking the method, re-estimate historical JH-R2 priors from all D28. New S2 uses no synthetic inputs.

### 2.2 Setup

| Item | Value |
| --- | --- |
| Fold structure | Four outer folds with 21 fitting parents and seven validation parents |
| Inner structure | Three splits with 14 fitting parents and seven validation parents |
| Historical cohorts | Four calibration and twelve retrospective anatomies |
| Transfer and finish jobs | `54672288` and `54672294` |
| Preservation | Exact original-vertex intersections against JH/G0 and R2/G0 |
| Uncertainty | 10,000 paired anatomy-bootstrap replicates, seed 6138 |
| Measured-only controls | Archived D28 JH/S2 and R2/S2 |
| Reproduction | [Entry points and resolved commands](../../experiments/multi_anatomy/stage1_model_b_v13_8/REPRODUCE.md) |

### 2.3 Results

**Verdict: JH-R2 improves with a measured-only refit and does
not advance.** The frozen JH transfer reaches 26,902/34,023.
The refit reaches 27,540/34,023 (80.9%) with 27,540/31,371
assigned-only (87.8%), 25/28 correct L5 starts and 3/28 systematic
shifts. It improves on JH/S2 by 502 points and falls 600 points
below R2/S2. Relative to retained R2/G0, it is 818 points lower
and damages 3,282 formerly correct labels, above the 283-point cap.
Numbered strict and high-coverage counts are 439/526 and 419/526.

On D28 the raw JH-R2 Candidate-Pool Oracle is 29,639, compared
with 29,118 for archived JH/G0 and 30,063 for R2/G0. The matched
propagated Oracle is 29,764. The Perfect Oracle is 33,365, compared
with 33,300 for JH and 33,254 for R2. These ceilings separate
potential in the new measured partition from the actual numbering
losses. Candidate generation leaves 3,601 points below the
Perfect Oracle after propagation, and the refitted actor leaves
a further 2,224 below the propagated Oracle.

**D28**

| Method | Correct / target | Correct / assigned | Correct part and level | Strict · 75% | L5 | Shifts | Worst · median | Raw selected · pool · propagated pool | Perfect |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| JH/G0 | 26,935/34,023 (79.2%) | 26,935/31,484 (85.6%) | 26,690/34,023 (78.4%) | 432/526 · 408/526 | 23/28 (82.1%) | 3/28 (10.7%) | 0.0% · 94.9% | 26,709 · 29,118 · 29,420 | 33,300 |
| JH/S2 | 27,038/34,023 (79.5%) | 27,038/31,587 (85.6%) | 26,796/34,023 (78.8%) | 433/526 · 409/526 | 23/28 (82.1%) | 3/28 (10.7%) | 0.0% · 95.3% | 26,706 · 29,118 · — | 33,300 |
| R2/G0 | 28,358/34,023 (83.3%) | 28,358/31,083 (91.2%) | 28,109/34,023 (82.6%) | 443/526 · 427/526 | 23/28 (82.1%) | 3/27 (11.1%) | 0.0% · 97.4% | 28,106 · 30,063 · 30,198 | 33,254 |
| R2/S2 | 28,140/34,023 (82.7%) | 28,140/30,848 (91.2%) | 27,891/34,023 (82.0%) | 439/526 · 423/526 | 22/28 (78.6%) | 3/27 (11.1%) | 0.0% · 97.4% | 27,696 · 30,063 · — | 33,254 |
| JH-R2/transfer | 26,902/34,023 (79.1%) | 26,902/31,356 (85.8%) | 26,696/34,023 (78.5%) | 428/526 · 408/526 | 25/28 (89.3%) | 3/28 (10.7%) | 0.0% · 93.7% | 26,980 · 29,639 · 29,764 | 33,365 |
| JH-R2/S2 | 27,540/34,023 (80.9%) | 27,540/31,371 (87.8%) | 27,325/34,023 (80.3%) | 439/526 · 419/526 | 25/28 (89.3%) | 3/28 (10.7%) | 0.0% · 95.2% | 27,528 · 29,639 · 29,764 | 33,365 |

- JH-R2/transfer minus R2/G0 is -4.28 percentage points, paired anatomy bootstrap 95% interval -18.71 to +9.96.
- JH-R2/transfer minus JH/G0 is -0.10 percentage points, paired anatomy bootstrap 95% interval -4.60 to +3.35.
- JH-R2/transfer against R2/G0 preserves 24,433, damages 3,925 and gains 2,469 correct labels.
- JH-R2/transfer against JH/G0 preserves 26,217, damages 718 and gains 685 correct labels.
- JH-R2/S2 minus R2/G0 is -2.40 percentage points, paired anatomy bootstrap 95% interval -16.50 to +11.31.
- JH-R2/S2 minus JH/G0 is +1.78 percentage points, paired anatomy bootstrap 95% interval -3.36 to +6.57.
- JH-R2/S2 minus R2/S2 is -1.76 percentage points, paired anatomy bootstrap 95% interval -15.96 to +11.82.
- JH-R2/S2 minus JH/S2 is +1.48 percentage points, paired anatomy bootstrap 95% interval -3.61 to +6.22.
- JH-R2/S2 against R2/G0 preserves 25,076, damages 3,282 and gains 2,464 correct labels.
- JH-R2/S2 against JH/G0 preserves 26,206, damages 729 and gains 1,334 correct labels.

**calibration**

| Method | Correct / target | Correct / assigned | Correct part and level | Strict · 75% | L5 | Shifts | Worst · median | Raw selected · pool · propagated pool | Perfect |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| JH/G0 | 6,047/6,268 (96.5%) | 6,047/6,121 (98.8%) | 6,017/6,268 (96.0%) | 79/84 · 74/84 | 4/4 (100.0%) | 0/4 (0.0%) | 93.5% · 96.0% | 6,047 · 6,047 · 6,047 | 6,099 |
| R2/G0 | 6,014/6,268 (95.9%) | 6,014/6,063 (99.2%) | 5,997/6,268 (95.7%) | 83/84 · 79/84 | 4/4 (100.0%) | 0/4 (0.0%) | 89.5% · 97.7% | 6,014 · 6,014 · 6,018 | 6,092 |
| JH-R2/transfer | 5,983/6,268 (95.5%) | 5,983/6,064 (98.7%) | 5,951/6,268 (94.9%) | 79/84 · 74/84 | 4/4 (100.0%) | 0/4 (0.0%) | 89.7% · 95.5% | 5,983 · 5,997 · 6,046 | 6,112 |
| JH-R2/S2 | 5,983/6,268 (95.5%) | 5,983/6,064 (98.7%) | 5,951/6,268 (94.9%) | 79/84 · 74/84 | 4/4 (100.0%) | 0/4 (0.0%) | 89.7% · 95.5% | 5,983 · 5,997 · 6,046 | 6,112 |

- JH-R2/transfer minus R2/G0 is -0.49 percentage points, paired anatomy bootstrap 95% interval -4.57 to +2.62.
- JH-R2/transfer minus JH/G0 is -1.02 percentage points, paired anatomy bootstrap 95% interval -2.74 to +0.00.
- JH-R2/transfer against R2/G0 preserves 5,850, damages 164 and gains 133 correct labels.
- JH-R2/transfer against JH/G0 preserves 5,944, damages 103 and gains 39 correct labels.
- JH-R2/S2 minus R2/G0 is -0.49 percentage points, paired anatomy bootstrap 95% interval -4.57 to +2.62.
- JH-R2/S2 minus JH/G0 is -1.02 percentage points, paired anatomy bootstrap 95% interval -2.74 to +0.00.
- JH-R2/S2 against R2/G0 preserves 5,850, damages 164 and gains 133 correct labels.
- JH-R2/S2 against JH/G0 preserves 5,944, damages 103 and gains 39 correct labels.

**retrospective**

| Method | Correct / target | Correct / assigned | Correct part and level | Strict · 75% | L5 | Shifts | Worst · median | Raw selected · pool · propagated pool | Perfect |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| JH/G0 | 11,780/14,083 (83.6%) | 11,780/13,327 (88.4%) | 11,578/14,083 (82.2%) | 190/239 · 180/239 | 10/12 (83.3%) | 0/12 (0.0%) | 5.9% · 96.5% | 11,518 · 12,155 · 12,478 | 13,398 |
| R2/G0 | 11,633/14,083 (82.6%) | 11,633/13,107 (88.8%) | 11,503/14,083 (81.7%) | 195/239 · 181/239 | 9/12 (75.0%) | 0/12 (0.0%) | 7.4% · 96.2% | 11,521 · 11,728 · 11,912 | 13,241 |
| JH-R2/transfer | 10,260/14,083 (72.9%) | 10,260/12,840 (79.9%) | 10,127/14,083 (71.9%) | 170/239 · 156/239 | 10/12 (83.3%) | 2/12 (16.7%) | 1.1% · 96.1% | 10,142 · 11,647 · 12,095 | 13,430 |
| JH-R2/S2 | 10,267/14,083 (72.9%) | 10,267/12,841 (80.0%) | 10,133/14,083 (72.0%) | 171/239 · 157/239 | 11/12 (91.7%) | 2/12 (16.7%) | 1.1% · 96.2% | 10,149 · 11,647 · 12,095 | 13,430 |

- JH-R2/transfer minus R2/G0 is -9.75 percentage points, paired anatomy bootstrap 95% interval -30.52 to +3.63.
- JH-R2/transfer minus JH/G0 is -10.79 percentage points, paired anatomy bootstrap 95% interval -31.36 to +2.01.
- JH-R2/transfer against R2/G0 preserves 9,729, damages 1,904 and gains 531 correct labels.
- JH-R2/transfer against JH/G0 preserves 10,043, damages 1,737 and gains 217 correct labels.
- JH-R2/S2 minus R2/G0 is -9.70 percentage points, paired anatomy bootstrap 95% interval -30.44 to +3.70.
- JH-R2/S2 minus JH/G0 is -10.74 percentage points, paired anatomy bootstrap 95% interval -31.32 to +2.08.
- JH-R2/S2 against R2/G0 preserves 9,735, damages 1,898 and gains 532 correct labels.
- JH-R2/S2 against JH/G0 preserves 10,044, damages 1,736 and gains 223 correct labels.

On the retrospective cohort JH-R2/S2 reaches 10,267/14,083
(72.9%) versus 11,633/14,083 (82.6%) for R2/G0. On s0344 it emits
16 correct labels while its propagated pool contains a 1,416-point
map. The wider paired intervals below reflect strong anatomy-level
variation.

**Diagnostic anatomies**

| Anatomy | Qualified | R2/G0 | JH/G0 | JH-R2 transfer | JH-R2 S2 | JH-R2 propagated Oracle |
| --- | --- | --- | --- | --- | --- | --- |
| s1029 | 561 | 0 | 548 | 547 | 547 | 547 |
| s1373 | 1358 | 0 | 1293 | 1288 | 1288 | 1297 |
| s0720 | 783 | 511 | 768 | 203 | 203 | 758 |
| s1379 | 1916 | 1827 | 1 | 1 | 1 | 653 |
| s0703 | 1575 | 1531 | 795 | 801 | 1330 | 1339 |
| s1123 | 1125 | 0 | 0 | 0 | 0 | 0 |
| s1391 | 885 | 0 | 0 | 80 | 80 | 881 |
| s1372 | 1168 | 86 | 69 | 214 | 214 | 401 |
| s1233 | 1443 | 878 | 854 | 614 | 614 | 850 |

- s1029 and s1373 keep almost all of the JH success. The original
  measured Sacrum anchor at s1373 is valid in JH and JH-R2. R2/G0 has
  no valid anchor for s1373. The corrected JH-R2 anchor is −62.7 mm on
  the common longitudinal axis and its first archived local candidate
  passes the absolute gate.
- s0720 and s1391 retain much stronger available maps than the
  selected map. s1379 has a weaker pool than R2/G0 and a selection
  failure within that pool. The S2 refit improves s0703 from 801 to
  1,330 correct points and remains below R2/G0's 1,531.
- s1123 has 24 relative alignments and a formally valid measured
  anchor. The smallest standardized absolute residual is 11.54
  against the 3.00 admission limit. It has zero admissible numbered
  candidates. The anchored numbering failure remains.
- s1372 improves over both frozen actors, and s1233 loses correct
  levels. The propagated candidate ceilings of 401 and 850 indicate
  substantial remaining cross-level association limitations on both.
- The dominant loss is downstream numbering. Graph refinement improves
  measured clustering and the Perfect Oracle while the available
  numbering candidates and their ranking still lose many points.
  The graph's substantial increase in unsupported clusters is a
  separate cost of the frozen-head transfer. The evidence favors
  retaining R2/G0 for numbering.

### 2.4 Reading it

- An exact matched archived J0 numbering result is unavailable. J0 remains in the measured factorial clustering comparison.
- Historical JH/G0 is a diagnostic ensemble. The D28 JH/G0 comparison uses the archived fold-specific heads.
- The S2 numbering comparison is matched to measured-only controls on D28. The archived S5-K50 results retain their historical role.
- The D28 folds assess held-anatomy numbering with prior upstream development exposure. R2/H0 remains the scientific reference. Phase 1 remains open and clinical validation is `NOT_ESTABLISHED`.

### 2.5 Files

| File | Contents |
| --- | --- |
| `transfer_decision.json`, `refit_decision.json` | Frozen D28 engineering and preservation checks |
| `results.json`, `per_anatomy.csv` | Paired measured outcomes |
| `fold-*/<method>/evaluator` | Exact original-index number labels and reference masks |
| `review/actor/index_actor.html`, `review/evaluator/index.html` | Measured diagnostic maps |
| `MODEL_B_V13_8_REVIEW.zip.sha256` | Review ZIP checksum |

### Per-anatomy results

Clustering columns show strict and 75%-coverage recovery. Numbering columns count correct target points over the same qualified denominator.

| Cohort | Anatomy | Qualified points | J0 strict · 75% | R2 strict · 75% | JH strict · 75% | JH-R2 strict · 75% | R2/G0 | JH/G0 | JH-R2/transfer | JH-R2/S2 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| D28 | s0010 | 1393 | 23 · 23/23 | 23 · 23/23 | 23 · 23/23 | 23 · 23/23 | 1390 | 1388 | 1388 | 1388 |
| D28 | s0014 | 750 | 21 · 20/22 | 22 · 21/22 | 20 · 19/22 | 21 · 20/22 | 736 | 729 | 730 | 730 |
| D28 | s0015 | 1658 | 20 · 20/20 | 20 · 20/20 | 20 · 20/20 | 20 · 20/20 | 1638 | 1655 | 1653 | 1653 |
| D28 | s0058 | 908 | 15 · 15/15 | 15 · 15/15 | 15 · 15/15 | 15 · 15/15 | 897 | 829 | 832 | 832 |
| D28 | s0358 | 633 | 13 · 13/13 | 13 · 13/13 | 13 · 13/13 | 13 · 13/13 | 614 | 631 | 631 | 631 |
| D28 | s0461 | 1013 | 21 · 21/21 | 21 · 21/21 | 21 · 21/21 | 21 · 21/21 | 1010 | 988 | 1011 | 1011 |
| D28 | s0513 | 164 | 4 · 4/4 | 4 · 4/4 | 3 · 3/4 | 4 · 4/4 | 164 | 155 | 164 | 164 |
| D28 | s0519 | 1236 | 20 · 20/20 | 20 · 20/20 | 20 · 20/20 | 20 · 20/20 | 1231 | 1224 | 1129 | 1129 |
| D28 | s0703 | 1575 | 21 · 21/21 | 21 · 21/21 | 21 · 20/21 | 21 · 20/21 | 1531 | 795 | 801 | 1330 |
| D28 | s0720 | 783 | 19 · 17/19 | 18 · 17/19 | 19 · 17/19 | 19 · 18/19 | 511 | 768 | 203 | 203 |
| D28 | s0726 | 1122 | 18 · 18/20 | 18 · 17/20 | 19 · 18/20 | 19 · 18/20 | 1057 | 1071 | 1075 | 1075 |
| D28 | s0762 | 1616 | 21 · 19/24 | 22 · 19/24 | 22 · 16/24 | 23 · 18/24 | 1434 | 1316 | 1440 | 1440 |
| D28 | s0763 | 1238 | 22 · 21/23 | 22 · 21/23 | 22 · 21/23 | 22 · 21/23 | 1230 | 903 | 1226 | 1226 |
| D28 | s0812 | 1660 | 22 · 22/22 | 22 · 22/22 | 22 · 22/22 | 22 · 22/22 | 1643 | 1619 | 1617 | 1620 |
| D28 | s0878 | 1208 | 17 · 17/17 | 17 · 17/17 | 17 · 17/17 | 17 · 17/17 | 1096 | 1101 | 1103 | 1103 |
| D28 | s0970 | 967 | 19 · 19/19 | 19 · 19/19 | 19 · 19/19 | 19 · 19/19 | 958 | 955 | 955 | 955 |
| D28 | s1029 | 561 | 9 · 8/9 | 9 · 8/9 | 9 · 9/9 | 9 · 9/9 | 0 | 548 | 547 | 547 |
| D28 | s1123 | 1125 | 14 · 14/14 | 14 · 14/14 | 14 · 13/14 | 14 · 12/14 | 0 | 0 | 0 | 0 |
| D28 | s1267 | 1568 | 21 · 21/22 | 21 · 21/22 | 21 · 21/22 | 21 · 21/22 | 1533 | 1438 | 1436 | 1542 |
| D28 | s1361 | 1612 | 16 · 16/16 | 16 · 16/16 | 16 · 15/16 | 16 · 15/16 | 1597 | 1438 | 1441 | 1441 |
| D28 | s1364 | 1231 | 18 · 18/22 | 20 · 19/22 | 21 · 20/22 | 21 · 20/22 | 1211 | 1202 | 1205 | 1205 |
| D28 | s1373 | 1358 | 22 · 21/23 | 22 · 21/23 | 23 · 20/23 | 23 · 21/23 | 0 | 1293 | 1288 | 1288 |
| D28 | s1374 | 1277 | 24 · 24/24 | 24 · 24/24 | 23 · 21/24 | 24 · 22/24 | 1246 | 1071 | 1146 | 1146 |
| D28 | s1379 | 1916 | 22 · 21/22 | 22 · 21/22 | 22 · 22/22 | 22 · 22/22 | 1827 | 1 | 1 | 1 |
| D28 | s1391 | 885 | 11 · 11/11 | 11 · 11/11 | 11 · 11/11 | 11 · 11/11 | 0 | 0 | 80 | 80 |
| D28 | s1400 | 1614 | 20 · 19/20 | 20 · 19/20 | 20 · 20/20 | 20 · 20/20 | 1513 | 1496 | 1493 | 1493 |
| D28 | s1403 | 1516 | 19 · 18/22 | 20 · 19/22 | 20 · 17/22 | 19 · 18/22 | 1471 | 1459 | 1449 | 1449 |
| D28 | s1405 | 1436 | 14 · 8/18 | 15 · 8/18 | 14 · 7/18 | 15 · 7/18 | 820 | 862 | 858 | 858 |
| calibration | s0885 | 1686 | 20 · 19/20 | 20 · 20/20 | 20 · 19/20 | 20 · 19/20 | 1664 | 1660 | 1644 | 1644 |
| calibration | s0915 | 1221 | 21 · 20/21 | 21 · 20/21 | 18 · 16/21 | 19 · 17/21 | 1181 | 1143 | 1095 | 1095 |
| calibration | s0928 | 1623 | 19 · 15/20 | 19 · 16/20 | 18 · 16/20 | 18 · 16/20 | 1453 | 1518 | 1517 | 1517 |
| calibration | s1206 | 1738 | 23 · 23/23 | 23 · 23/23 | 23 · 23/23 | 23 · 23/23 | 1716 | 1726 | 1727 | 1727 |
| retrospective | s0344 | 1462 | 23 · 23/23 | 23 · 23/23 | 23 · 23/23 | 23 · 23/23 | 1430 | 1419 | 16 | 16 |
| retrospective | s0727 | 765 | 9 · 3/17 | 11 · 4/17 | 12 · 7/17 | 13 · 7/17 | 457 | 547 | 522 | 522 |
| retrospective | s0912 | 1310 | 21 · 21/21 | 21 · 21/21 | 21 · 20/21 | 21 · 20/21 | 1289 | 1295 | 1296 | 1296 |
| retrospective | s0963 | 1056 | 20 · 20/20 | 20 · 20/20 | 20 · 20/20 | 20 · 20/20 | 1029 | 1038 | 1039 | 1039 |
| retrospective | s0965 | 942 | 22 · 21/22 | 22 · 22/22 | 19 · 19/22 | 20 · 19/22 | 905 | 919 | 924 | 924 |
| retrospective | s1233 | 1443 | 21 · 17/23 | 22 · 17/23 | 19 · 17/23 | 21 · 18/23 | 878 | 854 | 614 | 614 |
| retrospective | s1287 | 904 | 15 · 15/17 | 15 · 15/17 | 15 · 15/17 | 15 · 15/17 | 870 | 874 | 871 | 878 |
| retrospective | s1372 | 1168 | 14 · 11/19 | 15 · 12/19 | 12 · 9/19 | 14 · 10/19 | 86 | 69 | 214 | 214 |
| retrospective | s1383 | 1715 | 20 · 19/21 | 20 · 19/21 | 20 · 19/21 | 20 · 19/21 | 1636 | 1643 | 1645 | 1645 |
| retrospective | s1387 | 1412 | 19 · 19/20 | 19 · 19/20 | 19 · 19/20 | 19 · 19/20 | 1359 | 1361 | 1362 | 1362 |
| retrospective | s1395 | 916 | 11 · 10/17 | 11 · 10/17 | 12 · 11/17 | 12 · 11/17 | 714 | 783 | 779 | 779 |
| retrospective | s1404 | 990 | 18 · 18/19 | 18 · 18/19 | 19 · 19/19 | 19 · 19/19 | 980 | 978 | 978 | 978 |
