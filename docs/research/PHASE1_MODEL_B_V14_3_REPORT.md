# Phase 1 Model B V14.3

Common-support comparisons isolate absolute identity from unmatched observations. The experiment reuses the exact A1 inventory, relative tracks, Sacrum anchors, S2 scores and cautiously completed maps.

## Result

**Retain C0 as the J-Long research candidate and R2/G0 as the official method.** C1 and C2 both preserve the 30,353 correct D28 A1 labels. Neither recovers s1391.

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

**D28**

| Arm | Correct / target | Correct / assigned | L5 starts | Shifts | Strict · 75% | Replaced | A1 gained | A1 damaged | R2/G0 damaged | New catastrophic | Paired 95% pp |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| C0 | 30,353/34,023 (89.2%) | 30,353/32,568 (93.2%) | 25/28 (89.3%) | 1/28 (3.6%) | 468/526 · 455/526 | 0 | 0 | 0 | 904 | 0 | +0.00 to +0.00 |
| C1 | 30,353/34,023 (89.2%) | 30,353/32,568 (93.2%) | 25/28 (89.3%) | 1/28 (3.6%) | 468/526 · 455/526 | 0 | 0 | 0 | 904 | 0 | +0.00 to +0.00 |
| C2 | 30,353/34,023 (89.2%) | 30,353/32,568 (93.2%) | 25/28 (89.3%) | 1/28 (3.6%) | 468/526 · 455/526 | 0 | 0 | 0 | 904 | 0 | +0.00 to +0.00 |

All arms have a raw Candidate-Pool Oracle of 31,378 and a propagated Oracle of 31,937.

**calibration**

| Arm | Correct / target | Correct / assigned | L5 starts | Shifts | Strict · 75% | Replaced | A1 gained | A1 damaged | R2/G0 damaged | New catastrophic | Paired 95% pp |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| C0 | 5,928/6,268 (94.6%) | 5,928/5,981 (99.1%) | 4/4 (100.0%) | 0/4 (0.0%) | 80/84 · 76/84 | 0 | 0 | 0 | 188 | 0 | +0.00 to +0.00 |
| C1 | 5,928/6,268 (94.6%) | 5,928/5,981 (99.1%) | 4/4 (100.0%) | 0/4 (0.0%) | 80/84 · 76/84 | 0 | 0 | 0 | 188 | 0 | +0.00 to +0.00 |
| C2 | 5,928/6,268 (94.6%) | 5,928/5,981 (99.1%) | 4/4 (100.0%) | 0/4 (0.0%) | 80/84 · 76/84 | 0 | 0 | 0 | 188 | 0 | +0.00 to +0.00 |

All arms have a raw Candidate-Pool Oracle of 5,928 and a propagated Oracle of 5,930.

**retrospective**

| Arm | Correct / target | Correct / assigned | L5 starts | Shifts | Strict · 75% | Replaced | A1 gained | A1 damaged | R2/G0 damaged | New catastrophic | Paired 95% pp |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| C0 | 11,609/14,083 (82.4%) | 11,609/12,990 (89.4%) | 11/12 (91.7%) | 0/12 (0.0%) | 189/239 · 182/239 | 0 | 0 | 0 | 432 | 0 | +0.00 to +0.00 |
| C1 | 10,175/14,083 (72.3%) | 10,175/12,765 (79.7%) | 10/12 (83.3%) | 1/12 (8.3%) | 167/239 · 160/239 | 1 | 3 | 1437 | 1857 | 1 | -30.87 to +0.00 |
| C2 | 10,175/14,083 (72.3%) | 10,175/12,765 (79.7%) | 10/12 (83.3%) | 1/12 (8.3%) | 167/239 · 160/239 | 1 | 3 | 1437 | 1857 | 1 | -30.87 to +0.00 |

All arms have a raw Candidate-Pool Oracle of 11,924 and a propagated Oracle of 12,264.

| Anatomy | Dominant level shift | Shared groups | Group agreement | Dominant weight | Shared support | Omitted baseline support | First-group gain | Multi-group gain |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| s1123 | 0 | 4 | 42.6% | 76.3% | 84.1% | 15.87% | — | — |
| s1233 | 0 | 5 | 100.0% | 100.0% | 90.2% | 7.28% | — | — |
| s1372 | -1 | 4 | 33.3% | 62.7% | 66.0% | 34.04% | — | — |
| s1391 | 1 | 4 | 80.0% | 91.7% | 74.9% | 25.09% | +0.574 | +0.008 |

### 1.4 Reading it

- On s1391, the 884-correct candidate has four informative shared groups. The first group favors the alternative by 0.574 normalized residual units, below the frozen 0.6 threshold. The mean robust advantage across the four groups is about 0.008. The three more cranial groups individually favor the original labels. The proposed replacement also omits 25.09% of baseline reliability. Multi-group evidence does not resolve this shift.
- On s1123 and s1372 the best available completed maps have materially different grouping. The comparison cannot isolate their absolute identities on an adequately concordant set of groups.
- On s1233 the common clusters already have the same absolute identity. The better whole map changes coverage and other local associations, which a systematic-shift verification cannot settle.
- The absolute residuals share the same anchor and backbone spacing model. Multiple groups can reveal local inconsistency, while their spatial redundancy limits independent absolute information.

### 1.5 Files

`diagnosis.json` records matching support, omitted IDs and the anchor-specific residuals. `development.json` freezes the choice before historical scoring. The review contains four exact measured C0, C1 and C2 map sets.

## Per-anatomy correct counts

| Cohort | Anatomy | Qualified points | C0 | C1 | C2 |
| --- | --- | --- | --- | --- | --- |
| D28 | s0010 | 1393 | 1390 | 1390 | 1390 |
| D28 | s0014 | 750 | 743 | 743 | 743 |
| D28 | s0015 | 1658 | 1653 | 1653 | 1653 |
| D28 | s0058 | 908 | 836 | 836 | 836 |
| D28 | s0358 | 633 | 617 | 617 | 617 |
| D28 | s0461 | 1013 | 989 | 989 | 989 |
| D28 | s0513 | 164 | 164 | 164 | 164 |
| D28 | s0519 | 1236 | 1088 | 1088 | 1088 |
| D28 | s0703 | 1575 | 1468 | 1468 | 1468 |
| D28 | s0720 | 783 | 766 | 766 | 766 |
| D28 | s0726 | 1122 | 1077 | 1077 | 1077 |
| D28 | s0762 | 1616 | 1318 | 1318 | 1318 |
| D28 | s0763 | 1238 | 1230 | 1230 | 1230 |
| D28 | s0812 | 1660 | 1654 | 1654 | 1654 |
| D28 | s0878 | 1208 | 1102 | 1102 | 1102 |
| D28 | s0970 | 967 | 950 | 950 | 950 |
| D28 | s1029 | 561 | 543 | 543 | 543 |
| D28 | s1123 | 1125 | 368 | 368 | 368 |
| D28 | s1267 | 1568 | 1552 | 1552 | 1552 |
| D28 | s1361 | 1612 | 1591 | 1591 | 1591 |
| D28 | s1364 | 1231 | 1219 | 1219 | 1219 |
| D28 | s1373 | 1358 | 1301 | 1301 | 1301 |
| D28 | s1374 | 1277 | 1120 | 1120 | 1120 |
| D28 | s1379 | 1916 | 1858 | 1858 | 1858 |
| D28 | s1391 | 885 | 0 | 0 | 0 |
| D28 | s1400 | 1614 | 1516 | 1516 | 1516 |
| D28 | s1403 | 1516 | 1477 | 1477 | 1477 |
| D28 | s1405 | 1436 | 763 | 763 | 763 |
| calibration | s0885 | 1686 | 1664 | 1664 | 1664 |
| calibration | s0915 | 1221 | 1166 | 1166 | 1166 |
| calibration | s0928 | 1623 | 1492 | 1492 | 1492 |
| calibration | s1206 | 1738 | 1606 | 1606 | 1606 |
| retrospective | s0344 | 1462 | 1437 | 3 | 3 |
| retrospective | s0727 | 765 | 548 | 548 | 548 |
| retrospective | s0912 | 1310 | 1257 | 1257 | 1257 |
| retrospective | s0963 | 1056 | 1036 | 1036 | 1036 |
| retrospective | s0965 | 942 | 934 | 934 | 934 |
| retrospective | s1233 | 1443 | 770 | 770 | 770 |
| retrospective | s1287 | 904 | 872 | 872 | 872 |
| retrospective | s1372 | 1168 | 104 | 104 | 104 |
| retrospective | s1383 | 1715 | 1652 | 1652 | 1652 |
| retrospective | s1387 | 1412 | 1345 | 1345 | 1345 |
| retrospective | s1395 | 916 | 673 | 673 | 673 |
| retrospective | s1404 | 990 | 981 | 981 | 981 |

R2/H0 remains the scientific reference. All cohorts retain development exposure. Phase 1 remains open, Phase 2 is outside scope, and clinical validation is `NOT_ESTABLISHED`.
