# Phase 1 Model B V14.2

V14.2 changes only the candidate ranker. It fits the existing pairwise logistic procedure to candidate utility after cautious propagation, with and without three local contradiction features. All held-out candidate maps, Sacrum provenance, measured arrays and propagation rules come from the sealed V14.1 A1 run.

## Result

**Decision: experimental reference V14.1 A1, official retained method R2/G0.** B0 reaches 30,353/34,023 (89.2%) on D28. B1 reaches 30,353/34,023 (89.2%) on D28. B2 reaches 30,353/34,023 (89.2%) on D28.

## 1. Diagnose the frozen ranker

`stage1_landmark_v142 audit` independently reconstructs the nine features and exact archived rank order before either new head is fitted.

**Criterion.** Match the archived raw and propagated maps and explain the score differences on the four prespecified cases.

### 1.1 Method

Compare the emitted map, the raw winning candidate and the two whole-candidate Oracles using the same qualified measured target indices. Evaluate each score term as its fitted coefficient times its feature value. Record exact cluster assignments and same-group pair changes.

### 1.2 Setup

Use the original fold-specific J-Long/S2 heads, frozen priors, and V14.1 A1 measured candidates. The s1372 and s1233 retrospective diagnostics requested before fitting are evaluator-only. No case-specific rule, feature or threshold derives from those labels.

### 1.3 Results

**The archived rankings reproduce exactly.** All candidate utilities below are correct point counts over the stated denominator.

| Anatomy | Qualified | Emitted correct | Selected rank · score · raw · propagated | Best raw rank · score · raw · propagated | Best propagated rank · score · raw · propagated |
| --- | --- | --- | --- | --- | --- |
| s1123 | 1125 | 368 | 1 · 2.797 · 0 · 368 | 13 · 2.615 · 128 · 321 | 16 · 2.211 · 69 · 437 |
| s1233 | 1443 | 770 | 1 · 11.563 · 590 · 770 | 12 · 11.306 · 681 · 681 | 11 · 11.316 · 653 · 836 |
| s1372 | 1168 | 104 | 1 · 11.736 · 78 · 104 | 8 · 9.953 · 506 · 548 | 8 · 9.953 · 506 · 548 |
| s1391 | 885 | 0 | 1 · 4.335 · 0 · 0 | 15 · 3.939 · 884 · 884 | 15 · 3.939 · 884 · 884 |

### 1.4 Reading it

- **s1391.** The selected score is 4.335 versus 3.939 for the 884-correct candidate. The score advantages of the selected map are +0.291 for observations, +0.135 for coverage, +0.077 for same-level compatibility, and +0.006 for spacing. Its anchor contribution is 0.113 lower. Fifteen jointly assigned clusters change by exactly one level, and only three same-group pairs change. The dominant measured failure is an absolute shift favored by the ranking trade-off.
- **s1372.** The raw and propagated Oracles both come from rank 8. Across completed maps, 33 cluster assignments and 63 same-group pairs differ. Twenty-one jointly assigned clusters change by one level and two by two. Both absolute assignment and grouping contribute. The main score advantage of the selected map is the anchor term at +1.052.
- **s1123.** The selected raw map has zero correct points and cautious propagation brings it to 368. The best raw candidate reaches 128 raw and 321 propagated. The best propagated candidate reaches 437 from a raw count of 69. This case demonstrates that raw utility and propagated utility can prefer different hypotheses. Grouping and incomplete support also differ among the candidates.
- **s1233.** The selected candidate reaches 590 raw and 770 propagated. The best propagated candidate reaches 836 and changes four completed cluster assignments and nine same-group pairs. Raw-optimal rank 12 has 681 correct after propagation. The measured difference is concentrated in grouping and coverage rather than a uniform absolute shift.
- The relation features depend on relative level differences. A uniform absolute relabeling of unchanged groups gives the same contradiction features.

### 1.5 Files

| File | Contents |
| --- | --- |
| `diagnosis.json` | Exact raw and completed cluster maps, ranked lists, scores and changed pairs |
| `PHASE1_MODEL_B_V14_2_PER_ANATOMY.md` | Individual feature values and weighted contributions |

## 2. Fit and compare selection policies

**Criterion.** Increase point-micro and anatomy-macro accuracy over A1, preserve at least 99% of its correct labels and its strict and high-coverage recovery, add zero catastrophic cases, and meet the four engineering targets. The official R2/G0 replacement separately retains the existing 1% damage limit and the same performance checks.

### 2.1 Method

- **B0** replays the archived A1 ranking and exact emitted map.
- **B1** retains the original nine features and uses correct qualified points after cautious propagation divided by the anatomy's qualified target count. It uses the same within-anatomy preferences, 0.015 utility difference, cap of 96 sampled pairs, per-anatomy weights, normalization, and archived L2 penalty.
- **B2** keeps that utility and appends three actor-only scalars from the completed map. The worst-group term is the largest reliability-weighted average same-level incompatibility among groups with informative cross-track pairs. The strongest contradiction is the largest positive difference between the most supported alternative relation and the map-implied relation, multiplied by the lesser pair reliability. The spacing term is the largest absolute fractional deviation from fitted spacing between neighboring occupied groups after accounting for their level difference.
- Both fitted arms use the same sealed held-out A1 candidates and their cached completions. The existing cautious emission logic consumes those completed maps. The winning candidate retains its original Sacrum index. The archived A1 map is the no-change output when the same candidate wins or a replacement fails the margin.
- Local pair evidence reuses the archived fold-appropriate V14.1 multinomial model for the outer and historical predictions. Inner validation fits the same pair model using only its 14 fitting anatomies. Tiny cluster evidence is excluded with the existing four-point and 0.12 reliability floors.

### 2.2 Setup

| Item | Value |
| --- | --- |
| Base | `ead945ccb15a7064ac7cc00fb48625c2c91c45a2` |
| Sealed held candidate scope | V14.1 A1, four D28 folds, four historical calibration anatomies, twelve retrospective anatomies |
| Fitting pool | The V13.9 J-Long/S2 raw pools were sealed for every fitting parent under the corresponding outer and inner priors. A1 only saved held expanded pools. Fitting therefore reuses the sealed split-local S2 inventory for both arms. Cautious maps are computed once where this inventory lacks a completed cache. Candidate generation stays frozen. |
| Margin | Inner validation compares 0, 0.25 and 0.75 times the fitting median positive score gap. Preserve the baseline if no positive inner gain meets the 1% damage and zero-new-catastrophe tests. Use the modal frozen outer policy for historical evaluation, with conservative ties. |
| Engineering targets | Overall ≥80%, assigned-only ≥90%, eligible L5 ≥80%, shifts ≤10% |
| Uncertainty | 10,000 paired anatomy-bootstrap draws, seed 142 |
| Allocation | `anest-dept`, four CPUs, evaluation job `54691789` completed in 2 min 16 s |
| Reproduction | [Exact commands](../../experiments/multi_anatomy/stage1_model_b_v14_2/REPRODUCE.md) |

### 2.3 Results

**Neither head meets the inner replacement criterion.** The final emitted maps match the archived A1 maps in all 44 anatomies.

**D28**

| Arm | Correct / target | Correct / assigned | Coverage | Part and level | Strict · 75% | Correct L5 | Shifts | Macro | Worst · median | A1 preserved · gained · damaged | R2/G0 damaged | New catastrophic | Recovered | Paired versus A1 pp |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| B0 | 30,353/34,023 (89.2%) | 30,353/32,568 (93.2%) | 95.7% | 30,106/34,023 (88.5%) | 468/526 · 455/526 | 25/28 (89.3%) | 1/28 (3.6%) | 88.6% | 0.0% · 97.2% | 30,353 · 0 · 0 | 904 | 0 | 0 | +0.00 [+0.00, +0.00] |
| B1 | 30,353/34,023 (89.2%) | 30,353/32,568 (93.2%) | 95.7% | 30,106/34,023 (88.5%) | 468/526 · 455/526 | 25/28 (89.3%) | 1/28 (3.6%) | 88.6% | 0.0% · 97.2% | 30,353 · 0 · 0 | 904 | 0 | 0 | +0.00 [+0.00, +0.00] |
| B2 | 30,353/34,023 (89.2%) | 30,353/32,568 (93.2%) | 95.7% | 30,106/34,023 (88.5%) | 468/526 · 455/526 | 25/28 (89.3%) | 1/28 (3.6%) | 88.6% | 0.0% · 97.2% | 30,353 · 0 · 0 | 904 | 0 | 0 | +0.00 [+0.00, +0.00] |

| Arm | Raw Oracle | Propagated Oracle | Perfect Oracle | Selected raw | Selected propagated | Raw regret | Propagated regret | Raw top 1 · 3 · 5 | Propagated top 1 · 3 · 5 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| B0 | 31378 | 31937 | 33509 | 29942 | 30353 | 1436 | 1584 | 29942 · 30284 · 30358 | 30353 · 30748 · 30888 |
| B1 | 31378 | 31937 | 33509 | 29942 | 30353 | 1436 | 1584 | 29724 · 30091 · 30091 | 30373 · 30748 · 30748 |
| B2 | 31378 | 31937 | 33509 | 29942 | 30353 | 1436 | 1584 | 29604 · 30254 · 30358 | 29940 · 30416 · 30520 |

**calibration**

| Arm | Correct / target | Correct / assigned | Coverage | Part and level | Strict · 75% | Correct L5 | Shifts | Macro | Worst · median | A1 preserved · gained · damaged | R2/G0 damaged | New catastrophic | Recovered | Paired versus A1 pp |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| B0 | 5,928/6,268 (94.6%) | 5,928/5,981 (99.1%) | 95.4% | 5,893/6,268 (94.0%) | 80/84 · 76/84 | 4/4 (100.0%) | 0/4 (0.0%) | 94.6% | 91.9% · 94.0% | 5,928 · 0 · 0 | 188 | 0 | 0 | +0.00 [+0.00, +0.00] |
| B1 | 5,928/6,268 (94.6%) | 5,928/5,981 (99.1%) | 95.4% | 5,893/6,268 (94.0%) | 80/84 · 76/84 | 4/4 (100.0%) | 0/4 (0.0%) | 94.6% | 91.9% · 94.0% | 5,928 · 0 · 0 | 188 | 0 | 0 | +0.00 [+0.00, +0.00] |
| B2 | 5,928/6,268 (94.6%) | 5,928/5,981 (99.1%) | 95.4% | 5,893/6,268 (94.0%) | 80/84 · 76/84 | 4/4 (100.0%) | 0/4 (0.0%) | 94.6% | 91.9% · 94.0% | 5,928 · 0 · 0 | 188 | 0 | 0 | +0.00 [+0.00, +0.00] |

| Arm | Raw Oracle | Propagated Oracle | Perfect Oracle | Selected raw | Selected propagated | Raw regret | Propagated regret | Raw top 1 · 3 · 5 | Propagated top 1 · 3 · 5 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| B0 | 5928 | 5930 | 6097 | 5928 | 5928 | 0 | 2 | 5928 · 5928 · 5928 | 5928 · 5930 · 5930 |
| B1 | 5928 | 5930 | 6097 | 5928 | 5928 | 0 | 2 | 5928 · 5928 · 5928 | 5928 · 5930 · 5930 |
| B2 | 5928 | 5930 | 6097 | 5928 | 5928 | 0 | 2 | 5928 · 5928 · 5928 | 5928 · 5930 · 5930 |

**retrospective**

| Arm | Correct / target | Correct / assigned | Coverage | Part and level | Strict · 75% | Correct L5 | Shifts | Macro | Worst · median | A1 preserved · gained · damaged | R2/G0 damaged | New catastrophic | Recovered | Paired versus A1 pp |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| B0 | 11,609/14,083 (82.4%) | 11,609/12,990 (89.4%) | 92.2% | 11,460/14,083 (81.4%) | 189/239 · 182/239 | 11/12 (91.7%) | 0/12 (0.0%) | 82.2% | 8.9% · 96.1% | 11,609 · 0 · 0 | 432 | 0 | 0 | +0.00 [+0.00, +0.00] |
| B1 | 11,609/14,083 (82.4%) | 11,609/12,990 (89.4%) | 92.2% | 11,460/14,083 (81.4%) | 189/239 · 182/239 | 11/12 (91.7%) | 0/12 (0.0%) | 82.2% | 8.9% · 96.1% | 11,609 · 0 · 0 | 432 | 0 | 0 | +0.00 [+0.00, +0.00] |
| B2 | 11,609/14,083 (82.4%) | 11,609/12,990 (89.4%) | 92.2% | 11,460/14,083 (81.4%) | 189/239 · 182/239 | 11/12 (91.7%) | 0/12 (0.0%) | 82.2% | 8.9% · 96.1% | 11,609 · 0 · 0 | 432 | 0 | 0 | +0.00 [+0.00, +0.00] |

| Arm | Raw Oracle | Propagated Oracle | Perfect Oracle | Selected raw | Selected propagated | Raw regret | Propagated regret | Raw top 1 · 3 · 5 | Propagated top 1 · 3 · 5 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| B0 | 11924 | 12264 | 13428 | 11391 | 11609 | 533 | 655 | 11391 · 11497 · 11885 | 11609 · 11630 · 12101 |
| B1 | 11924 | 12264 | 13428 | 11391 | 11609 | 533 | 655 | 11252 · 11497 · 11885 | 11603 · 11628 · 12101 |
| B2 | 11924 | 12264 | 13428 | 11391 | 11609 | 533 | 655 | 11135 · 11296 · 11703 | 11420 · 11626 · 12100 |


Top-1, top-3 and top-5 values sum the largest correct counts among each anatomy's first one, three or five candidates before the no-change decision. Regret uses the selected candidate after that decision. The emitted map is measured separately from the selected candidate's single-map utility.

| Anatomy | Qualified | B0 emitted | B1 emitted | B2 emitted | Propagated Oracle | B0 · B1 · B2 propagated Oracle rank |
| --- | --- | --- | --- | --- | --- | --- |
| s1123 | 1125 | 368 | 368 | 368 | 437 | 16 · 16 · 16 |
| s1391 | 885 | 0 | 0 | 0 | 884 | 15 · 15 · 14 |
| s1233 | 1443 | 770 | 770 | 770 | 836 | 11 · 12 · 12 |
| s1372 | 1168 | 104 | 104 | 104 | 548 | 8 · 14 · 18 |

### 2.4 Reading it

- **Propagated utility.** Before applying the no-change decision, B1 gains 20 top-1 completed points on D28 (30,373 versus 30,353). Its top-5 drops by 140 and its retrospective top-1 drops by six. The inner trials show zero positive gains and up to 26 damaged points.
- **Local contradictions.** B2 loses 413 top-1 completed D28 points and 189 retrospective points relative to B0. On s1123 its top candidate yields zero completed correct points versus 368 from the existing winner. On s1391 the 884-correct hypothesis rises only from rank 15 to 14. On s1372 its best completed candidate falls from rank 8 to 18. These local features fail to provide a reliable ranking benefit under the frozen candidate inventory.
- **Preservation.** Both policies retain all 30,353 correct D28 A1 labels and add zero catastrophic cases. The same 904 D28 R2/G0 labels remain damaged, exceeding the official 1% guard. No difficult anatomy crosses from below 20% to at least 20%.
- **Remaining bottlenecks.** On D28, the Perfect Oracle exceeds the propagated pool maximum by 1,572 correct points. The propagated pool exceeds the selected completed map by 1,584 points. On the retrospective cohort these gaps are 1,164 and 655. s1391 is a selection failure within the frozen representation. s1372 still has material candidate availability and selection gaps. s1123 and s1233 retain smaller gains within the existing pool.
- **Verification.** All 324 Stage 1 landmark tests passed. The review export verifies measured coordinates and original vertex indices for each of the four diagnostic anatomies and keeps evaluator-only labels in the evaluator payloads.

### 2.5 Files

| File | Contents |
| --- | --- |
| `fold-*/heads.json`, `historical/heads.json` | Coefficients, normalization, fitting parent IDs, inner metrics and margin decisions |
| `development.json`, `results.json`, `per_anatomy.csv` | Development freeze, exact measured results and per-anatomy counts |
| `review/actor/index_actor.html`, `review/evaluator/index.html` | Exact measured before-and-after maps with separate evaluator-only overlays |
| `MODEL_B_V14_2_REVIEW.zip.sha256` | Review archive checksum |

[Per-anatomy results and coefficient tables](PHASE1_MODEL_B_V14_2_PER_ANATOMY.md)

R2/H0 remains the scientific reference. The evaluated cohorts retain development exposure. Phase 1 remains open. Phase 2 is outside scope and clinical validation is `NOT_ESTABLISHED`.
