# Model B V13.4-B — Expanded Development Dataset and Cross-Validated Vertebral Numbering

This campaign extends numbering development to the existing D28 measured anatomies. The numbering folds use frozen upstream representations and no new acquisitions, network training, or confirmation anatomies.

## Result

**Retain the archived R2/H0 reference.** D28 added twelve compatible anatomies and improved direct propagation on JH under matched out-of-fold validation. The frozen JH/T3 choice reached 70.1% on D28 and 56.3% retrospectively. The higher retrospective score of JH/T4 does not change the frozen decision because it failed the development preservation guard. Phase 1 remains open. Clinical validation is NOT_ESTABLISHED.

## 1. Reconcile the direct-propagation benchmark

`replay_54593288.py` is the original supplemental implementation with SHA-256 `61a1e535ccd05b406c31bc2e734935ee30a6d85780f9f1b533880efc027fec88`. The replay checks sealed source hypotheses, the frozen geometry and the exact original Oracle subset.

**Criterion.** Recover all published metrics and account for every added or removed assignment through its original measured vertex index.

### 1.1 Method

Compare B2 and B3 before and after the same cautious propagation rule. Keep the confidence margin at 0.025 and use the frozen 3D extent evidence for propagation. Compute target transitions relative to the same qualified vertex indices.

### 1.2 Setup

| Item | Setting |
| --- | --- |
| Historical run | `54593288` |
| Base revision | `7ec9bbbb83489453f49e616c5be8c83ca8974dfb` |
| Replay | Jobs `54595581` and `54596257` |
| Path | `artifacts/stage1-model-b-v13-4a-20261207/b2-b3-propagation` |
| Domains | Four calibration anatomies and twelve development-exposed retrospective anatomies |

The reproduction commands are in the experiment folder. No anatomy was dropped from the original supplemental comparison.

### 1.3 Results

**Pass.** The numerical JSON and compound actor-freeze receipt reproduced exactly. R2/B2 reached 10,733 correct of 12,392 assigned points (86.6%). The accounting is 11,012 previous assignments plus 1,087 newly correct and 394 newly incorrect assignments, with 101 previous assignments removed. All 101 removed qualified points were previously wrong. `reconciliation.json` gives the original index lists. R2/B3 reached 10,225/12,117 assigned points (84.4%).

| R2 method | Correct / all | Correct / assigned | Strict / 239 | At 75% / 239 | L5 / 12 | Shifts / informative | Correct within Exact Perfect mask |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Historical H0 | 9,830/14,083 | 9,830/12,294 | 166 | 152 | 8 | 1/12 | 9,791/13,241 |
| B2 | 9,646/14,083 | 9,646/11,012 | 159 | 148 | 8 | 0/12 | 9,615/13,241 |
| B2 with propagation | 10,733/14,083 | 10,733/12,392 | 176 | 162 | 8 | 0/12 | 10,697/13,241 |
| B3 | 9,547/14,083 | 9,547/11,051 | 148 | 137 | 8 | 0/12 | 9,513/13,241 |
| B3 with propagation | 10,225/14,083 | 10,225/12,117 | 158 | 145 | 8 | 0/12 | 10,187/13,241 |

### 1.4 Reading it

- The withdrawn assignments explain the reported denominator. The original scientific metrics remain unchanged.
- Both propagated variants have zero retrospective cases below 20% and zero complete abstentions. The four calibration cases remain separate from the new development selection.

### 1.5 Files

| Artifact | Contents |
| --- | --- |
| `reconciliation.json` | Exact vertex-index transitions and source hash |
| `replay/results.json` | Reproduced per-anatomy outcomes |
| `replay/actor_freeze.json` | Reproduced actor receipts |

## 2. Freeze the measured cohorts and fitting evidence

`stage1_landmark_v134b_data` verifies the frozen measured clouds, and `stage1_landmark_v134b_priors` prepares the anatomy-level evidence.

**Criterion.** Exact measured coordinates and indices on all admitted development clouds, four complete representations and no anatomy overlap between roles.

### 2.1 Method

Intersect the V10.1 partition and V12 role receipts. Verify acquisition and Model A cloud lineage through the upstream actor loaders and V11.1 prediction manifests. Reuse sealed A0 and J0 and D16 JH predictions. Regenerate D12-Graph JH predictions from the frozen JH checkpoint, and R2 from frozen J0 and the archived V12 hard-affinity checkpoint and partition policy. A checked calibration R2 replay duplicates every archived array exactly. Save actual measured membership and semantic arrays for every admitted case.

### 2.2 Setup

| Setting | Value |
| --- | --- |
| Dataset | Sixteen D16 and twelve D12-Graph anatomies, with one measured scene per anatomy |
| Preparation | `54595579`, `54595580` |
| Inventory and geometry evidence | `54596006` |
| Outer folds | Four, SHA-256 seeded ordering within each source role, each fit 21 and validation seven |
| Inner folds | Three within each outer fitting subset |
| Scope | D16 has upstream fitting exposure. D12-Graph has frozen graph development exposure. |

### 2.3 Results

**Pass.** All twelve authorized additional anatomies were admitted with compatible A0, J0, JH and R2 measurements. The additional cohort contributes 144,213 measured vertices, and D28 contains 343,711. The added acquisitions contain 10,193 valid samples of 10,980 planned raster samples, with one Model A checkpoint and consistent physical sampling settings. Each held fold contains four D16 and three D12-Graph anatomies. The fold list was sealed before judging the new methods.

### 2.4 Reading it

- Fold-specific anatomical statistics and ranking are anatomy-disjoint. The upstream checkpoint history still precludes an independent end-to-end claim.
- R2 uses its own measured memberships in D28. The historical H0 replay retains the original fit priors and their historical transfer where applicable. Historical H0 is excluded from the new development ranker fitting and selection.

### 2.5 Files

| Artifact | Contents |
| --- | --- |
| `inventory.json` | Roles, source hashes, individual predictions, exact geometry digests, and frozen fold assignments |
| `R2_replay.json` | Exact V12 archive replay on one authorized calibration case |
| `evidence.json` | Checksums linking measured descriptors and evaluator-only anatomy evidence |
| `acquisition_audit.json` | Verified raster, capture, reconstruction and Model A lineage of the twelve added anatomies |

## 3. Measure fold-specific numbering and freeze the selected candidate

`stage1_landmark_v134b_run fold` fits all priors on the outer training list. `select` scores the sealed out-of-fold comparisons and refits on all D28. `evaluate_locked` seals both historical actor cohorts before opening their labels for this comparison.

**Criterion.** Preserve the preregistered overall, assigned-only, L5 and systematic-shift targets, and compare each candidate with its matched T1 outcome. Reject selection candidates that increase severe cases, complete abstentions, strict or high-coverage loss, or excessive damage against T1.

### 3.1 Method

| Arm | Procedure |
| --- | --- |
| H0 | Historical V13.2 map or replay using the historical fitted configuration |
| F0 | V13.2 consensus refit within the declared training anatomy set |
| T0 | Track-first B2 with current fold priors |
| T1 | T0 plus the same cautious direct propagation as job 54593288 |
| T2 | B3 plus the same direct propagation |
| T3 | T1 with bounded internodal repairs. Per-track alternatives include skipped observations, inserted slots, fragment joins and local gap changes. |
| T4 | T3 with fold-local legacy and anchor candidates and the revised deterministic score |
| T4 statistical | Same pool and mapping as T4 with anatomy-balanced ridge-regularized pairwise ranking |
| T5 | Nested development choice of ranker, uncertainty margin and propagation policy |
| T1 D16 | Matched T1 with only the D16 portion of the same outer fitting list |

The outer fit estimates median spacing, family offsets, track variability, reference gap, S1 bias and uncertainty, geometric relation profiles and family-specific start distributions from that fold's fitting IDs. The S1 residual interval is estimated from fitting-only leave-one-anatomy-out residuals. D16 and D28 priors give each anatomy equal weight, and sparse geometric relation estimates shrink toward pooled estimates.

Every inner train and validation comparison uses geometry priors estimated on its training IDs. Score the inner fitting pool to train a pairwise ranker, seal the inner validation hypotheses and derived confidence-policy outputs, then use their reference labels to choose the fixed candidate settings. Fit final outer ranking weights on the inner out-of-fold candidate utilities. Refit the selected variant on all D28 using development examples and the modal nested settings with preregistered tie handling. The ranker operates exclusively on measured coverage, ordinal agreement, anatomical compatibility, spacing, anchor residual, unexplained caudal observations and ambiguity across starts.

The Perfect Oracle applies one level per measured cluster, resolves ties toward the lowest numerical level and saves its exact correct-point mask. The Candidate-Pool Oracle picks one complete measured hypothesis per anatomy, using reference labels only after the actor seal. The three archived comparators remain separately labeled in the historical results.

### 3.2 Setup

| Item | Setting |
| --- | --- |
| Configuration | `experiments/multi_anatomy/stage1_model_b_v13_4b/protocol.json` |
| Bootstrap | 10,000 paired anatomy resamples, seed 6134 |
| Fixed gate | At least 80% overall, 90% assigned accuracy, 80% eligible L5 and at most 10% systematic shifts |
| Validation scope | 28 out-of-fold predictions, four calibration and twelve retrospective predictions |
| Allocation | `anest-dept`, `anest-dept-b`, `hpg-default`, one CPU per concurrent fold |

### 3.3 Results

#### Historical D16 numbering evidence

These J0 results are the sealed V13.4-A partial leave-one-anatomy-out comparison, which retained pooled V13.3 relationship distributions. They provide historical context and a different split and fitting protocol from the full D28 experiment.

| V13.4-A rule | Correct / 18,328 | Assigned | Strict / 75% numbered | Correct L5 / 16 | Correct in Exact Perfect mask / 18,131 |
| --- | ---: | ---: | ---: | ---: | ---: |
| B0 | 15,396 | 15,961 | 244 / 244 | 13 | 15,396 |
| B2 | 12,758 | 13,366 | 202 / 202 | 11 | 12,758 |
| B3 | 11,447 | 12,433 | 171 / 171 | 11 | 11,447 |
| B5 | 14,413 | 14,977 | 215 / 215 | 13 | 14,413 |

#### D28 out-of-fold numbering

Cells give exact correct and assigned counts, overall and assigned-only percentages, and strict/75%-coverage numbered structures. All use the same 34,023 qualified target points. The H0 rows on D28 replay the historical settings and carry D16 fitting exposure.

| Rule | A0 | J0 | JH | R2 |
| --- | --- | --- | --- | --- |
| H0 | 23,288/26,507 · 68.4%/87.9% · 357/325 | 24,615/26,690 · 72.3%/92.2% · 382/377 | 26,648/30,775 · 78.3%/86.6% · 430/409 | 24,855/27,119 · 73.1%/91.7% · 393/385 |
| F0 | 21,897/27,641 · 64.4%/79.2% · 337/307 | 24,426/28,480 · 71.8%/85.8% · 382/378 | 25,989/29,565 · 76.4%/87.9% · 423/402 | 25,367/29,802 · 74.6%/85.1% · 400/388 |
| T0 | 16,279/21,212 · 47.8%/76.7% · 263/238 | 22,539/24,459 · 66.2%/92.2% · 346/336 | 21,265/25,538 · 62.5%/83.3% · 340/319 | 20,678/24,358 · 60.8%/84.9% · 327/316 |
| T1 D16 | 19,182/24,474 · 56.4%/78.4% · 305/278 | 24,145/27,220 · 71.0%/88.7% · 372/361 | 19,210/23,414 · 56.5%/82.0% · 300/283 | 22,626/26,138 · 66.5%/86.6% · 349/334 |
| T1 | 18,384/23,416 · 54.0%/78.5% · 289/262 | 24,084/26,154 · 70.8%/92.1% · 369/358 | 22,918/27,364 · 67.4%/83.8% · 365/343 | 22,530/26,755 · 66.2%/84.2% · 357/342 |
| T1 ordinary | 18,408/23,513 · 54.1%/78.3% · 290/263 | 24,084/26,410 · 70.8%/91.2% · 369/358 | 23,019/27,465 · 67.7%/83.8% · 365/343 | 22,406/26,645 · 65.9%/84.1% · 356/341 |
| T1 best | 22,037/29,184 · 64.8%/75.5% · 337/302 | 25,330/29,571 · 74.4%/85.7% · 393/381 | 23,473/29,311 · 69.0%/80.1% · 372/350 | 23,574/29,379 · 69.3%/80.2% · 370/354 |
| T2 | 16,746/22,228 · 49.2%/75.3% · 262/233 | 22,396/24,894 · 65.8%/90.0% · 333/322 | 20,674/25,407 · 60.8%/81.4% · 314/296 | 20,119/23,810 · 59.1%/84.5% · 311/299 |
| T3 | 19,699/23,110 · 57.9%/85.2% · 304/279 | 23,966/24,905 · 70.4%/96.2% · 366/356 | 23,861/27,517 · 70.1%/86.7% · 380/359 | 20,397/22,349 · 60.0%/91.3% · 329/315 |
| T4 | 20,916/24,917 · 61.5%/83.9% · 329/299 | 25,823/27,702 · 75.9%/93.2% · 387/377 | 26,190/29,551 · 77.0%/88.6% · 420/397 | 24,285/25,996 · 71.4%/93.4% · 371/360 |
| T4 statistical | 5,293/5,369 · 15.6%/98.6% · 101/92 | 8,195/9,264 · 24.1%/88.5% · 141/137 | 982/2,070 · 2.9%/47.4% · 23/22 | 5,518/6,395 · 16.2%/86.3% · 100/92 |
| T5 | 21,719/26,216 · 63.8%/82.8% · 341/310 | 26,253/28,237 · 77.2%/93.0% · 399/390 | 26,359/30,155 · 77.5%/87.4% · 423/401 | 22,727/24,174 · 66.8%/94.0% · 355/343 |
| T5 best | 25,080/29,765 · 73.7%/84.3% · 384/349 | 28,152/30,482 · 82.7%/92.4% · 429/420 | 26,736/30,856 · 78.6%/86.6% · 430/407 | 27,786/30,724 · 81.7%/90.4% · 433/419 |

**The added anatomies improve support for the priors, and T1 benefits mainly on JH.** The held-fold spacing estimate uses 20–21 independent fitting anatomies versus 11–12 under the matched D16-only control. The L5 gap uses 21 versus 12. JH S1 bias across the four fits ranges from 18.67 to 19.90 mm after expansion, compared with 17.66 to 21.17 mm on D16 alone. R2 S1 bias ranges from 18.67 to 19.76 mm compared with 17.57 to 21.40 mm. The expanded spacing medians range from 29.69 to 30.80 mm, wider than the 29.36 to 29.69 mm of the D16-only control. The bounds reflect both sample composition and estimation variability.

**T1 raises coverage on each representation compared with T0, with uneven benefit from expanded training anatomy.** On matched folds, JH T1 gains 3,708 points over T1 D16 while R2 loses 96 and J0 loses 61. A0 loses 798. R2 T1 reaches 22,530 correct points and 357 strict numbered structures. F0 reaches 25,367 and 400, so the direct track-first propagation remains behind the fold-refitted legacy consensus there.

**Local ordinal alternatives increase clean-group availability on JH and R2 and have mixed end-to-end effects.** At least one retained clean group with two qualified clusters appears at 121 JH anatomy-level slots instead of 114 and at 117 R2 slots instead of 112, out of 140 possible slots per representation. T3 adds 943 correct points to JH/T1 but loses 2,133 points on R2 compared with R2/T1. Increasing candidate availability does not guarantee that the actor ranks the useful map first.

The matched pool audit first scores the old ordinal hypotheses and then adds only the new local ordinal hypotheses. It also scores the full union of all sealed candidates and output maps. It picks one complete map per anatomy with evaluator-only labels.

| D28 representation | Old ordinal Oracle | With local ordinal alternatives | Full sealed pool Oracle |
| --- | ---: | ---: | ---: |
| A0 | 25,005/34,023 | 26,046/34,023 | 29,687/34,023 |
| J0 | 26,463/34,023 | 27,619/34,023 | 29,951/34,023 |
| JH | 23,723/34,023 | 26,220/34,023 | 29,314/34,023 |
| R2 | 24,727/34,023 | 25,956/34,023 | 30,177/34,023 |

**The statistical score improves raw top-candidate selection on three of four inputs and loses useful coverage under the shared confidence rule.** On the same pool, raw point regret for the deterministic and statistical rankers is 4,433 versus 3,248 on A0, 2,590 versus 4,511 on J0, 3,219 versus 2,800 on JH, and 2,982 versus 2,367 on R2. Mean per-anatomy Kendall rank correlation changes from 0.362 to 0.415 on A0, 0.449 to 0.493 on J0, 0.495 to 0.531 on JH and 0.526 to 0.506 on R2. Raw regret measures the ranking decision before confidence filtering. With the same fixed margin, T4 statistical loses coverage substantially. The fitted logistic score differences tend to be smaller than the deterministic score differences. The nested T5 policy selected the statistical score on one of four folds each for J0 and R2 and on zero folds for A0 and JH.

For the JH inner validation predictions at regularization 0.05, setting the measured-support feature weight to zero changes the raw top-candidate totals by −9,125 correct points. Omitting same-level compatibility changes the total by −3,929 and omitting absolute anchor compatibility by −2,317. These are fixed-weight ablations across 84 inner predictions with repeated anatomy membership. They are descriptive sensitivity checks rather than estimates from 84 independent spines. The fitted coefficients and all feature omissions are in the inner ranking receipts.

**The development selection freezes JH/T3.** Its 23,861/34,023 correct points give 70.1% point-micro and 72.5% anatomy-macro accuracy. Assigned accuracy is 86.7%, coverage 80.9%, and the conditioned result is 23,852/33,300 (71.6%). It recovers 380/526 strict and 359/526 high-coverage structures. It preserves the acceptable shift rate at 2/27 and attains 21/28 correct L5 starts. One anatomy has no assignments, four are below 20%, six are below 50% and twelve are below 80%. The worst case is 0% and the median is 82.8%.

JH/T3 improves by 2.77 points over JH/T1 in point-micro accuracy (paired 95% interval −0.51 to +8.89) and 4.44 points in anatomy-macro accuracy (−0.43 to +12.49). It damages 112 of 22,918 previously correct points and reduces complete abstentions from two to one. Higher-scoring JH/T4 and JH/T5 damage 1,028 and 1,082 of those points, exceeding the frozen 1% guard. JH/T5 adds three strict structures and four high-coverage structures relative to JH/T4, while its assigned accuracy falls from 88.6% to 87.4%. The calibrated settings do not consistently improve the accuracy–coverage trade-off. The fixed margin particularly hurts the statistical verifier. On JH the median gap between its first two candidates is approximately 0.000000008 versus 0.00474 for the deterministic score, while the margin is 0.025.

| JH stratum | Qualified points | T1 D16 correct / assigned | T1 correct / assigned | Locked T3 correct / assigned |
| --- | ---: | ---: | ---: | ---: |
| Original D16 | 18,328 | 10,530/11,966 | 12,012/13,842 | 12,771/14,045 |
| Added D12-Graph | 15,695 | 8,680/11,448 | 10,906/13,522 | 11,090/13,472 |

| Outer fold | Qualified points | JH/T1 D16 correct | JH/T1 correct | JH/T3 correct | JH/T3 below 20% |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0 | 9,745 | 5,827 | 7,408 | 7,407 | 1/7 |
| 1 | 8,372 | 4,552 | 6,129 | 6,355 | 1/7 |
| 2 | 7,342 | 4,172 | 4,851 | 5,638 | 0/7 |
| 3 | 8,564 | 4,659 | 4,530 | 4,461 | 2/7 |

#### Original four-anatomy calibration

All arms use 6,268 qualified points and 84 eligible structures. Each cell gives correct points / assigned points and strict / 75%-coverage recoveries.

| Rule | A0 | J0 | JH | R2 |
| --- | --- | --- | --- | --- |
| H0 | 5,668/5,793 · 75/68 | 5,901/5,947 · 78/73 | 5,871/5,944 · 76/72 | 5,997/6,046 · 82/78 |
| C4 archived | 5,804/5,929 · 77/69 | 5,955/6,001 · 81/75 | 5,980/6,054 · 77/73 | 5,601/5,649 · 75/71 |
| B5 archived | 5,494/5,613 · 73/65 | 4,972/5,007 · 64/59 | 5,902/5,975 · 74/70 | 5,660/5,701 · 76/73 |
| F0 | 4,082/4,206 · 57/51 | 5,936/5,983 · 79/74 | 6,000/6,073 · 77/73 | 5,998/6,047 · 82/78 |
| T0 | 2,424/4,935 · 32/29 | 5,541/5,570 · 74/70 | 4,741/4,807 · 64/60 | 3,924/3,973 · 55/55 |
| T1 D16 | 2,751/5,409 · 36/33 | 4,888/4,923 · 71/65 | 5,864/5,937 · 76/72 | 4,296/4,545 · 63/63 |
| T1 | 2,800/5,458 · 37/33 | 5,853/5,888 · 80/74 | 5,837/5,910 · 74/70 | 4,299/4,358 · 63/63 |
| T1 ordinary | 2,800/5,458 · 37/33 | 5,853/5,888 · 80/74 | 5,837/5,910 · 74/70 | 4,299/4,358 · 63/63 |
| T1 best | 2,982/5,767 · 39/35 | 5,853/5,920 · 80/74 | 5,838/5,972 · 74/70 | 5,935/6,068 · 80/78 |
| T2 | 2,802/5,405 · 37/33 | 5,217/5,250 · 68/63 | 4,631/4,652 · 58/54 | 4,894/4,925 · 66/65 |
| T3 | 2,799/3,854 · 37/33 | 5,742/5,777 · 79/74 | 5,776/5,849 · 72/68 | 4,362/4,399 · 63/60 |
| T4 | 5,461/5,609 · 72/64 | 5,854/5,901 · 78/73 | 5,216/5,239 · 67/64 | 5,986/6,026 · 82/79 |
| T4 statistical | 139/140 · 2/2 | 2,292/2,315 · 30/26 | 1,086/1,101 · 15/14 | 833/845 · 12/11 |
| T5 | 5,461/5,609 · 72/64 | 5,983/6,030 · 81/76 | 5,251/5,274 · 69/66 | 6,003/6,044 · 82/79 |
| T5 best | 5,671/5,918 · 75/67 | 5,996/6,043 · 82/76 | 5,451/5,990 · 71/67 | 6,014/6,063 · 83/79 |

#### Original twelve-anatomy retrospective cohort

All arms use 14,083 qualified points and 239 eligible structures. Cells retain the calibration-table format.

| Rule | A0 | J0 | JH | R2 |
| --- | --- | --- | --- | --- |
| H0 | 7,867/9,555 · 128/114 | 9,727/12,260 · 162/150 | 9,498/11,423 · 159/150 | 9,830/12,294 · 166/152 |
| C4 archived | 11,251/12,314 · 181/167 | 9,766/12,494 · 163/151 | 10,068/12,502 · 166/156 | 9,817/11,079 · 167/158 |
| B5 archived | 8,296/8,951 · 137/126 | 9,081/11,338 · 150/139 | 8,673/10,929 · 141/132 | 8,764/10,538 · 140/130 |
| F0 | 8,827/11,577 · 140/127 | 9,817/10,998 · 163/150 | 9,143/9,965 · 148/144 | 9,718/11,141 · 164/150 |
| T0 | 7,617/9,751 · 121/111 | 7,226/9,073 · 118/107 | 7,543/10,565 · 124/115 | 9,833/11,145 · 162/151 |
| T1 D16 | 6,428/10,966 · 107/98 | 9,387/11,305 · 149/143 | 9,041/11,030 · 142/134 | 10,752/12,398 · 176/163 |
| T1 | 8,333/10,689 · 133/122 | 8,019/10,099 · 130/118 | 8,342/11,699 · 132/124 | 10,762/12,415 · 177/163 |
| T1 ordinary | 8,335/10,691 · 133/122 | 8,015/10,095 · 130/118 | 8,342/11,699 · 132/124 | 10,757/12,410 · 177/163 |
| T1 best | 8,875/11,872 · 137/125 | 10,529/12,811 · 170/158 | 9,097/12,975 · 139/129 | 10,984/12,900 · 184/170 |
| T2 | 8,076/10,614 · 124/115 | 9,276/10,364 · 143/134 | 8,928/11,915 · 139/130 | 10,240/12,060 · 157/144 |
| T3 | 7,604/8,753 · 119/111 | 7,368/9,315 · 120/108 | 7,931/9,919 · 124/116 | 9,685/10,848 · 156/142 |
| T4 | 10,165/11,127 · 172/161 | 8,661/9,575 · 149/139 | 11,430/12,596 · 187/177 | 9,919/11,343 · 170/156 |
| T4 statistical | 512/527 · 11/9 | 451/458 · 6/5 | 1,958/1,968 · 27/25 | 2,405/2,612 · 37/30 |
| T5 | 10,257/11,541 · 173/162 | 8,577/9,914 · 150/140 | 11,777/13,206 · 190/180 | 10,343/11,771 · 174/160 |
| T5 best | 10,790/12,175 · 179/165 | 10,058/12,593 · 172/161 | 11,781/13,272 · 190/180 | 11,544/12,991 · 192/178 |

**The locked candidate passes the four numerical criteria on calibration and falls below them on retrospective target accuracy, assigned accuracy and L5 starts.** In calibration JH/T3 achieves 5,776/6,268 (92.2%) overall, 5,776/5,849 (98.8%) assigned and 4/4 correct L5 starts, with no systematic shift. It reaches 72/84 strict and 68/84 high-coverage structures. On the twelve retrospective anatomies it reaches 7,931/14,083 (56.3%) overall and 7,931/9,919 (80.0%) assigned, with 8/12 correct L5 starts and 1/11 systematic shifts. It attains 124/239 strict, 116/239 high-coverage, 5/12 exact chains and 7,910/13,398 (59.0%) Oracle-conditioned accuracy. There are zero complete abstentions and 3, 5 and 7 cases below 20%, 50% and 80% respectively. The worst case is 0.2% and the median 62.7%.

R2/H0 attains 9,830/14,083 (69.8%) overall. The locked comparison is −13.48 percentage points versus R2/H0 (paired retrospective 95% interval −43.24 to +17.84). R2/T1 remains a competitive diagnostic branch at 10,762/14,083 (76.4%) with zero severe cases below 20% and zero systematic shifts. Using only D16 priors it attains 10,752/14,083 (76.3%). Re-estimating R2/T1 on all D28 changes the total by ten correct points. JH/T4 attains an exploratory 11,430/14,083 (81.2%), 90.7% assigned accuracy, 10/12 correct L5 and 0/12 shifts. It failed the prespecified development preservation guard and has a 5.4% worst case. The historical results do not change the frozen candidate.

### 3.4 Reading it

- D28 improves the anatomical prior support count. Its practical benefit to direct propagation is concentrated on JH and appears in both source strata. R2 and J0 do not show the same matched out-of-fold gain.
- Local ordinal repair increases the availability of clean L2/L3 grouping hypotheses in some anatomy-level slots. On s1372, neither the eligible R2 nor JH alignment produces a clean L3 group of the four qualified candidates. The expanded verifier pool cannot close the gap to perfect membership.
- On s0344 the locked JH/T3 fixes the +1 shift in JH/H0 and reaches 1,419/1,462. It repeats the unresolved local error on s1233 at 568/1,443, and recovers 560/916 on s1395. On the control s1404 it imposes a −1 global shift and reaches only 2/990. Both verifiers could rank a 978-point candidate first on that control. This separates availability from absolute-start decision quality.
- All D28 anatomies have a Perfect level ceiling of at least 80% on each frozen representation. On the twelve retrospective anatomies, s0727 is below 80% on all four. Its Perfect ceilings are 63.8% on A0, 69.3% on J0, 79.0% on JH and 69.8% on R2. The anatomy is included in every primary result.
- JH is the highest anatomy-macro representation among candidates that met the prespecified preservation guards. R2 is more stable for the direct propagation arm in the retrospective results. The simple ranker shows some ability to order candidates, but shared score margins need calibration before it can serve as a reliable final decision.
- Retain R2/H0 as the reference. Neither the locked rule nor the evidence from development allows a reliability claim on fresh independent anatomy.

### 3.5 Files

| File | Contents |
| --- | --- |
| `fold-*/configuration.json`, `fold-*/inner-*` | Training-only priors, grouped ranking, coefficients, ablations and frozen confidence policies |
| `development.json`, `fold-*/evaluation.json` | Out-of-fold results, preservation, strict matching, paired intervals and exact Oracle manifests |
| `locked/configuration.json`, `historical_evaluation.json` | Frozen selected configuration, calibration and retrospective comparisons |
| `matched_pool_audit.json` | Matched old, expanded ordinal and complete whole-map Oracle comparisons across cohorts |
| `metrics_per_anatomy.csv` | Exact counts and paired-domain metrics for all cohort, representation and method combinations |

[Per-anatomy report](PHASE1_MODEL_B_V13_4B_PER_ANATOMY.md) · [Reproduction commands](../../experiments/multi_anatomy/stage1_model_b_v13_4b/REPRODUCE.md)

## 4. Verify and package the measured results

`stage1_landmark_v134b_review` reuses the archived WebGL pages and indexes. The exported actor maps carry measured anatomy and numbering. Evaluator pages additionally carry reference, Oracle and error overlays.

**Criterion.** Export exact original indices and coordinates for each documented cohort, retain separate actor and evaluator payloads, and verify the package contents against a SHA-256 inventory.

### 4.1 Method

Render one page per anatomy from the sealed actor maps. Reuse the existing method controls, with options built from each anatomy's exported methods. Verify every NPZ, CSV and PLY map against the input measured cloud during export. Package the frozen numerical data, reports, source code and tests. Independent Chromium checks were deferred because the viewer infrastructure was reused and the owner prioritized the measured results.

### 4.2 Setup

| Item | Setting |
| --- | --- |
| Artifact root | `/blue/lampotan/share/vinhnguyen1/cssalt-sonogym/artifacts/stage1-model-b-v13-4b-20261208` |
| Outer fold run | `54597171`, one core per fold |
| Locked scoring | `54596489` |
| Matched candidate-pool audit | `54597793` |
| Regression and review | `54596888` |

[Reproduction commands](../../experiments/multi_anatomy/stage1_model_b_v13_4b/REPRODUCE.md)

### 4.3 Results

The measured review covers all 44 authorized anatomies and 554,673 vertices. The exporter reread and verified 1,584 NPZ, CSV and PLY maps against the original geometry, vertex indices, and frozen memberships. The maps cover H0, T1 and T3 for all four representations. All 298 regression tests passed. A representative pair of viewer pages passed JavaScript parsing and actor/evaluator payload isolation checks. The actor and evaluator indexes have separate payload trees.

### 4.4 Reading the evidence

The package retains the locked JH/T3 predictions and exploratory maps for research inspection. The retained reference is archived R2/H0. Historical results are development-exposed. The legacy replay, per-anatomy records, and exact masks allow the reported denominators to be checked directly.

### 4.5 Files

The HiPerGator release includes `MODEL_B_V13_4B_REVIEW.zip`, its SHA-256 sidecar, and the member-level `SHA256SUMS` inside the archive. The measured review entry points are `review/actor/index_actor.html` and `review/evaluator/index.html`. The package also includes `review/review_manifest.json`, `regression.txt`, and `slurm_accounting.psv`. The initial fold failure is retained in the logs. The resumed folds completed using the validated cached predictions after the serialized metadata issue was corrected.
