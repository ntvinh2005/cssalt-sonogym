# Phase 1 Model B V13.5-A

V13.5-A tests descriptor-level augmentation and hypothesis ranking on D28. The input is the same measured anatomy, frozen Model A geometry and frozen Model B clusters used by V13.4-B.

## Result

**Ranker-specific emission improves measured numbering. Synthetic augmentation adds a smaller, inconsistent gain. Retain R2/H0 as the scientific reference.**

| Step | Comparison | Result |
| --- | --- | --- |
| Archived inputs | Original counts and exact Oracle masks | All 44 anatomies reproduced |
| Augmented priors | Unchanged deterministic T4 | JH gained 45 points at K50 and lost 866 at K10 |
| Measured D28 | R2 S5-K50 vs S2 | 28,358 vs 28,140 correct of 34,023 |
| Preservation | R2 S5-K50 vs matched T1 | 113 correct labels damaged within the limit of 225 |
| Locked retrospective | R2 S5-K50 vs H0 | 11,633 vs 9,830 correct of 14,083 |
| Engineering | All four prespecified criteria | Retrospective assigned accuracy and L5 identification below target |

The strongest result is the scale correction. Synthetic controlled hypotheses can improve raw recognition on a fixed pool. Larger synthetic budgets do not consistently improve it. The selected method improves retrospective numbering while severe local errors still occur.

## 1. Reproduce V13.4-B and freeze the development comparison

`stage1_landmark_v135a_run audit` verifies archive receipts. `verify_baseline` recomputes the selected comparators, Perfect Oracle masks and the Candidate-Pool Oracle from the original measured indices.

**Criterion.** Match the frozen partitions and reproduce the archived exact counts. Keep retrospective outcomes out of all fitting and selection.

### 1.1 Method

- Retain the four V13.4-B outer folds. Each has 21 fitting and seven validation parents. The inner fits retain 14 fitting and seven validation parents.
- Use JH as the principal representation and R2 for robustness. Retain R2/H0 as the scientific reference.
- Read geometry and cluster memberships from the sealed V13.4-B artifact root. Score out-of-fold actor maps only after writing their checksums.
- Recompute the Perfect Oracle using the archived deterministic level tie break. Count exact intersections with original vertex indices.
- Separate original measured validation and evaluator-generated stress comparisons. The historical cohorts have prior development exposure.

### 1.2 Setup

| Setting | Value |
| --- | --- |
| Source code | `ecd38461ddf57f0edd5a98e1d5b2ab94ba0ea252` |
| Source artifact | `/blue/lampotan/share/vinhnguyen1/cssalt-sonogym/artifacts/stage1-model-b-v13-4b-20261208` |
| Release | `/blue/lampotan/share/vinhnguyen1/cssalt-sonogym/artifacts/stage1-model-b-v13-5a-20261208` |
| Archive roster | D16 plus D12-Graph, four historical calibration and twelve retrospective |
| Denominator | 34,023 qualified target points and 526 structures in measured D28 |
| Runtime | `cssalt-sonogym-runtime/envs/sonogym`, CPU only |
| Jobs | Outer fitting `54606890`, resumed scoring `54609039`, baseline `54606871`, locked evaluation `54609063`, review `54609066`, tables `54609067` |

[Resolved commands](../../experiments/multi_anatomy/stage1_model_b_v13_5a/REPRODUCE.md)

### 1.3 Results

**Verdict: archive replay passes.** Each of the 44 measured anatomies matches its sealed target counts, candidate-pool maximum and exact Perfect Oracle arrays. In the 28 D28 validation anatomies, JH/T4 reproduces 26,190/34,023 correct with 29,551 assignments. JH/T4 statistical reproduces 982/34,023 correct with 2,070 assignments. The archived JH/T5 has 26,359 correct points and 30,155 assignments.

The original JH statistical score has a median top logit of 16.18 and median linear top-two gap of 0.1591. After the sigmoid, the median gap is 7.65 × 10⁻⁹. The median deterministic gap is 0.00474. The large positive logits account for compression under the sigmoid independently of the historical margin of 0.025. On the same JH candidate pool, the original statistical ranking reaches 26,318 correct before filtering versus 25,899 for deterministic ranking. The raw candidate maximum is 29,118. The ranker was already selecting slightly better maps even as the old emission rule discarded almost all assignments.

### 1.4 Reading it

- D28 out-of-fold results measure numbering with the original anatomy held out of statistical fitting. Upstream representations retain their historical development exposure.

### 1.5 Files

| File | Contents |
| --- | --- |
| `archive.json` | Verified source receipts, roles, folds and comparator totals |
| `baseline_verified.json` | Exact-index replay counts, Oracle masks and original ranking scores |

## 2. Compare synthetic budgets and ranker-specific confidence

`stage1_landmark_v135a_run fold` creates training descendants, fits priors and rankers, seals the held maps and scores them. Fold and role are inputs to the deterministic generator seed.

**Criterion.** Preserve the V13.4-B guard against matched T1. The engineering targets remain 80% correct over all qualified target points, 90% correct among assignments, at least 80% correct eligible L5 starts and at most 10% systematic shifts.

### 2.1 Method

| Arm | Priors | Ranker | Confidence |
| --- | --- | --- | --- |
| S0 | Original | Deterministic T4 | Archived margin and cautious propagation |
| S1 | Synthetic geometry mixture | Deterministic T4 | Archived margin and cautious propagation |
| S2 | Original | Original training candidate preferences | Linear score with grouped calibration |
| S3 | Original | Original and synthetic observation preferences | Linear score with grouped calibration |
| S4 | Original | Original and controlled alternative hypothesis preferences | Linear score with grouped calibration |
| S5 | Original | Original, synthetic observation and controlled alternative hypothesis preferences | Linear score with grouped calibration |
| S6 | Synthetic geometry mixture | Synthetic and controlled preferences, with measured candidate features refit under mixed priors | Linear score with grouped calibration |

- Geometry changes move entire vertebral groups, with local spacing and family displacement limited by the fitting parents. Median and quantile descriptors move together. Rejected geometry variants are counted.
- Observation changes retain parent-qualified ownership. Synthetic fragments split the support counts without adding measurements. Unsupported look-alikes have zero qualified support. An independently generated held-parent stress set uses disjoint seeds and a stronger severity range. The separately scheduled extreme-anchor diagnostic scales the fitting-derived anchor range by 2.5.
- Geometry-only variants estimate distribution proposals for spacing, family offsets, relation features and start gaps. Their robust statistics contribute 20% to each mixed statistic. The original bias correction and residual uncertainty remain fitted on measured data. Equal numbers of geometry variants contribute per represented parent. The statistical weight remains capped even as the budget increases.
- Pairwise utility is the fraction of qualified target support receiving the right level. Preferences below 0.015 are excluded. Original anatomy weights are equal. Within each anatomy, synthetic sources receive either 25% or 50% of the weight, selected in inner validation. Controlled alternatives are constructed from natural hypotheses, with unknown assignments at out-of-scope levels. The ranker receives the same nine actor features for both.
- Fit the existing regularized logistic objective with penalties 0.05 and 0.50. Candidate ranking uses the linear score. The confidence margins are 0, 0.25, 0.75 and 1.50 times the fitting-only median positive top-two gap. Choose the settings on original inner validation anatomies. Preserve best-estimate and conservative outputs.
- Synthetic training uses the existing longitudinal track-first proposals with smaller search beams. All measured experiments use the archived T4 search settings. S6 reuses S5's synthetic features computed under the original fitting priors and recomputes its original measured candidate examples under the mixed priors.
- Compare the raw candidate pool within each prior fit. The measured pools contain only actor-generated hypotheses. After the raw decision, score the confidence filtering and propagation steps separately.

### 2.2 Setup

| Setting | Value |
| --- | --- |
| Budgets | K0, K10 and K50, with nested draw indices |
| Primary | JH S0–S6 |
| Robustness | R2 S0, S1, S2, S5 and S6 |
| Protocol | `experiments/multi_anatomy/stage1_model_b_v13_5a/protocol.json` |
| Bootstrap | 10,000 paired parent-anatomy draws, seed 6134 |
| Synthetic data | Descriptor transforms and evaluator-only lineage. No generated ultrasound or measured geometry. |

### 2.3 Results

**Verdict: the statistical comparison improves absolute numbering on the measured cohort, with a smaller and inconsistent incremental augmentation effect.** JH/S2 reaches 27,038/34,023 (79.47%) after score-specific calibration, up from 26,190/34,023 (76.98%) for JH/S0. R2/S2 reaches 28,140/34,023 (82.71%), up from 24,285/34,023 (71.38%). S2 uses original hypothesis preferences. Paired 95% point-micro intervals for the S2 improvement over S0 are +0.20 to +5.49 percentage points for JH and +3.13 to +22.40 for R2. The raw archived JH ranking in §1.3 isolates the mismatch between useful statistical ordering and the old emission policy.

- Geometry-only S1-K50 adds 45 correct points on JH and 274 on R2. JH S1-K10 loses 866 points. The JH raw verifier pool contains 29,118 correct points under original priors and 29,110 under augmented K50 priors. R2's corresponding maxima are 30,063 and 29,995. JH has 121 clean paired positions at both K0 and K50. R2 changes from 117 to 116. The data show little improvement in candidate availability.
- JH S3 adds 26 and 23 correct points to S2 at K10 and K50. Controlled hypotheses in JH/S4-K10 add 326 final correct points and reduce raw regret from 2,412 to 1,996 points in the identical verifier pool. S4-K50 falls below S2. Adding both synthetic sources in JH S5 leaves 26,935 correct points at both budgets. JH S6-K50 reaches 27,348, while S6-K10 reaches 26,300. The scaling curves are nonmonotonic.
- R2 S5-K50 adds 218 emitted correct points over S2. On the shared 30,063-point verifier pool it improves the raw top map from 27,696 to 28,106 correct and reduces regret from 2,367 to 1,957. The chosen emission map preserves the raw correct count before propagation, and propagation adds a net 252 correct points. The 3,191-point gap between the candidate pool and the 33,254-point Perfect Oracle remains. The improvement over S2 is +0.64 percentage points with a paired 95% interval of 0.00 to +2.05. For JH S4-K10 the corresponding interval is 0.00 to +3.06. These intervals touch zero.
- R2 S5-K50 preserves the prespecified development guard relative to R2/T1. It preserves 22,417/22,530 previously correct points. The 113 damaged points are within the allowance of 225. It corrects 3,295 previously wrong assignments and gets 2,646 previously unassigned points right. It newly assigns 1,819 points incorrectly. It gives 443/526 strict and 427/526 high-coverage structures, with one complete abstention and four cases below 20%. Its 3/27 systematic shifts (11.1%) miss the 10% engineering target. The other engineering rates are 28,358/34,023 overall, 28,358/31,083 assigned and 23/28 eligible L5 starts. Its median anatomy accuracy is 97.4% and its worst is 0%.
- R2 S6-K50 also clears the preservation guard and reaches 28,199/34,023. All JH settings exceed the damage allowance against JH/T1. This includes the better-ranked JH/S4-K10, with 458 damaged points against the allowance of 229.
- Initial and resumed jobs preserve the failed logs and reusable statistical fitting receipts. The second attempt fit all nested and outer models before an evaluator configuration-key mismatch. The resumed job read the sealed configuration and reused the fitted model receipts.

The full comparisons, ranker coefficients and held-parent robustness measurements appear in the numerical tables and the release.

### 2.4 Reading it

- The synthetic sample count measures computational augmentation. The independent anatomy count stays fixed.
- A gain over S0 can include confidence-policy changes. Comparisons against S2 isolate ranker augmentation.
- The held-parent stress suite tests known perturbations on retained measured support. On R2, S5-K50 raises single-track loss from 20,958/25,838 (81.1%) to 21,470/25,838 (83.1%) against S2. The adjacent-level perturbation gains 184 correct points. Duplicate corruption gains 217 correct points. Internal-level loss and ordinary anchor corruption tie S2 at 19,375/25,796 and 17,465/34,023 respectively.
- Augmentation leaves the principal weaknesses under stress. On R2, caudal loss gives 16,149/27,822 (58.0%) and combined corruption gives 21,432/31,170 (68.8%), each lower than matched S2. On JH, the combined category falls from 20,019/31,369 (63.8%) with S2 to 16,237/31,369 (51.8%) with S5-K50. The synthetic comparisons measure sensitivity under prescribed perturbations. At 2.5 times the fitted anchor residual range, R2 S5-K50 reaches 8,425/34,023 (24.8%) with 16 complete abstentions. R2 S2 reaches 9,161/34,023 (26.9%) with the same abstention count. The extreme category was kept outside fitting and selection.

### 2.5 Files

| File | Contents |
| --- | --- |
| `fold-*/JH`, `fold-*/R2` | Parent and descendant manifests, fitted distributions, coefficients and grouped confidence trials |
| `fold-*/actor`, `fold-*/evaluator` | Disjoint measured predictions and exact reference-derived Oracle masks |
| `development.json` | Out-of-fold metrics, selection, preservation and bootstrap comparisons |
| `diagnostics.json` | Preservation frontier, intervals against S2 and five retrospective failure cases |
| `descendant_audit.json` | Parent-disjoint ancestry, effective anatomy counts, transform quantiles and weight checks |
| `scaling_and_preservation.png` | JH scaling curves and accuracy versus baseline damage |
| `synthetic_stress.json`, `extreme_anchor.json` | Separate held-parent transformations and retained-support results |
| `metrics_per_anatomy.csv` | Exact measured counts by role, parent, representation and rule |

## 3. Freeze, score and package the measured comparison

`stage1_landmark_v135a_run historical` freezes the next diagnostic comparison from D28 before refitting and reading historical labels. `review` reuses the indexed measured viewer.

**Criterion.** Use the unchanged V13.4-B guard. Require no increase in below-20% anatomies, complete abstentions or shifts, at most 1% loss of the baseline's correct points, and no loss of strict or 75%-coverage recovery. If no candidate qualifies, freeze the best development result for diagnostic replay.

### 3.1 Method

- Select on the original D28 out-of-fold predictions. Refit the chosen setting on development parents. Use the modal inner-training settings with deterministic tie handling.
- Retain the locked historical evaluation from the four calibration and twelve retrospective anatomies.
- Export the measured maps using the exact original indices. Use separate actor and evaluator viewer payloads. A representative pair contained 14,606 measured vertices and 32 selectable views. The actor payload excluded all offline fields and the evaluator payload carried them. The 302 landmark regression tests passed. The existing browser viewer and exact-index exporter were reused without a new Chromium run.

### 3.2 Setup

| Setting | Value |
| --- | --- |
| Computational allocation | `anest-dept`, `anest-dept-b`, up to four CPU cores |
| Calibration and retrospective | Four and twelve measured anatomies |
| Scope | Historical comparison and separate stress tests. Phase 1 remains open. Clinical validation is `NOT_ESTABLISHED`. |

### 3.3 Results

**Verdict: the frozen method improves retrospective numbering and misses the full engineering gate.** The chosen R2/S5-K50 ranker used 28 D28 parents and 1,400 accepted descendants. The modal training settings were regularization 0.05, 25% total synthetic weight, cautious propagation, and zero additional margin. The outer validation guard passed. The historical cohorts were scored after this selection and refit.

| Cohort | Method | Correct / all | Correct / assigned | Strict / 75% | L5 | Systematic shifts |
| --- | --- | --- | --- | --- | --- | --- |
| Calibration | R2/H0 | 5,997/6,268 (95.68%) | 5,997/6,046 (99.19%) | 82/84 · 78/84 | 4/4 | 0/4 |
| Calibration | R2/S5-K50 | 6,014/6,268 (95.95%) | 6,014/6,063 (99.19%) | 83/84 · 79/84 | 4/4 | 0/4 |
| Retrospective | R2/H0 | 9,830/14,083 (69.80%) | 9,830/12,294 (79.96%) | 166/239 · 152/239 | 8/12 | 1/12 |
| Retrospective | R2/S5-K50 | 11,633/14,083 (82.60%) | 11,633/13,107 (88.75%) | 195/239 · 181/239 | 9/12 | 0/12 |

The retrospective comparison with H0 is +12.80 percentage points with paired 95% bounds of +1.57 to +33.09. This compares the complete new statistical and augmentation procedure with H0. The D28 S5-K50 versus S2 result is the controlled estimate of augmentation within that procedure. Within the Perfect Oracle the retrospectively numbered count rises from 9,791/13,241 (73.94%) to 11,592/13,241 (87.55%). The selected model assigns 13,107/14,083 (93.07%) points. It reduces the number of cases below 20% from two to one and raises the median anatomy accuracy from 90.79% to 96.16%. The exact-index retrospective comparison preserves 9,826/9,830 correct H0 labels. It corrects 1,207 previously wrong points and 600 previously unassigned points. It introduces 258 errors including four damaged correct labels. Its worst anatomy still reaches only 7.36%. Off-by-more-than-one errors increase from 322 to 413 despite lower aggregate error.

| Retrospective anatomy | H0 correct | New correct / qualified | Best raw candidate | Perfect Oracle | Evidence |
| --- | --- | --- | --- | --- | --- |
| s0344 | 4 | 1,430/1,462 | 1,430 | 1,447 | Correct L5 and the best available candidate selected |
| s1372 | 84 | 86/1,168 | 289 | 1,051 | No clean L3 group despite four qualified clusters. The raw selection scores 84. Propagation adds two correct points. |
| s1233 | 775 | 878/1,443 | 878 | 1,300 | Correct L5 and no raw ranking regret. No clean L3 group despite five qualified clusters. |
| s1395 | 634 | 714/916 | 714 | 779 | Best raw selection and incomplete start recovery |
| s1404 | 980 | 980/990 | 980 | 985 | Previous success preserved |

The stored exact membership mask identifies one representation-limited retrospective anatomy, s0727. The gaps on s1372 and s1233 primarily sit between frozen cluster recoverability and available candidate maps. A further ranker fit cannot recover hypotheses absent from a fixed pool. These exposed cases support a failure diagnosis. The experiment cannot identify how much adding independent anatomical diversity would improve the model.

### 3.4 Reading it

- The historical replay reports generalization only to development-exposed measurements.
- Keep R2/H0 as the scientific reference pending independent confirmation. This campaign supplies evidence for proceeding cautiously with existing measured data. It leaves the decision to collect more anatomy open because both residual candidate-generation defects and the value of genuine diversity remain unresolved.

### 3.5 Files

| File | Contents |
| --- | --- |
| `locked/configuration.json`, `historical.json` | Configuration frozen before historical scoring and full evaluation |
| `retrospective_h0_preservation.json` | Exact changed-point comparison with the scientific reference |
| `review/actor/index_actor.html` | Actor-only measured maps |
| `review/evaluator/index.html` | Evaluator views and Oracle masks |
| `MODEL_B_V13_5A_REVIEW.zip` | Numerical results, regression receipts, code and reproducibility files |

[Per-anatomy results](PHASE1_MODEL_B_V13_5A_PER_ANATOMY.md)

## 4. Measured numerical tables

The frozen historical replay uses **R2/S5-K50**. The development preservation guard was met. R2/H0 remains the reference.

### Original outer-fold validation

| Input | Rule | Correct / qualified | Correct / assigned | Correct within Oracle | Strict · 75% | L5 | Shifts | Below 20% / blank |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| JH | H0 | 26,648/34,023 (78.3%) | 26,648/30,775 (86.6%) | 26,637/33,300 (80.0%) | 430/526 · 409/526 | 23/28 | 4/28 | 4 / 0 |
| JH | S0 | 26,190/34,023 (77.0%) | 26,190/29,551 (88.6%) | 26,186/33,300 (78.6%) | 420/526 · 397/526 | 22/28 | 2/28 | 3 / 0 |
| JH | S1-K10 | 25,324/34,023 (74.4%) | 25,324/29,033 (87.2%) | 25,320/33,300 (76.0%) | 401/526 · 381/526 | 21/28 | 3/28 | 4 / 0 |
| JH | S1-K50 | 26,235/34,023 (77.1%) | 26,235/29,596 (88.6%) | 26,231/33,300 (78.8%) | 422/526 · 399/526 | 22/28 | 2/28 | 3 / 0 |
| JH | S2 | 27,038/34,023 (79.5%) | 27,038/31,587 (85.6%) | 27,023/33,300 (81.2%) | 433/526 · 409/526 | 23/28 | 3/28 | 3 / 0 |
| JH | S3-K10 | 27,064/34,023 (79.5%) | 27,064/31,613 (85.6%) | 27,049/33,300 (81.2%) | 434/526 · 410/526 | 23/28 | 3/28 | 3 / 0 |
| JH | S3-K50 | 27,061/34,023 (79.5%) | 27,061/31,610 (85.6%) | 27,046/33,300 (81.2%) | 434/526 · 410/526 | 23/28 | 3/28 | 3 / 0 |
| JH | S4-K10 | 27,364/34,023 (80.4%) | 27,364/31,590 (86.6%) | 27,349/33,300 (82.1%) | 437/526 · 413/526 | 24/28 | 3/28 | 3 / 0 |
| JH | S4-K50 | 26,936/34,023 (79.2%) | 26,936/31,583 (85.3%) | 26,921/33,300 (80.8%) | 430/526 · 406/526 | 23/28 | 3/28 | 3 / 0 |
| JH | S5-K10 | 26,935/34,023 (79.2%) | 26,935/31,484 (85.6%) | 26,920/33,300 (80.8%) | 432/526 · 408/526 | 23/28 | 3/28 | 3 / 0 |
| JH | S5-K50 | 26,935/34,023 (79.2%) | 26,935/31,484 (85.6%) | 26,920/33,300 (80.8%) | 432/526 · 408/526 | 23/28 | 3/28 | 3 / 0 |
| JH | S5-K50 best | 27,041/34,023 (79.5%) | 27,041/31,590 (85.6%) | 27,026/33,300 (81.2%) | 433/526 · 409/526 | 23/28 | 3/28 | 3 / 0 |
| JH | S6-K10 | 26,300/34,023 (77.3%) | 26,300/31,411 (83.7%) | 26,285/33,300 (78.9%) | 414/526 · 393/526 | 22/28 | 4/28 | 4 / 0 |
| JH | S6-K50 | 27,348/34,023 (80.4%) | 27,348/31,654 (86.4%) | 27,333/33,300 (82.1%) | 436/526 · 413/526 | 24/28 | 3/28 | 3 / 0 |
| JH | T1 | 22,918/34,023 (67.4%) | 22,918/27,364 (83.8%) | 22,909/33,300 (68.8%) | 365/526 · 343/526 | 21/28 | 2/26 | 5 / 2 |
| JH | T4 | 26,190/34,023 (77.0%) | 26,190/29,551 (88.6%) | 26,186/33,300 (78.6%) | 420/526 · 397/526 | 22/28 | 2/28 | 3 / 0 |
| JH | T4 statistical | 982/34,023 (2.9%) | 982/2,070 (47.4%) | 982/33,300 (2.9%) | 23/526 · 22/526 | 5/28 | 2/4 | 27 / 16 |
| JH | T5 | 26,359/34,023 (77.5%) | 26,359/30,155 (87.4%) | 26,341/33,300 (79.1%) | 423/526 · 401/526 | 22/28 | 2/28 | 3 / 0 |
| R2 | H0 | 24,855/34,023 (73.1%) | 24,855/27,119 (91.7%) | 24,853/33,254 (74.7%) | 393/526 · 385/526 | 20/28 | 4/25 | 7 / 3 |
| R2 | S0 | 24,285/34,023 (71.4%) | 24,285/25,996 (93.4%) | 24,283/33,254 (73.0%) | 371/526 · 360/526 | 21/28 | 2/25 | 6 / 2 |
| R2 | S1-K50 | 24,559/34,023 (72.2%) | 24,559/26,281 (93.4%) | 24,556/33,254 (73.8%) | 377/526 · 365/526 | 22/28 | 2/25 | 6 / 2 |
| R2 | S2 | 28,140/34,023 (82.7%) | 28,140/30,848 (91.2%) | 28,136/33,254 (84.6%) | 439/526 · 423/526 | 22/28 | 3/27 | 4 / 1 |
| R2 | S5-K50 | 28,358/34,023 (83.3%) | 28,358/31,083 (91.2%) | 28,353/33,254 (85.3%) | 443/526 · 427/526 | 23/28 | 3/27 | 4 / 1 |
| R2 | S5-K50 best | 28,358/34,023 (83.3%) | 28,358/31,083 (91.2%) | 28,353/33,254 (85.3%) | 443/526 · 427/526 | 23/28 | 3/27 | 4 / 1 |
| R2 | S6-K50 | 28,199/34,023 (82.9%) | 28,199/30,993 (91.0%) | 28,189/33,254 (84.8%) | 441/526 · 426/526 | 23/28 | 3/27 | 4 / 1 |
| R2 | T1 | 22,530/34,023 (66.2%) | 22,530/26,755 (84.2%) | 22,528/33,254 (67.7%) | 357/526 · 342/526 | 19/28 | 3/25 | 6 / 3 |
| R2 | T4 | 24,285/34,023 (71.4%) | 24,285/25,996 (93.4%) | 24,283/33,254 (73.0%) | 371/526 · 360/526 | 21/28 | 2/25 | 6 / 2 |
| R2 | T4 statistical | 5,518/34,023 (16.2%) | 5,518/6,395 (86.3%) | 5,517/33,254 (16.6%) | 100/526 · 92/526 | 11/28 | 1/10 | 22 / 9 |
| R2 | T5 | 22,727/34,023 (66.8%) | 22,727/24,174 (94.0%) | 22,726/33,254 (68.3%) | 355/526 · 343/526 | 21/28 | 2/24 | 7 / 3 |

### Archive replay and selected historical comparison

Exact frozen arrays and Candidate-Pool Oracle counts were reproduced in all 44 anatomies. The original JH ranker diagnostics across outer validation were deterministic gap 0.0047368, sigmoid gap 7.653e-09, raw gap 0.15906, top logit 16.179, max coefficient 4.8761.

| Input | Rule | Correct / qualified | Correct / assigned | Correct within Oracle | Strict · 75% | L5 | Shifts | Below 20% / blank |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| calibration R2 | S5-K50 | 6,014/6,268 (95.9%) | 6,014/6,063 (99.2%) | 6,013/6,092 (98.7%) | 83/84 · 79/84 | 4/4 | 0/4 | 0 / 0 |
| calibration JH | T4 | 5,216/6,268 (83.2%) | 5,216/5,239 (99.6%) | 5,214/6,099 (85.5%) | 67/84 · 64/84 | 3/4 | 0/4 | 0 / 0 |
| calibration JH | T4 statistical | 1,086/6,268 (17.3%) | 1,086/1,101 (98.6%) | 1,086/6,099 (17.8%) | 15/84 · 14/84 | 2/4 | 0/1 | 3 / 2 |
| calibration JH | T5 | 5,251/6,268 (83.8%) | 5,251/5,274 (99.6%) | 5,249/6,099 (86.1%) | 69/84 · 66/84 | 3/4 | 0/4 | 0 / 0 |
| calibration R2 | H0 | 5,997/6,268 (95.7%) | 5,997/6,046 (99.2%) | 5,996/6,092 (98.4%) | 82/84 · 78/84 | 4/4 | 0/4 | 0 / 0 |
| calibration R2 | T1 | 4,299/6,268 (68.6%) | 4,299/4,358 (98.6%) | 4,299/6,092 (70.6%) | 63/84 · 63/84 | 4/4 | 0/4 | 0 / 0 |
| retrospective R2 | S5-K50 | 11,633/14,083 (82.6%) | 11,633/13,107 (88.8%) | 11,592/13,241 (87.5%) | 195/239 · 181/239 | 9/12 | 0/12 | 1 / 0 |
| retrospective JH | T4 | 11,430/14,083 (81.2%) | 11,430/12,596 (90.7%) | 11,403/13,398 (85.1%) | 187/239 · 177/239 | 10/12 | 0/12 | 1 / 0 |
| retrospective JH | T4 statistical | 1,958/14,083 (13.9%) | 1,958/1,968 (99.5%) | 1,957/13,398 (14.6%) | 27/239 · 25/239 | 5/12 | 0/4 | 11 / 6 |
| retrospective JH | T5 | 11,777/14,083 (83.6%) | 11,777/13,206 (89.2%) | 11,743/13,398 (87.6%) | 190/239 · 180/239 | 10/12 | 0/12 | 1 / 0 |
| retrospective R2 | H0 | 9,830/14,083 (69.8%) | 9,830/12,294 (80.0%) | 9,791/13,241 (73.9%) | 166/239 · 152/239 | 8/12 | 1/12 | 2 / 0 |
| retrospective R2 | T1 | 10,762/14,083 (76.4%) | 10,762/12,415 (86.7%) | 10,726/13,241 (81.0%) | 177/239 · 163/239 | 8/12 | 0/12 | 0 / 0 |

### Generation, ranking, confidence and propagation

| Input | Priors | Ranker | Clean positions | Perfect | Pool | Raw top | Ranking regret | Without propagation | Emitted | Median linear / sigmoid gap | Same · adjacent held pair discrimination |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| JH | S0 | S2 | 121 | 33,300 | 29,118 | 26,706 | 2,412 | 26,706 | 27,038 | 0.0477 / 9.05e-06 | 921/946 (97.4%) · 1,782/1,937 (92.0%) |
| JH | S0 | S3-K10 | 121 | 33,300 | 29,118 | 26,732 | 2,386 | 26,732 | 27,064 | 0.0461 / 0.000342 | 921/946 (97.4%) · 1,782/1,937 (92.0%) |
| JH | S0 | S3-K50 | 121 | 33,300 | 29,118 | 26,729 | 2,389 | 26,729 | 27,061 | 0.0573 / 5.6e-05 | 921/946 (97.4%) · 1,782/1,937 (92.0%) |
| JH | S0 | S4-K10 | 121 | 33,300 | 29,118 | 27,122 | 1,996 | 27,099 | 27,364 | 0.0777 / 2.95e-07 | 921/946 (97.4%) · 1,782/1,937 (92.0%) |
| JH | S0 | S4-K50 | 121 | 33,300 | 29,118 | 26,601 | 2,517 | 26,601 | 26,936 | 0.0907 / 7.75e-06 | 921/946 (97.4%) · 1,782/1,937 (92.0%) |
| JH | S0 | S5-K10 | 121 | 33,300 | 29,118 | 26,603 | 2,515 | 26,603 | 26,935 | 0.0791 / 6.38e-06 | 921/946 (97.4%) · 1,782/1,937 (92.0%) |
| JH | S0 | S5-K50 | 121 | 33,300 | 29,118 | 26,709 | 2,409 | 26,603 | 26,935 | 0.0761 / 8.11e-06 | 921/946 (97.4%) · 1,782/1,937 (92.0%) |
| JH | S0 | deterministic | 121 | 33,300 | 29,118 | 25,899 | 3,219 | — | — | — | 921/946 (97.4%) · 1,782/1,937 (92.0%) |
| JH | S1-K10 | S6-K10 | 120 | 33,300 | 29,103 | 25,790 | 3,313 | 25,790 | 26,300 | 0.0645 / 5.61e-06 | 921/946 (97.4%) · 1,782/1,937 (92.0%) |
| JH | S1-K10 | deterministic | 120 | 33,300 | 29,103 | 25,164 | 3,939 | — | — | — | 921/946 (97.4%) · 1,782/1,937 (92.0%) |
| JH | S1-K50 | S6-K50 | 121 | 33,300 | 29,110 | 26,894 | 2,216 | 26,894 | 27,348 | 0.0734 / 7.08e-06 | 921/946 (97.4%) · 1,778/1,937 (91.8%) |
| JH | S1-K50 | deterministic | 121 | 33,300 | 29,110 | 25,965 | 3,145 | — | — | — | 921/946 (97.4%) · 1,778/1,937 (91.8%) |
| R2 | S0 | S2 | 117 | 33,254 | 30,063 | 27,696 | 2,367 | 27,696 | 28,140 | 0.122 / 3.05e-07 | 949/978 (97.0%) · 1,878/2,003 (93.8%) |
| R2 | S0 | S5-K50 | 117 | 33,254 | 30,063 | 28,106 | 1,957 | 28,106 | 28,358 | 0.124 / 6.36e-06 | 949/978 (97.0%) · 1,878/2,003 (93.8%) |
| R2 | S0 | deterministic | 117 | 33,254 | 30,063 | 27,081 | 2,982 | — | — | — | 949/978 (97.0%) · 1,878/2,003 (93.8%) |
| R2 | S1-K50 | S6-K50 | 116 | 33,254 | 29,995 | 27,852 | 2,143 | 27,852 | 28,199 | 0.168 / 4.77e-06 | 949/978 (97.0%) · 1,874/2,003 (93.6%) |
| R2 | S1-K50 | deterministic | 116 | 33,254 | 29,995 | 27,653 | 2,342 | — | — | — | 949/978 (97.0%) · 1,874/2,003 (93.6%) |

### Augmentation inventory

| Fold | Input | Fitting parents | Accepted K50 | Rejected K50 | Categories |
| --- | --- | --- | --- | --- | --- |
| 0 | JH | 21 | 1050 | 0 | adjacent 71, anchor 72, caudal 68, combined 69, cranial 70, duplicate 75, family 69, family_error 71, geometry 139, internal_level 69, lookalike 67, side 69, track 67, unilateral 74 |
| 0 | R2 | 21 | 1050 | 0 | adjacent 71, anchor 72, caudal 68, combined 69, cranial 70, duplicate 75, family 69, family_error 71, geometry 139, internal_level 69, lookalike 67, side 69, track 67, unilateral 74 |
| 1 | JH | 21 | 1050 | 0 | adjacent 72, anchor 72, caudal 67, combined 69, cranial 72, duplicate 75, family 68, family_error 70, geometry 138, internal_level 69, lookalike 68, side 69, track 66, unilateral 75 |
| 1 | R2 | 21 | 1050 | 0 | adjacent 72, anchor 72, caudal 67, combined 69, cranial 72, duplicate 75, family 68, family_error 70, geometry 138, internal_level 69, lookalike 68, side 69, track 66, unilateral 75 |
| 2 | JH | 21 | 1050 | 0 | adjacent 70, anchor 70, caudal 68, combined 69, cranial 73, duplicate 74, family 67, family_error 70, geometry 140, internal_level 71, lookalike 68, side 69, track 66, unilateral 75 |
| 2 | R2 | 21 | 1050 | 0 | adjacent 70, anchor 70, caudal 68, combined 69, cranial 73, duplicate 74, family 67, family_error 70, geometry 140, internal_level 71, lookalike 68, side 69, track 66, unilateral 75 |
| 3 | JH | 21 | 1050 | 0 | adjacent 69, anchor 68, caudal 70, combined 69, cranial 73, duplicate 73, family 69, family_error 68, geometry 141, internal_level 73, lookalike 67, side 66, track 68, unilateral 76 |
| 3 | R2 | 21 | 1050 | 0 | adjacent 69, anchor 68, caudal 70, combined 69, cranial 73, duplicate 73, family 69, family_error 68, geometry 141, internal_level 73, lookalike 67, side 66, track 68, unilateral 76 |

### Separate held-parent synthetic stress tests

Changes use each unperturbed parent's predictions evaluated on the retained synthetic support. The shift column counts dominant nonzero offsets of at least 65% among assigned points. The stress L5 diagnostic measures assigned first-position support from retained L5 clusters.

| Input | Perturbation | Rule | Correct / retained | Assigned / retained | L5 | Shift | Blank | Relative pairs | Change vs parent |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| JH | adjacent | S0 | 24,409/34,023 (71.7%) | 27,953/34,023 (82.2%) | 23/28 | 2 | 1 | 3931/4009 | -5.2 pp |
| JH | adjacent | S1-K50 | 24,465/34,023 (71.9%) | 28,156/34,023 (82.8%) | 24/28 | 3 | 0 | 3980/4058 | -5.2 pp |
| JH | adjacent | S2 | 26,167/34,023 (76.9%) | 30,806/34,023 (90.5%) | 24/28 | 3 | 0 | 4596/4673 | -2.6 pp |
| JH | adjacent | S5-K50 | 26,636/34,023 (78.3%) | 31,276/34,023 (91.9%) | 24/28 | 3 | 0 | 4684/4761 | -0.9 pp |
| JH | adjacent | S6-K50 | 26,811/34,023 (78.8%) | 31,282/34,023 (91.9%) | 25/28 | 3 | 0 | 4677/4758 | -1.6 pp |
| JH | anchor | S0 | 7,654/34,023 (22.5%) | 10,631/34,023 (31.2%) | 9/28 | 4 | 14 | 1474/1539 | -54.5 pp |
| JH | anchor | S1-K50 | 7,609/34,023 (22.4%) | 10,607/34,023 (31.2%) | 8/28 | 4 | 14 | 1535/1588 | -54.7 pp |
| JH | anchor | S2 | 12,889/34,023 (37.9%) | 15,864/34,023 (46.6%) | 11/28 | 3 | 13 | 2518/2559 | -41.6 pp |
| JH | anchor | S5-K50 | 11,216/34,023 (33.0%) | 15,521/34,023 (45.6%) | 10/28 | 4 | 13 | 2340/2460 | -46.2 pp |
| JH | anchor | S6-K50 | 10,856/34,023 (31.9%) | 15,601/34,023 (45.9%) | 11/28 | 5 | 13 | 2386/2464 | -48.5 pp |
| JH | caudal | S0 | 14,352/27,910 (51.4%) | 21,214/27,910 (76.0%) | 11/18 | 8 | 1 | 2348/2399 | -25.4 pp |
| JH | caudal | S1-K50 | 14,412/27,910 (51.6%) | 22,562/27,910 (80.8%) | 11/18 | 9 | 0 | 2411/2462 | -25.3 pp |
| JH | caudal | S2 | 16,603/27,910 (59.5%) | 25,876/27,910 (92.7%) | 11/18 | 10 | 0 | 3018/3068 | -20.0 pp |
| JH | caudal | S5-K50 | 16,535/27,910 (59.2%) | 25,810/27,910 (92.5%) | 10/18 | 10 | 0 | 3003/3053 | -19.9 pp |
| JH | caudal | S6-K50 | 16,988/27,910 (60.9%) | 25,331/27,910 (90.8%) | 11/18 | 9 | 0 | 2931/2989 | -19.8 pp |
| JH | combined | S0 | 14,016/31,369 (44.7%) | 24,854/31,369 (79.2%) | 18/28 | 12 | 0 | 3078/3098 | -31.2 pp |
| JH | combined | S1-K50 | 13,962/31,369 (44.5%) | 24,796/31,369 (79.0%) | 18/28 | 12 | 0 | 3037/3057 | -31.6 pp |
| JH | combined | S2 | 20,019/31,369 (63.8%) | 28,195/31,369 (89.9%) | 21/28 | 8 | 0 | 3838/3959 | -14.5 pp |
| JH | combined | S5-K50 | 16,237/31,369 (51.8%) | 27,659/31,369 (88.2%) | 20/28 | 10 | 0 | 3610/3752 | -26.2 pp |
| JH | combined | S6-K50 | 15,496/31,369 (49.4%) | 27,314/31,369 (87.1%) | 19/28 | 11 | 0 | 3494/3636 | -29.9 pp |
| JH | duplicate | S0 | 25,548/34,023 (75.1%) | 28,858/34,023 (84.8%) | 24/28 | 3 | 0 | 4511/4581 | -1.9 pp |
| JH | duplicate | S1-K50 | 25,493/34,023 (74.9%) | 28,660/34,023 (84.2%) | 24/28 | 3 | 0 | 4455/4519 | -2.2 pp |
| JH | duplicate | S2 | 27,288/34,023 (80.2%) | 31,486/34,023 (92.5%) | 25/28 | 3 | 0 | 5203/5278 | +0.7 pp |
| JH | duplicate | S5-K50 | 27,291/34,023 (80.2%) | 31,489/34,023 (92.6%) | 25/28 | 3 | 0 | 5203/5278 | +1.0 pp |
| JH | duplicate | S6-K50 | 26,546/34,023 (78.0%) | 31,336/34,023 (92.1%) | 25/28 | 4 | 0 | 5079/5161 | -2.4 pp |
| JH | internal_level | S0 | 18,132/26,708 (67.9%) | 21,401/26,708 (80.1%) | 23/28 | 5 | 0 | 2140/2162 | -9.6 pp |
| JH | internal_level | S1-K50 | 18,174/26,708 (68.0%) | 21,577/26,708 (80.8%) | 24/28 | 5 | 0 | 2179/2209 | -9.5 pp |
| JH | internal_level | S2 | 20,657/26,708 (77.3%) | 24,852/26,708 (93.1%) | 25/28 | 4 | 0 | 2770/2865 | -2.5 pp |
| JH | internal_level | S5-K50 | 20,541/26,708 (76.9%) | 24,736/26,708 (92.6%) | 25/28 | 4 | 0 | 2745/2835 | -2.6 pp |
| JH | internal_level | S6-K50 | 18,899/26,708 (70.8%) | 24,511/26,708 (91.8%) | 25/28 | 5 | 0 | 2623/2756 | -10.0 pp |
| JH | track | S0 | 20,331/26,361 (77.1%) | 23,392/26,361 (88.7%) | 25/28 | 5 | 0 | 2787/2823 | -3.6 pp |
| JH | track | S1-K50 | 20,331/26,361 (77.1%) | 23,392/26,361 (88.7%) | 25/28 | 5 | 0 | 2787/2823 | -3.6 pp |
| JH | track | S2 | 21,290/26,361 (80.8%) | 24,285/26,361 (92.1%) | 25/28 | 4 | 0 | 2983/3049 | -2.0 pp |
| JH | track | S5-K50 | 21,286/26,361 (80.7%) | 24,281/26,361 (92.1%) | 25/28 | 4 | 0 | 2983/3049 | -1.7 pp |
| JH | track | S6-K50 | 21,361/26,361 (81.0%) | 24,356/26,361 (92.4%) | 25/28 | 4 | 0 | 2962/3028 | -2.9 pp |
| R2 | adjacent | S0 | 25,298/34,023 (74.4%) | 27,233/34,023 (80.0%) | 22/28 | 3 | 2 | 3865/3922 | +3.0 pp |
| R2 | adjacent | S1-K50 | 25,368/34,023 (74.6%) | 27,314/34,023 (80.3%) | 22/28 | 3 | 2 | 3901/3963 | +2.4 pp |
| R2 | adjacent | S2 | 27,477/34,023 (80.8%) | 30,289/34,023 (89.0%) | 21/28 | 3 | 1 | 4720/4788 | -1.9 pp |
| R2 | adjacent | S5-K50 | 27,661/34,023 (81.3%) | 30,414/34,023 (89.4%) | 22/28 | 3 | 1 | 4752/4825 | -2.0 pp |
| R2 | adjacent | S6-K50 | 27,836/34,023 (81.8%) | 30,717/34,023 (90.3%) | 22/28 | 3 | 1 | 4831/4913 | -1.1 pp |
| R2 | anchor | S0 | 12,452/34,023 (36.6%) | 16,819/34,023 (49.4%) | 12/28 | 4 | 11 | 2176/2190 | -34.8 pp |
| R2 | anchor | S1-K50 | 12,268/34,023 (36.1%) | 16,727/34,023 (49.2%) | 12/28 | 4 | 11 | 2190/2225 | -36.1 pp |
| R2 | anchor | S2 | 17,465/34,023 (51.3%) | 20,813/34,023 (61.2%) | 14/28 | 4 | 10 | 3127/3136 | -31.4 pp |
| R2 | anchor | S5-K50 | 17,465/34,023 (51.3%) | 20,813/34,023 (61.2%) | 14/28 | 4 | 10 | 3127/3136 | -32.0 pp |
| R2 | anchor | S6-K50 | 15,533/34,023 (45.7%) | 20,482/34,023 (60.2%) | 13/28 | 5 | 10 | 3013/3013 | -37.2 pp |
| R2 | caudal | S0 | 15,497/27,822 (55.7%) | 21,852/27,822 (78.5%) | 13/23 | 8 | 2 | 2522/2577 | -14.6 pp |
| R2 | caudal | S1-K50 | 15,594/27,822 (56.0%) | 21,960/27,822 (78.9%) | 13/23 | 8 | 2 | 2532/2587 | -15.2 pp |
| R2 | caudal | S2 | 16,216/27,822 (58.3%) | 24,672/27,822 (88.7%) | 15/23 | 9 | 1 | 2986/3042 | -24.5 pp |
| R2 | caudal | S5-K50 | 16,149/27,822 (58.0%) | 24,606/27,822 (88.4%) | 14/23 | 9 | 1 | 2959/3015 | -25.0 pp |
| R2 | caudal | S6-K50 | 16,167/27,822 (58.1%) | 24,690/27,822 (88.7%) | 14/23 | 9 | 1 | 2989/3045 | -24.6 pp |
| R2 | combined | S0 | 16,066/31,170 (51.5%) | 23,417/31,170 (75.1%) | 22/28 | 9 | 1 | 2828/2909 | -19.6 pp |
| R2 | combined | S1-K50 | 15,864/31,170 (50.9%) | 23,205/31,170 (74.4%) | 22/28 | 9 | 1 | 2805/2883 | -21.1 pp |
| R2 | combined | S2 | 21,594/31,170 (69.3%) | 26,937/31,170 (86.4%) | 23/28 | 6 | 1 | 3712/3807 | -13.8 pp |
| R2 | combined | S5-K50 | 21,432/31,170 (68.8%) | 26,863/31,170 (86.2%) | 22/28 | 7 | 1 | 3682/3773 | -15.0 pp |
| R2 | combined | S6-K50 | 19,733/31,170 (63.3%) | 26,797/31,170 (86.0%) | 22/28 | 7 | 1 | 3625/3754 | -19.9 pp |
| R2 | duplicate | S0 | 24,681/34,023 (72.5%) | 27,253/34,023 (80.1%) | 22/28 | 3 | 1 | 4269/4298 | +1.2 pp |
| R2 | duplicate | S1-K50 | 24,996/34,023 (73.5%) | 27,579/34,023 (81.1%) | 22/28 | 3 | 1 | 4326/4355 | +1.3 pp |
| R2 | duplicate | S2 | 28,054/34,023 (82.5%) | 30,779/34,023 (90.5%) | 22/28 | 3 | 1 | 5326/5387 | -0.3 pp |
| R2 | duplicate | S5-K50 | 28,271/34,023 (83.1%) | 30,996/34,023 (91.1%) | 23/28 | 3 | 1 | 5401/5462 | -0.3 pp |
| R2 | duplicate | S6-K50 | 28,072/34,023 (82.5%) | 30,843/34,023 (90.7%) | 23/28 | 3 | 1 | 5315/5386 | -0.4 pp |
| R2 | internal_level | S0 | 17,267/25,796 (66.9%) | 20,051/25,796 (77.7%) | 23/28 | 4 | 2 | 2382/2424 | -4.5 pp |
| R2 | internal_level | S1-K50 | 17,378/25,796 (67.4%) | 21,150/25,796 (82.0%) | 24/28 | 5 | 1 | 2464/2528 | -4.8 pp |
| R2 | internal_level | S2 | 19,375/25,796 (75.1%) | 22,616/25,796 (87.7%) | 24/28 | 3 | 1 | 2753/2823 | -6.5 pp |
| R2 | internal_level | S5-K50 | 19,375/25,796 (75.1%) | 22,616/25,796 (87.7%) | 24/28 | 3 | 1 | 2753/2823 | -7.3 pp |
| R2 | internal_level | S6-K50 | 18,855/25,796 (73.1%) | 22,449/25,796 (87.0%) | 24/28 | 4 | 1 | 2747/2813 | -8.7 pp |
| R2 | track | S0 | 18,381/25,838 (71.1%) | 19,647/25,838 (76.0%) | 23/28 | 2 | 1 | 2123/2123 | -2.4 pp |
| R2 | track | S1-K50 | 18,824/25,838 (72.9%) | 20,701/25,838 (80.1%) | 23/28 | 2 | 1 | 2229/2259 | -1.7 pp |
| R2 | track | S2 | 20,958/25,838 (81.1%) | 23,004/25,838 (89.0%) | 24/28 | 4 | 1 | 2869/2878 | -0.7 pp |
| R2 | track | S5-K50 | 21,470/25,838 (83.1%) | 23,251/25,838 (90.0%) | 24/28 | 3 | 1 | 2953/2962 | +0.6 pp |
| R2 | track | S6-K50 | 20,062/25,838 (77.6%) | 23,164/25,838 (89.7%) | 24/28 | 4 | 1 | 2952/2961 | -4.6 pp |
