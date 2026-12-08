# Phase 1 Model B V13.6

V13.6 adds a global cluster-assignment generator beside the frozen V13.5-A generator. It preserves the measured vertices, original clustering, anatomy roster, grouped folds, fitting priors and frozen ranker in the principal comparison.

## Result

**Retain G0 as the experimental method and R2/H0 as the scientific reference.** The new assignment can recover previously absent groupings. Its expanded R2 candidate pool gains only 64 attainable points on D28, and the frozen ranker makes more harmful choices when it sees the expanded pool. The D28 gate does not authorize G4.

| Decision | Criterion | Measured result |
| --- | --- | --- |
| Expand attainable R2 hypotheses | At least +1 point on the D28 raw Candidate-Pool Oracle | +0.19 percentage points |
| Preserve the successful map | At most 1% damage and no regression in strict recovery or systematic shifts | G2 damages 5,358 of the 28,358 correct G0 labels and loses 67 strict structures |
| Calibrate candidate acceptance | Grouped inner selection and preserve the outer map | G3 ties G0 |
| Score selected method historically | Seal the selection before reference scoring | Exact G0 replay on all 16 historical cases |

## 1. Reproduce the baseline and verify solver feasibility

`stage1_landmark_v136_run pilot` audits source checksums and reconstructs the archived candidate and emission counts. The same command runs the actor-only feasibility pilot on the first three sorted fitting cases in fold 0.

**Criterion.** Match baseline labels, measured point counts and oracle masks. Return multiple feasible actor proposals within the fixed work budget.

### 1.1 Method

- Read sealed actors and model settings from V13.5-A and measured descriptors and memberships from V13.4-B.
- Reconstruct the archived ranking with the nine-feature linear score. Verify the exact G0 emitted map on every outer and historical case and compare qualified Oracle indices.
- Build an evaluator-only record for the four development failure cases. The locked historical variants use the all-D28 archived S5-K50 ranker.

### 1.2 Setup

| Item | Setting |
| --- | --- |
| Base commit | `0ff0aaefa65a2974f1846beebcf56c0d02d4f23e` |
| Measured source | `/blue/lampotan/share/vinhnguyen1/cssalt-sonogym/artifacts/stage1-model-b-v13-4b-20261208` |
| Frozen ranker and maps | `/blue/lampotan/share/vinhnguyen1/cssalt-sonogym/artifacts/stage1-model-b-v13-5a-20261208` |
| Release | `/blue/lampotan/share/vinhnguyen1/cssalt-sonogym/artifacts/stage1-model-b-v13-6-20261208` |
| Measured cohorts | D28 development, four calibration and twelve development-exposed retrospective |
| D28 splits | Four fixed outer splits, 21 fitting and seven validation, with three grouped inner splits |
| CPU runtime | Pinned `cssalt-sonogym-runtime/envs/sonogym`, `anest-dept`, maximum four CPUs |
| Slurm | Frozen folds `54613493`, gate `54613671`, locked historical `54613928`, legacy diagnostic `54613957`, review `54613956` |

[Resolved commands](../../experiments/multi_anatomy/stage1_model_b_v13_6/REPRODUCE.md)

### 1.3 Results

**Verdict: baseline replay passes.** The 28 held R2 anatomies reproduce 28,358/34,023 correct and 31,083 assigned after propagation. They reproduce 28,106 raw correct, a 30,063-point raw Candidate-Pool Oracle and a 33,254-point Perfect Oracle. Three fitting-side pilot scenes returned 24 relative partitions each in 0.46–0.56 seconds of beam search.

### 1.4 Reading it

- G0 remains the frozen V13.5-A experimental comparator. R2/H0 remains the scientific reference.
- The raw pool and emitted numbering have different evaluation stages because propagation can assign additional points.

### 1.5 Files

| File | Contents |
| --- | --- |
| `baseline.json` | Archived point accounting, actor-only pilot and development diagnostic source |
| `frozen/fold-*/configuration.json` | Frozen split, executable hashes, archived models and confidence settings |

## 2. Evaluate relative cluster assignments and expanded candidate pools

`stage1_landmark_v136_run frozen` generates actor-only candidates, calibrates G3 on grouped training data and seals independent outer-fold maps before evaluation.

**Criterion.** Require a raw-pool gain of at least one percentage point and a remaining raw frozen-rank regret of at least two percentage points to authorize G4. For a replacement candidate, require improved point-micro and anatomy-macro accuracy, at most 1% prior-correct point damage, no loss of strict or high-coverage structures, and no increase in severe cases, complete abstentions or shifts against G0. The older T1 guard is reported separately.

### 2.1 Method

Let each measured cluster have relative label (x_i\in\{0,1,2,3,4,5\}). Zero leaves the cluster unresolved. Within-track inversions are prohibited for pairs with reliability at least 0.70 and separation at least 0.55 of fitted cadence. Occupied relative groups must be ordered by measured weighted centers. Clusters can share a relative slot. Empty internal slots and partial fields of view remain admissible.

In each beam pass a complete relative assignment has the following objective, with the spacing and empty-slot terms applied at completion.

```text
explained-support reward
+ degree-normalized pair compatibility for same, neighboring or distant positions
+ distinct-track support capped by anatomical family
− same-track duplicate burden and soft uncertain-order conflicts
− group-center spacing and internal empty-slot costs
```

Pair compatibility reuses the archived fitted displacement and extent densities. Differences between all three relation categories receive soft evidence. The 2.7-cadence interaction window limits factor computation. It places no hard restriction on possible assignments. The support reward counts each known track once per group, with a 1.25 family cap. Absolute starts are scored separately using the original S1-corrected anchor, start profiles and residual uncertainty. Under weak or missing absolute evidence, the actor can still report relative assignments.

The search uses both longitudinal traversal directions and three fixed sets of objective weights. Each beam retains at most 180 states. Between shape-preserving passes it discards states by score and relative occupancy diversity. It canonicalizes relative translations and retains at most 24 partitions across passes. All L1–L5 translations are enumerated subject to a measured Sacrum anchor and an absolute residual of at most 5.5. No bound for the global optimum is available. Search runtime and retained solutions are reported separately from data preparation.

| Arm | Method |
| --- | --- |
| G0 | Exact archived S5-K50 |
| G1 | Global proposals only with the frozen head and frozen emission |
| G2 | Deduplicated old and global proposals, with the frozen head and frozen emission |
| G3 | G2 with grouped calibration of raw-score margin and minimum gain over an existing candidate |
| G4 | Conditional refit on anatomy-balanced, measured expanded-pool preferences |

Original hypotheses retain their archived features. New hypotheses use the same definitions, with start-alternative counts based on the available candidates sharing their first measured group. G3 uses archived inner models trained on the matching 14 fitting anatomies. G4, when authorized, uses the same grouped folds and feature objective. Its measured pairwise preferences are formed from sealed candidate maps. The outer model uses cross-fitted inner examples. The model for historical scoring uses the development-only pool. No new synthetic descendants were generated.

The evaluator compares the same observed cluster support at raw selection, confidence, propagation and emission. A second Oracle applies identical cautious propagation independently to every map in each pool. It checks the full reference-owned map under the explicit structural constraints and follows each qualified level through relative generation, absolute admission and ranking.

### 2.2 Setup

| Item | Setting |
| --- | --- |
| Solver and calibration | `experiments/multi_anatomy/stage1_model_b_v13_6/protocol.json` |
| Frozen comparisons | R2 primary, JH secondary |
| Confidence score margin | 0, 0.25, 0.75 and 1.50 times the archived linear gap scale |
| Minimum override difference | 0, 1, 3 and 6 times the archived linear gap scale |
| Conditional ranker penalties | 0.05 and 0.50 |
| Uncertainty | 10,000 paired anatomy bootstrap draws with seed 6134 |
| Engineering criteria | ≥80% overall, ≥90% assigned, ≥80% eligible L5, ≤10% shifts |

### 2.3 Results

**Verdict: the R2 expanded raw pool gains only 64 points and leaves G0 as the selected method.** The raw maximum rises from 30,063/34,023 to 30,127/34,023, a gain of 0.19 percentage points against the 1-point threshold. Under matched cautious propagation the maximum rises from 30,198 to 30,261. The Perfect Oracle is 33,254. With the frozen head, raw correct falls from 28,106 to 24,401 and regret rises from 1,957 to 5,726 points. Final G2 reaches 24,445/34,023, compared with G0 at 28,358/34,023. G2 damages 5,358 formerly correct points and increases the shift count from three to seven. The R2 gate does not authorize G4.

- On R2, 127/140 possible level sites have a clean relative proposal with at least two qualified clusters. After absolute admission, 116 remain in the global pool and 122 in the union. The archived absolute pool also has 122. All 28 fully documented qualified-owner assignments satisfy the new structural constraints, with an exact relative match among retained candidates on nine anatomies. The gap reflects bounded search and the actor objective.
- Three R2 inner-fit policies select unconditional G0 retention. The fourth requires a measured sixfold margin-unit advantage to change the winner. G3 leaves all outer R2 emitted maps unchanged. It offers protection against damage and does not recover the four zero-accuracy anatomies.
- On secondary JH, raw candidate availability grows from 29,118 to 31,359, with 31,387 after the same propagation comparison. Its frozen ranker fails to capitalize. Emitted G2 falls from 26,935 to 22,872 correct points and damages 6,318 prior-correct points. G3 reduces the damage to 440 but still falls below G0. JH is a secondary diagnostic, and the preregistered conditional refit criterion applies to the principal R2 pipeline.
- Two previously zero-accuracy R2 cases obtain nonzero G2 results. s1029 reaches 60/561, still below the 538-point archived candidate. s1391 reaches 761/885 and still leaves a nearly perfect 884-point archived alternative unused. In both cases, candidate recognition remains at least part of the problem.
- s1123 and s1373 have feasible, informative relative partitions. At s1123, the corrected measured anchor is valid, but all 33 generated absolute starts exceed the residual limit. Ignoring that gate offline makes up to 788/1,125 points available. At s1373, 44 interpretations are excluded for absent measured anchor support. Ignoring that gate offline makes up to 1,123/1,358 available. These are evaluator diagnostics, and neither is a justified actor absolute map.
- The median runtime of the R2 beam is 0.86 seconds across D28; all cases return 24 relative partitions. The method reports no global optimum or gap guarantee.

### 2.4 Reading it

- Reference feasibility supports attribution of failure to a specific gate. It does not claim the bounded search is complete.
- Propagation is evaluated with the same actor procedure and the frozen observed membership.

### 2.5 Files

| File | Contents |
| --- | --- |
| `retrain_gate.json` | Preregistered evidence for whether statistical refitting is authorized |
| `development.json` | Exact outer metrics, model selection, preservation and anatomy intervals |
| `old_track_feasibility.json` | Evaluator-only checks of the old retained track options |
| `frozen/fold-*/evaluator/` | Exact qualified Oracle masks linked to measured indices |

## 3. Freeze, score and release

`stage1_landmark_v136_run historical` seals the selected method and comparison settings before scoring the historical cohorts. The existing indexed browser infrastructure consumes exact-index measured exports.

**Criterion.** Retain the scientific reference until independent confirmation. Report each engineering threshold and the four development and five historical cases separately.

### 3.1 Method

- Compare all authorized arms after choosing the development setting.
- Audit the availability of the clean L3 groups and the candidate-to-Oracle gap on the named cases. The legacy constraint audit exhausts offsets for the required tracks under the archived incremental monotone-center restriction. It records whether those tracks could construct a group without beam pruning.
- Export separately sealed actor and evaluator views and numerical maps using the original XYZ and vertex indices. Reuse the existing browser viewer. The representative s0015 actor and evaluator payloads each contain 14,606 measured vertices and 18 views, with offline fields present only in the evaluator. The 305 landmark regression tests passed. A separate Chromium rerun was unnecessary because the browser frontend was unchanged.

### 3.2 Setup

| Item | Setting |
| --- | --- |
| Historical datasets | Four calibration, twelve exposed retrospective |
| Comparison | Frozen G0, global, expanded and calibrated variants, plus G4 if authorized |
| Export | Archived viewer infrastructure and exact-index NPZ, CSV and PLY |
| Clinical validation | `NOT_ESTABLISHED` |

### 3.3 Results

**Verdict: the locked G0 comparison reproduces V13.5-A and the new candidate generator does not replace it.** Across the 12 retrospective R2 cases, the expanded raw maximum rises from **11,728 to 12,641/14,083**. The measured Perfect Oracle remains 13,241/14,083. Final G2 falls from G0's 11,633/14,083 (82.6%) to 11,166/14,083 (79.3%), a paired difference of −3.32 points with 95% bounds of −12.23 to +2.46. G2 damages 602 formerly correct points and strict recovery falls from 195/239 to 188/239. G3 preserves all G0 labels. The calibration cohort also favors G0 output. G0 reaches 6,014/6,268 and G2 reaches 4,758/6,268.

| Anatomy | G0 correct | G2 correct | Old → expanded raw maximum | Mechanism |
| --- | ---: | ---: | ---: | --- |
| s0344 | 1,430/1,462 | 1,430/1,462 | 1,430 → 1,430 | The existing strong map stays selected. |
| s1372 | 86/1,168 | 204/1,168 | 289 → 847 | A clean group of three of four L3 clusters survives absolute admission. The full clean grouping is structurally feasible and remains absent from the 24 retained relative partitions. |
| s1233 | 878/1,443 | 288/1,443 | 878 → 1,203 | A clean group of all five L3 clusters is generated, admitted and correctly numbered in one candidate. Frozen ranking puts it 22nd. |
| s1395 | 714/916 | 714/916 | 714 → 714 | Existing candidate holds. |
| s1404 | 980/990 | 980/990 | 980 → 982 | The new pool adds two attainable points and preserves the existing winner. |

For **s1372**, clusters 91, 97 and 99 form the new clean group. The latter omits TP-B cluster 92. There are two admitted versions that correctly call the clean subset L3, ranked 31st and 32nd. The original per-track options can realize all four when the old alignment beam and retention truncation are removed. The old local-repair options have no common legal offset for those four clusters. No hard condition in the new solver prevents their grouping. The bounded scoring and retention step leaves the full group out even before absolute admission.

For **s1233**, the old original and local-repair paths have no common legal offset for the five required L3 observations. The new assignment admits clusters 75, 79, 81, 83 and 85 together at L3. All 41 new absolute interpretations are admitted on this case, so the remaining failure is in selection. The frozen ranker chooses a map with none of the five L3 clusters correctly numbered. The separate G3 calibration protects the old map on both s1372 and s1233.

G0's retrospective assigned-only accuracy is 88.8%, eligible L5 correctness is 9/12 and systematic shifts are 0/12. It still misses the full engineering criteria. The locked G0 output remains the strongest preservation-qualified measured result. The candidate and anchor failures are visible at fixed anatomy. This study does not justify attributing them to insufficient anatomical diversity or automatically adding acquisition.

### 3.4 Reading it

- These retrospective measurements have prior development exposure. Phase 1 remains open.

### 3.5 Files

| File | Contents |
| --- | --- |
| `locked/configuration.json` | Choice locked before historical reference scoring |
| `historical.json` | Historical numerical evidence |
| `review/actor/index_actor.html` and `review/evaluator/index.html` | Measured maps and split review payloads |
| `MODEL_B_V13_6_REVIEW.zip` | Code, reports, maps and SHA-256 member manifest |

[Per-anatomy results](PHASE1_MODEL_B_V13_6_PER_ANATOMY.md)


## 4. Measured numerical tables

Development selection **G0**. Conditional G4 authorized **False**.

### D28 out of fold R2

| Arm | Correct / all | Correct / assigned | Exact Oracle intersection | Strict · 75% | L5 | Shifts | Anatomy-macro | Worst / median | Below 20 / 50 / 80% / blank |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| G0 | 28,358/34,023 (83.3%) | 28,358/31,083 (91.2%) | 28,353/33,254 (85.3%) | 443/526 · 427/526 | 23/28 | 3/27 | 80.8% | 0.0% / 97.4% | 4 / 4 / 6 / 1 |
| G1 | 18,775/34,023 (55.2%) | 18,775/30,238 (62.1%) | 18,741/33,254 (56.4%) | 273/526 · 260/526 | 10/28 | 11/26 | 49.6% | 0.0% / 36.4% | 7 / 16 / 19 / 2 |
| G1 best | 18,775/34,023 (55.2%) | 18,775/30,238 (62.1%) | 18,741/33,254 (56.4%) | 273/526 · 260/526 | 10/28 | 11/26 | 49.6% | 0.0% / 36.4% | 7 / 16 / 19 / 2 |
| G2 | 24,445/34,023 (71.8%) | 24,445/30,740 (79.5%) | 24,433/33,254 (73.5%) | 376/526 · 359/526 | 17/28 | 7/27 | 66.4% | 0.0% / 89.9% | 6 / 10 / 12 / 1 |
| G2 best | 24,445/34,023 (71.8%) | 24,445/30,740 (79.5%) | 24,433/33,254 (73.5%) | 376/526 · 359/526 | 17/28 | 7/27 | 66.4% | 0.0% / 89.9% | 6 / 10 / 12 / 1 |
| G3 | 28,358/34,023 (83.3%) | 28,358/31,083 (91.2%) | 28,353/33,254 (85.3%) | 443/526 · 427/526 | 23/28 | 3/27 | 80.8% | 0.0% / 97.4% | 4 / 4 / 6 / 1 |
| G3 best | 28,358/34,023 (83.3%) | 28,358/31,083 (91.2%) | 28,353/33,254 (85.3%) | 443/526 · 427/526 | 23/28 | 3/27 | 80.8% | 0.0% / 97.4% | 4 / 4 / 6 / 1 |
| H0 | 24,855/34,023 (73.1%) | 24,855/27,119 (91.7%) | 24,853/33,254 (74.7%) | 393/526 · 385/526 | 20/28 | 4/25 | 71.6% | 0.0% / 95.9% | 7 / 7 / 7 / 3 |
| T1 | 22,530/34,023 (66.2%) | 22,530/26,755 (84.2%) | 22,528/33,254 (67.7%) | 357/526 · 342/526 | 19/28 | 3/25 | 63.7% | 0.0% / 79.8% | 6 / 9 / 14 / 3 |

| Arm | Hypotheses | Raw pool maximum | Propagated pool maximum | Raw selected | Raw regret | After confidence | Propagation delta | Emitted correct |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| G0 | 577 | 30063 | 30198 | 28106 | 1957 | 28106 | 252 | 28358 |
| G1 | 695 | 22359 | 22403 | 18749 | 3610 | 18749 | 26 | 18775 |
| G2 | 1272 | 30127 | 30261 | 24401 | 5726 | 24401 | 44 | 24445 |
| G3 | 1272 | 30127 | 30261 | 28106 | 2021 | 28106 | 252 | 28358 |

Median / maximum deterministic beam runtime 0.86 / 1.29 s. Relative partitions per case 24–24. Median pairwise assignment disagreement 41.2 clusters. Clean positions with ≥2 qualified clusters old 122, global relative 127, global admitted 116, expanded 122 of 140 possible positions.

| Arm | Same-level precision | Same-level recall | Adjacent-owner false joins | Correct ordering | Previously missed supported levels recovered |
| --- | --- | --- | --- | --- | --- |
| G0 | 855/873 (97.9%) | 855/978 (87.4%) | 18 | 4,039/4,057 (99.6%) | 0/21 |
| G1 | 851/1,220 (69.8%) | 851/978 (87.0%) | 344 | 3,619/3,988 (90.7%) | 6/21 |
| G2 | 846/991 (85.4%) | 846/978 (86.5%) | 145 | 3,848/3,993 (96.4%) | 6/21 |
| G3 | 855/873 (97.9%) | 855/978 (87.4%) | 18 | 4,039/4,057 (99.6%) | 0/21 |

### D28 out of fold JH

| Arm | Correct / all | Correct / assigned | Exact Oracle intersection | Strict · 75% | L5 | Shifts | Anatomy-macro | Worst / median | Below 20 / 50 / 80% / blank |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| G0 | 26,935/34,023 (79.2%) | 26,935/31,484 (85.6%) | 26,920/33,300 (80.8%) | 432/526 · 408/526 | 23/28 | 3/28 | 81.0% | 0.0% / 94.9% | 3 / 3 / 6 / 0 |
| G1 | 20,340/34,023 (59.8%) | 20,340/32,447 (62.7%) | 20,312/33,300 (61.0%) | 293/526 · 273/526 | 13/28 | 12/28 | 53.5% | 1.5% / 40.3% | 8 / 16 / 16 / 0 |
| G1 best | 20,340/34,023 (59.8%) | 20,340/32,447 (62.7%) | 20,312/33,300 (61.0%) | 293/526 · 273/526 | 13/28 | 12/28 | 53.5% | 1.5% / 40.3% | 8 / 16 / 16 / 0 |
| G2 | 22,872/34,023 (67.2%) | 22,872/31,822 (71.9%) | 22,844/33,300 (68.6%) | 350/526 · 328/526 | 17/28 | 8/28 | 64.1% | 0.0% / 90.2% | 6 / 12 / 12 / 0 |
| G2 best | 22,872/34,023 (67.2%) | 22,872/31,822 (71.9%) | 22,844/33,300 (68.6%) | 350/526 · 328/526 | 17/28 | 8/28 | 64.1% | 0.0% / 90.2% | 6 / 12 / 12 / 0 |
| G3 | 26,523/34,023 (78.0%) | 26,523/31,516 (84.2%) | 26,506/33,300 (79.6%) | 418/526 · 393/526 | 22/28 | 3/28 | 79.0% | 0.0% / 93.6% | 3 / 4 / 7 / 0 |
| G3 best | 26,523/34,023 (78.0%) | 26,523/31,516 (84.2%) | 26,506/33,300 (79.6%) | 418/526 · 393/526 | 22/28 | 3/28 | 79.0% | 0.0% / 93.6% | 3 / 4 / 7 / 0 |
| H0 | 26,648/34,023 (78.3%) | 26,648/30,775 (86.6%) | 26,637/33,300 (80.0%) | 430/526 · 409/526 | 23/28 | 4/28 | 78.0% | 0.0% / 93.4% | 4 / 5 / 6 / 0 |
| T1 | 22,918/34,023 (67.4%) | 22,918/27,364 (83.8%) | 22,909/33,300 (68.8%) | 365/526 · 343/526 | 21/28 | 2/26 | 68.1% | 0.0% / 82.5% | 5 / 8 / 13 / 2 |

| Arm | Hypotheses | Raw pool maximum | Propagated pool maximum | Raw selected | Raw regret | After confidence | Propagation delta | Emitted correct |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| G0 | 583 | 29118 | 29420 | 26709 | 2409 | 26709 | 226 | 26935 |
| G1 | 604 | 24902 | 24938 | 19817 | 5085 | 19817 | 523 | 20340 |
| G2 | 1187 | 31359 | 31387 | 22479 | 8880 | 22479 | 393 | 22872 |
| G3 | 1187 | 31359 | 31387 | 26296 | 5063 | 26296 | 227 | 26523 |

Median / maximum deterministic beam runtime 0.65 / 0.94 s. Relative partitions per case 24–24. Median pairwise assignment disagreement 33.0 clusters. Clean positions with ≥2 qualified clusters old 125, global relative 128, global admitted 122, expanded 126 of 140 possible positions.

| Arm | Same-level precision | Same-level recall | Adjacent-owner false joins | Correct ordering | Previously missed supported levels recovered |
| --- | --- | --- | --- | --- | --- |
| G0 | 804/842 (95.5%) | 804/946 (85.0%) | 38 | 3,832/3,870 (99.0%) | 0/16 |
| G1 | 866/1,085 (79.8%) | 866/946 (91.5%) | 215 | 3,844/4,063 (94.6%) | 11/16 |
| G2 | 853/1,015 (84.0%) | 853/946 (90.2%) | 162 | 3,837/3,999 (95.9%) | 5/16 |
| G3 | 804/867 (92.7%) | 804/946 (85.0%) | 63 | 3,825/3,888 (98.4%) | 0/16 |

### calibration

| Arm | Correct / all | Correct / assigned | Exact Oracle intersection | Strict · 75% | L5 | Shifts | Anatomy-macro | Worst / median | Below 20 / 50 / 80% / blank |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| G0 | 6,014/6,268 (95.9%) | 6,014/6,063 (99.2%) | 6,013/6,092 (98.7%) | 83/84 · 79/84 | 4/4 | 0/4 | 95.9% | 89.5% / 97.7% | 0 / 0 / 0 / 0 |
| G1 | 725/6,268 (11.6%) | 725/5,780 (12.5%) | 715/6,092 (11.7%) | 8/84 · 8/84 | 0/4 | 4/4 | 10.7% | 0.1% / 6.2% | 3 / 4 / 4 / 0 |
| G1 best | 725/6,268 (11.6%) | 725/5,780 (12.5%) | 715/6,092 (11.7%) | 8/84 · 8/84 | 0/4 | 4/4 | 10.7% | 0.1% / 6.2% | 3 / 4 / 4 / 0 |
| G2 | 4,758/6,268 (75.9%) | 4,758/6,026 (79.0%) | 4,750/6,092 (78.0%) | 66/84 · 65/84 | 3/4 | 1/4 | 76.6% | 12.1% / 97.7% | 1 / 1 / 1 / 0 |
| G2 best | 4,758/6,268 (75.9%) | 4,758/6,026 (79.0%) | 4,750/6,092 (78.0%) | 66/84 · 65/84 | 3/4 | 1/4 | 76.6% | 12.1% / 97.7% | 1 / 1 / 1 / 0 |
| G3 | 6,014/6,268 (95.9%) | 6,014/6,063 (99.2%) | 6,013/6,092 (98.7%) | 83/84 · 79/84 | 4/4 | 0/4 | 95.9% | 89.5% / 97.7% | 0 / 0 / 0 / 0 |
| G3 best | 6,014/6,268 (95.9%) | 6,014/6,063 (99.2%) | 6,013/6,092 (98.7%) | 83/84 · 79/84 | 4/4 | 0/4 | 95.9% | 89.5% / 97.7% | 0 / 0 / 0 / 0 |
| H0 | 5,997/6,268 (95.7%) | 5,997/6,046 (99.2%) | 5,996/6,092 (98.4%) | 82/84 · 78/84 | 4/4 | 0/4 | 95.6% | 89.5% / 97.1% | 0 / 0 / 0 / 0 |
| T1 | 4,299/6,268 (68.6%) | 4,299/4,358 (98.6%) | 4,299/6,092 (70.6%) | 63/84 · 63/84 | 4/4 | 0/4 | 70.5% | 41.8% / 70.6% | 0 / 2 / 2 / 0 |

| Arm | Hypotheses | Raw pool maximum | Propagated pool maximum | Raw selected | Raw regret | After confidence | Propagation delta | Emitted correct |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| G0 | 101 | 6014 | 6018 | 6014 | 0 | 6014 | 0 | 6014 |
| G1 | 107 | 3118 | 3427 | 547 | 2571 | 547 | 178 | 725 |
| G2 | 208 | 6014 | 6018 | 4757 | 1257 | 4757 | 1 | 4758 |
| G3 | 208 | 6014 | 6018 | 6014 | 0 | 6014 | 0 | 6014 |

Median / maximum deterministic beam runtime 1.06 / 1.13 s. Relative partitions per case 24–24. Median pairwise assignment disagreement 43.0 clusters. Clean positions with ≥2 qualified clusters old 20, global relative 19, global admitted 17, expanded 20 of 20 possible positions.

| Arm | Same-level precision | Same-level recall | Adjacent-owner false joins | Correct ordering | Previously missed supported levels recovered |
| --- | --- | --- | --- | --- | --- |
| G0 | 151/156 (96.8%) | 151/165 (91.5%) | 5 | 745/750 (99.3%) | 0/0 |
| G1 | 139/168 (82.7%) | 139/165 (84.2%) | 29 | 568/597 (95.1%) | 0/0 |
| G2 | 153/173 (88.4%) | 153/165 (92.7%) | 20 | 728/748 (97.3%) | 0/0 |
| G3 | 151/156 (96.8%) | 151/165 (91.5%) | 5 | 745/750 (99.3%) | 0/0 |

### retrospective

| Arm | Correct / all | Correct / assigned | Exact Oracle intersection | Strict · 75% | L5 | Shifts | Anatomy-macro | Worst / median | Below 20 / 50 / 80% / blank |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| G0 | 11,633/14,083 (82.6%) | 11,633/13,107 (88.8%) | 11,592/13,241 (87.5%) | 195/239 · 181/239 | 9/12 | 0/12 | 81.9% | 7.4% / 96.2% | 1 / 1 / 4 / 0 |
| G1 | 6,177/14,083 (43.9%) | 6,177/13,091 (47.2%) | 6,157/13,241 (46.5%) | 102/239 · 94/239 | 4/12 | 3/12 | 44.7% | 0.1% / 23.4% | 5 / 8 / 8 / 0 |
| G1 best | 6,177/14,083 (43.9%) | 6,177/13,091 (47.2%) | 6,157/13,241 (46.5%) | 102/239 · 94/239 | 4/12 | 3/12 | 44.7% | 0.1% / 23.4% | 5 / 8 / 8 / 0 |
| G2 | 11,166/14,083 (79.3%) | 11,166/13,319 (83.8%) | 11,146/13,241 (84.2%) | 188/239 · 174/239 | 8/12 | 0/12 | 79.3% | 17.5% / 96.2% | 2 / 2 / 4 / 0 |
| G2 best | 11,166/14,083 (79.3%) | 11,166/13,319 (83.8%) | 11,146/13,241 (84.2%) | 188/239 · 174/239 | 8/12 | 0/12 | 79.3% | 17.5% / 96.2% | 2 / 2 / 4 / 0 |
| G3 | 11,633/14,083 (82.6%) | 11,633/13,107 (88.8%) | 11,592/13,241 (87.5%) | 195/239 · 181/239 | 9/12 | 0/12 | 81.9% | 7.4% / 96.2% | 1 / 1 / 4 / 0 |
| G3 best | 11,633/14,083 (82.6%) | 11,633/13,107 (88.8%) | 11,592/13,241 (87.5%) | 195/239 · 181/239 | 9/12 | 0/12 | 81.9% | 7.4% / 96.2% | 1 / 1 / 4 / 0 |
| H0 | 9,830/14,083 (69.8%) | 9,830/12,294 (80.0%) | 9,791/13,241 (73.9%) | 166/239 · 152/239 | 8/12 | 1/12 | 71.0% | 0.3% / 90.8% | 2 / 2 / 5 / 0 |
| T1 | 10,762/14,083 (76.4%) | 10,762/12,415 (86.7%) | 10,726/13,241 (81.0%) | 177/239 · 163/239 | 8/12 | 0/12 | 75.7% | 25.3% / 87.0% | 0 / 3 / 5 / 0 |

| Arm | Hypotheses | Raw pool maximum | Propagated pool maximum | Raw selected | Raw regret | After confidence | Propagation delta | Emitted correct |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| G0 | 292 | 11728 | 11912 | 11521 | 207 | 11521 | 112 | 11633 |
| G1 | 298 | 10568 | 10581 | 5842 | 4726 | 5842 | 335 | 6177 |
| G2 | 590 | 12641 | 12787 | 11051 | 1590 | 11051 | 115 | 11166 |
| G3 | 590 | 12641 | 12787 | 11521 | 1120 | 11521 | 112 | 11633 |

Median / maximum deterministic beam runtime 1.06 / 1.68 s. Relative partitions per case 24–24. Median pairwise assignment disagreement 44.0 clusters. Clean positions with ≥2 qualified clusters old 54, global relative 53, global admitted 52, expanded 56 of 60 possible positions.

| Arm | Same-level precision | Same-level recall | Adjacent-owner false joins | Correct ordering | Previously missed supported levels recovered |
| --- | --- | --- | --- | --- | --- |
| G0 | 383/415 (92.3%) | 383/420 (91.2%) | 32 | 1,861/1,893 (98.3%) | 0/7 |
| G1 | 370/570 (64.9%) | 370/420 (88.1%) | 158 | 1,587/1,787 (88.8%) | 1/7 |
| G2 | 397/482 (82.4%) | 397/420 (94.5%) | 63 | 1,903/1,988 (95.7%) | 1/7 |
| G3 | 383/415 (92.3%) | 383/420 (91.2%) | 32 | 1,861/1,893 (98.3%) | 0/7 |

### Diagnostic cases

| Anatomy | Qualified | Full reference feasible | Measured anchor | Old clean L3 | Global relative L3 | Global absolute L3 | Full L3 correct-level candidates | Old raw oracle | Expanded raw oracle | Best rejected start | G0 correct | G2 correct | G3 correct | Old L3 offset audit |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| s1029 | 561 | True | True | 3/3 | 3/3 | 3/3 | 0 | 538 | 538 | 62 | 0 | 60 | 0 | qualified row has no old geometric track |
| s1123 | 1125 | True | True | 4/4 | 4/4 | 0/4 | 0 | 0 | 0 | 788 | 0 | 0 | 0 | required tracks can realize the clean group without beam pruning |
| s1373 | 1358 | True | False | 0/6 | 6/6 | 0/6 | 0 | 0 | 0 | 1123 | 0 | 0 | 0 | required fragment grouping has no common legal track offset |
| s1391 | 885 | True | True | 3/3 | 3/3 | 3/3 | 13 | 884 | 884 | 0 | 0 | 761 | 0 | required tracks can realize the clean group without beam pruning |
| s0344 | 1462 | True | True | 4/4 | 4/4 | 4/4 | 0 | 1430 | 1430 | 0 | 1430 | 1430 | 1430 | required tracks can realize the clean group without beam pruning |
| s1372 | 1168 | True | True | 3/4 | 3/4 | 3/4 | 0 | 289 | 847 | 291 | 86 | 204 | 86 | required fragment grouping has no common legal track offset |
| s1233 | 1443 | True | True | 0/5 | 5/5 | 5/5 | 1 | 878 | 1203 | 0 | 878 | 288 | 878 | required fragment grouping has no common legal track offset |
| s1395 | 916 | True | True | 4/4 | 4/4 | 4/4 | 0 | 714 | 714 | 108 | 714 | 714 | 714 | required fragment grouping has no common legal track offset |
| s1404 | 990 | True | True | 4/4 | 4/4 | 4/4 | 6 | 980 | 982 | 0 | 980 | 980 | 980 | required fragment grouping has no common legal track offset |

Clean group counts exclude groups with known cross-owner contamination. The old targeted offset audit checks the required tracks under archived constraints without beam pruning. Statistics from raw hypotheses and propagation are reported in separate columns.
