# Phase 1 Model B V13.6-B

V13.6-B evaluates a retrained nine-feature pairwise ranker on the already generated expanded numbering hypotheses. It preserves the V13.6 global solver, anchor limits, measured geometry, upstream assignments and original qualification masks.

**Decision.** Retain R2/E0, the frozen V13.5-A S5-K50 experimental
method. Retraining reduces ranking regret on JH, but no new method
improves both measured D28 accuracy and preservation against its own
E0. R2/H0 remains the scientific reference.

## 1. Reproduce the archived pools and test common feature extraction

`stage1_landmark_v136b_run audit` verifies partition and source receipts. The fold jobs replay the archived V13.6 ranker and maps before scoring E2–E5.

**Criterion.** Preserve the measured masks and candidate signatures. Reproduce the G0–G3 measured point domains and raw and propagated candidate Oracles. Measure E2 relative to E1 on exactly the same expanded candidate pool.

### 1.1 Method

- Use the separate V13.6-B authorization. The archived false V13.6 G4 receipt keeps its previous hash and interpretation.
- Recompute every feature after deduplicating complete maps. Same-level geometry and ordinal evidence use the original definitions and scene-specific priors. Count alternative absolute starts in the same pool for all maps.
- Record generator provenance for audit, preference sampling and policy outcome logs. The score takes only the nine archived features.
- Check measured XYZ and vertex index ordering via the V13.4-B cloud loader. Match exact Oracle masks, qualified points, majority levels and the raw and propagated pool maxima against the archived V13.6 evaluator.
- Compare hypotheses by source on feature quantiles, frozen scores, measured utility, high-score low-utility tails, dominant shifts and adjacent-owner joins.

### 1.2 Setup

| Setting | Value |
| --- | --- |
| Base | `58f47a101e2a26d475e142ae8f1995c57fdf1d1b` |
| Measured source | `stage1-model-b-v13-4b-20261208` |
| Archived rankers, data and K50 manifests | `stage1-model-b-v13-5a-20261208` |
| Frozen global and expanded maps | `stage1-model-b-v13-6-20261208` |
| Output | `/blue/lampotan/share/vinhnguyen1/cssalt-sonogym/artifacts/stage1-model-b-v13-6b-20261208` |
| Slurm | Frozen-fold fit and score `54616780`, locked replay `54616950`, measured review `54617175`, report tables `54617423` |
| Runtime | Pinned SonoGym CPU wrapper on `anest-dept`, four cores in aggregate |

[Resolved commands](../../experiments/multi_anatomy/stage1_model_b_v13_6b/REPRODUCE.md)

### 1.3 Results

The archived G0–G3 point-domain counts were reproduced on all 28
measured fold anatomies for both representations and on the exact
historical R2 pools. The verified counts are correct / assigned.

| Cohort | Representation | G0 | G1 | G2 | G3 |
| --- | --- | --- | --- | --- | --- |
| D28 (34,023 points) | R2 | 28,358 / 31,083 | 18,775 / 30,238 | 24,445 / 30,740 | 28,358 / 31,083 |
| D28 (34,023 points) | JH | 26,935 / 31,484 | 20,340 / 32,447 | 22,872 / 31,822 | 26,523 / 31,516 |
| Calibration (6,268 points) | R2 | 6,014 / 6,063 | 725 / 5,780 | 4,758 / 6,026 | 6,014 / 6,063 |
| Retrospective (14,083 points) | R2 | 11,633 / 13,107 | 6,177 / 13,091 | 11,166 / 13,319 | 11,633 / 13,107 |

Recomputing features (E2) improves frozen-head R2 final correctness by
861 points and reduces raw regret from 5,726 to 4,842. For JH it
reduces final correctness by 14 points and increases raw regret from
8,880 to 8,891. Only the pool-dependent alternative-start feature
changes on measured D28. It changes 265 legacy R2 vectors and 182
legacy JH vectors. Equivalent maps are checked independently of
generator provenance. The D28 raw and propagated maxima are identical across
E1–E5. They are 30,127 and 30,261 for R2 and 31,359 and 31,387 for
JH. The respective Perfect Oracle counts are 33,254 and 33,300.
Compared with each old raw pool the gains in attainable correctness are
64 points for R2 and 2,241 for JH.

### 1.4 Reading it

- Candidate generation, anatomical priors and anchor admission are shared across the matched comparisons.
- R2 and JH each use 34,023 qualified target points in measured D28. Source memberships and representation-specific Perfect Oracle masks differ.

### 1.5 Files

| File | Contents |
| --- | --- |
| `authorization.json` | V13.6-B approval and immutable V13.6 gate reference |
| `fold-*/actor_freeze.json` | Measured actor checksums and frozen configurations |
| `fold-*/evaluation.json` | Exact measured label, utility, source, feature and rank statistics |
| `fold-*/evaluator/` | Original-index Perfect Oracle qualification arrays |

## 2. Compare measured and synthetic ranker supervision

`stage1_landmark_v136b_run fold` performs grouped inner training, fits cross-fitted outer rankers and evaluates originally measured outer anatomies.

**Criterion.** Prefer measured-only training if the paired synthetic improvement has a 95% lower bound at or below zero. For advancement require increased micro and macro accuracy, at most 1% damage to E0-correct labels, no loss in strict or 75% recovery, and no increase in severe, blank or shifted cases. Engineering targets remain 80% overall, 90% assigned-only, at least 80% correct eligible L5 and at most 10% shifts.

### 2.1 Method

Use paired comparisons with target utility equal to correct qualified points divided by all qualified points on the measured scene. Compare utility differences ≥0.015. Within each source stratum take at most 24 evenly spaced ordinary preferences and 24 hard preferences. Reserve hard draws for preferences involving shifts and adjacent-level mixing, then add pairs where the frozen head prefers the worse hypothesis. Normalize contributions per parent anatomy.

Use the existing RMS feature normalization, L2-regularized pairwise logistic objective, deterministic optimizer and nine-dimensional linear score. Compare penalties 0.05 and 0.50. E4 uses four deterministic descendants from the previously authorized K50 manifest per parent when all four categories are present. Use geometry, adjacent, caudal and combined categories. Revalidate the stored original seed, transform and parent metadata. Apply the frozen global solver to these training descendants and reuse controlled alternatives. The synthetic weighting grid remains 25% and 50%. This compares the specified K50 subset. The scope of inference does not cover refitting over every K50 descendant.

For each inner split fit on its 14 training parents. Regenerate missing inner pools once with the archived V13.6 solver and fold-fitting priors. Use sealed inner validation actor pools where available. Refit outer models using cross-fitted examples for all 21 fitting parents. Their measured and synthetic candidate priors exclude the parent being scored in the corresponding cross-fit. Each measured held-out anatomy remains outside ordinary and synthetic training.

Calculate the median positive top-two raw-score gap independently for each fitted head from its training pools. E5 compares a new raw hypothesis with the exact old candidate on the same new linear scale. Retain the complete old emitted map when the candidate is unchanged, falls below the selected override threshold or the unconditional retention policy wins. The override and confidence settings come from grouped inner predictions.

| Arm | Method |
| --- | --- |
| E0 | Archived V13.5-A G0 from the sealed V13.6 comparison |
| E1 | Archived V13.6 G2 |
| E2 | Consistent features and frozen coefficients |
| E3 | Measured expanded-pool preferences and unrestricted ranking |
| E4 | E3 with additional existing synthetic preferences |
| E5 | Inner-selected head, confidence and calibrated override |

### 2.2 Setup

| Item | Setting |
| --- | --- |
| Protocol | `experiments/multi_anatomy/stage1_model_b_v13_6b/protocol.json` |
| Outer | Four fixed folds of 21 fitting and seven held anatomies |
| Inner | Three fixed grouped splits of 14 fitting and seven validation anatomies |
| Confidence margin grid | 0, 0.25, 0.75 and 1.50 times the head-specific training gap |
| Override grid | 0, 1, 3 and 6 times the head-specific training gap, plus unconditional retention |
| Uncertainty | 10,000 paired anatomy bootstrap draws with seed 6134 |

### 2.3 Results

Measured-only E3 improves JH raw regret from 8,891 to 5,549 relative
to E2, but final accuracy reaches 26,068/34,023 versus 26,935/34,023
for E0. For R2, E3 worsens raw regret from 4,842 to 6,221. Cautious
propagation raises its final count to 26,089, still below E0's 28,358.

E4 adds 195 final correct points over E3 on R2 and loses 2,188 on JH.
The paired 95% interval for E4 minus E3 is −3.8 to +7.2 percentage
points on R2 and −13.6 to −1.2 on JH. This sampled synthetic training
arm offers no reliable incremental benefit. The frozen head selects a global proposal first on 16/28 R2
anatomies and 20/28 JH anatomies. E3 selects one on 3/28 and 8/28.
Reducing the frequency of global selection improves JH ranking on
average. The global candidates have lower median utility and a
heavier high-score, low-utility tail. Within each source's own upper
score quartile, 105 global versus 20 legacy R2 candidates and 60
global versus 13 legacy JH candidates score below 50% utility. It also misses useful global candidates, so the observed
source shift is only partly corrected.

The inner-calibrated E5 policy reduces damage compared with
unrestricted E3. It retains E0 on 22/28 R2 anatomies and on all 28
JH anatomies. Its six R2 overrides lose 1,612 net correct points and
damage 1,679 of 28,358 E0-correct points, above the 1% guard. JH E5
equals E0 because it makes zero replacements. The development
choice therefore retains R2/E0. R2/E0 has 83.3% overall accuracy,
91.2% assigned-only accuracy and 23/28 correct L5 starts. Its 3/27
systematic shifts exceed the 10% target. No arm meets all four
engineering targets on either measured representation.

R2 E3 partially recovers s1029 (135/561), and E4 ranks s1391's
884-point candidate first and emits all 884 labels correctly out
of 885. Neither recovery survives the selected override policy.
R2 s1123 and s1373 still have zero correct points in the admitted
candidate pools. These absolute-anchor admission failures are
outside the ranking experiment. The JH representation has different
candidate availability on those same anatomies. See the per-anatomy
table.

### 2.4 Reading it

- E3 and E4 use the same cautious propagation. Their raw ordering is evaluated separately from its effects.
- E5's raw column describes the proposed top candidate before the override decision. Its final column includes the retained baseline when that policy wins.
- Bootstrap uncertainty uses measured anatomies as units. Preference
  counts are draws across inner runs. They are repeated observations
  of the same development parents.

### 2.5 Files

| File | Contents |
| --- | --- |
| `fold-*/{R2,JH}/inner/*/records.json` | Preferences, fit coefficients and traces, original inner parent splits and grouped calibration trials |
| `fold-*/{R2,JH}/crossfit.json` | Anatomy-balanced final outer training records |
| `development.json` | Out-of-fold measurements, selection, preservation and anatomy-level intervals |

## 3. Lock and score the historical comparison

`stage1_landmark_v136b_run historical` selects only from D28 out-of-fold results, refits on the 28 allowed parents and seals the model and evaluation choices before historical scoring.

**Criterion.** Preserve the approved scope, score the four held-out metrics and report each prescribed failure case. Retain R2/H0 as the scientific reference pending independent confirmation.

### 3.1 Method

- Use the exact archived R2 historical pools, frozen heads and masks.
- Historical JH had no sealed all-D28 V13.6 expanded pool or V13.5-A S5-K50 head. Assemble its diagnostic pools with the unchanged solver and locked D28 JH priors, then use the fixed mean of the four archived JH outer heads as its frozen comparator. Keep this setup distinguishable from exact R2 historical reproduction.
- Refit E3 and E4 on cross-fitted measured D28 preferences and the existing synthetic records. Freeze penalty choices, learned scales and modal overrides before applying historical labels.
- Export exact measured maps for the thirteen diagnostic cases, covering four development and nine retrospective anatomies. Reuse existing actor and evaluator views with their separate data partitions.

### 3.2 Setup

| Item | Setting |
| --- | --- |
| Historical | Four calibration and twelve previously exposed retrospective anatomies |
| Measured report | Comparison for both R2 and JH |
| Review package | `MODEL_B_V13_6B_REVIEW.zip` |
| Clinical validation | `NOT_ESTABLISHED` |

### 3.3 Results

The modal historical policy uses E3 and unconditional E0 retention
for both representations. Both refitted E3 heads use penalty 0.50.
Their independent raw-score gap units are 0.00361 for R2 and 0.01371 for
JH. Both refitted E4 heads use penalty 0.50 and synthetic weight 0.25.

On the 12 retrospective anatomies, R2 E0 and E5 reach 11,633/14,083
(82.6%) and 195/239 strict numbered structures. Their 181/239 high
coverage structures and 11,633/13,107 assigned-only accuracy (88.8%)
also match exactly. Both have 9/12 correct L5 starts and zero systematic
shifts. The gap to the propagated expanded-pool Oracle is 1,154 points
out of 12,787 attainable. The corresponding measured D28 gap for
retained R2/E0 is 1,903 out of 30,261.

Under unrestricted ranking on historical R2, E2, E3 and E4 reach
8,992, 10,871 and 10,845 correct points. E3 minus E0 is −5.4 percentage
points with a paired 95% interval of −11.0 to −1.1. E3 damages 776
previously correct labels. This includes 383 on s0344 and 93 on s1404.
The historical JH diagnostic comparison has the same qualitative
outcome. E3 recovers 10,162/14,083 versus 11,780/14,083 for its
diagnostic E0. R2 E3 calibration has 5,986/6,268 correct versus
6,014/6,268 for E0.

- **s1372.** The best expanded raw map has 847 correct points and
  moves from rank 32 to rank 30 under both retrained heads. The two
  clean three-cluster L3 candidates move from ranks 31 and 32 to 29
  and 30. No frozen candidate contains all four qualified L3 clusters
  in a clean L3 group. E3 selects a map with 84 raw and 86 final
  correct. E4 selects one with 271 raw and 295 final correct. Raw regret
  remains 763 and 576 points, respectively.
- **s1233.** The 1,203-point candidate with all five qualified L3
  clusters at the correct level moves from rank 22 to 19 under E3 and
  rank 20 under E4. Both heads select a 616-point raw map (587-point
  regret) and propagate to 708/1,443, below E0's 878. Both retain all
  292 previously correct L4 points and all 276 previously correct L5
  points. The deficit lies elsewhere in the sequence.
- **Preservation.** Locked E5 retains every E0 label on the historical
  R2 anatomies. Unrestricted E3 keeps the correct counts essentially
  intact on s0963, s0965, s1287, s1383 and s1387 while regressing on
  s0344 and s1404. Consistent features alone cause a large historical
  regression on s1383. The raw expanded pool still contains strong
  alternatives on these anatomies.

The run completed all four outer folds, the frozen historical benchmark
and 308 landmark regression tests. Exact-index exports, viewer payload
separation and package contents have separate SHA-256 receipts.

### 3.4 Reading it

- The retrospective cohorts retain prior development exposure. Phase 1 remains open.

### 3.5 Files

| File | Contents |
| --- | --- |
| `locked/configuration.json` | Head weights and comparison policies frozen before historical scoring |
| `historical.json` | Historical measured metrics, raw rankings and exact preservation |
| `review/actor/index_actor.html`, `review/evaluator/index.html` | Separate measured diagnostic views |
| `SHA256SUMS` | File inventory inside the review ZIP |

[Compact per-anatomy report](PHASE1_MODEL_B_V13_6B_PER_ANATOMY.md)

## 4. Numerical tables

### measured D28 R2

| Arm | Correct / all | Correct / assigned | Coverage | Exact Oracle intersection | Strict · 75% | L5 | Shifts | Macro | Worst / median | Below 20 / 50 / 80% / blank | Exact chain | Correct damage | Formerly wrong corrected | Preservation passed | Engineering passed |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| E0 | 28,358/34,023 (83.3%) | 28,358/31,083 (91.2%) | 31,083/34,023 (91.4%) | 28,353/33,254 (85.3%) | 443/526 · 427/526 | 23/28 | 3/27 | 80.8% | 0.0% / 97.4% | 4 / 4 / 6 / 1 | 22/28 | 0 | 0 | True | False |
| E1 | 24,445/34,023 (71.8%) | 24,445/30,740 (79.5%) | 30,740/34,023 (90.4%) | 24,433/33,254 (73.5%) | 376/526 · 359/526 | 17/28 | 7/27 | 66.4% | 0.0% / 89.9% | 6 / 10 / 12 / 1 | 14/28 | 5358 | 1244 | False | False |
| E2 | 25,306/34,023 (74.4%) | 25,306/31,014 (81.6%) | 31,014/34,023 (91.2%) | 25,294/33,254 (76.1%) | 390/526 · 373/526 | 17/28 | 6/27 | 68.9% | 0.0% / 92.4% | 6 / 9 / 11 / 1 | 15/28 | 4413 | 1244 | False | False |
| E3 | 26,089/34,023 (76.7%) | 26,089/30,251 (86.2%) | 30,251/34,023 (88.9%) | 26,067/33,254 (78.4%) | 409/526 · 393/526 | 20/28 | 3/27 | 74.1% | 0.0% / 96.0% | 4 / 5 / 12 / 1 | 16/28 | 2677 | 134 | False | False |
| E4 | 26,284/34,023 (77.3%) | 26,284/30,053 (87.5%) | 30,053/34,023 (88.3%) | 26,261/33,254 (79.0%) | 406/526 · 390/526 | 21/28 | 2/27 | 76.0% | 0.0% / 96.0% | 3 / 4 / 12 / 1 | 15/28 | 3367 | 1018 | False | False |
| E5 | 26,746/34,023 (78.6%) | 26,746/31,040 (86.2%) | 31,040/34,023 (91.2%) | 26,736/33,254 (80.4%) | 417/526 · 402/526 | 20/28 | 4/27 | 75.0% | 0.0% / 96.2% | 5 / 5 / 9 / 1 | 19/28 | 1679 | 59 | False | False |
| H0 | 24,855/34,023 (73.1%) | 24,855/27,119 (91.7%) | 27,119/34,023 (79.7%) | 24,853/33,254 (74.7%) | 393/526 · 385/526 | 20/28 | 4/25 | 71.6% | 0.0% / 95.9% | 7 / 7 / 7 / 3 | 21/28 | 3602 | 0 | False | False |
| T1 | 22,530/34,023 (66.2%) | 22,530/26,755 (84.2%) | 26,755/34,023 (78.6%) | 22,528/33,254 (67.7%) | 357/526 · 342/526 | 19/28 | 3/25 | 63.7% | 0.0% / 79.8% | 6 / 9 / 14 / 3 | 13/28 | 5941 | 0 | False | False |

| Arm | Raw pool | Propagated pool | Perfect | Raw proposed correct | Raw regret | After confidence | Emitted | Gap to propagated | Same-level precision | Same-level recall |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| E0 | 30063 | 30198 | 33254 | 28106 | 1957 | 28106 | 28358 | 1840 | 855/873 (97.9%) | 855/978 (87.4%) |
| E1 | 30127 | 30261 | 33254 | 24401 | 5726 | 24401 | 24445 | 5816 | 846/991 (85.4%) | 846/978 (86.5%) |
| E2 | 30127 | 30261 | 33254 | 25285 | 4842 | 25285 | 25306 | 4955 | 852/992 (85.9%) | 852/978 (87.1%) |
| E3 | 30127 | 30261 | 33254 | 23906 | 6221 | 23906 | 26089 | 4172 | 663/738 (89.8%) | 663/978 (67.8%) |
| E4 | 30127 | 30261 | 33254 | 24086 | 6041 | 24086 | 26284 | 3977 | 619/714 (86.7%) | 619/978 (63.3%) |
| E5 | 30127 | 30261 | 33254 | 23906 | 6221 | 25840 | 26746 | 3515 | 663/738 (89.8%) | 663/978 (67.8%) |

| Arm | Overall 95% | Assigned-only 95% | Strict 95% | 75%-coverage 95% |
| --- | --- | --- | --- | --- |
| E1 | -23.5 to -1.1 | -25.2 to -0.1 | -25.3 to -1.8 | -25.5 to -1.9 |
| E2 | -20.2 to +0.6 | -22.1 to +1.3 | -21.7 to -0.4 | -21.8 to -0.5 |
| E3 | -13.8 to -1.2 | -12.2 to +0.6 | -14.0 to -0.7 | -14.0 to -0.8 |
| E4 | -15.0 to +3.3 | -12.5 to +5.4 | -15.7 to +1.6 | -15.7 to +1.5 |
| E5 | -11.5 to -0.3 | -11.9 to -0.4 | -12.1 to +0.0 | -12.0 to +0.2 |

Paired differences against E0 in percentage points, resampled at the anatomy level.

### measured D28 JH

| Arm | Correct / all | Correct / assigned | Coverage | Exact Oracle intersection | Strict · 75% | L5 | Shifts | Macro | Worst / median | Below 20 / 50 / 80% / blank | Exact chain | Correct damage | Formerly wrong corrected | Preservation passed | Engineering passed |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| E0 | 26,935/34,023 (79.2%) | 26,935/31,484 (85.6%) | 31,484/34,023 (92.5%) | 26,920/33,300 (80.8%) | 432/526 · 408/526 | 23/28 | 3/28 | 81.0% | 0.0% / 94.9% | 3 / 3 / 6 / 0 | 21/28 | 0 | 0 | True | False |
| E1 | 22,872/34,023 (67.2%) | 22,872/31,822 (71.9%) | 31,822/34,023 (93.5%) | 22,844/33,300 (68.6%) | 350/526 · 328/526 | 17/28 | 8/28 | 64.1% | 0.0% / 90.2% | 6 / 12 / 12 / 0 | 15/28 | 6318 | 1847 | False | False |
| E2 | 22,858/34,023 (67.2%) | 22,858/31,805 (71.9%) | 31,805/34,023 (93.5%) | 22,830/33,300 (68.6%) | 350/526 · 328/526 | 17/28 | 8/28 | 64.0% | 0.0% / 90.2% | 6 / 12 / 12 / 0 | 15/28 | 6318 | 1847 | False | False |
| E3 | 26,068/34,023 (76.6%) | 26,068/31,398 (83.0%) | 31,398/34,023 (92.3%) | 26,066/33,300 (78.3%) | 414/526 · 391/526 | 23/28 | 4/28 | 74.7% | 0.0% / 95.7% | 6 / 6 / 8 / 0 | 21/28 | 1829 | 593 | False | False |
| E4 | 23,880/34,023 (70.2%) | 23,880/31,262 (76.4%) | 31,262/34,023 (91.9%) | 23,878/33,300 (71.7%) | 369/526 · 346/526 | 19/28 | 6/28 | 66.1% | 0.0% / 83.7% | 7 / 9 / 11 / 0 | 16/28 | 4046 | 595 | False | False |
| E5 | 26,935/34,023 (79.2%) | 26,935/31,484 (85.6%) | 31,484/34,023 (92.5%) | 26,920/33,300 (80.8%) | 432/526 · 408/526 | 23/28 | 3/28 | 81.0% | 0.0% / 94.9% | 3 / 3 / 6 / 0 | 21/28 | 0 | 0 | True | False |
| H0 | 26,648/34,023 (78.3%) | 26,648/30,775 (86.6%) | 30,775/34,023 (90.5%) | 26,637/33,300 (80.0%) | 430/526 · 409/526 | 23/28 | 4/28 | 78.0% | 0.0% / 93.4% | 4 / 5 / 6 / 0 | 23/28 | 1772 | 1124 | False | False |
| T1 | 22,918/34,023 (67.4%) | 22,918/27,364 (83.8%) | 27,364/34,023 (80.4%) | 22,909/33,300 (68.8%) | 365/526 · 343/526 | 21/28 | 2/26 | 68.1% | 0.0% / 82.5% | 5 / 8 / 13 / 2 | 15/28 | 4581 | 13 | False | False |

| Arm | Raw pool | Propagated pool | Perfect | Raw proposed correct | Raw regret | After confidence | Emitted | Gap to propagated | Same-level precision | Same-level recall |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| E0 | 29118 | 29420 | 33300 | 26709 | 2409 | 26709 | 26935 | 2485 | 804/842 (95.5%) | 804/946 (85.0%) |
| E1 | 31359 | 31387 | 33300 | 22479 | 8880 | 22479 | 22872 | 8515 | 853/1,015 (84.0%) | 853/946 (90.2%) |
| E2 | 31359 | 31387 | 33300 | 22468 | 8891 | 22468 | 22858 | 8529 | 853/1,015 (84.0%) | 853/946 (90.2%) |
| E3 | 31359 | 31387 | 33300 | 25810 | 5549 | 25810 | 26068 | 5319 | 836/876 (95.4%) | 836/946 (88.4%) |
| E4 | 31359 | 31387 | 33300 | 23183 | 8176 | 23183 | 23880 | 7507 | 788/901 (87.5%) | 788/946 (83.3%) |
| E5 | 31359 | 31387 | 33300 | 25810 | 5549 | 26709 | 26935 | 4452 | 836/876 (95.4%) | 836/946 (88.4%) |

| Arm | Overall 95% | Assigned-only 95% | Strict 95% | 75%-coverage 95% |
| --- | --- | --- | --- | --- |
| E1 | -25.5 to +0.5 | -28.0 to -0.7 | -29.9 to -1.9 | -29.4 to -1.6 |
| E2 | -25.5 to +0.5 | -28.0 to -0.7 | -29.9 to -1.9 | -29.4 to -1.6 |
| E3 | -10.2 to +4.0 | -11.1 to +4.7 | -12.1 to +4.2 | -11.6 to +4.2 |
| E4 | -19.1 to -0.3 | -20.5 to +0.4 | -23.5 to -1.3 | -23.4 to -1.1 |
| E5 | +0.0 to +0.0 | +0.0 to +0.0 | +0.0 to +0.0 | +0.0 to +0.0 |

Paired differences against E0 in percentage points, resampled at the anatomy level.

### calibration R2

| Arm | Correct / all | Correct / assigned | Coverage | Exact Oracle intersection | Strict · 75% | L5 | Shifts | Macro | Worst / median | Below 20 / 50 / 80% / blank | Exact chain | Correct damage | Formerly wrong corrected | Preservation passed | Engineering passed |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| E0 | 6,014/6,268 (95.9%) | 6,014/6,063 (99.2%) | 6,063/6,268 (96.7%) | 6,013/6,092 (98.7%) | 83/84 · 79/84 | 4/4 | 0/4 | 95.9% | 89.5% / 97.7% | 0 / 0 / 0 / 0 | 4/4 | 0 | 0 | True | True |
| E1 | 4,758/6,268 (75.9%) | 4,758/6,026 (79.0%) | 6,026/6,268 (96.1%) | 4,750/6,092 (78.0%) | 66/84 · 65/84 | 3/4 | 1/4 | 76.6% | 12.1% / 97.7% | 1 / 1 / 1 / 0 | 3/4 | 1275 | 18 | False | False |
| E2 | 4,758/6,268 (75.9%) | 4,758/6,026 (79.0%) | 6,026/6,268 (96.1%) | 4,750/6,092 (78.0%) | 66/84 · 65/84 | 3/4 | 1/4 | 76.6% | 12.1% / 97.7% | 1 / 1 / 1 / 0 | 3/4 | 1275 | 18 | False | False |
| E3 | 5,986/6,268 (95.5%) | 5,986/6,037 (99.2%) | 6,037/6,268 (96.3%) | 5,985/6,092 (98.2%) | 82/84 · 79/84 | 4/4 | 0/4 | 95.4% | 88.5% / 97.3% | 0 / 0 / 0 / 0 | 3/4 | 28 | 0 | False | True |
| E4 | 5,857/6,268 (93.4%) | 5,857/6,020 (97.3%) | 6,020/6,268 (96.0%) | 5,856/6,092 (96.1%) | 77/84 · 74/84 | 4/4 | 0/4 | 93.4% | 88.5% / 93.9% | 0 / 0 / 0 / 0 | 1/4 | 157 | 0 | False | True |
| E5 | 6,014/6,268 (95.9%) | 6,014/6,063 (99.2%) | 6,063/6,268 (96.7%) | 6,013/6,092 (98.7%) | 83/84 · 79/84 | 4/4 | 0/4 | 95.9% | 89.5% / 97.7% | 0 / 0 / 0 / 0 | 4/4 | 0 | 0 | True | True |
| H0 | 5,997/6,268 (95.7%) | 5,997/6,046 (99.2%) | 6,046/6,268 (96.5%) | 5,996/6,092 (98.4%) | 82/84 · 78/84 | 4/4 | 0/4 | 95.6% | 89.5% / 97.1% | 0 / 0 / 0 / 0 | 4/4 | 17 | 0 | False | True |
| T1 | 4,299/6,268 (68.6%) | 4,299/4,358 (98.6%) | 4,358/6,268 (69.5%) | 4,299/6,092 (70.6%) | 63/84 · 63/84 | 4/4 | 0/4 | 70.5% | 41.8% / 70.6% | 0 / 2 / 2 / 0 | 3/4 | 1715 | 0 | False | False |

| Arm | Raw pool | Propagated pool | Perfect | Raw proposed correct | Raw regret | After confidence | Emitted | Gap to propagated | Same-level precision | Same-level recall |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| E0 | 6014 | 6018 | 6092 | 6014 | 0 | 6014 | 6014 | 4 | 151/156 (96.8%) | 151/165 (91.5%) |
| E1 | 6014 | 6018 | 6092 | 4757 | 1257 | 4757 | 4758 | 1260 | 153/173 (88.4%) | 153/165 (92.7%) |
| E2 | 6014 | 6018 | 6092 | 4757 | 1257 | 4757 | 4758 | 1260 | 153/173 (88.4%) | 153/165 (92.7%) |
| E3 | 6014 | 6018 | 6092 | 5603 | 411 | 5603 | 5986 | 32 | 130/132 (98.5%) | 130/165 (78.8%) |
| E4 | 6014 | 6018 | 6092 | 5566 | 448 | 5566 | 5857 | 161 | 118/132 (89.4%) | 118/165 (71.5%) |
| E5 | 6014 | 6018 | 6092 | 5603 | 411 | 6014 | 6014 | 4 | 130/132 (98.5%) | 130/165 (78.8%) |

| Arm | Overall 95% | Assigned-only 95% | Strict 95% | 75%-coverage 95% |
| --- | --- | --- | --- | --- |
| E1 | -57.5 to +0.0 | -60.9 to +0.0 | -63.0 to +0.0 | -51.9 to +0.0 |
| E2 | -57.5 to +0.0 | -60.9 to +0.0 | -63.0 to +0.0 | -51.9 to +0.0 |
| E3 | -1.0 to +0.0 | -0.2 to +0.0 | -3.6 to +0.0 | +0.0 to +0.0 |
| E4 | -4.3 to -1.2 | -4.4 to -0.1 | -12.2 to -2.3 | -12.0 to -1.2 |
| E5 | +0.0 to +0.0 | +0.0 to +0.0 | +0.0 to +0.0 | +0.0 to +0.0 |

Paired differences against E0 in percentage points, resampled at the anatomy level.

### calibration JH

| Arm | Correct / all | Correct / assigned | Coverage | Exact Oracle intersection | Strict · 75% | L5 | Shifts | Macro | Worst / median | Below 20 / 50 / 80% / blank | Exact chain | Correct damage | Formerly wrong corrected | Preservation passed | Engineering passed |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| E0 | 6,047/6,268 (96.5%) | 6,047/6,121 (98.8%) | 6,121/6,268 (97.7%) | 6,041/6,099 (99.0%) | 79/84 · 74/84 | 4/4 | 0/4 | 96.2% | 93.5% / 96.0% | 0 / 0 / 0 / 0 | 4/4 | 0 | 0 | True | True |
| E1 | 4,837/6,268 (77.2%) | 4,837/6,130 (78.9%) | 6,130/6,268 (97.8%) | 4,797/6,099 (78.7%) | 64/84 · 61/84 | 3/4 | 1/4 | 77.6% | 18.4% / 96.3% | 1 / 1 / 1 / 0 | 3/4 | 1270 | 51 | False | False |
| E2 | 4,837/6,268 (77.2%) | 4,837/6,130 (78.9%) | 6,130/6,268 (97.8%) | 4,797/6,099 (78.7%) | 64/84 · 61/84 | 3/4 | 1/4 | 77.6% | 18.4% / 96.3% | 1 / 1 / 1 / 0 | 3/4 | 1270 | 51 | False | False |
| E3 | 4,836/6,268 (77.2%) | 4,836/6,129 (78.9%) | 6,129/6,268 (97.8%) | 4,796/6,099 (78.6%) | 64/84 · 61/84 | 3/4 | 1/4 | 77.6% | 18.4% / 96.3% | 1 / 1 / 1 / 0 | 3/4 | 1270 | 51 | False | False |
| E4 | 4,806/6,268 (76.7%) | 4,806/6,098 (78.8%) | 6,098/6,268 (97.3%) | 4,766/6,099 (78.1%) | 63/84 · 61/84 | 3/4 | 1/4 | 77.0% | 18.4% / 95.0% | 1 / 1 / 1 / 0 | 3/4 | 1300 | 51 | False | False |
| E5 | 6,047/6,268 (96.5%) | 6,047/6,121 (98.8%) | 6,121/6,268 (97.7%) | 6,041/6,099 (99.0%) | 79/84 · 74/84 | 4/4 | 0/4 | 96.2% | 93.5% / 96.0% | 0 / 0 / 0 / 0 | 4/4 | 0 | 0 | True | True |
| H0 | 5,871/6,268 (93.7%) | 5,871/5,944 (98.8%) | 5,944/6,268 (94.8%) | 5,865/6,099 (96.2%) | 76/84 · 72/84 | 4/4 | 0/4 | 93.4% | 89.8% / 92.8% | 0 / 0 / 0 / 0 | 4/4 | 176 | 0 | False | True |
| T1 | 5,837/6,268 (93.1%) | 5,837/5,910 (98.8%) | 5,910/6,268 (94.3%) | 5,831/6,099 (95.6%) | 74/84 · 70/84 | 4/4 | 0/4 | 92.9% | 88.9% / 92.2% | 0 / 0 / 0 / 0 | 4/4 | 210 | 0 | False | True |

| Arm | Raw pool | Propagated pool | Perfect | Raw proposed correct | Raw regret | After confidence | Emitted | Gap to propagated | Same-level precision | Same-level recall |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| E0 | 6047 | 6047 | 6099 | 6047 | 0 | 6047 | 6047 | 0 | 144/144 (100.0%) | 144/149 (96.6%) |
| E1 | 6056 | 6056 | 6099 | 4837 | 1219 | 4837 | 4837 | 1219 | 149/164 (90.9%) | 149/149 (100.0%) |
| E2 | 6056 | 6056 | 6099 | 4837 | 1219 | 4837 | 4837 | 1219 | 149/164 (90.9%) | 149/149 (100.0%) |
| E3 | 6056 | 6056 | 6099 | 4836 | 1220 | 4836 | 4836 | 1220 | 149/164 (90.9%) | 149/149 (100.0%) |
| E4 | 6056 | 6056 | 6099 | 4806 | 1250 | 4806 | 4806 | 1250 | 146/161 (90.7%) | 146/149 (98.0%) |
| E5 | 6056 | 6056 | 6099 | 4836 | 1220 | 6047 | 6047 | 9 | 149/164 (90.9%) | 149/149 (100.0%) |

| Arm | Overall 95% | Assigned-only 95% | Strict 95% | 75%-coverage 95% |
| --- | --- | --- | --- | --- |
| E1 | -55.7 to +0.4 | -57.2 to +0.0 | -55.6 to +0.0 | -48.1 to +0.0 |
| E2 | -55.7 to +0.4 | -57.2 to +0.0 | -55.6 to +0.0 | -48.1 to +0.0 |
| E3 | -55.7 to +0.4 | -57.2 to +0.0 | -55.6 to +0.0 | -48.1 to +0.0 |
| E4 | -55.7 to +0.2 | -57.2 to +0.0 | -56.2 to +0.0 | -48.1 to +0.0 |
| E5 | +0.0 to +0.0 | +0.0 to +0.0 | +0.0 to +0.0 | +0.0 to +0.0 |

Paired differences against E0 in percentage points, resampled at the anatomy level.

### retrospective R2

| Arm | Correct / all | Correct / assigned | Coverage | Exact Oracle intersection | Strict · 75% | L5 | Shifts | Macro | Worst / median | Below 20 / 50 / 80% / blank | Exact chain | Correct damage | Formerly wrong corrected | Preservation passed | Engineering passed |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| E0 | 11,633/14,083 (82.6%) | 11,633/13,107 (88.8%) | 13,107/14,083 (93.1%) | 11,592/13,241 (87.5%) | 195/239 · 181/239 | 9/12 | 0/12 | 81.9% | 7.4% / 96.2% | 1 / 1 / 4 / 0 | 8/12 | 0 | 0 | True | False |
| E1 | 11,166/14,083 (79.3%) | 11,166/13,319 (83.8%) | 13,319/14,083 (94.6%) | 11,146/13,241 (84.2%) | 188/239 · 174/239 | 8/12 | 0/12 | 79.3% | 17.5% / 96.2% | 2 / 2 / 4 / 0 | 8/12 | 602 | 118 | False | False |
| E2 | 8,992/14,083 (63.9%) | 8,992/13,223 (68.0%) | 13,223/14,083 (93.9%) | 8,975/13,241 (67.8%) | 160/239 · 147/239 | 7/12 | 2/12 | 65.8% | 0.1% / 96.2% | 4 / 4 / 5 / 0 | 7/12 | 2781 | 122 | False | False |
| E3 | 10,871/14,083 (77.2%) | 10,871/12,914 (84.2%) | 12,914/14,083 (91.7%) | 10,832/13,241 (81.8%) | 183/239 · 169/239 | 8/12 | 0/12 | 76.8% | 7.4% / 92.6% | 1 / 2 / 5 / 0 | 6/12 | 776 | 4 | False | False |
| E4 | 10,845/14,083 (77.0%) | 10,845/12,938 (83.8%) | 12,938/14,083 (91.9%) | 10,809/13,241 (81.6%) | 181/239 · 167/239 | 8/12 | 0/12 | 76.8% | 25.3% / 84.9% | 0 / 2 / 5 / 0 | 5/12 | 1020 | 203 | False | False |
| E5 | 11,633/14,083 (82.6%) | 11,633/13,107 (88.8%) | 13,107/14,083 (93.1%) | 11,592/13,241 (87.5%) | 195/239 · 181/239 | 9/12 | 0/12 | 81.9% | 7.4% / 96.2% | 1 / 1 / 4 / 0 | 8/12 | 0 | 0 | True | False |
| H0 | 9,830/14,083 (69.8%) | 9,830/12,294 (80.0%) | 12,294/14,083 (87.3%) | 9,791/13,241 (73.9%) | 166/239 · 152/239 | 8/12 | 1/12 | 71.0% | 0.3% / 90.8% | 2 / 2 / 5 / 0 | 7/12 | 1807 | 4 | False | False |
| T1 | 10,762/14,083 (76.4%) | 10,762/12,415 (86.7%) | 12,415/14,083 (88.2%) | 10,726/13,241 (81.0%) | 177/239 · 163/239 | 8/12 | 0/12 | 75.7% | 25.3% / 87.0% | 0 / 3 / 5 / 0 | 6/12 | 1094 | 203 | False | False |

| Arm | Raw pool | Propagated pool | Perfect | Raw proposed correct | Raw regret | After confidence | Emitted | Gap to propagated | Same-level precision | Same-level recall |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| E0 | 11728 | 11912 | 13241 | 11521 | 207 | 11521 | 11633 | 279 | 383/415 (92.3%) | 383/420 (91.2%) |
| E1 | 12641 | 12787 | 13241 | 11051 | 1590 | 11051 | 11166 | 1621 | 397/482 (82.4%) | 397/420 (94.5%) |
| E2 | 12641 | 12787 | 13241 | 8877 | 3764 | 8877 | 8992 | 3795 | 397/496 (80.0%) | 397/420 (94.5%) |
| E3 | 12641 | 12787 | 13241 | 10045 | 2596 | 10045 | 10871 | 1916 | 289/341 (84.8%) | 289/420 (68.8%) |
| E4 | 12641 | 12787 | 13241 | 9874 | 2767 | 9874 | 10845 | 1942 | 248/314 (79.0%) | 248/420 (59.0%) |
| E5 | 12641 | 12787 | 13241 | 10045 | 2596 | 11521 | 11633 | 1154 | 289/341 (84.8%) | 289/420 (68.8%) |

| Arm | Overall 95% | Assigned-only 95% | Strict 95% | 75%-coverage 95% |
| --- | --- | --- | --- | --- |
| E1 | -12.2 to +2.5 | -15.8 to +1.2 | -11.0 to +2.5 | -11.0 to +2.5 |
| E2 | -40.8 to +0.1 | -44.0 to -0.0 | -32.8 to +0.0 | -32.1 to +0.0 |
| E3 | -11.0 to -1.1 | -10.5 to -0.5 | -9.5 to -1.3 | -9.5 to -1.3 |
| E4 | -12.1 to +0.9 | -11.4 to +1.2 | -13.8 to +2.1 | -13.8 to +2.1 |
| E5 | +0.0 to +0.0 | +0.0 to +0.0 | +0.0 to +0.0 | +0.0 to +0.0 |

Paired differences against E0 in percentage points, resampled at the anatomy level.

### retrospective JH

| Arm | Correct / all | Correct / assigned | Coverage | Exact Oracle intersection | Strict · 75% | L5 | Shifts | Macro | Worst / median | Below 20 / 50 / 80% / blank | Exact chain | Correct damage | Formerly wrong corrected | Preservation passed | Engineering passed |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| E0 | 11,780/14,083 (83.6%) | 11,780/13,327 (88.4%) | 13,327/14,083 (94.6%) | 11,745/13,398 (87.7%) | 190/239 · 180/239 | 10/12 | 0/12 | 83.5% | 5.9% / 96.5% | 1 / 1 / 3 / 0 | 9/12 | 0 | 0 | True | False |
| E1 | 8,093/14,083 (57.5%) | 8,093/13,521 (59.9%) | 13,521/14,083 (96.0%) | 8,063/13,398 (60.2%) | 139/239 · 130/239 | 6/12 | 5/12 | 61.2% | 6.0% / 83.9% | 4 / 5 / 6 / 0 | 6/12 | 3768 | 35 | False | False |
| E2 | 8,093/14,083 (57.5%) | 8,093/13,521 (59.9%) | 13,521/14,083 (96.0%) | 8,063/13,398 (60.2%) | 139/239 · 130/239 | 6/12 | 5/12 | 61.2% | 6.0% / 83.9% | 4 / 5 / 6 / 0 | 6/12 | 3768 | 35 | False | False |
| E3 | 10,162/14,083 (72.2%) | 10,162/13,390 (75.9%) | 13,390/14,083 (95.1%) | 10,130/13,398 (75.6%) | 166/239 · 156/239 | 8/12 | 2/12 | 74.2% | 5.9% / 96.1% | 2 / 3 / 4 / 0 | 8/12 | 1645 | 20 | False | False |
| E4 | 10,157/14,083 (72.1%) | 10,157/13,384 (75.9%) | 13,384/14,083 (95.0%) | 10,125/13,398 (75.6%) | 166/239 · 156/239 | 8/12 | 2/12 | 74.2% | 5.9% / 96.1% | 2 / 3 / 4 / 0 | 8/12 | 1645 | 20 | False | False |
| E5 | 11,780/14,083 (83.6%) | 11,780/13,327 (88.4%) | 13,327/14,083 (94.6%) | 11,745/13,398 (87.7%) | 190/239 · 180/239 | 10/12 | 0/12 | 83.5% | 5.9% / 96.5% | 1 / 1 / 3 / 0 | 9/12 | 0 | 0 | True | False |
| H0 | 9,498/14,083 (67.4%) | 9,498/11,423 (83.1%) | 11,423/14,083 (81.1%) | 9,476/13,398 (70.7%) | 159/239 · 150/239 | 9/12 | 2/11 | 67.3% | 0.0% / 88.3% | 3 / 3 / 5 / 1 | 8/12 | 2818 | 436 | False | False |
| T1 | 8,342/14,083 (59.2%) | 8,342/11,699 (71.3%) | 11,699/14,083 (83.1%) | 8,307/13,398 (62.0%) | 132/239 · 124/239 | 9/12 | 2/12 | 57.3% | 0.2% / 56.8% | 2 / 5 / 7 / 0 | 5/12 | 3465 | 15 | False | False |

| Arm | Raw pool | Propagated pool | Perfect | Raw proposed correct | Raw regret | After confidence | Emitted | Gap to propagated | Same-level precision | Same-level recall |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| E0 | 12155 | 12478 | 13398 | 11518 | 637 | 11518 | 11780 | 698 | 338/367 (92.1%) | 338/385 (87.8%) |
| E1 | 12482 | 12588 | 13398 | 8030 | 4452 | 8030 | 8093 | 4495 | 362/466 (77.7%) | 362/385 (94.0%) |
| E2 | 12482 | 12588 | 13398 | 8030 | 4452 | 8030 | 8093 | 4495 | 362/466 (77.7%) | 362/385 (94.0%) |
| E3 | 12482 | 12588 | 13398 | 10093 | 2389 | 10093 | 10162 | 2426 | 352/415 (84.8%) | 352/385 (91.4%) |
| E4 | 12482 | 12588 | 13398 | 10088 | 2394 | 10088 | 10157 | 2431 | 352/415 (84.8%) | 352/385 (91.4%) |
| E5 | 12482 | 12588 | 13398 | 10093 | 2389 | 11518 | 11780 | 808 | 352/415 (84.8%) | 352/385 (91.4%) |

| Arm | Overall 95% | Assigned-only 95% | Strict 95% | 75%-coverage 95% |
| --- | --- | --- | --- | --- |
| E1 | -47.8 to -5.5 | -50.4 to -7.0 | -40.4 to -4.8 | -39.8 to -4.4 |
| E2 | -47.8 to -5.5 | -50.4 to -7.0 | -40.4 to -4.8 | -39.8 to -4.4 |
| E3 | -28.7 to +0.1 | -30.5 to -0.0 | -25.3 to +0.0 | -25.3 to +0.0 |
| E4 | -28.8 to +0.0 | -30.5 to +0.0 | -25.3 to +0.0 | -25.3 to +0.0 |
| E5 | +0.0 to +0.0 | +0.0 to +0.0 | +0.0 to +0.0 | +0.0 to +0.0 |

Paired differences against E0 in percentage points, resampled at the anatomy level.

### E5 override actions

| Cohort | Representation | Retained E0 | Different old | Global | Improved | Regressed | Any previously correct label damaged |
| --- | --- | --- | --- | --- | --- | --- | --- |
| measured D28 | R2 | 22 | 5 | 1 | 0 | 4 | 4 |
| measured D28 | JH | 28 | 0 | 0 | 0 | 0 | 0 |
| calibration | R2 | 4 | 0 | 0 | 0 | 0 | 0 |
| calibration | JH | 4 | 0 | 0 | 0 | 0 | 0 |
| retrospective | R2 | 12 | 0 | 0 | 0 | 0 | 0 |
| retrospective | JH | 12 | 0 | 0 | 0 | 0 | 0 |

### Measured D28 R2 distribution and preservation

| Source | Candidates | Frozen score p10 | p50 | p90 | Utility p10 | p50 | p90 | Dominant shifted | Adjacent-owner false joins | Top score quartile with utility below 0.5 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| global | 695 | 5.125 | 8.186 | 10.996 | 0.000 | 0.099 | 0.910 | 303 | 6567 | 105 |
| old | 577 | 6.888 | 8.805 | 11.628 | 0.000 | 0.724 | 0.960 | 107 | 1747 | 20 |

| Source | Feature | Recomputed p10 / p50 / p90 | Changed vectors |
| --- | --- | --- | --- |
| global | ordinal | 0.000 / 0.792 / 1.000 | 0 |
| global | same_level | 0.476 / 0.675 / 0.791 | 0 |
| global | coverage | 0.608 / 0.737 / 0.909 | 0 |
| global | observations | 0.438 / 0.653 / 0.816 | 0 |
| global | spacing | 0.614 / 0.832 / 0.939 | 0 |
| global | absolute | 0.118 / 0.401 / 0.946 | 0 |
| global | unexplained_caudal | 0.000 / 0.000 / 1.000 | 0 |
| global | internal_missing | 0.000 / 0.000 / 0.500 | 0 |
| global | absolute_start_alternatives | 0.000 / 0.500 / 0.750 | 0 |
| old | ordinal | 1.000 / 1.000 / 1.000 | 0 |
| old | same_level | 0.468 / 0.712 / 0.848 | 0 |
| old | coverage | 0.624 / 0.904 / 0.969 | 0 |
| old | observations | 0.379 / 0.505 / 0.635 | 0 |
| old | spacing | 0.875 / 0.943 / 0.970 | 0 |
| old | absolute | 0.323 / 0.794 / 0.985 | 0 |
| old | unexplained_caudal | 0.000 / 0.000 / 0.273 | 0 |
| old | internal_missing | 0.000 / 0.000 / 0.000 | 0 |
| old | absolute_start_alternatives | 0.000 / 0.250 / 0.750 | 265 |

| Arm | Old top | Global top | Empty | Old top below 50% | Global top below 50% |
| --- | --- | --- | --- | --- | --- |
| E1 | 11 | 16 | 1 | 1 | 8 |
| E2 | 12 | 15 | 1 | 1 | 7 |
| E3 | 24 | 3 | 1 | 4 | 2 |
| E4 | 24 | 3 | 1 | 3 | 2 |

| Training input | Generator pair | Ordinary | Hard | Start-shift | Adjacent mixing | Frozen misorder |
| --- | --- | --- | --- | --- | --- | --- |
| measured | global/global | 3730 | 3601 | 3120 | 2604 | 3576 |
| measured | global/old | 3717 | 3655 | 4024 | 3969 | 3420 |
| measured | old/old | 3593 | 3427 | 1800 | 2541 | 2404 |
| synthetic | controlled/controlled | 15174 | 15157 | 16231 | 10887 | 15473 |
| synthetic | controlled/global | 15179 | 15137 | 15518 | 11272 | 16444 |
| synthetic | controlled/old | 14695 | 14359 | 14475 | 14031 | 15337 |
| synthetic | global/global | 14780 | 14232 | 12427 | 9922 | 14978 |
| synthetic | global/old | 14629 | 13985 | 15552 | 13045 | 13740 |
| synthetic | old/old | 2376 | 3504 | 1795 | 1664 | 1091 |

| Head | Override | Correct | Assigned | Damage | Damage rate | Below 20% | Blank |
| --- | --- | --- | --- | --- | --- | --- | --- |
| E3 | {'retain': True} | 28,358/34,023 (83.3%) | 28,358/31,083 (91.2%) | 0 | 0.00% | 4 | 1 |
| E3 | {'margin': 0, 'override': 0} | 26,089/34,023 (76.7%) | 26,089/30,251 (86.2%) | 2677 | 9.44% | 4 | 1 |
| E3 | {'margin': 0, 'override': 1} | 26,089/34,023 (76.7%) | 26,089/30,251 (86.2%) | 2677 | 9.44% | 4 | 1 |
| E3 | {'margin': 0, 'override': 3} | 26,523/34,023 (78.0%) | 26,523/30,685 (86.4%) | 2243 | 7.91% | 4 | 1 |
| E3 | {'margin': 0, 'override': 6} | 26,524/34,023 (78.0%) | 26,524/30,703 (86.4%) | 2242 | 7.91% | 4 | 1 |
| E3 | {'margin': 0.25, 'override': 0} | 26,089/34,023 (76.7%) | 26,089/30,251 (86.2%) | 2677 | 9.44% | 4 | 1 |
| E3 | {'margin': 0.25, 'override': 1} | 26,089/34,023 (76.7%) | 26,089/30,251 (86.2%) | 2677 | 9.44% | 4 | 1 |
| E3 | {'margin': 0.25, 'override': 3} | 26,523/34,023 (78.0%) | 26,523/30,685 (86.4%) | 2243 | 7.91% | 4 | 1 |
| E3 | {'margin': 0.25, 'override': 6} | 26,524/34,023 (78.0%) | 26,524/30,703 (86.4%) | 2242 | 7.91% | 4 | 1 |
| E3 | {'margin': 0.75, 'override': 0} | 25,424/34,023 (74.7%) | 25,424/29,096 (87.4%) | 3336 | 11.76% | 5 | 1 |
| E3 | {'margin': 0.75, 'override': 1} | 25,424/34,023 (74.7%) | 25,424/29,096 (87.4%) | 3336 | 11.76% | 5 | 1 |
| E3 | {'margin': 0.75, 'override': 3} | 25,858/34,023 (76.0%) | 25,858/29,530 (87.6%) | 2902 | 10.23% | 5 | 1 |
| E3 | {'margin': 0.75, 'override': 6} | 25,859/34,023 (76.0%) | 25,859/29,548 (87.5%) | 2901 | 10.23% | 5 | 1 |
| E3 | {'margin': 1.5, 'override': 0} | 24,262/34,023 (71.3%) | 24,262/27,929 (86.9%) | 4498 | 15.86% | 6 | 1 |
| E3 | {'margin': 1.5, 'override': 1} | 24,262/34,023 (71.3%) | 24,262/27,929 (86.9%) | 4498 | 15.86% | 6 | 1 |
| E3 | {'margin': 1.5, 'override': 3} | 25,858/34,023 (76.0%) | 25,858/29,529 (87.6%) | 2902 | 10.23% | 5 | 1 |
| E3 | {'margin': 1.5, 'override': 6} | 25,859/34,023 (76.0%) | 25,859/29,547 (87.5%) | 2901 | 10.23% | 5 | 1 |
| E4 | {'retain': True} | 28,358/34,023 (83.3%) | 28,358/31,083 (91.2%) | 0 | 0.00% | 4 | 1 |
| E4 | {'margin': 0, 'override': 0} | 26,284/34,023 (77.3%) | 26,284/30,053 (87.5%) | 3367 | 11.87% | 3 | 1 |
| E4 | {'margin': 0, 'override': 1} | 26,284/34,023 (77.3%) | 26,284/30,053 (87.5%) | 3367 | 11.87% | 3 | 1 |
| E4 | {'margin': 0, 'override': 3} | 26,284/34,023 (77.3%) | 26,284/30,053 (87.5%) | 3367 | 11.87% | 3 | 1 |
| E4 | {'margin': 0, 'override': 6} | 28,120/34,023 (82.6%) | 28,120/30,602 (91.9%) | 1530 | 5.40% | 2 | 1 |
| E4 | {'margin': 0.25, 'override': 0} | 25,400/34,023 (74.7%) | 25,400/29,169 (87.1%) | 3367 | 11.87% | 4 | 2 |
| E4 | {'margin': 0.25, 'override': 1} | 25,400/34,023 (74.7%) | 25,400/29,169 (87.1%) | 3367 | 11.87% | 4 | 2 |
| E4 | {'margin': 0.25, 'override': 3} | 25,400/34,023 (74.7%) | 25,400/29,169 (87.1%) | 3367 | 11.87% | 4 | 2 |
| E4 | {'margin': 0.25, 'override': 6} | 27,236/34,023 (80.1%) | 27,236/29,718 (91.6%) | 1530 | 5.40% | 3 | 2 |
| E4 | {'margin': 0.75, 'override': 0} | 23,768/34,023 (69.9%) | 23,768/27,532 (86.3%) | 4999 | 17.63% | 5 | 2 |
| E4 | {'margin': 0.75, 'override': 1} | 23,768/34,023 (69.9%) | 23,768/27,532 (86.3%) | 4999 | 17.63% | 5 | 2 |
| E4 | {'margin': 0.75, 'override': 3} | 23,768/34,023 (69.9%) | 23,768/27,532 (86.3%) | 4999 | 17.63% | 5 | 2 |
| E4 | {'margin': 0.75, 'override': 6} | 25,604/34,023 (75.3%) | 25,604/28,081 (91.2%) | 3162 | 11.15% | 4 | 2 |
| E4 | {'margin': 1.5, 'override': 0} | 23,768/34,023 (69.9%) | 23,768/27,246 (87.2%) | 4999 | 17.63% | 5 | 2 |
| E4 | {'margin': 1.5, 'override': 1} | 23,768/34,023 (69.9%) | 23,768/27,246 (87.2%) | 4999 | 17.63% | 5 | 2 |
| E4 | {'margin': 1.5, 'override': 3} | 23,768/34,023 (69.9%) | 23,768/27,246 (87.2%) | 4999 | 17.63% | 5 | 2 |
| E4 | {'margin': 1.5, 'override': 6} | 25,604/34,023 (75.3%) | 25,604/28,080 (91.2%) | 3162 | 11.15% | 4 | 2 |

### Measured D28 JH distribution and preservation

| Source | Candidates | Frozen score p10 | p50 | p90 | Utility p10 | p50 | p90 | Dominant shifted | Adjacent-owner false joins | Top score quartile with utility below 0.5 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| global | 604 | 3.180 | 7.805 | 10.030 | 0.000 | 0.113 | 0.978 | 286 | 4410 | 60 |
| old | 583 | 3.488 | 8.594 | 10.214 | 0.000 | 0.672 | 0.976 | 108 | 1702 | 13 |

| Source | Feature | Recomputed p10 / p50 / p90 | Changed vectors |
| --- | --- | --- | --- |
| global | ordinal | 0.150 / 0.917 / 1.000 | 0 |
| global | same_level | 0.546 / 0.717 / 0.830 | 0 |
| global | coverage | 0.628 / 0.790 / 0.920 | 0 |
| global | observations | 0.489 / 0.722 / 0.858 | 0 |
| global | spacing | 0.637 / 0.853 / 0.941 | 0 |
| global | absolute | 0.132 / 0.446 / 0.978 | 0 |
| global | unexplained_caudal | 0.000 / 0.000 / 0.971 | 0 |
| global | internal_missing | 0.000 / 0.000 / 0.500 | 0 |
| global | absolute_start_alternatives | 0.000 / 0.500 / 0.750 | 0 |
| old | ordinal | 1.000 / 1.000 / 1.000 | 0 |
| old | same_level | 0.499 / 0.705 / 0.846 | 0 |
| old | coverage | 0.521 / 0.871 / 0.957 | 0 |
| old | observations | 0.314 / 0.552 / 0.665 | 0 |
| old | spacing | 0.891 / 0.943 / 0.971 | 0 |
| old | absolute | 0.401 / 0.836 / 0.994 | 0 |
| old | unexplained_caudal | 0.000 / 0.000 / 0.952 | 0 |
| old | internal_missing | 0.000 / 0.000 / 0.250 | 0 |
| old | absolute_start_alternatives | 0.000 / 0.500 / 0.750 | 182 |

| Arm | Old top | Global top | Empty | Old top below 50% | Global top below 50% |
| --- | --- | --- | --- | --- | --- |
| E1 | 8 | 20 | 0 | 2 | 10 |
| E2 | 10 | 18 | 0 | 2 | 10 |
| E3 | 20 | 8 | 0 | 3 | 3 |
| E4 | 19 | 9 | 0 | 3 | 6 |

| Training input | Generator pair | Ordinary | Hard | Start-shift | Adjacent mixing | Frozen misorder |
| --- | --- | --- | --- | --- | --- | --- |
| measured | global/global | 3642 | 3219 | 3094 | 2642 | 3276 |
| measured | global/old | 3870 | 3797 | 4447 | 4161 | 3577 |
| measured | old/old | 3736 | 3428 | 1971 | 2789 | 2134 |
| synthetic | controlled/controlled | 16077 | 16076 | 17448 | 11579 | 16427 |
| synthetic | controlled/global | 16032 | 15840 | 16935 | 12521 | 16573 |
| synthetic | controlled/old | 15198 | 15032 | 15061 | 15126 | 15311 |
| synthetic | global/global | 14384 | 12497 | 12606 | 10482 | 12167 |
| synthetic | global/old | 14858 | 13919 | 16243 | 14116 | 13589 |
| synthetic | old/old | 2626 | 4036 | 2205 | 2131 | 1077 |

| Head | Override | Correct | Assigned | Damage | Damage rate | Below 20% | Blank |
| --- | --- | --- | --- | --- | --- | --- | --- |
| E3 | {'retain': True} | 26,935/34,023 (79.2%) | 26,935/31,484 (85.6%) | 0 | 0.00% | 3 | 0 |
| E3 | {'margin': 0, 'override': 0} | 26,068/34,023 (76.6%) | 26,068/31,398 (83.0%) | 1829 | 6.79% | 6 | 0 |
| E3 | {'margin': 0, 'override': 1} | 26,068/34,023 (76.6%) | 26,068/31,398 (83.0%) | 1829 | 6.79% | 6 | 0 |
| E3 | {'margin': 0, 'override': 3} | 25,594/34,023 (75.2%) | 25,594/31,569 (81.1%) | 1639 | 6.09% | 6 | 0 |
| E3 | {'margin': 0, 'override': 6} | 26,067/34,023 (76.6%) | 26,067/31,378 (83.1%) | 972 | 3.61% | 5 | 0 |
| E3 | {'margin': 0.25, 'override': 0} | 26,068/34,023 (76.6%) | 26,068/31,398 (83.0%) | 1829 | 6.79% | 6 | 0 |
| E3 | {'margin': 0.25, 'override': 1} | 26,068/34,023 (76.6%) | 26,068/31,398 (83.0%) | 1829 | 6.79% | 6 | 0 |
| E3 | {'margin': 0.25, 'override': 3} | 25,594/34,023 (75.2%) | 25,594/31,569 (81.1%) | 1639 | 6.09% | 6 | 0 |
| E3 | {'margin': 0.25, 'override': 6} | 26,067/34,023 (76.6%) | 26,067/31,378 (83.1%) | 972 | 3.61% | 5 | 0 |
| E3 | {'margin': 0.75, 'override': 0} | 26,068/34,023 (76.6%) | 26,068/31,398 (83.0%) | 1829 | 6.79% | 6 | 0 |
| E3 | {'margin': 0.75, 'override': 1} | 26,068/34,023 (76.6%) | 26,068/31,398 (83.0%) | 1829 | 6.79% | 6 | 0 |
| E3 | {'margin': 0.75, 'override': 3} | 25,594/34,023 (75.2%) | 25,594/31,569 (81.1%) | 1639 | 6.09% | 6 | 0 |
| E3 | {'margin': 0.75, 'override': 6} | 26,067/34,023 (76.6%) | 26,067/31,378 (83.1%) | 972 | 3.61% | 5 | 0 |
| E3 | {'margin': 1.5, 'override': 0} | 25,828/34,023 (75.9%) | 25,828/31,157 (82.9%) | 2069 | 7.68% | 6 | 0 |
| E3 | {'margin': 1.5, 'override': 1} | 25,828/34,023 (75.9%) | 25,828/31,157 (82.9%) | 2069 | 7.68% | 6 | 0 |
| E3 | {'margin': 1.5, 'override': 3} | 25,354/34,023 (74.5%) | 25,354/31,328 (80.9%) | 1879 | 6.98% | 6 | 0 |
| E3 | {'margin': 1.5, 'override': 6} | 26,067/34,023 (76.6%) | 26,067/31,378 (83.1%) | 972 | 3.61% | 5 | 0 |
| E4 | {'retain': True} | 26,935/34,023 (79.2%) | 26,935/31,484 (85.6%) | 0 | 0.00% | 3 | 0 |
| E4 | {'margin': 0, 'override': 0} | 23,880/34,023 (70.2%) | 23,880/31,262 (76.4%) | 4046 | 15.02% | 7 | 0 |
| E4 | {'margin': 0, 'override': 1} | 24,121/34,023 (70.9%) | 24,121/31,260 (77.2%) | 3141 | 11.66% | 7 | 0 |
| E4 | {'margin': 0, 'override': 3} | 24,757/34,023 (72.8%) | 24,757/31,259 (79.2%) | 2492 | 9.25% | 6 | 0 |
| E4 | {'margin': 0, 'override': 6} | 25,744/34,023 (75.7%) | 25,744/31,140 (82.7%) | 1388 | 5.15% | 5 | 0 |
| E4 | {'margin': 0.25, 'override': 0} | 23,216/34,023 (68.2%) | 23,216/30,576 (75.9%) | 4046 | 15.02% | 7 | 0 |
| E4 | {'margin': 0.25, 'override': 1} | 24,121/34,023 (70.9%) | 24,121/31,260 (77.2%) | 3141 | 11.66% | 7 | 0 |
| E4 | {'margin': 0.25, 'override': 3} | 24,757/34,023 (72.8%) | 24,757/31,259 (79.2%) | 2492 | 9.25% | 6 | 0 |
| E4 | {'margin': 0.25, 'override': 6} | 25,744/34,023 (75.7%) | 25,744/31,140 (82.7%) | 1388 | 5.15% | 5 | 0 |
| E4 | {'margin': 0.75, 'override': 0} | 23,216/34,023 (68.2%) | 23,216/29,614 (78.4%) | 4046 | 15.02% | 7 | 0 |
| E4 | {'margin': 0.75, 'override': 1} | 24,121/34,023 (70.9%) | 24,121/31,189 (77.3%) | 3141 | 11.66% | 7 | 0 |
| E4 | {'margin': 0.75, 'override': 3} | 24,757/34,023 (72.8%) | 24,757/31,188 (79.4%) | 2492 | 9.25% | 6 | 0 |
| E4 | {'margin': 0.75, 'override': 6} | 25,744/34,023 (75.7%) | 25,744/31,069 (82.9%) | 1388 | 5.15% | 5 | 0 |
| E4 | {'margin': 1.5, 'override': 0} | 23,188/34,023 (68.2%) | 23,188/28,597 (81.1%) | 4065 | 15.09% | 7 | 0 |
| E4 | {'margin': 1.5, 'override': 1} | 24,112/34,023 (70.9%) | 24,112/30,191 (79.9%) | 3141 | 11.66% | 7 | 0 |
| E4 | {'margin': 1.5, 'override': 3} | 24,748/34,023 (72.7%) | 24,748/30,190 (82.0%) | 2492 | 9.25% | 6 | 0 |
| E4 | {'margin': 1.5, 'override': 6} | 25,736/34,023 (75.6%) | 25,736/31,059 (82.9%) | 1388 | 5.15% | 5 | 0 |

### R2 coefficients and independent margin scales

Coefficient order is ordinal, same_level, coverage, observations, spacing, absolute, unexplained_caudal, internal_missing, absolute_start_alternatives.

| Fold | Ranker | Penalty | Synthetic weight | Margin unit | Coefficients |
| --- | --- | --- | --- | --- | --- |
| 0 | frozen | 0.05 | 0.5 | 0.11265 | +0.5068, +2.0799, +1.2346, +3.1681, +1.6470, +2.6863, -0.6836, -1.1416, -0.1686 |
| 0 | E3 | 0.5 | 0.0 | 0.0053674 | +0.1050, +0.3768, +0.6852, -0.2294, +0.6579, +0.2343, -0.2560, +0.0467, -0.2738 |
| 0 | E4 | 0.5 | 0.25 | 0.0047003 | +0.0774, +0.2539, +0.7904, -0.2200, +0.4519, +0.2674, -0.2113, +0.0945, -0.1565 |
| 1 | frozen | 0.05 | 0.25 | 0.2375 | +0.1151, +2.0977, +1.8223, +3.7084, +2.9168, +3.5251, +0.6353, +0.4951, +1.7165 |
| 1 | E3 | 0.5 | 0.0 | 0.006618 | +0.0397, +0.0744, +0.6111, -0.5303, +0.8244, +0.4483, -0.1930, +0.1973, -0.0453 |
| 1 | E4 | 0.5 | 0.25 | 0.0055034 | +0.0321, -0.0460, +0.7231, -0.4970, +0.4073, +0.4276, -0.2052, +0.1424, -0.0080 |
| 2 | frozen | 0.05 | 0.25 | 0.21425 | +1.1286, +1.6862, +1.7397, +3.5400, +0.4311, +2.1606, -0.4720, +0.9138, -0.5566 |
| 2 | E3 | 0.5 | 0.0 | 0.0046298 | +0.0593, +0.1737, +0.8813, -0.1985, +0.6378, +0.4285, -0.2352, +0.0187, -0.3850 |
| 2 | E4 | 0.5 | 0.25 | 0.0032427 | +0.0747, +0.0416, +0.9234, -0.1812, +0.3810, +0.4062, -0.2069, -0.0008, -0.1734 |
| 3 | frozen | 0.05 | 0.25 | 0.20411 | +0.0677, +1.4865, +2.4888, +4.2026, +3.1875, +1.3893, +0.6751, +0.7945, -1.9813 |
| 3 | E3 | 0.5 | 0.0 | 0.003138 | +0.1240, +0.4400, +0.8839, -0.1633, +0.3140, +0.2152, -0.0579, -0.5054, -0.4428 |
| 3 | E4 | 0.5 | 0.25 | 0.004248 | +0.0979, +0.3069, +0.9255, -0.1421, +0.1653, +0.2143, -0.1137, -0.4413, -0.2909 |

### JH coefficients and independent margin scales

Coefficient order is ordinal, same_level, coverage, observations, spacing, absolute, unexplained_caudal, internal_missing, absolute_start_alternatives.

| Fold | Ranker | Penalty | Synthetic weight | Margin unit | Coefficients |
| --- | --- | --- | --- | --- | --- |
| 0 | frozen | 0.5 | 0.25 | 0.022662 | +0.1779, +0.7986, +0.7849, +1.2838, +0.7951, +0.8472, -0.0882, -0.6710, +0.7268 |
| 0 | E3 | 0.5 | 0.0 | 0.0090066 | +0.3453, +0.6663, +0.8628, +0.2893, +0.8599, +0.2584, -0.0169, -0.0838, +1.1810 |
| 0 | E4 | 0.5 | 0.25 | 0.007655 | +0.1925, +0.4746, +0.8641, +0.1509, +0.3710, +0.2602, -0.0444, +0.0540, +1.0373 |
| 1 | frozen | 0.05 | 0.25 | 0.085338 | +0.5633, +1.5349, +2.2279, +2.8512, +2.5234, +2.4471, -0.4091, -0.9574, +0.3331 |
| 1 | E3 | 0.5 | 0.0 | 0.0062652 | +0.0395, +0.4072, +0.9235, -0.0542, +0.4065, +0.2916, -0.2114, +0.0372, +0.7036 |
| 1 | E4 | 0.5 | 0.25 | 0.0050665 | +0.0186, +0.2784, +0.9237, -0.1114, +0.2235, +0.2740, -0.1732, +0.0564, +0.7194 |
| 2 | frozen | 0.05 | 0.25 | 0.13333 | -0.7213, +1.2281, +1.6411, +3.7986, +3.4029, +2.5032, +0.1890, -0.2461, +0.1687 |
| 2 | E3 | 0.5 | 0.0 | 0.017188 | +0.2386, +0.5719, +0.8405, +0.5122, +0.5653, +0.4745, -0.0218, -0.0267, +0.2706 |
| 2 | E4 | 0.5 | 0.25 | 0.013774 | +0.2022, +0.5011, +0.9511, +0.3879, +0.3872, +0.4404, -0.0173, -0.0222, +0.4348 |
| 3 | frozen | 0.05 | 0.25 | 0.08584 | +0.2037, +0.5149, +2.6578, +3.7996, +2.5728, +1.5798, +0.6738, -0.5039, +1.0045 |
| 3 | E3 | 0.5 | 0.0 | 0.0053784 | +0.2944, +0.3791, +0.7525, -0.0728, +0.6552, +0.3838, -0.1488, +0.0453, +0.7662 |
| 3 | E4 | 0.5 | 0.5 | 0.0019443 | +0.1664, +0.0773, +0.8032, -0.1508, +0.1861, +0.3294, -0.1638, -0.0058, +0.8444 |

### Exact preservation of the R2 caudal segment

| Case | Method | L4 correct preserved | L5 correct preserved | L4 correct | L5 correct |
| --- | --- | --- | --- | --- | --- |
| s1372 | E0 | 2/2 | 84/84 | 2 | 84 |
| s1372 | E1 | 2/2 | 84/84 | 2 | 97 |
| s1372 | E2 | 2/2 | 84/84 | 2 | 97 |
| s1372 | E3 | 2/2 | 84/84 | 2 | 84 |
| s1372 | E4 | 2/2 | 81/84 | 60 | 94 |
| s1372 | E5 | 2/2 | 84/84 | 2 | 84 |
| s1233 | E0 | 292/292 | 276/276 | 292 | 276 |
| s1233 | E1 | 0/292 | 276/276 | 1 | 287 |
| s1233 | E2 | 0/292 | 276/276 | 1 | 287 |
| s1233 | E3 | 292/292 | 276/276 | 292 | 276 |
| s1233 | E4 | 292/292 | 276/276 | 292 | 276 |
| s1233 | E5 | 292/292 | 276/276 | 292 | 276 |

### Diagnostic ranking on R2

| Anatomy | Arm | Raw proposed | Emitted | Qualified | Expanded raw Oracle | Perfect Oracle | Best available rank | Clean L3 ranks with at least three clusters | Raw regret | Damage |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| s1029 | E0 | 0 | 0 | 561 | 538 | 538 | 2 | 2 | 538 | 0 |
| s1029 | E1 | 60 | 60 | 561 | 538 | 538 | 14 | 14 | 478 | 0 |
| s1029 | E2 | 60 | 60 | 561 | 538 | 538 | 9 | 9 | 478 | 0 |
| s1029 | E3 | 135 | 135 | 561 | 538 | 538 | 10 | 10 | 403 | 0 |
| s1029 | E4 | 135 | 135 | 561 | 538 | 538 | 21 | 21 | 403 | 0 |
| s1029 | E5 | 135 | 0 | 561 | 538 | 538 | 10 | 10 | 403 | 0 |
| s1123 | E0 | 0 | 0 | 1125 | 0 | 1099 | 1 | — | 0 | 0 |
| s1123 | E1 | 0 | 0 | 1125 | 0 | 1099 | 1 | — | 0 | 0 |
| s1123 | E2 | 0 | 0 | 1125 | 0 | 1099 | 1 | — | 0 | 0 |
| s1123 | E3 | 0 | 0 | 1125 | 0 | 1099 | 1 | — | 0 | 0 |
| s1123 | E4 | 0 | 0 | 1125 | 0 | 1099 | 1 | — | 0 | 0 |
| s1123 | E5 | 0 | 0 | 1125 | 0 | 1099 | 1 | — | 0 | 0 |
| s1373 | E0 | 0 | 0 | 1358 | 0 | 1325 | None | — | 0 | 0 |
| s1373 | E1 | 0 | 0 | 1358 | 0 | 1325 | None | — | 0 | 0 |
| s1373 | E2 | 0 | 0 | 1358 | 0 | 1325 | None | — | 0 | 0 |
| s1373 | E3 | 0 | 0 | 1358 | 0 | 1325 | None | — | 0 | 0 |
| s1373 | E4 | 0 | 0 | 1358 | 0 | 1325 | None | — | 0 | 0 |
| s1373 | E5 | 0 | 0 | 1358 | 0 | 1325 | None | — | 0 | 0 |
| s1391 | E0 | 0 | 0 | 885 | 884 | 884 | 4 | 4 | 884 | 0 |
| s1391 | E1 | 761 | 761 | 885 | 884 | 884 | 17 | 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 17 | 123 | 0 |
| s1391 | E2 | 761 | 761 | 885 | 884 | 884 | 17 | 1, 2, 4, 5, 7, 8, 9, 10, 11, 12, 13, 14, 15, 17 | 123 | 0 |
| s1391 | E3 | 0 | 0 | 885 | 884 | 884 | 2 | 2, 7, 9, 13, 15, 26, 29, 30, 31, 33, 34, 37, 38, 39 | 884 | 0 |
| s1391 | E4 | 884 | 884 | 885 | 884 | 884 | 1 | 1, 7, 9, 10, 14, 28, 31, 32, 33, 35, 36, 37, 38, 39 | 0 | 0 |
| s1391 | E5 | 0 | 0 | 885 | 884 | 884 | 2 | 2, 7, 9, 13, 15, 26, 29, 30, 31, 33, 34, 37, 38, 39 | 884 | 0 |
| s0344 | E0 | 1430 | 1430 | 1462 | 1430 | 1447 | 1 | 1, 2, 3, 4, 5, 6, 15, 17, 18, 21 | 0 | 0 |
| s0344 | E1 | 1430 | 1430 | 1462 | 1430 | 1447 | 1 | 1, 2, 3, 4, 5, 6, 15, 17, 18, 33 | 0 | 0 |
| s0344 | E2 | 1430 | 1430 | 1462 | 1430 | 1447 | 1 | 1, 3, 4, 5, 9, 14, 19, 21, 23, 33 | 0 | 0 |
| s0344 | E3 | 811 | 1051 | 1462 | 1430 | 1447 | 15 | 10, 11, 13, 14, 15, 16, 17, 18, 19, 21 | 619 | 383 |
| s0344 | E4 | 820 | 1051 | 1462 | 1430 | 1447 | 13 | 11, 12, 13, 14, 15, 16, 17, 18, 19, 21 | 610 | 383 |
| s0344 | E5 | 811 | 1430 | 1462 | 1430 | 1447 | 15 | 10, 11, 13, 14, 15, 16, 17, 18, 19, 21 | 619 | 0 |
| s0963 | E0 | 920 | 1029 | 1056 | 920 | 1034 | 1 | 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18 | 0 | 0 |
| s0963 | E1 | 920 | 1029 | 1056 | 920 | 1034 | 1 | 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 20, 28 | 0 | 0 |
| s0963 | E2 | 920 | 1029 | 1056 | 920 | 1034 | 1 | 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 19, 23, 27 | 0 | 0 |
| s0963 | E3 | 829 | 1028 | 1056 | 920 | 1034 | 16 | 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 19, 29 | 91 | 1 |
| s0963 | E4 | 829 | 1028 | 1056 | 920 | 1034 | 16 | 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 19, 30 | 91 | 1 |
| s0963 | E5 | 829 | 1029 | 1056 | 920 | 1034 | 16 | 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 19, 29 | 91 | 0 |
| s0965 | E0 | 905 | 905 | 942 | 913 | 918 | 1 | 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15 | 0 | 0 |
| s0965 | E1 | 905 | 905 | 942 | 913 | 918 | 21 | 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 20, 21 | 8 | 0 |
| s0965 | E2 | 905 | 905 | 942 | 913 | 918 | 20 | 1, 2, 3, 4, 5, 6, 8, 9, 10, 11, 14, 15, 16, 18, 20, 22 | 8 | 0 |
| s0965 | E3 | 792 | 905 | 942 | 913 | 918 | 27 | 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 19, 27 | 121 | 0 |
| s0965 | E4 | 792 | 905 | 942 | 913 | 918 | 27 | 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 24, 27 | 121 | 0 |
| s0965 | E5 | 792 | 905 | 942 | 913 | 918 | 27 | 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 19, 27 | 121 | 0 |
| s1233 | E0 | 878 | 878 | 1443 | 1203 | 1300 | 1 | — | 0 | 0 |
| s1233 | E1 | 283 | 288 | 1443 | 1203 | 1300 | 22 | 22 | 920 | 602 |
| s1233 | E2 | 283 | 288 | 1443 | 1203 | 1300 | 20 | 20 | 920 | 602 |
| s1233 | E3 | 616 | 708 | 1443 | 1203 | 1300 | 19 | 19 | 587 | 172 |
| s1233 | E4 | 616 | 708 | 1443 | 1203 | 1300 | 20 | 20 | 587 | 172 |
| s1233 | E5 | 616 | 878 | 1443 | 1203 | 1300 | 19 | 19 | 587 | 0 |
| s1287 | E0 | 870 | 870 | 904 | 875 | 875 | 2 | 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 19, 20, 21, 22 | 2 | 0 |
| s1287 | E1 | 870 | 870 | 904 | 875 | 875 | 24 | 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 43, 45 | 5 | 0 |
| s1287 | E2 | 870 | 870 | 904 | 875 | 875 | 24 | 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 43, 45 | 5 | 0 |
| s1287 | E3 | 853 | 873 | 904 | 875 | 875 | 24 | 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 14, 15, 16, 17, 18, 19, 20, 21, 22, 24, 25, 27, 28, 29, 30, 31, 32, 33, 35, 37, 38, 39, 40, 41, 42, 44, 45, 47, 48 | 22 | 0 |
| s1287 | E4 | 655 | 873 | 904 | 875 | 875 | 24 | 1, 2, 3, 4, 5, 6, 7, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 24, 25, 27, 29, 30, 31, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 44, 45, 47, 48 | 220 | 0 |
| s1287 | E5 | 853 | 870 | 904 | 875 | 875 | 24 | 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 14, 15, 16, 17, 18, 19, 20, 21, 22, 24, 25, 27, 28, 29, 30, 31, 32, 33, 35, 37, 38, 39, 40, 41, 42, 44, 45, 47, 48 | 22 | 0 |
| s1372 | E0 | 84 | 86 | 1168 | 847 | 1051 | 12 | — | 205 | 0 |
| s1372 | E1 | 204 | 204 | 1168 | 847 | 1051 | 32 | 31, 32 | 643 | 0 |
| s1372 | E2 | 204 | 204 | 1168 | 847 | 1051 | 32 | 31, 32 | 643 | 0 |
| s1372 | E3 | 84 | 86 | 1168 | 847 | 1051 | 30 | 29, 30 | 763 | 0 |
| s1372 | E4 | 271 | 295 | 1168 | 847 | 1051 | 30 | 29, 30 | 576 | 3 |
| s1372 | E5 | 84 | 86 | 1168 | 847 | 1051 | 30 | 29, 30 | 763 | 0 |
| s1383 | E0 | 1635 | 1636 | 1715 | 1639 | 1643 | 1 | 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24 | 0 | 0 |
| s1383 | E1 | 1635 | 1636 | 1715 | 1639 | 1643 | 33 | 1, 2, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 32, 33, 35 | 4 | 0 |
| s1383 | E2 | 174 | 175 | 1715 | 1639 | 1643 | 18 | 7, 8, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35 | 1465 | 1465 |
| s1383 | E3 | 1558 | 1635 | 1715 | 1639 | 1643 | 33 | 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 21, 22, 23, 25, 26, 33, 34 | 81 | 1 |
| s1383 | E4 | 1631 | 1635 | 1715 | 1639 | 1643 | 34 | 1, 2, 3, 4, 5, 6, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 23, 24, 25, 26, 33, 34 | 8 | 1 |
| s1383 | E5 | 1558 | 1636 | 1715 | 1639 | 1643 | 33 | 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 21, 22, 23, 25, 26, 33, 34 | 81 | 0 |
| s1387 | E0 | 1359 | 1359 | 1412 | 1367 | 1380 | 1 | 1, 2, 4, 6, 10, 11, 13, 18, 20 | 0 | 0 |
| s1387 | E1 | 1359 | 1359 | 1412 | 1367 | 1380 | 4 | 1, 2, 3, 4, 5, 6, 8, 10, 14, 15, 17, 22, 24 | 8 | 0 |
| s1387 | E2 | 1359 | 1359 | 1412 | 1367 | 1380 | 4 | 1, 2, 3, 4, 5, 6, 8, 10, 14, 15, 17, 22, 24 | 8 | 0 |
| s1387 | E3 | 1359 | 1359 | 1412 | 1367 | 1380 | 22 | 1, 2, 3, 4, 5, 6, 11, 12, 13, 16, 21, 22, 23 | 8 | 0 |
| s1387 | E4 | 1365 | 1365 | 1412 | 1367 | 1380 | 22 | 1, 2, 3, 4, 5, 6, 9, 12, 14, 20, 21, 22, 24 | 2 | 0 |
| s1387 | E5 | 1359 | 1359 | 1412 | 1367 | 1380 | 22 | 1, 2, 3, 4, 5, 6, 11, 12, 13, 16, 21, 22, 23 | 8 | 0 |
| s1404 | E0 | 980 | 980 | 990 | 982 | 985 | 1 | 1, 2, 13, 15, 16, 21, 24, 25 | 0 | 0 |
| s1404 | E1 | 980 | 980 | 990 | 982 | 985 | 3 | 1, 2, 3, 4, 5, 13, 14, 22, 24, 25, 26, 31, 34, 35 | 2 | 0 |
| s1404 | E2 | 980 | 980 | 990 | 982 | 985 | 3 | 1, 2, 3, 4, 6, 8, 14, 17, 23, 25, 26, 31, 34, 35 | 2 | 0 |
| s1404 | E3 | 887 | 889 | 990 | 982 | 985 | 27 | 3, 9, 16, 17, 18, 19, 23, 24, 25, 27, 28, 30, 32, 33 | 95 | 93 |
| s1404 | E4 | 887 | 889 | 990 | 982 | 985 | 24 | 16, 18, 19, 20, 21, 22, 23, 24, 25, 27, 30, 31, 33, 34 | 95 | 93 |
| s1404 | E5 | 887 | 980 | 990 | 982 | 985 | 27 | 3, 9, 16, 17, 18, 19, 23, 24, 25, 27, 28, 30, 32, 33 | 95 | 0 |
