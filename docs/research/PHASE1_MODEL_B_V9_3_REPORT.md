# Model B V9.3 — Conservative Foreground Filtering

This experiment filters the original R2-61 foreground using the frozen
V9.2 S2 Other probability, then replays the frozen V9.1 D1-M1 decoder.
The output is anonymous TP, SAP and SP instances on measured geometry.

## Result

**G1 at 0.85 passed the development guards and outperformed full S2
replacement on calibration and both held cohorts. Historical-validation
recovery fell from 35/44 to 32/44 against G0, so G0 remains the reference
pipeline.**

| Cohort | G0 strict | G1 strict | S2 strict | Qualified Other removed by G1 |
|---|---:|---:|---:|---:|
| Fitting | 133/145 | 137/145 | 138/145 | 1,236/4,711 (26.2%) |
| Calibration | 15/16 | 15/16 | 14/16 | 186/554 (33.6%) |
| Historical validation | 35/44 | 32/44 | 29/44 | 547/2,145 (25.5%) |
| Retrospective | 38/43 | 38/43 | 36/43 | 262/1,048 (25.0%) |

The frozen G1 map is the candidate tested in this study. No binary model
was trained because G1 met the preregistered development criteria.
Phase 1 remains open. Phase 2 was outside scope.
Clinical validation is `NOT_ESTABLISHED`.

## 1. Foreground veto — can S2 reject Other while preserving R2 target classes?

`workflows/multi_anatomy/stage1_landmark_v93_run.py` replays the archived
baseline, applies the bounded G1 grid and seals the development evidence.

**Criterion.** Apply the user-defined preservation guards separately on
fitting and calibration. Require at least 20% relative reduction in
qualified Other routed into clustering, at most 5 percentage points of
correct routing recall loss in each target class, no drop in aggregate
strict or 75%-coverage recovery, no increase in SP fragmentation or
per-class substantial merges or pure duplicates, and at most 3
percentage points of SAP largest-cluster coverage loss. A routing recall
loss of 3 percentage points or less is preferred.

### 1.0 Quantities

| Quantity | Definition |
|---|---|
| Correct routing recall | Correct same-class and decoder-eligible qualified target points divided by all qualified points of that class on the expanded semantic mask |
| Other reduction | Qualified Other originally eligible minus qualified Other still eligible, divided by qualified Other originally eligible |
| Strict recovery | One-to-one V8 instance matching at 85% qualified purity and 50% reference coverage |
| 75%-coverage recovery | Same matching at 75% reference coverage |
| Largest-cluster coverage | Sum of the largest same-class cluster overlap per eligible reference instance divided by total qualified reference support |
| Unsupported prediction | Cluster lacking enough qualified reference evidence for assessment |
| Routing support lost | An originally supported instance falls below six correctly routed qualified vertices or below half of its qualified vertices |

### 1.1 Method

- G0 replays R2-61 plus D1-M1 at the archived R2 eligibility threshold of
  0.60 and bandwidth factor 1.0. The replay checks exact membership and
  candidate and accepted center arrays against the V9.1 archive.
- G1 vetoes a previously eligible point when S2 assigns Other probability
  at least the candidate threshold. Retained points keep their original R2
  class, density weight and M1 embedding. The decoder, encoder,
  reconstructions and masks remain frozen. No additional point becomes
  eligible.
- A veto is displayed as Other if qualified veto precision reaches 90%
  with at least 20 qualified vetoes in each development cohort. Otherwise
  the veto is displayed as UNKNOWN. R2 target predictions already below
  the 0.60 eligibility threshold are displayed as UNKNOWN while their raw
  predictions remain inspectable. That display rule leaves routing
  unchanged.
- Among passing thresholds, prefer the three-point routing guard, then the
  higher minimum Other reduction across the two cohorts, then the lower
  worst routing loss. G0 is the fallback. G2 is conditional on every G1
  threshold failing. G2 was prepared and regression-tested on synthetic
  inputs. No research-data G2 optimization was needed.

### 1.2 Setup

| Item | Resolved setting |
|---|---|
| Base revision | `7e1569eca09da840edc60c2735eb87ff9fef06d0` |
| Artifact root | `/blue/lampotan/share/vinhnguyen1/cssalt-sonogym/artifacts` |
| Dataset | `stage1-model-b-v8-2-20261206/release` |
| V9 representation and V9.1 decoder | `stage1-model-b-v9-20261206/run`, `stage1-model-b-v9-1-20261206/run` |
| S2 checkpoint and frozen predictions | `stage1-model-b-v9-2-20261206/run/checkpoints/S2-epoch-016.pt`, `run/semantic/S2` within the V9.2 artifact |
| References | V8.2 instance references and sealed V9.2 development and held semantic reference manifests, including source-supported provisional Other |
| Fitting | s0010, s0878, s0461, s1361, s0058, s1391, s0014, s0015 |
| Calibration | s1365 |
| Candidate thresholds | No filter, 0.50, 0.65, 0.75, 0.85, 0.95 |
| Runtime | HiPerGator CPU, anest-dept, two CPUs and zero GPUs per job. Python 3.10, NumPy 1.26.4, SciPy 1.15.2, Matplotlib 3.10.9 |
| Dataset SHA-256 | `e96e3315a7abb7c5c39479c15ad6f597b97f4f7d43ecc54de2f9bb2a89038ace` |

The commands use these shell variables throughout the report.

```bash
project=/blue/lampotan/share/vinhnguyen1/cssalt-sonogym
artifacts="$project/artifacts"
runtime="${project}-runtime"
release="$artifacts/stage1-model-b-v8-2-20261206/release"
v9="$artifacts/stage1-model-b-v9-20261206/run"
v91="$artifacts/stage1-model-b-v9-1-20261206/run"
v92="$artifacts/stage1-model-b-v9-2-20261206/run"
out="$artifacts/stage1-model-b-v9-3-20261206/run"
sbatch --qos=anest-dept-b --cpus-per-task=2 hpg/jobs/multi_anatomy_stage1_cpu.sbatch "$runtime" \
  -m workflows.multi_anatomy.stage1_landmark_v93_run g1 "$release" "$v9" "$v91" "$v92" "$out"
```

| G1 at 0.85 | Fitting | Calibration |
|---|---:|---:|
| Measured vertices preserved | 92,690 | 9,710 |
| Originally eligible | 40,692 | 5,067 |
| Newly rejected | 4,609 | 723 |
| Qualified Other removed | 1,236 | 186 |
| Qualified TP/SAP/SP removed, irrespective of original part | 53 | 18 |
| Correctly routed qualified target points removed | 42 | 16 |
| Unqualified reference points removed | 3,296 | 519 |
| Retained with original R2 class and weight | 36,083 | 4,344 |
| Previously supported instances losing routing support | 0/139 | 0/15 |

### 1.3 Results

| G1 threshold | Fitting Other removed | Calibration Other removed | Fitting strict / 75% | Calibration strict / 75% | Failed guards |
|---:|---:|---:|---:|---:|---|
| 0.50 | 2,885/4,711 | 357/554 | 135 / 127 | 14 / 11 | Fitting SP duplicates, 75%, SAP coverage. Calibration TP and SAP routing, strict, 75%, SAP coverage |
| 0.65 | 2,394/4,711 | 303/554 | 136 / 130 | 15 / 12 | Fitting SP fragmentation. Calibration TP and SAP routing, 75%, SAP coverage |
| 0.75 | 1,917/4,711 | 257/554 | 137 / 132 | 15 / 12 | Fitting SP duplicates. Calibration TP and SAP routing, 75%, SAP coverage |
| **0.85** | **1,236/4,711** | **186/554** | **137 / 132** | **15 / 14** | Passes all mandatory guards |
| 0.95 | 9/4,711 | 1/554 | 133 / 129 | 15 / 14 | Other reduction in both cohorts |
| G0 | 0/4,711 | 0/554 | 133 / 129 | 15 / 14 | Control |

**Verdict.** Pass on development at 0.85. Calibration TP routing fell
from 374/421 to 361/421, a 3.09-point loss within the hard 5-point limit.
The selected experiment moved to held scoring with no G2 training.

### 1.4 Reading it

- Qualified veto precision was 1,236/1,313 (94.1%) on fitting and
  186/204 (91.2%) on calibration. Both passed the rule for displaying
  vetoes as predicted Other. These denominators omit unqualified
  references and do not establish precision across all vetoed points.
- G1 labels no additional originally excluded point eligible. UNKNOWN
  adds no new decoder exclusion in the selected configuration.
- Fitting qualified Other removed by subtype was lamina 912/3,228,
  IAP 176/893, vertebral body 147/585 and pedicle 1/5. Calibration removed
  77/311 lamina, 24/109 IAP and 85/134 body. No qualified pedicle was
  originally eligible there.
- The initial G1 job 54485281 stopped because the offline scorer received
  an actor-only scene. Job 54485476 passed the separate reference scene
  to the scorer and completed all development sessions.

### 1.5 Files

| File | Contents |
|---|---|
| `experiments/multi_anatomy/stage1_model_b_v9_3/protocol.json` | Frozen grid, selection cohorts and guards |
| `run/g1_development.json` | Every threshold, failed guard and per-class routing and instance result |
| `run/g1_threshold_tradeoff.png` | Matched routing, rejection and recovery tradeoffs |
| `run/selection.json` | Development seal and selected threshold |

## 2. Frozen replay — does filtered foreground improve anatomical recovery?

`workflows/multi_anatomy/stage1_landmark_v93_run.py` seals actor-only
outputs before opening held reference arrays. S2 reuses the archived
five-class replacement. The evaluator-only Oracle suppresses qualified
Other while leaving all other measurements and decoder settings intact.

**Criterion.** Retain the V8 matching definitions and 90% strict
recovery per class target. Use the frozen development decision for all
held comparisons. Evaluate the G0 tradeoff in strict and 75%-coverage
recovery, purity, fragmentation, merging, duplicate predictions,
accepted centers and unassigned vertices.

### 2.1 Method

- The replay uses the frozen V9 M1 embedding for G0, G1, S2 and Oracle.
  There is no point relabeling among retained G1 targets.
- Historical validation is s0629 and s1371. Retrospective sessions are
  s1336, s1082 and s1082_recovery. The s1082 acquisitions share one anatomy.
  Both held cohorts have historical development exposure.
- The scoring checks the four G0 strict totals and exact archived
  fitting and calibration Oracle structural aggregates. Held Oracle
  replay is evaluator-only. No Oracle prediction NPZ or actor layer is
  written.
- Semantic results use separate historical common and expanded masks.
  Instance denominators stay fixed across all arms.

### 2.2 Setup

| Item | Resolved setting |
|---|---|
| Operating point | Other score at least 0.85 on previously eligible R2 TP/SAP/SP |
| Selection SHA-256 | `e6c78a4546121d0efb0b4e45089b65b73302f5bf943a3072963d557b5efe14c4` |
| Replay job | 54485484, after G1 job 54485476 |
| Instance denominators | Fitting 145, calibration 16, historical validation 44, retrospective 43 |
| Measured session counts | 8 fitting, 1 calibration, 2 historical validation, 3 retrospective |
| Geometry | 159,902 measured vertices. Zero deleted or reordered |

```bash
sbatch hpg/jobs/stage1_landmark_v93_complete.sbatch "$runtime" "$release" "$v9" "$v91" "$v92" "$out"
# The completion job executes these phases after checking the G1 receipt.
bash hpg/jobs/multi_anatomy_stage1_cpu.sbatch "$runtime" \
  -m workflows.multi_anatomy.stage1_landmark_v93_run freeze "$release" "$v9" "$v91" "$v92" "$out"
bash hpg/jobs/multi_anatomy_stage1_cpu.sbatch "$runtime" \
  -m workflows.multi_anatomy.stage1_landmark_v93_run final "$release" "$v9" "$v91" "$v92" "$out"
```

### 2.3 Results

Each cell lists strict recovery and recovery at 75% coverage on the fixed
reference denominator.

| Cohort | Arm | TP | SAP | SP | Total |
|---|---|---:|---:|---:|---:|
| Fitting | G0 | 57, 57 / 60 | 44, 42 / 47 | 32, 30 / 38 | 133, 129 / 145 |
| | G1 | 57, 57 / 60 | 44, 42 / 47 | 36, 33 / 38 | 137, 132 / 145 |
| | S2 | 57, 53 / 60 | 43, 39 / 47 | 38, 33 / 38 | 138, 125 / 145 |
| | Oracle | 57, 57 / 60 | 44, 42 / 47 | 35, 31 / 38 | 136, 130 / 145 |
| Calibration | G0 | 5, 5 / 6 | 5, 5 / 5 | 5, 4 / 5 | 15, 14 / 16 |
| | G1 | 5, 5 / 6 | 5, 5 / 5 | 5, 4 / 5 | 15, 14 / 16 |
| | S2 | 5, 3 / 6 | 5, 3 / 5 | 4, 4 / 5 | 14, 10 / 16 |
| | Oracle | 5, 5 / 6 | 5, 5 / 5 | 5, 4 / 5 | 15, 14 / 16 |
| Historical validation | G0 | 15, 14 / 17 | 13, 11 / 17 | 7, 6 / 10 | 35, 31 / 44 |
| | G1 | 12, 12 / 17 | 13, 11 / 17 | 7, 4 / 10 | 32, 27 / 44 |
| | S2 | 13, 13 / 17 | 11, 7 / 17 | 5, 4 / 10 | 29, 24 / 44 |
| | Oracle | 14, 13 / 17 | 13, 11 / 17 | 7, 4 / 10 | 34, 28 / 44 |
| Retrospective | G0 | 19, 19 / 21 | 12, 11 / 13 | 7, 6 / 9 | 38, 36 / 43 |
| | G1 | 19, 19 / 21 | 12, 11 / 13 | 7, 6 / 9 | 38, 36 / 43 |
| | S2 | 17, 16 / 21 | 13, 10 / 13 | 6, 5 / 9 | 36, 31 / 43 |
| | Oracle | 19, 19 / 21 | 12, 11 / 13 | 7, 6 / 9 | 38, 36 / 43 |

| Cohort | G0 → G1 TP routing | G0 → G1 SAP routing | G0 → G1 SP routing | Other routed G0 / G1 / S2 / Oracle |
|---|---:|---:|---:|---:|
| Fitting | 4,337 → 4,332 / 4,374 | 1,197 → 1,193 / 1,278 | 3,723 → 3,690 / 3,775 | 4,711 / 3,475 / 1,483 / 0 |
| Calibration | 374 → 361 / 421 | 164 → 163 / 182 | 611 → 609 / 658 | 554 / 368 / 165 / 0 |
| Historical validation | 973 → 938 / 1,034 | 337 → 317 / 406 | 1,157 → 1,151 / 1,224 | 2,145 / 1,598 / 792 / 0 |
| Retrospective | 1,267 → 1,246 / 1,304 | 364 → 358 / 395 | 929 → 927 / 968 | 1,048 / 786 / 319 / 0 |

| SP comparison G0 → G1 | Substantial merges | Fragmented | Pure duplicates | Accepted centers | Unsupported | Largest-cluster coverage |
|---|---:|---:|---:|---:|---:|---:|
| Fitting | 5 → 2 | 5 → 5 | 3 → 3 | 149 → 133 | 102 → 86 | 91.2% → 91.9% |
| Calibration | 1 → 1 | 1 → 1 | 1 → 0 | 16 → 15 | 7 → 8 | 80.7% → 82.2% |
| Historical validation | 3 → 2 | 3 → 4 | 0 → 1 | 45 → 43 | 32 → 30 | 79.5% → 74.1% |
| Retrospective | 3 → 2 | 2 → 1 | 0 → 0 | 46 → 41 | 31 → 28 | 85.2% → 88.3% |

**Verdict.** G1 improves fitting replay and preserves calibration
recovery. It beats S2 on held aggregate recovery, yet loses strict and
higher-coverage structures against G0 on historical validation. The
per-class 90% target remains unmet on held data.

### 2.4 Reading it

- SAP strict counts and 75%-coverage counts match G0 in every cohort.
  Historical-validation SAP routing loses 20/406 points (4.93 percentage
  points) and largest-cluster coverage falls from 83.0% to 77.8%. Two
  s1371 SAP references lose sufficient routing support under the
  diagnostic criterion. Right L2 SAP drops from 7/9 to 5/9 correct routed
  points and right L4 SAP from 13/23 to 8/23.
- s1371 accounts for all three historical-validation TP strict losses.
  Left L1 TP retains 62/63 reference points in its largest cluster yet
  fails the matching criteria. Left L3 TP loses largest-cluster coverage
  from 61/96 to 47/96. Left L4 TP drops from 55/65 to 27/65 with
  substantial fragmentation.
- s0014 recovers two additional fitting SP structures while substantial
  SP merges drop from two to zero. The two structures recover at 75%
  coverage. On s0629, four unsupported SP centers disappear while the
  left-to-right and longitudinal context remains reviewable. SP strict
  recovery stays at 5/5 on that session, while one structure loses
  high-coverage recovery.
- On historical validation, G1 rejects 1,815 of the 12,462 originally
  eligible points. Of 636 qualified vetoes, 547 are Other (86.0%). Of the
  remaining vetoes, 1,179 lack qualified references. Development veto
  precision did not transfer unchanged.
- Geometry remains complete. Unassigned measurements increase from
  52,919 to 57,355 on fitting, 4,774 to 5,452 on calibration, 14,462
  to 16,197 on historical validation and 16,878 to 18,461 on
  retrospective sessions.
- Complete exclusion of qualified Other under the Oracle still leaves
  historical-validation recovery at 34/44 and SP high-coverage recovery
  at 4/10. Foreground contamination contributes to errors. Neighboring
  clusters, fragile assignment and fragmented surfaces remain relevant
  after filtering. G1 also removes unqualified points, so its difference
  from the Oracle cannot be fully attributed to confirmed contaminants.
- On the historical-validation expanded semantic mask, Other recall is
  0/3,257 for G0, 547/3,257 for G1 and 2,282/3,257 for S2. G1 produces
  higher held instance recovery than S2 with a smaller contamination
  reduction. It preserves many genuine points that S2 removes or
  relabels, while some real structure support is still lost.
- The study preserves G0 as the reference for future work. The experiment
  does not establish readiness for sacrum-anchored counting.

### 2.5 Files

| File | Contents |
|---|---|
| `run/freeze.json` and `run/predictions/{G0,G1,S2}/` | Actor seal and exact-index measured arrays |
| `run/evaluation.json` | Per-session and pooled instance metrics, semantic confusion matrices, routing, confidence status and evaluator-only Oracle |
| `run/evaluation.sha256` | SHA-256 of the complete evaluation |

## 3. Review — are actor outputs inspectable and measured geometry intact?

`workflows/multi_anatomy/stage1_landmark_v93_review.py` generates both
reviewers, seven measured case comparisons and exact-index cluster maps.

**Criterion.** Verify every original measured XYZ value and vertex index
in NPZ, CSV and PLY. Exercise both final HTML files in Chromium WebGL.
Check that the actor HTML physically omits evaluator reference payloads.
Verify all archive files and the archive itself with SHA-256.

### 3.1 Method

- The viewer exposes original R2, S2 Other score, retained and vetoed
  foreground, UNKNOWN, anonymous instances and original and filtered
  accepted and candidate centers. Rejected vertices remain visible.
- The evaluator adds reference instances and error layers. Paired panels
  show source-supported rejected Other and genuine target losses.
- WebGL uses displayed coordinates quantized to 0.1 mm. Numerical exports
  preserve the original measured coordinates exactly.
- The package verifies the source seals, both viewer hashes, all map
  receipts and per-member SHA-256. It stores the large artifact outside Git.

### 3.2 Setup

| Item | Resolved setting |
|---|---|
| Review job | 54485485 |
| Browser runtime | `stage1-model-b-v7-20261205/browser_runtime` under the artifact root |
| Renderer | Chromium WebGL 1.0 via ANGLE SwiftShader |
| Measured comparisons | s0010, s0014, s0629, s1082_recovery, s1336, s1365 and s1371 |
| Regression job | 54485486 |
| Tradeoff job | 54485875 |

```bash
sbatch hpg/jobs/stage1_landmark_v93_review.sbatch "$runtime" "$release" "$v92" "$out" \
  "$artifacts/stage1-model-b-v7-20261205/browser_runtime"
sbatch --qos=anest-dept-b --cpus-per-task=2 hpg/jobs/multi_anatomy_stage1_cpu.sbatch "$runtime" \
  -m unittest discover -s tests -p 'test_stage1_landmark_v*.py'
```

### 3.3 Results

| Check | Outcome |
|---|---|
| Numeric map alignment | 159,902 / 159,902 exact measured XYZ and indices in each format, 14 sessions |
| Actor Chromium WebGL | 14 scene and cluster selections, 84 conservative layer checks, 1,701 accepted and 2,342 candidate center markers, zero GL errors |
| Evaluator Chromium WebGL | Reference/error layer and interaction checks passed |
| Regression suite | 155 passed |
| Slurm execution | G1 22 s, final 36 s, review 77 s, tests 15 s, plots 16 s. Two CPU cores per job, peak concurrent allocation four CPU cores, zero GPUs |

**Verdict.** Pass. The reviewer and exact-index maps passed the integrity
and native Chromium checks.

### 3.4 Reading it

- The separate evaluator viewer is required for references and error
  overlays. The actor viewer uses measured geometry and anonymous
  predictions only.
- The s0014 panel documents reduced SP merges and preserved geometry.
  The s1371 panel shows the tradeoff with genuine TP and SAP removal.
  The comparison does not establish which individual vetoed point
  caused any given change in a density basin.
- G1 and the final seal were exercised on archived data. G2 was tested
  using synthetic regressions only.

### 3.5 Files

| File | Contents |
|---|---|
| `MODEL_B_V9_3_REVIEW.zip` | Reviewers, measured exports, results, figures, verification and reproduction instructions |
| `MODEL_B_V9_3_REVIEW.zip.sha256` | Archive SHA-256 |
| `run/review/viewer_test.json` | Native browser evidence and final HTML SHA-256 |
| `run/review/review_manifest.json` | Original cloud, prediction and anonymous cluster manifest seals |
| `slurm_accounting.psv` | Scheduler timings, resources and exit codes |
