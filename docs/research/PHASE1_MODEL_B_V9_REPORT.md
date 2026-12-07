# Model B V9 supervised anatomical part instance segmentation

V9 learns anatomical part membership from qualified measured vertices on eight V8.2 fitting clouds. It predicts anonymous TP, SAP and SP clusters in unchanged measured geometry.

## Result

**Direct point-level supervision worked, but the learned representation did not consistently outperform measured XYZ with the same decoder.** M1 matched 135/145 fitting, 13/16 calibration, 34/44 historical validation and 38/43 retrospective structures. C1 achieved 118/145, 13/16, 29/44 and 36/43. XYZ achieved 129/145, 14/16, 34/44 and 39/43. M1 is a working measured-cluster predictor with a failed per-class readiness gate. It provides no independent evidence of anatomical generalization.

## 1. Training targets and fitting check — do the labels supervise the intended task?

`stage1_landmark_v9_data` constructs anonymous measured membership, and `stage1_landmark_v9_train sanity` tests whether a small instance head can represent several structures of the same class in a controlled scene.

**Criterion.** Reproduce 9,427 qualified instance points and 145 instances with at least six qualified vertices. Preserve qualified sparse identities in training. Require at least 85% agreement with nearest reference embedding centers in each class in the controlled fitting check, and a median same-class center distance of at least 0.5 embedding units.

### 1.1 Method

The identity tuple consists of verified vertebral owner, anatomical part and verified side where applicable. This tuple is converted into a local integer before training. All measured vertices with the same qualified tuple share an instance label, including disconnected support. A valid but sparsely labelled structure participates in the fitting loss. Sacrum contributes to the semantic-validity record. It carries no lumbar instance target. The R2-61 vocabulary lacks Other, so this category does not contribute semantic targets. Unqualified points remain present for the frozen geometric encoder and are masked from supervised losses. Anatomical identity names and verified side never enter the model inputs.

### 1.2 Setup

| Setting | Value |
|---|---|
| Parent commit | `f2f0c14e878e75aaba761472c87688fe47a783be` |
| Release | `artifacts/stage1-model-b-v8-2-20261206/release` |
| Fitting | s0010, s0878, s0461, s1361, s0058, s1391, s0014, s0015 |
| Calibration | s1365 |
| Historical validation | s0629, s1371 |
| Retrospective | s1336, s1082, s1082_recovery |
| Main fitting input | One full measured cloud per update |
| Comparison mask | V8.1 reference for the same fitting clouds, including the prior V8.1 additions |
| Controlled fitting check | 180 deterministic updates on s0010 |
| Seed | 61 |

Run `python -m workflows.multi_anatomy.stage1_landmark_v9_data RELEASE OUT/audit` and `python -m workflows.multi_anatomy.stage1_landmark_v9_train sanity RELEASE OUT` after feature replay. The working directory, runtime, resolved paths and commands are recorded in `REPRODUCE.md`.

### 1.3 Results

| Fitting anatomy | Measured | Semantic valid | Instance valid | TP | SAP | SP | Disconnected instances | Multi-instance scenes | No instance target |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| s0010 | 12,141 | 4,225 | 1,393 | 10 | 8 | 5 | 12 | 1 | 10,748 |
| s0878 | 14,002 | 5,251 | 1,208 | 8 | 5 | 4 | 10 | 1 | 12,794 |
| s0461 | 12,198 | 4,060 | 1,013 | 8 | 8 | 5 | 9 | 1 | 11,185 |
| s1361 | 11,420 | 4,847 | 1,612 | 8 | 7 | 5 | 8 | 1 | 9,808 |
| s0058 | 7,665 | 3,052 | 908 | 4 | 7 | 5 | 12 | 1 | 6,757 |
| s1391 | 9,053 | 2,802 | 885 | 4 | 3 | 4 | 7 | 1 | 8,168 |
| s0014 | 11,605 | 5,220 | 750 | 10 | 8 | 5 | 16 | 1 | 10,855 |
| s0015 | 14,606 | 5,044 | 1,658 | 9 | 8 | 5 | 15 | 1 | 12,948 |

The class totals are 61 TP, 54 SAP and 38 SP instances with any qualified points. The corresponding evaluation-eligible counts are 60, 47 and 38. Eight complete clouds were attempted, and all eight entered optimization.

**Verdict.** The point-level references provide direct supervision on 153 structures, of which 145 satisfy the evaluation threshold and eight are sparse. All eight training scenes contain multiple instances in each target class. Of 92,690 measured fitting vertices, 34,501 have qualified four-class semantic targets and 9,427 have instance targets. The other 83,263 vertices lack qualified lumbar instance labels.

The measured label blocks contain disconnected qualified support for 25 TP, 29 SAP and 35 SP identities in seven, eight and eight anatomies respectively, using 4 mm adjacency of the measured reference vertices. Qualified point pairs spanning two components of one identity number 7,446 TP, 3,139 SAP and 50,022 SP. This is the number of measured pairs, and the number of independent structures is the much smaller count above. The same audit finds exactly four SAP point pairs within 4 mm across different same-class instances, from one identity pair and one anatomy. SP contributes 41 such pairs across seven identity pairs and four anatomies. TP contributes zero. The direct data greatly increase SAP positive supervision. Close SAP boundary supervision remains sparse.

The controlled scene assigned 907/907 TP, 138/138 SAP and 348/348 SP qualified points to their true nearest reference embedding centers using centers constructed from the same labelled fitting points. The fitted model brought 37/40 TP, 23/24 SAP and 114/136 SP sampled disconnected pairs inside twice the pull margin and separated 39/39 nearby different-instance SP pairs by at least 0.9 embedding units. That scene supplied no SAP negative pair within the training hard-pair distance of 12 mm.

### 1.4 Reading it

- The controlled check verifies fitting capacity and loss wiring. It uses reference centers and is separate from actor metrics.
- The D8 manifest includes all measured points and records both validity masks, sparse instances, reference provenance and exact session partitions.
- Regression caught stochastic hard-pair sampling that depended on the arbitrary order of the numeric instance labels. The final run orders groups by their first measured row before sampling and passes label-renaming invariance. The earlier development run supplied no held evaluation.

### 1.5 Files

`audit/training_data_manifest.json`, `audit/privileged/fitting_targets`, `audit/training_samples`, `training_relationships.json` and `sanity.json`.

## 2. Frozen training and evaluation — does direct instance learning improve measured grouping?

`stage1_landmark_v9_features`, `stage1_landmark_v9_train` and `stage1_landmark_v9_evaluate` replay the frozen features, choose M1 on calibration and score pre-sealed predictions.

**Criterion.** Use V8 one-to-one matching, six-point eligibility, at least 85% qualified purity and 50% or 75% measured-reference coverage. Evaluate the engineering target of 90% strict recall for each class separately and compare with unchanged C0/C1.

### 2.1 Method

M1 consumes the frozen radius-aware R2-61 encoder's 56 features before its semantic output layer, its four class probabilities and the measured XYZ centered on the scene mean and divided by 24 mm. A two-layer 64-channel GELU head with layer normalization predicts an eight-dimensional residual added to the scaled coordinates. All four output semantic classes use the archived R2-61 probabilities. Feature replay checks the encoder against the archived semantic arrays.

The loss averages scene updates, classes and anatomical instances. It measures within-instance distance beyond 0.23 embedding units, between-instance centroid distance below 1.65 units and a small center-norm penalty of weight 0.001. A hard-pair hinge of weight 0.25 draws two reference-supported disconnected components together inside 0.46 units and separates nearby distinct same-class qualified points by at least 0.9 units. The sampler measures geometry from qualified points only. Each 90-epoch run visits all eight scenes per epoch with AdamW, learning rate 0.002 and weight decay 0.0001. Training applies 2 mm coordinate-centering jitter, 5% frozen-feature dropout and a 92% per-update point-loss keep probability. Cached frozen geometry retains its full measured context during this augmentation.

The actor cuts complete-link embedding trees independently for TP, SAP and SP at calibrated distance. It uses the frozen 0.60 semantic acceptance threshold and six measured points per output cluster. Low-confidence and under-supported candidates stay unresolved. Embedding linkage can join spatially disconnected measurements. The actor never reads CT, target masks, known instance counts, vertebral levels or reference laterality.

### 2.2 Setup

| Arm | Representation | Calibration and decoding |
|---|---|---|
| C0 | Frozen V8 historical connected components | Archived setting |
| C1 | Frozen V8 selective splitting | Archived setting |
| M1 | Frozen R2-61 representation with learned instance head | Compare epochs 30, 60, 90 at linkage distances 0.75, 1.10, 1.50 |
| M1-v81 | Same head and seed, V8.1 fitting labels | Use M1 epoch and distance |
| XYZ | Measured centered XYZ scaled by 24 mm | Same decoder and distance grid, no fitting |
| Reference-assisted | Evaluator-only class-conditioned reference embedding prototypes | Separate diagnostic, includes alternating held-point queries |

Select by calibration macro strict recall, macro 75%-coverage recall, fewer merged clusters, earlier epoch and lower distance. Seal the model and decoder selection before inference or scoring on historical validation and retrospective sessions. Export all 14 authorized sessions. All sessions of an anatomy remain in one partition. The V8.2 target labels apply to fitting/calibration. Historical validation and retrospective use their preserved qualified masks. Frozen Model A uses the original six fitting anatomies in the checkpoint lineage. Frozen R2-61 adds s1365 to those dependencies through calibration. Historical validation and retrospective results are development-exposed measurements, with two retrospective sessions from s1082.

| Run | ID |
|---|---:|
| Frozen fitting/calibration feature replay | 54471850 |
| First fitting diagnostic with pre-fix sampling | 54471979 |
| Verified fitting and calibration freeze | 54472126 |
| Held feature replay, inference, scoring and viewer | 54472548 |

The verified training job used two CPU cores. Training of M1 and M1-v81 took 17.51 and 17.21 seconds respectively within the 64-second job. No GPU jobs were required.

### 2.3 Results

**Verdict.** M1 fits the direct supervision and increases strict recovery over frozen C1 on historical validation and retrospective sessions. The same decoder on XYZ matches or exceeds M1 on both cohorts. The 90% per-class gate remains unmet.

| Cohort | C0 strict | C1 strict | M1 strict | M1-v81 strict | XYZ strict | C1 at 75% | M1 at 75% |
|---|---:|---:|---:|---:|---:|---:|---:|
| Fitting | 108/145 | 118/145 | 135/145 | 132/145 | 129/145 | 109/145 | 105/145 |
| Calibration | 12/16 | 13/16 | 13/16 | 13/16 | 14/16 | 11/16 | 10/16 |
| Historical validation | 28/44 | 29/44 | 34/44 | 33/44 | 34/44 | 25/44 | 26/44 |
| Retrospective | 34/43 | 36/43 | 38/43 | 40/43 | 39/43 | 35/43 | 32/43 |

Calibration selected M1 epoch 60 with linkage distance 1.50. The loss decreased from 0.09391 at epoch one to 0.02733 at the selected epoch. The lowest training loss was not the selection criterion.

| M1 cohort and part | Strict | At 75% coverage | Semantic conditional | Mean qualified purity | Largest-cluster reference coverage | Merged | Fragmented | Missed | Duplicate pure | Unsupported | Unassigned predicted class points |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Fitting TP | 56/60 | 53/60 | 57/58 | 93.7% | 95.0% | 1 | 6 | 4 | 6 | 85 | 606 |
| Fitting SAP | 44/47 | 39/47 | 43/43 | 97.2% | 87.3% | 0 | 4 | 3 | 5 | 77 | 590 |
| Fitting SP | 35/38 | 13/38 | 35/38 | 91.3% | 68.6% | 9 | 25 | 3 | 20 | 139 | 713 |
| Calibration TP | 4/6 | 4/6 | 5/6 | 86.8% | 75.8% | 0 | 1 | 2 | 1 | 10 | 79 |
| Calibration SAP | 5/5 | 4/5 | 5/5 | 99.3% | 78.5% | 0 | 1 | 0 | 2 | 11 | 60 |
| Calibration SP | 4/5 | 2/5 | 5/5 | 78.8% | 67.6% | 2 | 3 | 1 | 0 | 14 | 84 |
| Historical validation TP | 14/17 | 14/17 | 13/15 | 91.3% | 88.4% | 1 | 0 | 3 | 3 | 28 | 232 |
| Historical validation SAP | 14/17 | 9/17 | 15/15 | 78.9% | 78.1% | 0 | 2 | 3 | 2 | 25 | 193 |
| Historical validation SP | 6/10 | 3/10 | 6/10 | 80.2% | 61.4% | 4 | 7 | 4 | 5 | 41 | 248 |
| Retrospective TP | 19/21 | 19/21 | 19/21 | 84.6% | 93.6% | 0 | 2 | 2 | 1 | 19 | 208 |
| Retrospective SAP | 12/13 | 10/13 | 13/13 | 92.9% | 87.7% | 0 | 1 | 1 | 1 | 27 | 219 |
| Retrospective SP | 7/9 | 3/9 | 7/9 | 90.7% | 73.0% | 2 | 5 | 2 | 6 | 48 | 288 |

### 2.4 Reading it

- **SAP separation.** M1 recovered 14/17 validation SAP structures, versus 11/17 for C1 and 14/17 for XYZ. For the nearest qualified endpoints of consecutive same-side SAP identities, M1 separates 7/13 validation pairs, with both endpoints assigned in eight. C1 separates 6/13 and XYZ 7/13. M1 separates all three qualifying calibration pairs and 31/32 fitting pairs. No two eligible SAP structures have a qualified endpoint pair within 8 mm under the evaluator’s eligibility definition. The four training contacts within 4 mm therefore do not establish success at difficult tight SAP boundaries.
- **Fragment consolidation.** The evaluator uses the two largest disconnected qualified 4 mm components of an identity. In fitting, M1 consolidates 22/25 TP, 16/25 SAP and 23/35 SP identities, versus C1’s 11/25, 19/25 and 11/35. In historical validation the M1 counts are 4/6, 4/7 and 4/9, versus C1’s 2/6, 5/7 and 3/9. Unassigned comparisons count against recovery. The head can join disconnected measurements, with observed benefits concentrated in TP/SP. Neither cohort establishes better SAP consolidation.
- **SP errors.** On historical validation, SP increased from 3/10 to 6/10 strict, and stayed at 3/10 at 75% coverage. Counted fragmentation rose from three to seven and merges from three to four. Mean largest-cluster reference coverage fell from 77.1% to 61.4%. On fitting close SP boundaries, M1 separated 10/22 identity pairs and C1 separated 15/22. On validation M1 separates 2/7 and C1 1/7, with six evaluable endpoint assignments for each. These measurements show why the strict recall gain is insufficient for downstream counting.
- **Representation and decoding.** The validation evaluator-only reference prototypes recover 12/17 SAP and 8/10 SP for M1. Alternating indexed queries using reference prototypes for M1 are correct on 198/198 SAP and 589/609 SP validation points. The corresponding XYZ values are 198/198 and 606/609. Centers supplied from reference points provide easy anchors for sparse known labels. The actor must instead assign every measured point around uncertain boundaries. Full-cloud clustering loses coverage through fragmentation and merging even where labelled centroids are distinguishable. On the evaluated masks, the evidence implicates both decoding and weak boundary supervision. It does not establish that joint semantic retraining would improve generalization, so M2 was not run.
- **Provisional-label sensitivity.** At the same seed, epoch and threshold, M1-v81 achieved 33/44 validation and 40/43 retrospective. M1 gained one validation SAP and TP while losing one SP, and lost two retrospective SP matches. The 180 extra fitting labels changed outcomes, with no consistent direction across cohorts or parts.
- **Semantics.** M1 uses exactly the frozen semantic arrays in the archive evaluation. Four of 44 validation structures lack the six correctly predicted part points needed for semantic-conditional eligibility. M1 still achieves only 6/10 on SP, where all ten qualify conditionally. Improving semantic recognition alone cannot explain the grouped SP errors.
- **Counting readiness.** Keep the measured outputs for research and inspection. Persistent SAP ambiguity and SP fragment/merge errors leave the representation below the requirements for future sacrum-anchored counting.

### 2.5 Files

`checkpoints`, `training_curves.png`, `selection.json`, `freeze.json`, `predictions`, `evaluation.json` and `evaluation_development.json`.

## 3. Export verification — can another reviewer inspect and reproduce the result?

`stage1_landmark_v9_review` exports measured predictions and renders standalone actor and evaluator HTML using the existing WebGL viewer.

**Criterion.** Verify byte-order-independent exact coordinates and original vertex indices for every measured row. Confirm actor/reference file isolation and actual Chromium WebGL verification. Assign no absolute vertebral label or side prediction.

### 3.1 Method

The actor HTML includes measured XYZ, frozen semantic colors, anonymous C0/C1 and M1 cluster layers and embedding visualization. The evaluator contains separate reference layers, merges, fragments, misses and per-cluster evidence. The first three principal embedding components color the embedding view. Measured NPZ, CSV and binary PLY are verified against the indexed source arrays.

### 3.2 Setup

Run `bash hpg/jobs/stage1_landmark_v9_review.sbatch RUNTIME RELEASE OUT M1 BROWSER_RUNTIME`. The single-cloud entry point is `python -m workflows.multi_anatomy.stage1_landmark_v9_infer INPUT V5_1_ARCHIVE SELECTION OUTPUT`. See `REPRODUCE.md` for exact environment paths.

### 3.3 Results

**Verdict.** All 87 regression tests passed. The final two-CPU job 54472548 completed in 1 minute 47 seconds, including held feature replay and scoring, all exports and the native browser test. The first scheduled feature job was submitted at 20:25:31 ET and the final job finished at 20:44:56 ET on 2026-12-06. Work was split across dataset audit, evaluator and viewer workers. Scheduled compute used CPU only, with up to two jobs of two cores. No serial timing control was run.

Both actual HTMLs passed native Chromium WebGL 1.0 with ANGLE SwiftShader, zero GL errors and all 14 scenes. Tests exercised scene selection, cluster labels, embedding colors, evaluator reference/error colors, rotation, pan and zoom. Exact XYZ and original vertex indices were verified in NPZ, CSV and PLY for all 159,902 vertices. The standalone actor received a measured s0010 cloud without the reference release and reproduced frozen class and instance assignments on all 12,141 rows. Its maximum probability and embedding discrepancies against cached replay were approximately 1.01e-5 and 1.25e-6 respectively.

Run artifacts are under `/blue/lampotan/share/vinhnguyen1/cssalt-sonogym/artifacts/stage1-model-b-v9-20261206/run`. The review ZIP contains the actor and evaluator HTML, numeric maps, verified training targets, training histories and checkpoints, measured comparative figures, statistical receipts and browser evidence.

### 3.4 Reading it

- Gold anatomy IDs appear in the evaluator and privileged fitting manifest.
- The numerical cluster export can be consumed as anonymous measured grouping. The evidence does not authorize sacrum-anchored counting.

### 3.5 Files

`anatomical_part_instances_actor.html`, `anatomical_part_instances.html`, `exports`, `SHA256SUMS` and browser/coordinate verification receipts.

Clinical validation remains `NOT_ESTABLISHED`. Phase 1 stays open. Phase 2 stays outside this experiment.
