# Model B V9.2 semantic foreground correction and Other-class learning

V9.2 learns a positive Other class from qualified measured anatomy and calibrates a separate UNKNOWN decision. The test replays the existing D1-M1 instance decoder with frozen embeddings and parameters.

## Result

**Expanded Other supervision reduces measured contamination, with a target recall tradeoff.** On historical validation S2-UNKNOWN identifies 2,177/3,257 qualified Other and reduces routed Other from 2,145 to 792. It matches 29/44 strict anatomical instances, versus 35/44 for the frozen baseline. The semantic target-preservation guard and downstream per-class target remain unmet.

## 1. Qualified Other and the frozen foreground — how large is the contamination?

`stage1_landmark_v92_data` creates a versioned evaluator reference release. `stage1_landmark_v92_evaluate --phase oracle` measures qualified Other in the unchanged actor streams and reruns D1-M1 after an offline exclusion.

**Criterion.** Preserve the verified historical labels and only admit native complement observations with corroborating source evidence. Train the composite Other class when fitting supplies at least 500 points, four anatomies and at least two subtypes with 30 points across two anatomies each. Report the matched Oracle comparison before training.

### 1.1 Method

The pinned Spine_Subregions source maps body, pedicle, lamina, SP, TP, SAP and IAP to native codes 1 through 7 respectively. The V9.2 Other target combines 1, 2, 3 and 7. Existing V5.1 reviewed lamina remains separately flagged. Native code zero, unresolved S1, conflicting membership, uncertain boundaries, unmatched returns and unlabelled surfaces remain outside the expanded Other supervision.

Provisional source-supported Other requires qualified same-frame and same-column correspondence within the archived three-row and 1.51 mm limits, a valid measured exterior match within 2.5 mm, concordant reliable lumbar ownership, raw-to-fused index consistency, unanimous qualified raw subtype and owner evidence, and two supporting qualified raw frames. The release excludes nearby competing native subregions and ownership conflicts. The exact arrays retain native subtype and evidence status. The eight fitting and s1365 references are generated and audited first. Held reference generation starts only after the model and confidence policy are sealed.

A compact prediction-blinded review inspected eight sampled interiors across all eight fitting anatomies and four SAP/IAP or SP/lamina interface exclusions. Source panels show three orthogonal native CT overlays, representative B-mode same-ray pairs and measured geometry. The review supported the sampled grouped Other transfers and found no systematic target-versus-Other reversal. Weak and ambiguous interface cases remain excluded. The sampled review does not independently validate every provisional label or demonstrate clinical subtype accuracy.

Oracle changes only verified Other rows to the decoder's excluded stream. It retains all measured rows, M1 embeddings, all other probabilities and identical clustering settings. Candidate-center attribution traces measured points to their actual initial density basins.

### 1.2 Setup

| Item | Value |
|---|---|
| Base commit | `85ca99a1053331dc4f37a42358ed963b6b811fdf` |
| Measured release | `artifacts/stage1-model-b-v8-2-20261206/release` |
| Instance embeddings | `artifacts/stage1-model-b-v9-20261206/run` |
| Instance baseline and factor | `artifacts/stage1-model-b-v9-1-20261206/run`, D1-M1 multiplier 1.0 |
| Fitting | s0010, s0878, s0461, s1361, s0058, s1391, s0014, s0015 |
| Calibration | s1365 |
| Historical validation | s0629, s1371 |
| Retrospective | s1336, s1082, s1082_recovery |

Run `python -m workflows.multi_anatomy.stage1_landmark_v92_data RELEASE OUT --phase development`, then the evaluator with `--phase oracle`. The actual commands and paths are in `REPRODUCE.md`. V8.2, V9 and V9.1 artifact seals and the archived measured inputs were checked.

### 1.3 Results

**Verdict.** Expanded Other passes the fitting support gate. Excluding verified contaminants changes cluster recovery, with a limited effect on strict recovery.

| Fitting native subtype | Newly qualified provisional Other | Anatomic sources | Prior reviewed |
|---|---:|---:|---:|
| Body | 729 | 7 | 0 |
| Pedicle | 13 | 2 | 0 |
| Lamina | 4,862 | 8 | 335 |
| IAP | 1,421 | 8 | 0 |
| Total | 7,025 | 8 | 335 |

The new points are 7,025 of 15,000 V8.2 candidates. They form 311 combined-class 4 mm Other regions together with the 335 reviewed historical points on fitting. Calibration contributes 1,114 Other points in 39 regions, including 33 historical references. Fine target and Sacrum reference masks remain unchanged.

| Cohort | Qualified Other | R2 predicts TP | SAP | SP | Sacrum | Routed into D1-M1 | Assigned to an instance |
|---|---:|---:|---:|---:|---:|---:|---:|
| Fitting | 7,360 | 1,546 | 2,387 | 1,080 | 2,347 | 4,711 | 4,582 |
| Calibration | 1,114 | 194 | 266 | 143 | 511 | 554 | 533 |

R2 assigns a target part to 5,013/7,360 fitting Other points and 603/1,114 calibration Other points. On fitting, 197 clusters, 220 candidate density basins and 184 accepted basins contain qualified Other. Four counted merged clusters contain such points. Mean fitting confidence when R2 calls qualified Other TP, SAP or SP was 0.912, 0.925 and 0.893 respectively. Among IAP points labelled SAP it was 0.948 over 762 points. The original s0010 cluster that merged two SP references contained 49 qualified Other points, including 33 lamina, eight Body and eight IAP. The Oracle recovers both references after excluding the known Other points.

| Cohort | Strict S0 → Oracle | At 75% coverage S0 → Oracle | SP strict | SP largest-cluster coverage | SP merges | SP duplicates |
|---|---:|---:|---:|---:|---:|---:|
| Fitting | 133/145 → 136/145 | 129/145 → 130/145 | 32/38 → 35/38 | 91.18% → 90.01% | 5 → 4 | 3 → 4 |
| Calibration | 15/16 → 15/16 | 14/16 → 14/16 | 5/5 → 5/5 | 80.70% → 82.07% | 1 → 1 | 1 → 0 |

### 1.4 Reading it

- Qualified contamination is common. The intervention attributes the measured changes to excluding known Other while keeping unqualified measurements eligible where the original actor accepted them.
- The Oracle counts do not establish that every merge with Other was caused by Other. Other exclusion leaves substantial assignment ambiguity and the unmeasured portion of the point cloud.
- Pedicle has limited support. The target is recognition of composite Other under the archived measurement conditions.

### 1.5 Files

`development_reference_manifest.json`, `development_support_summary.json`, `quality/other_quality.json`, blinded CT/B-mode panels, `contamination_audit.json` and `oracle_foreground.json`.

## 2. Five-class learning and UNKNOWN — can the actor exclude non-target anatomy safely?

`stage1_landmark_v92_semantic` replays S1, learns S2 with fixed R2-61 geometry and seals the confidence policy prior to held reference generation.

**Criterion.** Prefer S2 checkpoints whose calibration recall on every target class loses at most five percentage points on the common mask versus R2-61. Rank eligible checkpoints by expanded-mask macro F1. Prefer UNKNOWN policies whose additional target recall loss is at most three points per class, then maximize target precision minus the fraction of qualified Other predicted as target, with accepted coverage as the tie-break. Preserve the fixed 90% per-class strict instance target.

### 2.1 Method

- S0 uses the four archived R2-61 classes. S1 replays frozen E1-61 with historical lamina-only Other supervision. S2 uses the 56 cached frozen radius-encoder features, the four R2 probabilities and centered XYZ divided by 32 mm. A 64-unit GELU residual head updates five logits anchored to the frozen probabilities. The initial Other prior is 0.07. The semantic encoder stays frozen and no instance weights are trained.
- Use AdamW with learning rate 0.002, decay 0.0001, four-percent feature dropout and seed 92. Visit all eight fitting scenes per epoch and average supervised cross-entropy across the classes present in each scene. IGNORE points keep their measured geometry and contribute no supervised loss. Compare checkpoints at 16, 32 and 48 epochs.
- UNKNOWN is an inference label. Reject a prediction below its maximum-probability cutoff or top-two margin. Evaluate the five fixed probability/margin settings (0.50, 0), (0.55, 0.08), (0.60, 0.10), (0.65, 0.12) and (0.70, 0.15).
- Compute the D1-M1 embeddings once using the original R2 inputs and reuse the identical archived arrays. S0 routing is byte-identical to V9.1. Revised semantic streams require one of TP/SAP/SP and at least 0.60 revised confidence. An admitted row receives its original maximum R2 probability as density weight, floored at 0.60 for newly admitted points. Other, UNKNOWN and semantically rejected rows do not enter any lumbar instance stream. All points remain in the export.
- Evaluate historical common and expanded masks separately. Report qualified class precision, recall, F1 and IoU, plus target/Other confusion, subtype recall, measured coverage and unresolved counts. V8 structural metrics use the same references across arms.

### 2.2 Setup

| Job | Scope and resources |
|---|---|
| 54477753 | Frozen E1 fitting/calibration replay, two CPU cores |
| 54477925 | S2 training, semantic freeze and first held reference build, two CPU cores |
| 54478263 | Resumed frozen evaluation and native Chromium, two CPU cores |

The resolved commands, including separate actor and evaluator operations, are in `REPRODUCE.md`. S2 checkpoint and the UNKNOWN parameters are chosen only on s1365. Historical validation and retrospective are development-exposed. The two s1082 sessions share one anatomy.

### 2.3 Results

**Verdict.** S2 improves Other recognition and expanded-reference macro F1. No checkpoint passed the five-point target-recall guard.

S2 selected epoch 16, the smallest worst-class common-mask target recall loss. Its worst loss was 12.6 percentage points relative to S0, on SAP. The chosen rejection policy uses minimum probability 0.55 and margin 0.08. The 48 fitting epochs ran in 9.54 seconds.

| Cohort | Mask | S0 macro F1 | S1 macro F1 | S2 macro F1 | S2-UNKNOWN macro F1 |
|---|---|---:|---:|---:|---:|
| Fitting | Common | 76.9% | 94.2% | 82.5% | 82.9% |
| Fitting | Expanded | 62.6% | 75.9% | 85.5% | 85.6% |
| Calibration | Common | 74.9% | 85.9% | 77.7% | 78.0% |
| Calibration | Expanded | 59.5% | 71.5% | 82.9% | 83.0% |
| Historical validation | Common | 90.5% | 89.4% | 87.5% | 87.5% |
| Historical validation | Expanded | 54.8% | 67.6% | 76.5% | 76.4% |
| Retrospective | Common | 73.9% | 85.1% | 78.2% | 78.6% |
| Retrospective | Expanded | 62.6% | 74.8% | 82.5% | 82.6% |

| Historical-validation expanded class | S0 precision / recall / F1 / IoU | S1 | S2 | S2-UNKNOWN |
|---|---:|---:|---:|---:|
| TP | 50.1% / 94.8% / 65.5% / 48.7% | 50.9% / 91.3% / 65.4% / 48.6% | 61.2% / 82.9% / 70.4% / 54.3% | 62.2% / 81.8% / 70.6% / 54.6% |
| SAP | 23.8% / 83.7% / 37.1% / 22.8% | 30.7% / 86.5% / 45.3% / 29.3% | 36.4% / 67.7% / 47.4% / 31.0% | 38.4% / 66.3% / 48.6% / 32.1% |
| SP | 68.1% / 95.1% / 79.3% / 65.8% | 83.5% / 88.3% / 85.8% / 75.2% | 93.7% / 92.8% / 93.3% / 87.4% | 94.9% / 91.7% / 93.3% / 87.4% |
| Sacrum | 87.2% / 97.0% / 91.8% / 84.9% | 90.5% / 97.3% / 93.8% / 88.3% | 99.1% / 94.7% / 96.8% / 93.9% | 99.3% / 94.1% / 96.7% / 93.5% |
| Other | — / 0.0% / 0.0% / 0.0% | 95.5% / 31.6% / 47.4% / 31.1% | 79.4% / 70.1% / 74.4% / 59.3% | 80.4% / 66.8% / 73.0% / 57.5% |

| Expanded Other on historical validation | Other recall | Predicted target | Routed to decoder | Unknown measured |
|---|---:|---:|---:|---:|
| S0 | 0/3,257 | 2,302/3,257 | 2,145/3,257 | 0/26,566 |
| S1 | 1,028/3,257 | 1,631/3,257 | 1,505/3,257 | 0/26,566 |
| S2 | 2,282/3,257 | 910/3,257 | 792/3,257 | 0/26,566 |
| S2-UNKNOWN | 2,177/3,257 | 848/3,257 | 792/3,257 | 1,197/26,566 |

| Native Other subtype on historical validation | S1 correct | S2 correct | S2-UNKNOWN correct |
|---|---:|---:|---:|
| Body | 7/568 | 288/568 | 265/568 |
| Pedicle | — | — | — |
| Lamina | 982/2,096 | 1,639/2,096 | 1,580/2,096 |
| IAP | 39/593 | 355/593 | 332/593 |

### 2.4 Reading it

- Historical-validation S2 recall for TP, SAP and SP is 82.9%, 67.7%, 92.8% versus 94.8%, 83.7%, 95.1% for S0. S2-UNKNOWN recall becomes 81.8%, 66.3%, 91.7%. The broad Other labels improve the composite foreground distinction, with material TP and SAP cost.
- UNKNOWN removes 1,197/26,566 measured classifications on historical validation and 392/9,710 on calibration. On calibration the maximum additional class loss from S2 to S2-UNKNOWN is 1.1 percentage points. On the expanded calibration mask, accepted correct-part precision across TP/SAP/SP rises from 83.2% to 84.1%.
- The extra UNKNOWN thresholds sit below the frozen decoder’s 0.60 eligibility requirement. A normalized five-class probability of at least 0.60 has a top-two gap of at least 0.20. S2 and S2-UNKNOWN emit identical decoder foreground, instance membership and centers on all 14 sessions. The explicit UNKNOWN layer marks 7,166 measured points.
- Calibration contains no qualified pedicle and fitting contains only 13 such points. Softmax and margin filtering provide conditional abstention on the archived references. Open-set recognition remains unestablished.

### 2.5 Files

`training.json`, selected checkpoint and training curve, `selection.json`, `semantic_freeze.json`, semantic NPZ files and `evaluation.json`.

## 3. Unchanged instance decoder and export — what changes downstream?

`stage1_landmark_v92_evaluate` replays the frozen decoder and `stage1_landmark_v92_review` displays the four actor arms and separate references.

**Criterion.** Replay S0 exactly. Test the same 85% purity and 50%/75% coverage metrics. Verify XYZ and index preservation for all 159,902 measured vertices in NPZ, CSV and PLY. Exercise the actual HTML files in Chromium WebGL.

### 3.1 Method

The actor retains raw measured geometry, each semantic variant, Other and UNKNOWN layers, points removed from the original foreground, selected anonymous instances and centers. The evaluator adds qualified reference anatomy and prediction errors. Instanced assignments and semantic outputs remain separate measured fields.

### 3.2 Setup

Run the final evaluator from pre-sealed actor semantics and invoke `hpg/jobs/stage1_landmark_v92_review.sbatch` with the archived Chromium runtime. Exact paths are in `REPRODUCE.md`.

### 3.3 Results

**Verdict.** S0 replays exactly. Removing semantic contamination reduces unsupported centers, while the new operating point does not consistently improve frozen-decoder recovery.

| Cohort | S0 strict / at 75% | S1 | S2 | S2-UNKNOWN | Reference structures |
|---|---:|---:|---:|---:|---:|
| Fitting | 133 / 129 | 137 / 131 | 138 / 125 | 138 / 125 | 145 |
| Calibration | 15 / 14 | 13 / 12 | 14 / 10 | 14 / 10 | 16 |
| Historical validation | 35 / 31 | 31 / 26 | 29 / 24 | 29 / 24 | 44 |
| Retrospective | 38 / 36 | 35 / 33 | 36 / 31 | 36 / 31 | 43 |

| Historical-validation S0 → S2-UNKNOWN | Strict | At 75% | Largest coverage | Qualified purity | Fragments | Merges | Pure duplicates | Unsupported | Accepted centers | Unassigned part points |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| TP | 15/17 → 13/17 | 14/17 → 13/17 | 93.7% → 80.6% | 88.9% → 94.0% | 0 → 0 | 1 → 0 | 0 → 0 | 21 → 18 | 38 → 36 | 338 → 146 |
| SAP | 13/17 → 11/17 | 11/17 → 7/17 | 83.0% → 64.3% | 78.7% → 86.7% | 0 → 0 | 0 → 0 | 0 → 0 | 10 → 10 | 30 → 25 | 258 → 146 |
| SP | 7/10 → 5/10 | 6/10 → 4/10 | 79.5% → 75.7% | 81.0% → 79.9% | 3 → 4 | 3 → 2 | 0 → 0 | 32 → 13 | 45 → 25 | 377 → 155 |

All 139 regression tests passed. Native Chromium WebGL verified both HTML files and all 14 sessions with zero GL errors. Exact original XYZ and original indices were verified in NPZ, CSV and PLY for 159,902 measurements. The inherited WebGL display uses a 0.1 mm grid and does not affect the exact numerical maps. The actor-only HTML physically excludes the offline arrays.

### 3.4 Reading it

- Historical validation brings qualified Other routed to target from 2,145 to 792 of 3,257. Actual qualified Other assigned to instances falls from 2,075 to 780. Remaining unlabelled measurements can belong to real structures or spurious clusters, so unsupported centers are recorded separately from false positives.
- SAP counted merges change from 0 to 0 and SP moves from 3 to 2. SAP misses with insufficient frozen semantic support change from 3 to 5. Of the six missed validation SAP structures, five lack sufficient semantic support and one falls short during assignment. Four of the five missed validation SP structures appear in substantial merges and one fails other purity or coverage requirements.
- Compared with the calibration Oracle, the restricted classifier changes the target assignments as well as removing some Other. A genuine target missed semantically cannot be restored by D1-M1. The matched Oracle itself adds zero strict calibration matches.
- Historical-validation recovery with S2-UNKNOWN remains below the 90% per-class target. Phase 1 evidence does not support vertebral counting.
- The initial CPU campaign sealed the S2 selection and actor predictions, then stopped because three historical retrospective records lack the newer public acquisition receipt. Held reference generation resumed with the archived Model A actor provenance and a separately sealed hash for s1082 original registration. The resumed evaluation uses the identical semantic freeze and checkpoint. The first CPU job ran 49 seconds, the training job ran 75 seconds including its held-reference stop, and the resumed evaluation and viewer job took 99 seconds. First submission to final completion took 13 minutes 57 seconds. No GPU was used.

### 3.5 Files

`freeze.json`, per-arm predictions, `semantic_foreground_actor.html`, `semantic_foreground.html`, exact-index maps, native WebGL and regression receipts and SHA-256 inventories.

Clinical validation remains `NOT_ESTABLISHED`. Phase 1 stays open. Phase 2 stays outside this experiment.
