# Phase 1 vertebral localization across anatomies

This simulator campaign replays the frozen s0010 confirmation and compares the original Group A method with patient-balanced fitting. The input reference is CSSALT-MBB-POC-MEDICAL-TECHNICAL-REFERENCE v1.0, SHA-256 `fb402b21569c04a0b0ec868a81104d9a87378f9cde9d9b509aebda16a736ea71`. Clinical target validation remains NOT_ESTABLISHED.

## Result

**The multi-anatomy model tied the frozen model on supported L4/L5 maps with an S1 anchor in the locked validation cohort, 0 versus 0 successes across 8 evaluated sweeps.**

| Step | Result |
|---|---|
| Historical baseline | 28/28 landmarks and 4/4 full maps reproduced from 844 archived images |
| Anatomy and acquisition | 8 development and 2 validation patients, 4766 verified B-mode frames with synchronized native label planes |
| Spatial synchronization | Legacy Home-relative odometry lags the fresh probe snapshot. Longitudinal metrics from this path are retained as diagnostics. |
| Fitting and assessment | Patient-disjoint new-anatomy comparison and leave-one-development-anatomy-out analysis where completed |
| Handoff | One-dimensional longitudinal query and explicit abstention exported. Vertebral identity remains an offline validation outcome. |

## 1. Baseline replay — does the original s0010 result reproduce?

`hpg/jobs/two_stage_stage1_group_a_replay.sbatch` runs the archived actor and evaluator in sequence.

**Criterion.** Retain the original 10 mm inclusive longitudinal criterion and full-map acceptance. Match predicted coordinates, gate decisions, and all evaluator metrics.

### 1.1 Method

The historical implementation tracks bright interfaces in B-mode and extracts 48 by 80 pixel patches around each track, every eight columns. Intensity is clipped after fifth-to-95th percentile normalization, then resampled to 16 by 16. The 774 features are intensity and two spatial gradients at each resampled pixel, plus intensity mean and deviation, proximal and distal means, and gradient magnitude mean and 90th percentile. Two ExtraTrees classifiers score anatomy presence and the seven vertebral classes. The actor projects image columns with executed Home-relative odometry. The spatial map takes the 75th percentile of per-frame maxima of the minimum of the two classifier probabilities on a 0.5 mm grid. The original ordered path constraints, coordinate offsets, and adjacent spacing priors are preserved.

### 1.2 Setup

- Original code commit `2a4b31e17455593a6fec79e97afd87e9d34b0aa1`. Campaign base `58cc67baa054c9a02e4f249264cee89695d2ead2`.
- Original checkpoint `stage1_group_a_v7/51209243/results/stage1_group_a.joblib`. SHA-256 `474c02174b7d8cd47ac448e2fab1d50da559514e3fb6aa62c2640f2b7f2933d4`.
- Archive `stage1_group_a_confirmation/51213110`. Four sessions and 844 images. Replay executed by Slurm 54003250. Exact resolved commands in `REPRODUCE.md`.
- Original thresholds are 0.30 acceptance, 10 mm adjacent separation, 5 mm support radius, and a spacing-deviation penalty of 0.05 per mm.

### 1.3 Results

| Arm | Correct at 10 mm | Complete maps | Median absolute mm | P90 mm | Max mm |
| --- | --- | --- | --- | --- | --- |
| P1-Frozen archived replay | 28/28 | 4/4 | 3.000 | 6.375 | 10.00 |
| P1-Multi archived regression | 27/28 | 3/4 | 3.62 | 8.70 | 10.75 |

**Verdict: reproduced.** The archive and replay match in coordinates and evaluation. 36 probabilities differ by up to 1.11e-16. The initial job's exact byte-value comparison returned a failure for this numerical roundoff. The comparison receipt records that difference separately.

### 1.4 Reading it

- The historical result covers repeated starts on s0010.
- Archived regression images are separate from the eight historical sessions used for new fitting. The campaign acquired no images with the reserved historical seeds.

### 1.5 Files

`baseline/baseline_reproduction_receipt.json`, `baseline/evaluation_report.json`, `analysis/s0010_multi_regression.json`.

## 2. Anatomy and data — what can be observed and supervised?

`workflows.multi_anatomy.stage1_prepare`, `collect_observability.py` and `workflows.multi_anatomy.stage1_labels` produce the eligible sweep data.

**Criterion.** Audit vertebral identity, coordinate agreement, truncation and label correspondence before scoring. Keep sacrum and S1 distinct. Require actual frame and pose integrity. Apply REF-02, REF-03, OBS-01, OBS-03, VIEW-01, INFO-01/02 and DATA-01/03/04.

### 2.1 Method

The source CT and masks were checked against the locked TotalSegmentator v2.0.1 package manifests and processed RAS grid. Labels 25 and 26 denote sacrum and S1. Distinct contiguous labels denote L5 through L1. A usable mask reference is untruncated, has a dominant connected component of at least 90%, and has at least 95% correspondence to the native mask from its processed points. The centroid is projected onto each realized Home-relative sagittal longitudinal coordinate. These are automated simulator references. They carry no clinical review status.

Frozen short and wide bidirectional sweeps retained the existing 1.5 mm physical step, 5 mm and 5° tracking limits, contact checks and 360-action cap. Robot placement inherits the anatomy-assisted converted asset setup. The widened corridor was bounded by posterior skin support. Map inference receives image features, calibration and executed motion, and carries neither privileged labels nor centroid locations as inputs. Valid prefixes of failed scans are separately flagged. The seven-landmark success definition requires a complete sweep.

For the new training data, a positive patch needs the archived area-based label, the first acoustic bone of the same level, and bright-interface agreement in at least three neighboring columns within three image pixels in depth. The fitted data exclude ambiguous and occluded responses. Archived s0010 fitting uses the original historical patch labels. Imaging geometry alone is reported separately from supported echo. In this pilot, visibility is determined at the patch and direction level. There is no complete direct-versus-partial subtype supervision for whole frames.

### 2.2 Setup

- Immutable split `experiments/multi_anatomy/phase31_v201_split.json`, locked audit in `prepared/anatomical_coverage_audit.json`, per-session acquisition protocol and guidance receipts in `prepared/<patient>/schedule`.
- Slurm audit `54003585`, physical sweep retries `54004854` and `54005608`. Commands in `REPRODUCE.md`.
- First attempt `54003936` stopped after an import failure before any acquired images. Its logs remain in the artifact root. The corrected recorder snapshots synchronized B-mode and public pose. Subsequent short sweeps followed the schedules sealed before model evaluation.

### 2.3 Results

| Patient | Partition | Usable levels | Sessions | Valid frames | Observed in both directions on ≥1 session | Ambiguous patches | Acquisition failures |
| --- | --- | --- | --- | --- | --- | --- | --- |
| s0058 | development | sacrum, S1, L5, L4, L3, L2, L1 | 6 (2 complete) | 241 | L4 | 1077 | 4 |
| s0461 | development | sacrum, S1, L5, L4, L3, L2, L1 | 4 (4 complete) | 816 | L2, L3, L4, L5, S1, sacrum | 8292 | 0 |
| s0629 | validation | sacrum, S1, L5, L4, L3, L2, L1 | 4 (1 complete) | 264 | S1 | 3332 | 3 |
| s0878 | development | sacrum, S1, L5, L4, L3, L2, L1 | 5 (1 complete) | 419 | L2, L3, L4, L5, S1, sacrum | 4029 | 4 |
| s1082 | development | S1, L5, L4, L3, L2, L1 | 5 (1 complete) | 646 | L3, L4, L5, S1 | 7118 | 4 |
| s1336 | development | sacrum, S1, L5, L4, L3, L2, L1 | 6 (0 complete) | 81 | None | 511 | 6 |
| s1361 | development | sacrum, S1, L5, L4, L3, L2, L1 | 5 (4 complete) | 882 | L3, L4, L5, S1, sacrum | 8613 | 1 |
| s1365 | development | sacrum, S1, L5, L4, L3, L2, L1 | 5 (4 complete) | 886 | L3, L4, L5, S1, sacrum | 9228 | 1 |
| s1371 | validation | sacrum, S1, L5, L4, L3, L2, L1 | 4 (2 complete) | 164 | L4, L5 | 1703 | 2 |
| s1391 | development | sacrum, S1, L5, L4, L3, L2, L1 | 6 (1 complete) | 367 | L4, L5 | 4109 | 5 |

**Verdict: verified data are available for patient-disjoint assessment.** The acquisition log contains 20 complete and 30 incomplete attempts after the recorder fix. The registry retains 4766 distinct new image hashes.

| Terminal motion outcome | Attempts |
| --- | --- |
| RuntimeError: scan waypoint did not converge after 8 actions | 27 |
| RuntimeError: waypoint command failed at action 1 | 1 |
| RuntimeError: waypoint command failed at action 2 | 1 |
| RuntimeError: waypoint command failed at action 3 | 1 |

### 2.4 Reading it

- s1082's sacrum touches the native image boundary. Its S1 remains a separate, usable reference.
- The per-session evidence records workspace and convergence failures. Motion completion reflects the checks applied during capture. The later synchronization audit limits their interpretation against the fresh image pose.
- The published actor archive uses the inherited Home-relative displacement in the simulator's placement axes. The capture controller obtains those axes through the simulator patient transform. Absolute patient-frame pose, vertebral geometry and landmarks remain in the evaluator. A robot-base-only spatial path still needs separate validation under INFO-01.
- Neither reserved test acquisition nor reserved-s0010-seed acquisition was performed. The official patient split remained byte-identical. Aliasing across dataset releases is incompletely resolved.

The spatial audit compared the inherited coordinate with the fresh image's pose using the original 130 mm tool offset. At matched frame IDs, the disagreement was 1.43 mm median, 3.96 mm P90, and 18.28 mm maximum. It reached at least 5 mm in 324/4766 frames overall and 83/428 validation frames. On all 3,747 pairs with consecutive producer sequences, the legacy coordinate for the current frame matched the previous frame's synchronized pose within 0.000054 mm. This matches the runtime call order: the reward path updates the legacy pose before the observation path refreshes the pose used to render ultrasound. The audit uses the separate offline snapshots and never changes the sealed inference inputs. The echo-based patch labels were matched to the current image and remain usable for image recognition analysis.

### 2.5 Files

`prepared/anatomical_coverage_audit.json`, `analysis/dataset_registry.json`, `analysis/dataset_registry.csv`, `analysis/attempts.json`, `analysis/integrity.json`, `analysis/pose_overlap_audit.json`, `analysis/pose_synchronization_audit.json`.

## 3. Independent comparison — does patient-balanced fitting improve Phase 1?

`workflows.multi_anatomy.stage1_study` runs P1-Frozen, P1-Multi, and leave-anatomy-out comparisons with original inference.

**Criterion.** Compare the same scans at the archived operating point. Report full maps separately from the exploratory S1-anchored lower-lumbar map. Supported localization requires matched echo-level evidence and the historical 10 mm geometric bound. Compare distance sensitivity at 2 and 5 mm in addition to 10 mm.

### 3.1 Method

P1-Multi keeps the original two 240-tree ExtraTrees models, maximum depth 18, minimum leaf size 3 and the archived seed family. It distributes the fitting weight equally across patients, then across each patient's present classes. All arms keep the fixed s0010 operating point, offsets and spacing prior. No new calibration patient or threshold selection was used. Predictions are sealed before independent tests. The development folds exclude the assessed anatomy from new fitting. Every validation result uses models fitted only on development.

An emitted landmark is identity-supported when one vertebral class has the largest count of matched echoes from at least two distinct frames. The supported metric further requires both scan directions and the geometric distance criterion. Unresolved identities and abstentions remain explicit. Anatomical recall uses each available reference opportunity, including motion-stopped sweeps. Complete maps require the separately reported original seven-level task.

### 3.2 Setup

- Job `54005952`, four CPUs, 10 GiB requested. Parameters and checkpoint checksums in `analysis/models/*/training_manifest.json`.
- P1-Multi fitted 22,440 identity patches across 9 anatomies. Assessed leave-one-anatomy-out folds: 8.
- P1-Multi checkpoint SHA-256 `5326aba013bcab16fb7bc504a02822288f2b87d5aca257ebce119a8a48dfe3b6`.
- Validation cohorts s0629 and s1371. No calibration or fitting on either patient.
- Use the exact `stage1_study` command in `REPRODUCE.md` with the original archived acquisition directory for reproducible scoring.

### 3.3 Results

Landmark metrics below describe the sealed legacy-coordinate runs. Pose synchronization limits their use as absolute localization measurements. Image-level recognition compares synchronized B-mode and label evidence.

| Patient | Model | L4 supported at 10 mm | L5 supported at 10 mm | Wrong level | Median abs mm | P90 mm | Seven-level maps | S1–L5–L4 maps | Lower abstentions |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| s0058 | P1-Frozen | 0/6 | 0/6 | 0 | N/A | N/A | 0/6 | 0/6 | 6 |
| s0058 | P1-Multi (leave anatomy out) | 0/6 | 0/6 | 0 | N/A | N/A | 0/6 | 0/6 | 6 |
| s0461 | P1-Frozen | 0/4 | 0/4 | 0 | N/A | N/A | 0/4 | 0/4 | 4 |
| s0461 | P1-Multi (leave anatomy out) | 0/4 | 0/4 | 6 | 22.50 | 29.87 | 0/4 | 0/4 | 0 |
| s0629 | P1-Frozen | 0/4 | 0/4 | 0 | N/A | N/A | 0/4 | 0/4 | 4 |
| s0629 | P1-Multi | 0/4 | 0/4 | 0 | 7.68 | 13.02 | 0/4 | 0/4 | 2 |
| s0878 | P1-Frozen | 0/5 | 0/5 | 0 | N/A | N/A | 0/5 | 0/5 | 5 |
| s0878 | P1-Multi (leave anatomy out) | 1/5 | 1/5 | 0 | 2.51 | 6.08 | 0/5 | 0/5 | 4 |
| s1082 | P1-Frozen | 0/5 | 0/5 | 0 | N/A | N/A | N/A | 0/5 | 5 |
| s1082 | P1-Multi (leave anatomy out) | 0/5 | 1/5 | 0 | 4.17 | 7.93 | N/A | 0/5 | 4 |
| s1336 | P1-Frozen | 0/6 | 0/6 | 0 | N/A | N/A | 0/6 | 0/6 | 6 |
| s1336 | P1-Multi (leave anatomy out) | 0/6 | 0/6 | 0 | N/A | N/A | 0/6 | 0/6 | 6 |
| s1361 | P1-Frozen | 0/5 | 0/5 | 2 | 30.48 | 34.60 | 0/5 | 0/5 | 2 |
| s1361 | P1-Multi (leave anatomy out) | 0/5 | 0/5 | 8 | 43.99 | 56.79 | 0/5 | 0/5 | 1 |
| s1365 | P1-Frozen | 0/5 | 0/5 | 4 | 39.23 | 46.20 | 0/5 | 0/5 | 3 |
| s1365 | P1-Multi (leave anatomy out) | 1/5 | 2/5 | 3 | 15.33 | 35.73 | 0/5 | 1/5 | 1 |
| s1371 | P1-Frozen | 0/4 | 0/4 | 0 | N/A | N/A | 0/4 | 0/4 | 4 |
| s1371 | P1-Multi | 1/4 | 0/4 | 2 | 15.15 | 21.95 | 0/4 | 0/4 | 3 |
| s1391 | P1-Frozen | 0/6 | 0/6 | 0 | N/A | N/A | 0/6 | 0/6 | 6 |
| s1391 | P1-Multi (leave anatomy out) | 0/6 | 0/6 | 0 | N/A | N/A | 0/6 | 0/6 | 6 |
| Pooled development | P1-Frozen | 0/42 | 0/42 | 6 | 31.70 | 45.25 | 0/37 | 0/42 | 37 |
| Pooled development | P1-Multi-LOO | 2/42 | 4/42 | 17 | 24.71 | 47.75 | 0/37 | 1/42 | 28 |
| Pooled validation | P1-Frozen | 0/8 | 0/8 | 0 | N/A | N/A | 0/8 | 0/8 | 8 |
| Pooled validation | P1-Multi | 1/8 | 0/8 | 2 | 8.39 | 17.88 | 0/8 | 0/8 | 5 |

| Validation model | Level | Supported precision | Supported recall | Geometric recall within 10 mm |
| --- | --- | --- | --- | --- |
| P1-Frozen | L4 | N/A | 0/8 | 0/8 |
| P1-Frozen | L5 | N/A | 0/8 | 0/8 |
| P1-Multi | L4 | 1/3 | 1/8 | 3/8 |
| P1-Multi | L5 | 0/3 | 0/8 | 1/8 |

P1-Multi validation wrong-level events, in actual-then-assigned order: L4 assigned L5 (1), L5 assigned S1 (1). Unresolved identities account for 6 of 9 emitted lower-lumbar events.

| Cohort | Model | S1/L4/L5 opportunities | Emitted | Geometric counts at 2/5/10 mm | Supported counts at 2/5/10 mm | Median signed mm | Max absolute mm | Landmark interval coverage |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| development | P1-Frozen | 126 | 15 | 0/1/3 | 0/1/2 | -27.81 | 46.41 | 0/15 |
| development | P1-Multi-LOO | 126 | 42 | 1/5/10 | 1/4/8 | -24.24 | 58.52 | 1/42 |
| validation | P1-Frozen | 24 | 0 | 0/0/0 | 0/0/0 | N/A | N/A | N/A |
| validation | P1-Multi | 24 | 9 | 0/2/6 | 0/1/1 | -4.25 | 23.66 | 0/9 |

| Cohort | Model | Direction | Single-level echo frames | Correct | Wrong level | Abstention | Multiple-level echo frames |
| --- | --- | --- | --- | --- | --- | --- | --- |
| development | P1-Frozen | OUTBOUND_CAUDAL | 1162 | 182 | 978 | 2 | 129 |
| development | P1-Frozen | RETURN_CRANIAL | 797 | 139 | 653 | 5 | 125 |
| development | P1-Multi-LOO | OUTBOUND_CAUDAL | 1162 | 358 | 779 | 25 | 129 |
| development | P1-Multi-LOO | RETURN_CRANIAL | 797 | 308 | 474 | 15 | 125 |
| validation | P1-Frozen | OUTBOUND_CAUDAL | 139 | 7 | 131 | 1 | 7 |
| validation | P1-Frozen | RETURN_CRANIAL | 67 | 10 | 57 | 0 | 0 |
| validation | P1-Multi | OUTBOUND_CAUDAL | 139 | 37 | 100 | 2 | 7 |
| validation | P1-Multi | RETURN_CRANIAL | 67 | 33 | 34 | 0 | 0 |

Validation failure flags in the lower-lumbar diagnostic may overlap within a landmark opportunity.

| Mechanism | Frozen | Multi | Evidence |
| --- | --- | --- | --- |
| MISSING_ANATOMICAL_REFERENCE | 0 | 0 | Anatomical coverage audit excludes unavailable or truncated masks |
| INSUFFICIENT_VISIBLE_DIRECTIONAL_COVERAGE | 19 | 19 | Fewer than two qualified echo frames per direction |
| WRONG_LEVEL | 0 | 2 | Dominant matched echo belongs to another vertebra |
| LONGITUDINAL_ERROR_OVER_10_MM | 0 | 3 | Emitted landmark is outside the historical distance criterion |
| ANATOMICAL_IDENTITY_UNRESOLVED | 0 | 6 | Insufficient or tied first-bone evidence for an emitted event |
| NO_SUPPORTED_EVENT | 0 | 0 | No eligible image-evidence event |
| ORDERED_PATH_UNRESOLVED | 1 | 1 | Candidate events exist without an accepted ordered path |
| SCORE_BELOW_ACCEPTANCE | 14 | 9 | At least one event rejected at the archived acceptance score |
| INSUFFICIENT_FORWARD_SUPPORT | 0 | 0 | At least one event lacks distinct forward frames |
| INSUFFICIENT_REVERSE_SUPPORT | 16 | 10 | At least one event lacks distinct reverse frames |
| EDGE_CLIPPED | 3 | 0 | An event interval reaches the evidence-map edge |

**Verdict.** The multi-anatomy model tied the frozen model on supported L4/L5 maps with an S1 anchor in the locked validation cohort, 0 versus 0 successes across 8 evaluated sweeps.

### 3.4 Reading it

- `analysis/summary.json` reports per-level precision and recall, wrong-level direction counts, 2/5/10 mm coverage, full-map errors, and patient-macro means.
- Motion coverage, reference eligibility, recognized level and distance error are tracked separately.
- Validation includes 5 incomplete sweeps. 19 of 24 S1/L4/L5 opportunities lack the required directional evidence. Initial pose and scheduled angle are preserved per sweep. Direction comparisons are descriptive because motion failures change the set of visible anatomy.
- The refit improved frame-level recognition on the validation single-level echo subset. The frame counts above preserve the eligible denominator for each direction. The spatial pipeline still abstained on five validation sweeps and returned no supported map.
- Compare the new longitudinal errors against the processed-mask centroids used in this cohort. The s0010 replay retains its original references and evaluator.
- This cohort provides development and two-patient validation evidence in assisted simulator acquisition. The scope is insufficient for a population or clinical claim.

### 3.5 Files

`analysis/summary.json`, `analysis/session_evaluation.json`, `analysis/development_leave_one_anatomy_out.json`, `analysis/models`, `analysis/predictions`.

## 4. Handoff — what does the map tell a later spatial query?

`workflows.multi_anatomy.stage1_handoff` exports the actor-only longitudinal representation. The offline evaluator compares the inferred boundary with vertebral extents and midpoint.

**Criterion.** Preserve the difference between observed image evidence, inferred position, and an unknown level. Use a bounded longitudinal query with explicit abstention and report measured coverage.

### 4.1 Method

A 1D map uses registered robot-base motion when at least 30 mm of executed sweep span and the handoff's residual checks are available. Landmark intervals reflect the supported event width and frozen coordinate offsets. The inferred boundary follows the midpoint of the L4/L5 intervals with the documented padding. The evaluator independently audits centroid separation, ambiguity-band coverage, shift sensitivity and frames containing both levels. The map neither identifies a complete bone surface nor assigns an L5 probability to an image pixel.

### 4.2 Setup

- Schema `PHASE1_HANDOFF_SCHEMA.json`, contract `PHASE1_HANDOFF_CONTRACT.md`, one receipt per session and arm in `analysis/predictions/`.
- Comparison on the same validation sweeps. Analysis job `54005952`, review job `54006026`, final rendering and file verification job `54010501`.
- The final verification rehashed 10 checkpoints, 100 actor seals and their score archives. It checked the patient split and the corresponding handoff payload identities and landmark order.

### 4.3 Results

| Arm | Registered sweeps | Inferred bands | Median band width mm | Bands contain reference midpoint | Frames with both first-bone levels | Frames with both echo-supported levels |
| --- | --- | --- | --- | --- | --- | --- |
| P1-Frozen | 0/8 | 0 | N/A | N/A | 122 | 2 |
| P1-Multi | 0/8 | 3 | 1.75 | 0/3 | 122 | 2 |

| Arm | Median estimated L4/L5 separation mm | Median reference longitudinal overlap mm | Separation survives 2 mm shift | 5 mm shift | 10 mm shift |
| --- | --- | --- | --- | --- | --- |
| P1-Frozen | N/A | 24.00 | N/A | N/A | N/A |
| P1-Multi | 32.39 | 24.00 | 3/3 | 1/3 | 0/3 |

**Verdict: interface and abstention verified.** Every emitted map in this campaign failed robot-base registration. On validation, the inferred bands missed the reference midpoint in all three emitted maps. The interface provides an auditable description of model evidence and refuses the robot-base query when registration fails.

### 4.4 Reading it

- A valid longitudinal interval can coexist with ultrasound evidence for both levels in the same image. A later model needs localized evidence to resolve that ambiguity.
- Development and validation errors include anatomy, motion, evidence, score and reconstruction effects. Preserve the original checkpoint until the combined criteria are established.
- Phase 2 M1, S2, A4, thresholds, annotations, and ranking remain outside this study.

### 4.5 Files

`review-final/longitudinal_bmode_and_evidence.png`, `review-final/validation_patch_level_confusion.png`, `review-final/per_patient_longitudinal_error.png`, `review-final/recognition_outcomes_with_offline_interfaces.png`, `review-final/phase1_handoff_and_offline_spatial_reference.png`, and decoded B-mode acquisition replays.

## Integration decision

Phase 2 integration is held. Neither model produced an anatomically supported L4/L5 map on validation, and the refit missed one historical s0010 S1 stop. First derive scan odometry and the calibrated contact origin from the same public robot-pose snapshot that produces each B-mode frame. Verify frame alignment and robot-base registration on development sweeps. Then check S1 anchor visibility and L4/L5 echo coverage in both directions before revising the learned model or reranking candidates. Keep this validation acquisition and scoring record locked.

## Evidence and reproduction

The campaign artifact root is `/blue/lampotan/share/vinhnguyen1/cssalt-sonogym/artifacts/multi-anatomy-stage1-generalization-20261203`. `REPRODUCE.md` lists the execution and replay commands. `slurm_accounting.psv` gives scheduler states, CPU time and memory. `FINAL_STATUS.json` records the full campaign status. Applied reference rules include TARGET-06, REF-02/03, OBS-01/03/05, VIEW-01/04, INFO-01/02/05, MET-01/06/07/08, DATA-01/03/04, CLAIM-01 and PACK-01. The original 10 mm archival metric and the new cohort's echo-supported metric are both preserved.
