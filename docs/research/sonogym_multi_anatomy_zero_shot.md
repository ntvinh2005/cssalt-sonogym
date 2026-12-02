# Multi-anatomy target-guided acquisition and frozen M1 zero-shot pilot

This pilot evaluated image-only M1 on fresh simulator B-mode from three TotalSegmentator v2.0.1 development anatomies. Privileged geometry drove offline acquisition planning and post-inference evaluation.

## Result

**Frozen M1 detected 2 of 19 target-supported frames and localized 1 within 2 mm. All three acquisitions fell short of the inherited dataset criteria.**

| Step | Measured | Criterion | Verdict |
|---|---|---|---|
| Reference and transforms | 125 original overlap points preserved, 38 archived labels reproduced | Exact reference and archived replay parity | Pass |
| Observability | 114 unique B-mode frames, 19 supported targets | Per subject, at least 15 positives and the inherited diversity checks | Insufficient on all three |
| Zero-shot perception | 2/19 detected, 4/73 supervised negatives accepted, 1/19 within 2 mm | Frozen confidence and extent, descriptive assessment | Limited transfer on observable cases |

Case `s0058` has no measurable positive-case recall. Clinical anatomical validation remains unestablished.

## 1. Reference integrity and acquisition — which reviewed regions are visible?

`workflows.multi_anatomy.zero_shot_prepare` audits each surface and freezes acquisition commands. `workflows.mbb_target_guided.capture` executes the commands and preserves every attempt.

**Criterion.** Preserve the sealed 113 core and 12 uncertain overlap points and the original uncertainty envelope. Reproduce the 38-image classifications. Apply the inherited count of 15 positives per subject and the separate diversity checks of at least ten positive pose groups, three orientation neighborhoods, and five direct positives across three pose groups.

### 1.0 Quantities

| Quantity | Project usage | Implementation |
|---|---|---|
| Pose group | Distinct achieved 6-DoF poses and distinct B-mode hashes | `mbb_observed_surface/localize.py`, `distinct_poses` |
| Plane neighborhood | Unsigned executed image plane normal | `mbb_target_guided/survey.py`, `orientation_group` |
| Retained target echo | Frozen visible/partially visible categories | `mbb_direct_target_learning/label_pilot.py`, `target_evidence` and `visibility` |

### 1.1 Method

- Coordinates are canonical native RAS millimeters. The reference is never snapped. The processed Volume exports L5 as label 27 and L4 as 28. It uses the checked 1.5 mm RAS affine and each subject's skin geometry and recorded patient-to-base transform.
- The reduced-pose survey checks the nominal central plane, field of view and first-bone ray hits at up to 1.5 mm from the core. Actual pose geometry is evaluated from saved native image planes and public executed poses. The frame correspondence tolerance is 0.0015 mm. The 0.75 mm central-plane window samples the discrete reference. Acoustic slice thickness was not estimated.
- Both render and replay use 200×150 at 0.5 mm per pixel and the frozen echo extractor with minimum relative echo 0.05, proximal contrast 0.02, distal contrast 0.05 and a two-pixel depth radius. Direct evidence requires at least three columns and at least 75% supported core-column fraction under the frozen visibility rule. Partial evidence uses the same column and echo rules. Uncertain and occluded evidence is masked from target supervision.
- Candidates span longitudinal, near-transverse and oblique views. The ranking combines section coverage, potential first-interface fraction, normalized first-hit columns and occlusion with weights 0.20, 0.55, 0.25 and −0.22. First-hit column normalization uses 16 columns. Planning separates poses by 3 mm or 3° and uses 15° plane-normal neighborhoods. Achieved pose groups reuse the historical 2 mm translation or 1° full rigid rotation criterion with different B-mode hashes. Neighborhood separation uses `acos(abs(n1 · n2)) ≥ 15°`.
- Offline contact bounds extend at most 45 mm rightward from the Phase 3.1 smoke workspace after checking each package's skin lookup coverage, with the Phase 2 yaw range of 1–3 radians. The original controller uses a 1 mm and 1° acquisition gate and up to 360 action steps per move. Fresh captures use patient-specific reset and initialization. The original s0010 Stage 1 context does not enter capture.

### 1.2 Setup

| Input | Recorded artifact |
|---|---|
| Code base | `a4301c9ab70583426aef9ac62d52d376dacb7659` |
| Reviewed annotation artifacts | `artifacts/multi-anatomy-annotation-20261202T044557Z/review-response-20261202T171016Z/` |
| Review manifest SHA-256 | `81717412cc94f1a19170e9c0856d2432f1830f31cfdc6b458e552ab2d490dca6` |
| Review point ledger SHA-256 | `8ad83506ca635bd34a78650851997dea1805d717e93f894ec60d27e9a4d7fc94` |
| Patient partition | `experiments/multi_anatomy/phase31_v201_split.json`, SHA-256 `a6086c4b148066846b3426547ed96ea1e15be615a24be09072fd453b66a6f59f` |
| Processed patient packages | `/blue/lampotan/share/vinhnguyen1/cssalt-sonogym-data/TotalSegmentator/v2.0.1-subset-10047263/sonogym-phase31` |
| Archived smoke | `artifacts/multi-anatomy-010738/resume-030921/expansion/smoke/` |
| Results root | `artifacts/multi-anatomy-zero-shot-180745/` |
| Scheduler | `anest-dept`, four CPU cores, serial jobs, one L4 for capture, 8–12 GiB requested |
| Campaign interval | 2026-12-02 18:07:45–19:37:45 UTC, capture cutoff 19:22:45 UTC |

The review artifacts were sealed independently of Git. `reference_and_geometry.json` records each reviewed source file, SHA-256, native affine, processed reference coordinates, verifier output and reference in reset robot-base coordinates. Source rows 13, 28 and 29 in `s0058` retain their original native indices and RAS coordinates in the uncertainty set. The original 27-point central selection is preserved in the review lineage.

The saved `SUBMIT.sh`, `SUBMIT_CONTINUATION.sh`, `SUBMIT_SCORE.sh` and `SUBMIT_FINAL_CHAIN.sh` record the actual Slurm submissions with full paths, cutoff, dependencies and resources. Use new output roots and deadlines for new acquisitions. Read-only replay of archived raw captures and sealed M1 predictions uses the following command.

```bash
study=/blue/lampotan/share/vinhnguyen1/cssalt-sonogym/artifacts/multi-anatomy-zero-shot-180745
bash "$study/REPRODUCE.sh" "$study/replay-new"
```

| Acquisition episode | s1082 attempted / valid | s1365 attempted / valid | s0058 attempted / valid |
|---|---:|---:|---:|
| Primary | 12 / 8 | 5 / 4 | 40 / 40 |
| Continuation | 2 / 0 | 46 / 46 | — |
| Conservative s1082 continuation | 20 / 16 | — | — |
| Total | 34 / 24 | 51 / 50 | 40 / 40 |

Seven tracking timeouts and four workspace guard stops account for all 11 attempted commands without retained images. The first continuation removed unattempted boundary commands within two axis indices or 3° of a limit. The conservative restart for `s1082` retained a larger x/z/yaw clearance of eight indices, five indices and 7°. Both continuations used only unattempted, previously ranked commands. Their frozen schedules and dispositions preserve original candidates that were never reached. The decision to run the conservative restart preceded M1 scoring. A workspace guard still stopped its final attempt. No safe pose, contact or image acceptance criteria were relaxed.

### 1.3 Results

| Anatomy | Core / uncertain overlap | Full uncertainty samples | Native / processed median, P95, maximum reference-to-surface (mm) | Outside processed L5 half-isosurface | Maximum actual base-plane residual (mm) |
|---|---:|---:|---:|---:|---:|
| s1082 | 51 / 4 | 812 | 0, 0, 0 / 0, 0, 0 | 0/51 | 0.000080 |
| s1365 | 38 / 2 | 691 | 0, 0, 0 / 0, 0, 0 | 0/38 | 0.000079 |
| s0058 | 24 / 6 | 549 | 0, 0, 0 / 0, 0, 0 | 0/24 | 0.000086 |

The median, P95 and maximum native-to-processed nearest-surface displacement at the reviewed core are 0 mm for each case. Measurement resolution is limited by the 1.5 mm CT and segmentation. Maximum achieved position and orientation errors were 1.000 mm (unrounded 0.999882 mm or lower) and 0.996° across retained frames. Archived observations reproduced exactly as 37 out-of-plane and one out-of-FOV.

| Funnel and dataset gates | s1082 | s1365 | s0058 |
|---|---:|---:|---:|
| Surveyed, statically feasible poses | 1,920 | 1,920 | 1,920 |
| Nominal central-plane intersection | 140 | 180 | 193 |
| Nominal intersection inside FOV | 110 | 154 | 0 |
| At least three potential target first-hit columns | 57 | 67 | 0 |
| Primary scheduled (target / controls) | 55 / 40 | 59 / 40 | 0 / 40 |
| Attempted commands | 34 | 51 | 40 |
| Executed with valid fresh B-mode | 24 | 50 | 40 |
| Achieved central-plane intersection | 13 | 29 | 0 |
| Achieved intersection inside FOV | 12 | 29 | 0 |
| Achieved at least three potential target first-hit columns | 7 | 18 | 0 |
| Direct / partial echo positives | 1 / 4 | 4 / 10 | 0 / 0 |
| Positive pose groups / plane neighborhoods | 5 / 2 | 14 / 3 | 0 / 0 |
| Direct positive pose groups | 1 | 4 | 0 |
| Positive fraction overall / conditional on intersection | 5/24 / 5/13 | 14/50 / 14/29 | 0/40 / — |
| Count gate / diversity gate | Fail / Fail | Fail / Fail | Fail / Fail |

**Verdict.** Geometry and archived replay pass. Each patient has `TARGETED_DATASET_OBSERVABILITY_INSUFFICIENT` under the inherited acquisition criteria. The nominal survey and achieved acquisition columns use different denominators because scoring includes planned controls and excludes commands that were never attempted.

### 1.4 Reading it

- `s1082` had many candidate planes within range. Workspace command clamps and tracking timeouts limited acquisition of those views, including across two logged restart attempts.
- `s1365` nearly cleared the count gate and passed the positive pose and plane-neighborhood counts. It lacked one direct positive and one total positive.
- In `s0058`, all 1,059 nominal projected in-plane core samples were 111.3–122.4 mm deep against a calibrated usable depth through 99.75 mm. The 40 acquired controls were out of plane. Positive-case observability and transfer are unresolved outside the surveyed settings.
- The finite survey and geometric projections describe this simulator setup. Fresh echo positives were confirmed only by applying the frozen evaluator to acquired B-mode.

### 1.5 Files

| File under the results root | Contents |
|---|---|
| `s*/reference_and_geometry.json`, `s*/reference.npz` | Reference coordinates, full uncertainty, native/processed correspondence and hashes |
| `s*/survey.json`, `s*/survey_summary.json` | All 5,760 geometric poses, static feasibility, ray evidence and dispositions |
| `s*/primary_manifest.json`, `s*/protocol.json` | Frozen primary command, seed and controller definitions |
| `s*/continuation/`, `s1082/conservative/` | Frozen pending-command subsets, receipts and safety exclusion decisions |
| `s*/capture/` and restart capture directories | Raw B-mode, actual executed poses and native image planes, all movement attempts |
| `final/historical_smoke_replay.json` | The 38 archived classifications and image hashes |
| `jobs.txt`, `slurm_accounting.psv`, `job-*/context/` | Slurm IDs, resource usage and launch environment |

## 2. Frozen M1 — how did detection and localization transfer?

`workflows.multi_anatomy.zero_shot_inference` runs M1 and seals predictions. `workflows.multi_anatomy.zero_shot_evaluate` scores seals against target evidence. `workflows.multi_anatomy.zero_shot_audit` checks ancestry, numerical parity and first-interface localization errors.

**Criterion.** Use the original M1 threshold of 0.6232048869132996 and candidate extent of at most 6 mm, and require sealed numerical parity with the earlier CPU inference. Compare observed errors and coverage descriptively. The original readiness verdict remains `NOT_READY`.

### 2.1 Method

- Raw image pixels are the only network input. CPU FP32, architecture, image normalization, heatmap component extraction and center are frozen. Public achieved pose enters 3D projection after inference. The labeler accesses privileged native arrays after checking the candidate and prediction hashes.
- Direct/partial positives and supervised out-of-plane/out-of-FOV negatives form the detection denominators. Occluded and uncertain frames stay in separate diagnostics. PR-AUC uses the existing average-precision calculation on the raw scores. Operating-point reports include detections and detections after the extent check. The macro average weights eligible subjects equally and reports the number of contributing subjects.
- 2D error is the nearest supported echo-pixel distance. 3D core and uncertainty errors use the nearest sampled point in each respective provisional region. Coverage within 2 or 5 mm divides retained and localized positives by all supported positives.

### 2.2 Setup

| Check | Input or run |
|---|---|
| M1 checkpoint | `artifacts/mbb-direct-target-training-064121/run-53623441/models/M1.pt` |
| M1 SHA-256 | `b7070702569154ec76d2e0cbbed6a65d246c330738fab5fd8413666cde5d41ff` |
| Frozen config | `artifacts/mbb-direct-target-training-064121/run-53623441/models/frozen.json` |
| Historical sealed CPU replay | Same 39 images, `artifacts/mbb-direct-target-training-064121/evaluation_verified/prospective` |
| Slurm | 53872848 prepare, 53872849 primary, 53873729 restart, 53873800 interim score, 53874450 conservative restart, 53874451 final score, 53874452 review, 53876106 revised 3D review |
| Compute | 12m29s allocated GPU time across three sessions on one L4 at a time, peak capture MaxRSS 6.55 GiB, no training |

Raw inference and score invocations are recorded in `hpg/jobs/multi_anatomy_zero_shot_score.sbatch` and the resolved launch arguments in `SUBMIT_SCORE.sh` and `SUBMIT_FINAL_CHAIN.sh`. The plot and actual acquisition-video invocation is in `hpg/jobs/multi_anatomy_zero_shot_review.sbatch`.

```bash
study=/blue/lampotan/share/vinhnguyen1/cssalt-sonogym/artifacts/multi-anatomy-zero-shot-180745
cd "$study/checkout"
root=/blue/lampotan/share/vinhnguyen1/cssalt-sonogym
runtime="${root}-runtime"
packages="${root}-data/TotalSegmentator/v2.0.1-subset-10047263/sonogym-phase31"
export PYTHONPATH="$PWD/source/spinal_surgery:$PWD/source/spinal_surgery/spinal_surgery/evaluation:$PWD/workflows/two_stage_navigation:$PWD"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
"$runtime/envs/sonogym/bin/python" -m workflows.multi_anatomy.zero_shot_audit \
  --study "$study" --results "$study/final" --packages "$packages" \
  --training "$root/artifacts/mbb-direct-target-training-064121" \
  --t4-manifest "$root/artifacts/perception-mixed-085519/boundary-52731568/fit/T4/training_manifest.json" \
  --parent-manifest "$runtime/outputs/unity_two_stage_transfer/s0010_sonoanatomy_segmentation_v9/52498821/training/l5_split_manifest.csv"
```

The 114 retained frames are unique by hash, with zero matches to the 38 replayed smoke images. The exact image hashes and documented IDs show no detected matches to 172 M1 fitting, 2,000 T4 pretraining or 666 parent L5 manifest rows. Phase 3.1 additionally checked source CT and segmentation fingerprints and earlier documented exposure. Cross-release aliases remain possible. The evaluation uses three development patients. The locked 8/2/2 split and reserved sets remain unchanged.

### 2.3 Results

| Metric | Historical s0010 (39 / 96 cohort) | s1082 | s1365 | s0058 |
|---|---:|---:|---:|---:|
| Surveyed poses in evaluated cohort | — / — | 1,920 | 1,920 | 1,920 |
| Attempted acquisitions | 40 / 96 | 34 | 51 | 40 |
| Valid images | 39 / 96 | 24 | 50 | 40 |
| Direct positives | 6 / 29 | 1 | 4 | 0 |
| Partial positives | 8 / 22 | 4 | 10 | 0 |
| Supervised negatives | 18 / 28 | 12 | 21 | 40 |
| Occluded, uncertain | 2, 5 / 4, 13 | 3, 4 | 5, 10 | 0, 0 |
| Distinct positive pose groups | — / — | 5 | 14 | 0 |
| Positive plane neighborhoods | — / — | 2 | 3 | 0 |
| PR-AUC | 0.946 / 0.9981 | 0.4722 | 0.5133 | — |
| Precision | 11/13 / 49/50 | — | 2/5 | 0/1 |
| Recall | 11/14 / 49/51 | 0/5 | 2/14 | — |
| F1 | 0.815 / 0.970 | 0.000 | 0.211 | — |
| False-positive rate | 2/18 / 1/28 | 0/12 | 3/21 | 1/40 |
| False negatives | 3 / 2 | 5 | 12 | 0 |
| Abstained, all categories | 22/39 / 41/96 | 24/24 | 43/50 | 39/40 |
| Median / P90 2D error on accepted positives (mm) | 0.419, — / —, — | — | 26.547, 47.353 (2 frames) | — |
| Median / P90 3D core distance on accepted positives (mm) | 0.334, 0.581 / 0.263, 0.617 | — | 24.248, 43.068 (2 frames) | — |
| Median / P90 3D uncertainty distance (mm) | 0.174, — / —, — | — | 22.379, 40.000 (2 frames) | — |
| Median / P90 accepted positive-region extent (mm) | 4.301, — / —, — | — | 3.906, 4.469 (2 frames) | — |
| Positive coverage within 2 mm | 11/14 / 49/51 | 0/5 | 1/14 | — |
| Positive coverage within 5 mm | 11/14 / 49/51 | 0/5 | 1/14 | — |

— denotes an unavailable historical quantity or an undefined denominator. The historical columns use the respective reported `s0010` settings and sampling.

| Frozen M1 stratified detections | s1082 | s1365 | s0058 | Pooled |
|---|---:|---:|---:|---:|
| Direct positives | 0/1 | 0/4 | — | 0/5 |
| Partial positives | 0/4 | 2/10 | — | 2/14 |
| Difficult supervised negatives | 0/10 | 3/16 | 1/29 | 4/55 |
| Out-of-plane | 0/11 | 3/21 | 1/40 | 4/72 |
| Out-of-FOV | 0/1 | — | — | 0/1 |
| Occluded (diagnostic) | 0/3 | 0/5 | — | 0/8 |
| Uncertain (diagnostic) | 0/4 | 2/10 | — | 2/14 |

| Metric | Patient macro (contributing subjects) | Pooled unique frames |
|---|---:|---:|
| PR-AUC | 0.4928 (2) | 0.3070 |
| Precision | 0.2000 (2) | 2/6 |
| Recall | 0.0714 (2) | 2/19 |
| F1 | 0.1053 (2) | 0.1600 |
| False-positive rate | 0.0560 (3) | 4/73 |
| Abstention | 0.9450 (3) | 106/114 |
| Coverage within 2 mm and within 5 mm | 0.0357 (2) | 1/19 at each band |

**Verdict.** The stage is evaluated. The operating-point misses establish weak transfer on these observable development images. Coverage and sampling preclude a patient-level robustness claim. All eight threshold detections also passed the size filter, including four supervised false detections and two uncertain detections.

### 2.4 Reading it

- Archived s0010 CPU replay reproduced all 39 scores, candidate centers, extents and heatmaps exactly. The checkpoint, threshold and A4 code matched the frozen references. The 21 focused regression tests passed. Model training and autonomous A4 execution were not performed.
- In `s1365`, the two detected partial positives are 0.722 mm and 47.773 mm from the provisional core. The distant center was 0.808 mm in the image from the first-visible L4 interface. Three of the seven detections had L4 as the same-column first visible interface within 1 mm in depth. An L4-associated displaced prediction can occur in a frame that contains supported L5 evidence elsewhere.
- All `s1082` supported positives were below threshold. In `s1365`, the two detected positives were oblique. In `s0058`, one out-of-plane negative triggered a detection with a 51.289 mm core distance. Full plane-family, orientation-neighborhood and within-case tissue path strata are in the per-case JSON.
- The median posterior tissue-path proxies across received frames are 42.25, 60.75 and 95.00 mm for `s1082`, `s1365` and `s0058`. They reflect first-bone ray depth in the derived geometry. The generic acoustic mapping, body reconstruction, different depth/orientations and observation enrichment all differ from the historical s0010 setting. These data do not resolve their individual contribution to the transfer gap.
- Before a multi-patient fit, establish repeatable probe positions for `s1082` and in-range target planes or a documented provider limitation for `s0058`, then collect patient-balanced supported positives and competing-bone controls in development. Preserve uncertainty masks and run evaluation by patient with the existing locked partitions.

### 2.5 Files

| File under the results root | Contents |
|---|---|
| `final/dataset_manifest.json` | Complete 114-frame development ledger, native and public paths, pose groups and masks |
| Per-episode `inference/prediction_seal.json`, `M1.npz`, `candidates.json` | Raw frozen scores, heatmaps, candidate regions, projection and hashes |
| Per-episode `evaluation/labels.npz`, `frames.csv` | B-mode, geometry, target and visible-evidence masks, valid loss mask, uncertainty, native plane basis and robot-base projection |
| `final/s*/scored_frames.csv`, `final/s*/case_results.json` | Complete per-frame labels, dispositions and stratified metrics |
| `final/zero_shot_results.json`, `final/integrity_and_error_audit.json` | Pooled and macro results, preprocessing parity, achieved calibration checks and competing interfaces |
| `final/figures/` and `final/visual_verification.json` | Scaled four-anatomy comparison, CT and processed geometry, trajectories, success and failure examples, positive contact sheets and three verified MP4s |
