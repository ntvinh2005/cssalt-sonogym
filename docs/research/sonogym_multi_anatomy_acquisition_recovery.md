# Multi-anatomy acquisition recovery

This continuation collects additional standard-depth development data on s1082 and s1365 and evaluates native deeper imaging on s0058. It retains the Phase 3.2 references, Phase 3.3 labels and the frozen image-only M1.

## Result

**Standard-depth acquisition passed the inherited per-patient gate on s1082 and s1365, yielding 343 cumulative images and 96 target-supported positives. A native 140 mm diagnostic covered the s0058 target geometrically and found zero supported echoes.**

| Step | Criterion and measured result | Verdict |
|---|---|---|
| s1082 recovery | 109/120 valid acquisitions, 45 cumulative positives in 45 pose groups, eight plane neighborhoods | Pass |
| s1365 expansion | 120/120 valid acquisitions, 51 cumulative positives in 51 pose groups, eight plane neighborhoods | Pass |
| s0058 deeper field | 24/24 valid native deeper images, 19/24 in FOV, 17 occluded, two uncertain, zero supported | Capture and calibration pass, target evidence insufficient |
| Frozen M1 | 7/77 new supported positives detected, 0/77 localized within 5 mm | Limited cross-anatomy localization |

Eight initial Slurm jobs and one final visual check ran serially within the campaign. Capture used one NVIDIA L4 at a time for 20m14s of allocated job time. Maximum recorded capture RSS was 6.62 GiB. The labeled inventory is suitable for a bounded standard-depth fitting pilot on the observable development anatomies. No model was fit.

## 1. Standard-depth capture — can reachable target views be recovered?

Run `workflows.multi_anatomy.acquisition_recovery` to freeze plans and `workflows.mbb_target_guided.capture` to execute them.

**Criterion.** The existing acquisition gate requires 15 supported positives, ten positive pose groups, three plane-orientation neighborhoods and five direct positives across three pose groups, separately on each patient. Each retained movement must pass 1 mm translation and 1° orientation along with the existing integrity checks. The additional budget is 120 new valid frames per subject.

### 1.1 Method

- Frozen Phase 3.3 candidate surveys and attempt ledgers define excluded commands and previous samples. Local geometry refinement uses offsets of −1, 0 and 1 surface indices along each axis and −0.12, −0.06, 0, 0.06 and 0.12 radians around already surveyed first-hit candidate commands. Baseline command IDs are preserved. New commands must remain inside the existing workspace.
- For selection, nominal pose separation is 3 mm or 3°, plus historical reduced-command separation. The original positive and control ranking uses physical first-hit geometry with the original thresholds, with explicit competing L4 and near-miss controls. Exact attempted waypoints are excluded. The achieved pose audit uses the original 2 mm or 1° distinctness rule and different B-mode hashes. Plane grouping uses unsigned normals and 15° neighborhoods.
- s1365 keeps the previously working controller, reset and inner margin of two surface indices and 3°. Three short episodes retain 84 geometry-target commands and 36 selected controls. L4 competition is selected by the offline nominal first-visible label map before M1 inference.
- s1082 uses a four-index x margin, three-index z margin and 5° orientation margin. The five bounded routes separate large orientation changes across reset episodes. Within an episode the same controller translates at the current yaw in stages of at most 8 mm, then rotates at the target location using stages of at most 0.15 radians. Acceptance requires the same guards and precision, including after all stages.
- The previous s1082 ledgers show seven timeouts and three guard stops. Median inter-waypoint requested translation was 5.17 mm for valid captures, 12.94 mm for timeouts and 30.22 mm for guard stops. Two timeouts approached the same intermediate rotation from the reset neighborhood. One guard was on the exact lower z command limit, one was at the upper x command limit for an interior waypoint, and one was on the lower z limit while rotating at the prior achieved x/z. Contact proxies and command mapping were still valid in all three guard records. This supports a transition and command-saturation problem. Static reachability of an endpoint does not establish closed-loop convergence.

### 1.2 Setup

| Input | Identity |
|---|---|
| Base | `f1beae67a11b0fcef5253c19afca7aaa02e933d4` |
| Previous 114-frame cohort | `artifacts/multi-anatomy-zero-shot-180745/final/dataset_manifest.json` |
| Reviewed reference lineage | `artifacts/multi-anatomy-annotation-20261202T044557Z/review-response-20261202T171016Z` |
| Patient split | `experiments/multi_anatomy/phase31_v201_split.json` |
| Standard capture jobs | 53879805 preparation, 53879806 s1365, 53879807 s1082 |
| Standard seed ranges | 2026123401–2026123403 and 2026123411–2026123415 |
| Slurm resources | `anest-dept`, four CPU cores, up to one L4, 8 GiB for preparation and 12 GiB for acquisition/evaluation, serialized |
| Campaign interval | 2026-12-02 19:02:36–21:02:36 UTC, acquisition cutoff 20:47:36 UTC |
| Artifact root | `/blue/lampotan/share/vinhnguyen1/cssalt-sonogym/artifacts/multi-anatomy-acquisition-recovery-190236` |

The preparation and capture jobs use the following committed entry points. For a new execution set `run` to an empty destination and `cutoff` to a new approved POSIX timestamp. Wait for preparation before submitting either capture. Run the subject submissions serially to preserve the allocation limit.

```bash
bash "$study/REPRODUCE.sh" prepare "$run" "$cutoff"
bash "$study/REPRODUCE.sh" capture "$run" "$cutoff" s1365
bash "$study/REPRODUCE.sh" capture "$run" "$cutoff" s1082
```

| New standard-depth attempts | s1082 | s1365 |
|---|---:|---:|
| Frozen and attempted commands | 120/120 | 120/120 |
| Valid unique images | 109/120 | 120/120 |
| Tracking timeouts | 11/120 | 0/120 |
| Workspace guard stops | 0/120 | 0/120 |
| Exact new frame duplicates | 0 | 0 |

### 1.3 Results

| Cumulative standard-depth observation | s1082 before / after | s1365 before / after | s0058 before / after |
|---|---:|---:|---:|
| Valid unique B-mode images | 24 / 133 | 50 / 170 | 40 / 40 |
| Direct positives | 1 / 7 | 4 / 24 | 0 / 0 |
| Partial positives | 4 / 38 | 10 / 27 | 0 / 0 |
| Supervised negatives | 12 / 45 | 21 / 58 | 40 / 40 |
| Excluded from direct target loss | 7 / 43 | 15 / 61 | 0 / 0 |
| Positive pose groups | 5 / 45 | 14 / 51 | 0 / 0 |
| Positive plane neighborhoods | 2 / 8 | 3 / 8 | 0 / 0 |
| Direct positive pose groups | 1 / 7 | 4 / 24 | 0 / 0 |
| Motion failures, cumulative | 10 / 21 | 1 / 1 | 0 / 0 |
| Wrong-level M1 detections, cumulative | 0 / 1 | 4 / 9 | 0 / 0 |
| Acquisition readiness | Insufficient / Pass | Insufficient / Pass | Insufficient / Insufficient |

**Verdict.** s1082 and s1365 clear every per-patient gate and reach 45 and 51 positive images. s0058 stays in the standard-depth pool as a negative-control patient. It has no positive standard-depth supervision.

### 1.4 Reading it

- The s1082 valid capture fraction changed from 24/34 (70.6%) to 109/120 (90.8%). Every planned new route finished. Eleven tracking timeouts remain. The earlier sequence had three guard stops across 34 attempted trajectories, including interior waypoints.
- The refined geometry evaluated 1,125 new candidate views on s1082 and 1,601 on s1365. There were 434 and 499 eligible refined or original commands with at least three expected target first-hit columns. Geometry and successful movement still leave substantial uncertainty about actual echoes.
- New positive yield is 40/109 (36.7%) for s1082 and 37/120 (30.8%) for s1365. Replaying all valid observations produces one close pose pair within 2 mm and 1° on each standard capture patient. Both pairs are within single sessions. Zero exact images repeat.
- On s1365 the new cohort contains 31 difficult supervised negatives and 32 target-supported positives with prominent L4. The broader first-interface count detects prominent L4 and L5 together in 101/120 new views. The positives with competing L4 remain positive supervision.

### 1.5 Files

| File | Contents |
|---|---|
| `s1082/plan.json`, `s1365/plan.json` | Earlier failure audit, refinement settings and episode ledger |
| `s*/episode-*/primary_manifest.json`, `protocol.json` | Sealed commands, seed and geometry |
| `s*/episode-*/capture/attempts.jsonl`, `capture_summary.json` | All started and failed attempts with terminal dispositions |
| Per-episode `capture/public`, `capture/privileged`, `capture/camera` | Raw B-mode, achieved public pose, native lattice, and actual camera capture |
| `results/figures/*-motion.{json,png}` | Command versus achieved pose, timeout, and guard evidence |

## 2. Native depth diagnostic — is the s0058 target within reach of the renderer?

Run `workflows.multi_anatomy.depth_recovery` to replay the geometry survey with extra native rows and classify actual deeper B-mode.

**Criterion.** Preserve the standard pixel pitch, coordinate origin, tissue mapping and reference. Diagnose visibility with the unchanged first-visible and echo rules. Measure the calibration residual and assess target support on the acquired frames.

### 2.1 Method

- The standard field has 200×150 samples, 0.5 mm per sample and last row center at 99.5 mm. The last usable half-pixel edge is 99.75 mm. The existing 133 mm end-effector-to-image-origin geometry is retained. The nominal probe-to-surface offset is 130 mm, putting the projected first row 3 mm from that nominal surface along the image axis.
- The diagnostic configuration requests 280×150 native samples at the same 0.5 mm pitch and the same width and origin. The shared rows are compared in physical RAS millimeters over the original 1,920 commands. The convolutional acoustic parameters and the patient placement are identical.
- The original visibility and loss masks are applied on the actual image lattice. The standard-depth seal remains independent. M1 is evaluated only on the standard-depth data.

### 2.2 Setup

| Input | Identity |
|---|---|
| Diagnostic jobs | 53880304 geometry, 53880305 capture, 53880307 label |
| Development seed | 2026123431 and 2026123432 if two episodes are selected |
| Alternative image configuration | `s0058-depth/episode-*/guidance.yaml`, `protocol.json` |
| Frozen evidence rules | Phase 2 criteria in `mbb_direct_target_learning_v1.json` and `mbb_direct_sonographic_v2.json` |

```bash
bash "$study/REPRODUCE.sh" geometry "$run" "$cutoff"
bash "$study/REPRODUCE.sh" capture "$run" "$cutoff" s0058-depth
bash "$study/REPRODUCE.sh" depth "$run" "$cutoff"
```

| Acquisition accounting | 100 mm archived standard | 140 mm new diagnostic |
|---|---:|---:|
| Planned and attempted | 40 / 40 previously acquired | 24 / 24 |
| Valid native B-mode | 40 / 40 | 24 / 24 |
| Caller motion timeout or guard stop | 0 | 0 |
| Samples per image | 200 × 150 | 280 × 150 |

### 2.3 Results

| Observability | 100 mm baseline | 140 mm depth diagnostic |
|---|---:|---:|
| Nominal surveyed poses | 1,920 | 1,920 |
| Core intersects nominal plane | 193 | 193 |
| Core intersects nominal field of view | 0 | 184 |
| Nominal poses with at least three first-visible target columns | 0 | 0 |
| Achieved valid images containing an in-FOV core projection | 0/40 | 19/24 |
| Out-of-plane images | 40/40 | 5/24 |
| Occluded images | 0/40 | 17/24 |
| Uncertain images | 0/40 | 2/24 |
| Target-supported images | 0/40 | 0/24 |

**Verdict.** The standard depth limitation and native 140 mm configuration are verified. The extended field of view addresses geometric coverage. Among 19 in-FOV acquisitions, proximal bone occlusion accounts for 17 and the remaining two are uncertain under the unchanged visibility rules. There is no supported target evidence in the surveyed and executed diagnostic cohort.

### 2.4 Reading it

- The 1,059 in-plane nominal core samples lay 111.31–122.38 mm from the first sampled row, beyond the 99.75 mm standard edge. In actual deeper acquisitions, every projected core pixel was at 112.0–117.5 mm. This comes from the saved native lattice and the original RAS reference.
- The common-grid survey residual is 2.28 × 10⁻¹³ mm. On actual deeper acquisitions, the maximum native affine lattice fit residual is 0.0000352 mm and the maximum public-to-native base calibration error is 0.0000736 mm. These check coordinate agreement.
- In the extended survey, 175 of 184 in-FOV poses have proximal blocks in every projected core column. The other nine have a single potentially corresponding first-visible column. Only two of the 24 actual deeper views have even one potentially corresponding column and neither has a qualified target echo.
- The depth diagnostic stays in a separate dataset. It supports testing future model handling of geometric coverage and occlusion. It establishes no new positive training supervision for s0058.
- The initial depth summary recorded zero scheduled commands after route ordering emptied its temporary lists. The two sealed 12-command schedules were used as intended and both completed. The original summary is retained and the reported counts are taken from the sealed schedules.

### 2.5 Files

| File | Contents |
|---|---|
| `s0058-depth/depth_geometry.json`, `survey.json` | Nominal standard and deeper visibility with common-grid check |
| `s0058-depth/depth_dataset.json`, per-episode `labels.npz` | Separate diagnostic ledger and native mask arrays |
| `results/figures/s0058-depth-envelope.png` | Reviewed core depth relative to FOV |

## 3. Frozen M1 and cumulative data — what evidence is ready for a fitting pilot?

Run `workflows.multi_anatomy.zero_shot_inference` with public inputs, seal M1, then run `workflows.multi_anatomy.recovery_dataset` for labeling and cumulative scoring.

**Criterion.** Hold the M1 threshold at 0.6232048869132996 and apply the original 6 mm extent filter. Report perception and localization descriptively. Reuse the acquisition gate separately for each anatomy and assess adequacy for training using actual case diversity and positive support.

### 3.1 Method

- Every valid new standard-depth image receives sealed CPU M1 inference. The neural network receives image pixels. The public achieved pose and calibrated projection are used after inference. The anatomical evaluator then joins independently recorded image and pose ledgers with the seal.
- The 114 baseline images remain in the standard-depth manifest with their original labels and predictions. The combined manifest deducts exact duplicates, uses executed-pose groups and audits pairs within both 2 mm and 1° by patient. Frozen source paths and mask/checksum provenance are retained. Smoke frames and deeper data have separate ledgers.
- The wrong-level diagnosis flags a threshold detection within 1 mm in the image of a first-visible L4 interface with 3D center more than 5 mm from the intended L5 core. This is a diagnostic proximity measure. Positive image labels remain positive when prediction centers are wrong. The target-positive with prominent L4 count retains positive frames with at least 20 first-visible L4 columns.
- Detection denominators include supported positives and supervised negatives. Occluded and uncertain images are separate diagnostics. Error quantiles are conditional on accepted positive images, and coverage divides localized accepted positives by all supported positives. The original preprocessing and size-filter output both remain available.

### 3.2 Setup

| Input | Identity |
|---|---|
| Frozen M1 SHA-256 | `b7070702569154ec76d2e0cbbed6a65d246c330738fab5fd8413666cde5d41ff` |
| Training artifact | `artifacts/mbb-direct-target-training-064121/run-53623441/models/` |
| Frozen patient split | SHA-256 `a6086c4b148066846b3426547ed96ea1e15be615a24be09072fd453b66a6f59f` |
| Jobs | 53880301 standard score, 53880654 review, 53884243 final visual check |

```bash
bash "$study/REPRODUCE.sh" standard "$run" "$cutoff"
bash "$study/REPRODUCE.sh" review "$run" "$cutoff"
```

| New standard frames | s1082 | s1365 | Pooled |
|---|---:|---:|---:|
| Inference and labeling verified | 109 | 120 | 229 |
| Supported positive (direct / partial) | 40 (6 / 34) | 37 (20 / 17) | 77 (26 / 51) |
| Supervised negative | 33 | 37 | 70 |
| Occluded / uncertain | 6 / 30 | 13 / 33 | 19 / 63 |

### 3.3 Results

| Frozen M1 | s1082 new / cumulative | s1365 new / cumulative | s0058 standard cumulative | Pooled new / cumulative |
|---|---:|---:|---:|---:|
| PR-AUC | 0.657 / 0.628 | 0.551 / 0.533 | — | 0.612 / 0.465 |
| Precision | 6/8 / 6/8 | 1/1 / 3/6 | 0/1 | 7/9 / 9/15 |
| Recall | 6/40 / 6/45 | 1/37 / 3/51 | — | 7/77 / 9/96 |
| Supervised FPR | 2/33 / 2/45 | 0/37 / 3/58 | 1/40 | 2/70 / 6/143 |
| Direct-positive detection | 0/6 / 0/7 | 1/20 / 1/24 | — | 1/26 / 1/31 |
| Partial-positive detection | 6/34 / 6/38 | 0/17 / 2/27 | — | 6/51 / 8/65 |
| Difficult supervised-negative acceptance | 2/29 / 2/39 | 0/31 / 3/47 | 1/29 | 2/60 / 6/115 |
| Occluded diagnostic acceptance | 0/6 / 0/9 | 1/13 / 1/18 | — | 1/19 / 1/27 |
| Uncertain diagnostic acceptance | 3/30 / 3/34 | 3/33 / 5/43 | — | 6/63 / 8/77 |
| Median / P90 2D error (mm) | 13.40, 31.81 / 13.40, 31.81 | 24.51, 24.51 / 24.51, 46.95 | — | 13.50, 34.55 / 13.50, 50.19 |
| Median / P90 3D error (mm) | 8.90, 25.47 / 8.90, 25.47 | 20.46, 20.46 / 20.46, 42.31 | — | 9.60, 28.78 / 9.60, 42.56 |
| Positive coverage within 2 mm | 0/40 / 0/45 | 0/37 / 1/51 | — | 0/77 / 1/96 |
| Positive coverage within 5 mm | 0/40 / 0/45 | 0/37 / 1/51 | — | 0/77 / 1/96 |

The original 6 mm extent filter made zero additional rejections (16/16 new and 24/24 cumulative threshold detections passed). Statistics of displacement conditioned on accepted positives use 7 new and 9 cumulative cases. Cumulative target supervision contains 96 positives and 143 supervised negatives. The remaining 104 images retain excluded target loss masks.

**Verdict.** The dataset is ready for a bounded standard-depth fitting pilot using the two newly observable development subjects. Frozen M1 continues to show poor localization on positive observations, with zero of the 77 new positive views localized within 5 mm.

### 3.4 Reading it

- The new s1365 direct positive accepted by M1 was 20.46 mm from the reference and near first-visible L4. The original 47.77 mm example remains present with its partial-positive label. Across the cumulative s1365 cohort, nine detections meet the L4 proximity and L5 displacement diagnostic, including positive, occluded, uncertain and supervised-negative images.
- Use patient-balanced sampling in a future fitting pilot. Retain all supported-positive masks and weight difficult supervised controls, while retaining target loss exclusion for occluded and uncertain images. Include training losses that penalize confident activations on competing interfaces within a positive frame, without changing the target-positive record.
- Freeze patient-level selection and use existing s0010 as disclosed historical training anatomy if needed. Keep s0058 standard images as development controls. A meaningful cross-anatomy claim will need independently reviewed positive examples on untouched validation and reserved-test patients under a separately authorized protocol. The five additional development anatomies remain outside the labeled pool.
- Test strong pose-based checks only as future diagnostics. Track per-patient recall, 2/5 mm unconditional coverage, wrong-level rate and difficult-negative false positives. Clinical target validation is unestablished.

### 3.5 Files

| File | Contents |
|---|---|
| `results/dataset_manifest.json` | Cumulative standard-depth development inventory and provenance |
| `results/recovery_results.json` and `results/s*/scored_frames.csv` | Per-subject, new-only, cumulative and diagnostic metrics |
| `s*/episode-*/inference/prediction_seal.json`, `M1.npz`, `candidates.json` | Frozen recorded inference including heatmaps and size decisions |
| `s*/episode-*/evaluation/labels.npz`, `frames.csv` | Evaluator projections and frozen masks with each standard-depth capture |
| `results/figures/s1365-L4-confusion.png` | Actual images, M1 and the offline level diagnostic |
| `results/visual_verification.json`, `results/figures/` | Decoded camera and B-mode videos, overlays, motion and visual comparisons |
| `frozen_integrity.json`, `slurm_accounting.psv`, `FINAL_STATUS.txt` | Baseline/model receipts, resource accounting and final status |
