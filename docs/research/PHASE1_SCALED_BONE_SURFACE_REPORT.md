# Phase 1 Model A scaling across development anatomies

This campaign tests the same B-mode surface detector on additional development anatomies. Each R5 checkpoint holds out one whole anatomy, including every session from that anatomy. Clinical validation is NOT_ESTABLISHED.

## Result

**R5 reduced macro fused outliers from 13.7% to 3.3% and increased fixed R2 coverage from 94.7% to 98.4% across 9 matched anatomies.** All 18 frozen evaluations on new anatomies were sealed before expanded fitting. Outliers fell and coverage increased together in 9/9 cases.

## 1. Guarded raster acquisition — which stations were reached?

**Criterion.** Preserve a common 84 × 180 mm Home-relative rectangle, 6 mm lane spacing, 3 mm longitudinal sampling, 15 lanes and 915 planned samples. Record states for each missed station. Preserve synchronized image and robot pose, calibration, contact and the mechanical envelope.

### 1.1 Method

The existing converted package sets Home from its initialization bounds. The posterior surface and normal arrays define static contact support. The command controller uses reduced-position feedback inside the simulator. These inherited setup and transit components are anatomy-assisted. No vertebral identities or coordinates select the rectangle, planned stations, or transit.

Rerouting uses four-neighbor search over the existing static contact mask with a maximum of 32 extra native lattice steps beyond Manhattan distance. Long routes are broken into existing native waypoint segments. Before each segment, check support from the current realized pose. Enforce native collision/contact, convergence and command-integrity checks and the original action budgets. In the s1082 repeat, attempt stations within four indices of the mechanical bounds after the remaining raster stations. Each of the original 915 stations keeps its original ID and position.

### 1.2 Setup

Use the new experimental worktree and pinned runtime. The raster schedule and controller entry points are unchanged except for the optional detour and recovery schedule.

```bash
project=/blue/lampotan/share/vinhnguyen1/cssalt-sonogym
runtime="$project-runtime"
study="$project/artifacts/stage1-scaled-bone-surface-20261204"
original="$project/artifacts/stage1-multilane-partial-reconstruction-20261203"
r4="$project/artifacts/stage1-learned-bone-surface-20261203"
packages="$project-data/TotalSegmentator/v2.0.1-subset-10047263/sonogym-phase31"
cd "$study/checkout"

sbatch --job-name=sg-scale-plan --cpus-per-task=2 --mem=6G --time=00:08:00 \
  hpg/jobs/multi_anatomy_stage1_cpu.sbatch "$runtime" \
  -m workflows.multi_anatomy.stage1_multilane_plan "$packages" \
  "$runtime/assets/data/HumanModels/selected_dataset_stl/s0010" "$study/prepared" \
  --protocol experiments/multi_anatomy/stage1_scaled_surface/raster.json

stop=$(date -d '2026-12-04 02:55:00 -0500' +%s)
sbatch --time=00:25:00 --dependency="afterok:$plan_job" hpg/jobs/stage1_scaled_capture.sbatch \
  "$project/.sonogym.env" "$study" "$packages" "$stop" s1082 s0878 s0461 s1361
sbatch --time=00:23:00 --dependency="afterany:$first_capture_job" hpg/jobs/stage1_scaled_capture.sbatch \
  "$project/.sonogym.env" "$study" "$packages" "$stop" s0058 s1391 s1336
```

Replace the dated stop and artifact directory for a repeat. CPU plan job 54115116 preceded GPU jobs 54115410 and 54115418. The four-CPU allocation limit made the capture jobs serial. Each capture job used one L4 and requested 10 GiB of RAM.

### 1.3 Results

| Session | Valid images / 915 | Complete lanes / 15 | Observed lanes / 15 | Mechanical exclusions | Static transit rejections | Motion nonconvergence | Lane cap |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| s0010 | 915 | 15 | 15 | 0 | 0 | 0 | 0 |
| s1082 | 338 | 0 | 7 | 45 | 520 | 12 | 0 |
| s1365 | 648 | 8 | 11 | 0 | 243 | 9 | 15 |
| s0058 | 889 | 0 | 15 | 0 | 0 | 26 | 0 |
| s0461 | 905 | 8 | 15 | 0 | 0 | 10 | 0 |
| s0878 | 882 | 2 | 15 | 0 | 0 | 33 | 0 |
| s1082 recovery | 685 | 0 | 14 | 45 | 167 | 18 | 0 |
| s1336 | 829 | 6 | 14 | 0 | 0 | 29 | 57 |
| s1361 | 910 | 11 | 15 | 0 | 0 | 5 | 0 |
| s1391 | 542 | 0 | 11 | 0 | 303 | 51 | 19 |

**Verdict.** All six new anatomy acquisitions and the separate s1082 repeat saved valid synchronized rasters. The study includes 7,543 raster frames, 5,642 newly acquired and 1,901 archived. Preflights and Home baseline frames are outside these totals.

### 1.4 Reading it

In the archived s1082 session, the validated waypoint at native command index [170, 3] finished at realized index [168.64, 0.148]. The latter falls outside the static mask, which starts at longitudinal index 1. The following 520 static rejections include the resulting inability to dispatch another guarded route. Mechanical exclusions and attempted-motion nonconvergence are separate failure classes. The repeat doubled valid frames from 338 to 685 and observed lanes from seven to 14. Static transit rejections fell from 520 to 167, while 45 mechanical exclusions remained. Both sessions had zero fully completed lanes. All 167 repeat static rejections had starts outside static support, and the contact-only detour dispatched no route for those starts. The improvement followed the reordered waypoint schedule. The experiments cannot isolate the schedule from other session-to-session variation. s1391 had a separate incomplete raster with 303 static transit rejections and 542 valid frames.

### 1.5 Files

`prepared/schedule`, `acquisitions/*/raster_commands.jsonl`, `acquisitions/*/summary.json`, and `acquisition.json`. Public synchronized poses and image hashes remain in `acquisitions/*/public/frames.jsonl`.

## 2. Matched R4 and R5 evaluation — does scaling improve observed geometry?

**Criterion.** Finish and seal all available eligible frozen R4 evaluations before fitting R5. Preserve the original flags, thresholds, frames and R2 denominators for each matched comparison. Compare outliers, coverage and image-column precision and recall without selecting a checkpoint on the evaluation sessions.

### 2.1 Method

- The archived R1/R2 correspondence defines positive supervision only for unique qualified echoes within 1.5 mm of the first bone interface in the same ray. A full in-bounds no-bone ray supplies NONE; all other columns are ignored.
- Fitting, checkpoint selection and calibration use separated lateral lane blocks from training-side anatomies, with neighboring lane buffers and a minimum 6 mm image-origin gap between fitting and held blocks. s1082's sessions share one lane assignment. Exact duplicate image hashes are buffered. Repeated waypoint IDs across s1082 sessions are retained for acquisition and evaluation and buffered for fitting, selection and calibration.
- Model A uses the same complete B-mode input, per-image percentile normalization, 23,570-parameter U-Net, depth-plus-NONE column softmax, hard depth targets, masked categorical cross-entropy, AdamW, 18 epochs and batch 16. The training-side checkpoint and threshold rules are those of R4, with separate selection and calibration lanes. Training is frame-weighted as in R4.
- A nearby echo counts as matched if the accepted depth is within 2 mm in the same supervised positive column. Wrong depth counts both as a false detection and a missed positive. IGNORE acceptance is disclosed separately. Outliers are points more than 5 mm from the nearest acoustic bone surface. R2 coverage counts the share of frozen 1.5 mm fused echo-supported samples within 2 mm of a reconstruction. Whole-CT uses deduplicated sampled S1/L5/L4 surfaces and a separate denominator.
- All three original checkpoints are eligible on each new anatomy. Report their distribution and take the per-anatomy mean for the paired comparison. For the original three anatomies use each original held-out checkpoint. Use the original s1082 session for the nine-anatomy macro, and report the recovery session separately. R4 inference uses its original frozen threshold for each checkpoint.
- The reference is medical-technical v1.0 SHA-256 `fb402b21569c04a0b0ec868a81104d9a87378f9cde9d9b509aebda16a736ea71`, applying REF-03, OBS-01/02/03/05/06, INFO-01/04/05, MET-01/05/06/07, and DATA-01/03/04/06/07. All anatomy, segmentation and CT evidence stays in supervision or evaluator inputs. Projection uses public snapshots after B-mode inference.

### 2.2 Setup

```bash
sbatch --cpus-per-task=4 --mem=8G --time=00:14:00 --dependency="afterany:$last_capture_job" \
  hpg/jobs/multi_anatomy_stage1_cpu.sbatch "$runtime" \
  -m workflows.multi_anatomy.stage1_scaled_surface prepare "$study" "$original"
train_stop=$(date -d '2026-12-04 03:32:00 -0500' +%s)
sbatch --dependency="afterok:$prepare_job" hpg/jobs/stage1_scaled_train.sbatch \
  "$runtime" "$study" "$r4" "$train_stop"
sbatch --cpus-per-task=2 --mem=7G --time=00:12:00 --dependency="afterany:$train_job" \
  hpg/jobs/multi_anatomy_stage1_cpu.sbatch "$runtime" \
  -m workflows.multi_anatomy.stage1_scaled_review "$study"
```

CPU preparation job 54115573 completed. GPU job 54116168 ended during frozen inference with SIGBUS while populating a memory-mapped probability file. The partial output was preserved separately. Inference was resumed using a regular array and sequential writes, with previously finalized results reused. GPU continuation 54117231 produced all nine scored folds with one L4 and four CPUs in 12 min 46 s, including the frozen evaluations it ran. CPU review 54117232 produced the final viewer and gallery. A provisional CPU review ran as 54116522. All 13 regression tests passed. The resolved protocol and dataset digests are sealed in the campaign directory.

The dataset has 7,543 unique image hashes and 1,131,450 columns. Of these, 657,887 are positive, 332,909 are NONE, and 140,654 are ignored. The 256 repeated s1082 waypoint frames remain available for comparison and are excluded from fitting, selection and calibration. Per-fold fitting uses 3,592–3,918 frames. The fitting contribution ranges from 223 frames on s1391 to 549 on s0010 when those anatomies are on the training side.

| Session | Positive / NONE / ignored columns | Fit / select / calibrate / buffer frames |
| --- | --- | --- |
| s0010 | 76,360 / 48,518 / 12,372 | 549 / 122 / 122 / 122 |
| s0058 | 54,867 / 55,442 / 23,041 | 531 / 119 / 120 / 119 |
| s0461 | 80,199 / 46,245 / 9,306 | 543 / 120 / 122 / 120 |
| s0878 | 75,016 / 42,626 / 14,658 | 531 / 114 / 117 / 120 |
| s1082 | 25,150 / 13,845 / 11,705 | 172 / 110 / 0 / 56 |
| s1082_recovery | 60,600 / 16,671 / 25,479 | 268 / 3 / 103 / 311 |
| s1336 | 70,130 / 44,843 / 9,377 | 473 / 122 / 116 / 118 |
| s1361 | 85,239 / 36,887 / 14,374 | 546 / 121 / 121 / 122 |
| s1365 | 72,041 / 13,886 / 11,273 | 305 / 102 / 119 / 122 |
| s1391 | 58,285 / 13,946 / 9,069 | 223 / 113 / 109 / 97 |

### 2.3 Results

| Frozen R4, six new anatomies | Precision | Recall | NONE specificity | Fused outliers | Mean median / P90 / P95 mm | R2 coverage |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| F1, 6 anatomies | 82.8% | 84.6% | 84.2% | 15.7% | 0.45 / 9.41 / 16.56 | 95.2% |
| F2, 6 anatomies | 90.6% | 82.9% | 91.9% | 11.0% | 0.38 / 8.07 / 19.50 | 92.9% |
| F3, 6 anatomies | 88.1% | 85.1% | 88.9% | 15.4% | 0.43 / 9.26 / 17.36 | 95.9% |

| Held anatomy / session | Frames | R4 models | Precision R4 → R5 | Recall R4 → R5 | Raw outliers R4 → R5 | Fused outliers R4 → R5 | Fixed R2 coverage R4 → R5 | Whole CT coverage R4 → R5 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| s0010 | 915 | 1 | 86.7% → 96.4% | 88.8% → 93.9% | 3.5% → 0.2% | 8.0% → 0.7% | 96.0% → 98.3% | 27.3% → 25.6% |
| s1365 | 648 | 1 | 91.9% → 98.2% | 84.5% → 97.4% | 3.5% → 0.1% | 8.7% → 0.4% | 92.1% → 99.5% | 15.6% → 19.1% |
| s1082 | 338 | 1 | 84.2% → 95.0% | 81.6% → 94.2% | 13.4% → 8.3% | 22.6% → 11.3% | 96.3% → 98.4% | 7.3% → 7.7% |
| s0878 | 882 | 3 | 85.6% → 97.0% | 84.1% → 96.0% | 7.3% → 0.7% | 13.3% → 2.0% | 95.8% → 99.3% | 24.2% → 25.8% |
| s0461 | 905 | 3 | 89.6% → 97.8% | 91.2% → 96.0% | 3.7% → 0.1% | 7.2% → 0.5% | 97.8% → 98.9% | 22.0% → 21.3% |
| s1361 | 910 | 3 | 86.8% → 97.3% | 79.5% → 95.3% | 8.4% → 0.6% | 18.0% → 2.0% | 94.4% → 98.6% | 21.1% → 24.1% |
| s0058 | 889 | 3 | 81.3% → 91.3% | 72.0% → 80.9% | 10.9% → 3.4% | 23.5% → 9.0% | 88.7% → 94.9% | 3.9% → 5.6% |
| s1391 | 542 | 3 | 92.9% → 97.6% | 90.9% → 96.9% | 2.8% → 0.8% | 7.9% → 2.8% | 95.8% → 98.8% | 15.9% → 16.6% |
| s1336 | 829 | 3 | 86.7% → 98.1% | 87.5% → 96.8% | 8.3% → 0.2% | 14.3% → 0.9% | 95.4% → 99.2% | 24.5% → 27.4% |
| s1082_recovery | 685 | 1 | 86.4% → 92.8% | 82.7% → 91.9% | 7.3% → 4.3% | 12.5% → 6.4% | 96.0% → 98.1% | 25.9% → 26.9% |
| Primary macro (9 anatomies) | — | — | 87.3% → 96.5% | 84.5% → 94.2% | 6.9% → 1.6% | 13.7% → 3.3% | 94.7% → 98.4% | 18.0% → 19.2% |

| Primary anatomy macro | Fused outliers | Fixed R2 coverage | Whole CT coverage |
| --- | ---: | ---: | ---: |
| R2 Oracle | 0.0% | 100% by definition | 18.1% |
| R3 strongest echo | 64.6% | 78.4% | 11.7% |
| R4 | 13.7% | 94.7% | 18.0% |
| R5 | 3.3% | 98.4% | 19.2% |

**Verdict.** Scaling improved fused outlier fraction and fixed echo coverage simultaneously in 9/9 primary anatomy comparisons.

### 2.4 Reading it

- Outliers fell on 9/9 anatomies, R2 coverage rose on 9/9, precision rose on 9/9, and recall rose on 9/9.
- On the six newly acquired cases, the paired macro outlier fractions were 14.0% and 2.9% for R4 and R5. Paired macro R2 coverage was 94.7% and 98.3%.
- The R5 worst fused outlier rate was 11.3% on s1082, and the lowest sampled whole-CT coverage was 5.6% on s0058. Fixed R2 only covers the echo-supported surface hit by the realized acquisition.
- s1082 R5 observed R2 coverage was 98.4% on the archived footprint and 98.1% on the recovery footprint. Full sampled CT coverage was 7.7% and 26.9%. These sessions have different acquired samples; the table reports paired R4/R5 comparisons within each instead.
- R5 accepted 91,064 of 115,175 ignored columns in the primary comparison. These have no verified echo label. The same comparison contains 4,758 supervised incorrect columns accepted at confidence ≥0.90. Per-level and per-session metrics retain their denominators.
- The locked out-of-fold clouds support a bounded landmark observability study on recorded surfaces. Validate whether particular landmarks fall in the acquired support before any Model B experiment.

For a future Model B holdout, a training cloud's Model A dependencies must exclude the Model B test anatomy. A standard Model A out-of-fold cloud can still violate that requirement because its fitting, selection or calibration set can contain Model B's holdout. Use nested generation inside the Model B development split to satisfy both exclusions.

### 2.5 Files

`data/dataset.json`, `data/frame_assignments.csv`, `frozen_r4.json`, `expanded_started.json`, `folds/*/frozen.json`, and `actor/*` record dataset, model and per-cloud provenance. `evaluation/*/metrics.json` preserves per-level denominators and error metrics. `review/comparison.csv` and `review/summary.json` contain the paired comparisons. Open `review/reconstruction.html` for raw and fused layers and observed probe contacts, and `review/gallery.html` for held-out B-mode examples.
