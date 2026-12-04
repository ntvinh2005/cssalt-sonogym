# Phase 1 observable bone surface learning

This study compares learned B-mode surface extraction with strongest-echo extraction on previously acquired simulator rasters. Each anatomy is held out in one retrospective development fold. Clinical validation is NOT_ESTABLISHED.

## Result

**R4 reduced fused outliers and increased coverage of the fixed R2 surface in all three held-out anatomies.** The source audit and supervision preserve all 1,901 raster images. The three Home baseline observations are outside the raster denominator. Geometry is still too incomplete and uneven for a landmark detection campaign.

| Step | Comparison | Measured | Verdict |
| --- | --- | --- | --- |
| Supervision | Reproduce archived R1 and R2 and account for every raster column | 1,901 frames and 285,150 columns | Pass |
| Reconstruction | Reduce >5 mm outliers while retaining fixed R2 coverage | Both improved in 3/3 held-out folds | Improved on this cohort |
| Landmark readiness | Coherent geometry across the screened lower-lumbar region | s1082 still has 22.6% fused outliers and 7.3% sampled whole-level coverage | Hold |

## 1. Label and split audit — which columns provide observable supervision?

`workflows/multi_anatomy/stage1_learned_labels.py` audits archived synchronized frames, native labels, prior point clouds and historical seals.

**Criterion.** Reproduce first-visible R1 rays and R2 echo support, preserve every raster frame and reconcile all column states. Keep held-out data outside fitting, selection and calibration.

### 1.1 Method

- POSITIVE uses the unique qualified R2 echo within three 0.5 mm pixels of the first interface in the same ray. Record the measured echo depth and segmented interface depth independently. Verify native/acquired labels up to the matching band.
- NONE requires a fully in-bounds ray with matching native and acquired label samples and no acoustic bone intersection.
- Multiple qualified depths, unmatched interfaces, incomplete no-hit rays and unresolved geometry enter IGNORE. Keep all images, including incomplete lanes.
- Keep contiguous lanes at either end of the observed lateral range for checkpoint selection and calibration. Reserve two lanes per end if at least nine lanes have at least ten frames each, otherwise one. Exclude intervening buffer lanes and any fit image within 6 mm of a selection or calibration image origin. Fit on the interior lanes of the two training-side anatomies.
- Technical reference v1.0 SHA-256 `fb402b21569c04a0b0ec868a81104d9a87378f9cde9d9b509aebda16a736ea71`. Applies REF-03, OBS-01/02/03/05, INFO-01/04/05, MET-01/05/06/07 and DATA-01/03/04/06.

### 1.2 Setup

Run from the experimental checkout. `source` and `study` are absolute artifact directories.

```bash
root=/blue/lampotan/share/vinhnguyen1/cssalt-sonogym
source="$root/artifacts/stage1-multilane-partial-reconstruction-20261203"
study="$root/artifacts/stage1-learned-bone-surface-20261203"
python=/blue/lampotan/share/vinhnguyen1/cssalt-sonogym-runtime/envs/sonogym/bin/python
cd "$study/checkout"
sbatch --job-name=sg-bone-labels --time=00:08:00 --output="$study/labels-%j.log" \
  hpg/jobs/stage1_learned_surface_cpu.sbatch labels "$source" "$study" "$python"
```

The archived raster protocol fixes the echo and projection rules. The new protocol is `experiments/multi_anatomy/stage1_learned_surface/protocol.json`. CPU job 54088975 generated the labels with 2 CPUs and 6 GiB of requested RAM.

### 1.3 Results

| Anatomy | Raster frames | Positive columns | NONE columns | Ignored columns | Fit / selection / calibration / buffer frames |
| --- | ---: | ---: | ---: | ---: | --- |
| s0010 | 915 | 76,360 | 48,518 | 12,372 | 549 / 122 / 122 / 122 |
| s1365 | 648 | 72,041 | 13,886 | 11,273 | 305 / 102 / 119 / 122 |
| s1082 | 338 | 25,150 | 13,845 | 11,705 | 113 / 55 / 56 / 114 |
| All | 1,901 | 173,551 | 76,249 | 35,350 | 967 / 279 / 297 / 358 |

**Verdict.** All 285,150 columns are accounted for and the archived oracle intersections were reproduced.

### 1.4 Reading it

- Every fold predicts every raster image for its held-out anatomy. The buffer applies only on the training side.
- The labeled positive and NONE columns derive from the simulator and its sampling geometry. Ignore counts describe uncertainty under this supervision rule.

### 1.5 Files

`data/dataset.json` contains split lane IDs, verified image and pose provenance, input digests and reason counts. Per-anatomy NPZ arrays hold images, both depth references, column state, image identity and lane role. The derived `frame_assignments.csv` lists the per-frame training-side role and the held-out membership for each fold.

## 2. Held-out learning and reconstruction — does R4 suppress false surfaces while retaining geometry?

`workflows/multi_anatomy/stage1_learned_surface.py` fits and seals the model before predicting each holdout. `stage1_learned_evaluate.py` scores sealed predictions and `stage1_learned_review.py` renders the matched displays.

**Criterion.** No absolute performance threshold. Evaluate outlier reduction jointly with fixed R2 coverage and per-level retention against R3. Use held-out comparisons for diagnosis only.

### 2.1 Method

- A two-downsampling-stage U-Net combines image context across depth and columns. One depth logit per pixel and one NONE logit per column are normalized jointly. B-mode intensities use the per-image 5th and 95th percentiles and clipping to [0, 1].
- Fit with unweighted categorical cross-entropy over supervised columns. POSITIVE uses the measured echo row as a one-hot target to avoid inventing a widened annotation. NONE uses the extra category. IGNORE contributes zero loss.
- Select the lowest mean supervised loss on the selection lanes. Freeze the confidence threshold with highest echo-matched F1 on the separate calibration lanes, choosing higher precision then higher threshold on ties. Audit thresholds from 0 to 1 in steps of 0.01. Accept only when probability mass within ±1.5 mm of the top depth also exceeds the NONE probability.
- Echo-matched precision divides correct accepted depths (≤2 mm from the measured echo in the same positive column) by accepted supervised columns. Recall divides by all positive columns. An accepted wrong depth is a false detection and a missed echo. Report accepted ignored columns separately.
- R3 and R4 use the same archived synchronized frames, public calibration, robot-base projection and 1.5 mm fusion. Distance uses the existing exposed voxel-face geometry. Fixed R2, R1 and whole-level CT sample denominators stay identical across arms. Shallow false surface statistics count points sampled above 30 mm depth and farther than 5 mm from bone. No additional R4 filter is applied.

### 2.2 Setup

F1 fits on s1365 and s1082 and holds out s0010. F2 fits on s0010 and s1082 and holds out s1365. F3 fits on s0010 and s1365 and holds out s1082. Each fit uses 18 epochs, batch 16, AdamW with learning rate 0.001 and weight decay 0.01, and fold seeds 20261204 through 20261206.

```bash
# Reuse the variables in §1.2 and the new label job ID.
sbatch --dependency="afterok:$label_job" --kill-on-invalid-dep=yes --output="$study/train-%j.log" \
  hpg/jobs/stage1_learned_surface.sbatch "$source" "$study" "$python"
sbatch --job-name=sg-bone-evaluate --dependency="afterok:$train_job" --kill-on-invalid-dep=yes \
  --output="$study/evaluate-%j.log" hpg/jobs/stage1_learned_surface_cpu.sbatch \
  evaluate "$source" "$study" "$python"
```

GPU job 54088978 used four CPUs, one NVIDIA L4 and 10 GiB of requested RAM for 1 min 22 s. PyTorch 2.5.1+cu121. The model has 23,570 trainable parameters. CPU job 54089130 evaluated and rendered the three folds in 1 min 29 s using two CPUs and 6 GiB. Ten regression tests passed. Label job 54088364 initially failed on a missing `joblib` path. Its dependent never allocated a GPU. The corrected label and training jobs completed.

- F1 s0010 checkpoint SHA-256 `18f97c43062ea23101c7fd7f5c551fbbb2da9dfc4a1daec69b2864c735a05382`.
- F2 s1365 checkpoint SHA-256 `2d2c94fe4b9f21d6ae5acad4da5e97f47f1b7295772481e0352e4daad887c9ab`.
- F3 s1082 checkpoint SHA-256 `7391c1331292da805c35430c5699c31a247b0151bb7d5b1ef091a3ed197b9682`.

### 2.3 Results

| Fold / holdout | Frozen threshold / epoch | R4 precision | R4 recall | R4 NONE specificity | R4 accepted columns |
| --- | ---: | ---: | ---: | ---: | ---: |
| F1 / s0010 | 0.40 / 18 | 67,775/78,154 (86.7%) | 67,775/76,360 (88.8%) | 43,714/48,518 (90.1%) | 89,083/137,250 (64.9%) |
| F2 / s1365 | 0.54 / 18 | 60,879/66,210 (91.9%) | 60,879/72,041 (84.5%) | 12,327/13,886 (88.8%) | 74,267/97,200 (76.4%) |
| F3 / s1082 | 0.57 / 17 | 20,524/24,370 (84.2%) | 20,524/25,150 (81.6%) | 12,778/13,845 (92.3%) | 34,340/50,700 (67.7%) |

| Anatomy | Arm / points raw → fused | Within 1 / 2 / 5 mm, fused | >5 mm, fused | Median / P90 / P95 (mm), fused | Fixed R2 coverage at 2 mm | Whole-level CT coverage at 2 mm |
| --- | --- | --- | ---: | --- | ---: | ---: |
| s0010 | R3 137,250 → 21,449 | 38.0% / 41.4% / 44.1% | 55.9% | 10.92 / 30.68 / 34.17 | 7,867/9,201 (85.5%) | 2,936/15,893 (18.5%) |
| s0010 | R4 89,083 → 13,409 | 80.5% / 88.9% / 92.0% | 8.0% | 0.40 / 2.57 / 10.45 | 8,831/9,201 (96.0%) | 4,331/15,893 (27.3%) |
| s1365 | R3 97,199 → 15,697 | 34.1% / 37.0% / 40.3% | 59.7% | 10.31 / 29.73 / 34.01 | 5,560/7,240 (76.8%) | 2,022/19,824 (10.2%) |
| s1365 | R4 74,267 → 9,469 | 82.4% / 88.8% / 91.3% | 8.7% | 0.36 / 3.00 / 13.50 | 6,669/7,240 (92.1%) | 3,090/19,824 (15.6%) |
| s1082 | R3 50,014 → 11,483 | 24.1% / 28.8% / 33.6% | 66.4% | 13.30 / 31.93 / 34.83 | 2,446/2,893 (84.5%) | 1,330/20,682 (6.4%) |
| s1082 | R4 34,340 → 5,962 | 58.5% / 69.3% / 77.4% | 22.6% | 0.70 / 13.71 / 21.05 | 2,785/2,893 (96.3%) | 1,514/20,682 (7.3%) |

| Anatomy | Arm | S1 R2 / whole | L5 R2 / whole | L4 R2 / whole |
| --- | --- | --- | --- | --- |
| s0010 | R3 | 84.4% / 22.0% | 68.7% / 17.0% | 76.3% / 18.0% |
| s0010 | R4 | 96.0% / 32.1% | 93.6% / 26.6% | 97.5% / 25.3% |
| s1365 | R3 | 57.2% / 6.1% | 58.0% / 9.8% | 71.9% / 13.1% |
| s1365 | R4 | 92.9% / 12.3% | 87.5% / 15.1% | 90.7% / 18.0% |
| s1082 | R3 | 99.0% / 4.7% | 72.3% / 6.5% | 87.0% / 7.2% |
| s1082 | R4 | 99.0% / 4.7% | 92.6% / 8.3% | 97.5% / 7.8% |

| Anatomy | R3 shallow raw outliers | R4 shallow raw outliers | R4 accepted ignored columns |
| --- | ---: | ---: | ---: |
| s0010 | 67,856 | 49 | 10,929/12,372 (88.3%) |
| s1365 | 44,270 | 1,752 | 8,057/11,273 (71.5%) |
| s1082 | 22,223 | 3,304 | 9,970/11,705 (85.2%) |

**Verdict.** Reduction in both shallow false surfaces and fused outliers is accompanied by increased coverage of fixed acquired R2 samples in all three folds.

### 2.4 Reading it

- R3 accepted all 76,249 supervised NONE columns. R4 reduced that count to 7,430. The three held-out matched depth errors have median 0.0 mm and P90 0.5 mm conditional on matching an echo. These values describe correspondence on the sampled simulator image grid.
- Fixed R2 coverage rises even as the raw and fused candidate sets shrink. By raising the R4 threshold to 0.90 retrospectively, all three cases still exceed the corresponding R3 R2 coverage with fewer outliers. This diagnostic did not select or change an operating threshold.
- s1082 has 338 recorded frames from seven lanes, zero completed lanes, and 7.3% fused coverage of the sampled whole S1/L5/L4 CT surfaces. It also shows the greatest reconstruction tail. 9,970 of its 11,705 ignored columns are accepted, whose echo identity remains unresolved.
- s1365 R4 retains 87.5% of acquired R2 L5 samples, the lowest R4 per-level percentage here. Acquired R2 and whole-CT coverage use separate denominators.
- The results justify further surface validation and coverage recovery. The spatial gaps and structured residuals on s1082 leave landmark detection readiness unestablished.
- Surgical targets and anatomical identity were absent from model inputs. No new ultrasound acquisitions, shape completion or Phase 2 changes took place.

### 2.5 Files

`folds/*` contains the selected weights, frozen thresholds, checkpoint digests and curves. `actor/*` preserves raw and fused point clouds, per-frame predictions and sealed provenance. `evaluation/*/metrics.json` contains paired reconstruction and per-column results. Open `review/reconstruction.html` and `review/gallery.html` from the extracted review directory.
