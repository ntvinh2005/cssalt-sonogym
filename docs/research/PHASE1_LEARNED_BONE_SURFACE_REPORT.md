# Phase 1 observable bone surface learning

This study compares learned B-mode surface extraction with strongest-echo extraction on previously acquired simulator rasters. Each anatomy is held out in one retrospective development fold. Clinical validation is NOT_ESTABLISHED.

## Result

Held-out evaluation is pending. The source audit and column supervision preserve all 1,901 raster images. The three Home baseline observations are outside the raster denominator.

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

`data/dataset.json` contains split lane IDs, verified image and pose provenance, input digests and reason counts. Per-anatomy NPZ arrays hold images, both depth references, column state, image identity and lane role.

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

### 2.3 Results

Pending held-out evaluation.

### 2.4 Reading it

Pending held-out evaluation.

### 2.5 Files

`folds/*` contains the selected weights, frozen thresholds, checkpoint digests and curves. `actor/*` preserves raw and fused point clouds, per-frame predictions and sealed provenance. `evaluation/*/metrics.json` contains paired reconstruction and per-column results. Open `review/reconstruction.html` and `review/gallery.html` from the extracted review directory.
