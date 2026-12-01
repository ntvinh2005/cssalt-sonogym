# Direct ultrasound target training on s0010

The experiment fits four predictors of visible or partially visible evidence for the frozen right L5 cortical region associated with the right L4 medial branch. The region is a provisional surface annotation on s0010. Clinical anatomical validation remains unestablished.

## Result

**M1 uses image content and outperforms the learned pose MLP. The constant anatomical prior has better detection on the fresh cohort. The autonomous readiness gate fails.**

| Stage | Result | Decision |
|---|---|---|
| Reference and input integrity | Frozen reference hash, 603 unique image hashes, target masks, and calibration checks passed | PASS |
| Direct-target fitting | B0, B1, M1 and M2 completed, with frozen validation thresholds | PASS |
| Prospective perception | 39 valid newly executed images, 14 supported positives, 18 supervised negatives, 7 diagnostic cases | EVALUATED |
| Image dependence | M1 PR-AUC drops from 0.946 to 0.421 on blank and 0.594 on orientation-matched shuffled images | PASS |
| Benefit and false accepts | M1 PR-AUC 0.946 versus 0.960 for B0. M1 accepts 2/18 supervised negatives. | NOT_READY |

## 1. Data integrity and partitions — Which data shape the model and the operating point?

**Criterion.** Preserve the anatomical and label definitions. Whole sweeps select the validation and retrospective groups. Reject cross-partition pairs whose translation is within 2 mm and full rotation is within 1°. Report broader 5 mm and 10° relationships separately.

### 1.1 Method

The reference is the unchanged NPZ with SHA-256 `79044102231592d14a14263dd37774e55faf17d988eb1903750c4c976441d14e`. Its image labels use 0.5 mm pixels, the simulator central plane, the same first-visible L5 cortical hit, the frozen qualifying echo thresholds, and the original soft heatmaps. The archived extension stays with its shared source prefix in sweep 2026121700. Each source archive checksum and image digest is verified. All seven requested arrays are checked against their sealed row indexes, and positive target world coordinates are replayed using the public executed pose. Direct, partial, occluded, uncertain and negative B-mode examples were inspected from the saved pilot overlays.

The archived sweeps 2026121702 and 2026121900 are used for validation. The 25-frame previous reproduction sweep is retrospective evaluation. Other sweeps are eligible for fitting after purging all conflicts with validation and retrospective cases. This reserves a validation set with both positive and negative examples and retains the broad targeted sweep in training. The retrospective cohort has only one supervised negative and provides weak evidence about false positives.

### 1.2 Setup

| Item | Provenance |
|---|---|
| Base revision | `07d50c19310903f27a90dfea9aff87a0349a6cdf` |
| Combined source pool | `artifacts/mbb-target-guided-053242/training_pool/` and its four signed label archives |
| Nominal survey reused for the prospective commands | `artifacts/mbb-target-guided-053242/reproduction_plan_sealed/poses.json` |
| Configuration | `experiments/unity_two_stage_transfer/mbb_direct_target_training_v1.json`, SHA-256 `4a03bd38db42ddd468b435040be4484e67a951400c2cdf009271886315d79069` |
| Frozen split manifest | SHA-256 `3d7f48fa1af91b9c5b3b5d133d7dda5c6ca44b4952ed449ae1eee381c8ab7cf7` |
| L5 T4 checkpoint | Job 52731568, `1efc323e9c379bcf657eb59fb793cfa30b98e618033a3abc1966a4f3cc69bf47` |
| Parent L5 checkpoint | Job 52498821, `ca13c8fb6bf99bd363dd87c5e30dc1eeb5b22da5cf3f87e991893fad96b41acf` |

Run from the experiment checkout on HiPerGator. Use unique output directories for replays.

```bash
repo=/blue/lampotan/share/vinhnguyen1/cssalt-sonogym
runtime=/blue/lampotan/share/vinhnguyen1/cssalt-sonogym-runtime
study="$repo/artifacts/mbb-direct-target-training-064121"
previous="$repo/artifacts/mbb-target-guided-053242"
reference="$repo/artifacts/mbb-direct-target-learning-050148/reference/reference.npz"
t4="$repo/artifacts/perception-mixed-085519/boundary-52731568/fit/T4/best.pt"
config=experiments/unity_two_stage_transfer/mbb_direct_target_training_v1.json
py="$runtime/envs/sonogym/bin/python"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$PWD:$PWD/source/spinal_surgery/spinal_surgery/evaluation:$PWD/workflows/two_stage_navigation:$PWD/workflows/reconstruction_s0010:$PWD/workflows/perception_s0010:$runtime/envs/stage1-python"

"$py" -m workflows.mbb_target_training.data --config "$config" --pool "$previous/training_pool" \
  --reference "$reference" --t4 "$t4" --output "$study/split_repeat"
"$py" -m workflows.mbb_target_training.prospective --config "$config" --study "$previous" \
  --split "$study/split/split.json" --output "$study/prospective_repeat"
```

### 1.3 Results

| Partition | Total | Supported positive (direct / partial) | Supervised negative | Occluded or uncertain |
|---|---:|---:|---:|---:|
| Source pool | 603 | 139 (58 / 81) | 394 | 70 |
| Fitting | 172 | 94 (41 / 53) | 42 | 36 |
| Validation | 204 | 14 (8 / 6) | 176 | 14 |
| Retrospective | 25 | 17 (3 / 14) | 1 | 7 |
| Purged | 202 | 14 (6 / 8) | 175 | 13 |

**Verdict: PASS** at the frozen 2 mm and 1° cutoff, with zero crossing pairs between any two model partitions. At 5 mm and 10°, 145 fitting–validation pairs and 34 fitting–retrospective pairs remain. This cutoff describes held-out pose neighborhoods on a single anatomy.

### 1.4 Reading it

- The original 70 occluded or uncertain images have zero direct-target heatmap supervision.
- The 36 fitting images with zero direct mask can contribute to M2 auxiliary targets. B0 uses the 94 positive fitting images, and B1 uses the 136 with direct supervision.
- Prospective poses were chosen from unused previous geometry with a 3.2 mm and 2.2° planning margin to all 603 source frames. Independent achieved poses are checked again after acquisition.
- All four reserved confirmation seeds remain unopened.

### 1.5 Files

`split/split.json`, `split/*.npz`, `prospective/prospective_manifest.json`, `prospective/planning_receipt.json`.

## 2. Model fitting — Can direct learning predict the provisional echo from B-mode?

**Criterion.** Use the same fitting and validation data in all arms. Select thresholds on validation by maximizing localization recall within 5 mm under a 10% supervised false-positive limit. Break ties by F1 and the larger threshold. Rank checkpoints by averaging validation PR-AUC and localization recall within 5 mm. Test metrics cannot affect either choice.

### 2.1 Method

- B0 takes the componentwise median world coordinate of the positive training heatmap centers. The confidence falls off as a 2 mm Gaussian of normal distance from the image plane and is zero out of FOV. The point estimate uses only training supervision.
- B1 takes robot-base position and a flattened 3×3 rotation. A 48–48 SiLU MLP predicts presence and normalized image row and column. Training standardizes features, applies BCE on supervised frame categories and Smooth L1 on positive coordinates.
- M1 and M2 reuse the T4 encoder and decoder with a new target head. The image signal is independently normalized by its fifth and 95th percentiles. Pose enters only the subsequent public projection. Image logits use a connected candidate around the heatmap maximum at 60% of the peak, with a weighted center. The extents describe that connected component.
- Both image losses retain the soft heatmap and mask invalid pixels. The target objective adds mean BCE at the valid positive pixels to 0.7 times the per-image top-24 hard-background average and 0.3 times all-valid-background BCE. Positive, negative and unresolved frames receive sampling masses of 0.45, 0.45 and 0.10 in both image arms.
- M2 adds 0.20 times the existing weighted cross-entropy plus foreground Dice for background, TP, SAP, and other bone, skipping label 255. M2 also adds 0.12 times three-class visibility cross-entropy for supported, unsupported and ambiguous.
- Both image arms use AdamW, trunk/head rates 0.0001 and 0.0003, weight decay 0.0001, batch size at most 12, bfloat16 CUDA autocast, clip norm 5, seed 395201, and a 26-epoch maximum. Early stopping starts at epoch 10 with patience 7. No spatial or intensity augmentation was applied in this run.

### 2.2 Setup

Job `53623441` ran revision `c90cf8d6db2508a8572d95557e3382ead98bb6fb`. The archived submission command is `SUBMIT_COMMAND.sh`. It booked four CPU cores, one L4 and 12 GiB RAM. The job waited two seconds, ran 3:13 including capture, and recorded 6.31 GiB peak host RSS. PyTorch peak GPU allocation during fitting was 649.6 MiB. Both stages shared one allocation to avoid a second queue.

```bash
# CPU smoke checks or reproduce on a Slurm-assigned GPU using --device cuda.
"$py" -m workflows.mbb_target_training.train --config "$config" --split "$study/split" --t4 "$t4" \
  --output "$study/models_repeat" --device cuda
```

### 2.3 Results

| Arm | Measured fitting and validation time | Selected epoch | Validation PR-AUC | Threshold | Validation recall within 5 mm |
|---|---:|---:|---:|---:|---:|
| B0 | 0.04 s | arithmetic prior | 1.000 | 0.71028 | 14/14 |
| B1 | 2.37 s | 3 | 0.174 | 0.59444 | 4/14 |
| M1 | 27.55 s | 24 | 0.884 | 0.62320 | 13/14 |
| M2 | 25.93 s | 26 | 0.851 | 0.38549 | 13/14 |

**Verdict: fitting completed for all four arms.** M1 is selected among image models by the frozen validation criterion.

### 2.4 Reading it

- The constant prior is intentionally strong on a fixed simulator anatomy.
- The image model checkpoints retain the segmentation architecture and an actor-visible image interface.
- Checkpoint SHA-256 values and frozen confidence settings are in `models/frozen.json`.

### 2.5 Files

`run-53623441/models/` contains four checkpoints, validation predictions and learning histories. `review/training_curves.png` shows the selection epochs.

## 3. Evaluation — Does image data add value beyond the spatial prior?

**Criterion.** Evaluate pairs on the same images. For autonomous readiness require at least 12 fresh positives and 12 negatives, 65% precision, 50% recall, no more than 10% false positives, median core error at most 5 mm, coverage within 5 mm at least 40%, an AP gain of 0.05 over both baselines, and AP loss at least 0.10 in each blank and shuffle control.

### 3.1 Method

The prospective manifest and reserved seed 2026122401 were frozen before fitting. The robot executed the scheduled offline commands after checkpoint freezing. The test poses used the existing workspace, acquisition controller and calibrated transforms. Inference ran on images and public poses, then wrote SHA-256 seals before prospective labeling and anatomical scoring. The prospective evaluator applies the same original visibility definitions.

Error in 2D measures distance to the closest supported echo pixel, and 3D error measures distance to the closest sample of the frozen anatomical core or uncertainty surface. Coordinate projection uses executed robot-base pose. The offline comparison expresses the result in aligned anatomical RAS millimeters. Conditional error includes accepted positive cases and the coverage column retains missed positive cases. Diagnostic occluded and uncertain frames do not enter supported-positive and supervised-negative detection denominators.

Blank replaces the image with zeros. Shuffle assigns each image a different acquired image through minimum-cost matching favoring a similar unsigned plane normal, with a smaller position-distance term. The median paired angle is 3.44° and median displacement is 22.69 mm. The local mask replaces a 33×33 neighborhood around the original predicted candidate with the corresponding scan-line median. The same validation operating point is reused.

### 3.2 Setup

Forty offline test commands were attempted. One in-plane control timed out in orientation. The other 39 frames were verified and kept. Every retained pose is more than 2 mm away or more than 1° away from each of the 603 achieved source poses. Twenty-seven have at least one broader 5 mm and 10° neighbor. The T4 and parent fitting manifests expose zero exact image or acquisition matches on the prospective cohort. The prospective cohort has zero close T4 pose neighbors and two close parent-fit neighbors under the narrow cutoff. Removing those two leaves 12 positives and 18 supervised negatives. PR-AUC is then 1.000 for B0, 0.545 for B1, 0.965 for M1 and 0.963 for M2. The broader 5 mm and 10° ancestry exclusion leaves only three positives and 10 negatives, so the corresponding analysis is sparse.

```bash
labels="$runtime/assets/data/HumanModels/selected_dataset_stl/s0010/combined_label_map.nii.gz"
semantics="$runtime/outputs/unity_two_stage_transfer/s0010_sap_semantic_review_v3/52078067/raw_prediction/s0010.nii.gz"
models="$study/run-53623441/models"
capture="$study/run-53623441/prospective-capture"
"$py" -m workflows.mbb_target_training.evaluate --config "$config" --split "$study/split" --models "$models" \
  --t4 "$t4" --reference "$reference" --labels "$labels" --semantics "$semantics" --previous "$previous" \
  --plan "$study/prospective/prospective_manifest.json" --capture "$capture" --output "$study/evaluation_repeat"
"$py" -m workflows.mbb_target_training.review --models "$models" --evaluation "$study/evaluation_verified" \
  --reference "$reference" --output "$study/review_repeat"
"$py" -m workflows.mbb_target_training.pretraining --config "$config" \
  --parent "$runtime/outputs/unity_two_stage_transfer/s0010_sonoanatomy_segmentation_v9/52498821/training" \
  --t4-manifest "${t4%/*}/training_manifest.json" --retro-capture "$previous/capture-53620897/session" \
  --prospective-capture "$capture" --evaluation "$study/evaluation_verified" --output "$study/pretraining_repeat.json"
"$py" -m workflows.mbb_target_training.video --capture "$capture" --cohort "$study/evaluation_verified/prospective" \
  --model M1 --output "$study/prospective_review_repeat.mp4"
"$py" -m unittest discover -s tests -p 'test_mbb_*target*.py'
```

### 3.3 Results

| Metric on 39 new images | Constant prior B0 | Pose MLP B1 | Target U-Net M1 | Multitask U-Net M2 |
|---|---:|---:|---:|---:|
| Fitting / validation images available | 172 / 204 | 172 / 204 | 172 / 204 | 172 / 204 |
| Positive / supervised negative test cases | 14 / 18 | 14 / 18 | 14 / 18 | 14 / 18 |
| Precision | 13/13 (100%) | 7/11 (63.6%) | 11/13 (84.6%) | 12/15 (80.0%) |
| Recall | 13/14 (92.9%) | 7/14 (50.0%) | 11/14 (78.6%) | 12/14 (85.7%) |
| F1 | 0.963 | 0.560 | 0.815 | 0.828 |
| PR-AUC | 0.960 | 0.560 | 0.946 | 0.941 |
| False-positive rate | 0/18 | 4/18 (22.2%) | 2/18 (11.1%) | 3/18 (16.7%) |
| False negatives | 1 | 7 | 3 | 2 |
| Abstention, including diagnostic frames | 24/39 | 23/39 | 22/39 | 19/39 |
| Median 2D error on accepted positives (mm) | 0.530 | 2.202 | 0.419 | 0.304 |
| Median 3D core error on accepted positives (mm) | 0.458 | 0.994 | 0.334 | 0.344 |
| P90 3D core error on accepted positives (mm) | 1.007 | 6.098 | 0.581 | 0.862 |
| Median distance to uncertainty surface (mm) | 0.466 | 0.958 | 0.174 | 0.211 |
| Coverage within 2 mm | 13/14 | 4/14 | 11/14 | 12/14 |
| Coverage within 5 mm | 13/14 | 6/14 | 11/14 | 12/14 |
| Median candidate extent (mm) | 2.000 supplied | 2.000 supplied | 4.301 | 3.889 |
| Accepted direct positives | 6/6 | 4/6 | 6/6 | 6/6 |
| Accepted partial positives | 7/8 | 3/8 | 5/8 | 6/8 |
| Difficult supervised negatives accepted | 0/8 | 2/8 | 0/8 | 0/8 |
| Occluded images accepted (diagnostic) | 0/2 | 0/2 | 0/2 | 0/2 |
| Uncertain images accepted (diagnostic) | 2/5 | 5/5 | 4/5 | 5/5 |
| Blank / shuffle / local mask PR-AUC | N/A | N/A | 0.421 / 0.594 / 0.756 | 0.421 / 0.628 / 0.840 |
| Autonomous evaluation | Not run | Not run | Not run | Not run |

Difficult negatives have at least three weak TP/SAP interface pixels. The reported sub-millimeter values measure correspondence to a densely sampled simulator annotation from 1.5 mm source CT.

The retrospective cohort has 17 positives, 1 supervised negative and 7 diagnostic cases. PR-AUC was 1.000, 0.917, 1.000 and 1.000 for B0 through M2. Their accepted-positive counts were 14, 13, 14 and 16. M1's shuffled PR-AUC stayed at 1.000 in this single-negative cohort.

**Verdict: NOT_READY.** The selected model missed the frozen false-positive limit and AP advantage over both baselines. The autonomous phase was gated off. No threshold or test predictions were adjusted.

### 3.4 Reading it

- Paired resampling of 30 achieved-pose groups in the fresh sweep puts the M1−B1 AP difference at about +0.386, with a descriptive 95% interval [+0.135, +0.543]. The M1−B0 difference is −0.013, interval [−0.081, +0.051]. These intervals describe a single geometry-guided simulator sweep.
- At 50% descriptive coverage, B0, M1 and M2 each retain 13 positives and 3 supervised negatives, with median 2D errors of 0.530, 0.387 and 0.282 mm. Visual evidence helps place accepted predictions. The frozen end-to-end operating point still favors B0 on detection and 3D coverage.
- The B0 advantage motivates a future test with matched pose neighborhoods and different echo observability before any autonomous handoff. The current experiment evaluates within-subject perception and uses no clinical reference.

### 3.5 Files

- `evaluation_verified/` contains raw scores, all perturbations, confidence curves, candidate coordinates, prediction seals, and audit results.
- `pretraining_complete.json` reports exact and pairwise native-pose overlap, including the parent model.
- `review/` contains PNGs, the 39-frame verified offline acquisition video, and the grouped sensitivity intervals.
- Validation confidence was calibrated on CUDA FP32. Independent CPU replay of the same validation set differed by at most 0.000634 in M1 peak confidence and 0.000701 for M2. M1's boundary selection flipped on one validation frame and the largest validation candidate-center change was 2.76 mm. The smallest prospective M1 confidence margin was 0.0120. The reported prospective candidates are the sealed CPU predictions. No alternate operating point was selected.
- The first evaluation summary write encountered a NumPy integer serialization error. The same frozen checkpoints were evaluated again after casting that reporting field. Both prediction seals matched byte for byte.
