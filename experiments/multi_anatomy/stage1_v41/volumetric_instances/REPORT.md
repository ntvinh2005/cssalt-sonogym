# V41-B2 volumetric vertebral instances

Two 3D models learned foreground, boundaries and anonymous point affinity from measured simulated ultrasound over five anatomy-separated folds. Both produced substantially worse fixed-domain numbering than V34 despite strong local affinity.

## Result

**Ten fits completed. The strongest fallback produced 21,497 / 28,138 correct lumbar bins (76.40%) versus V34's 23,272 / 28,138 (82.71%).**

| Step | Measure | Criterion | Measured | Verdict |
|---|---|---|---|---|
| 1 | Calibrated registration and split | Preserve E0 fused vertices and fixed domain | 554,673 vertices retained, maximum pose discrepancy 0.00003463 mm | Pass |
| 2 | Actual fits | Five disjoint held folds per architecture | 10 / 10 fits, finite updates | Pass |
| 3 | Fixed lumbar part-side-level | Improve V34 and preserve at least 99% of historical correctness | Maximum 21,497 correct with fallback and 90.94% lumbar preservation | Fail |

## 1. Measured volumes — can calibrated input be assembled without reference labels?

`cache.py` and `cache.sbatch` create the actor bank before qualifying labels in a second bank.

**Criterion.** Preserve measured E0 vertices, historical correspondence at 2 mm and each upstream detector's per-case fit exclusion.

### 1.0 Quantities

| Symbol | Definition | Source |
|---|---|---|
| x, y, z | Longitudinal, lateral, axial world coordinates in mm, with x increasing toward Sacrum | E0 calibration |
| IoU | Intersection over union of anonymous instances on fixed matched support, after spatial Hungarian matching | V40 scorer |

### 1.1 Method

- Verified archive hashes. The pose reader uses only calibrated frame ID, lane, origin and basis. No CT or reference label enters the actor bank.
- Compounded alternate raster rows and columns from the normalized 200 × 150 source at 0.5-mm physical pixels onto a 1.5-mm grid of 256 × 128 × 128 voxels. Grid position uses fused measured geometry.
- Stored image mean, image maximum, log observation count, distinct lane fraction, observed mask, cortical confidence and measured Sacrum confidence in CXYZ order.
- Qualified native lumbar points supply anonymous ownership, and qualified Sacrum points supply foreground negatives. Other points remain unknown. The boundary label applies only to lumbar returns with a qualified 12-mm neighbor and is positive if any such neighbor has a distinct owner.

### 1.2 Setup

| Input or run | Value |
|---|---|
| Slurm preparation | 56205257, 2 CPU cores, 8 GiB, 2:18 |
| Historical data tree | `/blue/lampotan/share/vinhnguyen1/cssalt-sonogym/artifacts` |
| Actor seals | `/orange/lampotan/shared/vinhnguyen1/sonogym-v34/repair/actor_seal.json` |
| Folds | V40 exact five-fold file, 44 anatomies, one held appearance each |
| Private output | `artifacts/stage1-v41/volumetric_instances/cache` |

```bash
sbatch --parsable experiments/multi_anatomy/stage1_v41/volumetric_instances/cache.sbatch
python -m experiments.multi_anatomy.stage1_v41.volumetric_instances.cache \
  --historical /blue/lampotan/share/vinhnguyen1/cssalt-sonogym/artifacts \
  --shared /orange/lampotan/shared/vinhnguyen1 \
  --legacy-folds /orange/lampotan/shared/vinhnguyen1/cssalt-sonogym-v40/artifacts/stage1-v40/global_vertebra/cache/folds.json \
  --out artifacts/stage1-v41/volumetric_instances/cache
```

| Sample accounting | Count |
|---|---:|
| Recorded frames | 37,405 |
| Examined / retained raster samples | 280,537,500 / 280,536,608 |
| Raw cortical returns retained | 3,993,078 / 3,993,078 |
| Fused measured vertices retained | 554,673 / 554,673 |
| Observed / cortical voxel locations | 24,082,234 / 600,982 |
| Qualified lumbar / Sacrum / unknown vertices | 54,147 / 137,561 / 362,965 |
| Positive / qualified local boundary vertices | 11,687 / 54,112 |

### 1.3 Results

**Verdict: pass.** The geometry requalified the original 28,138 lumbar and 82,788 full-domain bins and reproduced E0 connectivity at 2 mm.

### 1.4 Reading it

- The 892 out-of-grid raster samples did not include any measured cortical returns.
- All 44 simulation anatomies were previously development-exposed. B2 component fits are anatomy-separated, conditional on frozen legacy observations with shared semantic and relationship training ancestry (§5). No independent reserve anatomy entered the experiment.

### 1.5 Files

| File | Contents |
|---|---|
| [cache.py](cache.py) | Calibration and sealed actor/label separation |
| [aggregate receipt](evidence/aggregate_receipt.json) | Manifest SHA-256 and sanitized configuration |

## 2. Five-fold learning — do the 3D networks learn the local supervised tasks?

`train.py` fits a compact U-Net and a residual dilated volumetric encoder. Both use 3D feature sampling at measured vertices and symmetric pair heads.

**Criterion.** Complete five held folds per architecture with finite updates and no held supervision during fitting or actor prediction.

### 2.1 Method

- Both models use class-balanced masked foreground, boundary and affinity losses plus 0.5 times the anonymous embedding pull-push objective. Training affinity includes only qualified lumbar pairs within 22 mm.
- Training perturbs the intensity, lateral reflection, pose and observation coverage while moving labels consistently. Removed observation blocks mask their corresponding supervision.
- Checkpoints minimize held-inner-validation loss. Actor predictions are hashed before opening outer reference labels.

### 2.2 Setup

| Setting | U-Net 3D | Residual 3D |
|---|---|---|
| Job / allocated wall | 56206171 / 3:26 | 56206172 afterany 56206171 / 3:36 |
| Hardware | 1 L4, 2 cores | 1 L4, 2 cores |
| Parameters | 74,155 | 55,455 |
| Completed fits | 5 / 5 | 5 / 5 |
| Selected epochs | 57, 51, 47, 42, 38 | 39, 40, 53, 34, 60 |
| Successful update total | 8,170 | 7,950 |

Shared configuration uses seed 41029 plus fold, AdamW at 0.0003, weight decay 0.0001, batch one volume, bfloat16, cosine learning rate floor 0.00003, a maximum of 100 epochs, patience 15, and gradient norm cap 5.

```bash
sbatch --parsable experiments/multi_anatomy/stage1_v41/volumetric_instances/fit.sbatch unet3d
sbatch --parsable --dependency=afterany:56206171 experiments/multi_anatomy/stage1_v41/volumetric_instances/fit.sbatch residual3d
python -m experiments.multi_anatomy.stage1_v41.volumetric_instances.train \
  --architecture unet3d --cache artifacts/stage1-v41/volumetric_instances/cache \
  --out artifacts/stage1-v41/volumetric_instances/unet3d --epochs 100 --patience 15 --folds 0 1 2 3 4
# Repeat with residual3d as architecture and output suffix.
```

### 2.3 Results

| Qualified held outcome at head threshold 0.50 | U-Net 3D | Residual 3D |
|---|---:|---:|
| Foreground precision | 54,051 / 54,626 (98.95%) | 53,907 / 54,311 (99.26%) |
| Foreground recall | 54,051 / 54,147 (99.82%) | 53,907 / 54,147 (99.56%) |
| Boundary precision | 9,582 / 14,416 (66.47%) | 9,599 / 14,106 (68.05%) |
| Boundary recall | 9,582 / 11,687 (81.99%) | 9,599 / 11,687 (82.13%) |
| Affinity macro average precision | 0.99922 | 0.99954 |
| Affinity specificity | 3,918 / 5,397 (72.60%) | 3,832 / 5,397 (71.00%) |

**Verdict: pass for local learning and full execution.** All ten fits produced held outputs. Each fitting run passed an optimization witness and gradient checks.

### 2.4 Reading it

- Same-vertebra links represent 406,135 / 411,532 (98.69%) qualified held graph edges. Near-ceiling affinity average precision carries limited information about identifying the few negative edges.
- Foreground distinguishes qualified lumbar from qualified Sacrum and includes measured Sacrum confidence as an actor channel. This does not establish general soft-tissue rejection.

### 2.5 Files

| File | Contents |
|---|---|
| [model.py](model.py), [train.py](train.py) | Network, augmentation, training and held inference |
| [test_volumetric.py](test_volumetric.py) | Three passing physical geometry, pair symmetry and Sacrum gating tests |
| [aggregate receipt](evidence/aggregate_receipt.json) | Checkpoint SHA-256, fold counts and source fingerprints |

## 3. Anonymous decode — does local affinity improve fixed anatomy correctness?

`evaluate.py` decodes actor geometry before opening evaluator references, then scores unchanged fixed and native domains.

**Criterion.** Improve V34's fixed-domain part-side-level score and retain at least 99% of its historical correctness for advancement.

### 3.1 Method

- Admitted points use measured lumbar parts and foreground ≥0.50. Linked spatial candidate edges require adjusted affinity ≥0.58, using the learned boundary and embedding heads.
- A connected component must contain at least 12 measured vertices. Its allowable longitudinal extent is the fitting-only 90th percentile of observed instance width plus 4 mm. The 25-mm actor graph samples both local and longer-rank neighbors.
- A qualifying measured Sacrum anchor and fitting-only distances determine absolute order. The unnumbered result abstains. A separate fallback uses the incumbent at abstentions.
- Laterality and anatomical parts come from the same frozen V34 observations in all arms. The exact fixed domain retains 27,610 / 28,138 lumbar correspondences. Differences use 10,000 paired anatomy bootstrap resamples.

### 3.2 Setup

| Setting | Value |
|---|---|
| Scoring | Slurm 56206345 afterany 56206172, 2 cores, 6 GiB, 0:30 |
| Denominators | 44 held anatomies per arm, 28,138 fixed lumbar, 82,788 fixed full, 54,147 qualified native lumbar |
| Total allocated compute | 0.117 L4-hours and 0.328 CPU core-hours |

```bash
sbatch --parsable --dependency=afterany:56206172 \
  experiments/multi_anatomy/stage1_v41/volumetric_instances/score.sbatch unet3d residual3d
python -m experiments.multi_anatomy.stage1_v41.volumetric_instances.evaluate \
  --cache artifacts/stage1-v41/volumetric_instances/cache --fits artifacts/stage1-v41/volumetric_instances/unet3d \
  --historical /blue/lampotan/share/vinhnguyen1/cssalt-sonogym/artifacts \
  --out artifacts/stage1-v41/volumetric_instances/unet3d/scored
```

### 3.3 Results

| Arm | Fixed lumbar joint | Δ bins | Paired 95% Δ CI, pp | V34 lumbar preserved | Native joint |
|---|---:|---:|---:|---:|---:|
| V34 | 23,272 / 28,138 (82.71%) | 0 | [0, 0] | 100% | 46,730 / 54,147 (86.30%) |
| U-Net 3D | 9,250 / 28,138 (32.87%) | −14,022 | [−57.25, −42.59] | 38.31% | 18,547 / 54,147 (34.25%) |
| Residual 3D | 9,774 / 28,138 (34.74%) | −13,498 | [−56.05, −39.78] | 40.27% | 19,675 / 54,147 (36.34%) |
| U-Net with fallback | 21,497 / 28,138 (76.40%) | −1,775 | [−11.22, −2.44] | 90.94% | 43,064 / 54,147 (79.53%) |
| Residual with fallback | 21,362 / 28,138 (75.92%) | −1,910 | [−11.52, −2.85] | 90.06% | 42,862 / 54,147 (79.16%) |

| Anonymous grouping | Predicted instances | IoU ≥0.50 | IoU ≥0.75 | Split / merge | Purity | Completeness |
|---|---:|---:|---:|---:|---:|---:|
| V34 | 213 | 201 / 215 | 183 / 215 | 6 / 8 | 25,469 / 26,301 (96.84%) | 25,529 / 27,610 (92.46%) |
| U-Net 3D | 377 | 169 / 215 | 95 / 215 | 120 / 41 | 25,337 / 27,233 (93.04%) | 19,901 / 27,610 (72.08%) |
| Residual 3D | 375 | 165 / 215 | 96 / 215 | 121 / 47 | 25,085 / 27,170 (92.33%) | 20,064 / 27,610 (72.67%) |

**Verdict: fail.** Both trained 3D models overfragmented measured vertebrae. Direct numbering abstained on 14,812 and 14,067 matched lumbar bins respectively, and incumbent fallback retained less than 91% of previously correct lumbar predictions.

### 3.4 Reading it

- Direct U-Net and residual gained 334 and 403 previously incorrect bins while damaging 14,356 and 13,901 previously correct bins. The respective fallback variants damaged 2,109 and 2,313 previously correct bins.
- The separately trained PointNet centered branch scored 20,113 / 28,138 (71.48%) after the shared anchor coordinate correction, with 315 matched lumbar abstentions. Its unordered neighborhood variant scored 14,970 / 28,138 (53.20%). For context, residual 3D direct numbering reached 9,774 / 28,138 (34.74%) with 14,067 abstentions. U-Net fallback used V34 whenever it abstained and therefore answers a different question than direct PointNet.
- The PointNet report evaluates its instance metrics on a larger native measured support of 191,342 qualified points. This report's instance metrics use 27,610 matched fixed lumbar bins. The fixed joint denominator and frozen forensics support the workflow comparison, while the IoU counts across these two representations use different domains.
- Sparse voxel, point-voxel and 1-mm alternatives were optional beyond the two completed primary arms. They received no fit here. Preserve the V34 reference.

### 3.5 Files

| File | Contents |
|---|---|
| [evaluate.py](evaluate.py) | Actor-only graph and fixed scorer |
| [aggregate receipt](evidence/aggregate_receipt.json) | Aggregate statistics and held output fingerprints |
| `artifacts/stage1-v41/volumetric_instances/{unet3d,residual3d}/scored` | Private per-anatomy rows and measured maps |
| `artifacts/stage1-v41/volumetric_instances/figures` | Private coronal and multi-view measured illustrations |

## 4. Calibrated merge revision — can the decoder recover fragmented instances?

`merge_revision.py` reevaluates the original two checkpoints and keeps primary B2 results separate.

**Criterion.** Test whether the revised decoder improves direct and fallback numbering on the unchanged 44 outer cases after selection solely on inner-validation anatomy.

### 4.1 Method

- Forms component descriptors from the median measured longitudinal positions and the mean normalized anonymous embedding. The candidate rule allows physical bridges up to 35 mm and preserves the fit-only maximum component width.
- The fixed grid tests a no-op, 0.20 or 0.30 times fitting spacing for allowable longitudinal separation, and prototype cosine minima of 0.60 or 0.78. Validation sums IoU 0.50 and IoU 0.75 matches first, then breaks ties by IoU 0.75, native accepted levels and split count. Exact ties keep the original graph.
- Uses original held model outputs for the final replay. Weights, fixed scoring, measured support and actor-level Sacrum evidence remain the historical B2 settings.

### 4.2 Setup

| Run | Value |
|---|---|
| Decoder-only inference | Slurm 56210047, 1 L4 and 2 CPU cores, 1:04, completed 0:0 |
| Checkpoints | Original 5 U-Net and 5 residual fits |
| Additional allocation | 0.018 L4-hours and 0.036 CPU core-hours |
| Scoring | Same 44 paired anatomy cases, unchanged 28,138 lumbar fixed bins |

```bash
sbatch --parsable experiments/multi_anatomy/stage1_v41/volumetric_instances/merge_revision.sbatch
python -m experiments.multi_anatomy.stage1_v41.volumetric_instances.merge_revision \
  --cache artifacts/stage1-v41/volumetric_instances/cache --fits artifacts/stage1-v41/volumetric_instances/unet3d \
  --historical /blue/lampotan/share/vinhnguyen1/cssalt-sonogym/artifacts \
  --out artifacts/stage1-v41/volumetric_instances/unet3d/merge_revision --architecture unet3d
# Repeat with residual3d as the architecture and path suffix.
```

### 4.3 Results

| Arm | Original fixed joint | Revised fixed joint | Δ bins | Paired Δ CI, pp | Observed splits before → after |
|---|---:|---:|---:|---:|---:|
| U-Net direct | 9,250 | 9,472 | +222 | [+0.09, +1.73] | 120 → 114 |
| Residual direct | 9,774 | 10,065 | +291 | [+0.28, +1.92] | 121 → 107 |
| U-Net fallback | 21,497 | 21,412 | −85 | [−0.95, +0.04] | 120 → 114 |
| Residual fallback | 21,362 | 21,251 | −111 | [−1.10, +0.01] | 121 → 107 |

**Verdict: partial recovery of direct numbering.** Merging reduced fragmentation and improved both direct decoders. Both fallback routes declined, and no variant approaches the V34 threshold.

### 4.4 Reading it

- Residual IoU ≥0.75 increased from 96 / 215 to 108 / 215, and matched-bin abstention fell from 14,067 to 13,596. V34 achieves 183 / 215 IoU ≥0.75.
- The replay tests a concrete decoding mechanism discovered after the primary failure. Its outer folds are still development-exposed, so the result is exploratory.

### 4.5 Files

| File | Contents |
|---|---|
| [merge_revision.py](merge_revision.py) | Frozen candidate grid and validation criterion |
| [aggregate merge evidence](evidence/merge_revision.json) | Selected per-fold settings and 10,000 paired-resample intervals |

## 5. Fold 4 candidate provenance — can this bank support a nested learned selector?

`audit_ancestry.py` verifies inherited detector and semantic training sources. `nested.py` builds one fixed-epoch U-Net candidate bank for an unstacked diagnostic.

**Criterion.** Entire inherited feature/semantic fit ancestry must exclude the outer population for the B1.4 selector to fit on this bank.

### 5.1 Method

- Restricted the new U-Net fitting to 27 fold-4 fitting anatomies for 30 prespecified epochs. The resulting checkpoint is sealed before reading the 9 candidate-source and 8 outer images. The original 100-epoch cosine horizon applies to these first 30 epochs. No source or test reference enters candidate generation.
- Independently verified the pinned J-Long/J1 checkpoint and its 16 fitting anatomies. Traced archived relationship-probability evidence to the actual V16.2 fit receipts used by the E0 actor replay.

### 5.2 Setup

| Run | Value |
|---|---|
| Fixed-epoch fitting and actor prediction | Slurm 56208993 afterany 56207397, 1 L4, 2 CPU cores, 0:29 |
| Measured candidate holds | 9 source and 8 outer anatomy actors |
| Fixed updates | 810 |
| Conditional outer domain | 5,153 fixed lumbar and 14,691 fixed full-domain bins, measured lumbar support 5,041 |
| Allocated training and prediction | 0.008 L4-hours and 0.016 CPU core-hours |

```bash
sbatch --parsable --dependency=afterany:56207397 \
  experiments/multi_anatomy/stage1_v41/volumetric_instances/nested.sbatch
python -m experiments.multi_anatomy.stage1_v41.volumetric_instances.nested \
  --cache artifacts/stage1-v41/volumetric_instances/cache \
  --out artifacts/stage1-v41/volumetric_instances/nested --fold 4
```

### 5.3 Results

| Fold 4 unstacked diagnostic | Correct lumbar bins | Gains / damage relative to V34 |
|---|---:|---:|
| V34 | 3,254 / 5,153 | 0 / 0 |
| Fixed U-Net direct | 1,118 / 5,153 | 76 / 2,212 |
| Fixed U-Net with V34 abstention fallback | 3,200 / 5,153 | 76 / 130 |

**Verdict: B1.4 learned selection blocked.** J-Long/J1 was fitted on 3 of the 8 outer test and 2 of the 9 source anatomies, and each of the six archived relationship fit stages contains 3–5 outer anatomies. The new fixed-epoch fit itself excludes source and outer anatomy. The measured diagnostic is conditional on the historic observations and cannot substantiate whole-stack nested generalization.

### 5.4 Reading it

- The archived cortical detector fits for fold 4 do not overlap its eight outer anatomies, but their fit membership overlaps different source anatomies in the candidate-source cohort.
- The frozen incumbent remains the adoption reference. The potential nested selector was never fitted, and the candidate-bank run is neither a trained selector nor a selector failure.

### 5.5 Files

| File | Contents |
|---|---|
| [ancestry audit](evidence/nested_ancestry.json) | Aggregate J-Long and V16.2 overlaps and provenance hashes |
| [fold 4 evidence](evidence/nested_fold4.json) | Fixed checkpoint identity, fold counts, update count and aggregate diagnostic |
| [score_nested.py](score_nested.py) | Conditional unstacked evaluation |
