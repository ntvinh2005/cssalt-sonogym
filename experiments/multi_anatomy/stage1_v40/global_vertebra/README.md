# V40 learned global vertebral structure

C2 and C3 learn anonymous vertebral centers and neighboring transition proxies from calibrated registered raster ultrasound. C2R isolates a training-objective change using independent measured Sacrum negatives in the fitting anatomies.

## Result

**The Sacrum-negative objective materially improves anonymous center and boundary detection over C2. The global grouping still trails the V34 incumbent at instance matching.**

| Study | Actual fits | Held anatomy predictions | Center P/R at 8 mm | Boundary P/R at 8 mm | Anonymous IoU .50/.75 matches |
|---|---:|---:|---:|---:|---:|
| V34 fitted historical control | Historical | 44 | Different representation | Different representation | 201/183 |
| C2 coronal model | 5 | 44 | 64.49% / 83.57% | 69.89% / 77.38% | 187/171 |
| C3 coronal and sagittal global model | 5 | 44 | 58.44% / 84.51% | 75.42% / 80.36% | 189/174 |
| C2R matched C2 plus Sacrum negatives | 5 | 44 | 86.45% / 86.85% | 78.09% / 82.74% | 191/175 |

All results are cross-validated within previously exposed simulation anatomies. The learned localization targets and errors are longitudinal, in millimeters. No hidden anatomy is added to the measured support.

## 1. Registered representations and independent fitting

Run `cache.sbatch` to build the actor and reference caches, then `train.sbatch` to fit and predict held anatomies.

**Criterion.** All inputs originate in sealed calibrated observations, all test anatomies are excluded from the applicable fit, and the fixed 2 mm joint domain stays intact.

### 1.0 Quantities

| Quantity | Meaning | Source |
|---|---|---|
| Longitudinal center | Median world x of at least 12 independently qualified measured reference bins assigned to a vertebra | V17 frozen reference and E0 matching |
| Boundary proxy | Midpoint between adjacent qualified longitudinal centers | Fitting-only derived quantity |
| Measured grouping IoU | Intersection over union on the same matched historical lumbar bins after one-to-one instance matching | V17/E0 fixed domain |
| Under 20% | Catastrophic per-anatomy joint rate | Historical safeguard |

### 1.1 Method

- Use the archived V3 percentile-normalized B-mode raster and exactly calibrated image poses. Take every frame and every other in-plane pixel at a 1 mm raster sampling scale into a 1.5 mm fixed world lattice with 256×128×128 dimensions. Center the physical window from the observed E0 point-cloud quantiles. The original cloud and stable vertex indices remain available.
- The actor projects along depth and transverse directions. Channels are mean and maximum intensity, four depth slab means, clipped log sample count, observed lane fraction, observation mask, raw measured bone confidence and frozen measured Sacrum-part confidence. The validated geometry transforms the image-only observations back into the original world frame with maximum reprojection error 0.00003463 mm.
- Finalize actor files and hashes before opening any reference. Check the cloud against the original E0 indices at 2 mm, derive scoped center and boundary targets from qualified observed points, and mask missing or ambiguous longitudinal ranges. Boundaries are anatomy-informed proxies, with no radiographic boundary truth assumption.
- Stratify five outer folds by historical simulation cohort. In each fold use a separate validation bucket. Fit sizes are 26, 26, 26, 27 and 27. Evaluation sizes are 9, 9, 9, 9 and 8. Cache receipts record the upstream detector fitting membership and confirm zero self-fitting cases. Old upstream actor evidence remains frozen.
- C2 uses a compact convolutional coronal encoder. C3 adds a complementary sagittal encoder with physically aligned longitudinal feature fusion. Encoder features feed a six-block dilated longitudinal residual decoder. The heads are center and boundary Gaussian heatmaps at sigma 4 and 3 mm, and visible lumbar foreground. Train using weighted masked BCE with foreground weight 0.5. Training-only augmentations are aligned longitudinal translations up to 15 mm and intensity multipliers in [0.92, 1.08].
- Use AdamW at 0.0003, weight decay 0.0001, batch size 6, cosine decay to 0.00003, 100 epochs maximum, and patience of 15 epochs after at least 24 epochs. Fitting seeds are 40108–40112. Select the checkpoint by inner-validation center plus boundary F1 and choose the operating threshold for each head from 0.20, 0.30, 0.40, 0.50 and 0.60 without opening the held references. Peak separation is 14 mm.
- Match center and boundary proxies within 8 mm with one-to-one assignment. Assign an observed point to at most one anonymous group using center distance, and when enabled, detectable inter-center boundaries and fitting-only part-specific axial offsets. The conversion from the cranial-positive historical anchor to world x precedes automatic absolute numbering. The archive preserves the original geometric side. Grouping comparisons report anonymous results before attaching a measured anchor.

### 1.2 Setup

| Input | Value |
|---|---|
| Historical artifacts | `/blue/lampotan/share/vinhnguyen1/cssalt-sonogym/artifacts`, V3 acquisition and V17 references |
| Incumbent | `/orange/lampotan/shared/vinhnguyen1/sonogym-v34/repair/actor_seal.json` |
| Registered cache | `artifacts/stage1-v40/global_vertebra/cache` |
| Cache and C2 | Slurm 56193437 and 56193719, completed 66 s CPU and 21 s GPU elapsed |
| C3 | Slurm 56193945, completed 15 s GPU elapsed |
| Source revision | V39 72cf1dd9acaf26737048ebfb39fdc4dd5e05a766 ancestor, executed SHA-256 hashes in scheduler logs |
| CPU scoring | 56193946 failed on the empty boundary list. 56193982 recovered input typing. 56194990 adds the explicit historical/world anchor conversion and is the source for public endpoint results. Earlier private outputs are preserved. The coordinate-correct evaluator completed in 20 s. |

```bash
sbatch experiments/multi_anatomy/stage1_v40/global_vertebra/cache.sbatch
sbatch --dependency=afterok:56193437 --job-name=sg-v40-c2 experiments/multi_anatomy/stage1_v40/global_vertebra/train.sbatch 1
sbatch --dependency=afterany:56193800 --job-name=sg-v40-c3 experiments/multi_anatomy/stage1_v40/global_vertebra/train.sbatch 2
sbatch --dependency=afterany:56194951 experiments/multi_anatomy/stage1_v40/global_vertebra/evaluate_world.sbatch
```

All 44 sets of calibrated observations are retained, comprising 37,405 frames, 213 qualified centers and 168 neighboring boundary proxies. Seven of 220 possible centers fail the 12 measured-point qualification. For all arms the same 27,610 / 28,138 lumbar bins match original measured points.

### 1.3 Results

| Head | C2 matches/detected/qualified | C3 matches/detected/qualified | Matched error C2/C3 |
|---|---:|---:|---:|
| Center | 178/276/213 | 180/308/213 | 2.295 / 2.217 mm |
| Boundary | 130/186/168 | 135/179/168 | 2.284 / 2.164 mm |

| Historical-anchor numbering with incumbent fallback | Fixed lumbar joint | 95% paired change vs V34 | Gains / damage | Native joint |
|---|---:|---:|---:|---:|
| V34 incumbent | 23,272 / 28,138 (82.71%) | Reference | — | 46,730 / 54,147 |
| C2 | 19,358 / 28,138 (68.80%) | [−20.66, −7.66] pp | 265 / 4,179 | 38,607 / 54,147 |
| C3 | 19,640 / 28,138 (69.80%) | [−18.94, −7.29] pp | 355 / 3,987 | 39,235 / 54,147 |
| C2R | 20,099 / 28,138 (71.43%) | [−16.75, −6.08] pp | 414 / 3,587 | 40,168 / 54,147 |

**Verdict.** The learned representation detects longitudinal landmarks under anatomy-separated evaluation. The second view improves boundary discrimination, with more center false positives and V34 still stronger on complete ownership.

### 1.4 Reading it

- The best C2R historical-anchor fallback has 71.08% anatomy macro, 80.59% median, 53.11% lower quartile and 36.79% weakest-quartile mean. Nine cases improve and 29 deteriorate. Two fall below 20%. On matched lumbar bins, 692 remain unresolved versus 1,309 at V34, accompanied by lower joint correctness. Results with no fallback are 9,906, 10,628 and 10,777 joint bins for C2, C3 and C2R.
- The C2 and C3 fitting-only small-overfit losses fall from 1.552 to 0.910 and 1.700 to 1.025. Gradient checks reach all 36 and 50 trainable tensors, respectively. Those checks precede the held comparisons above.
- C2 raw center groups incur 87 splits and 46 merges versus V34's 6 and 8. Part-specific fitted axial offsets reduce counts to 11 and 10 for C2, and 13 and 11 for C3. Multiple local anatomical families are displaced longitudinally, so a single center x-coordinate alone can assign physically valid observations across a true division.
- The source cache compounds registered projections and slab means. The optional volumetric baseline requires a separately stored observed voxel grid and was not run with 26–27 fitting anatomies per fold. The actual C2, C3 and C2R comparisons isolate usable changes at this scale.

### 1.5 Files

| File | Content |
|---|---|
| [cache.py](cache.py), [model.py](model.py), [train.py](train.py) | Actor projections, network architectures and fitting |
| [evaluate.py](evaluate.py), [test_global.py](test_global.py) | Fixed/native scoring, stable point assignment and four regression checks |
| [evidence](evidence/) | Aggregate tables and checkpoint provenance. Individual simulated anatomy rows remain in the cluster outputs. |
| `artifacts/stage1-v40/global_vertebra/{c2,c3}/held` | Sealed held heatmaps per anatomy |
| `artifacts/stage1-v40/global_vertebra/figures` | Trained learning curves and representative held simulation panels |

## 2. Controlled objective revision

Run `revision.sbatch` to train C2R and compare held predictions with C2.

**Criterion.** Recover held-center precision with preserved recall, while retaining the prior fixed comparison and documenting any continued instance and numbering failures.

### 2.1 Method

In the same C2 fold and seed, add a negative mask for both event heads only on observed caudal x-bins with at least five qualified matched Sacrum reference points in ±1 voxel, no lumbar reference point in ±4 voxels, and a position at least 10 mm caudal of the last qualified lumbar center. All new negatives are fitting-only. Center and boundary validation and held metrics are unchanged. At every inner-validation fold, audit the old C2 predictions against those independently qualified negative positions before fitting C2R.

### 2.2 Setup

| Input | Value |
|---|---|
| Matched control | C2 five checkpoints 56193719 |
| C2R | Slurm 56194615, completed 26 s elapsed including standalone evaluator |
| Negative mask | 1,642–1,757 fitting positions per fold except fold 3 with 1,595 |
| Output | `artifacts/stage1-v40/global_vertebra/c2r` |
| Structure / endpoint controls | Same 44 anatomies, equal prior, same 2 mm fixed indices and original measured points |

```bash
sbatch --dependency=afterany:56193982 experiments/multi_anatomy/stage1_v40/global_vertebra/revision.sbatch
```

### 2.3 Results

Baseline inner validation placed 61 / 284 admitted center peaks in qualified Sacrum positions across 29 anatomy evaluations. C2R improves held center precision by 21.96 percentage points and recall by 3.29 points, and reduces matched longitudinal error from 2.295 to 2.114 mm. Boundary precision and recall improve by 8.20 and 5.36 points, with mean error falling from 2.284 to 2.087 mm. Paired bootstrap over 10,000 draws of anatomies gives center precision +21.96 points [15.74, 27.98], center F1 +13.85 [8.65, 18.98] and boundary F1 +6.90 [2.25, 11.63].

**Verdict.** Training at qualified Sacrum hard-negative positions addresses an observed failure mechanism and improves the intermediate detection task. It does not close the residual anonymous grouping gap to V34.

### 2.4 Reading it

- The best evaluator-only unique assignment of true names to the frozen learned partitions reaches 22,502, 22,798 and 22,674 joint bins for C2, C3 and C2R. An optimistic duplicate-name oracle reaches 22,631, 22,974 and 22,837, all below V34. This localizes a remaining limitation to partition quality, beyond measured-anchor quality.
- A better held detector does not guarantee end-to-end improvement. The strongest anonymous C2R decoder produces 191 IoU .50 matches and 175 IoU .75 matches on 215 groups. V34 remains at 201/183.
- All candidate grouping outputs are segmentation of existing measured points, with at most one vertebral assignment each. Neither learned head enumerates L1–L5 or directly classifies laterality.
- Confirmation remains unresolved. The 12 V39 metadata reserves still exist in the exact indexed TotalSegmentator v2.0.1 metadata, with zero overlap with this registered cache. We kept the scans unopened. No evidence from patient alias linkage, asset identity or independent coverage qualifies these reserves for confirmation.

### 2.5 Files

| File | Content |
|---|---|
| [revision.py](revision.py), [review.py](review.py) | Matched hard-negative fitting, validation mechanism audit and aggregate export |
| `artifacts/stage1-v40/global_vertebra/c2r/fold-*_hard_negatives.json` | Validation diagnostics |
| `artifacts/stage1-v40/global_vertebra/c2r/held` | Revised held probabilities and proposals |
| [partition ceiling](evidence/partition_ceiling.json) | Evaluator-only assignment control on fitted partitions |
| [Slurm receipts](evidence/slurm.psv) | Seven compute allocations, including the evaluator error and recovery |

The 15 completed fits used 62 allocated L4 GPU-seconds (0.0172 L4-hours) and 330 allocated CPU-seconds (0.0917 CPU-hours) across cache, fitting and evaluation, including the failed typing check. C2/C3/C2R used 1,090, 895 and 1,125 optimizer updates, respectively. Actor checks, evaluator and sample panels retain their own hashes and paths. To regenerate the public-safe files after the corrected scoring job, run

```bash
python -m experiments.multi_anatomy.stage1_v40.global_vertebra.review \
  --root artifacts/stage1-v40/global_vertebra \
  --output experiments/multi_anatomy/stage1_v40/global_vertebra/evidence
```
