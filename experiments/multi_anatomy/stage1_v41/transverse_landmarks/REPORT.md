# V41-B5 coronal and transverse landmarks

This study tests a coronal center heatmap, a two-stack transverse hourglass, and fixed global-local fusion on the same 44 simulation anatomies. The approach borrows view integration and stacked-hourglass landmarks from Gao et al. The available labels qualify TP, SAP and SP cortical landmark proxies. They do not qualify lamina landmarks. [Gao et al., Medical Physics](https://aapm.onlinelibrary.wiley.com/doi/10.1002/mp.70557)

## Result

**Both models fitted all five folds at each consistency weight. The best B5 result, supervised cross-view consistency, reached 15,893 / 28,138 fixed lumbar bins (56.48%), below V34 at 23,272 / 28,138 (82.71%).**

| Step | Measure | Criterion | Measured | Verdict |
|---|---|---|---|---|
| 1 | Actual learned view comparisons | Five complete fits at each consistency weight | 10 fits with coronal and transverse heads | Pass |
| 2 | Fixed-domain accuracy | Improve on V34 with preserved historical correctness | −7,379 bins for best B5 arm | Fail |

## 1. Learning from calibrated views — do the two representations optimize on anatomy-separated data?

`observations.py`, `model.py` and `train.py` define and fit the view-specific representations using the B2 actor observation lattice.

**Criterion.** Train both view representations and the confidence-gated consistency intervention with matching anatomy splits, valid masked supervision and complete held predictions.

### 1.0 Quantities

| Term | Definition |
|---|---|
| Transverse section | YZ slice of the registered 1.5-mm compound, pooled over the central and two neighboring longitudinal voxel layers |
| Coronal view | XY projection of the same compound, using mean normalized B-mode on the mean channel and maxima on the remaining peak channels |
| Qualified landmark | Nearest measured cortical voxel to the median YZ coordinate of at least two qualified TP, SAP or SP points for one anonymous owner and side within a section |
| Consensus center | Longitudinal peak from fixed 0.7 coronal and 0.3 local heatmap evidence |

### 1.1 Method

| Input view | Acquisition status |
|---|---|
| B-mode rasters and executed poses | Native simulated observations, recorded on the historical acquisition lanes |
| Coronal projection | Derived from the compounded, interpolated voxel lattice |
| Transverse sections | Derived orthogonal sections from the same acquired rasters, spaced every 3 mm |
| Separate transverse acquisition for independent confirmation | No such views used |

- New coronal supervision learns anonymous Gaussian center heatmaps in the XY plane. Gaussian standard deviation is 3.75 mm and centers are derived only from qualified measured ownership points during fitting.
- The transverse landmark network uses two stacked hourglasses with supervised intermediate heads. The target channels are TP, SAP and SP, each with Gaussian standard deviation 2.55 mm. Bilateral landmarks share a class channel. There is no learned left/right or absolute-level class.
- In both trained conditions the view-specific objective is masked, class-weighted heatmap BCE. The consistency condition adds weight 0.10 to Smooth L1 of paired longitudinal confidence in the two views, limited to anatomically qualified, aligned planes and confidence ≥0.20 in both heads. It uses fitting supervision and shared measured inputs. This is distinct from Gao et al.'s box-constrained semi-supervision.
- Kept the same initialization and planned budget across consistency conditions. Validation used only the sum of the two supervised losses. Early stopping changed realized exposures across conditions.

### 1.2 Setup

| Setting | Value |
|---|---|
| Training job | 56206582, 1 L4, 2 CPU cores, 12 GiB, completed in 3:47 |
| Source | `artifacts/stage1-v41/volumetric_instances/cache` sealed actor and separate supervised banks |
| Splits | Exact five B2/V40 fits, 44 development-exposed anatomies, held once each |
| Optimization | AdamW 0.0003, weight decay 0.0001, 50 epochs maximum, patience 10 and cosine floor 0.00003 |
| Initialization | Seed 41121 plus fold, no external pretrained weights |
| Batch | One full coronal map and eight transverse sections per update |
| Parameter counts | 17,905 coronal and 33,954 stacked transverse |
| Held sections | 4,032 across 44 anatomies per condition |

```bash
sbatch --parsable --dependency=afterany:56206545 \
  experiments/multi_anatomy/stage1_v41/transverse_landmarks/fit.sbatch
python -m experiments.multi_anatomy.stage1_v41.transverse_landmarks.train \
  --cache artifacts/stage1-v41/volumetric_instances/cache \
  --out artifacts/stage1-v41/transverse_landmarks/fit \
  --epochs 50 --patience 10 --folds 0 1 2 3 4
```

### 1.3 Results

| Consistency weight | Completed fits | Selected epochs | Completed optimizer updates |
|---|---:|---|---:|
| 0 | 5 / 5 | 32, 26, 30, 23, 27 | 4,958 |
| 0.10 | 5 / 5 | 32, 26, 25, 23, 38 | 5,125 |

**Verdict: pass.** Each fold completed the bounded overfit witness, training, checkpoint selection and held actor heatmap generation for both learned architectures.

### 1.4 Reading it

- Both view representations are re-formattings of the same measurements. Their agreement is complementary evidence within an acquisition, not independent-view validation.
- Labels are posterior landmark proxies tied to measured support. A positive response outside qualified evaluator support remains unknown.

### 1.5 Files

| File | Contents |
|---|---|
| [observations.py](observations.py), [model.py](model.py), [train.py](train.py) | Geometry, target generation and fitting |
| [aggregate receipt](evidence/aggregate_receipt.json) | Ten fit receipts, SHA-256 values and metrics |

## 2. Held outcomes — do local landmarks and coronal context improve numbering?

`evaluate.py`, run by `score.sbatch`, decodes posterior surface candidates and numbers anonymous groups through the qualified measured Sacrum anchor.

**Criterion.** Compare like-for-like with the historical C2R coronal control and require improvement over V34, with at least 99% preserved historical correctness for advancement.

### 2.1 Method

- For transverse landmarks, used threshold 0.45, local maxima and 6-mm same-class nonmaximum separation. Held TP, SAP and SP matching used 4.5 mm within the sampled transverse section and qualified support. Reported predictions outside that support separately.
- Center detection uses longitudinal peaks separated by at least 18 mm and prominence ≥0.07. The fixed thresholds for coronal, transverse-only and joint are 0.40, 0.40 and 0.38. Center matching uses 8 mm.
- The global-local arm adds measured local evidence after agreement with a measured cortical vertex within 4.5 mm. Physical postprocessing uses the same fit-only spacing and Sacrum distance priors for all arms. All groups allow abstention.
- B5.0 reruns the archived V40 C2R center predictions through this exact B5 decoder. Its downstream number is a matched replay and differs from its original V40 downstream. Its checkpoint and center predictions are unchanged.
- The variants retain the original measured cloud, part and side labels, 2-mm fixed correspondence and 28,138 lumbar / 82,788 full-domain bins. Paired intervals resample 44 anatomies 10,000 times.

### 2.2 Setup

| Setting | Value |
|---|---|
| Scoring job | 56206921, afterok 56206582, 2 CPU cores, 8 GiB, completed in 0:40 |
| Resources | 0.063 L4-hours and 0.148 allocated CPU core-hours across B5 fit and scoring |
| Denominator | All 44 held simulation anatomies, 214 qualified center landmarks, 27,610 / 28,138 fixed measured lumbar bins visible |
| Private receipts and visualizations | `artifacts/stage1-v41/transverse_landmarks` |

```bash
sbatch --parsable --dependency=afterok:56206582 \
  experiments/multi_anatomy/stage1_v41/transverse_landmarks/score.sbatch
python -m experiments.multi_anatomy.stage1_v41.transverse_landmarks.evaluate \
  --cache artifacts/stage1-v41/volumetric_instances/cache \
  --fit artifacts/stage1-v41/transverse_landmarks/fit \
  --legacy /orange/lampotan/shared/vinhnguyen1/cssalt-sonogym-v40/artifacts/stage1-v40/global_vertebra/c2r \
  --historical /blue/lampotan/share/vinhnguyen1/cssalt-sonogym/artifacts \
  --out artifacts/stage1-v41/transverse_landmarks/scored
```

### 2.3 Results

| Arm | Matched centers / predicted / qualified | IoU ≥0.50 / ≥0.75 of 215 | Fixed lumbar joint | Paired 95% Δ CI vs V34, pp | V34 lumbar preserved |
|---|---:|---:|---:|---:|---:|
| V34 | — | 201 / 183 | 23,272 / 28,138 (82.71%) | Reference | 100% |
| B5.0 C2R coronal replay | 183 / 214 / 214 | 191 / 175 | 15,393 / 28,138 (54.71%) | [−37.96, −18.80] | 62.51% |
| B5.1 new coronal | 173 / 196 / 214 | 182 / 161 | 14,962 / 28,138 (53.17%) | [−40.15, −19.64] | 61.49% |
| B5.2 transverse SHN | 58 / 194 / 214 | 107 / 42 | 8,264 / 28,138 (29.37%) | [−61.58, −44.59] | 32.58% |
| B5.3 global-local fusion | 181 / 212 / 214 | 192 / 169 | 15,353 / 28,138 (54.56%) | [−38.74, −18.39] | 63.18% |
| B5.4 fusion with supervised consistency | 184 / 211 / 214 | 194 / 175 | 15,893 / 28,138 (56.48%) | [−36.81, −16.47] | 65.09% |

| B5.2 qualified local landmarks | Precision | Recall | Median error among matches | Predictions outside qualified support |
|---|---:|---:|---:|---:|
| TP | 1,405 / 2,340 (60.04%) | 1,405 / 1,940 (72.42%) | 1.5 mm | 13,112 |
| SAP | 909 / 1,548 (58.72%) | 909 / 1,225 (74.20%) | 1.5 mm | 13,030 |
| SP | 1,391 / 2,151 (64.67%) | 1,391 / 1,808 (76.94%) | 1.5 mm | 13,334 |

**Verdict: fail for structural advancement.** B5.4 gains 540 bins over B5.3, with paired 95% CI −0.72 to +5.30 percentage points, and 500 bins over the matched C2R replay, with paired 95% CI −2.58 to +5.94 points. Neither paired interval excludes zero.

### 2.4 Reading it

- B5.4 left 5,882 / 27,610 matched lumbar bins unnumbered and damaged 8,125 bins that were correct under V34.
- A visible local posterior landmark may occur in several adjacent longitudinal sections. The standalone transverse salience route can find those local parts while missing anonymous vertebral centers.
- Qualified transverse precision does not estimate precision on unknown regions. The evaluator records these predictions but does not assign correctness to them.
- Preserve V34. B5 fitting separates anatomies, conditional on the inherited detector and semantic observation channels. No independent prospective anatomy or real anatomical reference was evaluated.

### 2.5 Files

| File | Contents |
|---|---|
| [evaluate.py](evaluate.py) | Frozen common scorer and view-fusion actor |
| [aggregate receipt](evidence/aggregate_receipt.json) | Public aggregate results and paired intervals |
| `artifacts/stage1-v41/transverse_landmarks/scored` | Private per-anatomy rows, landmarks, and numbered vertex maps |
| `artifacts/stage1-v41/transverse_landmarks/figures` | Private acquired/compounded ultrasound and reference/probability overlays |
