# Model B V5.1 recovery on measured posterior ultrasound surfaces

This campaign repairs the V5 training and supervision pipeline on frozen nested Model A reconstructions. Inference uses only 3D measured geometry. Clinical validation remains NOT_ESTABLISHED.

## Result

**V5.1 removed the historical Sacrum-only collapse. The calibration-selected four-class recovery, R2-61, reached 93.1% retrospective anatomy-macro F1 versus 79.6% for frozen statistical geometry.** Expanded supervision passed a restricted lamina-only Other gate. On that five-class reference, the flat learned arm reached 85.4% and the hierarchical arm 83.2%. These remain retrospective development results from two anatomies.

| Decision | Observed evidence |
|---|---|
| Implementation learns minority classes | Both one-cloud objectives reached 100% fitting F1 by 200 updates |
| Minimum optimization | R0 leaves the historical Sacrum-only solution by step 100, after the historical termination at step 84 |
| Region usefulness | R2-61 recovers 44/63 historical part regions and has SAP F1 87.9% versus 54.0% for S1 |
| Readiness | More reliable complement references, independent anatomy confirmation and instance-specific boundary evidence are needed |


## 1. Collapse diagnosis — can the historical encoder learn?

`stage1_landmark_v51_overfit` instruments historical and class-balanced losses on the same archived s0010 cloud.

**Criterion.** Reach at least 95% training macro F1 on a single anatomy with the original four-class labels before running a full recovery. Treat this as an implementation criterion.

### 1.1 Method

- Verified all seven V5 checkpoint digests, prediction and evaluation receipts, supervision ordering, and the original review archive. The three V5-S2 histories select epoch 1 after six updates and stop at epoch 14 after 84 updates. Each recorded calibration epoch assigns all 2,997 labelled calibration vertices to Sacrum. Historical records contain aggregate fitting loss and calibration confusion, with no fitting class recall, calibration cross-entropy or gradient/update samples.
- Use the original base model, same s0010 measured cloud and supervision, and fixed seed 61. Disable augmentation and early stopping for 400 steps. Use AdamW at 0.0015 with weight decay 0.0001. Reuse global historical V5 weights for the weighted overfit arm. The equal-class loss reduces each class independently within the anatomy.
- Verify the IGNORE mask, output-to-label mapping, finite losses and gradients, relative neighborhoods, parameter updates by block, shape and index alignment, checkpoint reload, and calibration/evaluation computation. R0 checks reproduction of the historic collapse at step 84 under the archived multi-anatomy augmentation and optimizer before extending it.

### 1.2 Setup

```bash
root=/blue/lampotan/share/vinhnguyen1/cssalt-sonogym
runtime="$root-runtime"
v1="$root/artifacts/stage1-3d-landmark-detection-20261204"
v5="$root/artifacts/stage1-model-b-v5-20261204"
prior="$root/artifacts/stage1-scaled-bone-surface-20261204"
out="$root/artifacts/stage1-model-b-v5-1-20261204"
cd "$out/checkout"
sbatch --time=00:12:00 --output="$out/overfit-%j.log" hpg/jobs/stage1_landmark_v51.sbatch \
  "$runtime" -m workflows.multi_anatomy.stage1_landmark_v51_overfit "$v1" "$v5" "$out"
```

Job 54279333 used one L4, four cores and PyTorch 2.5.1+cu121. The original diagnostic configuration is `overfit_training.json`. The later augmentation-bank option does not affect unaugmented overfit.

### 1.3 Results

| s0010 original V5 | 84 updates | 150 updates | 400 updates | Selected step | GPU seconds |
|---|---|---|---|---|---|
| historical | 92.4% | 100.0% | 100.0% | 200 | 16.4 |
| balanced | 88.0% | 100.0% | 100.0% | 150 | 15.6 |

At step 84, R0's calibration distribution was [0, 0, 0, 9710], macro F1 18.4%. At step 100 it was [4385, 0, 1435, 3890], macro F1 34.4%. Finite gradients and nonzero updates in the local, middle, far and context blocks were recorded. No model tensor, class ordering or loss-mask defect was required to explain the failure in the reproduced setting.

**Verdict.** The encoder clears the controlled fitting criterion. The original optimization stopped while the historical configuration was still on a calibration plateau. Equal-class loss also breaks that plateau earlier in the recovered setup. This evidence does not identify a universal cause for every possible architecture or seed.


### 1.4 Reading it

- Under the tested historical recipe, the original implementation is capable of fitting minority classes. A majority-only checkpoint is compatible with a learning delay and cannot establish that the inputs lack anatomical information.
- The single cloud cannot separate generalization failure from fitting failure on other anatomies. Multi-anatomy controls in §3 address this.

### 1.5 Files

`historical_diagnosis.json`, `overfit/*/history.json`, `overfit/*/frozen.json`, `overfit/*/checkpoint.pt` and `regression.txt`.

## 2. Posterior supervision — what additional anatomical evidence was recovered?

`stage1_landmark_v51_data` constructs a separate, measured-index-aligned dataset and seals the Other decisions before fitting.

**Criterion.** Preserve the historical 4/1-anatomy fitting/calibration gate with at least 20 fused points and three source frames per qualifying anatomy. Admit Other only in a reviewed local patch with fixed native ownership and the original V5 echo and correspondence checks.

### 2.1 Method

- Keep the original V5 transfer and rejection masks. Audit the pinned Spine_Subregions schema and source-ray owner on the native and processed grids. Native body 1, pedicle 2, lamina 3 and IAP 7 are the candidate complement. Samples include deterministic random points per available subtype, spatially separated lamina patches and random boundary cases. Review native sagittal, coronal and axial CT, source B-mode and measured neighborhoods. Only conservatively identified lamina anchors were admitted. Record each decision and its reason. Keep other subtypes and mixed boundaries unresolved or rejected.
- An accepted local patch contains at most the original eligible rays on the same side, level and subtype within 4 mm of the anchor. Raw labels additionally require the same fused voxel and native subtype. Source CT, correspondence and spatial membership are supervised/evaluator data. Preserve S1 as unresolved. Sacrum remains processed code 25. Coarse lumbar ownership requires the archived qualified first-visible voxel from levels L1–L5, without assuming a fine class.
- Verified 65 source hashes for measured clouds and original CT/echo assets. Audit full CT exterior voxel owners, first-visible R1 and qualified R2 image rays, and raw/fused points independently. These are different physical quantities. The s1365 right-L4/L5 audit reprojects the entire archived footprint and checks same-volume ownership before the first-visible and echo gates.
- Anatomies remain s0010/s0878/s0461/s1361/s0058/s1391 fitting, s1365 calibration, s1336 and two s1082 sessions retrospective. The nested Model A ancestry is checked per session. Fitting/calibration status uses no retrospective performance. Existing V5 geometry tables supply RAS dimensions, median-center spacing, shape curvature proxies, normals, acquisition density and outlier rates.
- Apply the standing medical-technical reference v1.0, SHA-256 `fb402b21569c04a0b0ec868a81104d9a87378f9cde9d9b509aebda16a736ea71`, including REF-02/03/06, OBS-01/03/05/06, INFO-01/04/05 and MET-05/06. The new decisions are provisional project-agent review. They establish neither independent clinical annotation nor full Other segmentation.

### 2.2 Setup

```bash
sbatch --qos=anest-dept-b --cpus-per-task=2 --mem=11G --time=00:12:00 --output="$out/labels-%j.log" \
  hpg/jobs/multi_anatomy_stage1_cpu.sbatch "$runtime" \
  -m workflows.multi_anatomy.stage1_landmark_v51_data "$v1" "$v5" "$prior" "$out"
# After inspection, apply the versioned review to the sealed pending data.
sbatch --qos=anest-dept-b --cpus-per-task=2 --mem=8G --time=00:05:00 --output="$out/readiness-%j.log" \
  hpg/jobs/multi_anatomy_stage1_cpu.sbatch "$runtime" \
  -m workflows.multi_anatomy.stage1_landmark_v51_data "$v1" "$v5" "$prior" "$out" \
  --review experiments/multi_anatomy/stage1_model_b_v5_1/other_review.json
```

Jobs 54279444 and 54279681 used two cores. `supervision.json` records the reviewed patch radius, fixed selection seed, label codes and data-readiness thresholds.

### 2.3 Results

| Class | Fitting points / anatomies | Calibration points / anatomies | Retrospective points / anatomies | Status |
|---|---|---|---|---|
| TP | 3,558 / 6 | 417 / 1 | 1,304 / 2 | READY FOR PILOT |
| SAP | 813 / 6 | 192 / 1 | 416 / 2 | READY FOR PILOT |
| SP | 2,486 / 6 | 647 / 1 | 975 / 2 | READY FOR PILOT |
| Sacrum | 17,576 / 6 | 1,741 / 1 | 5,758 / 2 | READY FOR PILOT |
| Other | 337 / 5 | 33 / 1 | 132 / 2 | READY FOR PILOT |

Accepted 17 local reviewed lamina proposals, excluded 10 boundary proposals and retained 39 unresolved proposals. Recovered 502 fused and 4,259 matching raw Other measurements. Body, pedicle and IAP were inspected and remain unresolved. The training-side Other support is confined to five anatomies and twelve connected lamina components; one calibration anatomy contributes one component. The 14,001 original Other candidates were never adopted as a whole.

Exactly 36,385/107,125 (34.0%) fused vertices have a fine semantic label under V5.1 and 70,740/107,125 (66.0%) remain unknown. Coarse supervision covers 25,075 sacral and 37,459 lumbar vertices. S1 is recorded separately. The known coarse lumbar count exceeds the fine lumbar count because reliable vertebral ownership can survive while subregion membership is uncertain.

| Class | Unique CT exterior owners by anatomy | Sampled exterior owners by session | R1 rays | R2 rays | Admitted fused labels |
|---|---|---|---|---|---|
| TP | 15,175 | 10,517 | 84,895 | 73,359 | 5,279 |
| SAP | 10,126 | 7,184 | 21,724 | 17,799 | 1,421 |
| SP | 19,201 | 14,175 | 40,400 | 35,167 | 4,108 |
| Sacrum | 121,115 | 65,645 | 279,175 | 238,315 | 25,075 |
| Other | 139,326 | 77,076 | 152,912 | 127,235 | 502 |

The second column counts unique native-aligned processed-grid exterior voxel owners per anatomy. The footprint column counts only those owners intersected by archived planes, then sums by session. The R1/R2 columns count rays including repeated observations. Other is provisional native complement in the first four numerical columns and reviewed lamina patches in the last column. Those counts cannot be treated as full-surface reconstruction recall.

| Identity in s1365 | Plane frames / pixels | First-visible R1 | Qualified R2 | Matched A raw / fused | Admitted fused |
|---|---|---|---|---|---|
| L4_SAP_R | 25 / 2,726 | 29 | 23 | 19 / 8 | 5 |
| L4_TP_R | 0 / 0 | 0 | 0 | 0 / 0 | 0 |
| L5_SAP_R | 0 / 0 | 0 | 0 | 0 / 0 | 0 |
| L5_TP_R | 0 / 0 | 0 | 0 | 0 / 0 | 0 |

Under the frozen native mapping, both right TP levels and right L5 SAP have zero verified plane footprint in s1365. Right L4 SAP has progressively fewer echoes and measured matches before transfer rejection. The reviewed right calibration cap count remains zero. The historical fitting data contain bilateral observations of TP and SAP, with uneven levels and regional density. See the side-by-level tables for original and revised labels. The calibration gap does not support a reliable right-target operating point.

**Verdict.** Five-class pilot is admissible when Other is interpreted as the reviewed lamina subset. Reliable complement coverage and right-side calibration remain limited.


### 2.4 Reading it

- Posterior measurements cover partial cortices. Full CT region extent and the number of image rays cannot be interpreted as recovered complete anatomy.
- A retrospective side or level subgroup is not an input target. There are no learned left/right or vertebral-level classifiers in this campaign.
- Review of the remaining Other subregions can use existing archived evidence first. Three zero-footprint right-side calibration identities cannot be recovered by relaxing transfer gates on the same raster.

### 2.5 Files

`dataset.json`, `labels/*.npz`, `label_change_ledger.json`, `label_change_by_vertex.csv`, `distribution.csv`, `side_level_distribution.csv`, `label_review.json`, `*_Other_review.png`, and the frozen V5 inventory and geometry distribution.

## 3. Optimization and semantic models — which controlled changes repair collapse?

**Criterion.** Compare historical V5-S1/S2 and R0–R2 on identical four-class points. Compare E0–E2 on the same reviewed Other subset and original four classes, reporting the four-class legacy mask separately. Check SAP recall and region quality alongside macro F1.

### 3.1 Method

- R0 keeps V5's EdgeConv and historical weighted loss. R1 changes only the class reduction. R2 adds actual 4/8/16 mm radius candidate sets and bounded spatial sampling. One measured self point is always valid. At each radius the sampler retains the closest inner-half and farthest outer-half point per observed octant. Mask empty slots at aggregation. R2-region equalizes connected-region means within each semantic class.
- E0 is the historical statistical representation fitted to the expanded labels. E1 is the flat radius-aware model. E2 uses two coarse and four conditional fine logits, separately masked and equally weighted. Predict the five-class result from the predicted coarse probability times conditional fine probability, with no oracle gate.
- Each six-step pass samples all fitting anatomies. Equal-class reduction gives 1/4 weight to each present class on original data. The historical loss leaves approximately half of its weighted contribution with Sacrum. Region balancing compares equal component weight against point-wise reduction.
- Reuse the original V5 augmentations for the first 84 steps for matching seeds. Cache the resulting 14 augmented inputs per fitting anatomy and draw from that bank for later steps in every arm. This preserves the original first 84 updates in R0 and controls the augmentation data across later comparisons. The extended schedule does not isolate duration from continuing with a finite bank beyond step 84.
- AdamW uses a fixed 0.0015 learning rate and 0.0001 decay. Minimum 350 and maximum 750 steps, 50-step evaluation and 250-step patience. Also measure steps 1, 6 and 84. Select checkpoints and the probability cutoff only on s1365. Record three R2 seeds and every failed run. Condition the region arm and expanded vocabulary on the frozen readiness decision.

### 3.2 Setup

```bash
sbatch --output="$out/recovery-%j.log" hpg/jobs/stage1_landmark_v51.sbatch "$runtime" \
  -m workflows.multi_anatomy.stage1_landmark_v51_experiment "$v1" "$v5" "$out" all
sbatch --dependency=afterok:54279824 --output="$out/evaluate-%j.log" \
  hpg/jobs/stage1_landmark_v51_review.sbatch "$runtime" "$v1" "$v5" "$prior" "$out"
```

Replace the dependency with the new training job ID when reproducing. Job 54279824 used one NVIDIA L4 and four cores for 15 min 22 s. Job 54279871 used two CPU cores for 1 min 21 s. All five Slurm jobs exited with code 0. See `training.json` and checkpoint receipts for the complete settings and seeds.

### 3.3 Results

| Arm | Parameters | Selected / total updates | Seconds | Peak allocated CUDA GiB | Legacy four F1 | Legacy four mIoU | Legacy balanced accuracy | Revised-mask F1 | Reviewed cap F1 | Legacy F1 before cutoff |
|---|---|---|---|---|---|---|---|---|---|---|
| V5-S1 | 34,060 | — | — | — | 79.6% | 68.7% | 83.7% | 79.6% | 53.8% | 79.4% |
| E0-61 | 34,117 | 700/750 | 51.4 | 0.22 | 86.0% | 75.9% | 88.4% | 76.2% | 48.2% | 86.1% |
| E1-61 | 65,801 | 600/750 | 112.8 | 1.61 | 91.5% | 84.9% | 93.0% | 85.4% | 65.3% | 91.3% |
| E2-61 | 65,858 | 600/750 | 113.1 | 1.61 | 90.2% | 82.6% | 92.8% | 83.2% | 65.6% | 89.8% |
| R0-61 | 65,744 | 750/750 | 34.0 | 1.17 | 80.4% | 68.9% | 84.9% | 80.4% | 63.9% | 80.4% |
| R1-61 | 65,744 | 750/750 | 33.4 | 1.17 | 76.0% | 63.7% | 85.4% | 76.0% | 64.2% | 75.5% |
| R2-113 | 65,744 | 700/750 | 112.9 | 1.61 | 95.2% | 91.0% | 96.4% | 95.2% | 87.1% | 95.0% |
| R2-257 | 65,744 | 600/750 | 113.6 | 1.60 | 94.6% | 89.8% | 94.8% | 94.6% | 73.2% | 94.5% |
| R2-61 | 65,744 | 650/750 | 112.2 | 1.61 | 93.1% | 87.4% | 95.7% | 93.1% | 73.2% | 93.1% |
| R2-region-61 | 65,744 | 650/750 | 112.7 | 1.61 | 90.3% | 82.7% | 93.9% | 90.3% | 73.2% | 89.4% |

Selected using s1365 alone, R2-61 was carried into the robustness analysis. Frozen S1 replay matched the prior anatomy-macro F1 at 79.6%. R1 improved SAP recall from 66.3% to 77.4% versus R0 while macro F1 fell from 80.4% to 76.0%. At matched duration, physical radius sampling raised that score to 93.1% and SAP recall to 93.3%. Region balancing reached 90.3% and matched the same number of regions. Connected supervised region sizes are unequal. P90/P10 spans 32.4 for SAP and 64.1 for TP, including small isolated components. All seeds and arms are retained.

| Arm | Class | Correct / predictions / reviewed or provisional reference | Precision | Recall | F1 | IoU |
|---|---|---|---|---|---|---|
| V5-S1 | TP | 1,190/1,452/1,304 | 82.0% | 91.3% | 86.4% | 76.0% |
| V5-S1 | SAP | 290/659/416 | 44.0% | 69.7% | 54.0% | 36.9% |
| V5-S1 | SP | 816/950/975 | 85.9% | 83.7% | 84.8% | 73.6% |
| V5-S1 | Sacrum | 5,096/5,340/5,758 | 95.4% | 88.5% | 91.8% | 84.9% |
| R2-61 | TP | 1,274/1,451/1,304 | 87.8% | 97.7% | 92.5% | 86.0% |
| R2-61 | SAP | 388/467/416 | 83.1% | 93.3% | 87.9% | 78.4% |
| R2-61 | SP | 939/1,002/975 | 93.7% | 96.3% | 95.0% | 90.5% |
| R2-61 | Sacrum | 5,498/5,533/5,758 | 99.4% | 95.5% | 97.4% | 94.9% |
| E0-61 | TP | 1,205/1,493/1,304 | 80.7% | 92.4% | 86.2% | 75.7% |
| E0-61 | SAP | 358/520/416 | 68.8% | 86.1% | 76.5% | 61.9% |
| E0-61 | SP | 836/951/975 | 87.9% | 85.7% | 86.8% | 76.7% |
| E0-61 | Sacrum | 5,138/5,320/5,758 | 96.6% | 89.2% | 92.8% | 86.5% |
| E0-61 | Other | 81/294/132 | 27.6% | 61.4% | 38.0% | 23.5% |
| E1-61 | TP | 1,272/1,447/1,304 | 87.9% | 97.5% | 92.5% | 86.0% |
| E1-61 | SAP | 380/495/416 | 76.8% | 91.3% | 83.4% | 71.6% |
| E1-61 | SP | 872/891/975 | 97.9% | 89.4% | 93.5% | 87.7% |
| E1-61 | Sacrum | 5,371/5,445/5,758 | 98.6% | 93.3% | 95.9% | 92.1% |
| E1-61 | Other | 104/208/132 | 50.0% | 78.8% | 61.2% | 44.1% |
| E2-61 | TP | 1,261/1,406/1,304 | 89.7% | 96.7% | 93.1% | 87.0% |
| E2-61 | SAP | 396/580/416 | 68.3% | 95.2% | 79.5% | 66.0% |
| E2-61 | SP | 854/893/975 | 95.6% | 87.6% | 91.4% | 84.2% |
| E2-61 | Sacrum | 5,255/5,299/5,758 | 99.2% | 91.3% | 95.1% | 90.6% |
| E2-61 | Other | 105/245/132 | 42.9% | 79.5% | 55.7% | 38.6% |

The last four columns use point-weighted counts. They are descriptive on the known mask. Expanded model results omit neither its Other predictions nor errors on verified non-Other points. For the historical mask, incorrect Other predictions enter the unknown column as misses. On the revised mask the Other positives come only from the reviewed lamina patches.

| Session | Radius mm | Candidate count, median | Sampled count, V5 / V5.1 | Maximum sampled distance, median V5 / V5.1 mm |
|---|---|---|---|---|
| s1082 | 16 | 380.0 | 16 / 15 | 7.1 / 16.0 |
| s1082 | 4 | 26.0 | 11 / 10 | 3.7 / 3.9 |
| s1082 | 8 | 106.0 | 16 / 14 | 6.9 / 8.0 |
| s1082_recovery | 16 | 411.0 | 16 / 15 | 7.3 / 16.0 |
| s1082_recovery | 4 | 25.0 | 11 / 10 | 3.7 / 3.9 |
| s1082_recovery | 8 | 101.0 | 16 / 13 | 6.9 / 8.0 |
| s1336 | 16 | 374.0 | 16 / 14 | 7.6 / 16.0 |
| s1336 | 4 | 24.0 | 11 / 10 | 3.7 / 3.9 |
| s1336 | 8 | 92.0 | 16 / 13 | 7.1 / 8.0 |

On s1082 recovery, 16 mm neighborhoods reached at least 80% of their nominal radius at 99.3% of vertices with R2 versus 5.9% with the historical fixed ranks. Building that graph took 3.45 s versus 0.22 s in the CPU geometry audit. Recorded single-cloud prediction ran in 0.63–1.83 s across the three retrospective sessions for R2-61 and 0.36–0.99 s for S1. These study timings include preparation in a batched experiment and are not deployment benchmarks.

**Verdict.** The historical weighted encoder improves with longer fitting. The class-balanced and radius interventions are separated on identical historical supervision. The physical coverage gain at 16 mm is directly measured and its performance contribution is assessed by R1 versus R2. Five-class flat and hierarchical outcomes concern a limited Other definition.


### 3.4 Reading it

- A successful single-cloud experiment and recovery on s1365 support a training diagnosis. Retrospective comparisons cover two previously studied anatomies and do not establish independent generalization.
- Coverage and geometric representation change together in R2. The radius audit separates wider sampled support from any change in label accuracy.
- The mixed-level proportions of reviewed lamina patches limit the interpretation of five-class scores.

### 3.5 Files

`models/*/history.json`, `models/*/checkpoint.pt`, `models/*/frozen.json`, `prediction_seal.json`, `effective_contributions.json`, `optimization_steps.png`, `*_optimization.png` and `radius_coverage.png`.

## 4. Regions and robustness — what can move forward?

**Criterion.** Require coherent measured regions, interpretable SAP errors and stability on actually rerun perturbations. Hold vertebral-instance training until semantic and instance supervision justify it.

### 4.1 Method

- Keep the V5 region rule with a 4 mm neighborhood, at least 12 measured points, and one-to-one match at IoU ≥0.25 over labelled measurements. Keep unresolvable clusters explicit. A connected patch is a part region, not a complete vertebral instance.
- Score each semantic class on provisionally transferred and reviewed subsets, mask indefinite support and count confident assigned unknown geometry separately. Preserve five-class Other output as a miss on the historical four-class mask.
- Use the calibration-selected noncollapsed recovery arm and V5-S1 for actual inference reruns under translation, rotation, 35% random dropout, thinning, lane removal, missing band and half context. Compare on the retained indices.
- Extend the existing measured-point viewer with original/revised, coarse/fine, confidence, error and cluster displays. The blinded mode exports measured point indices and cloud hashes. No human annotations were collected.

### 4.2 Setup

Use the scoring and review job in §3.2. Frozen actor predictions are stored separately from revised and historical references. Viewer rendering uses the original measured geometry for every arm.

### 4.3 Results

| Arm | Mask | Region precision | Region recall | Matched IoU | Merged | Fragmented | Unresolved |
|---|---|---|---|---|---|---|---|
| E0-61 | historical | 41/53 (77.4%) | 41/63 (65.1%) | 83.0% | 5 | 0 | 142 |
| E0-61 | revised | 44/62 (71.0%) | 44/67 (65.7%) | 82.2% | 5 | 0 | 159 |
| E1-61 | historical | 44/50 (88.0%) | 44/63 (69.8%) | 87.4% | 5 | 0 | 98 |
| E1-61 | revised | 47/55 (85.5%) | 47/67 (70.1%) | 87.3% | 5 | 0 | 109 |
| E2-61 | historical | 43/50 (86.0%) | 43/63 (68.3%) | 85.7% | 6 | 0 | 100 |
| E2-61 | revised | 46/55 (83.6%) | 46/67 (68.7%) | 84.9% | 6 | 0 | 114 |
| R0-61 | historical | 43/65 (66.2%) | 43/63 (68.3%) | 79.3% | 5 | 0 | 116 |
| R1-61 | historical | 43/76 (56.6%) | 43/63 (68.3%) | 80.6% | 5 | 0 | 123 |
| R2-113 | historical | 45/48 (93.8%) | 45/63 (71.4%) | 88.8% | 5 | 0 | 81 |
| R2-257 | historical | 44/49 (89.8%) | 44/63 (69.8%) | 88.2% | 5 | 0 | 97 |
| R2-61 | historical | 44/48 (91.7%) | 44/63 (69.8%) | 88.1% | 5 | 0 | 97 |
| R2-region-61 | historical | 44/51 (86.3%) | 44/63 (69.8%) | 86.2% | 6 | 0 | 93 |
| V5-S1 | historical | 39/64 (60.9%) | 39/63 (61.9%) | 80.7% | 6 | 0 | 116 |

| Arm | Subgroup | Historical point recall | Reviewed overlap recall |
|---|---|---|---|
| V5-S1 | L4_TP_R | 99/115 (86.1%) | 19/19 (100.0%) |
| R2-61 | L4_TP_R | 114/115 (99.1%) | 19/19 (100.0%) |
| E1-61 | L4_TP_R | 112/115 (97.4%) | 19/19 (100.0%) |
| E2-61 | L4_TP_R | 108/115 (93.9%) | 19/19 (100.0%) |
| V5-S1 | L4_SAP_R | 64/67 (95.5%) | 0/0 (N/A) |
| R2-61 | L4_SAP_R | 67/67 (100.0%) | 0/0 (N/A) |
| E1-61 | L4_SAP_R | 67/67 (100.0%) | 0/0 (N/A) |
| E2-61 | L4_SAP_R | 67/67 (100.0%) | 0/0 (N/A) |
| V5-S1 | L5_TP_R | 57/58 (98.3%) | 5/5 (100.0%) |
| R2-61 | L5_TP_R | 57/58 (98.3%) | 5/5 (100.0%) |
| E1-61 | L5_TP_R | 57/58 (98.3%) | 5/5 (100.0%) |
| E2-61 | L5_TP_R | 55/58 (94.8%) | 5/5 (100.0%) |
| V5-S1 | L5_SAP_R | 32/48 (66.7%) | 11/25 (44.0%) |
| R2-61 | L5_SAP_R | 48/48 (100.0%) | 25/25 (100.0%) |
| E1-61 | L5_SAP_R | 46/48 (95.8%) | 24/25 (96.0%) |
| E2-61 | L5_SAP_R | 48/48 (100.0%) | 25/25 (100.0%) |

| Session | Predicted coarse macro F1 | Fine F1 under offline oracle lumbar mask | Fine F1 end to end |
|---|---|---|---|
| s1082 | 89.7% | 48.7% | 48.3% |
| s1082_recovery | 94.2% | 87.9% | 88.1% |
| s1336 | 95.2% | 92.5% | 92.9% |

| Arm | Perturbation | Mean vertex agreement across sessions | Matched macro-F1 change range, percentage points |
|---|---|---|---|
| V5-S1 | lane_dropout | 93.6% | -2.1 to -0.5 |
| V5-S1 | missing_band | 85.1% | -8.4 to -2.8 |
| V5-S1 | random_dropout | 91.5% | -1.8 to -0.4 |
| V5-S1 | reduced_context | 80.0% | -28.5 to -1.4 |
| V5-S1 | reduced_density | 85.0% | -3.0 to -1.1 |
| V5-S1 | rotation | 80.9% | -10.2 to -1.2 |
| V5-S1 | translation | 100.0% | +0.0 to +0.0 |
| R2-61 | lane_dropout | 91.5% | -2.7 to -1.1 |
| R2-61 | missing_band | 88.5% | -7.9 to -1.0 |
| R2-61 | random_dropout | 87.8% | -2.4 to +0.6 |
| R2-61 | reduced_context | 68.3% | -10.3 to -3.2 |
| R2-61 | reduced_density | 83.8% | -4.1 to +1.3 |
| R2-61 | rotation | 82.9% | -3.4 to +0.1 |
| R2-61 | translation | 100.0% | +0.0 to +0.0 |

SAP confusion, per-case precision/recall/IoU, provisional and reviewed reference strata, unknown high-confidence assignments, and native lamina-versus-SAP confusion are included in `evaluation.json`. Mistakes on body, pedicle or IAP proposals remain unverified. Coarse-to-fine error is measured on the observed lumbar mask using the same fine classifier. Offline oracle masks were never provided to inference. The dataset remains too small for independent claims about rotation, anatomy shape, or acquisition shortcuts.

Flat E1 predicted SAP on 13 of 132 reviewed lamina points, compared with 23 for E2 and 29 for four-class R2-61. This measures confusion on reviewed lamina only. The oracle lumbar mask changes conditional E2 macro F1 by less than 0.5 percentage points for each session. The difficult original s1082 scan remains much weaker at fine recognition than the other two sessions.

R2-61 exceeded S1 on the historical mask in all three sessions. Its macro F1 was 65.8% versus 52.6% on the original s1082 raster, 96.1% versus 84.3% on s1082 recovery and 92.4% versus 77.8% on s1336. The revised fine mask covers 8,585/30,936 retrospective vertices. R2-61 selected a zero cutoff on calibration and assigned confidence of at least 0.90 to 18,356/22,351 retrospective vertices without a fine reference. Correctness on those surfaces is unresolved. This operating point does not establish reliable abstention.

**Verdict.** Keep vertebral instance segmentation gated. The scans demonstrate usable posterior semantics on labelled regions, with measurable residual SAP, boundary and unobserved-surface failures. Sacrum recognition is a surface-class result. It does not validate a transition anchor, correct level counting or future localization.

The single recommended follow-up is a blinded, multi-anatomy review of native-and-echo Other boundaries and difficult SAP versus lamina or IAP interfaces in the archive. Freeze that reference before new model scoring. Three right-side identities are outside this calibration raster's measured footprint under the current masks. Additional authorized recording or another appropriate calibration source will be needed for that narrow gap if no existing compatible archive is found. Independent-anatomy validation remains a separate requirement.


### 4.4 Reading it

- High pointwise F1 on partial reviewed geometry does not independently establish anatomical-instance recovery or correct count.
- Reserve new acquisition for a separate decision. The archived dataset supports further scrutiny of Other and optimization without expanding scanning.
- Model A, its reconstructions, all historical Model B artifacts, reserved partitions and Phase 2 remain unchanged.

### 4.5 Files

`evaluation.json`, `regions/*.npy`, `semantic_recovery.html`, `*_semantic_comparison.png`, `confusion.png`, `slurm_accounting.psv` and `regression.txt`.

The review job passed all 12 selected V5 and V5.1 regression tests. A JavaScript test with a simulated canvas checked evaluator layer switching, blinded point selection and hash-linked export for all ten sessions. Static review images were inspected. Native WebGL interaction was not exercised in this environment.
