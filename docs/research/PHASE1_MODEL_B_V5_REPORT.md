# Model B V5 semantic segmentation on measured ultrasound surfaces

This study tests whether measured 3D geometry supports generic bone semantics when training uses CT labels transferred through recorded echoes. The frozen reconstruction, historical partitions and previous models provide matched inputs. Clinical validation remains NOT_ESTABLISHED.

## Result

**Four classes met the provisional pilot gate, and the tested four-class EdgeConv reached 20.3% anatomy-macro F1 versus 79.6% for statistical neighborhoods.** On the common reviewed TP/SAP/SP subset, expanded supervision reached 74.1% versus 56.7% from sparse caps. All evaluations are retrospective on two previously studied anatomies.

| Stage | Criterion | Observed result |
|---|---|---|
| Transfer | Same qualified ray, exterior owner, consistency and boundary masks | 35,883/107,125 (33.5%) fused measured points in the four pilot classes |
| Readiness | Four fitting anatomies and one calibration anatomy per class, and class-specific quality checks | TP, SAP, SP and Sacrum eligible. Other remains label-quality blocked. |
| Four-class encoder | Improve on S1 on the same transferred labels | All three seeds selected a checkpoint that predicts Sacrum throughout. |
| Region readiness | Recover distinct and labelled regions in both retrospective anatomies | S1 and S0 demonstrate partial recognition. Keep vertebral instance segmentation gated on reliable complementary labels and better coverage. |


## 1. Inventory and transfer — how much of the measured geometry can be labelled?

`workflows.multi_anatomy.stage1_landmark_v5_data` verifies the nested Model A lineage and transfers CT subregions to measured returns.

**Criterion.** Require the archived first-visible qualified echo on the same frame and column, ownership by the same exterior processed CT voxel, at most three depth rows and 1.51 mm between measured and reference points, and at most 2.5 mm to a sampled exterior face center. Mark mixed labels and ambiguous boundaries for exclusion. These are engineering tolerances.

### 1.1 Method

- Inference uses only observed XYZ in robot-base millimetres, converted to relative coordinates. All native CT and processed-to-robot transforms remain in supervision and evaluation.
- The frozen CT model is the Spine_Subregions release V1 archive, Task005 `nnUNetTrainerV2`, `nnUNetPlansv2.1`, fold 0, checkpoint `model_final_checkpoint`. Source semantics are body 1, pedicle 2, lamina 3, SP 4, TP 5, SAP 6 and inferior articular process 7. The output has no side or level identifiers. Project level comes from the processed first-visible owner, and side distribution uses physical RAS x with a 2 mm deadband around the whole-level median. Side and level remain bookkeeping. [Source implementation and taxonomy](https://github.com/MICN-Lab/Spine_Subregions)
- The standalone sacrum mask is label 25. S1 label 26 remains separate and is ignored for semantic fitting. The sacrum class means observed outer sacral cortex under the frozen mask. It supplies no localized sacral landmark or transition.
- Reject changes in class among same-vertebra adjacent exterior voxels or within 1.5 mm on the native semantic grid. Mask conflicting confident observations from the same 1.5 mm fusion voxel. Leave returns without qualified rays unknown. For outlier auditing, the 5 mm distance uses sampled exterior face centers rather than analytic voxel faces.
- Keep the measured input order and archive the source ray, native voxel, part proposal, mask validity and level. The raw and fused arrays preserve their original vertex indices by row.
- The historical reviewed cortical-cap subset remains a separate reference. Its original procedures partly used the same CT model. Agreement tests transfer consistency and selective coverage on the caps. Native CT spot checks examined the class outside the caps in three fitting and calibration panels. The sagittal, coronal and axial source images were inspected alongside the selected B-mode pixel and measured neighborhood.
- Apply medical-technical reference v1.0 (SHA-256 `fb402b21569c04a0b0ec868a81104d9a87378f9cde9d9b509aebda16a736ea71`), especially REF-02/03/06, OBS-01/03/05/06, INFO-01/04/05 and MET-05/06.

### 1.2 Setup

```bash
root=/blue/lampotan/share/vinhnguyen1/cssalt-sonogym
runtime="$root-runtime"
v1="$root/artifacts/stage1-3d-landmark-detection-20261204"
v2="$root/artifacts/stage1-model-b-v2-20261204"
prior="$root/artifacts/stage1-scaled-bone-surface-20261204"
v4="$root/artifacts/stage1-model-b-v4-20261204"
out="$root/artifacts/stage1-model-b-v5-20261204"
cd "$out/checkout"
sbatch --qos=anest-dept-b --cpus-per-task=2 --mem=12G --time=00:18:00 --output="$out/audit-%j.log" \
  hpg/jobs/multi_anatomy_stage1_cpu.sbatch "$runtime" \
  -m workflows.multi_anatomy.stage1_landmark_v5_data "$v1" "$v2" "$prior" "$v4" "$runtime" "$out"
# Wait for the audit to complete, then run the locked-label review export.
sbatch --qos=anest-dept-b --cpus-per-task=2 --mem=9G --time=00:12:00 --output="$out/quality-%j.log" \
  hpg/jobs/multi_anatomy_stage1_cpu.sbatch "$runtime" \
  -m workflows.multi_anatomy.stage1_landmark_v5_quality "$v1" "$out"
```

Audit 54247741 and labelled review export 54257050 used two CPU cores each. Reproduce in a fresh output directory. Training IDs are s0010, s0878, s0461, s1361, s0058 and s1391. Selection and calibration use s1365 only. Retrospective evaluation uses s1336 and both s1082 rasters. Verify nested dependency receipts before loading any point cloud.

### 1.3 Results

| Session | Split | Raster frames | Raw measured | Fused measured | R1 / R2 points | Fused pilot labels | Fused boundary / conflict |
|---|---|---:|---:|---:|---:|---:|---:|
| s0010 | training | 915 | 87,292 | 12,141 | 88,715 / 76,774 | 4,253 | 615 / 2 |
| s0058 | training | 889 | 59,636 | 7,665 | 77,902 / 55,234 | 3,036 | 388 / 0 |
| s0461 | training | 905 | 87,621 | 12,198 | 89,491 / 80,607 | 4,079 | 620 / 9 |
| s0878 | training | 882 | 85,717 | 14,002 | 89,651 / 75,750 | 5,325 | 538 / 9 |
| s1082 | evaluation | 338 | 35,718 | 5,395 | 33,236 / 25,302 | 1,254 | 168 / 1 |
| s1082_recovery | evaluation | 685 | 83,593 | 14,540 | 81,478 / 60,932 | 3,042 | 538 / 13 |
| s1336 | evaluation | 829 | 77,230 | 11,001 | 79,498 / 70,562 | 4,157 | 623 / 17 |
| s1361 | training | 910 | 91,805 | 11,420 | 99,601 / 85,714 | 4,910 | 593 / 16 |
| s1365 | calibration | 648 | 81,439 | 9,710 | 83,310 / 72,588 | 2,997 | 690 / 3 |
| s1391 | training | 542 | 64,642 | 9,053 | 67,348 / 58,649 | 2,830 | 427 / 1 |

The four admitted classes have 317,743/754,693 (42.1%) raw observations and 35,883/107,125 (33.5%) fused vertices. Raw observations are repeated measurements. The paired atlas and review assets cover the nine authorized anatomies. R2 contains all seven recorded level codes in each session, while the CT-to-part transfer excludes S1 and unsupported structures. The repository's focused target acquisitions were outside this frozen raster cohort and nested reconstruction protocol. No unused compatible raster was identified in the frozen manifests.

Across native lumbar masks, adjacent median-center spacing ranges from 26.6 to 39.5 mm. Maximum deviation from the L1–L5 median-center chord ranges from 3.5 to 12.9 mm. These describe offline mask geometry. Across measured sessions, median neighborhood count ranges are 17–26 at 4 mm, 62–106 at 8 mm and 246–411 at 16 mm. The proportion beyond 5 mm of sampled exterior face centers ranges from 0.9% to 13.2%, highest in s1082. The per-session and per-class geometry export includes sampled normal orientation, bounding extents, RAS left/right extent and supporting lane and frame counts.

**Verdict.** The measured-ray transfer expands beyond the 1,153 historical fitting cap points. Most fused vertices still lack an admitted semantic label.


### 1.4 Reading it

- Native masks, a first geometric interface, a qualified echo and a valid semantic transfer each have a separate denominator.
- The available label-25 surface does not establish the full sacral shape or the lumbosacral transition.
- Both s1082 sessions are pooled under one anatomy when computing macro results.

### 1.5 Files

| File | Contents |
|---|---|
| `inventory.json` | Per-session point/ray provenance, CT grid and whole-level extents |
| `distribution.csv`, `distribution.json`, `distribution.png`, `geometry_distribution.json` | Class, level and side counts, training roles, density overview |
| `labels/*.npz` | Measured-order semantic masks, source-ray and voxel provenance |
| `*_labels.png`, `inspection_samples.json`, `label_review.json` | Native CT and B-mode with sample indices and review notes |

## 2. Readiness — which semantic classes are suitable for a pilot?

`workflows.multi_anatomy.stage1_landmark_v5_quality` locks the pilot vocabulary before fitting.

**Criterion.** Each class needs at least four fitting anatomies and one calibration anatomy, each with at least 20 fused vertices from three recorded frames. TP, SAP and SP need ≥80% cap concordance with ≥10 overlapping cap points in at least three fitting anatomies and a provisional CT spot review. The separate sacrum mask supplies direct ownership. Other needs independent positive review of the intended complement. Reviewed bilateral claims require each side to be represented in at least three fitting anatomies.

### 2.1 Method

- Use qualified and boundary-filtered transfer as provisional broad supervision. Keep reviewed cap agreement as a separate strength tier. Historical cap references remain unchanged where the new transfer is unavailable.
- Other candidates are positive native body, pedicle, lamina or inferior process labels on lumbar cortex. There is no reviewed full complement on this cohort. Assign no Other training target. Uncertain, unmatched and outlier states never become negative semantic labels.
- Use the locked readiness receipt to mask blocked classes during fitting and scoring. Retain their measured geometry as context.

### 2.2 Setup

```bash
export PYTHONPATH="$runtime/envs/stage1-python:$PWD:$PWD/workflows/two_stage_navigation:$PWD/source/spinal_surgery/spinal_surgery/evaluation"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg
"$runtime/envs/sonogym/bin/python" -m workflows.multi_anatomy.stage1_landmark_v5_quality \
  "$v1" "$out" --review "$out/label_review.json"
```

`experiments/multi_anatomy/stage1_model_b_v5/protocol.json` records the transfer and pilot gates. Its digest and the inspection receipt bind the readiness decision to the inventory.

### 2.3 Results

| Class | Fitting raw / fused | Fitting anatomies | Calibration fused / anatomies | Retrospective fused / anatomies | Fitting cap agreement / overlap | Readiness |
|---|---:|---:|---:|---:|---:|---|
| TP | 37,385 / 3,558 | 6 | 417 / 1 | 1,304 / 2 | 260/260 (100.0%) | READY FOR PILOT |
| SAP | 5,532 / 813 | 6 | 192 / 1 | 416 / 2 | 231/231 (100.0%) | READY FOR PILOT |
| SP | 17,678 / 2,486 | 6 | 647 / 1 | 975 / 2 | 369/369 (100.0%) | READY FOR PILOT |
| Sacrum | 156,567 / 17,576 | 6 | 1,741 / 1 | 5,758 / 2 | N/A | READY FOR PILOT |
| Other | 60,567 / 8,462 | 6 | 1,825 / 1 | 3,714 / 2 | N/A | LABEL QUALITY BLOCKED |

Of the 1,153 historical fitting cap points, 860/1,153 (74.6%) survived the automatic transfer checks. Their transferred part agreed on 860/860. The complementary rejected cases contribute no accuracy claim. This checks consistency on a selected shared-source subset, with no independent dense accuracy estimate.

| Part and identity | Fitting anatomies / points | Calibration anatomies / points | Retrospective anatomies / points |
|---|---:|---:|---:|
| TP L4_L | 5 / 404 | 1 / 76 | 2 / 257 |
| TP L4_R | 4 / 371 | 0 / 0 | 2 / 115 |
| TP L5_L | 5 / 384 | 1 / 60 | 2 / 149 |
| TP L5_R | 4 / 263 | 0 / 0 | 1 / 58 |
| SAP L4_L | 6 / 127 | 1 / 66 | 2 / 88 |
| SAP L4_R | 5 / 87 | 1 / 5 | 2 / 67 |
| SAP L5_L | 5 / 175 | 1 / 56 | 2 / 120 |
| SAP L5_R | 5 / 182 | 0 / 0 | 2 / 48 |

Reviewed, observed-supported fitting caps span 4 left and 3 right TP anatomies and 5 left and 5 right SAP anatomies. These are per-part counts across L4/L5. Calibration has no reviewed right TP/SAP cap. Right L4 TP, right L5 TP and right L5 SAP have zero accepted automatic calibration points. Right L4 SAP has five provisional points. The vocabulary is usable for a generic pilot and underrepresents these right-sided level combinations for calibration or independent bilateral claims.

Historical observed and reviewed TP caps span four fitting anatomies on the left and three on the right. SAP spans five on each side. The calibration anatomy has zero reviewed right targets. For both right TP levels and right L5 SAP it also has zero fused automatic proposals before exclusion. Right L4 SAP has nine candidate points, five of which survive the transfer checks. The calibration gap occurs at or before measured coverage and correspondence. The current evidence does not isolate its acquisition, acoustic and CT annotation contributions.

**Verdict.** Run the four-class pilot. Exclude Other and preserve unverified or unlabeled returns for audit. The partition suffices for the generic engineering pilot and falls short of cross-side and vertebral-instance validation.


### 2.4 Reading it

- Dense labels are provisional because the primary definition outside the caps is transferred from one pretrained CT checkpoint. Spot checks provide local plausibility evidence. They cannot quantify semantic errors over the entire cortex.
- Side assignment for the distribution audit comes from whole-level RAS geometry. Reviewed bilateral support is reported separately from that assignment.

### 2.5 Files

`readiness.json`, `readiness.sha256`, `label_review.json`, and the training configuration.


## 3. Semantic learning — does learned geometry outperform the controls?

**Criterion.** Interpret S0, S1 and S2 on the same measured points and four-class validation masks. Compare S2-common with S3 on the same historical reviewed TP/SAP/SP subset. Keep all three S2 seeds. Use no held-out data for model selection.

### 3.1 Method

- S0 uses measured centroid-relative XYZ divided by 50 mm, pointwise transformations and mean/max global pooling. It can exploit whole-footprint spatial patterns.
- S1 uses the historical 39 relative-neighborhood statistics at 4, 8 and 16 mm and the same pointwise and global pooling head.
- S2 computes learned pairwise messages using relative XYZ and norm at radii 4, 8 and 16 mm. The candidate list retains 16 distance ranks through rank 84. Every observed vertex contributes its local, middle and broad features, followed by mean/max context and per-point logits. No CT, side, level, absolute Home location or anatomy identifiers enter the model.
- S2-common and S3 restrict the vocabulary to TP, SAP and SP. S2-common uses transferred supervision for fitting and s1365 selection. S3 uses historical caps for both. This compares supervision over the complete fitting/selection recipe. Both use the same EdgeConv backbone, seed, augmentation and evaluation cap mask.
- One full training cloud enters per optimizer step. Each of the six fitting anatomies contributes one step per epoch. Weighted cross-entropy ignores masked points. Class weights use the square root of the inverse point frequency relative to the largest class, capped at four. The training loop applies modest 3D rotations, 0.18 mm jitter, 4% point dropout and occasional lane removal. Every evaluation runs on the complete measured cloud.
- Optimize AdamW at 0.0015 with 0.0001 weight decay for up to 34 epochs, earliest stop after epoch 14 with eight epochs of no improvement. Select checkpoints and a confidence cutoff by s1365 macro F1. A cutoff of zero yields no abstention. Always report uncertainty and assigned rates on the ignored subsets separately.

### 3.2 Setup

```bash
sbatch --output="$out/learning-%j.log" hpg/jobs/stage1_landmark_v5.sbatch "$runtime" "$v1" "$out"
sbatch --dependency=afterok:54275459 --output="$out/evaluate-%j.log"   hpg/jobs/stage1_landmark_v5_review.sbatch "$runtime" "$v1" "$v2" "$prior" "$out"
```

For a repeat, substitute the new learning job ID. Job 54275459 used one NVIDIA L4, four CPU cores and 16 GiB requested memory. PyTorch was 2.5.1+cu121. Total measured fitting time across seven runs was 197.2 s, excluding preparation and inference. Job 54275805 performed CPU scoring and review export. Training job 54275459 used a single NVIDIA L4, four CPU cores and 16 GB requested memory, and completed in 4 minutes 4 seconds. The final combined regression suite passed 13/13 tests. `training.json` freezes all arm settings and seeds. The calibration subject does double duty for checkpoint selection and threshold calibration. Each model has a sealed receipt, and predictions were sealed before scoring.

### 3.3 Results

| Arm | Parameters | Checkpoint epoch / run length | Frozen cutoff | Dense macro F1 | Dense mIoU | Dense balanced accuracy | Reviewed caps macro F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| S0-61 | 32,332 | 10 / 18 | 0.00 | 59.7% | 50.8% | 63.3% | 52.1% |
| S1-61 | 34,060 | 26 / 34 | 0.40 | 79.6% | 68.7% | 83.7% | 53.8% |
| S2-61 | 65,744 | 1 / 14 | 0.00 | 20.3% | 17.0% | 25.0% | 0.0% |
| S2-113 | 65,744 | 1 / 14 | 0.00 | 20.3% | 17.0% | 25.0% | 0.0% |
| S2-257 | 65,744 | 1 / 14 | 0.00 | 20.3% | 17.0% | 25.0% | 0.0% |
| S2-common-61 | 65,687 | 34 / 34 | 0.45 | 80.2% | 69.9% | 79.2% | 74.1% |
| S3-61 | 65,687 | 32 / 34 | 0.00 | 41.7% | 26.9% | 45.5% | 56.7% |

Rows with the three-class vocabulary have different dense denominators. Compare S2-common and S3 on the reviewed cap column. The dense and reviewed references remain separate. The full per-session matrices include confident errors and the unknown column.

| Arm | Class | TP / predicted / reference vertices | Precision | Recall | F1 | IoU |
|---|---|---:|---:|---:|---:|---:|
| S0-61 | TP | 1,304 / 2,417 / 1,304 | 54.0% | 100.0% | 70.1% | 54.0% |
| S0-61 | SAP | 0 / 129 / 416 | 0.0% | 0.0% | 0.0% | 0.0% |
| S0-61 | SP | 595 / 639 / 975 | 93.1% | 61.0% | 73.7% | 58.4% |
| S0-61 | Sacrum | 5,268 / 5,268 / 5,758 | 100.0% | 91.5% | 95.6% | 91.5% |
| S1-61 | TP | 1,190 / 1,452 / 1,304 | 82.0% | 91.3% | 86.4% | 76.0% |
| S1-61 | SAP | 290 / 659 / 416 | 44.0% | 69.7% | 54.0% | 36.9% |
| S1-61 | SP | 816 / 950 / 975 | 85.9% | 83.7% | 84.8% | 73.6% |
| S1-61 | Sacrum | 5,096 / 5,340 / 5,758 | 95.4% | 88.5% | 91.8% | 84.9% |
| S2-61 | TP | 0 / 0 / 1,304 | N/A | 0.0% | 0.0% | 0.0% |
| S2-61 | SAP | 0 / 0 / 416 | N/A | 0.0% | 0.0% | 0.0% |
| S2-61 | SP | 0 / 0 / 975 | N/A | 0.0% | 0.0% | 0.0% |
| S2-61 | Sacrum | 5,758 / 8,453 / 5,758 | 68.1% | 100.0% | 81.0% | 68.1% |
| S2-common-61 | TP | 1,207 / 1,256 / 1,304 | 96.1% | 92.6% | 94.3% | 89.2% |
| S2-common-61 | SAP | 200 / 266 / 416 | 75.2% | 48.1% | 58.7% | 41.5% |
| S2-common-61 | SP | 955 / 1,166 / 975 | 81.9% | 97.9% | 89.2% | 80.5% |
| S3-61 | TP | 373 / 733 / 1,304 | 50.9% | 28.6% | 36.6% | 22.4% |
| S3-61 | SAP | 204 / 656 / 416 | 31.1% | 49.0% | 38.1% | 23.5% |
| S3-61 | SP | 591 / 1,306 / 975 | 45.3% | 60.6% | 51.8% | 35.0% |

At their frozen cutoffs, S0 abstained on 0/30,936 (0.0%), S1 on 340/30,936 (1.1%) and S2 on 0/30,936 (0.0%) retrospective fused points, including unknown-reference geometry. The principal S2 calibration-error range over the three retrospective sessions was 15.4%–20.7% on the provisional four-class labels. The evaluation records per-session reliability bins, all anatomy-level matrices, right/left and L4/L5 recall, and confidence among unreviewed, boundary and outlier returns.

S1 dense macro F1 was 52.6% on s1082, 84.3% on its recovery and 77.8% on s1336. Its pooled confusion includes 41 TP → SAP points, 3 SAP → TP, 62 SP → SAP, 95 SAP → Sacrum and 258 Sacrum → TP. It assigned a class to 3,664/3,714 provisional Other points. Complement status is unreviewed, so these assignments remain unresolved. The S2-common versus S3 cap result is identical with all confidences accepted, at 74.1% versus 56.7%. The difference survives removing the decision cutoffs. Selection supervision still differs between these two arms.

**Verdict.** Statistical features substantially outperform the principal four-class EdgeConv in this recipe. All three S2 seeds stop at the Sacrum-dominated solution. S2-common demonstrates learning with the same encoder in the three-class setting. This narrows the failure to the tested four-class recipe and class/context interaction, with no isolated causal attribution to the backbone, loss, local neighborhoods or imbalance. Sacrum accounts for 17,576/24,433 (71.9%) of eligible fitting vertices. Broader supervision versus sparse supervision is reported on the same reviewed subset.

### 3.4 Reading it

- S0 and S1 yield a positive 3D-only feasibility signal on the transferred labels. Comparable independent dense reference labels are unavailable.
- Spatial patterns tied to the common raster may help S0, even when absolute Home coordinates are removed.
- S2-common and S3 differ in supervision for calibration and checkpoint selection. Their comparison describes the end-to-end use of dense labels.
- Historical V2-C is retained in the common cap viewer and evaluation. Its three-class score does not describe four-class dense performance.

### 3.5 Files

`models/*/frozen.json`, `models/*/checkpoint.pt`, `models/*/history.json`, `prediction_seal.json`, `evaluation.json`, and `learning_curves.png`.

## 4. Regions, robustness and review — are predicted points useful as coherent anatomical regions?

**Criterion.** Compare connected measured components at identical clustering settings. Use full actor-generated predictions and score only where labels support a match. Test geometric perturbations by rerunning the model.

### 4.1 Method

- Connect same-class vertices within 4 mm and retain components of at least 12 measured points. Reference components are split by offline vertebra and side. Match candidates and references one-to-one at IoU ≥0.25 over labelled measured points. Predictions with inadequate labelled overlap remain unresolved. Fragmentation and merging require overlaps of at least four vertices and 20% of the corresponding region.
- Rerun the principal S2 checkpoint on rigid translations, a 3D rotation, 35% random removal, one scan-lane removal, a contiguous missing band, a half-extent context reduction and 2.7 mm voxel thinning. Compare only indices retained in both runs.
- The shared HTML viewer exposes measured points, frozen predictions, evaluator-only transferred references, and blinded export of selected measured vertex indices and the measured cloud hash. It performs no anatomical registration or shape completion.

### 4.2 Setup

CPU review job 54275805 used two cores and 9 GiB requested memory. Use the review command in §3.2. All modes use the same measured vertices. The raw layer uses a viewer-only display sample at most 55,000 points. Blinded selection acts on all fused vertices.

### 4.3 Results

| Arm | Matched / evaluable predictions | Matched / reference regions | Unresolved predictions | Fragmented references | Merged predictions |
|---|---:|---:|---:|---:|---:|---:|
| S0-61 | 23/31 (74.2%) | 23/63 (36.5%) | 60 | 0 | 8 |
| S1-61 | 39/64 (60.9%) | 39/63 (61.9%) | 116 | 0 | 6 |
| S2-61 | 9/22 (40.9%) | 9/63 (14.3%) | 50 | 0 | 2 |
| S2-common-61 | 33/41 (80.5%) | 33/44 (75.0%) | 132 | 0 | 3 |
| S3-61 | 23/64 (35.9%) | 23/44 (52.3%) | 175 | 0 | 3 |

| Perturbation | Per-session agreement range | Matched unperturbed F1 range | Rerun F1 range |
|---|---:|---:|---:|
| lane_dropout | 100.0%–100.0% | 19.9%–27.2% | 19.9%–27.2% |
| missing_band | 100.0%–100.0% | 20.1%–23.9% | 20.1%–23.9% |
| random_dropout | 100.0%–100.0% | 19.9%–28.0% | 19.9%–28.0% |
| reduced_context | 100.0%–100.0% | 33.1%–100.0% | 33.1%–100.0% |
| reduced_density | 100.0%–100.0% | 19.8%–27.6% | 19.8%–27.6% |
| rotation | 100.0%–100.0% | 19.8%–27.6% | 19.8%–27.6% |
| translation | 100.0%–100.0% | 19.8%–27.6% | 19.8%–27.6% |

The high agreement of the principal collapsed S2 predictions under perturbation is not evidence of robust anatomical recognition. S0 and S1 recover some connected anatomy but many regions remain missing, merged, fragmented or unscorable. The viewer covers all ten sessions, with matched predictions for each of the three retrospective sessions. The JavaScript smoke test checked mode switching and index export for all ten scenes with simulated DOM and WebGL interfaces. Native desktop-browser rendering and human annotation were not performed on the cluster.

**Verdict.** There is a semantic and region-level 3D signal, but the current representation and incomplete references are insufficient for an instance segmentation handoff. Review positive Other regions and the right-sided calibration gaps in the archive before considering targeted acquisition.

### 4.4 Reading it

- The archive already contains abundant measured sacral cortex. Additional sacral acquisition does not address the observed four-class optimization failure.
- Existing right-side rays and archived CT can still support a targeted label review. If right L4/L5 calibration opportunities remain absent after that review, design a limited supplement and expand the independent anatomy count under separate approval.
- Preserve the current geometry pipeline and independent testing partitions. Continue research on measured 3D geometry without starting Phase 2.

### 4.5 Files

`semantic_segmentation.html`, `*_semantic_comparison.png`, `region_predictions/*.npy`, `geometry_distribution.json`, and `regression.txt`.
