# Phase 1 landmark recognition on measured ultrasound surfaces

This simulator pilot tests whether a detector can label points on partial ultrasound-derived clouds. It uses a predefined retrospective development split and replays archived raster frames.

Clinical validation is NOT_ESTABLISHED. The standing medical-technical reference v1.0 has SHA-256 `fb402b21569c04a0b0ec868a81104d9a87378f9cde9d9b509aebda16a736ea71`. Apply REF-02/03/06, OBS-01/03/05/06, INFO-01/04/05, MET-01/04/06/07 and DATA-01/03/04/06/07.

## Result

Across 30 intended landmark outputs in three held-out sessions on two anatomies, B1 localized 2 within 5 mm and B0 localized 0. B1 had 2 verified observed-point matches, with 18/18 supported references having an eligible measured candidate. B1 improved 5 mm correspondence by 2/30 over the Home prior in this retrospective pilot. The small number of eligible identities and two held-out anatomies leave Phase 1 integration on hold.

## 1. Native CT proposals and observability — which landmarks can be supervised?

**Criterion.** Keep the two proposal files intact. Require a discrepancy of at most 3 mm, agreement with the named cortex and a native-to-simulator label check before accepting a provisional reference. Train a class only if at least four training anatomies and the calibration anatomy have a reviewed, observable reference and an eligible nested Model A point.

### 1.1 Method

- Freeze external cortical cap definitions for bilateral TP, bilateral SAP and midline SP on L4 and L5. TP is the distal lateral cortical cap, SP the posterior midline cap, and SAP the dorsocranial cap at the superior facet rim. The representative is a sample on the named cortex. Defer S1 because segment-specific interpretation of the posterior midline crest is unestablished in this cohort.
- Pass A intersects the pinned Spine_Subregions CT-only segmentation with each native vertebral level. Pass B generates caps independently from the native level outlines and, for SAP, the adjacent superior vertebra. Pass B receives no outputs from Pass A. Both passes work in RAS and preserve laterality. They share a level mask and a single project reviewer, so their agreement estimates consistency between the two annotation procedures. Anatomical expertise and clinical validation remain unestablished. [Spine_Subregions](https://github.com/MICN-Lab/Spine_Subregions) · [Original segmentation study](https://pubmed.ncbi.nlm.nih.gov/42573685/)
- Adjudicate agreement using posterior, lateral, oblique and exact native CT slice plates. Keep unresolved candidates unscored. Technical uncertainty includes the native step and pass discrepancy. Map native RAS with the inverse processed affine and simulator half-voxel convention, then use the archived session's evaluator transform into calibrated robot base.
- Measure local support separately for R1 geometric first interfaces, R2 echo-supported interfaces, historical R5 and nested Model A. Use the CT cortex samples within 5 mm of the reference and 2 mm correspondence. OBSERVED_SUPPORTED requires at least 25% sampled patch coverage, six R2 points from at least three frames, and 3 mm spatial extent. Report frames, lanes, patch gaps and descriptive 2/5/10 mm distances. Check actual image-plane support and nearer first interfaces when diagnosing missing observations.
- An ultrasound candidate for training must lie within 2 mm of both the sampled local patch and nearby R2 echo-supported geometry carrying the reviewed vertebral level. Mask partial/uncertain observations. Use NONE when the reference is reviewed and there is no local observable evidence or no candidate in the nested reconstruction.

### 1.2 Setup

Use data already in the SonoGym workspace.

```bash
project=/blue/lampotan/share/vinhnguyen1/cssalt-sonogym
runtime="$project-runtime"
source="$project/artifacts/stage1-scaled-bone-surface-20261204"
study="$project/artifacts/stage1-3d-landmark-detection-20261204"
dataset="$project-data/TotalSegmentator/v2.0.1-subset-10047263"
cd "$study/checkout"

sbatch hpg/jobs/stage1_landmark_segment.sbatch "$runtime" "$dataset" "$study"
sbatch hpg/jobs/stage1_landmark_model_a.sbatch "$runtime" "$source" "$study"
sbatch --cpus-per-task=2 --mem=6G hpg/jobs/multi_anatomy_stage1_cpu.sbatch "$runtime" \
  -m workflows.multi_anatomy.stage1_landmark_observability propose "$runtime" "$dataset" "$study"
```

The segmentation job uses native CT crops with unchanged voxel spacing and crop-affine adjustments. For s0010 it verifies and reuses the archived full-volume semantic inference from job 52078067. For the other eight scans it uses the installed legacy checkpoint, release V1, Task005, nnUNetTrainerV2, 3d_fullres fold 0, checkpoint `model_final_checkpoint` and the documented archive hash. RAS axes and level correspondence are checked per source.

### 1.3 Results

The two native-coordinate passes proposed the same feature within the frozen agreement criteria for 80 of 90 anatomy–landmark references. The visual CT review retained 77 provisional references. Thirteen remained uncertain, including three visual exclusions after numerical agreement. The 100 session–landmark records include the two s1082 rasters.

| Session | Supported | Partial | Unobserved | Annotation uncertain |
|---|---:|---:|---:|---:|
| s0010 | 10 | 0 | 0 | 0 |
| s0058 | 3 | 2 | 4 | 1 |
| s0461 | 6 | 1 | 2 | 1 |
| s0878 | 9 | 1 | 0 | 0 |
| s1082 archived | 4 | 0 | 4 | 2 |
| s1082 recovery | 6 | 0 | 2 | 2 |
| s1336 | 8 | 0 | 0 | 2 |
| s1361 | 5 | 1 | 2 | 2 |
| s1365 | 5 | 1 | 3 | 1 |
| s1391 | 5 | 0 | 1 | 4 |
| **Total** | **61** | **6** | **18** | **15** |

Of the 24 reviewed session–landmarks below the support criterion, 20 were limited by acquisition coverage and four by insufficient local echo support. The recovery raster on s1082 increased supported references from four to six. Its two remaining unobserved references were outside the acquired image-plane footprint under the audit rule.

| Landmark | Training anatomies with eligible candidates | s1365 eligible | Result |
|---|---:|---:|---|
| L4_SP | 6/6 | Yes | Fit |
| L4_TP_L | 4/6 | Yes | Fit |
| L4_TP_R | 3/6 | No | Deferred |
| L4_SAP_L | 5/6 | Yes | Fit |
| L4_SAP_R | 4/6 | No | Deferred |
| L5_SP | 5/6 | Yes | Fit |
| L5_TP_L | 4/6 | Yes | Fit |
| L5_TP_R | 1/6 | No | Deferred |
| L5_SAP_L | 3/6 | No | Deferred |
| L5_SAP_R | 3/6 | No | Deferred |
| S1 posterior reference | N/A | N/A | Definition deferred |

Of 24 reviewed landmarks without full support, 20 lacked sufficient sampled field of view near the reference patch and four had insufficient local echo samples. Neither s1082 scan brought the right L4 or L5 TP reference into the sampled field of view. The recovery increased supported references from 4/10 to 6/10.

| Point cloud | Reviewed anchors within 2 mm | Within 5 mm | Within 10 mm | Median local patch coverage within 2 mm |
|---|---:|---:|---:|---:|
| R1 first interface | 50/85 | 65/85 | 71/85 | 65.6% |
| R2 qualified echo | 46/85 | 65/85 | 70/85 | 62.5% |
| Archived R5 surface | 48/85 | 63/85 | 70/85 | 63.2% |
| Nested Model A surface | 49/85 | 64/85 | 69/85 | 62.5% |

The cloud distances are descriptive. The frozen support gate also requires a reviewed reference, extent and support across frames.


### 1.4 Reading it

- The geometry of a whole vertebra is a different denominator from the sampling near an individual landmark.
- The use of CT is confined to proposal generation, supervision preparation and offline evaluation. The acquired pose and B-mode data come from the original synchronized records.
- S1 remains a deferred research definition.

### 1.5 Files

`landmark_protocol.json`, `annotations/*`, `annotation_review.json`, `observability.csv`, `observability.json`, and `model_b_gate.json`.

## 2. Nested reconstruction and held-out recognition — does the detector beat the Home prior?

**Criterion.** Prove the Model A dependency boundary for fitting, selection and calibration of every cloud. Compare the same supported references across B0 and B1. Report all intended landmark opportunities, abstentions, and reviewed-but-unsupported detections. The experiment has no clinical performance threshold.

### 2.1 Method

- Nested Model A uses the unchanged 23,570-parameter U-Net, column labels, normalization, optimization and threshold logic. Use six cross-fits within the six training anatomies and a seventh Model A fitted on all six for the one calibration and two evaluation anatomies. The s1082 archive and recovery use the same inference checkpoint. Do not use prior R5 clouds for Model B input.
- B0 predicts the training median in public Home-relative millimetres. B1 is a compact PointNet-style model using Home-relative measured XYZ scaled by a fixed factor of 0.01. An MLP with shared widths 32/48/64, global max and mean and two classifiers estimates a per-landmark distribution over measured points and NONE. Use the 1.5 mm fused clouds. Store multiplicity, confidence and source frames for provenance. B2 is deferred.
- Train using masked categorical cross-entropy with a 1.5 mm Gaussian target over eligible observed candidates. Fit for 80 epochs with AdamW (0.002, weight decay 0.0001), seed 20261204. Training augmentation jointly translates points by up to 0.7 mm per axis, drops 6% of points at random, and sometimes removes up to three adjacent representative-lane labels. If the augmentation removes every positive candidate, the target is NONE. Configure checkpoint selection and confidence calibration on s1365 only.
- Confidence is the probability mass within 3 mm of the winning observed point. Accept if it is at least the training-side calibrated threshold and exceeds NONE. Calibrate pooled F1 using 5 mm correspondence on s1365. Publish a sealed actor prediction file before joining it to the held-out CT evidence. Report strict matched-column anatomical evidence separately from pure coordinate errors.
- The playback uses recorded B-mode frames and actual public 6-DoF pose metadata. It projects measured Model A points through the current frame. Model B outputs first appear after the raster ends. The MP4s show every third recorded B-mode frame while accumulating all measured points. The path is a visualization of saved robot poses. The MP4s and HTML are archived replay.

### 2.2 Setup

```bash
review=experiments/multi_anatomy/stage1_3d_landmarks
cp "$review/annotation_review.json" "$review/annotation_review.sha256" "$study/"
sbatch hpg/jobs/stage1_landmark_pilot.sbatch "$runtime" "$source" "$study"
```

The pilot consumes the adjudicated CT review seal and nested Model A manifest. The training and calibration files list the permitted input anatomies separately. Clinical and reserved partitions are out of scope.

### 2.3 Results

The frozen decision threshold was 0.16, selected at epoch 67 using s1365. Checkpoint SHA-256 is `8db1cbb66a6782c23fb7225ec555c2247b3842c948ce27f22b0b1c03d36eac41`. At that threshold the calibration anatomy returned one accepted call and 1/5 matched supported references.

| Session and model | Intended | Supported | Eligible measured candidate | Accepted | Within 2 mm | Within 5 mm | Within 10 mm | Verified observed point within 5 mm | Median error in accepted supported calls (mm) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| s1336 B0 | 10 | 8 | 8 | 5 | 0/10 | 0/10 | 0/10 | 0 | 22.21 |
| s1336 B1 | 10 | 8 | 8 | 3 | 0/10 | 0/10 | 1/10 | 0 | 19.79 |
| s1082 B0 | 10 | 4 | 4 | 5 | 0/10 | 0/10 | 1/10 | 0 | 10.25 |
| s1082 B1 | 10 | 4 | 4 | 1 | 0/10 | 1/10 | 1/10 | 1 | 2.14 |
| s1082_recovery B0 | 10 | 6 | 6 | 5 | 0/10 | 0/10 | 1/10 | 0 | 11.41 |
| s1082_recovery B1 | 10 | 6 | 6 | 1 | 0/10 | 1/10 | 1/10 | 1 | 2.59 |
| All intended B0 | 30 | 18 | 18 | 15 | 0/30 | 0/30 | 2/30 | 0 | 13.78 |
| Five eligible identities B0 | 15 | 12 | 12 | 15 | 0/15 | 0/15 | 2/15 | 0 | 13.78 |
| All intended B1 | 30 | 18 | 18 | 5 | 0/30 | 2/30 | 3/30 | 2 | 5.54 |
| Five eligible identities B1 | 15 | 12 | 12 | 5 | 0/15 | 2/15 | 3/15 | 2 | 5.54 |

- B0 geometric precision within 5 mm is 0/14 on reviewed accepted outputs. Recall is 0/18 over all supported references and 0/12 over supported references in the five eligible identities. Median/P90 error was 13.78/23.69 mm among 12 accepted and supported outputs. Median distance to the uncertainty region was 12.28 mm on that subset.
- B1 geometric precision within 5 mm is 2/5 on reviewed accepted outputs. Recall is 2/18 over all supported references and 2/12 over supported references in the five eligible identities. Median/P90 error was 5.54/29.15 mm among 5 accepted and supported outputs. Median distance to the uncertainty region was 4.04 mm on that subset.

Among 5 accepted outputs with adjudicable references, B1 had one confirmed wrong-level call and one unresolved level. It had 0 confirmed wrong-side calls and 2 unresolved bilateral side assignments. All five accepts had reviewed references and qualifying local support. Three accepted coordinates missed the 5 mm correspondence criterion.

The geometric metric counts a reviewed supported reference within the stated radius when there is no confirmed wrong-level or wrong-side evidence. The stricter B1 measure also requires a qualified same-column echo of the right vertebral level and an eligible point on the reviewed landmark patch. Unresolved reference cases remain out of reviewed precision and count in the all-intended denominator. B0 does not associate an output with measured pixels. Oracle candidates require R2 local support. Each s1082 scan is reported separately and both scans belong to one anatomy.

All 12 supported opportunities in trainable identities had a measured candidate, and B1 matched two within 5 mm. Both verified matches were L4_TP_L on s1082, at 2.14 mm in the archived raster and 2.59 mm in the recovery raster. On s1336, B1 was 0/3 among accepted predictions at 5 mm. The L5_TP_L call was on an incorrect level and 35.38 mm from the reviewed reference.

The right-side evidence gap limits training breadth. On already supported classes, the measured candidate availability and detector outcomes isolate the remaining ranking and confidence gap. Inspect same-class candidate ranks and observed support before changing the model or expanding the landmark vocabulary.

The initial fit produced the checkpoint and 80-epoch history. A NumPy scalar prevented writing the first calibration receipt. The recovery used the same checkpoint and same selection rule. A serialization regression test was added before the final run.

The final job passed 19 regression tests and decoded both MP4s end to end. The two HTML scripts were checked in V8 with simulated DOM and WebGL calls, including the evaluator toggle, click details and playback prefix. A native browser renderer was unavailable on the cluster. Slurm jobs 54174348 and 54174528 handled CT segmentation and nested Model A fits. Jobs 54174709 and 54178677 produced the CT review plates. Jobs 54179860 and 54180203 preserved the fit but failed to serialize calibration. Job 54181473 completed calibration, sealed inference, evaluation and visual exports. See the full accounting in the review package.

### 2.4 Reading it

- B0's coordinates come from the known acquisition convention and do not establish a matching observed cortical return.
- Error after acceptance is conditional. Use the supported and all-intended denominators to account for missed opportunities.

### 2.5 Files

`model_a_dependencies.json`, `model_b_gate.json`, `model_b/*`, `held_out_predictions.json`, and `held_out_evaluation.json`. Open `review/reconstruction.html` to switch between actor and evaluator views or `review/scan_replay.html` to replay s1336 and s1082 recovery.
