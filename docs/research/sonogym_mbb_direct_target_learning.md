# Direct target learning on s0010

## 1. Target definition — Which external cortical feature can serve as a reference?

**Criterion.** A bounded surface patch must represent the right L5 cranial
transverse-process root and the adjacent lateral neck or base of the
superior articular process. The intended branch is the right L4 medial
branch. The proposed labels require independent anatomical reasoning.

### 1.1 Method

Read the primary anatomy and paired ultrasound/dissection studies.
Distinguish the bony features proposed for this study from anatomical
proximity findings and from any previously used midpoint diagnostic.

### 1.2 Setup

| Input | Verified source |
|---|---|
| Base commit | `bcfc05e7dae01a6fd03f3c2b8c4507bdbbdcc042` on `origin/main` |
| CT | `assets/data/HumanModels/selected_dataset/s0010/ct.nii.gz` in the pinned runtime |
| Full vertebral label map | `assets/data/HumanModels/selected_dataset_stl/s0010/combined_label_map.nii.gz` |
| Coordinates | Same shape 259 × 259 × 283 and exact aligned-anatomy sform RAS+ affine for both images. Spacing 1.5 mm isotropic |
| L5 source identity | 27, verified against the existing anatomical labels |
| Historical reference | `artifacts/mbb-end-to-end-210237/reference/historical_proxy.npz`, 13 diagnostic midpoints |
| Defined gate | `experiments/unity_two_stage_transfer/mbb_direct_target_learning_v1.json` |

The source affine maps zero-based voxel-center coordinates to aligned-anatomy RAS+ mm. Original scanner registration was not verified.
Increasing axes indicate Right, Anterior and Superior. The first three
diagonal elements are 1.5 mm and the first voxel center is
(-195.1201171875, -40.1201171875, 130.3000030517578) mm. Any source mesh with
a different origin must be mapped to this grid before use. The two
annotators work from source CT and full bone geometry in separate
directories and seal their findings before comparison.

### 1.3 Results

| Primary study | What it contributes to the annotation | Remaining limitation |
|---|---|---|
| Bogduk and Long, 1979, *The anatomy of the so-called “articular nerves” and their relationship to facet denervation in the treatment of low-back pain* | Cadaver dissection distinguishes the branches crossing the adjacent superior articular-process root at L1–L4 from the L5 dorsal ramus at the sacral ala and sacral articular process. | Supplies a relationship to bone and ligament, with limited information for choosing a bounded surface patch in this individual CT. [DOI 10.3171/jns.1979.51.2.0172](https://doi.org/10.3171/jns.1979.51.2.0172) |
| Greher, Scharbert, Kamolz, Beck, Gustorff, Kirchmair and Kapral, 2004, *Ultrasound-guided lumbar facet nerve block: a sonoanatomic study of a new methodologic approach* | Figures 1–3 and 6 show the cranial TP edge beside the SAP base in complementary views, including comparison with dissection. | Establishes the anatomical relationship in the study preparations, without fixing its surface extent in s0010. [DOI 10.1097/00000542-200405000-00028](https://doi.org/10.1097/00000542-200405000-00028) |
| Greher, Kirchmair, Enna, Kovacs, Gustorff, Kapral and Moriggl, 2004, *Ultrasound-guided lumbar facet nerve block: accuracy of a new technique confirmed by computed tomography* | The paired images identify the right L4 medial branch-related bony landmark at the fifth lumbar TP, beside the base of the SAP. | Cadaver CT confirmation does not provide the subject-specific cortical boundary in s0010. [DOI 10.1097/00000542-200411000-00020](https://doi.org/10.1097/00000542-200411000-00020) |
| Shim, Moon, Yoon, Kim and Yoon, 2006, *Ultrasound-guided lumbar medial-branch block: a clinical study with fluoroscopy control* | Describes the groove on the cranial edge of the TP next to the SAP. | The fluoroscopic result concerns that study's procedures, with no evidence for simulator observability. [DOI 10.1016/j.rapm.2006.06.246](https://doi.org/10.1016/j.rapm.2006.06.246) |
| Tran, Peng and Loh, online 2022, *Anatomical study of the medial branches of the lumbar dorsal rami: implications for image-guided intervention* | Cadaver dissection relates branch course to the lateral SAP neck and mamillo-accessory notch. The relationship changes along the neck. | The dissected nerve and soft-tissue structures are unavailable in the subject's bone labels. [DOI 10.1136/rapm-2022-103653](https://doi.org/10.1136/rapm-2022-103653) |
| Tran, Lawson, Billias and Loh, 2024, *3D nerve proximity mapping of the medial branch of lumbar dorsal ramus: An anatomical study* | Figure 2 and the proximity maps distinguish the lateral neck, posterior margin, TP, mammillary and accessory processes. Periosteal contact varies among specimens and levels. | The paper's denervation landmarks are evidence about anatomy. They do not supply a clinical error tolerance or a localization label for this study. [DOI 10.1016/j.inpm.2024.100414](https://doi.org/10.1016/j.inpm.2024.100414) |

### 1.4 Reading it

- The literature establishes the correct level and relationship between
  bone features. A coordinate requires identifying the same cortical
  feature in this anatomy.
- A TP or SAP mask name alone cannot establish the TP root or lateral
  SAP neck. The original project's 13 midpoint samples are retained for
  retrospective comparison as a historical diagnostic.
- This work concerns an external bone surrogate. The scans and labels do
  not delineate the nerve or validate a clinical target.

### 1.5 Files

| File | Contents |
|---|---|
| [Prior target audit](sonogym_s0010_mbb_end_to_end_localization.md) | Historical reference limitations and geometry provenance |
| [Prior direct sonographic experiment](sonogym_mbb_direct_sonographic_localization.md) | Calibrated replay and distinction between B-mode signal and anatomical identity |
| [Prior adaptive tracking experiment](sonogym_mbb_adaptive_cortical_tracking.md) | Handcrafted comparator and limits of anatomical specificity |

## 2. Annotation agreement — Did both reviews find the same cortex?

**Criterion.** Use the limits frozen in commit `0789459` before opening either annotation. Verify that both reviews identify the same anatomical feature on CT, then retain only their shared external surface.

### 2.1 Method

Two independent AI reviewers worked in separate directories from the same CT, whole-vertebra label map and primary literature. Each sealed their annotation and evidence before the other annotation was opened. Reviewer A traced the cortical turn through four adjacent coronal slices. Reviewer B traced the same feature through five and subdivided external mesh triangles for surface sampling. Both inspected axial, sagittal and whole-vertebra views. Neither used ultrasound, learned predictions, or the historical midpoint to choose the annotation.

### 2.2 Setup

Anatomical review used the 1.5 mm isotropic grid and the boundary of the full label-27 surface. The numerical overlap audit estimated shared support within one voxel on the exposed-face grid. The frozen reference instead uses the actual intersection of the annotated triangles, verified to numerical precision. The envelope preserves the union of the original cores and uncertainties. Its distances describe delineation spread.

### 2.3 Results

| Measure | Result |
|---|---:|
| Core centroid separation | 1.14 mm |
| Directed P95 surface distance, A → B and B → A | 1.31 and 0.54 mm |
| Sampled Hausdorff distance | 1.83 mm |
| One-voxel overlap Dice / IoU | 0.807 / 0.676 |
| Core area, A and B | 54.06 and 45.66 mm² |
| Actual shared surface area | 38.78 mm² |
| Uncertainty envelope distance to shared surface, P95 / maximum | 3.38 / 6.36 mm |
| Distance from 13 historical midpoint samples to new surface, median / P95 / maximum | 0.75 / 1.24 / 1.50 mm |

The geometry gates and anatomical review passed. Both cores identify the turn between the cranial right TP root and the low lateral SAP neck. The posterior continuation and mammillary/accessory process boundaries remain uncertain at the available resolution. The old midpoint samples lie near this surface. They do not establish the external cortical extent and contributed no labels to the new region. The agreement statistics describe two readings of the same anatomy and label map. They do not establish clinician agreement, nerve position, or an accurate population-level reference.

### 2.4 Files

The archive contains both sealed filesets (`annotator-a/`, `annotator-b/`), the signed comparison (`agreement/`), and the shared surface, uncertainty samples, and CT montage (`reference/`). The frozen reference NPZ SHA-256 is `79044102231592d14a14263dd37774e55faf17d988eb1903750c4c976441d14e`.

## 3. Pilot supervision — How often do recordings sample the assigned cortex?

**Criterion.** Proceed only with at least 15 distinct frames with qualifying echoes in at least three target columns per positive frame, across at least two recorded groups and three predefined pose cells. The pilot selection was frozen before labeling. All pilot images are retrospective development data.

### 3.1 Method

Select 34 evenly spaced frames per each of the four 102-waypoint recordings plus the 24 oblique frames from the archived 126-waypoint capture. Keep its shared 102-frame prefix in the original group and out of the second selection. Match ultrasound identity and actual calibrated poses. Replay the archived native central plane with the simulator's source-voxel lookup rule and require the replayed labels to exactly match the saved labels before determining the nearest bone hit on each displayed ray.

A 0.75 mm band around the central plane (half one CT voxel) defines the projected target footprint. This tolerance represents source sampling resolution. It does not estimate acoustic slice thickness. A candidate visible core ray requires its first bone hit to be L5 and within 1.5 mm of the frozen core, and a qualified B-mode peak on that ray within two depth pixels of the hit and within 1.5 mm of the core. The fixed relative intensity, proximal and distal echo rules come from the previous adaptive tracker. The pilot does not require that a TP/SAP pair or continuous cortical profile be recognized. For a fully visible frame, matching echoes must cover at least 75% of projected core columns. A proximal first bone hit over 1.5 mm shallower than the local core marks occlusion on that column. A frame is classified as occluded when all of its projected core columns meet that occlusion criterion. Incomplete and unresolved evidence remains uncertain.

The NPZ retains archived float B-mode, semantic classes, first-hit/echo evidence, core and uncertainty projections, visibility mask, direct-target heatmap, supervision mask and pixel projections in robot-base mm. For occluded or uncertain frames the direct-target supervision mask is empty. The heatmap is populated only at supported pixels on positively labeled frames. The privileged inputs and outputs are for offline label construction. No actor ran.

### 3.2 Setup

| Item | Value |
|---|---|
| Pilot size and exact image hashes | 160 frames, 160 unique hashes |
| Physical sampling, image origin, public projection | 0.5 mm/pixel, 133 mm, existing executed EE pose and calibration |
| View phases | 20 longitudinal, 116 transverse, 24 oblique |
| Development recording groups | 2026121700 (58), 2026121702 (34), 2026121900 (34), 2026121901 (34) |
| Existing checkpoint provenance | L4 original job 52498821 and L5 T4 `boundary-52731568`, both hashes verified |
| Scheduler | No jobs submitted. Recorded capture artifacts reused. |

### 3.3 Results

| Outcome | Longitudinal | Transverse | Oblique | Total |
|---|---:|---:|---:|---:|
| Visible | 2 | 0 | 1 | 3 |
| Partially visible | 2 | 0 | 0 | 2 |
| Occluded | 3 | 0 | 1 | 4 |
| Visibility uncertain | 1 | 0 | 4 | 5 |
| Out of plane | 12 | 116 | 18 | 146 |
| Out of FOV | 0 | 0 | 0 | 0 |
| Total | 20 | 116 | 24 | 160 |

Fourteen frames intersect the core in the image. Nine have at least one nearby same-ray first L5 hit. Seven have at least one matching echo. Five pass the minimum of three columns. Across the 126 geometrically projected columns, 55 have first L5 hits near the core, 39 have an echo consistent with that hit, and 68 have a clearly more proximal bone interface. The remaining three columns have unresolved first-hit association. The existing weak semantic evaluator identifies 22 TP-only images, 25 SAP-only images, and 16 with both classes. Nearby bone recognition does not imply visual evidence of this annotated region.

All four positive longitudinal images come from waypoint 3 of four existing recordings. Their executed positions differ by at most 1.044 mm and their rotations by at most 0.454°. The fifth positive image comes from archived oblique frame 123. The five images occupy three coarse pose cells and four recording groups. Those two checks pass, while the minimum positive-frame check fails (5/15 required). The coarse cells can split geometrically similar poses at a bin boundary. No statistically independent test sample or new subject was created.

The largest unclipped discrepancy between the archived calibrated plane in robot-base space and public projection was 0.000102 mm. This is a numerical parity result for recorded transformations. It does not quantify physical calibration or anatomical label accuracy. All intersecting frames and difficult negatives are shown over the original B-mode, with visible-echo, occluder, and offline-geometry overlays kept separate.

### 3.4 Reading it

The immediate barrier is sparse, pose-concentrated positive supervision for this reference in these recordings. Most selected frames miss the core geometrically, with earlier bone or weak/ambiguous echoes further limiting evidence in views that cross it. This result supports stopping at the pilot. It leaves the proposed comparison between sonographic information and pose-only prediction untested. It also leaves occluded-region inference untested.

| Metric | Handcrafted A1 | Constant | Pose-only | Image-only | Image + pose |
|---|---|---|---|---|---|
| Precision, recall, false-positive rate | No comparable test | Not run | Not run | Not run | Not run |
| Median 2D, median 3D, and P90 3D error | No comparable test | Not run | Not run | Not run | Not run |
| Visible or occluded performance | No comparable labels in archived experiment | Not run | Not run | Not run | Not run |
| Coverage, abstention, and runtime | Historical A1 accepted 0/5 sessions under its archived landmark gate | Not run | Not run | Not run | Not run |
| Frozen test or fresh autonomous result | Not run in this campaign | Not run | Not run | Not run | Not run |

Expanded dataset, train/validation/test split, training and fresh execution were gated off. Exact duplicate and shared-prefix checks were run for the development pilot. Cross-split leakage, performance on unseen captures, and the ultrasound perturbation controls cannot be evaluated with no partitions or model. All four reserved seeds remained unopened.

### 3.5 Reproduction

Run from the pushed experimental checkout on HiPerGator. The reference and pilot source inventory shipped in the archive are sealed before labeling. Use a new output location to preserve the original artifacts.

```bash
repo=/blue/lampotan/share/vinhnguyen1/cssalt-sonogym
runtime=/blue/lampotan/share/vinhnguyen1/cssalt-sonogym-runtime
review=/blue/lampotan/share/vinhnguyen1/cssalt-sonogym/artifacts/mbb-direct-target-learning-050148
py="$runtime/envs/sonogym/bin/python"
protocol=experiments/unity_two_stage_transfer/mbb_direct_target_learning_v1.json
assets="$runtime/assets/data/HumanModels"
labels="$assets/selected_dataset_stl/s0010/combined_label_map.nii.gz"
ct="$assets/selected_dataset/s0010/ct.nii.gz"
semantics="$runtime/outputs/unity_two_stage_transfer/s0010_sap_semantic_review_v3/52078067/raw_prediction/s0010.nii.gz"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VTK_SMP_MAX_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 MPLCONFIGDIR=/tmp/sonogym-target-learning-mpl
export PYTHONPATH="$PWD:$PWD/source/spinal_surgery/spinal_surgery/evaluation:$PWD/workflows/two_stage_navigation:$PWD/workflows/perception_s0010:$runtime/envs/stage1-python"

"$py" -m workflows.mbb_direct_target_learning.inventory \
  --protocol "$protocol" --prior "$repo/artifacts/mbb-direct-sonographic-localization-023312/frozen-run" \
  --output "$review/pilot_inventory_repeat.json"

"$py" -m workflows.mbb_direct_target_learning.reference \
  --a "$review/annotator-a" --b "$review/annotator-b" --ct "$ct" --labels "$labels" \
  --config-file "$protocol" --comparison "$review/agreement/annotation_agreement.json" \
  --reviewer "$review/agreement/anatomical_review.json" \
  --historical "$repo/artifacts/mbb-end-to-end-210237/reference" \
  --output "$review/reference_repeat"

"$py" -m workflows.mbb_direct_target_learning.label_pilot \
  --protocol "$protocol" --inventory "$review/pilot_inventory_repeat.json" \
  --reference "$review/reference" --labels "$labels" --semantics "$semantics" \
  --conversion source/spinal_surgery/spinal_surgery/lab/sensors/cfgs/label_conversion.yaml \
  --echo-rules experiments/unity_two_stage_transfer/mbb_direct_sonographic_v2.json \
  --output "$review/pilot_repeat"

"$py" -m workflows.mbb_direct_target_learning.review_pilot \
  --pilot "$review/pilot_repeat" --destination "$review/pilot_repeat/figures"

"$py" -m unittest discover -s tests -p 'test_mbb_direct_target*.py'
```

Each independent annotation has its original rationale, script, and seal in the review ZIP. Patient-specific CT and derived labels are kept in authorized storage. The project references are archived for review without committing medical imagery or training datasets.
