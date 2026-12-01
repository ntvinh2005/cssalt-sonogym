# Target-guided ultrasound acquisition on s0010

This offline simulator study measures whether pose selection using a sealed provisional right L5 cortical reference yields diverse, image-supported examples. The base is `02270c7374f292cbc0d9944ebb1dbf60234d7e93`. The study has no learned model or actor localization outcome.

## Result

**The targeted pilot passed both gates with 92 positives from 146 valid images in 92 executed pose groups.**

| Check | Observed result | Verdict |
|---|---|---|
| Frozen reference and archived pilot | Identical SHA-256 for the archived label replay | PASS |
| Primary targeted acquisition | 39 direct and 53 partial across 7 unsigned plane-normal neighborhoods | TARGETED_DATASET_PILOT_PASS |
| Reproduction with new seed and command groups | 17 positives across 17 new pose groups and 4 neighborhoods, 3 direct versus 5 needed | POSITIVE_COUNT_PASS_DIVERSITY_FAIL |
| Combined development data | 603 distinct images, 139 supported positives and 394 supervised negatives | 533 images with target-loss supervision |


## 1. Reference and baseline — Is the prior evidence reproducible?

**Criterion.** Verify the reference, the two annotation seals, the unchanged labeler, and the exact pilot label arrays before comparing with any new images.

### 1.1 Method

The target is the shared cortical surface at the cranial root of the right L5 transverse process and lateral neck of the right L5 superior articular process. Its anatomical rationale and uncertainty are preserved in the prior report. The geometry is used only to plan offline commands and label recorded images. [Independent anatomy and previous replay](sonogym_mbb_direct_target_learning.md)

The replay uses the original native central-plane and B-mode labeler. It requires first L5 bone within 1.5 mm of the core on the same ray and qualifying intensity, proximal contrast and distal contrast within two depth pixels of that hit and within 1.5 mm of the core. The original 0.75 mm CT sampling band about the central plane is retained. SonoGym's 2D mode uses one native image layer, and the band accounts for CT sampling resolution. Acoustic beam thickness was unmeasured. Positive images require at least three supported columns. Direct classification additionally requires at least 75% of geometrically applicable columns. Occluded, uncertain and off-plane cases retain separate labels.

### 1.2 Setup

The commands run from the experimental checkout in the pinned HiPerGator environment. Give each replay a new output directory. `old` and `context` address the original sealed inputs.

```bash
repo=/blue/lampotan/share/vinhnguyen1/cssalt-sonogym
runtime=/blue/lampotan/share/vinhnguyen1/cssalt-sonogym-runtime
study="$repo/artifacts/mbb-target-guided-053242"
old="$repo/artifacts/mbb-direct-target-learning-050148"
context="$repo/artifacts/mbb-end-to-end-210237/capture-52801423/context"
assets="$runtime/assets/data/HumanModels/selected_dataset_stl/s0010"
semantics="$runtime/outputs/unity_two_stage_transfer/s0010_sap_semantic_review_v3/52078067/raw_prediction/s0010.nii.gz"
py="$runtime/envs/sonogym/bin/python"
protocol=experiments/unity_two_stage_transfer/mbb_target_guided_acquisition_v1.json
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 MPLCONFIGDIR=/tmp/sonogym-target-guided-mpl
export PYTHONPATH="$PWD:$PWD/source/spinal_surgery/spinal_surgery/evaluation:$PWD/workflows/two_stage_navigation:$PWD/workflows/perception_s0010:$runtime/envs/stage1-python"

"$py" -m workflows.mbb_direct_target_learning.label_pilot \
  --protocol experiments/unity_two_stage_transfer/mbb_direct_target_learning_v1.json \
  --inventory "$old/pilot_inventory.json" --reference "$old/reference" \
  --labels "$assets/combined_label_map.nii.gz" --semantics "$semantics" \
  --conversion source/spinal_surgery/spinal_surgery/lab/sensors/cfgs/label_conversion.yaml \
  --echo-rules experiments/unity_two_stage_transfer/mbb_direct_sonographic_v2.json \
  --output "$study/archived_replay_repeat"
```

### 1.3 Results

| Check | Measured |
|---|---|
| Shared surface | 38.78 mm² |
| Reference NPZ SHA-256 | `79044102231592d14a14263dd37774e55faf17d988eb1903750c4c976441d14e` |
| Independent annotation seals | 7/7 and 21/21 entries matched |
| Archived pilot label array SHA-256 | `0724f5433217693c4ff03e09f541693530a22fc0b207cfa1a115169e41ee0250`, identical to original |
| Archived count | 160 images, including 3 direct, 2 partial, 4 occluded, 5 uncertain and 146 outside the plane |

**Verdict: PASS for the reference and archived replay.** The full projection and label arrays reproduce the frozen result byte for byte.

### 1.4 Reading it

- The common surface is an external bone surrogate on the shared 1.5 mm CT grid.
- The 432 distinct hashes in the five source recordings provide a strictly larger novelty comparison than the archived 160-image subset.

### 1.5 Files

`reference_integrity.json`, `archived_replay/results.json`, `archived_replay/manifest.json`, and the preceding workflow's sealed annotation archive.

## 2. Observability survey — Which commands are worth executing?

**Criterion.** Evaluate at most 2,000 unique geometric commands. Freeze the ranking and primary manifest before viewing new B-mode evidence. Log actual executed reachability separately.

### 2.1 Method

The existing CPU reduced-pose plane model uses the native skin surface and normals, 130 mm probe height, 133 mm image origin, 0.5 mm pixel spacing, one image plane of 200 by 150 pixels, and 1.5 mm label spacing. Native integer lookup and first acoustic-bone sample along each depth column produce a geometry-only screening result. Workspace bounds are X 100–180 and Z 70–200 in volume indices with native orientation 1–3 rad. Finite skin geometry and in-bounds commands establish only static feasibility. Actual controller and contact checks establish dynamic reachability.

The score combines the normalized in-FOV core fraction (weight 0.20), first-hit fraction (0.55), first-hit column count divided by 16 and capped at one (0.25), and proximal occluder fraction (penalty 0.22). Target-guided selections require at least three prospective first-hit columns. The ranking balances unsigned plane normal groups before routing the selected commands for movement. Prior commands within both 3 mm and 3° in nominal 6DoF are ineligible for a second slot. The existing movement tolerance also requires adjacent commands to differ by more than twice the capture tolerance in position or angle. Planned controls sample predicted proximal occlusion, in-plane near misses, nearby out-of-plane scans, TP without SAP, SAP without TP, and competing L4.

The conditional reproduction schedule adds a second contact grid with plane direction solved through the sealed core center. Its 63 commands are included in the total 2,000. The same ranking excludes all selected primary command groups and reserves 25 commands, with a maximum of 24 target-guided and eight controls. This schedule was sealed before opening primary ultrasound annotations. The achieved full poses are compared against every valid primary capture in the evaluation.

### 2.2 Setup

| Input | Verified setting |
|---|---|
| Geometry and ranking | `mbb_target_guided_acquisition_v1.json`, SHA-256 `a956b5477f9be17d14dcce7c83470bd10a919298e631895b1e548b4be9b612bd` |
| Primary command manifest | SHA-256 `d92e60bd0fa953fca17ab349aa18814d5e0ef9f27c174d7e8266bdffd11bebc6` |
| Reproduction command manifest | SHA-256 `bf0eae13d8d0b6d7a5203bf97a9f19fae95cc84424c87940b9f1831c95f1ff29` |

```bash
"$py" -m workflows.mbb_target_guided.survey --protocol "$protocol" \
  --reference "$old/reference" --labels "$assets/combined_label_map.nii.gz" --semantics "$semantics" \
  --surface-y "$assets/body_lowest_y_array.pt" --surface-normal "$assets/body_surface_normal_array.pt" \
  --output "$study/survey_repeat"

"$py" -m workflows.mbb_target_guided.reproduction --protocol "$protocol" \
  --reference "$old/reference" --labels "$assets/combined_label_map.nii.gz" --semantics "$semantics" \
  --surface-y "$assets/body_lowest_y_array.pt" --surface-normal "$assets/body_surface_normal_array.pt" \
  --primary "$study/survey/primary_manifest.json" --survey "$study/survey/poses.json" \
  --output "$study/reproduction_plan_repeat"
```

### 2.3 Results

| Nested primary survey and acquisition stages | Count |
|---|---:|
| Unique reduced-pose commands evaluated | 1,937 |
| Pass static workspace and skin-normal checks | 1,937 |
| Core intersects nominal central-plane sampling band | 240 |
| Core falls within sampled calibrated field of view | 215 |
| At least one qualifying geometric first hit | 163 |
| At least three qualifying geometric first hits | 137 |
| Selected after command diversity screen | 107 |
| Reached within tracking tolerances and valid fresh B-mode | 107 |
| Matching B-mode meets the frozen positive rule | 86 |

The 40 controls form a separate branch of the acquisition. The reproduction plan adds 63 surveyed poses, bringing the whole campaign to 2,000 unique geometric commands.

**Verdict: PASS for observing the annotated cortex from physically executed commands.** Dynamic reachability and acoustic evidence were established on the selected 86 target-guided views.

### 2.4 Reading it

- Reduced-pose geometry is a screening model. The archived commands show why an executed full pose is needed. The archived longitudinal positive waypoint predicts three matching first-hit columns at its nominal pose, compared with nine in the four archived achieved poses.
- Of the 107 executed geometry-prioritized commands, 21 did not yield a positive frame. Sixteen cases lost geometric evidence after actual motion, split into five outside the achieved plane, nine with insufficient first-hit correspondence and two fully occluded. Five kept at least three first-hit columns without sufficient qualifying B-mode. These are combined orientation, image-formation and qualification discrepancies with no isolated renderer attribution.

### 2.5 Files

`survey/`, `reproduction_plan_sealed/`, `primary_review/command_geometry.png`, `primary_review/nominal_planes.png`, and the scheduled and executed attempt records.

## 3. Fresh pilot — Are there enough diverse positive examples?

**Criterion.** The original 15-positive minimum is unchanged. The additional gate requires 10 distinct physical pose groups, three plane orientation groups, and five direct positive images across at least three pose groups. Exact duplicates are excluded from both gates. A physically distinct view is at least 2 mm away in recorded robot-base position or at least 1° away in recorded rigid rotation. Greedy representatives are processed in acquisition order. Plane orientation uses the unsigned normal and greedy representatives separated by at least 15°. This rule is frozen before acquisition. It does not treat changing speckle alone as a viewpoint.

### 3.1 Method

The preserved controller executes indexed commands, including its 0.35 rad orientation staging, 1 mm and 1° acquisition tolerances, 360 steps per local move and 16,500 total actions. No actor consumes the target, reconstruction, or annotation. The physical controller accepts only a precomputed command list. The Stage 1 context `cf7_00` is used as historical workspace context without running the Stage 1 policy in this experiment. Both development captures verify contact, exact executed probe pose, valid transition, monotonic acquisition producer and B-mode data before offline labeling.

At each accepted pose the saved snapshot includes the native coordinate map and robot-base 6DoF. Offline evaluation reproduces the raw label image with the original source voxel lookup and calls the byte-identical target labeler. Archive matches, repeated hashes and reproduced poses are kept in the records and excluded from the relevant gate. The two new simulator seeds are 2026122311 and 2026122312. The native renderer did not expose a separately controlled field seed in these logs.

### 3.2 Setup

| Run | Capture revision | Job | Requested resources |
|---|---|---|---|
| Primary | `fa8d9b1453b6a2287b50c324f736e15b99fa9bb5` | `53619481` | 4 CPUs, one NVIDIA L4, 30 GiB RAM, 25 min |
| Reproduction, original request | `93721ceaf9bd6644715a2d8d2cae58bc90cf62eb` | `53619935` | 4 CPUs, one NVIDIA L4, 30 GiB RAM, 15 min. Cancelled pending. |
| Reproduction, executed | `8839ba5d78bd1824a9b3420e721f9563b8386790` | `53620897` | 4 CPUs, one NVIDIA L4, 12 GiB RAM, 15 min |

The original commands used the two separate manifest SHA-256 values from §2.2. All submissions had an absolute cutoff at 2026-12-01 07:17:42 UTC, before the campaign deadline at 07:32:42 UTC. For a fresh authorized reproduction, set new absolute cutoffs. Use the saved schedule and capture revision. Do not overwrite the original study.

```bash
# Set capture_commit, acquisition_cutoff_epoch, slurm_local_deadline and fresh_study before submission.
manifest="$study/survey/primary_manifest.json"
conf_sha=$(sha256sum "$protocol" | cut -d' ' -f1)
manifest_sha=$(sha256sum "$manifest" | cut -d' ' -f1)
sbatch --parsable --deadline="$slurm_local_deadline" --chdir="$PWD" \
  --output="$fresh_study/primary-%j.log" \
  --export="ALL,SONOGYM_CONFIG_FILE=$context/machine-config.env,MBB_CAPTURE_COMMIT=$capture_commit" \
  hpg/jobs/s0010_mbb_target_guided_capture.sbatch "$fresh_study" "$manifest" "$manifest_sha" \
  "$conf_sha" "$acquisition_cutoff_epoch" yes

"$py" -m workflows.mbb_target_guided.evaluate --protocol "$protocol" --archived "$old" \
  --reference "$old/reference" --labels "$assets/combined_label_map.nii.gz" --semantics "$semantics" \
  --survey "$study/survey/poses.json" --schedule "$manifest" \
  --capture "$study/capture-53619481/session" --output "$study/primary_evaluation_repeat"

"$py" -m workflows.mbb_target_guided.evaluate --protocol "$protocol" --archived "$old" \
  --reference "$old/reference" --labels "$assets/combined_label_map.nii.gz" --semantics "$semantics" \
  --survey "$study/reproduction_plan_sealed/poses.json" \
  --schedule "$study/reproduction_plan_sealed/reproduction_manifest.json" \
  --capture "$study/capture-53620897/session" --primary "$study/primary_evaluation" \
  --output "$study/reproduction_evaluation_repeat"

"$py" -m workflows.mbb_target_guided.review --survey "$study/survey/poses.json" \
  --schedule "$manifest" --reference "$old/reference/reference.npz" --surface "$old/annotator-b/l5_exterior.vtp" \
  --capture "$study/capture-53619481/session" --evaluation "$study/primary_evaluation" \
  --output "$study/primary_review_repeat"
```

### 3.3 Results

| Metric | Archived pilot | Target-guided pilot | Reproduction |
|---|---:|---:|---:|
| Attempted acquisitions | Unknown for the archived subset | 147 | 25 |
| Valid ultrasound images | 160 | 146 | 25 |
| Exact images unique against all compared recordings | 160 distinct within pilot | 146/146 against the 432 archived hashes and within the new cohort | 25/25 exact, 24/25 after pose comparison with the primary cohort |
| Target core in plane | 14 | 124 | 24 |
| Target core in calibrated FOV | 14 | 123 | 24 |
| Direct positives | 3 | 39 | 3 |
| Partially supported positives | 2 | 53 | 14 |
| Total positive images | 5 | 92 | 17 |
| Bone-occluded images | 4 | 12 | 2 |
| Uncertain evidence | 5 | 19 | 5 |
| Out-of-plane images | 146 | 22 | 1 |
| Out-of-FOV images | 0 | 1 | 0 |
| Positive fraction among valid images | 5/160 (3.125%) | 92/146 (63.01%) | 17/25 (68.00%) |
| Positive fraction conditional on intersecting the plane | 5/14 (35.71%) | 92/124 (74.19%) | 17/24 (70.83%) |
| Positive executed pose groups | 2 | 92 | 17 |
| Positive plane orientation groups | 2 | 7 | 4 |
| Direct positive pose groups | 2 | 39 | 3 |
| Original count gate | FAIL | PASS | PASS |
| New diversity gate, applied retrospectively to the archived pilot | FAIL | PASS | FAIL, 3 direct images versus 5 required |
| Acquisition runtime | Unknown for the archived subset | 183.44 s inside the capture program | 70.23 s |

The single failed command was a SAP-without-TP control. It timed out after 360 steps at 0.201 mm position error and 2.539° orientation error. It was kept in the manifest and not replaced. For the 146 accepted commands the maximum reduced tracking errors were 1.000 mm and 0.994°. The numerical calibration discrepancy of the image projection was at most 0.000104 mm.

| Planned primary arm | Valid images | Positive images |
|---|---:|---:|
| Geometry-prioritized target | 107 | 86 |
| Predicted proximal occlusion | 10 | 1 |
| Predicted in-plane near miss | 6 | 4 |
| Predicted TP without SAP | 6 | 1 |
| Predicted SAP without TP | 5 | 0 |
| Nearby out-of-plane | 6 | 0 |
| Competing L4 | 6 | 0 |

Six controls yielded qualified echoes after execution. Control selection uses predicted geometry and anatomy at commanded poses, while echo labels use measured poses and fresh images. Of the 33 remaining valid controls, 6 contained only TP, 11 only SAP, 4 both and 12 neither under the existing weak right L5 interface labels. Twenty-four contained at least three columns with a first L4 hit and a qualifying nearby B-mode echo. The seven positive plane neighborhoods contain 15, 13, 25, 18, 7, 6 and 8 images in acquisition-created order. Executed anatomical plane families account for 17 longitudinal, 65 oblique and 10 near-transverse positive images.

**Verdict: TARGETED_DATASET_PILOT_PASS.** The 92 positives exceed 15 and span 92 executed pose groups versus 10 required. Seven plane neighborhoods exceed three required. The direct subset contains 39 positives in 39 groups. Both direct thresholds are met. The reproduction yielded qualifying echoes at 17 actual poses distinct from the whole primary capture, in 4 plane neighborhoods. Three met the direct category. The additional cohort reproduces direct and partial evidence in new views and falls short of the five-direct-image criterion when scored separately. Its single primary-near pose was uncertain and was excluded from the reproduction diversity audit.

The Slurm group RAM cap was 62.5 GiB and an unrelated job reserved 48 GiB. The first reproduction submission's 30 GiB request stayed pending for 15 min 06 s. The executed primary used 6.36 GiB peak host RSS. The reproduction resubmission reserved 12 GiB and used 6.32 GiB peak. The revised launch check counted the submitting user's work and SonoGym jobs separately from unrelated group work. Both physical captures used at most four SonoGym CPUs and one GPU at a time. The Slurm execution times were 4 min 15 s and 2 min 27 s. The schedules, seeds, simulator and evaluator were identical to the frozen plans.

### 3.4 Reading it

- The observed improvement supports collecting specifically for the anatomical target. These fractions describe deliberately target-enriched sampling.
- The positive images occupy several executed plane families. Oblique orientations supply most of the examples.
- For the 86 positive prioritized frames the median RMS difference of nominal and achieved plane corners was 1.06 mm. It was 2.09 mm for the five favorable commands that lost plane intersection, and 1.80 mm for the nine that lost first-hit correspondence. The geometric prediction is sensitive to evaluated plane shifts on the order of the achieved acquisition tolerance. These comparisons do not isolate which part of nominal-model or controller error caused the shifts.
- Both replay and evaluation used the frozen first-hit and echo rule, not an anatomical interpretation from brightness alone. The five mismatches with sufficient executed first hits leave probe orientation, acoustic response, correspondence and echo qualification unresolved.
- For any future split, combine the 2 mm/1° near-pose relationships and exact hash matches across all sessions, and keep acquisition sweeps intact. Reserve new held-out pose and orientation neighborhoods before any model fitting. Both fresh cohorts and the archived scans are inspected development data. Results remain within s0010.

### 3.5 Files

`primary_evaluation/manifest.json`, `frames.csv`, `attempts.csv`, `labels.npz` and `results.json` contain the data, checks and labels. Each label array row is addressed by `label_archive_index`. Native slice coordinates and unmodified B-mode are in the corresponding capture's `privileged/` and `public/` ledgers. The manifest includes the simulator seed and explicitly records that a separate speckle seed was unavailable. The `primary_review/` images include one contact sheet panel per positive image and named negative controls. `actual_acquisition.mp4` plays the synchronized robot camera snapshots and B-mode at 5 fps with offline overlays.


## 4. Existing data audit — How many images can supervise a future target model?

**Criterion.** Use the original visibility and supervision masks for each source. Remove exact duplicates and record global near-pose and sweep relationships. Preserve all files as development evidence.

### 4.1 Method

The frozen original 160-frame sample is retained for the primary comparison. At the researcher's request, the supplementary audit opens all remaining unique frames from the original synchronized recordings. It verifies their hashes and exact acquisition/pose correspondence with the sealed prior data before replaying the original labeling procedure. The shared sweep prefix remains one copy. The four reserved seeds remain unopened.

The combined inventory distinguishes supported positive images, supervised negatives with nonempty target-loss masks and frames excluded from target-loss supervision. It retains the measured poses, source sweep IDs, exact image digests, label archive row references and both global and positive pose-group assignments. All partitions are left unassigned within development.

### 4.2 Setup

```bash
"$py" -m workflows.mbb_target_guided.archive_remaining --pilot "$old/pilot_inventory.json" \
  --protocol experiments/unity_two_stage_transfer/mbb_direct_target_learning_v1.json \
  --prior "$repo/artifacts/mbb-direct-sonographic-localization-023312/frozen-run" \
  --output "$study/archived_remaining_inventory_repeat.json"

"$py" -m workflows.mbb_direct_target_learning.label_pilot \
  --protocol experiments/unity_two_stage_transfer/mbb_direct_target_learning_v1.json \
  --inventory "$study/archived_remaining_inventory_repeat.json" --reference "$old/reference" \
  --labels "$assets/combined_label_map.nii.gz" --semantics "$semantics" \
  --conversion source/spinal_surgery/spinal_surgery/lab/sensors/cfgs/label_conversion.yaml \
  --echo-rules experiments/unity_two_stage_transfer/mbb_direct_sonographic_v2.json \
  --output "$study/archived_remaining_repeat"

"$py" -m workflows.mbb_target_guided.training_pool --protocol "$protocol" --reference "$old/reference" \
  --dataset "$study/archived_replay" "$study/archived_remaining" \
  "$study/primary_evaluation" "$study/reproduction_evaluation" --output "$study/training_pool_repeat"
```

### 4.3 Results

| Source | Distinct images | Supported positive | Supervised negative | Excluded from target loss |
|---|---:|---:|---:|---:|
| Original archived pilot | 160 | 5 | 146 | 9 |
| Remaining archived images | 272 | 25 | 224 | 23 |
| Primary targeted scan | 146 | 92 | 23 | 31 |
| Fresh reproduction | 25 | 17 | 1 | 7 |
| Combined development inventory | 603 | 139 | 394 | 70 |

**Verdict: 533 development images have usable target-loss supervision.** The 139 positive images contain 58 direct and 81 partially supported views in 117 pose groups and 7 plane neighborhoods. Exactly 70 images are occluded or uncertain and have no direct-target heatmap loss.

### 4.4 Reading it

- The full archived set contains 30/432 positives (6.94%), including 16 direct positives. Applying the new gate retrospectively yields 11 pose groups and three plane neighborhoods. The earlier 160-image result characterizes a subset of this archive.
- Target-guided acquisition adds 109 positive images and broadens actual supporting viewpoints. Of the 139 pooled positives, 92 come from the primary sweep. Future model assessment needs held-out pose neighborhoods and acquisition sweeps to isolate image content from replay and pose cues.
- The 603 images establish a labeled within-subject development pool. Model learning and generalization remain untested. A larger collection and training require a separate decision.

### 4.5 Files

`archived_remaining_inventory.json`, `archived_remaining/`, `full_archived_diversity.json` and `training_pool/` preserve the expanded audit. The two fresh cohorts have separate evaluation folders and sealed acquisition manifests.
