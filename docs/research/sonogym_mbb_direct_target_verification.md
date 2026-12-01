# Matched-pose verification of the frozen direct ultrasound target model

The experiment compares the original four predictors on fresh controlled s0010 acquisitions. It also checks the frozen M1 integration in the existing Stage 2 scan after evaluating the original autonomous readiness gate.

## Result

**The prospective experiment did not establish an advantage over the constant anatomical prior. The frozen autonomous readiness gate failed.**

| Step | Evidence | Criterion | Result |
|---|---|---|---|
| Matched-pose discrimination | Six independent supported versus supervised-negative neighborhoods | At least ten for interpretation beyond exploratory evidence | Exploratory |
| Original autonomous readiness | 57 images after the original development-overlap exclusion | All original checks | Failed gain over B0 and the shuffle control |
| Robot integration | Stage 2 shadow diagnostic using historical Stage 1 context | Frozen M1 on synchronized fresh ultrasound without target-directed motion | Completed with eight detections and zero released regions |

All sources use the same simulated anatomy. The reference is the provisional right L5 external cortical region at the transverse-process root and lateral superior-articular-process neck, associated with the right L4 medial branch. Clinical target validation remains unestablished.

## 1. Matched-pose verification — does ultrasound separate evidence within similar poses?

`workflows.mbb_target_verification.plan`, `hpg/jobs/s0010_mbb_matched_target_capture.sbatch`, and `workflows.mbb_target_verification.evaluate` freeze the candidate acquisition, run the robot, seal inference, and evaluate labels offline.

**Criterion.** Match actual poses within 2 mm and 1° of full rotation. Report the selected-pair subset within 1 mm and 0.5°, the effectively identical subset within 0.1 mm and 0.1°, and cases with absolute B0 confidence difference at most 0.05. A primary result with fewer than ten discordant neighborhoods stays exploratory. The autonomous gate in `mbb_direct_target_training_v1.json` remains in force.

### 1.1 Method

- Used the frozen CT-derived reference for offline acquisition planning. The planner considered 2,540 offsets around 238 prior geometry anchors. It froze 18 out-of-plane boundary, four potential occlusion, and two other in-plane neighborhoods. Each condition was scheduled twice across four development seeds. The capture retained the original simulator and controller, with 0.55 mm and 0.65° motion convergence tolerances for this matching experiment.
- Executed four sweeps of 24 planned waypoints using seeds `2026122501` through `2026122504`. Stored recorded image, public 6DoF pose, the declared acquisition and motion history, and a separate evaluator-only pose replay. Reused the frozen labeler after all fresh predictions and image hashes were sealed.
- Formed connected components over actual poses using the two matching limits jointly. Within each component and category, picked one pair minimizing the Euclidean combination of translation divided by 2 mm and rotation divided by 1°. Ties break by capture record order. Score ranking awards half credit for absolute differences up to `1e-8`. Supported versus supervised-negative is the primary category. Occlusion and uncertain evidence are diagnostic categories.
- Audited exact hashes and actual pose neighbors against all 603 development images, the 172 fitting and 204 validation images, and the 39 earlier prospective images. Audited T4's 2,000 recorded native fitting entries and its parent L5 checkpoint's 514 included fitting rows using their native pose and acquisition provenance. The stricter sensitivity excludes neighbors from every audited source. The original readiness eligibility uses the historical development-overlap rule, and both analyses keep the complete fresh-cohort prediction seal and shuffle donor mapping.
- Used the historical CPU FP32 implementation. The prior prospective original predictions replayed with the same decisions from all four predictors. The full-precision M1 threshold is `0.6232048869132996`. Candidate centers and extent use the original peak component at 60% of the peak and 0.5 mm pixel spacing. The CT reference NPZ SHA-256 is `79044102231592d14a14263dd37774e55faf17d988eb1903750c4c976441d14e`.

### 1.2 Setup

| Input | Value |
|---|---|
| Base revision | `870114053917e06d92274d54c9369db9a14a6237` |
| Acquisition revision | `7e2351d06121b324852d85dbe7aa307312fdd6a4` |
| Acquisition job | `53627964`, `anest-dept`, 4 CPUs, 1 NVIDIA L4, 12 GiB requested |
| Frozen predictors | `artifacts/mbb-direct-target-training-064121/run-53623441/models/` |
| Predictor receipt SHA-256 | `77c6d5a5bba79fc91b27b133c9ba70f86bf9606aee61e09eee544ee694d9ff6e` |
| Individual thresholds | B0 0.7102801401089454, B1 0.5944421291351318, M1 0.6232048869132996, M2 0.3854900896549225 |
| Fresh captures | `artifacts/mbb-direct-target-autonomous-072551/capture-53627964/` |
| Protocol | `experiments/unity_two_stage_transfer/mbb_direct_target_verification_v1.json` |

From the experimental worktree, run:
```bash
study=/blue/lampotan/share/vinhnguyen1/cssalt-sonogym/artifacts/mbb-direct-target-autonomous-072551
bash "$study/REPRODUCE.sh" "$study/replay-review"
```

The script uses the existing SonoGym Python runtime and creates a new output directory. `SUBMITTED_COMMANDS.sh` records the exact original scheduler invocations and their historical cutoff.

| Fresh acquisition accounting | Number |
|---|---:|
| Attempted | 96 |
| Invalid or rejected by capture integrity | 0 |
| Exact duplicates in the cohort or against audited sources | 0 |
| Full evaluation | 96 |
| Excluded by the original development pose-overlap rule | 39 |
| Original readiness cohort | 57 |
| Further excluded by the historical and pretraining pose audit | 14 |
| Strict overlap-excluded cohort | 43 |

### 1.3 Results

Full prospective cohort includes 51 supported positives (29 direct and 22 partial), 28 supervised negatives (all out-of-plane), four occluded cases, and 13 uncertain cases.

| Metric | B0 | B1 | M1 | M2 |
|---|---:|---:|---:|---:|
| PR-AUC on 79 supervised images | 1.0000 | 0.6647 | 0.9981 | 0.9974 |
| Precision | 51/51 | 47/71 | 49/50 | 51/56 |
| Recall | 51/51 | 47/51 | 49/51 | 51/51 |
| False positives | 0/28 | 24/28 | 1/28 | 5/28 |
| F1 | 1.000 | 0.770 | 0.970 | 0.953 |
| Confidence threshold accepted, all labels | 57/96 | 84/96 | 55/96 | 63/96 |
| Direct positives accepted | 29/29 | 29/29 | 29/29 | 29/29 |
| Partial positives accepted | 22/22 | 18/22 | 20/22 | 22/22 |
| Difficult supervised negatives accepted | 0/22 | 18/22 | 1/22 | 2/22 |
| Occluded diagnostic acceptance | 0/4 | 4/4 | 0/4 | 0/4 |
| Uncertain diagnostic acceptance | 6/13 | 9/13 | 5/13 | 7/13 |
| Accepted-positive median / P90 core distance (mm) | 0.383 / 0.582 | 3.007 / 9.767 | 0.263 / 0.617 | 0.309 / 0.625 |
| Same 49 accepted positives, median core distance (mm) | 0.383 | — | 0.263 | — |
| Positives accepted within 2 mm of core | 51/51 | 20/51 | 49/51 | 51/51 |
| Positives accepted within 5 mm of core | 51/51 | 32/51 | 49/51 | 51/51 |

| Matched comparison | Denominator | B0 | B1 | M1 | M2 |
|---|---:|---:|---:|---:|---:|
| Supervised-negative ranking | 6 | 6/6 | 2/6 | 6/6 | 6/6 |
| Supervised-negative median confidence difference | 6 | 0.458 | -0.001 | 0.797 | 0.793 |
| Supervised-negative correct selective acceptance | 6 | 6/6 | 0/6 | 6/6 | 6/6 |
| Supervised-negative comparison accepted | 6 | 0/6 | 5/6 | 0/6 | 0/6 |
| Strict-pose supervised-negative ranking | 1 | 1/1 | 0/1 | 1/1 | 1/1 |
| Bone-occluded ranking | 2 | 2/2 | 1/2 | 2/2 | 2/2 |
| Uncertain ranking | 5 | 5/5 | 4/5 | 4/5 | 4/5 |
| Uncertain ranking, near-equal B0 confidence | 2 | 2/2 | 1/2 | 1/2 | 1/2 |

There were zero effectively identical or near-equal-B0 primary pairs. One uncertain diagnostic pair had an effectively identical pose. The strict history and pretraining exclusion retained one primary pair, ranked correctly by B0, M1 and M2. The category-specific samples are not pooled.

| Actively audited earlier source | Rows | Exact image matches | Actual neighbors within 2 mm and 1° | Within 5 mm and 10° |
|---|---:|---:|---:|---:|
| Development | 603 | 0 | 39 | 94 |
| Target fitting | 172 | 0 | 37 | 92 |
| Target validation | 204 | 0 | 0 | 2 |
| Previous prospective | 39 | 0 | 8 | 44 |
| T4 fitting, native | 2,000 | 0 | 0 | 10 |
| Parent L5 checkpoint fitting, native | 514 | 0 | 13 | 68 |

| Gate measure | Requirement | Measured on the 57-image eligible set |
|---|---:|---:|
| Prospective supported positives | ≥12 | 28 |
| Prospective supervised negatives | ≥12 | 18 |
| M1 precision | ≥0.65 | 26/27 |
| M1 recall | ≥0.50 | 26/28 |
| M1 supervised-negative false-positive rate | ≤0.10 | 1/18 |
| M1 median 3D core distance | ≤5 mm | 0.337 mm |
| M1 fraction of positives within 5 mm | ≥0.40 | 26/28 |
| M1 PR-AUC gain over both baselines | ≥0.05 | −0.0062 vs B0, +0.4210 vs B1 |
| M1 PR-AUC drop on blank images | ≥0.10 | 0.3851 |
| M1 PR-AUC drop on matched shuffle | ≥0.10 | 0.0050 |

**Verdict.** `EXPLORATORY_INSUFFICIENT_INDEPENDENT_NEIGHBORHOODS` for the matched-pose result. `NOT_READY` for the original autonomous gate.

### 1.4 Reading it

- B0 reached 1.000 PR-AUC on the full, original-eligibility and strict overlap-excluded cohorts. B0 can therefore separate the supervised cases in this cohort using probe pose and the fixed target learned from training supervision.
- M1 scored below B0 on all three cohorts. On the 20 common accepted positives remaining after the strict overlap exclusion, median core distance was 0.448 mm for M1 and 0.316 mm for B0.
- M1 PR-AUC fell from 0.9981 to 0.6456 with blank input and to 0.6480 with local masking on the full cohort. The matched shuffle reached 0.9944. The shuffle paired donors at a median 0.087 mm translation and 0.024° plane-angle difference. Zero donors crossed directly between supported and supervised-negative labels (48 supported-to-supported and 26 negative-to-negative). These controls show sensitivity to removing signal while leaving the incremental contribution beyond geometrically similar images unresolved.
- Point-to-reference distances describe correspondence to a sampled provisional region from 1.5 mm CT voxels. They give no estimate of actual nerve-position error.
- In the effectively identical uncertain pair (0.024 mm and 0.008°), M1 assigned 0.603 to the supported example and 0.795 to the uncertain comparison. B0 assigned 0.779 and 0.777. That diagnostic pair illustrates image sensitivity without demonstrating correct discrimination.
- Each of the 13 pair panels includes both acquired B-mode images, both achieved poses, the frozen evidence masks, M1 heatmaps, B0 projections, and the result.

### 1.5 Files

| File | Contents |
|---|---|
| `plan/SHA256SUMS`, `plan/pass*_manifest.json` | Protocol and four sealed acquisition passes |
| `evaluation/prospective/prediction_seal.json` | Checksums for the four predictors and image controls |
| `evaluation/results.json`, `evaluation/overlap.json` | Full and sensitivity metrics, original gate, provenance audit |
| `evaluation/pairs.csv`, `evaluation/pairs.json` | Selected pairs, thresholds, disagreements, and ranking by category |
| `review/matched_pairs/` | Raw and annotated matched images |
| `review/all_matched_neighborhoods.png` | Signed confidence differences for every matched pair |

## 2. Stage 2 shadow diagnostic — can frozen M1 process live B-mode in the existing scan?

`workflows/two_stage_navigation/capture_simple_landmark_sweep.py` calls `workflows.mbb_target_verification.live` only when a direct-target mode is explicitly supplied. `workflows.mbb_target_verification.robot_review` opens evaluator geometry after checking the actor prediction seal.

**Criterion.** After the readiness failure, execute one frozen shadow diagnostic on the unchanged, non-target-guided scan. Require fresh synchronized acquisition and no target-directed movement, localization release, or online evaluator feedback.

### 2.1 Method

The network receives only one normalized B-mode image per inference. The actor uses the original public pose projection, existing Level-5 TP context, and frozen confidence threshold. The conditional autonomous mode uses the existing 16-offset local policy and multi-view verifier. Its agreement rule is the maximum of the two 95th-percentile nearest-point distances with a 2 mm limit, actual distinctness from the original verifier, and the existing 6 mm diameter limit. Shadow performs no local survey or multi-view acceptance.

### 2.2 Setup

| Input | Value |
|---|---|
| Stage 1 | Reused historical actor-visible session `cf7_00`, SHA-256 `1fcfd37760034feaf5eccca586a687713a04181fcb943df293d5b1c213a1f4a8` |
| Initial Stage 2 scan | Existing 102-waypoint E1-M, seed `2026122505` |
| M1 SHA-256 | `b7070702569154ec76d2e0cbbed6a65d246c330738fab5fd8413666cde5d41ff` |
| Frozen verdict | `readiness_gate.json`, `NOT_READY` |
| Slurm | `53628403` technical abort and `53628524` same-seed recovery, both 4 CPUs and one L4 |
| Commands | `SUBMITTED_COMMANDS.sh` and `REPRODUCE.sh` in the archive |

The first invocation acquired one valid image and zero predictions. The strict public contract had omitted the joint and simulation-time fields required by the original 6DoF validator. The recovery added those already public fields, verified the fix on the acquired frame, and repeated the same development seed. The actor stops and the job wrapper flags any incomplete capture or prediction ledger.

### 2.3 Results

| Measure | Result |
|---|---|
| Waypoints attempted / valid B-mode images | 102 / 102 |
| Image hashes new relative to all three compared source cohorts | 102/102 |
| Images in earlier sampled pose neighborhoods | 102/102 |
| Frozen-threshold M1 detections | 8 |
| First detection | Frame 2, confidence 0.785, extent 3.20 mm, 0.799 mm center-to-core distance |
| Supported detections by offline geometry and echo criteria | 6/8 (2 direct, 4 partial) |
| Off-plane detections by offline evaluation | 2/8 (center-to-core distances 20.65 and 37.95 mm) |
| Detected extents | 2.24–6.02 mm, seven within the 6 mm extent bound |
| Distinct compatible pairs reported offline | 3/10 pairs between two supported, size-eligible detections within 2 mm, median of all ten 2.31 mm |
| Longitudinal frames meeting the live TP context check | 0 |
| Local verification frames / independently verified views | 0 / 0 |
| Final accepted region / final anatomical distance | None / unavailable |
| Live-to-canonical batch parity | 102 images, max confidence difference 8.64 × 10⁻⁷, zero operating decisions changed |
| Elapsed in the shadow runner | 152.2 s |
| Video | 102 frames decoded, 1280 × 720 at 5 fps |

**Verdict.** The shadow integration completed on synchronized live simulator ultrasound. The actor released no accepted region. The supported estimate pairs and distances are evaluator-side diagnostics.

### 2.4 Reading it

- This execution reuses the historical Stage 1 context and therefore measures Stage 2 integration. Frame hashes establish new B-mode exposures. The achieved poses remain near previously sampled neighborhoods.
- Slurm recorded 2m37s for prospective acquisition, 1m54s for the technical abort, and 3m55s for the completed shadow run. All ran serially with four CPUs and one L4 each. Peak sampled host RSS was 6.34 GiB on the completed shadow run.
- The original autonomous readiness failure remains in effect.
- The reserved confirmation seeds were untouched. The previous prospective seed was used only to audit historical overlap and reproduce frozen inference. Twenty-four focused target and Stage 2 multi-view tests passed.

### 2.5 Files

| File | Contents |
|---|---|
| `robot-53628524/session/direct_target_actor.sha256` | Actor outputs and synchronized acquisition hashes |
| `review/robot/session_results.json` and `review/robot/frame_results.json` | Offline audit of the sealed session including acquisition integrity and candidate correspondence |
| `review/robot/shadow_trajectory_and_regions.png` | Executed 6DoF geometry and descriptive candidate projections |
| `review/robot/video_verified.json` | Decoded camera and ultrasound review MP4 receipt |

