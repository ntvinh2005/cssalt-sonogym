# Autonomous ultrasound target localization in s0010

This experiment tested whether frozen M1 could discover a provisional right L5 bony region, acquire independent local ultrasound, and verify the region online. The scientific readiness verdict remains `NOT_READY`. The separately authorized engineering experiment has no B0 comparison.

## Result

**Both sessions discovered candidates and acquired all 24 local views. Both abstained. Live M1 can direct local acquisition, while verified target localization remains unestablished.**

| Metric | Previous shadow | Active session 1 | Active session 2 |
|---|---:|---:|---:|
| Valid Stage 2 images | 102 | 126 | 126 |
| M1 detections | 8 | 14 | 18 |
| Offline-supported detections | 6 | 9 | 11 |
| Confirmed false-positive candidates | 2 | 3 | 3 |
| Active verification frames | 0 | 24 | 24 |
| Independently supporting views in an accepted estimate | Not established | 0 | 0 |
| Online final inter-view disagreement | Not established | N/A | N/A |
| Final target core distance | N/A | N/A | N/A |
| Online target acceptance | NO | NO | NO |
| Independent anatomical verification of a released target | N/A | N/A | N/A |
| Final feasibility verdict | NOT_TESTED | FAILED_LOCAL_VERIFICATION | FAILED_LOCAL_VERIFICATION |

The prior anatomical reference remains provisional. Clinical target validation remains unestablished.

## 1. Active Stage 2 — can M1 direct and verify ultrasound acquisitions?

`workflows/two_stage_navigation/capture_simple_landmark_sweep.py` runs the unchanged Stage 2 scan, and `workflows.mbb_target_verification.feasibility` schedules local views and records online decisions.

**Criterion.** The source and at least one fresh local observation must both be in the original verifier's distinct-view support set. Distinctness requires different image hashes and at least 2 mm translation or at least 1° full 3D rotation of the achieved probe. Spatial agreement is the larger of the two directional nearest-point P95 distances and must be at most 2 mm. The candidate and joint region extent limit is 6 mm. The original longitudinal TP context check and veto for contradictory distinct candidates remain in force. M1 candidates require no continuous TP–SAP profile.

### 1.1 Method

Two development sessions reused the historical actor-visible Stage 1 `cf7_00` context. The initial 102 commands were regenerated from it using the existing E1-M configuration, and the sealed logs were compared to the complete prior shadow scan. No target-specific waypoint was injected. The M1 network receives one normalized B-mode frame. Projection and view verification use public robot-base poses. The legacy Stage 1 longitudinal context check uses the Stage 1 command band and the frozen segmentation and echo logic. The feasibility actor payload omits the simulator's realized patient-relative indices and level hypotheses.

When clock, motion, contact, and image checks permit, the policy takes an eligible scan hypothesis and uses the existing 16-offset local acquisition bank around its source command. Within a translation group, it prioritizes yaws by the projected candidate's distance from the plane estimated from the source pose. Actual view differences are measured from the returned robot-base poses. The acquisition attempts, including failures, share a 24-command local budget. If verification fails, the scan resumes at the next original waypoint and can try a later candidate using the remaining budget. Original controller steps are capped at 16,500. It leaves contradictory eligible observations in the verifier.

### 1.2 Setup

| Input | Value |
|---|---|
| Base revision | `06173894d9130aa494d49739e4191d78b7a5d20b` |
| Executed revision | `45608eb2e009f6e7da60363be5f6ac0ce5b98a8a` |
| Protocol | `experiments/unity_two_stage_transfer/mbb_autonomous_localization_feasibility_v1.json` |
| M1 checksum | `b7070702569154ec76d2e0cbbed6a65d246c330738fab5fd8413666cde5d41ff` |
| M1 operating threshold | `0.6232048869132996`, read and checked against the sealed model receipt |
| Stage 1 source | `cf7_00`, SHA-256 `1fcfd37760034feaf5eccca586a687713a04181fcb943df293d5b1c213a1f4a8` |
| Development seeds and jobs | `2026122506` / `53660199`, `2026122507` / `53660335` |
| Execution | One NVIDIA L4 and four CPU cores per job, 12 GiB host request, serial dependency |
| Acquisition stop | `2026-12-01T15:50:27Z` absolute maximum, with a packaging reserve |

From the experimental study directory, `SUBMITTED_COMMANDS.sh` records both exact Slurm invocations and the historical cutoff. Each job ran `hpg/jobs/s0010_mbb_direct_target_robot.sbatch` in feasibility mode. The four reserved seeds `2026121800` through `2026121803` were untouched.

### 1.3 Results

| Accounting | Session 1 | Session 2 |
|---|---:|---:|
| Original scan commands captured | 102/102 | 102/102 |
| Local commands captured | 24/24 | 24/24 |
| Qualifying-contact, fresh, synchronized total | 126/126 | 126/126 |
| Local frames distinct from their source and new by hash | 24/24 | 24/24 |
| Local search triggers, zero-based source frame | 1, 18 | 1, 18 |
| Local commands used by trigger | 16, 8 | 16, 8 |
| Action steps | 5,103 | 5,142 |
| Verified support frame count | 0 | 0 |

**Verdict.** Both runs returned ABSTAINED. All 48 local online checks recorded LONGITUDINAL_CONTEXT_NOT_SUPPORTED.

### 1.4 Reading it

- Both sessions resumed the original scan after the first 16-command search and tried a later scan hypothesis with the remaining eight commands.
- Each run had 14 valid longitudinal images and seven commanded within the Stage 1 L5 band. The longest supported TP run in those views was zero columns in each run. The original rule requires three.
- The captured 102-command initial plans exactly match the historical actor-visible shadow plan. Local commands were generated after a detection using only the requested Stage 2 command and the candidate projected with public robot-base geometry.
- The two Slurm jobs completed in 4m04s and 4m09s, serially. Peak sampled host RSS was 6.46 GiB. The 27 focused perception and multi-view tests passed.

### 1.5 Files

| File | Contents |
|---|---|
| `FROZEN_INTEGRITY.json` | Exact model, Stage 1, rule and reference hash verification |
| `robot-*/session/waypoints.json` | Original Stage 2 commands |
| `robot-*/session/direct_target_actor.json` and its SHA-256 seal | Hypotheses, local commands, source associations, online decisions and supporting indices |
| `robot-*/session/public/` | Raw ultrasound, actual 6DoF, camera and per-frame freshness metadata |
| `slurm_accounting.psv` | Job accounting |

## 2. Independent evaluation — did the active observations confirm the provisional target?

`workflows.mbb_target_verification.robot_review` validates the hashes before reading evaluator geometry. `workflows.mbb_target_verification.feasibility_report` summarizes the two sessions and reconstructs the unchanged TP context check.

**Criterion.** Session success requires online acceptance, fresh distinct local support linked to the original candidate, and qualified target evidence on all accepted supporting images. The evaluator checks echo-to-prediction distance and the final region against the frozen reference core and uncertainty envelope. The engineering distance limit is 2 mm, with 5 mm also reported descriptively.

### 2.1 Method

The original native slice, echo, and visibility labeler runs on the sealed record. Privileged geometry is opened after the actor output seal is checked. Views with target outside the plane or field of view and an M1 detection count as false positives. Occluded and uncertain labels are separate diagnostic categories. A supported detection requires the original direct or partial echo category. For an online result, the evaluator measures the median point and median surface distance of the returned region, and verifies the supporting prediction centers within 2 mm of qualified target echo pixels.

### 2.2 Setup

| Input | Value |
|---|---|
| Reference checksum | `79044102231592d14a14263dd37774e55faf17d988eb1903750c4c976441d14e` |
| Reference | Frozen provisional right L5 TP root and lateral SAP neck |
| Coordinate comparison | Robot-base millimeters projected through the frozen calibration |
| Evaluator source | Original labeler, native grids and CT accessible offline only |

```bash
bash REPRODUCE_REVIEW.sh 53660199 NEW_REVIEW_1
bash REPRODUCE_REVIEW.sh 53660335 NEW_REVIEW_2
bash REPRODUCE_COMPARISON.sh NEW_REPLAY_OUTPUT
```

### 2.3 Results

| Session | Source → local | Translation (mm) | Full rotation (°) | Plane orientation (°) | Region P95 (mm) | Frozen echo categories |
|---|---:|---:|---:|---:|---:|---|
| 1 | 1 → 6 | 7.82 | 2.86 | 2.33 | 1.919 | uncertain → direct |
| 1 | 1 → 8 | 11.71 | 3.91 | 2.91 | 1.767 | uncertain → partial |
| 2 | 1 → 4 | 8.25 | 2.92 | 2.33 | 3.892 | direct → uncertain |
| 2 | 1 → 6 | 13.89 | 4.92 | 4.02 | 2.021 | direct → direct |
| 2 | 1 → 8 | 5.89 | 2.27 | 1.70 | 0.407 | direct → uncertain |
| 2 | 1 → 17 | 1.63 | 1.57 | 1.52 | 15.512 | direct → occluded |
| 2 | 18 → 24 | 12.28 | 7.26 | 7.05 | 1.634 | partial → direct |
| 2 | 18 → 25 | 8.69 | 2.92 | 2.56 | 2.545 | partial → direct |

### 2.4 Reading it

- The closest fully supported distinct source/local pair was session 2, frames 18 and 24. The two centers were 0.211 and 0.134 mm from the provisional core. The corresponding center-to-qualified-echo distances were 1.285 and 0.179 mm. Both images were fresh, and the actual poses meet the distinct-view criterion. This pair is diagnostic evidence from an abstained session.
- In session 1, frames 6 and 8 had qualifying target echoes and were within 2 mm of the source prediction. Source frame 1 was itself labeled uncertain and its predicted center was 4.070 mm from the nearest qualifying target echo.
- Among all unique, size-eligible predictions, the maximum diagnostic pair disagreement was 24.20 mm and 43.96 mm. This includes unrelated candidates. The online decision retained the original veto and did not cherry-pick a close pair.
- All 9 and 11 supported detections respectively lay within both 2 and 5 mm of the provisional reference core. There were no final estimates to evaluate.
- All 48 new local frames were novel by hash against the audited historical pools, and the valid raw images had zero exact duplicates between the sessions. Six local images in session 1 and five in session 2 had direct or partial target evidence under the frozen labeler.
- The two full actor decision ledgers, heatmaps, and public acquisitions were sealed. The offline parity replay agreed on all 252 M1 operating decisions. Both videos decoded all 126 synchronized acquisitions.

### 2.5 Files

| File | Contents |
|---|---|
| `review-*/frames.csv` | All acquired images, model outcomes, visibility and reference distances |
| `review-*/local_dispatch_ledger.csv` | Every local command and its observed outcome, including executed-pose differences |
| `review-*/active_local_acquisitions_actor_only.png` | Source and local frames with online predictions |
| `review-*/active_bmode_examples.png` | Separate raw, actor and evaluator overlays |
| `review-*/active_trajectory_and_regions.png` | Executed trajectory and projected 3D candidate footprints |
| `review-*/s0010-m1-active-executed-acquisition.mp4` | Actual simulator camera and synchronized ultrasound |
| `FEASIBILITY_COMPARISON.json` | Cross-session audit, local support, agreement and longitudinal context |
