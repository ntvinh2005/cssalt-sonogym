# Phase 1 multi-lane ultrasound reconstruction

This experiment measures observed cortical geometry from synchronized raster captures. Clinical validation remains NOT_ESTABLISHED. Reference v1.0 SHA-256 `fb402b21569c04a0b0ec868a81104d9a87378f9cde9d9b509aebda16a736ea71`.

## Result

**The experiment produced 1,901 synchronized raster images and point clouds for 3 anatomies.** Compare the central-only and multi-lane geometries in `review/reconstruction.html`. The report treats registration, geometric sampling, qualified echo and ultrasound-only reconstruction as distinct measurements. No surface was completed or interpolated.

## 1. Fixed rectangle — how much anatomy falls inside the setup?

**Criterion.** Keep one 84 × 180 mm rectangle, 6 mm lane spacing and 3 mm sampling across all anatomies. Count statically excluded positions separately.

### 1.1 Method

Home uses the midpoint of the existing simulator placement's initialization bounds. The setup and posterior-contact transit checks are anatomy-assisted. No vertebral level or target centers enter the route. The mechanically guarded command envelope is distinct from the search rectangle. Bounding-box coverage here counts surface voxels whose lateral and longitudinal coordinates fall in the rectangle. It does not measure visibility. Offline sensitivity checks displace Home by 12 mm along either horizontal axis.

### 1.2 Setup

Audit job 54026140 ran `stage1_multilane_plan`. Exact commands and assets are in `PHASE1_MULTILANE_REPRODUCE.md`.

### 1.3 Results

| Patient | Static samples | S1 in rectangle | L5 in rectangle | L4 in rectangle | Lowest offset sensitivity |
| --- | --- | --- | --- | --- | --- |
| s0878 | 915/915 | 100.0% | 96.3% | 99.3% | 81.6% |
| s0461 | 915/915 | 89.6% | 93.6% | 96.7% | 72.2% |
| s1082 | 870/915 | 95.7% | 92.9% | 93.5% | 75.1% |
| s1361 | 915/915 | 99.7% | 91.9% | 96.1% | 78.6% |
| s0058 | 915/915 | 99.7% | 95.7% | 98.2% | 78.1% |
| s1365 | 915/915 | 97.2% | 97.3% | 98.3% | 76.9% |
| s1391 | 915/915 | 99.0% | 96.4% | 98.1% | 76.6% |
| s1336 | 915/915 | 93.4% | 94.5% | 98.1% | 73.9% |
| s0010 | 915/915 | 90.2% | 92.4% | 95.9% | 69.1% |

**Verdict.** The planned rectangle covers most reference footprints. Static body support overestimates reachable acquisition where the guarded path cannot advance, especially on s1082.

### 1.4 Reading it

- s0010 uses the midpoint of its original mechanical setup. The nominal longitudinal orientation is shared across all cases.
- The offset sensitivity above is an offline geometric audit. An offset acquisition repeat was not performed.

### 1.5 Files

`prepared/boundary_audit.json`, `protocol.json`, and the sealed schedules.

## 2. Acquisition and reconstruction — what geometry was measured?

**Criterion.** Bind pose and image to the synchronized snapshot, retain failed commands, and seal the ultrasound-only cloud before evaluation.

### 2.1 Method

The fixed boustrophedon path alternates increasing and decreasing longitudinal direction at successive lanes. The collector reuses the native motion and contact checks and keeps 130 mm to the calibrated contact distinct from 133 mm to the image origin. Each fused cloud retains one original measured point per occupied 1.5 mm voxel and stores multiplicities.

R0 uses the center-most available lane under the R3 extraction rule. R1 uses the first geometric bone interface on each acquired ray with valid lattice coordinates. R2 keeps the corresponding R1 points if a qualified echo occurs in the same column within 1.5 mm in depth. R3 uses the strongest qualified image peak per column with the frozen relative-echo and contrast thresholds. R3 receives B-mode and public snapshots, and its point cloud contains no anatomical identity.

### 2.2 Setup

Capture job 54026277, actor job 54034372 and evaluator job 54034400. The controlled comparisons use the same captured inputs. Preflights and Home frames are outside the reconstruction denominators. The largest stored nine-sample native lattice alignment error was 0.000070 mm, below the existing 0.005 mm numerical limit. Independent CPU reslicing differed from captured raw labels at up to 4 pixels per frame. Oracle matching uses the labels saved by native acquisition.

### 2.3 Results

| Patient | Planned lanes | Completed lanes | Lanes with frames | Valid raster frames | R1 raw points | R2 raw points | R3 raw points | R3 P95 (mm) | R3 echo coverage |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| s0010 | 15 | 15 | 15 | 915 | 88715 | 76774 | 137250 | 34.17 | 85.5% |
| s1365 | 15 | 8 | 11 | 648 | 83310 | 72588 | 97199 | 34.01 | 76.8% |
| s1082 | 15 | 0 | 7 | 338 | 33236 | 25302 | 50014 | 34.83 | 84.5% |

| Patient | Unacquired primary samples by reason |
| --- | --- |
| s0010 | None |
| s1365 | LANE_CONSECUTIVE_FAILURE_CAP 15, MOTION_NOT_CONVERGED 9, STATIC_TRANSIT_CONTACT_UNSUPPORTED 243 |
| s1082 | MOTION_NOT_CONVERGED 12, OUTSIDE_MECHANICAL_COMMAND_RANGE 45, STATIC_TRANSIT_CONTACT_UNSUPPORTED 520 |

**Verdict.** The collector preserved acquired and failed waypoints. A completed lane requires all 61 valid images. The central baseline used the 0 mm lane for s0010 and s1365 and the nearest observed lane at −6 mm for s1082.

### 2.4 Reading it

- The raw R1 points describe intersections of acquired image rays with segmented bone. R2 adds a correspondence requirement with actual B-mode.
- Motion nonconvergence and skipped unsafe transits are distinct. The latter class marks a failed static path check, so those waypoints were not dispatched.
- The recording and reconstruction are simulator research under INFO-01/02/04/05 and OBS-01/03/05.

### 2.5 Files

`acquisitions` contains raw archives, synchronized snapshots and the full waypoint receipts. `clouds` separates sealed actor PLY and NPZ geometry from the evaluator's outputs.

## 3. Coverage and error — what do extra lanes recover?

**Criterion.** Report correspondence at a 2 mm coverage radius and flag fused point-to-reference distances above 5 mm. The experiment has no clinical threshold.

### 3.1 Method

Surface error measures distance to exposed 1.5 mm faces of the recorded segmentation in the aligned native grid. R0/R3 use the nearest acoustic bone surface. R1/R2 use the corresponding level for S1/L5/L4 and the nearest acoustic bone for other samples. Coverage reports the fraction of a deduplicated reference within 2 mm of reconstructed points. Whole-level CT, first-visible geometry and echo-supported samples each use their own denominator. The matched-budget comparison retains the central-lane frame count and selects evenly spaced frame ranks in the retained raster order.

### 3.2 Setup

`metrics.json` contains all raw and fused counts, 1/2/5 mm correspondence, exact coverage numerators and denominators, phase-specific failures and per-frame receipts. The native-plane proximity audit uses a 0.75 mm lattice comparison band to separate acquired-plane proximity from FOV tests.

### 3.3 Results

| Patient | Arm | S1 whole CT | L5 whole CT | L4 whole CT | >5 mm | Median mm | P90 mm | P95 mm |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| s0010 | R0 | 2.3% | 3.3% | 0.2% | 58.8% | 15.42 | 24.32 | 26.07 |
| s0010 | R1 | 26.1% | 27.4% | 23.4% | 0.0% | 0.17 | 0.38 | 0.42 |
| s0010 | R2 | 24.0% | 25.9% | 22.6% | 0.0% | 0.17 | 0.38 | 0.42 |
| s0010 | R3 | 22.0% | 17.0% | 18.0% | 55.9% | 10.92 | 30.68 | 34.17 |
| s1365 | R0 | 1.9% | 3.5% | 3.9% | 53.1% | 8.25 | 23.24 | 29.79 |
| s1365 | R1 | 14.2% | 19.3% | 21.4% | 0.0% | 0.20 | 0.39 | 0.44 |
| s1365 | R2 | 13.1% | 17.8% | 19.8% | 0.0% | 0.20 | 0.39 | 0.43 |
| s1365 | R3 | 6.1% | 9.8% | 13.1% | 59.7% | 10.31 | 29.73 | 34.01 |
| s1082 | R0 | 0.0% | 0.0% | 0.0% | 71.2% | 15.14 | 36.00 | 38.44 |
| s1082 | R1 | 4.6% | 7.5% | 7.0% | 0.0% | 0.18 | 0.40 | 0.45 |
| s1082 | R2 | 4.1% | 6.6% | 6.6% | 0.0% | 0.17 | 0.38 | 0.42 |
| s1082 | R3 | 4.7% | 6.5% | 7.2% | 66.4% | 13.30 | 31.93 | 34.83 |

| Patient | Lanes | Frames | R3 occupied voxels | R3 echo coverage | Matched frames | Matched echo coverage |
| --- | --- | --- | --- | --- | --- | --- |
| s0010 | 1 | 61 | 1748 | 10.2% | 61 | 10.2% |
| s0010 | 3 | 183 | 4881 | 19.6% | 61 | 16.7% |
| s0010 | 5 | 305 | 7957 | 33.0% | 61 | 25.3% |
| s0010 | 15 | 915 | 21449 | 85.5% | 61 | 40.9% |
| s1365 | 1 | 61 | 1744 | 15.2% | 61 | 15.2% |
| s1365 | 3 | 183 | 5340 | 39.6% | 61 | 30.1% |
| s1365 | 5 | 302 | 7923 | 54.8% | 61 | 35.6% |
| s1365 | 11 | 648 | 15697 | 76.8% | 61 | 40.2% |
| s1082 | 1 | 2 | 111 | 1.6% | 2 | 1.6% |
| s1082 | 3 | 115 | 3837 | 37.3% | 2 | 0.9% |
| s1082 | 5 | 228 | 8178 | 72.4% | 2 | 2.6% |
| s1082 | 7 | 338 | 11483 | 84.5% | 2 | 2.7% |

| Patient | Level | Intersecting rays | Behind other bone | First-visible rays | Echo-supported rays | R3 geometric coverage | R3 echo coverage |
| --- | --- | --- | --- | --- | --- | --- | --- |
| s0010 | S1 | 14604 | 9422 | 5182 | 4138 | 75.6% | 84.4% |
| s0010 | L5 | 13779 | 3379 | 10400 | 8769 | 62.9% | 68.7% |
| s0010 | L4 | 7745 | 1053 | 6692 | 5692 | 72.8% | 76.3% |
| s1365 | S1 | 15675 | 9428 | 6247 | 5166 | 52.4% | 57.2% |
| s1365 | L5 | 17391 | 4606 | 12785 | 10969 | 52.8% | 58.0% |
| s1365 | L4 | 17449 | 5147 | 12302 | 10667 | 67.4% | 71.9% |
| s1082 | S1 | 3063 | 1437 | 1626 | 1129 | 88.9% | 99.0% |
| s1082 | L5 | 5919 | 2053 | 3866 | 2622 | 62.0% | 72.3% |
| s1082 | L4 | 4442 | 332 | 4110 | 3181 | 82.5% | 87.0% |

**Verdict.** Additional lanes increase sampled geometry. The matched-image results quantify spatial diversity at the tested counts. Full-reference coverage remains limited, especially where guards left part of the raster unexecuted.

### 3.4 Reading it

- s0010 increased coverage of acquired Oracle echo-supported samples from 10.2% to 85.5%. The same image count across executed lanes covered 40.9%. Qualified echoes retained 86.5% of first-visible bone rays.
- s1365 increased coverage of acquired Oracle echo-supported samples from 15.2% to 76.8%. The same image count across executed lanes covered 40.2%. Qualified echoes retained 87.1% of first-visible bone rays.
- s1082 increased coverage of acquired Oracle echo-supported samples from 1.6% to 84.5%. The same image count across executed lanes covered 2.7%. Qualified echoes retained 76.1% of first-visible bone rays.
- A level can fall inside the planned rectangle while remaining out of the acquired image FOV or behind another bone. The per-frame receipts and FOV appendix distinguish those mechanisms from insufficient echo and extraction loss.
- Ultrasound-only outliers beyond 5 mm make up 55.9% to 66.4% of fused samples across the evaluated anatomies.
- More lanes recover substantially more accessible geometry on the completed and near-complete rasters. s1082 also gains coverage, but its central baseline has only two valid images, so its matched-budget comparison has limited meaning.
- Hold 3D recognition. Improve cortical evidence extraction and repeat guarded coverage on the difficult anatomy. The Oracle result supports improving cortical evidence extraction on the existing data first. R1 and R2 reveal partial geometry while the generic strongest-echo rule produces many points far from bone. Measure the precision–coverage trade-off and preserve the current split in that comparison.
- Each exported surface consists of observed samples with holes between acquisitions. Full CT views are separate offline overlays.

### 3.5 Files

`review/reconstruction.html`, fixed-scale PNG overviews and trajectory plots, `review/fov_and_sampling_density.json`, the chronological B-mode playback, and `clouds/*/evaluator/metrics.json`.
