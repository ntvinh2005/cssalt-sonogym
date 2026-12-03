# Multi-anatomy ultrasound dataset expansion

The campaign adds native-depth ultrasound to the frozen right L5 provisional target dataset. Its scope is simulator acquisition and evidence labeling.

## Result

**533 new unique standard-depth frames include 39 supported positives. The inherited acquisition gate passes on s1361 and remains unmet on the other three newly acquired development anatomies.**

| Setting | Attempted | Verified frames | Supported positive | Direct | Achieved positive pose groups | Plane neighborhoods | Pilot verdict |
|---|---:|---:|---:|---:|---:|---:|---|
| s0878 | 151 | 148 | 1 | 1 | 1 | 1 | Insufficient evidence |
| s1361 | 151 | 148 | 29 | 17 | 29 | 4 | Pass |
| s1391 | 86 | 55 | 0 | 0 | 0 | 0 | Workspace constraints and no supported echo |
| s1336 | 182 | 182 | 9 | 5 | 9 | 5 | Insufficient supported count and positive pose groups |

## 1. Acquisition — can the reviewed development anatomies contribute verified target observations?

`hpg/jobs/reproduce_multi_anatomy_expansion.sh` submits surveys, capture, labeling and review.

**Criterion.** Minimum 15 supported frames, 10 achieved positive pose groups, three positive plane neighborhoods, and five direct positives from at least three groups. Preserve the inherited capture tolerances of 1 mm and 1 degree, the existing target-evidence masks and the 200×150 image geometry at 0.5 mm per pixel.

### 1.1 Method

- Use the four sealed independent annotation consensus cores and full uncertainty envelopes authorized in the preceding development review. Verify geometry against each patient-specific native CT and processed right L5 surface.
- Rank first-interface-supported CT poses and difficult controls before executing the motion sequence. Use actual six-degree-of-freedom pose and the synchronized B-mode arrays for all labeling and view-group calculations.
- Schedule up to 144 primary commands per subject. Run one bounded continuation after supported target evidence. For the s1391 guard-stop recovery, use only undispatched commands from its original schedule, with the established tighter workspace margin and short episodes. Keep the original guards and position and orientation tolerances.
- Preserve hard controls and competing L4 interface masks. A frame with qualified target evidence remains positive even if it also contains prominent L4 echoes.

### 1.2 Setup

| Item | Value |
|---|---|
| Acquisition base | `d239b9838ad6f85b11a55515001f66954b818949` |
| Configuration | `experiments/multi_anatomy/dataset_expansion_v1.json` |
| Provisional reference approval | `artifacts/multi-anatomy-m1-fit-232005/annotation_decision.json` |
| Results and exact job arguments | `artifacts/multi-anatomy-dataset-expansion-20261203T005932Z` |
| Geometry, primary, labeling, continuation, final jobs | `53931154`, `53931175`, `53932647`, `53938963`, `53938997` |
| Maximum simultaneous resources | Four CPU cores and one NVIDIA L4 |

```bash
root=/blue/lampotan/share/vinhnguyen1/cssalt-sonogym
run="$root/artifacts/multi-anatomy-dataset-expansion-20261203T005932Z"
cat "$run/REPRODUCE.txt"
```

### 1.3 Results

**Verdict.** This acquisition expands the positive cohort from three to six development subjects. The inherited acquisition gate passes on one newly acquired anatomy.

The 635 scheduled primary and continuation commands yielded 570 attempts and 533 valid images. Thirty-three attempts timed out and four stopped on workspace guards. The 65 remaining commands were undispatched in the original runs. These are schedule slots, including some later recovered in separately sealed episodes.

### 1.4 Reading it

- The s1391 acquisition produced 55 valid images, 5 categorized as occluded and no qualified target echoes. The guard stops limit the reachable-view evidence from this campaign.
- s0461 remains held at maximum directed P95 3.030118978796215 mm against 3.00 mm. The independent readers traced different extents of the same cortical transition. The review bundle contains the original annotations and the common patch for review.
- The s0629 pair passes the numerical agreement gate with maximum directed P95 2.4226 mm and awaits qualified anatomical review. The s1371 pair fails centroid separation, directed P95 and overlap. No validation acquisition was performed.
- The 24 archived s0058 140 mm images remain separate. Their labels include 17 occluded, 2 uncertain and 5 out-of-plane frames.

### 1.5 Files

The result receipt `experiments/multi_anatomy/dataset_expansion_outcome.json` pins the registry, dataset audit and scaling manifest. `RESULTS.md` in the campaign directory has per-patient totals, geometry and echo funnels, review figures and acquisition accounting.

## 2. Dataset scaling — what is available for a future controlled comparison?

`workflows.multi_anatomy.expansion_registry` verifies the source archives, images, projection, historical roles and patient assignments.

**Criterion.** Keep the official patient split and both historical prospective cohorts sealed. Fit candidates exclude prior held-out roles, validation patients and the alternative-depth diagnostic.

### 2.1 Method

- Preserve all historical roles, including records used as both fitting and held-out examples in different pilot arms. Exclude the 100 supervised mixed-role records from default scaling.
- Match S1 frame counts and class counts. Use all eligible cases per size in S2 with patient-balanced sampling proposed for future fitting.

### 2.2 Setup

The frozen patient split SHA-256 is `a6086c4b148066846b3426547ed96ea1e15be615a24be09072fd453b66a6f59f`. Run the `final` command in the reproduction receipt.

### 2.3 Results

**Verdict.** Verified development scaling candidates are available for one, two and three anatomies. Four-anatomy scaling and independent validation remain unavailable.

The 1,479-frame standard pool contains 274 positives, 886 supervised negatives and 319 frames excluded from target loss. It contains 547 documented hard negatives. The registry separately verifies 135 archived prospective evaluation images and 24 alternative-depth diagnostics. No exact image hash duplicates were retained.

Each S1 arm has 48 supervised frames. The S2 arms have 136, 215 and 348 frames. Validation and reserved test patients contributed zero training images. No model training was performed.

### 2.4 Reading it

- Fit manifests are preparation records. They establish no detector performance or clinical validation.
- Independent validation needs adjudicated references and a locked, verified ultrasound cohort.

### 2.5 Files

The campaign directory contains per-frame JSON and CSV registries, hard-negative and competing-interface inventories, the per-patient diversity audit, and the S1/S2 manifests.
