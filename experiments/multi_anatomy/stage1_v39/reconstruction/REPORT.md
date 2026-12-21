# V39 reconstruction counterfactual and persistent measured evidence

The V3 archive supports a controlled replay of geometry, labels and final correspondence on the same 44 simulator anatomies. This analysis treats the V16.4 P2 map as the historical reconstruction control and keeps its results separate from the V34 end-to-end incumbent.

## Result

**Reconstruction relabeling explains the catastrophic E4 failure on s0058 and most of the pooled V3 E4 loss. A local measurement layer gained three lumbar bins with zero damage against an older control, an effect too small for promotion.**

| Step | What was measured | Criterion | Measured | Verdict |
|---|---|---|---|---|
| 1 | Frozen V3 E0, E1, and E4 replay | Every fixed-index mapping and correctness mask matches its sealed archive | Exact agreement on 44 anatomies | Reproduced |
| 2 | Stage substitutions and persistent overlay | Untouched original coordinates, same scoring domain and tolerance | 19,667 / 28,138, 701 bins above full E4, 12 below E0 | Mechanism identified |
| 3 | Local label map on corroborated observations | Examine accuracy and preservation against the exact E0 control | 19,682 / 28,138, 3 gains, 0 damage | No material improvement |

## 1. Historical reconstruction — did increased coverage improve identity?

`audit.py` verifies sealed inputs and evaluates archived point maps using the V3 fixed correspondence and label logic.

**Criterion.** All replayed mask elements and matched vertex indices must equal the sealed historical outputs. The evaluator keeps case membership, both fixed domains, tolerance and every scoring rule unchanged.

### 1.0 Quantities

| Quantity | Definition | Source |
|---|---|---|
| Joint bin correctness | Nearest measured vertex within 2 mm with correct part, level and side, applying the historical SP and Sacrum rules | V3 `Geometry.fixed_result` |
| Shared preservation | Fraction of baseline-correct bins that remain correct among bins covered by both arms | V3 fixed-domain evaluator |
| Qualified lumbar coverage | Number of fixed lumbar echo bins with a measured correspondence within 2 mm | V3 geometry audit |
| E0 | Archived Model A routing, geometry and V16.4 P2 inference | V3 archive |
| E1 | V3 A2 detector replacement and V16.4 P2 inference on its new geometry | V3 archive |
| E4 | Corroborated additive geometry and V16.4 P2 inference rerun on the resulting geometry | V3 archive |
| 95% CI | Paired percentile interval for pooled point change, with 10,000 anatomy resamples and seed 390001 | V39 `audit.py` |

### 1.1 Method

- Decode fixed prediction fields and repeat nearest-vertex matching with SciPy cKDTree. Compare matched indices and joint masks elementwise against the archive.
- Use the V3 full and lumbar fixed domains. Preserve anatomy membership across D28, calibration and retrospective cohorts.
- Derive paired pooled deltas, anatomy-macro estimates, displacement and error distributions without re-estimating thresholds.

### 1.2 Setup

| What | Value | Receipt |
|---|---|---|
| V39 archive replay | 56183358, 1 CPU, 17 CPU-seconds and zero GPU-hours | Slurm `sacct` |
| V3 actual code receipt | `8fc85c0595cabd9481fcbf83c0a22639e4e15475` | `code_receipt.json` |
| V3 archive actor and evaluation jobs | 55274315, 55290500 and 55274316 | `code_receipt.json` |
| V3 code receipt SHA-256 | `64134a000d64e595c8445be426f46fb5fd16818968e30b4b91168df5805516a3` | `code_receipt.json` |
| V3 detector lock SHA-256 | `bf9968806c95949b488f6d67fbb19e200d37e58ad1e34f4bd850a7caf5db6ec7` | `detector_lock.json` |
| V3 reconstruction lock SHA-256 | `183471e797a86f82feb23d425bca31bab9510ae68f2073e08700a79e95a65921` | `reconstruction_lock.json` |
| Input membership | 28 D28, 4 calibration, 12 retrospective anatomies | 44 sealed receipts and matching masks |
| Scorer | Full 82,788 and lumbar 28,138 fixed bins, tolerance 2 mm | §1.0 |
| Intervals | Seed 390001, 10,000 paired anatomy resamples within each reported pool | §1.0 |

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
/blue/lampotan/share/vinhnguyen1/cssalt-sonogym-runtime/envs/sonogym/bin/python \
  experiments/multi_anatomy/stage1_v39/reconstruction/audit.py \
  /blue/lampotan/share/vinhnguyen1/cssalt-sonogym/artifacts/stage1-model-a-v3-20261211 \
  artifacts/stage1-v39/reconstruction
```

All 44 planned cases have E0, E1 and E4 outputs. No cases were dropped. The E3 transfer arm was outside this diagnostic.

### 1.3 Results

| Scope and arm | Qualified lumbar coverage | Fixed lumbar joint | Difference vs E0 in pp [95% CI] | Shared lumbar preservation |
|---|---:|---:|---:|---:|
| D28 E0 | 17,268 / 17,592 | 12,607 / 17,592 | 0 | 100% |
| D28 E1 | 17,482 / 17,592 | 10,226 / 17,592 | −13.53 [−24.50, −4.44] | 77.62% |
| 44-case E0 | 27,610 / 28,138 | 19,679 / 28,138 | 0 | 100% |
| 44-case E1 | 27,966 / 28,138 | 17,521 / 28,138 | −7.67 [−15.51, −1.26] | 82.92% |
| 44-case E4 | 27,641 / 28,138 | 18,966 / 28,138 | −2.53 [−6.83, +0.43] | 94.67% |

**Verdict: reproduced.** E1 improved qualified lumbar coverage on all 28 D28 anatomies and lowered 18 case-level joint scores. On s1379, coverage rose from 935 / 938 to 937 / 938 while joint correctness fell from 825 / 938 to 0 / 938.

### 1.4 Reading it

- On all 44 cases, E0, E1 and E4 full-domain correctness were 72,382 / 82,788, 70,521 / 82,788, and 71,674 / 82,788 respectively.
- Case-level CSVs preserve source geometries, reference domains, failures and gains as separate observations.
- Historical E0 here is the archived pre-V34 map. The later V34 map uses different anatomical assignment decisions on the same benchmark domain.

### 1.5 Files

| File | Contents |
|---|---|
| `results/per_anatomy.csv` | Fixed matches, correctness, gains, damage and preservation |
| `results/summary.csv` | Cohort and domain aggregates, distributions and paired intervals |

## 2. Counterfactual propagation — can geometry explain the damage?

`audit.py` constructs new fixed-score predictions through field substitutions. Predictions are composed from the archived observed clouds and their existing predictions. Evaluator reference arrays enter only when scoring.

**Criterion.** Preserve the 2 mm evaluator while isolating original-geometry relabeling from newly appended geometry.

### 2.1 Method

- Assert exact persistent position and vertex index equality for every original fused vertex. Check that the original raw-to-fused mapping remains the identical prefix in E4.
- Score E4 labels at E0 positions, substituting all fields and then each field individually. Separately append new E4 geometry with unresolved fields and with its archived E4 fields, preserving all original E0 labels in both cases.
- Quantify changes in a diagnostic 16-neighbor spatial graph including the query point. This does not replay the network's learned feature-space graph.
- Measure membership changes by largest reciprocal cluster overlap. Raw integer group IDs can be relabeled without a geometric change.
- Count every correctness loss, including a fixed query which now matches an unresolved or incorrectly labeled appended vertex.

### 2.2 Setup

All commands, case membership and bootstrap parameters equal §1.2. The table contrasts geometry and label arrays explicitly.

| Arm | Measured geometry | Original labels | Added vertex labels |
|---|---|---|---|
| Original E0 | E0 only | E0 | No added vertices |
| Full E4 | E0 plus E4 additions | E4 | E4 |
| E4 labels on original | E0 only | E4 | No added vertices |
| E4 original single field | E0 only | E4 in one field, E0 otherwise | No added vertices |
| Geometry only | E0 plus E4 additions | E0 | Unresolved |
| Persistent overlay | E0 plus E4 additions | E0 | E4 |

### 2.3 Results

| 44-case lumbar arm | Joint / 28,138 | Gain / damage vs E0 | Change in pp [95% CI] | Shared preservation |
|---|---:|---:|---:|---:|
| Geometry only | 19,515 | 2 / 166 | −0.58 [−0.83, −0.39] | 99.16% |
| E4 labels on original | 18,948 | 316 / 1,047 | −2.60 [−6.89, +0.36] | 94.68% |
| E4 levels only | 19,079 | 194 / 794 | −2.13 [−6.10, +0.14] | 95.97% |
| E4 part only | 19,662 | 4 / 21 | −0.06 [−0.10, −0.03] | 99.89% |
| E4 side only | 19,476 | 82 / 285 | −0.72 [−2.68, +0.41] | 98.55% |
| Persistent overlay | 19,667 | 27 / 39 | −0.04 [−0.27, +0.10] | 99.80% |

**Verdict: original-geometry relabeling is sufficient to reproduce the main observed loss.** Single-field effects interact. Their changes cannot be added to infer the all-field effect.

### 2.4 Reading it

- E4 preserved all 554,673 original measured vertices and all 3,993,078 original raw-to-fused correspondences. The added 7,315 raw returns produced 3,535 new vertices.
- On the exact original geometry, full E4 inference changed 6,263 semantic labels, 29,293 level labels and 12,734 side labels. Added geometry changed 24,845 diagnostic spatial neighborhoods and cluster membership for 16,284 original vertices under the overlap definition.
- All 44 Sacrum anchors were marked valid before and after. Their displacement had a median of 0.25 mm and maximum of 82.21 mm. A valid anchor flag does not protect against geometric displacement or global relabeling.
- On s0058, E4 appended 293 vertices and changed 3,313 original levels. The full E4 map went from 445 / 512 to 0 / 512 fixed lumbar bins. Level-only substitution on exact E0 geometry also went to zero. Semantic-only and side-only substitutions each gave 442 / 512. The anchor itself moved 0.40 mm. Persistent overlay recovered 420 / 512.
- A preserved vertex and label can still lose a reference match when a new measured vertex becomes the nearest within tolerance. The geometry-only intervention exposes this competition, with no claim about whether the added returns are generally correct.

### 2.5 Files

| File | Contents |
|---|---|
| `results/propagation.csv` | Per-anatomy measured changes, label changes, neighborhoods, memberships, anchors and candidate counts |
| `results/per_anatomy.csv` | Field substitutions and persistent reconstruction by anatomy |
| `artifacts/stage1-v39/reconstruction/reconstruction_change.png` | Three orthogonal projections for largest decline, median change and largest increase with distinct measured and evaluator layers |

## 3. Corroborated local label map — does local admission retain correctness?

`local_fusion.py` treats the exact E0 geometry and fields as an immutable layer. It forms an optional labeled overlay from archived corroborated returns.

**Criterion.** An experimental measured addition must retain previous measured observations and preserve comparable end-to-end correctness. Advance only if endpoint gain is material across anatomies under the unchanged 2 mm evaluator.

### 3.1 Method

- Existing E4 acoustic admission requires corroboration from another recorded scan lane within 1.5 mm with at least 5 mm separation in probe origins and the frozen minimum detector confidence of 0.60. Reuse those historically measured additions. No new labels from simulator state enter the actor.
- Require three original neighbors within 1.5 mm to agree on resolved part, existing geometric side and absolute level. The distance is the historical E4 spatial corroboration radius. The three-neighbor consensus is a preselected conservative control and was not fitted to anatomy outcomes.
- Keep all original positions and labels. Add locally supported new points to the label map. Measurements that fail consensus stay outside the scored label map.
- Keep original E0 labels for this isolated experiment. It does not run the network again or claim to correct incumbent ordinal assignment.

### 3.2 Setup

| What | Value | Receipt |
|---|---|---|
| V39 local admission and plot | Slurm 56183674, 1 CPU, 6 CPU-seconds, zero GPU-hours | `sacct` |
| Verified dependency | `afterany:56183549,afterok:56183358` | Slurm submission record, used to serialize existing CPU allotment |
| Historical E4 admission | Confidence at least 0.60, point radius 1.5 mm, probe separation at least 5 mm | Frozen V3 protocol |
| Local admission and scoring | Three agreeing original points within 1.5 mm, fixed match at 2 mm | §3.1 |
| Cases | Same 44 and same immutable E0 archive control as §1.2 | Sealed actor and evaluation masks |

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export MPLCONFIGDIR="$PWD/artifacts/stage1-v39/reconstruction/mpl-cache"
/blue/lampotan/share/vinhnguyen1/cssalt-sonogym-runtime/envs/sonogym/bin/python \
  experiments/multi_anatomy/stage1_v39/reconstruction/local_fusion.py \
  /blue/lampotan/share/vinhnguyen1/cssalt-sonogym/artifacts/stage1-model-a-v3-20261211 \
  artifacts/stage1-v39/reconstruction
/blue/lampotan/share/vinhnguyen1/cssalt-sonogym-runtime/envs/sonogym/bin/python \
  experiments/multi_anatomy/stage1_v39/reconstruction/visualize.py \
  /blue/lampotan/share/vinhnguyen1/cssalt-sonogym/artifacts/stage1-model-a-v3-20261211 \
  artifacts/stage1-v39/reconstruction
```

All 44 cases were evaluated. Of 3,535 corroborated additions, 579 entered the label map and 2,956 were withheld by consensus. No original vertices or labels changed.

### 3.3 Results

| 44-case evaluation | E0 | E0 with local label map | Gain / damage | Change in pp [95% CI] | Shared preservation |
|---|---:|---:|---:|---:|---:|
| Fixed lumbar | 19,679 / 28,138 | 19,682 / 28,138 | 3 / 0 | +0.0107 [0.0000, +0.0231] | 100% |
| Fixed full | 72,382 / 82,788 | 72,383 / 82,788 | 3 / 2 | +0.0012 [−0.0037, +0.0063] | 99.997% |

**Verdict: no material endpoint gain.** The method removes the global relabeling path for this branch but advances accuracy by three lumbar bins on historically inspected anatomies.

### 3.4 Reading it

- The fixed lumbar map contained two additional measured correspondences, 27,612 rather than 27,610, with gain spread across three anatomies.
- The full-domain effect included two wrong correspondences despite freezing every original label.
- Raw source frames, lanes and confidence remain in the archived E4 raw cloud receipts. A replayable representation that stores alternate depth candidates and explicit independent-view observations per fused point was not evaluated here.
- The paired intervals describe uncertainty over this development-exposed pool. They do not establish independent or real-ultrasound generalization.

### 3.5 Files

| File | Contents |
|---|---|
| `results/local_admission.csv` | Admitted and withheld additions by case |
| `results/local_per_anatomy.csv` | Local control and comparison with both fixed domains |
| `results/local_summary.csv` | Pooled scores, preservation, paired intervals and anatomy distributions |

## 4. Archived integration — does laterality combine with stable local evidence?

`integration.py` crosses V34 or geometrically corrected laterality with the presence or absence of the corroborated local E4 overlay. The overlay includes new Model A evidence from the V3 A4 additive archive, so this comparison does not isolate a pure original-detector reconstruction effect.

**Criterion.** Match exact historical V34 endpoint by anatomy, preserve fixed domains and recorded anchors, measure a combined change, and check the 99% shared correctness safeguard per cohort and domain against E0 + S1, original E0 and official R2/G0.

### 4.1 Method

- Match the V34 incumbent archive to the V3 E4 original prefix by exact measured positions and persistent identifiers. Require the stored V34 per-anatomy joint scores and fixed matching indices to reproduce before evaluating the interventions.
- Freeze the original V34 part, level and geometry arrays. For I3 use only the V39 C4 sealed geometric laterality replacement array on that geometry. Verify its recorded V34 hash and unchanged baseline laterality before applying it.
- For the overlay use the same local agreement rule in §3, with the chosen original laterality and otherwise identical incumbent labels.
- Score all four arms against the same masks under the same evaluator. Report paired gains and damage separately. Verify the local contribution both with and without geometric laterality and compare the two effects within each anatomy.
- Recompute historical comparator masks from the sealed V32 inventory. Preserve the original V34 anchor verdict against each comparator. The side and local interventions do not alter recorded anchors.

### 4.2 Setup

| What | Value | Source |
|---|---|---|
| Job | 56184277, 1 CPU, 5 CPU-seconds, no GPU time, exit `0:0` | Slurm `sacct` |
| Dependency | `afterany:56183929` for serialized CPU use | Slurm submission record |
| Inputs | V34 `repair/actors/*/*/Repair.npz` first level map, V39 C4 sealed arrays, V3 A4 additions and fixed references | Per-anatomy SHA-256 fields in `results/integration_admission.csv` |
| Historical comparison | E0-S1, E0-original and Official-original first maps | V32 sealed map inventory |
| Domain | 44 anatomies, 28,138 lumbar and 82,788 full bins, same 2 mm tolerance | §1 |
| Intervals | Seed 390001, 10,000 paired anatomy resamples | §1 |

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
/blue/lampotan/share/vinhnguyen1/cssalt-sonogym-runtime/envs/sonogym/bin/python \
  experiments/multi_anatomy/stage1_v39/reconstruction/integration.py \
  /orange/lampotan/shared/vinhnguyen1 \
  /blue/lampotan/share/vinhnguyen1/cssalt-sonogym/artifacts/stage1-model-a-v3-20261211 \
  artifacts/stage1-v39/coordinator/laterality artifacts/stage1-v39/reconstruction
```

Every arm evaluated the same 44 anatomies. The original measured geometry is identical across the I0 and I3 arms. The two overlay arms each admit 654 of 3,535 archived additions on top of the unchanged original geometry.

### 4.3 Results

| Arm | Lumbar joint / 28,138 | Lumbar gain / damage | Lumbar change in pp [95% CI] | Full joint / 82,788 | Full gain / damage |
|---|---:|---:|---:|---:|---:|
| I0 V34 | 23,272 | 0 / 0 | 0 | 75,975 | 0 / 0 |
| I3 geometric side | 23,316 | 44 / 0 | +0.1564 [+0.0110, +0.3436] | 76,019 | 44 / 0 |
| Local E4 on V34 | 23,276 | 4 / 0 | +0.0142 [+0.0035, +0.0282] | 75,977 | 4 / 2 |
| Local E4 on I3 | 23,320 | 48 / 0 | +0.1706 [+0.0281, +0.3576] | 76,021 | 48 / 2 |

**Verdict: small development-pool gains with no material endpoint change.** The combined result is 82.88% lumbar joint accuracy, 598 bins below the 85% intermediate milestone and 2,005 bins below the 90% milestone. The 99% historical rule passes against E0 + S1 and original E0 in every cohort and domain. The official R2/G0 comparator still fails the shared correctness and anchor requirements already unmet by the V34 incumbent.

### 4.4 Reading it

- Local E4 contributed four lumbar gains and zero lumbar losses regardless of laterality. Per-anatomy net interaction is zero in both fixed domains. The combined model retained 100% of shared lumbar V34 correctness and 99.997% of shared full V34 correctness.
- Against official R2/G0, combined lumbar shared preservation was 96.94% for D28, 98.11% for calibration and 96.39% for retrospective. Those same percentages attend the I0 V34 comparison. Full combined preservation was 98.47%, 98.79% and 98.15% respectively, with one additional damaged full bin in each of D28 and retrospective.
- The combined model left two anatomies below 20%. Weakest-quartile macro increased from 47.47% to 47.80%, and overall anatomy macro from 81.44% to 81.61%.
- The effect is measured on archived simulation only. It does not validate detector replacement, newly acquired views, structural grouping integration, or real-world end-to-end anatomical accuracy.

### 4.5 Files

| File | Contents |
|---|---|
| `results/integration_summary.csv` | Four arms, five primary contrasts including the overlay increment, and paired anatomy statistics |
| `results/integration_per_anatomy.csv` | Joint, match, gains, damage and incumbent preservation by anatomy |
| `results/integration_preservation.csv` | Historical safeguards by comparator, cohort, domain and arm |
| `results/integration_admission.csv` | Admitted measurements, changed laterality and case-level input hashes |
