# Phase 1 Model B V21 — Model C integration and landmark utility audit

V21 tested whether the frozen posterior L5–S1 detector can supply absolute identity evidence to the fixed V18 R2 graph. It reused Model A V3 A2, fitting-selected V17 Model B, V20 relative evidence and the complete V19/V20 candidate pool.

## Result

**Keep E0. Existing C1 supplies useful evidence on some held cases. A joint diagnostic recovers 378 fixed lumbar bins without damage on the seven detector-held cases. The safeguarded emission makes no replacements. The evidence supports an interface and propagation bottleneck, with limited detector-held coverage.**

| Step | What was tested | Measured result | Verdict |
|---|---|---|---|
| Reproduction | Frozen R2 maps and C1/C2 held archive | 44 anatomies, 1,167 maps, 2,136 nodes, 5,235 edges. C1 matched AP 0.9252 | Pass |
| Observability | Recorded qualified two-margin slices | 2,185 / 37,405 frames. At least two lanes on 41 / 44 anatomies | Useful but sparse qualified views |
| Ideal landmark | Frozen legacy verifier | +262 fixed lumbar bins on all 44. All gain comes from s1372 in retrospective | Local utility |
| Structured local relevance | Matched candidate comparison | 627 common-support pairs across five anatomies. No eligible exact uniform-shift pair | Held sample gate fails |
| Held joint scoring | Measured C1 plus frozen graph | 3,297 / 4,093 fixed lumbar vs 2,919 / 4,093 baseline | Positive diagnostic |
| Guarded emission | Stable landmark gain and paths to every change | 0 replacements / 7 held | No advancement |

## 1. Detector and baseline reproduction — What information is actually available?

`stage1_landmark_v21` verifies the original point assignments and held checkpoint route. `stage1_landmark_v21_evaluate detector` re-executes V15.2 recognition and localization from sealed inference and annotations.

**Criterion.** Preserve the V20 R2 inventory and exactly reproduce the archived C1/C2 evaluation metrics.

### 1.0 Quantities

| Symbol | Definition | Source |
|---|---|---|
| `L5`, `S1` | Caudal posterior L5 and opposing cranial S1 cortical proxy margin | V15.0 reference regions |
| `O0` | Exact V20 S0 R2 label map | Frozen measured vertices |
| `native` | Correct eligible native numbering vertices | V17/V19 evaluator |
| `full`, `lumbar` | Correct fixed full-identity bins and lumbar-only bins | V17/V19 fixed-domain evaluator |
| `q_i` | V20 trial-level evidence profile for cluster i | V20 actor seal |

### 1.1 Method

- C1 uses one normalized B-mode image. C2 uses five consecutive same-lane B-mode images and predicts for the center frame. The 16/24/32-channel GroupNorm/SiLU encoder uses pooled mean/max detection and a skip decoder with two heatmaps. C1 has 37,059 parameters and C2 has 37,635.
- Both checkpoints have 17 training anatomies and four calibration anatomies. Seven disjoint detector-held anatomies share the original fold-1 graph route. The actor verifies held frame IDs, lanes, origins and bases against A2 poses to 0.000001 mm or equivalent basis units. Training and calibration cases receive availability labels. There is no V21 inference on those cases.
- Replay score threshold 0.35, minimum heatmap mass 10% inside 4 mm of each peak and predicted gap 3–22 mm. Calibrated projection maps L5 and S1 separately from image columns and rows. A spatial mode requires five accepted detections on at least two lanes. Lane medians limit repetitions. Comparable separated modes trigger abstention. Full per-frame scores and heatmaps are not regenerated. Sealed outputs retain peak coordinates, detection score and per-margin concentration. The graph consumes structured coordinates and lane support.
- Recompute candidate point hashes, match the archived O0 array and verify the exact V19/V20 native ceiling. Per-candidate reference counts stay in the evaluator.

### 1.2 Setup

| Item | Value |
|---|---|
| Reference commit | `0f179f486d3750c89dec1e7c07a002aa8fc0bba5` |
| Frozen protocol SHA-256 | `7bc712d6c65a9e7ad8f07cf2f9e62d28b18eef8e3e35c443c2a93bf1a9b7ca25` |
| C1 checkpoint SHA-256 | `228bd9b653b31f5076ce88da96af158c6fa201cd0d971ca94eb501c9e22a1bd8` |
| C2 checkpoint SHA-256 | `af3ee20d1bbab187008512b1da7793d109e1d15e58e3d699194430c4774d862f` |
| Detector checkpoint archive | `artifacts/stage1-model-b-v15-2-20261209/models` |
| Archived detector split | Held s0461, s0703, s0878, s1029, s1391, s1400, s1403. Calibration s0058, s0519, s1123, s1373 |
| Jobs | Bridge 55462174, actor 55462175, pose-verified actor 55462801, detector 55462213 |
| Rerun | [Commands](../../experiments/multi_anatomy/stage1_model_b_v21/REPRODUCE.md) |

### 1.3 Results

| Detector and window scope | Available frames | Pooled AP | Precision | Recall |
|---|---:|---:|---:|---:|
| C1 matched windows | 4,743 / 4,743 | 0.9252 | 228 / 266 (85.71%) | 228 / 280 (81.43%) |
| C1 full held | 5,510 / 5,510 | 0.9212 | 251 / 295 (85.08%) | 251 / 307 (81.76%) |
| C2 matched windows | 4,743 / 4,743 | 0.9003 | 228 / 295 (77.29%) | 228 / 280 (81.43%) |
| C2 full held | 4,743 / 5,510 | 0.8266 | 228 / 295 (77.29%) | 228 / 307 (74.27%) |

| C1 localization on 237 accepted qualified positive frames | Median 3D mm | P90 mm | Worst mm | Absolute axial / lateral / posterior P90 mm |
|---|---:|---:|---:|---:|
| L5 margin | 1.81 | 4.11 | 26.17 | 3.76 / 0.66 / 2.20 |
| S1 margin | 2.61 | 7.86 | 30.01 | 4.63 / 0.84 / 6.37 |
| Midpoint | 1.92 | 4.59 | 26.27 | 3.09 / 0.68 / 3.80 |

**Verdict.** Reproduction passed. C1 and C2 each localize five of seven held cases. C1 full-region center error has median 3.10 mm and maximum 22.12 mm. C2 has median 6.56 mm and maximum 22.35 mm.

### 1.4 Reading it

- On the matched windows, C1 produces six positives among 30 L4–L5 hard negatives, zero among 102 other lumbar-gap negatives and 192 among 525 ambiguous frames. C2 produces six, five and 203, respectively. Ambiguous positives cannot be adjudicated from these labels.
- C1 abstains on s0703 because separated modes compete and on s1029 because no consistent multi-lane cluster passes. s1029 has no qualified detector-positive reference frame.
- Legacy C1/U2 at 5 mm retained 7,095 / 8,372 on the original V15.2 domain. C1/U3 reached 7,979 / 8,372 and gained 884 points on s1391. V21 preserves that historical comparison on its original domain.

### 1.5 Files

`detector_lineage.json`, `detector_reproduction.json`, [localization CSV](PHASE1_MODEL_B_V21_DETECTOR_LOCALIZATION.csv) and the sealed detector actor cards contain the full architecture, split, recognition, margin error and negative-category results.

## 2. Observability — Which landmarks are supported by the recorded scan?

**Criterion.** Account for 37,405 synchronized frames on 44 anatomies with the existing simulator proxy and distinct denominators for view, first hits, Model A-supported echoes and annotation.

### 2.1 Method

- Reuse V15.0 registered posterior region geometry and V15.4 sealed qualified per-slice margin pairs. The V15.4 paired definition requires both margins near the plane within 0.75 mm and inside the image. At least two distinct simulated first-hit ray columns must support each margin within 6 mm. Echo matching uses archived Model A returns within 3 mm of the appropriate first-hit points. A span beyond 4 mm among plausible annotations is ambiguous.
- Record lane repetition and occupied 8 mm pose-position by 12° orientation cells as coarse view diversity. Preserve actual local world margin coordinates and extent. A pose cell is a descriptive support measure.
- Geometric and first-hit visibility are evaluator quantities. Model A echo agreement is an archived measured proxy and does not establish acoustic recognizability. Recognition results in §1 are the detector-specific estimate on the held pilot.

### 2.2 Setup

| Item | Source |
|---|---|
| Registered full posterior proxy | `artifacts/stage1-model-b-v15-0-20261209/observability/<sid>/inventory.json` |
| Qualified actor-matched echo and first-hit arrays | `artifacts/stage1-model-b-v15-4-20261210/annotations/<sid>.npz` |
| Local oracle eligibility | Two or more lanes with a qualified pair |
| Outputs | [Observability CSV](PHASE1_MODEL_B_V21_OBSERVABILITY.csv) |

### 2.3 Results

| Cohort | Frames | Both margins in field | Paired first hit | Both echoes supported | Unambiguous paired annotation |
|---|---:|---:|---:|---:|---:|
| D28 | 23,942 | 1,686 | 1,488 | 1,411 | 1,410 |
| Calibration | 3,604 | 233 | 212 | 212 | 212 |
| Retrospective | 9,859 | 610 | 573 | 563 | 563 |
| All 44 | 37,405 | 2,529 | 2,273 | 2,186 | 2,185 |
| Detector-held subset | 5,510 | 344 | 313 | 309 | 309 |

**Verdict.** V15.4 finds paired echo support in 42 anatomies and enough qualified lanes for the local oracle in 41. The earlier V15.0 nearest-region FOV count is 1,074 frames using its own criterion. Other lumbar gaps have a qualified annotation in 2,222 frames.

### 2.4 Reading it

- s1391 has 24 qualified frames on three lanes. Its full-center error is driven by a 22 mm lateral shift. V15.2 measured that even the true landmarks on accepted slices lie approximately 21 mm to the same side of the full-center proxy.
- s1029 has no strict paired field or echo observations. s1405 has four qualified frames on one lane.
- The observed-lane proxy and detector localization are separate data paths.

### 2.5 Files

The [per-case observability table](PHASE1_MODEL_B_V21_OBSERVABILITY.csv) contains pose cells, lane counts, competing gaps, extents and local versus global offsets. Full frame masks remain in the evaluator archive.

## 3. Landmark utility and information flow — Can a correct landmark choose a better map?

**Criterion.** Compare the original verifier and structured factors on the identical sealed pool, with compatible-candidate ceilings distinguished from emitted decisions.

### 3.1 Method

- O1 chooses the best available whole candidate by native correctness. O1-lumbar reports the separate fixed-lumbar optimum. O2 gives ideal midpoint and region extent to V15.1 U2. O3 uses the registered pair coordinates from qualified observed slices, aggregated by lane. O2-U3 uses the original diagnostic relaxation of the omitted-support cap, preserving all other comparability gates.
- Midpoint compatibility uses frozen family-specific lumbar offsets and reliability weighting. The two-margin and local models translate that prior to the L5 endpoint using the median endpoint displacement from the fitting V15.4 reference regions. L5 is compared with the local relevant family using longitudinal, lateral and posterior displacement. The predicted S1 endpoint enforces paired polarity and spacing and is separately compared against measured Sacrum hypotheses. Its association is inspected independently of the selected map. The absolute rank score has no additional candidate-specific S1 residual.
- O4 tests the global two-margin pair. O4-local tests lateral-proximal observed pairs. The diagnostic selectors require two comparable L5 families, regional cost at most 2.5 and improvement at least 0.5. O5 is an evaluator best-candidate ceiling restricted by family compatibility. It does not select by landmark score.
- E3 changes only the 0.20 absolute block of V20’s counterfactual profile. A bounded L5 cost maps to an evidence value for that level. The C-only block uses the landmark profile. Joint averages the landmark profile and archived Sacrum profile within the same 0.20 budget. The other node, relationship and group terms are frozen. The stored V20 N1 top map provides a Sacrum-only reference.
- E5 requires advantage under ±5 mm cranial perturbation and a witnessed path from every changed assignment to a corresponding L5 cluster. Edge probability must be at least 0.65 and the implied offset must be modal. Removed or unsupported changed nodes trigger abstention. The detector folds and thresholds stay fixed.

### 3.2 Setup

| Item | Value |
|---|---|
| Exact inventory | 1,167 completed candidates. All predictions remain on the original measured vertex indices |
| Prior bridge | Six split-local midpoint offset receipts. V15.4 fitting regions supply endpoint translation |
| Baseline | V20 S0. S6, S2 and V19 F4 are comparators |
| Jobs | 55462212 initial evaluator, 55463073 pose-checked evaluator, 55464357 full sensitivity guard, 55464462 and 55464817 summary exports |

### 3.3 Results

| Oracle or selector on all 44 | Native correct /56,717 | Fixed full /82,788 | Fixed lumbar /28,138 | Lumbar gain / damage vs O0 |
|---|---:|---:|---:|---:|
| O0 | 46,939 | 72,046 | 18,870 | 0 / 0 |
| O1 native optimum | 51,044 | 73,670 | 20,494 | 1,685 / 61 |
| O1 lumbar optimum | 50,772 | 73,713 | 20,537 | 1,728 / 61 |
| O2 ideal midpoint, legacy U2 or U3 | 47,470 | 72,308 | 19,132 | 263 / 1 |
| O3 echo-compatible midpoint, legacy U2 | 47,470 | 72,308 | 19,132 | 263 / 1 |
| O2 midpoint-factor diagnostic | 46,913 | 72,072 | 18,896 | 597 / 571 |
| O3 echo-midpoint-factor diagnostic | 47,319 | 72,185 | 19,009 | 554 / 415 |
| O4 two margins, global | 46,897 | 72,056 | 18,880 | 601 / 591 |
| O4 two margins, local observed region | 46,616 | 71,836 | 18,660 | 571 / 781 |
| Perfect Cluster Oracle | 54,040 | — | — | — |

| O5 compatibility filter | Cases with a compatible candidate | Compatible native ceiling | Unrestricted native ceiling on same cases |
|---|---:|---:|---:|
| Full ideal pair | 43 | 48,947 / 54,725 | 49,116 / 54,725 |
| Qualified observed pairs | 40 | 46,780 / 51,808 | 46,858 / 51,808 |

| Seven detector-held cases only | Native /8,586 | Fixed full /12,514 | Fixed lumbar /4,093 | Lumbar gain / damage |
|---|---:|---:|---:|---:|
| O0 or V20 S6 | 7,265 | 10,995 | 2,919 | 0 / 0 |
| S2 or F4 | 7,518 | 11,178 | 3,102 | 291 / 108 |
| Sacrum-only, V20 N1 top | 6,701 | 10,888 | 2,812 | 1 / 108 |
| Existing C1/U2 or U3 on R2 | 7,265 | 10,995 | 2,919 | 0 / 0 |
| C1 midpoint or global pair | 8,046 | 11,292 | 3,216 | 297 / 0 |
| C1 local two-margin | 8,069 | 11,304 | 3,228 | 309 / 0 |
| C1-only anchor or joint | 8,276 | 11,373 | 3,297 | 378 / 0 |
| E5 safeguarded | 7,265 | 10,995 | 2,919 | 0 / 0 |
| O1 native optimum | 8,285 | 11,373 | 3,297 | 378 / 0 |

**Verdict.** Ideal and observed landmarks have leverage, and the measured landmark helps on this exposed held pilot. The guarded graph does not transmit enough reliable evidence to emit those choices. The two-margin local representation adds 12 held lumbar bins over the midpoint diagnostic, but loses 220 against O0 across all 44 under the observed-region oracle.

### 3.4 Reading it

- O2 and O3 make the same single change on s1372. D28 remains at 11,479 / 17,592 under both legacy arms. O4-local reaches 11,789 / 17,592 on D28 with 313 gained and three damaged, and decreases retrospective by 518 bins.
- Joint held scoring recovers all fixed-lumbar headroom of this subpool and has 100% preservation against the same R2 maps. Its paired lumbar difference is +9.24 pp, 95% interval [+0.23, +29.38]. Three held cases improve. The sample was exposed in earlier research and outcomes are sensitive to case mix. E5 holds all seven R2 maps exactly, with native assignment coverage 8,348 / 8,586, native conditional correctness 7,265 / 8,348 and 1,020 native points of selection regret.
- F0/F4/S2/S6 D28 native counts reproduce 28,652 / 27,398 / 29,821 / 28,674. R2 retains 33,955 / 35,401 under Perfect Cluster Oracle.
- E5 has no new catastrophe against R2 and 94.65% shared lumbar preservation against E0 on the seven held cases. Coverage stays too narrow for complete-pipeline promotion.

### 3.5 Files

[Per anatomy](PHASE1_MODEL_B_V21_PER_ANATOMY.csv), [per cohort](PHASE1_MODEL_B_V21_PER_COHORT.csv), `actor/*.json` and `evaluator/*.json` contain fixed domains, preservation, compatibility, paths, supporting nodes and selection regret. Unavailable O5 cases are identified explicitly in the receipts.

## 4. Discrimination and accuracy requirements — How reliable must a landmark be?

**Criterion.** Use at least six eligible anatomies for a comparative inference claim and test sensitivity of identity selection to the declared position and mode errors.

### 4.1 Method

- On the held detector subset, compare candidate costs on common measured L5 families. Restrict evaluator direction to at least ten correct-vertex difference on the target support. Count abstentions and ties. Compute anatomy-macro and point-pool summaries with 10,000 paired anatomy resamples and seed 61.
- Use native qualified V20 event labels for reassignment. A trial needs a measured path to its node and non-missing C1, S2 and V20 margins. Apply fixed robust C1 threshold 0.5. Compare complete and common support separately.
- Perturb the full ideal paired landmark along each world axis at 0, ±2, ±5, ±10 and ±15 mm. Exercise mislabeled L4–L5, missing margins, single-lane support and competing modes. Verified choices apply the same robust gain and path rule on each shifted input. For competing modes both must justify the same choice.

### 4.2 Setup

| Item | Value |
|---|---|
| Informative C1 cohort | Seven held cases, five with an accepted spatial mode |
| Sensitivity | All 44, original maps, ideal pair and frozen two-margin factor |
| Path threshold | Modal signed relation with at least 0.65 probability |

### 4.3 Results

| Held comparison | Eligible pairs | C1 usable | Contributing cases | C1 anatomy-macro |
|---|---:|---:|---:|---:|
| All on common assigned support | 1,436 | 627 | 5 | 81.93% |
| Identical assigned support | 30 | 14 | 3 | 65.00% |
| Exact uniform shift | 14 | 0 | 0 | Unavailable |
| Different relative grouping | 1,236 | 602 | 5 | 80.08% |
| Different L5 groups | 1,392 | 618 | 5 | 82.50% |
| Changes outside the L5 groups | 1,426 | 617 | 5 | 81.23% |
| Whole candidate | 1,842 | 847 | 5 | 73.25% |

| Perturbation, all 44 | Unguarded lumbar gain / damage | New catastrophes |
|---|---:|---:|
| Correct geometry, 0 mm | 601 / 591 | 1 |
| Cranial −5 mm | 560 / 138 | 0 |
| Cranial +5 mm | 615 / 499 | 0 |
| Cranial −10 mm | 349 / 1,294 | 1 |
| Cranial +10 mm | 421 / 1,155 | 1 |
| Cranial −15 mm | 130 / 4,064 | 6 |
| Cranial +15 mm | 422 / 4,774 | 9 |
| L4–L5 presented as L5–S1 | 44 / 6,883 | 13 |

**Verdict.** The comparative detector sample is inconclusive. The guard abstains under every perturbation and at nominal geometry. Unguarded selection can cause catastrophic failure even at zero displacement. No localization-only tolerance passes the joint engineering requirements.

### 4.4 Reading it

- On the matched 627 common-support comparisons S2 and V20 achieve 45.80% and 44.38% anatomy-macro. C1 has nine ties and 77 wrong preferences above a 0.5 cost margin. Its paired gain interval against S2 is [−0.48, +72.72] pp. An apparent margin above threshold is not calibrated correctness confidence.
- Path-supported reassignment benchmarking covers 32 / 571 qualified events across three anatomies. Fourteen pass the robust C1 event margin and are correct on these matched examples. Positive counts are concentrated in s0878 and s1391. There are too few anatomies for generalization, and no complete candidate passes the guarded emitter.
- Axial errors have the strongest degradation. At ±15 mm, lateral and posterior shifts keep roughly the same damage as the nominal score. Missing either margin and a single lane return exact O0. Competing modes abstain under the joint rule.
- A future simulator acceptance test should first use a 5 mm cranial uncertainty envelope and explicit wrong-gap rejection before testing the graph paths. Ten to fifteen millimeters cranial error is clearly hazardous in this setup. Five millimeters alone is insufficient, and the current held frame errors include a 25.20 mm cranial midpoint outlier. A clinical threshold was not established.

### 4.5 Files

[Matched pairs](PHASE1_MODEL_B_V21_MATCHED_PAIRS.csv), [reassignment](PHASE1_MODEL_B_V21_REASSIGNMENT.csv) and [sensitivity](PHASE1_MODEL_B_V21_SENSITIVITY.csv).

## 5. Case pathways and decision — Where does the useful evidence stop?

**Criterion.** Trace the named cases with independent observability, detector, graph and inventory evidence. Preserve E0 unless the complete criteria pass.

### 5.1 Method

Each row follows measured visibility through the held detector when available, then to the same candidate inventory. O2 and O3 use the original verifier. O4-local is the structured acquisition-compatible diagnostic. A native ceiling is stated separately from perfect cluster capacity.

### 5.2 Setup

All cases retain development exposure. Detector training, calibration and outside-pilot cases receive no V21 C1 estimate. Their evaluator-only ideal and observed landmark comparisons remain defined where support exists.

### 5.3 Results

| Case | Qualified echo frames / lanes | Held C1 center error | O0 / O2 / O3 / O4-local / joint / E5 lumbar | Native pool / cluster ceiling | Principal limitation |
|---|---:|---|---:|---:|---|
| s1379 | 81 / 6 | Training scope | 1 / 1 / 1 / 1 / 1 / 1 | 1,928 / 1,932 | No ideal-compatible map at the fitted threshold despite the high unrestricted ceiling |
| s1391 | 24 / 3 | 22.12 mm, largely lateral | 0 / 0 / 0 / 256 / 325 / 0 | 887 / 888 | Joint finds the best map. Robust gain 0.133 and four changed nodes lack paths |
| s1372 | 37 / 5 | Outside pilot | 41 / 303 / 303 / 263 / 41 / 41 | 614 / 1,028 | Detector coverage. Ideal evidence selects an existing better map |
| s1123 | 40 / 9 | Calibration scope | 0 / 0 / 0 / 4 / 0 / 0 | 86 / 1,170 | Candidate availability. Fixed lumbar ceiling 42 / 687 |
| s1233 | 8 / 3 | Outside pilot | 286 / 286 / 286 / 286 / 286 / 286 | 779 / 1,332 | Candidate ceiling and limited L5 discrimination |
| s1405 | 4 / 1 | Training scope | 302 / 302 / 302 / 302 / 302 / 302 | 898 / 1,321 | Single-lane support and fixed candidate ceiling |
| s0058 | 21 / 2 | Calibration scope | 461 / 461 / 461 / 461 / 461 / 461 | 878 / 882 | Retained control, high baseline and little headroom |
| s0344 | 81 / 7 | Outside pilot | 707 / 707 / 707 / 707 / 707 / 707 | 1,493 / 1,504 | Retained control. Wrong-gap stress demonstrates vulnerability |
| s1029 | 0 / 0 | No consistent mode | 84 / 84 / 84 / 84 / 84 / 84 | 554 / 557 | No qualified paired echo pathway |
| s1361 | 43 / 7 | Training scope | 683 / 683 / 683 / 683 / 683 / 683 | 1,558 / 1,617 | Retained control with no additional native ceiling |
| s1403 | 70 / 5 | 2.92 mm | 692 / 692 / 692 / 692 / 692 / 692 | 1,545 / 1,556 | Competing candidates give the same fixed result |
| s0519 | 65 / 8 | Calibration scope | 345 / 345 / 345 / 345 / 345 / 345 | 1,288 / 1,288 | Little fixed headroom and tied landmark signal for the native best map |

**Verdict.** Outcome D is strongest for s1391 and s0878. Frozen C1 identifies helpful candidates through the structured interface, but absolute evidence cannot verify all changed graph assignments. Outcome E applies to s1123. Outcome F limits conclusions beyond the held sample. The data do not support an acquisition-only or detector-only explanation.

### 5.4 Reading it

- s1391 recognizes 20 / 24 positive frames and yields L5 associations at clusters 3, 16, 24 and 34 for the joint proposal. s0878 recognizes 25 / 33 positive frames and gains 41 bins under joint scoring. s0461 gains 12. Those three gains account for 378.
- A bounded next experiment should test whether local posterior margin-to-group correspondence and reliable graph paths reproduce these three gains on newly held anatomies. It should include explicit L4–L5 hard negatives and preservation controls. Changing the detector alone cannot recover a missing candidate on s1123.
- No Model A, Model B or Model C retraining occurred, and the candidate pool stayed frozen. Model A V3 A2, archived E0 and official R2/G0 are retained. Clinical validation remains `NOT_ESTABLISHED`. Phase 1 is open and Phase 2 was outside scope.

### 5.5 Files

[Case bottleneck flags](PHASE1_MODEL_B_V21_BOTTLENECKS.csv) record held recognition, graph association, change paths and actual gains and damage. Actor time was 6.2 summed CPU seconds. The final oracle and perturbation evaluator used 41.5 summed case CPU seconds. Regression job 55464805 passed 112 tests. Chromium job 55464465 verified the calibrated replay, held margins, independent evaluator fetch, all 44 cases, and all 37,405 frame slots. The offline review is `MODEL_B_V21_MODEL_C_INTEGRATION_REVIEW.zip`, with entry point `viewer/index.html`. The Blue quota stopped the first packaging job. The verified release uses the same project’s Orange storage.
