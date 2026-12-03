# Multi-anatomy target localization failure analysis

This retrospective simulator study compares original M1 with six frozen S1/S2 checkpoints. The development assessment contains 343 archived images from s1082, s1365 and s0058.

## Result

**S2 improved the spatial ranking of target candidates, but its archived gain in accepted localization disappeared at the false-positive rate of M1.**

| Measurement | Original M1 | S1_2 | S2_3 |
|---|---:|---:|---:|
| Detection average precision | 0.4650 | 0.4658 | 0.5062 |
| Accepted positives at archived point | 9/96 | 10/96 | 19/96 |
| False positives at archived point | 6/143 | 10/143 | 13/143 |
| Accepted within 2 mm at archived point | 1/96 | 1/96 | 9/96 |
| Accepted within 2 mm at M1 confidence threshold | 1/96 | 1/96 | 1/96 |
| Accepted within 2 mm at 6/143 false positives | 1/96 | 1/96 | 1/96 |
| Unrestricted top-1 within 2 mm | 18/96 | 14/96 | 32/96 |
| Unrestricted top-10 within 2 mm | 51/96 | 53/96 | 64/96 |
| Unrestricted top-10 within 2 mm of core and qualified echo | 50/96 | 52/96 | 59/96 |

**Next experiment.** Freeze the candidate generator and compare confidence-only selection with one candidate ranker using actor-available scan context and evidence for the L5 level. Evaluate on untouched anatomy at a fixed false-positive budget, with an operating point locked on separate validation data. The retrospective oracle establishes a ranking hypothesis. Its bone labels are evaluation inputs only.

## 1. Integrity and operating-point replay — did the original results reproduce?

`workflows.multi_anatomy.failure_analysis` verifies cached prediction seals and replays the operating points.

**Criterion.** Reproduce archived assessment counts, positive-case coverage and average precision for all seven checkpoints. Preserve the patient split and checkpoint thresholds.

### 1.1 Method

Compare image hashes, acquisition pose and calibration metadata, label archive and reference checksums, and sealed checkpoint and prediction checksums. Compute 3D errors from archived RAS centers and the verified target cores. Independently check the archived centers against projection through the fitted image plane bases. Compute false-positive rates on the same 143 supervised negatives. The threshold sweeps choose the highest acceptance count attainable under the specified false-positive ceiling and serve as retrospective comparisons only.

### 1.2 Setup

| Item | Value |
|---|---|
| Base commit | `263de39118ca624e788ebd427773cad56e199f50` |
| Frozen protocols and receipts | `artifacts/multi-anatomy-development-scaling-224426/models/frozen_protocol.json`, `SOURCE.SHA256SUMS`, `OUTPUTS.SHA256SUMS` |
| Expanded data | `artifacts/multi-anatomy-dataset-expansion-20261203T005932Z` |
| Original M1 | `artifacts/mbb-direct-target-training-064121`, SHA-256 `b7070702569154ec76d2e0cbbed6a65d246c330738fab5fd8413666cde5d41ff` |
| Assessment | 96 positives (31 direct, 65 partial), 143 supervised negatives and 104 diagnostic images |
| Selection of representative S1 | S1_2 had the highest original S1 calibration selection score (0.90547) |
| Final Slurm job | `53961776`, four CPUs, 4 GiB requested, 00:01:50 execution |
| Reproduction | `REPRODUCE.txt`, the `analysis_job` invocation |

### 1.3 Results

| Arm | Archived confidence threshold | AP | TP / 96 | FP / 143 | Accepted within 2 mm / 96 |
|---|---:|---:|---:|---:|---:|
| M1 | 0.6232048869132996 | 0.4650 | 9 | 6 | 1 |
| S1_1 | 0.6075855493545532 | 0.4625 | 12 | 13 | 1 |
| S1_2 | 0.6040928363800049 | 0.4658 | 10 | 10 | 1 |
| S1_3 | 0.6233614087104797 | 0.4694 | 8 | 5 | 1 |
| S2_1 | 0.46039214730262756 | 0.4779 | 15 | 12 | 3 |
| S2_2 | 0.6250797510147095 | 0.4857 | 7 | 4 | 2 |
| S2_3 | 0.4899436831474304 | 0.5062 | 19 | 13 | 9 |

| False positives / 143 under each ceiling | M1 coverage within 2 mm / 96 | S1_2 coverage / 96 | S2_3 coverage / 96 |
|---|---:|---:|---:|
| 0 (0.0%) | 0 | 0 | 1 |
| 6 (4.2%, matched to M1) | 1 | 1 | 1 |
| 7 (4.9%) | 1 | 1 | 2 |
| 14 (9.8%) | 2 | 1 | 9 |
| 28 (19.6%) | 4 | 2 | 13 |

**Verdict: archived results reproduced for all seven checkpoints.** Maximum 3D projection-path difference was 0.0000413 mm and had no effect on the reported counts.

### 1.4 Reading it

- None of the 343 assessment images was used for fitting or calibration of these seven checkpoints. T4 and parent segmentation archive audits found zero exact assessment hashes and zero documented anatomy overlap. Unknown cross-release aliases cannot be ruled out.
- An earlier development pilot used 303/343 frames for fitting or calibration, including all 96 positives. Excluding those exposures leaves 40 s0058 negatives.
- At the archived thresholds, s0058 false positives rose from 1/40 for M1 to 6/40 for S2. S2 localized 4/31 direct and 5/65 partial positives, all on s1365.

### 1.5 Files

`results/threshold_sweep.json`, `results/threshold_curves.png`, `results/exposure_audit.json`, `slurm_accounting.psv`, `REPRODUCE.txt`.

## 2. Heatmap candidates and anatomy — where does the ranking fail?

`workflows.multi_anatomy.failure_analysis` compares candidate ranks, assigns a failure category to each positive frame, and runs two offline anatomy restrictions.

**Criterion.** No absolute threshold. Compare unrestricted and operating-point coverage at the same distance and on the same frames. Preserve the existing 6 mm candidate extent limit in the operating-point comparisons.

### 2.1 Method

Preserve the archived top-1 candidate and full-precision score. Extract secondary local maxima from cached 16-bit heatmaps with deterministic ordering and 2 mm spatial suppression. Use watershed basins and the connected region above 60% of each peak to form up to 40 proposals. Measure the candidate-center distance to the reference core and separately to the qualified echo in the image. Count all positive images in the denominator. Match each candidate to the first bone interface within 1 mm of the image-plane center and mark across-level distance ties within 0.25 mm ambiguous. For the two offline restrictions, remove L4 candidates or retain only candidates associated with the visible L5 interface before ranking.

### 2.2 Setup

| Item | Value |
|---|---|
| Run and invocation | `53961776`, same `analysis_job` in `REPRODUCE.txt` |
| Reference data | Hashed reviewed reference cores, first-bone interfaces and qualified echo labels |
| Test subjects | s1082 (45 positives) and s1365 (51 positives) |
| Candidate geometry | Pose-synchronized image projection at 0.5 mm per pixel |
| Reports | Ranks 1, 3, 5 and 10 for all seven arms. Each arm is evaluated at its archived operating point and without confidence or extent filtering. |

### 2.3 Results

| Condition | M1 | S1_2 | S2_3 |
|---|---:|---:|---:|
| Within 2 mm at ranks 1 / 3 / 5 / 10, of 96 | 18 / 43 / 46 / 51 | 14 / 40 / 46 / 53 | 32 / 46 / 56 / 64 |
| Within 5 mm at ranks 1 / 3 / 5 / 10, of 96 | 20 / 49 / 53 / 64 | 19 / 47 / 56 / 68 | 34 / 49 / 64 / 80 |
| Within 2 mm of core and qualified echo at ranks 1 / 3 / 5 / 10, of 96 | 18 / 42 / 45 / 50 | 14 / 39 / 45 / 52 | 30 / 43 / 52 / 59 |
| Unrestricted top-1 within 2 mm after L4 exclusion, of 96 | 31 | 28 | 36 |
| Unrestricted top-1 within 2 mm restricted to visible L5, of 96 | 33 | 30 | 48 |
| Top-1 assigned to another level on a positive frame, of 96 | 29 | 33 | 16 |
| Correct top-1 rejected only by confidence, of 96 | 16 | 13 | 23 |
| Top-10 candidate within 2 mm present below rank 1, of 96 | 33 | 39 | 32 |
| No candidate within 2 mm in top 10, of 96 | 45 | 43 | 32 |

| Subject | Positive frames | M1 unrestricted top-1 / top-10 | S2 unrestricted top-1 / top-10 | M1 to S2 accepted within 2 mm |
|---|---:|---:|---:|---:|
| s1082 | 45 | 3 / 19 | 3 / 17 | 0 → 0 |
| s1365 | 51 | 15 / 32 | 29 / 47 | 1 → 9 |

**Verdict: candidate ranking is a measured limitation, with a separate coverage gap on s1082.** S2 had 32 positives with a geometrically correct lower-ranked candidate. Both unrestricted and oracle results use offline reference geometry to score correctness.

### 2.4 Reading it

- S2's correct lower-ranked candidates had median rank 4, median confidence 0.136 and a median score margin of −0.120 against the best incorrect candidate. Keeping the archived threshold and extent limit left coverage at 9/96 through rank 10. The visible-L5 restriction at that threshold accepted 7/96 correct positives and 7/143 negatives.
- For s1082, only 13/45 positive images had an S2 top-10 candidate within 2 mm of both core and qualified echo. The median peak score on that echo was 0.047, versus 0.226 for s1365. Three correct S2 top-1 predictions on s1082 failed confidence.
- s1082 had shallower target echoes (median 55.5 versus 72.0 mm), higher relative echo intensity (1.56 versus 0.58), and fewer direct positives (7/45 versus 24/51). Both subjects had a median of four qualified echo pixels. These properties and the appearance differences covary with subject.
- For s1365, 20 correct S2 top-1 candidates failed confidence. At the archived operating points, eight frames gained correct localization, one remained correct, and none regressed. The descriptive pose-group bootstrap interval for the gain was 5.9 to 27.5 percentage points for s1365. It describes dependence on sampled poses within that anatomy.
- The 2 mm and 5 mm distances measure correspondence to sampled, provisional references in simulation.

### 2.5 Files

`results/topk_localization.json`, `results/anatomical_confusion.json`, `results/per_frame_failure_analysis.csv`, `results/subject_failure_analysis.json`, `results/geometry_and_acoustics.json`, `results/pose_group_sensitivity.json`, `results/topk_and_oracle.png`, `results/bmode_and_heatmap_examples.png`, `results/anatomical_confusion.png`, `results/patient_confidence.png`. The full candidate export `results/ranked_candidates.json` remains in the working artifact directory.

## 3. Fitting and supervision — did the model learn the fitting images and penalize wrong L4 scores?

`workflows.multi_anatomy.failure_fit` replays frozen checkpoints and the target loss on the archived fitting, calibration and s0010 retention cohorts. `workflows.multi_anatomy.failure_handoff` verifies records and produces the combined supervision audit.

**Criterion.** No absolute threshold. Compare 2D distance to qualified echo across roles and inspect the actual masks, sampling frequencies, and loss terms. The target loss uses a 24-pixel hard-background term alongside the positive and full-background terms.

### 3.1 Method

CPU inference uses the original normalization and candidate extractor. Replay the original ordered sampling from the saved protocol and weights. Compare historical calibration predictions and retain numerical deltas for the CPU reproductions. The objective audit evaluates the frozen selected checkpoint on the drawn batches and computes gradient at the logit. Per-epoch loss curves come from historical training logs.

### 3.2 Setup

| Item | Value |
|---|---|
| CPU fitting replay and expanded audit | `53961199` and `53961585` |
| Historical protocol | Original M1 fitting split and the sealed S1/S2 frame roles |
| Retention cohort | 39 archived s0010 prospective frames, including 14 positives and 18 supervised negatives |
| Reproduction | `REPRODUCE.txt`, the `fit_job` and `failure_handoff` invocations |

### 3.3 Results

| Measurement | M1 | S1_2 | S2_3 |
|---|---:|---:|---:|
| Fitting images / supported positives | 172 / 94 | 48 / 24 | 348 / 132 |
| Fitting unrestricted top-1 within 2 mm of echo | 93/94 | 12/24 | 123/132 |
| Fitting accepted within 2 mm of echo | 81/94 | 11/24 | 84/132 |
| Development assessment accepted within 2 mm of echo | 1/96 | 1/96 | 9/96 |
| s0010 retention accepted within 2 mm of core | 10/14 | 11/14 | 12/14 |
| s0010 retention false positives | 2/18 | 3/18 | 1/18 |

**Verdict: the fit-to-assessment drop is substantial, and the audit found active L4 background supervision.** S2 accepted 80/94 positive s0010 fitting images within 2 mm of the echo, versus 0/9 for s1336 and 4/29 for s1361. Every one of the 9,716 fitting L4 interface pixels audited in S2 was valid background. Across the replayed selected-epoch draws, all seven valid L4 pixels with scores at least 0.49 entered the hard-background term. In the assessment cache, all nine valid L4 pixels above the S2 archived cutoff entered that term.

### 3.4 Reading it

- Sparse, uneven positive evidence and anatomy-dependent generalization remain plausible explanations. The experiment varied checkpoint and training conditions together and cannot establish a causal contribution from more data alone.
- Mask exclusion and absent hard-background gradients do not explain the observed high-scoring L4 cases. The objective audit cannot establish how changing the loss would affect performance.
- Archive-level calibration metrics and CPU reruns are reported separately. The accepted 3D retention comparison applies the candidate extent limit across all three arms.

### 3.5 Files

`results/training_fit_audit.json`, `results/supervision_mask_audit.json`, `results/fitting_and_training_curves.png`, `results/supervision_and_loss.png`, `results/review_figure_verification.json`.

## Execution record

The four CPU jobs were serialized. Total allocated CPU time was 1,060 core-seconds, measured job CPU time was about 8 min 39 s, and peak reported RSS was about 1.26 GiB. The first analysis attempt (`53961419`) used an overly strict numerical check for two projection paths. The measured 0.0000413 mm difference was accounted for in the successful replay. The study added three focused tests and reran 17 existing tests covering A4, target training and zero-shot behavior. Training weights, actor behavior, deployment thresholds, reserved test data, reference labels and the historical readiness verdict were preserved.
