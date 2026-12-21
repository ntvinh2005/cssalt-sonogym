# Model A V39 frozen detector investigation

## Scope

The seven checkpoints were reproduced without fitting or threshold selection. Cavalcanti v10 was already inspected in V4 and remains exploratory. The original zero-shot study, evaluation masks, acquisition groups, 0.45 acceptance rule, and checkpoint bytes stay preserved. Geometry-dependent labels below are inspector inputs only. Raw scans, annotation images, candidate volumes, and subject-level results are stored locally under the ignored artifact directory.

## Historical controls and recovered defects

The recovered V4 report was regenerated only after a one-line unpacking repair. The published aggregator bound the legacy first return from the evaluation loader, which lacks the manifest. The live corrected aggregator binds the second return, which is the pin-verified evaluator. The real inference wrapper correctly used the second return throughout. The historical audit verifies both source hashes and reproduces all seven reported means directly from sealed per-scan and per-anatomy results.

| Checkpoint | Independent clean simulation F1@1 mm | Perpendicular robot | Handheld |
| --- | ---: | ---: | ---: |
| Historical A2 | 98.85% | 26.70% | 26.45% |
| V3 CONTROL | 98.83% | 12.29% | 20.98% |
| V4 A, 28 original | 98.64% | 31.79% | 31.66% |
| V4 B, 56 original | 99.06% | 21.82% | 23.97% |
| V4 C, 28 TGC/PSF | 98.88% | 3.83% | 4.12% |
| V4 D, 56 TGC/PSF | 99.07% | 3.04% | 1.70% |
| V4 D full | 99.23% | 8.44% | 5.85% |

V4 A versus historical A2 gained 5.09 percentage points for robot scans (paired 95% interval −2.45 to +11.40) and 5.22 points for handheld (+0.21 to +10.62). These intervals resample subjects 10,000 times. Simulation independent F1 fell 0.22 points (−0.45 to −0.04). Each primary real endpoint contains six participants, with overlapping subjects across groups. The independent clean simulation estimate used eight anatomies.

The training seal multiplied the last epoch’s label counts by 18. The optimization loop used the actual epoch targets. Summing the realized receipt independently gives the following discrepancies in reported counts. All five runs used AdamW with 0.001 through epoch 12 and 0.0005 for epochs 13–18. AMP overflow skips account for every difference between optimizer attempts and successful updates.

| Arm | Frames exposed | Attempts | Successful updates | Sealed minus actual POSITIVE / NONE / IGNORE |
| --- | ---: | ---: | ---: | ---: |
| A | 430,956 | 26,946 | 26,932 | −37,895 / +42,918 / −5,023 |
| B | 430,956 | 26,946 | 26,932 | −56,685 / +135,496 / −78,811 |
| C | 430,956 | 26,946 | 26,932 | −39,606 / +42,918 / −3,312 |
| D | 430,956 | 26,946 | 26,933 | −65,765 / +135,496 / −69,731 |
| D full | 870,210 | 54,396 | 54,370 | +858 / 0 / −858 |

All matched fits preserve the prescribed fitting membership and actual training budget. A and C use 28 fitting anatomies. B, D, and full D use 56. The V4 corpus has 48,345 fitting poses and 20,425 held-out poses, 24 anatomy IDs split into 16 historical and eight additional. Fit selection took place on simulation. The A2 checkpoint and V3 CONTROL remain scientifically distinct. An earlier paired image audit of 672 archived and replayed fitting images found mean normalized absolute pixel change 0.04043 and label turnover of 94,404 gains and 93,816 losses across the full fitting raster, with identical NONE geometry. Historical A2 to V3 CONTROL reduced perpendicular recall from 54.72% to 27.81%. The per-scan median accepted depth averaged 16.25 mm for A2 and 6.83 mm for CONTROL. The corresponding scan-median reference distances increased from 0.86 to 2.42 mm. Replay altered both appearance and supervision, so these data do not isolate the cause of the collapse.

## Renderer interventions and evidence

The historical slicer and the replay converter both replace labels in place in YAML insertion order. Source labels 1–9 ended up at acoustic label 2. Their intended destinations are 1→12, 2→6, 3→6, 4→12, 5→11, and 6–9→12. The isolated simultaneous LUT corrects the mapping without mutating the source. No historical data were regenerated. In four fitting anatomies across 3,318 captured poses, 4,185,690 of 121,078,666 voxels changed (3.46%, or 8.81% of non-background voxels). Across the acquired lattice, 2,266,174 of 99,540,000 pixels changed (2.28%) and 57,428 of 497,700 A-lines crossed at least one affected pixel (11.54%). The most frequent measured axial transition was 12→2 becoming 12→6, with 60,356 occurrences. A further 4,827 transitions 12→2 became 12→12. In 48 same-pose CPU renders, with fixed speckle fields and unchanged geometric references, mean normalized image change was 0.00655. None of 4,186 shared qualified positive depths or any NONE labels changed. This localized experiment confirms an acoustic bug and gives no evidence that correcting it alone would materially improve transfer.

The active CT-enabled convolution path computes an edge cosine and applies no explicit angular multiplier. Forcing its cosine to zero versus one yielded identical results at each incidence angle. A controlled CT interface with 1 mm smoothing still yielded a peak return of 12.062 at 0° versus 2.916 at 60°, with axial-integrated amplitudes 43.068 and 20.205. CT-gradient sampling itself produces angular response. The test does not establish physiological fidelity or justify another cosine multiplier.

The 128-pose sealed V4 pilot changed the cached 11×11 PSF as intended. Peak normalization leaves total kernel weight varying. The original L1 norm was 49.38 and L2-squared 27.77. Varying widths gave L1 16.69–51.63 and L2-squared 8.36–29.63. This confounds width and reflection gain. Median geometric-to-supervised interface distance remained 0.5 mm. Mean normalized echo-thickness proxies were 3.44 mm (baseline), 3.50 (TGC), 3.26 (PSF), and 3.29 (combined). Mean qualified positives per frame were 91.52, 91.20, 93.22 and 93.12. V4 regenerated visible echo supervision for every replay. Gain, echo morphology, and supervision shifted together. The fixed pilot used percentile clipping. A wider PSF amplitude intervention should explicitly separate shape and energy before another fit is considered. The mixed-renderer pilot failed its predefined 65% per-anatomy label-retention threshold.

## IGNORE support discrepancy

The historical synthetic 2D scorer omits IGNORE detections from precision and recall. The reconstruction actor is intentionally reference-free and admits detections using only its confidence and NONE evidence. The original D28 reconstruction threshold was 0.53. Directly joining frozen predictions to their supervisory rays reproduces 338,914 accepted IGNORE columns among 400,511 total (84.62%), out of 2,526,336 accepted raw points. The threshold 0.45 would accept 342,369 IGNORE columns. Evaluator-only removal of historical IGNORE-derived points reduces fused measured representatives from 337,717 to 291,661. It removes 46,056 voxels and changes the selected measured representative in 38,864 shared voxels. The available labels cannot establish whether these returns are correct. The masking experiment is a measurement sensitivity and shall not run in inference.

## Real adapter checks

Input PNGs and annotation bundles use a fixed scanner viewport, rows 150–929 and columns 550–939. MetaImage rows reverse once; no horizontal flip is applied. Both modalities use a 200×150 lattice at 0.5 mm, shallow origin, bilinear interpolation and spatially calibrated black padding. Valid pixel-center coverage is 72.5×38.0 mm robotic and 72.5×36.0 mm handheld. Raw spacings in y/x are 0.09350082/0.09821884 mm and 0.093102/0.094955 mm, respectively. Model output reprojects to physical crop coordinates before fixed-mask evaluation. Synthetic linear-intensity interpolation matches within 1.53e-5 raw grayscale levels. Pixel round trip is exact numerically, and image-frame calibration round trip is within 1.2e-13 mm. The original sampled raw-versus-embedded audit compared 45/45 exact sampled records (three frames per available raw scan, including the engineering pilot) and the full pilot's 354 identical frames.

For 3D, the archived actor uses robot fixed-axis RPY and m→mm in robot base, and handheld xyzw rotations and millimetres in the optical frame. Its calibrated plane transform has determinant −1 and preserves the authored in-plane axes. The raw roster has ten qualified tracking sweeps, four image/pose-count mismatches, and two scans outside the original 3D selection. The 2D scorer does not require tracking. The joined image IDs are ordered, with pose timestamps and ZIP times used for diagnostic agreement, rather than independent exact image timestamps. Real annotations mark cortical traces and cannot establish confirmed negatives, part semantics, laterality, area completeness, or vertebral level.

Padding occupies 62.53% of the robot model raster and 64.47% of the handheld raster. Existing full-lattice normalization yielded median scan-level raw P5 of 0. Robot valid-only P5 was 22.63 and handheld 17.80. P95 with full versus valid support was 135.72 vs 174.71 robotic and 108.81 vs 159.64 handheld. Those differences are reported as a concrete normalization domain risk. The geometry round trip does not compare to an independent calibration or establish that gel-pad and visible ultrasound artifacts are corrected.

## Frozen depth experiment

The seven checkpoints use identical inputs, frame identifiers, modality calibration, fixed crop and reference support. A0 parity requires the same exact operational admission and selected depth as the archived evaluator, per ray. The candidate comparison uses positive annotated frames only, mirroring the frozen point counts. Prediction precision represents agreement with the marked cortical trace over the fixed view and does not assign known background to ambiguous regions.

Operational inference uses argmax depth, the original physical probability neighborhood, confidence ≥0.45 and confidence greater than NONE. A second variant uses a valid-lattice unthresholded top-1 depth. The window-mass comparator uses a box around each depth with radius 1 mm and no confidence threshold. Local window-mass maxima use nonmaximum suppression at strictly more than 2 mm separation, and are scored as top-three or top-five candidate sets. A candidate set's recall is evaluator-only coverage. Candidate-set F1 penalizes all submitted candidates and is separate from the single-output results. Reference probabilities are integrated over the union of ±1 mm windows in an annotated ray cell. The reference depth's first rank is zero if no distinct candidate traces localize it at 1 mm. Detection density refers to unmatched predictions per unit valid area. Median and P95 use 0.25 mm metric histogram bins. Supporting scan and subject-level artifacts remain local. Per-group paired intervals use 10,000 subject resamples.

## Reproduction

From the V39 checkout on HiPerGator, use the archived V4 path and pinned source loader. Environment overrides for frozen source, evaluator, data, and runtime are in the shell driver. The only V39 GPU process performs inference.

```bash
work=experiments/multi_anatomy/stage1_v39/model_a
bash "$work/audit_runtime.sh" historical_audit
bash "$work/audit_runtime.sh" ignore_audit
bash "$work/audit_runtime.sh" renderer_audit
bash "$work/audit_runtime.sh" depth_candidates --mode preflight
```

Slurm inference job 56183326 requested 2 CPUs and 1 L4 for 25 minutes and completed in 3m16s. CPU scorer 56183327 requested 2 CPUs and 12 GB, following `afterok:56183326`. The principal artifact output is `artifacts/stage1-v39/model_a/`. The generated `v4_provenance.json` gives exact checkpoint, split, dataset, evaluator and reporting source hashes. Run local-only visualization using `bash "$work/audit_runtime.sh" visualize_depth` after scoring.

## A4 annotation and adaptation feasibility

The release has 18 labeled scan bundles across nine people, with seven perpendicular robot scans, four other robotic sweeps and seven handheld sweeps. The published annotation count is 6,091. V4 uses 5,520 archived frames from 16 scans and eight previously inspected participants. The ninth annotated participant supplied the engineering pilot, and their additional handheld scan was kept outside that study. No participant in the currently labeled set is an independent confirmation subject for this campaign. The remaining subjects in the release lack the manual reference required by these comparisons. Automatic surface segmentations and session calibration cannot serve as independent anatomical labels.

A future separately authorized adaptation would require a prospectively frozen subject-level split. Individual scans from the same person stay together. Keep robot and handheld separate. R0 would run the frozen V4 A checkpoint. R1 would fit the same architecture from scratch on qualified real observations only. R2 would initialize from V4 A and train on qualified real observations. R3 would use the same initialization and add simulated replay while matching real-frame exposure to R2. A positive depth label requires consistent traced surface evidence. Unannotated columns remain IGNORE unless reviewers explicitly qualify them as negative. The primary readout remains subject-macro physical surface F1, with independent coarse anatomical annotations required for grouping or levels. A genuinely fresh test cohort needs independently marked scans from previously unused participants. No existing real participant was reassigned or used for fitting.

### Measured A1 outcome

Inference completed for all 5,520 annotation-archive frames and all seven models. Admitted depth parity with the historical model output was exact across all 112 model/scan combinations. Score support uses every nonempty reference in the fixed field. The main protocol contributions were 2,037 reference-bearing perpendicular robotic frames and 2,031 handheld frames, each across six scans and six people. Full aggregates are in `a1_aggregate.json`.

| V4 A method | Robot precision / recall / F1 | Handheld precision / recall / F1 |
| --- | ---: | ---: |
| Operational | 21.42 / 63.03 / 31.79% | 20.82 / 67.58 / 31.66% |
| Valid unthresholded top-1 | 19.36 / 66.76 / 29.89% | 19.21 / 70.81 / 30.12% |
| Maximum window mass | 19.36 / 54.53 / 28.43% | 19.01 / 56.05 / 28.28% |
| Top-three set | 10.20 / 73.90 / 17.88% | 9.67 / 74.67 / 17.09% |
| Top-five set | 6.79 / 78.25 / 12.48% | 6.37 / 78.52 / 11.76% |

For V4 A, pooled disjoint misses at 1 mm were 3.83% robotic and 3.45% handheld recovered by valid top-1 before admission, 22.35% and 19.95% appearing only in the top-five alternatives when also missed operationally, and 12.54% and 9.56% without any of these candidates. These use pooled reference points and therefore differ from macro recalls. Operational reference median/P95 distances were 0.83/4.38 mm robotic and 0.63/4.38 mm handheld. The top-five candidate set achieved 0.67/1.58 mm and 0.67/1.46 mm. Its precision fell by over 14 percentage points in both protocols. Accepted unmatched-return density was 1.79 and 1.87 per cm²; mask incompleteness limits interpretation. Valid unthresholded top-1 F1 changes were −1.90 points (paired 95% interval −2.49 to −1.15) robotic and −1.54 (−2.10 to −1.06) handheld. More returns or an alternative local-mass peak alone cannot solve the error.

Applying the optimistic deletion ceiling separately to each person's operational recall and averaging results gives 76.41% and 80.23% for V4 A. This is a very loose bound requiring perfect pruning of unmatched predictions without any recall loss. It does not demonstrate that a single confidence threshold can separate true and unmatched returns. Comparing the operational and unthresholded results locates far less loss at the acceptance step than at competing depth selection. The C and D failures show even greater rank errors, alongside weaker five-peak coverage.

### Measured A2 outcome and gate decision

The fixed A2 trial kept the original admitted-column envelope. It supports measured local posterior, a separate NONE state, and competing depth hypotheses. Dynamic programming rewards continuity with physical depth-change tolerance. A second fixed variant tested echo contrast and posterior shadow morphology. For real scans, the analysis reused all 16 non-pilot archive sweeps and all previously qualified positive frames. The clean simulation smoke used 384 evenly spaced images from four historical-held and four V4 independent-held anatomies. This clean comparison uses the same spacing and fixed threshold, without selecting any new checkpoint.

| Comparison | V4 A F1@1 mm | Continuity F1 | Δ and paired 95% interval | Precision Δ | Recall Δ |
| --- | ---: | ---: | ---: | ---: | ---: |
| Perpendicular robot | 31.79% | 32.55% | +0.76 pp [+0.36, +1.15] | +1.72 pp | −6.94 pp |
| Handheld | 31.66% | 32.04% | +0.37 pp [−0.03, +0.79] | +1.22 pp | −7.41 pp |
| Historical clean simulation sample | 97.63% | 97.39% | −0.25 pp [−0.49, −0.04] | +0.04 pp | −0.53 pp |
| V4 independent clean simulation sample | 98.87% | 98.88% | +0.00 pp [−0.02, +0.02] | +0.14 pp | −0.14 pp |

Adding local echo/shadow morphology weakened the F1 change to +0.39 points robot and −0.20 handheld. The small robotic gain arose with a substantial recall loss, so this is a measured precision–recall tradeoff on the previously inspected data. It falls short of the two +10-point targets. Do not promote the A2 variant, change the production actor, or launch A3 fitting on this evidence. The clean simulation pilot establishes no material drift at the tested scale. It does not establish full-cohort performance.

A separate geometry-only screen queried frozen candidate points against every tenth native raw frame, independent of label presence. It required 5 mm independent probe translation, 5° view-normal change, viable position inside the calibrated source aperture, and point-to-plane distance ≤0.75 mm. At least four out of six handheld sweeps had qualified tracking, and all four exceeded the gate of 20% of sampled hypotheses eligible for a physically separate view. The two alternative robotic sweeps passed separately. In contrast, none of the four qualified perpendicular robot sweeps reached the gate. Only 107 of 5,363 sampled hypotheses (2.00%) had one qualified source view and four (0.07%) had at least two. These are projection-consistency capacity checks and do not assert that an additional visible ultrasound echo actually distinguishes hypotheses. The perpendicular robotic acquisition cannot support the proposed multiview remedy at scale under this criterion.

Detailed participant and scan rows are local under `artifacts/stage1-v39/model_a/a1_subjects.csv`, `a1_scans.csv`, `a2_per_subject_private.csv`, `a2_per_scan_private.csv` and `a2_view_geometry_private.csv`. The public aggregate tables contain no person or scan identifiers. Native per-frame geometry and probabilities stay in the ignored artifact bank.

### Bounded handheld-only independent-view test

All four tracking-qualified handheld sweeps proceeded to an actor-only test with two fallbacks. Calibration inverted an in-plane synthetic point within 1e-6 pixels and rejected a physically 2 mm out-of-plane observation. Every tenth native raw frame could supply positive support. An observable, calibrated in-plane B-mode echo and its local shadow contributed to re-ranking, with proximal shadow-gated occlusion. The method retained the frozen admitted-column envelope and the continuity fallback. Across the four qualified cases 139,980 candidates received at least one geometrically eligible view and 108,225 had positive B-mode support.

| Handheld scope | Operational F1 | Continuity F1 | Independent-view F1 | Δ versus continuity with paired 95% interval |
| --- | ---: | ---: | ---: | ---: |
| All six subjects with two fallbacks | 31.66% | 32.04% | 31.86% | −0.183 pp [−0.295, −0.071] |
| Four tracking-qualified subjects | 29.87% | 29.94% | 29.67% | −0.274 pp [−0.376, −0.203] |

Across all six, independent views increased F1 by 0.191 points versus operational [−0.278, +0.699], and reduced recall from 67.58% to 59.17%. The four qualified cases also lost recall versus both controls. This re-ranking rule failed to realize the measured candidate headroom. Cross-view geometric overlap alone is insufficient evidence to promote it or to launch a fitting stage. The four cases are exploratory and support the decision on this fixed intervention only.

Independent-view job 56185986 completed under two CPUs and used no GPU. The tested within-image job was 56184352. See `slurm_receipts.txt` for job and resource records. The private independent-view endpoint rows are in `artifacts/stage1-v39/model_a/a2_multiview_handheld_by_subject_private.csv`. Local candidate panels and the A2 continuity comparison reside under `artifacts/stage1-v39/model_a/local_real_panels/`. The publication contains no native participant keys, images or model buffers.
