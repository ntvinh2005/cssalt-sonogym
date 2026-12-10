# V15.2 Model C · direct L5–S1 ultrasound recognition

## 1. Evidence and motivation

V15.1 shows that precise spatial information can recover the existing 884/885 candidate on s1391 from an A1 map with 0/885 correct points. The omitted-support constraint blocks that correction under its original setting. Relaxed-support U3 admits it at the ideal reference center with a 2 or 5 mm longitudinal radius. The s0344 result shows the complementary risk. A biased landmark can favor a catastrophic replacement even with a robust check. V15.0 supplied geometry-derived candidate evidence from 37,405 synchronized frames and 3,022 frames with paired Model A echo support. Those counts come from the V15.0 selection policy. Model C adds stricter image-plane and annotation checks and evaluates a single archived D28 fold.

This pilot asks whether direct recognition of the posterior margins in archived B-mode provides sufficiently accurate 3D evidence to reproduce the s1391 correction while preserving the other maps. The anatomical target remains a simulator-derived approximation of the posterior transition defined by the caudal cortical margin of the L5 lamina and the opposing cranial S1 margin. B0 is the archived J-Long + V14.1 A1 result. R2/G0 remains the official retained method and R2/H0 remains the scientific reference.

## 2. Research hypotheses

| Hypothesis | Observation and proposed mechanism | Controlled test and falsification |
|---|---|---|
| H1 · Image observability | Posterior bone echoes near the geometry-derived margin pairs could distinguish L5–S1 from ordinary lumbar gaps. | C1 sees only a B-mode image. Test supported frames, L4–L5 and other hard negatives on held anatomies. Failure to discriminate or repeated margin confusion weakens the hypothesis. |
| H2 · Contextual recognition | Several contiguous stations may distinguish sacral continuity from isolated echoes. | Compare C2 with C1 on identical center frames, using the same sampled center sequence during optimization. Context is supported only if recognition, localization or spatial aggregation improves consistently on held anatomies. |
| H3 · Spatial utility | The V15.1 ideal landmark selects the near-perfect s1391 candidate. | Project both predicted margins separately, then compare detector centers with the original and extent-matched ideal centers using the same frozen verifier. If the oracle retains its effect but Model C cannot reproduce it, identify the first stage that loses useful evidence. |
| H4 · Uncertainty | Incorrect centers can drive absolute shifts, and several nearby frames can share a bias. | Use the same center and candidate pool at fixed longitudinal radii 0, 2 and 5 mm. Compare retained beneficial corrections and prevented or remaining harmful replacements. No replacement at any radius provides no evidence of safety benefit from increasing uncertainty. |

Advancement requires held discrimination, practically useful spatial accuracy, material s1391 recovery, no newly catastrophic cases, and at most 1% damage to A1-correct labels. A center within 5 mm is a pilot target motivated by the oracle sensitivity. The V15.1 error envelope motivates reporting displacement by axis. Stop after the two prespecified runs.

## 3. Dataset and anatomical supervision

The sealed V13.4-B outer fold 1 provides 21 fitting parents and seven held parents. Four fitting anatomies were reserved for calibration only: s0058, s0519, s1123 and s1373. The other 17 supplied the training stream. The held anatomies were s0461, s0703, s0878, s1029, s1391, s1400 and s1403. We opened the held reference annotations after checkpoint, threshold, inference and detector-only numbering selection were sealed. All anatomies had prior project development exposure.

Each positive uses a V15.0 geometry-derived margin pair within the calibrated image and within 0.75 mm of its plane. Both margins must have at least two distinct-column first-hit rays supported by Model A returns within 3 mm. The first-hit support must be within 6 mm of its reference margin, with the L5 rays on the lamina. Candidate projections with more than 4 mm disagreement stay ambiguous. The projection round trip uses the original 0.5 mm pixel scale and the archived Model A image-to-world transform. Every valid frame's image, pose and raster station were checked against the archive. The Gaussian targets use 1.5 mm spread, equivalent to three original pixels. The spread allows a small neighborhood around the approximately qualified cortical target. It is a training convention.

The first fitting-only preparation pass found that infinite-plane clearance rejected L4–L5 negatives when the transition lay beyond the finite field of view. The corrected qualification uses the finite rectangle and a 3 mm clearance buffer. It retains near-edge and uncertain cases as ambiguous. Hard-negative gap categories additionally require qualified first hits on both opposing margins of the competing region. The fitting audit showed 875 supervised positive center frames from 16 weight-fitting anatomies and 161 from the four calibration anatomies. The four prespecified visual examples showed agreement between the projected labels and paired echoes, with weak contrast in s0513 and visually similar L4–L5 comparators. This was a projection and label audit of the proxy. Expert review remains outstanding.

## 4. Controlled C1 versus C2 experiment

Both arms use the same shallow convolutional encoder and heatmap decoder. C1 receives one image and C2 receives five B-mode image channels. Each context window uses the same lane and sweep direction, consecutive valid frames and stations, and no gap above one second. The center frame defines the target and the projection pose. C2 returns no prediction when a valid window is unavailable. The main recognition comparison uses the same complete-window center frames. Full-archive coverage and recall are reported separately. The model inputs contain only per-image intensity normalization and B-mode pixels. Poses are used after inference. No image augmentation was applied.

Both runs use seed 1520, one checkpoint after 1,000 AdamW updates at learning rate 0.001 and weight decay 0.0001, and 42 center examples per update. Sampling chooses the anatomy, then one of three positive, lumbar-gap negative or other-negative strata uniformly. When a stratum is empty, it uses the other supervised windows of that anatomy. Both arms drew identical center examples. Binary cross-entropy supervises presence, and the two spatial cross-entropies contribute with weight 0.25 on supported frames. Calibration losses are reported every 250 updates without checkpoint selection. A fixed five-threshold grid used only the four calibration anatomies to choose the maximum macro F1. The network saw no evaluator or geometry inputs.

For 3D aggregation, a frame must pass the frozen detection threshold, concentrate at least 10% of each heatmap's mass inside 4 mm of its peak, and predict a pair 3 to 22 mm apart. The two peaks are projected independently. A spatial mode requires at least five frames and two lanes within the declared geometry. Per-lane medians limit over-counting repeated frames. Separated competing modes with comparable lane support lead to abstention. The policy estimates the center of spatially coherent sampled slices. We compare that quantity with the full reference-region center and report the mismatch using supported true local midpoints.

Detector integration passes a fixed extent equal to the median geometry-derived extent of the 17 weight-fitting anatomies. It uses the V15.1 verifier unchanged, including the original support gate in U2 and diagnostic relaxed support in U3. B1 uses the original reference inputs and the extent-matched B1 uses the same fitting-derived extent as B2/C1 and B3/C2. Every replacement comes from the exact archived completed pool. The uncertainty sweep changes only the assumed longitudinal radius. The four fitting calibration cases are insufficient for a calibrated detector coverage claim.

| Arm | Parameters | Center examples | Image exposures | Training time | Peak allocated GPU memory |
|---|---:|---:|---:|---:|---:|
| C1 | 37,059 | 42,000 | 42,000 | 19.29 s | 384 MiB |
| C2 | 37,635 | 42,000 | 210,000 | 18.67 s | 390 MiB |

Training used one NVIDIA L4 with PyTorch 2.5.1+cu121. The measured times cover the training loop for each arm. The Slurm job also includes setup, data loading, validation and inference. The calibration threshold was 0.35 for both arms. The calibration-anatomy macro F1 at that threshold was 0.503 for C1 and 0.447 for C2. The checkpoint hashes are in the reproducibility section.

## 5. Recognition results

| Scope | Arm | Inferred / archived frames | Pooled AP | Anatomy-macro AP | Precision at 0.35 | Recall at 0.35 |
|---|---|---:|---:|---:|---:|---:|
| Matched center windows | C1 | 4,743/4,743 | 0.925 | 0.938 | 228/266 (85.7%) | 228/280 (81.4%) |
| Matched center windows | C2 | 4,743/4,743 | 0.900 | 0.896 | 228/295 (77.3%) | 228/280 (81.4%) |
| Full archive | C1 | 5,510/5,510 | 0.921 | 0.937 | 251/295 (85.1%) | 251/307 (81.8%) |
| Full archive | C2 | 4,743/5,510 | 0.827 | 0.807 | 228/295 (77.3%) | 228/307 (74.3%) |

Average precision (AP) is the step-wise area under the precision–recall curve. In the full-archive C2 analysis, unavailable windows are counted as no detections and ranked below all available scores for AP. Ambiguous frames are excluded from binary precision, recall and AP. The anatomy-macro AP averages the six cases with any qualified positive, and the companion table gives all seven cases.

Both arms called 6/30 matched L4–L5 negatives positive. C2 also called 5/102 other matched lumbar-gap negatives positive. C1 called 0/102. The arms detected 192/525 and 203/525 ambiguous matched frames, respectively. The corresponding archive-wide ambiguous detection counts were 221/592 and 203/592. These cannot be adjudicated as true or false detections from the available labels. C1 and C2 recognized the same number of matched positives, and C2 added 29 false detections across negative categories. C2 also passed fewer supported frames through both margin checks. The five-frame input did not improve the controlled endpoint.

## 6. Spatial localization results

The image and 3D errors below are conditional on qualified positive frames passing the frozen detection and two-margin checks. C1 passed 237/307 supported frames and C2 passed 204/307, leaving 70 and 103 without usable detections, respectively. Accepted negative frames and ambiguous frames before anatomy-level aggregation remained present for both arms. The per-anatomy and per-axis figures are in the review package.

| Arm | Landmark | Image median, px (mm) | 3D median / 90th percentile / max, mm | Signed mean cranial / lateral / posterior, mm |
|---|---|---:|---:|---:|
| C1 | L5 margin | 3.61 (1.81) | 1.81 / 4.11 / 26.17 | −0.54 / +0.05 / +0.40 |
| C1 | S1 margin | 5.23 (2.61) | 2.61 / 7.86 / 30.01 | −0.34 / +0.06 / +0.66 |
| C1 | Midpoint | 3.77 (1.89) | 1.92 / 4.59 / 26.27 | −0.44 / +0.06 / +0.53 |
| C2 | L5 margin | 3.74 (1.87) | 1.93 / 5.27 / 22.30 | −0.73 / +0.06 / +0.37 |
| C2 | S1 margin | 5.78 (2.89) | 2.91 / 8.41 / 50.09 | −0.54 / +0.01 / +0.75 |
| C2 | Midpoint | 4.32 (2.16) | 2.20 / 5.09 / 35.37 | −0.63 / +0.03 / +0.56 |

Each arm returned a 3D center on five of seven anatomies. The median center error was 3.10 mm for C1 and 6.56 mm for C2. The maxima were 22.12 and 22.35 mm, both on s1391. The true proxy's cranial–caudal coordinate lay within 2 mm of the predicted center for 4/5 accepted anatomies in each arm. The 5 mm radius covered 5/5 in both arms. This is empirical longitudinal containment of a proxy coordinate. It does not establish a calibrated radius or 3D coverage. Only 3/4 calibration anatomies supplied a center for C1 and 2/4 for C2. We therefore report only prespecified hypothetical radii. Both arms abstained on s0703 because of competing spatial modes and on s1029 because no consistent multi-lane cluster passed. The latter case also had no qualified positive frame.

## 7. Numbering recovery

All radii within each row give identical results. Both ideal oracles use reference centers. B2 and B3 use only detector-derived centers and the fixed fitting-side extent.

| Evidence and verification | Correct points | Assigned-only accuracy | Coverage | Correct L5 starts | Systematic shifts | Strict structures | Accepted replacements |
|---|---:|---:|---:|---:|---:|---:|---:|
| B0 archived A1 | 7,095/8,372 (84.75%) | 7,095/8,000 (88.69%) | 95.56% | 6/7 | 1 | 105/121 | 0 |
| B1 ideal, original or matched extent, U2 at 0/2/5 mm | 7,095/8,372 (84.75%) | 88.69% | 95.56% | 6/7 | 1 | 105/121 | 0 |
| B2 C1 and B3 C2, each with U2 at 0/2/5 mm | 7,095/8,372 (84.75%) | 88.69% | 95.56% | 6/7 | 1 | 105/121 | 0 |
| B1 ideal, original or matched extent, U3 at 0/2/5 mm | 7,979/8,372 (95.31%) | 7,979/8,000 (99.74%) | 95.56% | 7/7 | 0 | 116/121 | 1 |
| B2 C1 and B3 C2, each with U3 at 0/2/5 mm | 7,979/8,372 (95.31%) | 99.74% | 95.56% | 7/7 | 0 | 116/121 | 1 |

Each detector/U3 setting retained all 7,095 correct A1 labels, damaged zero and gained 884, all on s1391. Six cases retained the exact baseline map and there were zero newly catastrophic cases. Each detector/U2 setting retained all seven baseline maps. The completed-candidate ceiling was 8,255/8,372 and the perfect ceiling was 8,290/8,372. The paired anatomy bootstrap for detector/U3 gives a +10.56 percentage-point micro gain with a 95% interval of [0.00, 37.61] points. The interval reflects a seven-anatomy cohort and a single changed case.

Against R2/G0, both A1 and detector/U3 preserve 6,476 of its 6,621 correct labels and damage 145 (2.19%). The gain is 619 for A1 and 1,503 for detector/U3. Thus the 1% R2/G0 preservation guard remains unmet. U3 remains a diagnostic comparison. See the [per-anatomy results](PHASE1_MODEL_B_V15_2_PER_ANATOMY.md) and the full `numbering.csv` for all arms and exact counts.

## 8. Failure mechanisms and s1391 recovery

**Recognition.** C1 detected 20/24 qualified positive frames and C2 detected 16/24, with four positive frames unavailable to C2. On s1391 C1 called 1/10 L4–L5 frames and 0/23 other lumbar-gap frames positive. C2 called 3/7 inferred L4–L5 frames and 5/19 inferred other-gap frames positive. The detector thus recovered discriminating evidence with residual confusion.

**Localization and aggregation.** The median 3D errors for L5 and S1 on the qualified s1391 frames that passed the margin checks were 2.82 and 3.18 mm for C1, and 3.68 and 4.76 mm for C2. The C1 center was displaced by −1.37 mm cranially, −22.04 mm laterally and −1.20 mm posteriorly. The corresponding C2 errors were −1.99, −22.26 and −0.55 mm. Lane-balanced oracle midpoints of the accepted slices already fall 21.00 mm and 20.25 mm to the same lateral side of the full-region proxy center. This accounts for most of the lateral discrepancy and identifies a difference in the geometry observed by the scan. The retained mode contained 52 of 57 qualifying C1 observations and 36 of 43 C2 observations. These mode counts include observations with unknown or incorrect proxy labels. The projection round-trip verified the transform and exported measured points keep their original indices. The close cranial–caudal estimate provided sufficient evidence for verification despite the lateral displacement.

**Verification.** Rank 15 was favored by both predicted centers. Its gains and costs already pass the frozen spatial checks at all radii. The candidate omitted 25.09% of measured reliability, so U2 rejected the candidate at every radius. With only that check relaxed, U3 selected it at all radii, matching the original and extent-matched ideal oracle. The 884/885 recovery therefore depends on the existing diagnostic support relaxation. Increasing assumed uncertainty did not explain the recovery.

| Longitudinal radius | C1 rank-15 gain / cost | C2 rank-15 gain / cost |
|---:|---:|---:|
| 0 mm | 1.694 / 0.949 | 1.555 / 0.992 |
| 2 mm | 1.299 / 1.103 | 1.160 / 1.146 |
| 5 mm | 0.707 / 1.335 | 0.567 / 1.378 |

## 9. Limitations

The reference describes a simulator-derived geometry proxy with measured echoes as supervision support. Expert confirmation of visible margins and clinical validation remain outstanding. Seven held anatomies from one D28 fold provide a detector-level holdout, with prior project exposure. Frame-level estimates summarize repeated observations and the same anatomy can contribute many nearby frames. The archived measurements sample partial slices. Their aggregated center can be displaced from the full-region proxy even when local detections are spatially plausible. Both arms have false positive detections and severe localization tails. Few calibration anatomies and zero differential decisions across radii preclude conclusions about uncertainty calibration or harm reduction.

## 10. Decision

| Hypothesis | Supporting evidence | Contradicting evidence | Verdict |
|---|---|---|---|
| H1 · Image observability | C1 AP 0.925 on matched centers, with 81.4% recall. | Persistent L4–L5 confusion and provisional reference anatomy. | Supported for this simulator proxy. |
| H2 · Contextual recognition | Recall matched C1 on complete windows and both arms recovered the same case. | Lower precision and AP, worse conditional margin tails, and 767 archive frames without C2 predictions. | Added context did not help this pilot. |
| H3 · Spatial utility | Detector/U3 selected rank 15, improved s1391 from 0 to 884 correct labels, and preserved all A1-correct points. | U2 still blocked selection. Both full-region center errors exceeded 22 mm on s1391, driven mainly by lateral sampling. | Conditional feasibility for diagnostic U3. |
| H4 · Uncertainty | Recovery persisted at all prespecified longitudinal radii. | Increasing the radius did not change any acceptance, and spatial uncertainty was not calibrated. | Benefit from increasing uncertainty remains unestablished. |

The pilot is complete. V14.1 A1 remains the research configuration. Model C and U3 remain experimental. Phase 1 is open and Phase 2 remains outside scope. Clinical validation is `NOT_ESTABLISHED`.

### Reproduction and artifacts

The source base is `8f39a94408698266e0194d6fac5787aad3f6ee9a`. The protocol, anatomy split, training logs, calibration policy, sealed inference, detector-only candidate decisions, evaluator results and archive manifest accompany the review. Slurm jobs `54796763` and `54797238` prepared the fitting data and corrected the finite field-of-view check before training. Job `54797669` trained C1 and C2 and froze inference in 1 min 50 s. Job `54798043` froze numbering choices and scored the held labels in 48 s. All four jobs completed with exit code 0. The Stage 1 regression suite passed 384 tests.

| Checkpoint | SHA-256 |
|---|---|
| `models/C1/checkpoint.pt` | `228bd9b653b31f5076ce88da96af158c6fa201cd0d971ca94eb501c9e22a1bd8` |
| `models/C2/checkpoint.pt` | `af3ee20d1bbab187008512b1da7793d109e1d15e58e3d699194430c4774d862f` |

Run the following from the repository, with the archived inputs available on HiPerGator. Use a fresh output directory for a reproduction run. Complete each job before running the next stage.

```bash
root=/blue/lampotan/share/vinhnguyen1/cssalt-sonogym/artifacts
runtime=/blue/lampotan/share/vinhnguyen1/cssalt-sonogym-runtime
out="$root/stage1-model-b-v15-2-reproduction"
study=experiments/multi_anatomy/stage1_model_c_v15_2
cpu=hpg/jobs/multi_anatomy_stage1_cpu.sbatch
sbatch "$study/data.sbatch" "$runtime" "$root" "$out" fit
bash "$cpu" "$runtime" "$study/audit.py" "$out"
# Inspect the four fitting panels and record the actual review outcome.
bash "$cpu" "$runtime" "$study/audit.py" "$out" --accept-reviewed "<fitting-panel review notes>"
sbatch "$study/train.sbatch" "$runtime" "$root" "$out"
sbatch "$study/evaluate.sbatch" "$runtime" "$root" "$out"
bash "$cpu" "$runtime" "$study/review.py" "$out"
bash "$cpu" "$runtime" "$study/package.py" "$out"
```

Open `START_HERE.md` in the review archive for the fitting audit, separate prediction and evaluator views, the s1391 sweep and 3D uncertainty plot, and the exact-index measured before-and-after maps. The named archive remains on HiPerGator next to `MODEL_B_V15_2_REVIEW.zip.sha256`.
