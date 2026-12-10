# V15.4 · Multi-level anatomical transition recognition

This study tests whether local posterior transition evidence can improve candidate generation and selection on the original measured clusters. It uses the 44 previously exposed anatomies and the archived B-mode frames.

## Result

**The archive contains usable examples of ordinary lumbar transitions across the fitting anatomies. Adding these transitions did not meet the candidate or selection criteria for training an expanded Model C.**

| Hypothesis | Finding | Verdict |
|---|---|---|
| H1 · Observability | 2,222 frames have a qualified ordinary transition, across 44 anatomies. Of 1,047 frames with multiple supported transitions, 774 contain both types. | Supported for the simulator-derived proxies |
| H2 · Relative association | Acquisition-compatible evidence gave s1405 a four-point completed-ceiling gain over L5–S1 alone. S2 and the separate grouping verifier kept its emitted map. | Isolated availability gain |
| H3 · Complementarity | D28 M2 versus M1 is −93 points with ideal geometry and +4 with acquisition-compatible observations. Each difference comes from s1405. | Advancement criterion failed |
| H4 · Learnability | Both fitting folds had adequate proxy supervision. The downstream gate failed. | Expanded detector not trained |

## 1. Research questions and rationale

V15.2 recovered s1391 with L5–S1 evidence and the experimental U3 verifier. V15.3 showed that a local caudal reference can preserve a different grouping on s1405, but S2 and the absolute-shift verifiers did not select it. Wider no-landmark search recovered the majority of the generation gains on s1123 and s1233. V14.5 also found that s1372 has both a selection gap and a generation gap. These results motivate testing observations spread along the spine.

**Criterion.** Supplementary lumbar evidence must beat both matched controls by at least 171 completed-ceiling points on D28, with improvement over both controls on at least two anatomies. Acquisition-compatible evidence must substantiate the ideal gain. A defensible grouping or S2 emission must beat matched controls without exceeding 1% A1 damage, increasing inherited R2/G0 damage, or introducing a catastrophic failure. These gates were applied to D28 before historical scoring.

### 1.1 Method and rationale

| Intervention | Mechanism tested | Falsification |
|---|---|---|
| Annotate both margins in the original calibrated image | Opposing posterior cortical evidence can identify a local transition. | Only geometric proximity or single-margin echoes remain after verification. |
| Group repeated observations by geometry alone | Nearby lane observations can support one anatomical transition without giving the actor its level. | Geometry-only groups cannot disambiguate useful associations. |
| Add a bounded, family-conditioned score during beam pruning | A transition can distinguish two competing associations between neighboring groups. | M2 fails to improve over M0 and M1 under identical search capacities. |
| Test a separate grouping verifier | The same evidence may select a candidate on comparable measured support. | S2 and the verifier cannot emit the better grouping under preservation checks. |

### 1.2 Setup

The experiment starts at `e759545f6572bc0ee9951a597d87dd6d3f923162`. It preserves Model A, J-Long, G0 cluster memberships, measured XYZ, vertex indices, track paths, original S2 coefficients and cautious propagation. The V15.3 G2 configuration supplies the matched beam and candidate caps. Original D28, calibration and retrospective partitions determine fitting and evaluation. The exact commands are in §9.

### 1.3 Results

**Verdict.** All 44 original A1 inventories and the two V15.3 controls reproduce. Candidate availability and actual emission are reported separately.

### 1.4 Reading it

- G0 denotes the original A1 candidate inventory in the comparison. The original G0 cluster memberships remain frozen for every arm.
- The seven-anatomy V15.2 held subset is reported separately to preserve the detector comparison scope. Its B1 and B2 results in this study use oracle observations.

### 1.5 Files

| File | Contents |
|---|---|
| `protocol.json` | Thresholds, fixed budgets, prespecified diagnostic folds and perturbations |
| `reproduction.json` | V15.3 baseline comparison and sealed V15.2 detector regression reference |

## 2. Anatomical definition

### 2.1 Method

The V15.0 construction starts from native posterior envelopes and local parasagittal slices. The upper endpoint lies on the caudal posterior cortical margin of the supported upper lamina, verified by the subtype annotation at the envelope or one voxel inward. The lower endpoint lies on an opposing cranial posterior cortex with ownership of the lower bone. The lower endpoint has no verified laminar subtype. The interlaminar reference joins the two margins across local non-bone support and rejects intervening ownership from a third bone. The construction requires support across at least three contiguous parasagittal slices. The five proxy transitions span L5–S1 through L1–L2.

The local pairs retain both endpoint coordinates and their lateral and depth variation. The compatibility model uses the relationship of each measured TP, SAP or SP cluster to nearby local endpoints. It assigns no cluster to a longitudinal slab and assumes no planar or global separating surface.

### 2.2 Setup

The audited inputs are the sealed V15.0 posterior proxy geometry, synchronized frame poses, registered native volumes and first-hit rays. The L5–S1 proxy coordinates were checked against their prior archived construction. The existing paired-margin projection and 0.5 mm image calibration are shared with V15.2.

### 2.3 Results

**Verdict.** The reference has an anatomically defined upper lamina and lower posterior cortex. The archived anatomy supports local simulations and does not establish clinician-validated transition visibility.

### 2.4 Reading it

- Different slices can show different endpoints of the same physical transition.
- A qualified Model A echo supports the proxy annotation in that slice. A geometric crossing alone is insufficient.

### 2.5 Files

| File | Contents |
|---|---|
| `annotations/*.npz` and associated receipts | Local margin pairs in image and robot coordinates, levels for evaluation, ambiguity masks and provenance |

## 3. Dataset observability

`stage1_transition_v154_data` qualifies paired observations using V15.2 finite-field and echo checks for every valid frame and all five adjacent anatomical transitions.

**Criterion.** Require at least eight fitting anatomies with ten ordinary positive frames each, plus at least two ordinary transition types supported by four fitting anatomies apiece. This is a proxy-supervision sufficiency floor for a small pilot. Four cases from the intersection of the two diagnostic fitting sets provide a provisional visual check.

### 3.1 Method

Both endpoints must lie within 0.75 mm of the image plane and within the finite 200×150 image. Each margin needs first-hit evidence within 6 mm with at least two distinct pixel columns. A matching archived Model A return must lie within 3 mm of each counted first hit. The upper rays must belong to the lamina. If two supported pairs disagree by more than 4 mm in the image, that transition stays ambiguous. Both types can be positive in one frame. The negative mask requires the full respective proxy geometry to be outside the expanded finite image slab by 3 mm. An isolated-echo negative is a negative frame with at least eight Model A-matched first hits and a single bone ownership. Uncertain regions remain masked.

### 3.2 Setup

The CPU audit processed 37,405 valid synchronized B-mode frames on 44 exposed anatomies from the V15.0 inventory. The diagnostic fitting folds are fold 2, which holds s1405, and fold 3, which holds s1123. The inspected fitting images were s1267, s0015, s0461 and s0703. Their overlays and nearby frames were generated by a fixed procedure using only the intersection of the two fitting sets.

### 3.3 Results

| Reference transition | Proxy available, anatomies | Both margins within plane tolerance, frames | Both in finite image | Paired first hits | Paired Model A echoes | Usable pairs | Anatomies with usable pairs |
|---|---:|---:|---:|---:|---:|---:|---:|
| L5–S1 | 44 | 6,910 | 2,529 | 2,273 | 2,186 | 2,185 | 42 |
| L4–L5 | 44 | 6,191 | 1,697 | 1,519 | 1,448 | 1,445 | 43 |
| L3–L4 | 44 | 4,246 | 830 | 683 | 616 | 613 | 39 |
| L2–L3 | 43 | 3,251 | 524 | 414 | 395 | 395 | 38 |
| L1–L2 | 38 | 3,214 | 218 | 159 | 150 | 150 | 27 |

**Verdict.** The proxy count criterion passed for both folds. Fold 2 has 18/21 fitting anatomies at the ordinary-frame minimum, and fold 3 has 17/21. All four ordinary transition types have qualified fitting examples in each fold. The per-type anatomy counts in caudal-to-cranial order are 20, 18, 19 and 12 for fold 2 and 20, 19, 18 and 6 for fold 3.

### 3.4 Reading it

- There were 2,222 distinct ordinary-positive frames, 1,047 frames with multiple supported pairs and 774 frames positive for both types. Seven candidates were discarded after paired echo checks because the projected pairs were ambiguous.
- There were 22,753 frames clear for both types, including 4,907 isolated-echo negatives. The type-specific masks leave 5,050 lumbosacral and 10,201 ordinary classifications without a reliable frame-level label. The per-transition table retains the region-level rejection reasons.
- The median physical segment lengths were 9.60, 10.92, 12.00, 12.00 and 10.61 mm from L5–S1 through L1–L2. Local margin dimensions vary across slices and cases.
- The panels show successive posterior echo contours near multiple annotated margins, including three pairs in s0015 frame 449 and s0461 frame 693. Some projected endpoints sit on faint or poorly separated echoes. The inspection supports provisional plausibility and leaves exact margin interpretation unresolved.

### 3.5 Files

| File | Contents |
|---|---|
| `observability_by_transition.csv`, `observability_by_anatomy.csv` | Frame counts across every qualification step |
| `review/fitting_bmode.png`, `review/diagnostic_bmode.png` | Original B-mode, evaluator overlays, adjacent views and weak examples |

## 4. Anonymous transition oracle methodology

`stage1_transition_v154_oracle` seals typed observations and adds one soft score to the V15.3 beam. The evaluator opens reference candidate correctness after the actors are sealed.

**Criterion.** The ordinary lumbar transition records contain local margins, geometry, type and provenance. Absolute ordinary transition identities are confined to fitting and evaluation.

### 4.1 Method

B1 uses all geometrically defined local pairs. B2 uses only pairs qualified on the archived acquisition in §3. In both scenarios the ordinary records are sorted by measured geometry after stripping identity. Identical pair coordinates are collapsed. Geometry-only complete linkage uses the maximum normalized endpoint distance with cranial, lateral and posterior scales of 10, 42 and 12 mm. Each group retains its unique local pairs and frame and lane provenance. Separated lumbosacral modes in B2 lead to abstention. B2 uses the original fitting-side extent convention applied to accepted observed L5–S1 centers. B1 M1 reproduces the V15.3 ideal L5–S1 control.

For each candidate adjacent pair of slots, evaluate its upper and lower clusters against the corresponding local endpoint closest in the lateral coordinate. Fit signed cranial and depth offsets and unsigned lateral displacement for each family and side. Use per-anatomy fitting medians and 1.4826 times median absolute deviation with lower limits of 4, 5 and 4 mm. Each fitted family and margin side requires at least six fitting anatomies. A fitting cluster needs at least six qualified points and 80% agreement with its reference level. Held points never contribute to offset estimation.

The compatibility cost scales residuals by these spreads, adds 2 mm of longitudinal uncertainty and allows additional longitudinal uncertainty from the measured cluster extent. It weights cranial, lateral and posterior displacement by 1, 0.25 and 0.25. Each family contributes its reliability-weighted mean. The pair needs measurable support on both sides. The beam uses an ordered one-to-one match between anonymous groups and candidate adjacent slots. It allows unmatched groups and missing slots. It divides summed compatibility by the total number of ordinary groups and caps the total contribution at 1. A group and a candidate gap can each contribute once. The score has no input for the absolute levels of ordinary transitions.

M2 adds this term before beam pruning. M0, M1 and M2 keep beam and branch widths of 24 and append up to 24 distinct raw assignments behind the full original A1 inventory. They share track refinement, spacing, pair evidence, cluster eligibility, original Sacrum relaxation and completion. M0 uses no transition evidence during generation. M1 and M2 use the same L5–S1 evidence within a scenario.

The frozen S2 comparison recomputes the inventory feature for the expanded pool. U2 and U3 retain their existing absolute-shift requirements. A separate grouping comparison uses the same anonymous compatibility for each expanded inventory. It requires identical assigned cluster sets before and after propagation, the same anchor and identical caudal group. It also requires 80% reliability-weighted identity agreement on the shared set, a zero dominant shift, and a strict gain in the local transition score. The same evidence is available to this secondary selector for M0, M1 and M2. This holds selection information fixed when comparing their generation. It uses no tuned held margin.

### 4.2 Setup

Models and fitting partitions come from the original A1/S2 and V15.0 fitting receipts. The actor inputs and outputs are sealed separately from evaluation labels. `association_audit_evaluator.csv` compares association results with known transition levels only after the study and cannot influence candidate generation.

### 4.3 Results

**Verdict.** The anonymity, pairing and duplicate tests pass. The geometric association is conservative about merging different transitions and often splits one transition across spatially separated regions.

| Scenario | Anonymous ordinary groups | Distinct anatomy-transition identities represented, evaluator only | Groups spanning multiple reference identities | Anatomies with a split identity | L5–S1 available to generation |
|---|---:|---:|---:|---:|---:|
| B1 ideal | 392 | 169 | 0 | 44/44 | 44/44 |
| B2 acquisition-compatible | 201 | 147 | 0 | 26/44 | 26/44 |

### 4.4 Reading it

- Repeated local geometry contributes once. Geometric splitting can still represent one physical transition as multiple separated groups and increase the number of unmatched observations. This limits the interpretation of ideal-input scores.
- The evaluator observes at least one qualified L5–S1 frame on 42 cases. Separated geometry modes cause the conservative B2 center policy to return a usable lumbosacral center on 26.
- The compatibility term uses the actual cluster coordinates and distinct offsets without changing their memberships.

### 4.5 Files

| File | Contents |
|---|---|
| `observations/`, `observation_freeze.json` | Typed local pairs and actor input hashes |
| `fit/` | Fold-specific family and side profiles and fitting provenance |
| `association_audit_evaluator.csv` | Identity-blind association checked against evaluator labels |

## 5. Matched-budget results

**Criterion.** Following §1, the primary endpoint is the completed candidate ceiling. Every comparator preserves the entire G0 inventory.

### 5.1 Method

The evaluator scores each complete candidate on the frozen qualified point domain, and separately scores the actual emitted map. The Perfect Cluster Oracle assigns the best reference identity to each unchanged cluster independently for an upper comparison.

### 5.2 Setup

The table shows raw and completed maxima. B1 and B2 use the same control for M0. Calibration and retrospective search run after the D28 decision seal.

### 5.3 Results

| Cohort | Qualified | G0 raw / completed | M0 raw / completed | B1 M1 raw / completed | B1 M2 raw / completed | B2 M1 raw / completed | B2 M2 raw / completed | Perfect Cluster Oracle |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| D28 | 34,023 | 31,378 / 31,937 | 31,961 / 32,315 | 31,976 / 32,434 | 31,976 / 32,341 | 31,961 / 32,434 | 31,976 / 32,438 | 33,509 |
| Calibration | 6,268 | 5,928 / 5,930 | 5,928 / 5,930 | 5,928 / 5,930 | 5,928 / 5,930 | 5,928 / 5,930 | 5,928 / 5,930 | 6,097 |
| Retrospective | 14,083 | 11,924 / 12,264 | 11,961 / 12,277 | 11,961 / 12,277 | 11,961 / 12,277 | 11,965 / 12,277 | 11,965 / 12,277 | 13,428 |
| Original seven detector-held anatomies | 8,372 | 8,175 / 8,255 | 8,175 / 8,255 | 8,175 / 8,255 | 8,175 / 8,255 | 8,175 / 8,255 | 8,175 / 8,255 | 8,290 |

**Verdict.** B1 M2 loses 93 points to M1 on D28. B2 M2 gains four points over M1 on one case. Both fail the 171-point, two-anatomy criterion.

| Arm | Total unique raw candidates across 44 | Distinct completions | Alignment attempts | States expanded | Pruned by beam | Candidate-cap rejections | Median arm time | Peak worker RSS |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| M0 | 1,834 | 1,244 | 509,673 | 86,579 | 74,083 | 24 | 0.444 s | 521 MiB |
| B1 M1 | 1,885 | 1,241 | 509,673 | 86,450 | 73,953 | 35 | 0.365 s | 521 MiB |
| B1 M2 | 1,899 | 1,214 | 509,673 | 86,462 | 73,966 | 48 | 0.418 s | 521 MiB |
| B2 M1 | 1,868 | 1,246 | 509,673 | 86,518 | 74,020 | 32 | 0.354 s | 521 MiB |
| B2 M2 | 1,885 | 1,230 | 509,673 | 86,526 | 74,028 | 35 | 0.390 s | 521 MiB |

### 5.4 Reading it

- All arms use the same finite search capacity. The number of distinct candidates can differ because duplicates and expansions differ. The measured state and runtime receipts exclude source loading and fitting.
- M0 explains the 378-point D28 gain at s1123 and the 13-point retrospective completed-ceiling gain at s1233. The L5–S1 term explains the 119-point nominal s1405 gain in M1 over M0.
- The experimental grouping comparison accepts no changed maps. U2 also retains A1 in every arm. U3 selects the existing s1391 candidate at all three radii with either L5–S1 input.

### 5.5 Files

| File | Contents |
|---|---|
| `ceilings.csv`, `actors/study/`, `evaluation/study/` | Candidate provenance, ceilings and score receipts |
| `anatomy_heatmap.png` | Separate emitted-map and evaluator-ceiling panels for all 44 anatomies |

## 6. Sensitivity and preservation

**Criterion.** Run generation perturbations only after a meaningful ideal-information gain. Check A1 and R2/G0 damage separately and record new catastrophic failures.

### 6.1 Method

The prespecified sensitivity grid includes small longitudinal and lateral shifts, missing, duplicate, ambiguous and spurious local observations. Exact duplicate invariance is covered by a regression test. Label preservation is measured on unchanged vertex indices, with paired anatomy bootstrap intervals.

### 6.2 Setup

The numbering table uses frozen S2 or the existing U2/U3 verifier as indicated. The new grouping verifier keeps the baseline on all cohorts under its declared comparability checks.

### 6.3 Results

| Emission and scope | Correct / qualified | Assigned-only accuracy | Coverage | Correct L5 starts | Systematic shifts | Strict structures | A1 gained / damaged | R2/G0 damaged / its correct points |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| D28 A1, S2, grouping or U2 | 30,353/34,023 (89.21%) | 30,353/32,568 (93.20%) | 32,568/34,023 (95.72%) | 25/28 | 1 | 468/526 | 0 / 0 | 904/28,358 (3.19%) |
| D28 B1/B2 M1 or M2 with U3 | 31,237/34,023 (91.81%) | 31,237/32,568 (95.91%) | 32,568/34,023 (95.72%) | 26/28 | 0 | 479/526 | 884 / 0 | 904/28,358 (3.19%) |
| Calibration, all policies | 5,928/6,268 (94.58%) | 5,928/5,981 (99.11%) | 5,981/6,268 (95.42%) | 4/4 | 0 | 80/84 | 0 / 0 | 188/6,014 (3.13%) |
| Retrospective A1, grouping or U2/U3 | 11,609/14,083 (82.43%) | 11,609/12,990 (89.37%) | 12,990/14,083 (92.24%) | 11/12 | 0 | 189/239 | 0 / 0 | 432/11,633 (3.71%) |
| Retrospective expanded S2 in every arm | 11,683/14,083 (82.96%) | 11,683/13,067 (89.41%) | 13,067/14,083 (92.79%) | 11/12 | 0 | 190/239 | 74 / 0 | 368/11,633 (3.16%) |
| Seven detector-held, A1 | 7,095/8,372 (84.75%) | 7,095/8,000 (88.69%) | 8,000/8,372 (95.56%) | 6/7 | 1 | 105/121 | 0 / 0 | 145/6,621 (2.19%) |
| Seven detector-held, B1/B2 M1 or M2 with U3 | 7,979/8,372 (95.31%) | 7,979/8,000 (99.74%) | 8,000/8,372 (95.56%) | 7/7 | 0 | 116/121 | 884 / 0 | 145/6,621 (2.19%) |

**Verdict.** Zero new catastrophic failures and zero A1-correct labels damaged. All emissions still fail the separate R2/G0 preservation guard. The meaningful ideal gain criterion was absent and generation perturbations were not run.

### 6.4 Reading it

- The D28 U3 improvement comes entirely from existing L5–S1 verification on s1391, with a paired micro 95% interval of [0.00, 8.54] percentage points. Ordinary transition evidence adds no emitted labels.
- Retrospective S2 gains 74 points on s1233 even with M0. The paired micro 95% interval is [0.00, 1.60] percentage points.
- Exact per-anatomy gains and damage for every policy remain in `emissions.csv`.

### 6.5 Files

| File | Contents |
|---|---|
| `emissions.csv`, `results.json` | Emitted metrics, separate damage guards, paired intervals and failures |

## 7. Conditional detector experiment

**Criterion.** Train only if adequate proxy supervision, the ideal and acquisition-compatible candidate comparisons, and a defensible selection path all pass.

### 7.1 Method and setup

The two eligible diagnostic fold choices were prespecified as fold 2 and fold 3. The generation and selection gates use D28 only. The earlier C1/U3 held measurement is retained by its seal and candidate-map receipts.

### 7.2 Results

**Verdict.** The generation and selection gates failed. No expanded detector was trained and no new detector inference ran. Precision, recall, AP, type confusion, multi-instance localization errors and prediction duplicates for a new model are unevaluated. The existing V15.2 C1 reference remains 7,979/8,372 on seven held anatomies, including 884/885 on s1391. The similarly sized B1/B2 results in §6 use oracle observations.

### 7.3 Files

| File | Contents |
|---|---|
| `development.json` | Frozen D28 decision and source hashes |
| `reproduction.json` | Verified prior C1/U3 regression receipt |

## 8. Failure interpretation

| Anatomy | A1 / qualified | G0 completed | M0 | B1 M1 → M2 | B2 M1 → M2 | Perfect Cluster | Mechanism |
|---|---:|---:|---:|---:|---:|---:|---|
| s1123 | 368/1,125 | 437 | 815 | 815 → 815 | 815 → 815 | 1,111 | The expanded control already recovers an L4-start completion without a positive L5 bonus. Available ordinary observations do not resolve selection. |
| s1372 | 104/1,168 | 548 | 548 | 548 → 548 | 548 → 548 | 1,077 | Ordinary pairs exist and leave the 529-point generation gap. B2 finds separated L5–S1 modes. |
| s1405 | 763/1,436 | 773 | 773 | 892 → 799 | 892 → 896 | 1,327 | B2 ordinary observations favor a slightly different retained higher-level grouping with the same L5 group. S2 and both verifiers keep A1. |
| s1233 | 770/1,443 | 836 | 849 | 849 → 849 | 849 → 849 | 1,337 | Expanded search supplies the new candidate. S2 emits 844 points with or without transition evidence. |
| s1391 | 0/885 | 884 | 884 | 884 → 884 | 884 → 884 | 884 | The original L5–S1 signal is sufficient for the experimental U3 choice. Ordinary transitions add no ceiling or emitted gain. |
| s1267 | 1,552/1,568 | 1,552 | 1,552 | 1,552 → 1,552 | 1,552 → 1,552 | 1,555 | Successful control. No replacement. |
| s1373 | 1,301/1,358 | 1,301 | 1,301 | 1,301 → 1,301 | 1,301 → 1,301 | 1,326 | Successful control. No replacement. |

On s1405 the acquisition-compatible input has 21, 4 and 2 supported observations at the first three ordinary transitions and none at the most cranial pair. These form three anonymous groups. M1 and M2 have the same L5 cluster membership and L5 bonus on their best completed candidates. The M2 completion assigns cluster 38 to L1, gaining four correct qualified points. It assigns cluster 46 to L2, adding zero correct points. S2 ranks the M2 candidate ninth and the absolute verifiers reject it because the dominant shift is zero. The grouping verifier's preference is restricted to fixed support, so it does not emit this added-coverage map.

On the same case the full ideal geometry supplies 13 anonymous groups for four evaluator-known ordinary transitions, with several spatial groups per physical transition. Its M2 beam retains a different best completed alignment with 799 correct points. It loses 93 attainable relative to ideal M1. Geometry-based splitting is a plausible contributor to this reversal. The experiment does not isolate splitting from the different locations, coverage and scores of the full ideal inputs.

## 9. Limitations, reproducibility and decision

The evaluated labels describe simulator-derived anatomy proxies. The studied acquisitions have prior project exposure. Geometry-based grouping can split a physical transition despite collapsing repeated identical observations. Ordered matching and family offsets reduce this ambiguity but cannot establish a unique correspondence to the measured clusters. The present grouping comparison is intentionally conservative about changed coverage. Greater generation capacity, different association rules or training are outside this completed experiment.

**Decision.** Stop before expanded detector training. Retain V14.1 A1 as the research configuration, R2/G0 as the official method and R2/H0 as the scientific reference. Model C and multi-transition reasoning remain experimental. Phase 1 is open, Phase 2 remains outside scope and clinical validation is `NOT_ESTABLISHED`.

Slurm job `55002608` completed the 44-anatomy observation audit in 60 s. Job `55002792` completed fitting, sealed generation, evaluation and the D28 decision in 1 min 49 s. Both used four CPU cores in `anest-dept` and completed with exit code 0. All 391 Stage 1 tests passed.

Run from the repository on HiPerGator. Complete the observation job before the study job.

```bash
root=/blue/lampotan/share/vinhnguyen1/cssalt-sonogym/artifacts
runtime=/blue/lampotan/share/vinhnguyen1/cssalt-sonogym-runtime
out="$root/stage1-model-b-v15-4-reproduction"
study=experiments/multi_anatomy/stage1_model_b_v15_4
cpu=hpg/jobs/multi_anatomy_stage1_cpu.sbatch
mkdir -p "$out"
sbatch --output="$out/observability-%j.log" "$study/observability.sbatch" "$runtime" "$root" "$out"
sbatch --output="$out/study-%j.log" "$study/study.sbatch" "$runtime" "$root" "$out"
bash "$cpu" "$runtime" "$study/review.py" "$out" views
bash "$cpu" "$runtime" "$study/review.py" "$out" results
bash "$cpu" "$runtime" -m unittest discover -s tests -p 'test_stage1*.py'
bash "$cpu" "$runtime" "$study/review.py" "$out" package
```

The review archive contains `START_HERE.md`, sealed observation and candidate receipts, the paired tables, exact-index measured and evaluator arrays, and member SHA-256 hashes. The HiPerGator archive directory also carries the ZIP checksum.
