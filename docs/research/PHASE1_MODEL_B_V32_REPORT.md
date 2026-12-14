# Phase 1 Model B V32 — Operation 95

V32 checks completed anatomical maps on the fixed 28,138-bin lumbar benchmark. A correct bin requires a measured correspondence within 2 mm and the correct part, side and lumbar level. The frozen full domain has 82,788 bins. The D28, calibration and retrospective lumbar denominators are 17,592, 2,998 and 7,548.

## Result

**Neither target was reached.** The unrestricted whole-map oracle reaches **26,091/28,138 (92.73%)**, 641 bins short of the 95% target. The actual V32 actor emits the exact V30 E0 + S1 map, **23,220/28,138 (82.52%)**, 2,105 short of the 90% target. Against E0 + S1 the final policy adds zero and damages zero lumbar and full bins.

| Configuration | Correspondence | Part | Side | Level | Part-side | Actual joint | Macro | Worst | Lower quartile | Cases >90% |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Archived E0 | 27,610 | 26,561 | 22,186 | 24,175 | 21,999 | 19,679 (69.94%) | 67.95% | 0.00% | 28.38% | 9/44 |
| V30 E0 + S1 | 27,610 | 26,561 | 26,129 | 24,175 | 25,877 | 23,220 (82.52%) | 81.29% | 0.00% | 47.47% | 25/44 |
| Official R2/G0 | 27,610 | 26,248 | 21,823 | 22,986 | 21,594 | 19,112 (67.92%) | 65.67% | 0.00% | 19.47% | 8/44 |
| Official + geometric side S1 | 27,610 | 26,248 | 25,997 | 22,986 | 25,681 | 22,337 (79.38%) | 77.47% | 0.00% | 29.82% | 29/44 |
| V30 primary + S1 | 27,966 | 26,289 | 26,043 | 23,336 | 25,788 | 22,617 (80.38%) | 79.42% | 0.00% | 41.03% | 23/44 |
| V30 J-Long + S1 | 27,966 | 26,880 | 26,523 | 23,116 | 26,270 | 22,211 (78.94%) | 78.40% | 0.00% | 32.99% | 28/44 |
| V31 frozen E3 | 27,966 | 26,178 | 25,871 | 22,757 | 25,628 | 21,997 (78.18%) | 76.88% | 0.00% | 32.55% | 22/44 |
| V31 tuned B2 | 27,966 | 26,316 | 26,030 | 22,361 | 25,777 | 21,652 (76.95%) | 75.92% | 0.00% | 28.74% | 22/44 |
| V32 semantic regrouping | 27,966 | 26,183 | 25,873 | 22,745 | 25,633 | 21,988 (78.14%) | 76.83% | 0.00% | 32.55% | 22/44 |
| V32 readmission | 27,966 | 26,181 | 25,872 | 22,776 | 25,631 | 22,006 (78.21%) | 76.89% | 0.00% | 32.60% | 22/44 |
| V32 connected repair | 27,966 | 26,181 | 25,898 | 22,696 | 25,653 | 21,947 (78.00%) | 76.75% | 0.00% | 32.08% | 22/44 |
| V32 final actor | 27,610 | 26,561 | 26,129 | 24,175 | 25,877 | 23,220 (82.52%) | 81.29% | 0.00% | 47.47% | 25/44 |

## 1. Inventory and constrained feasibility — how much capacity exists before training?

**Criterion.** Reproduce the V31 aggregate whole-map calculation, maintain reconstruction-specific vertex identities, and compare 26,732 candidate bins and 25,325 actual bins with the attainable fixed-domain counts.

### 1.0 Quantities

- Candidate oracle counts the best **one complete map** per anatomy.
- Perfect-level capacity counts fixed lumbar bins with measured geometry, correct part and correct side.
- Fixed-cluster capacity assigns one evaluator-selected level per measured cluster with fixed part and side.
- Shared preservation is the proportion of baseline-correct bins that remain correct on mutually observed support. Previously correct bins removed from support are tracked and charged separately.

### 1.1 Method

- Read six sealed representations with E0 and official original-side controls. Verify the archived graph or inference receipt, 2 mm reference mapping, fixed vertex identities and archived candidate point checksum wherever available.
- Restore official V13.6 routes using the sealed frozen actor, indexed raw and propagated pools and archived completed rule maps. Raw and propagated revisions carry separate provenance. Some archived proposals have no unique selected anchor entry. These contribute to the unrestricted archive calculation. The constrained calculation requires positive anchor evidence where the baseline has a valid qualified witness.
- Choose exactly one map per case in an integer program. Apply the 99% shared fixed full and lumbar constraints **in each cohort**. Also charge baseline-correct bins removed from shared support against the 1% allowance and require nondecreasing measured correspondence in each cohort and scope. Keep the prior no-new-catastrophe threshold of 20%, the 75%-strong-case threshold with a maximum two-point loss, the 2 mm qualified anchor safeguard, and zero historical joint/full regression.
- An integer optimum under a single comparator remains an evaluator-only feasibility result. Actual-policy advancement separately requires positive anatomy-paired evidence and protection of the incumbent.

### 1.2 Setup

| Item | Frozen source |
| --- | --- |
| Base | 59e043cd07bfbd9d5feb61149cda4d7b51dd8b0c |
| Numerical protocol | experiments/multi_anatomy/stage1_model_b_v32/protocol.json |
| Archived measurements and official actor | /blue/lampotan/share/vinhnguyen1/cssalt-sonogym/artifacts |
| V28 traces, V30 maps, V31 controls | /orange/lampotan/shared/vinhnguyen1/sonogym-v28, sonogym-v30, sonogym-v31 |
| Artifact root | /orange/lampotan/shared/vinhnguyen1/sonogym-v32 |
| Fit target | Fixed 2 mm reference masks. SciPy MILP, 75 seconds per formulation, zero relative gap. |

```bash
root=/blue/lampotan/share/vinhnguyen1/cssalt-sonogym/artifacts
runtime=/blue/lampotan/share/vinhnguyen1/cssalt-sonogym-runtime
out=/orange/lampotan/shared/vinhnguyen1/sonogym-v32
sbatch --array=0-3%4 hpg/jobs/stage1_model_b_v32.sbatch "$runtime" "$root" "$out" inventory --workers 4
sbatch --array=0-3%4 hpg/jobs/stage1_model_b_v32.sbatch "$runtime" "$root" "$out" score --workers 4
sbatch hpg/jobs/stage1_model_b_v32.sbatch "$runtime" "$root" "$out" round1
```

Run the three jobs in dependency order with the committed source tarball and V32 overlay staged at the artifact root. All 44 cases are retained.

### 1.3 Results

| Candidate inventory | Perfect level | Fixed cluster | Best whole candidate | Cases >90% | Candidate rows |
| --- | --- | --- | --- | --- | --- |
| E0 archive | 25,877 | 25,462 | 24,408 | 29 | 1,189 |
| V31 scope | 26,748 | 26,394 | 25,927 | 35 | 6,484 |
| Official restored | 26,748 | 26,420 | 26,073 | 35 | 15,204 |
| Fixed membership local repair | 26,748 | 26,420 | 26,085 | 35 | 15,284 |
| + bounded semantic regrouping | 26,750 | 26,422 | 26,088 | 35 | 16,573 |
| + readmission | 26,750 | 26,422 | 26,091 | 35 | 17,853 |
| + connected repair | 26,750 | 26,450 | 26,091 | 35 | 19,133 |

| Preservation comparator | Before repair | Expanded | Solver status | Above 85% | Above 90% | Above 95% |
| --- | --- | --- | --- | --- | --- | --- |
| E0-S1 | 25,243 | 25,243 | optimal | Yes | No | No |
| E0-S1+E0-original+Official-original | — | — | infeasible | No | No | No |
| E0-original | 25,114 | 25,115 | optimal | Yes | No | No |
| Official-original | 25,359 | 25,398 | optimal | Yes | Yes | No |

**Verdict.** The archived official inventory adds 146 unrestricted bins. Under the E0 + S1 preservation requirements, even the expanded inventory remains 82 bins short of 90%. Official-only preservation can clear 90% under evaluator selection. The joint preservation problem for all three comparators is infeasible.

### 1.4 Reading it

- The completed-map V31 ceilings reproduce exactly at 25,927 unrestricted bins, 26,394 fixed-cluster bins and 26,748 perfect-level bins. Its best emitted-map oracle is 24,617. These maxima can choose different representations.
- The eligible original-P2/official-policy oracle is 24,618 bins. V32 provides no evidence that relaxing the decision policy would maintain the prior safeguards.
- The expanded perfect-level ceiling is 26,750, 544 short of its target. The expanded fixed-cluster ceiling is 26,450. The measured representation still lacks 563 bins at the fixed-cluster target, before further candidate generation.

### 1.5 Files

- [Capacity progression](PHASE1_MODEL_B_V32_PROGRESSION.csv)
- [Preservation-constrained optima](PHASE1_MODEL_B_V32_CONSTRAINED.csv)
- The offline bundle records every selected oracle witness, selected anchor status and lost support.

## 2. Grouping and local repair — can frozen measured evidence support better maps?

**Criterion.** A repair must operate on observed points, retain the original complete maps and improve representation/decision quality without violating the promotion safeguards. Component comparisons are retrospective engineering diagnostics on the locked rule, with no new fitting on held cases.

### 2.1 Method

- B0 uses the sealed E3 confidence route. B1 permits a TP/SAP alternative after a strong local vote from the original clusters. B2 adds an unresolved-point readmission alternative. B3 adds bounded partition changes.
- Require nearby frozen G0 seeds within 4 mm and embedding distance at most 0.35. TP/SAP competitors must be within a probability margin of 0.18. Admission requires proposed part probability of at least 0.28 and at least four agreeing neighbors covering 65% of available neighbors. Sacrum admission additionally requires probability below 0.45, two recorded lanes and six witnesses. At most three receiving clusters and 15% of each cluster's prior count, capped at 100 points, can change.
- Connected splitting estimates two modes in longitudinal position and frozen embedding. Require at least 24 measured points per child, two-lane support in at least 20% of each child, and either separated embeddings or affirmative opposing side support. Candidate merges require matching emitted level, consistent side, adjacent geometry and close embedding. Each altered partition recomputes graph descriptors, anchor hypotheses, E2 inventory and S2/P2. Recomputed side retains original resolved values when the predicted part agrees.
- Local level repair enumerates at most four completions in each of three neighborhoods with fixed boundaries. Signed relative edge likelihood and V27 precedence select alternatives. Up to four compatible compositions may be added after rescoring their boundaries. Independent moves use the identified edge evidence. Cases without a separately attributable absolute witness do not pass the constrained anchor gate for these new local maps.
- Keep V30 geometric side and S1 as controls. Side audit separates unresolved, reversed and missing-cluster errors. The acquisition pilot measures additional acquired plane support separately.

### 2.2 Setup

The one-CPU-per-shard actors and scoring jobs were run in sequence from the Stage 1 A2/L4 environment, reusing the sealed neural outputs and decoder configuration.

```bash
sbatch --array=0-11%4 hpg/jobs/stage1_model_b_v32.sbatch "$runtime" "$root" "$out" repair --workers 12
sbatch --array=0-7%4 hpg/jobs/stage1_model_b_v32.sbatch "$runtime" "$root" "$out" repair-score --workers 8
sbatch hpg/jobs/stage1_model_b_v32.sbatch "$runtime" "$root" "$out" summary
```

### 2.3 Results

| Arm | Strict 50 | Strict 75 | Tiny clusters | Fragmented | Part-side | Fixed cluster | Candidate | Emitted |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| E3-S1 | 796 | 750 | 207 | 7 | 25,628 | 25,279 | 23,951 | 21,997 |
| B1 | 797 | 752 | 207 | 7 | 25,633 | 25,284 | 23,984 | 21,988 |
| B2 | 796 | 750 | 207 | 7 | 25,631 | 25,299 | 24,006 | 22,006 |
| B3 | 796 | 739 | 207 | 22 | 25,653 | 25,360 | 24,328 | 21,947 |

The B3 diagnostics record 452 readmitted vertices, 75 already-admitted vertex moves, 71 splits, including 1 originally connected clusters, and 0 merges. The level-only E3 repair contributes 12 additional bins to the pooled union.

| Case | Lumbar bins | E0+S1 | E3 | B3 diagnostic | Official + S1 | Oracle before → after | Perfect level | Principal diagnostic |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| s1391 | 414 | 0 | 0 | 0 | 0 | 401 → 401 | 401 | Absolute choice and acceptance |
| s1123 | 687 | 212 | 0 | 0 | 0 | 600 → 600 | 646 | Candidate and absolute evidence |
| s1372 | 623 | 49 | 1 | 3 | 38 | 397 → 397 | 558 | Relative grouping and limited capacity |
| s1405 | 782 | 279 | 357 | 388 | 283 | 517 → 517 | 635 | Representation and local grouping |
| s1233 | 745 | 358 | 567 | 570 | 415 | 594 → 609 | 672 | Mixed instances and preservation |
| s1029 | 306 | 131 | 92 | 92 | 0 | 157 → 157 | 158 | Side evidence and numbering |
| s0885 | 754 | 700 | 741 | 741 | 726 | 741 → 743 | 745 | Preservation and acceptance |
| s1379 | 938 | 889 | 106 | 1 | 884 | 908 → 908 | 917 | Fallback/safe decision control |
| s0762 | 760 | 602 | 607 | 607 | 649 | 694 → 694 | 711 | Representation and preservation |
| s1374 | 713 | 572 | 572 | 574 | 658 | 672 → 672 | 681 | Part-side and cross-route preservation |
| s0928 | 753 | 661 | 648 | 650 | 640 | 682 → 682 | 707 | Preservation and low candidate return |
| s0358 | 332 | 285 | 134 | 134 | 190 | 293 → 293 | 294 | Side and absolute evidence |
| s1287 | 442 | 350 | 368 | 368 | 380 | 380 → 380 | 390 | Side and cross-route preservation |

Cases below 20% even at the oracle: none.

**Verdict.** Some measured grouping proposals improve the E3 candidate ceiling. The additional usable coverage is small across the unified inventory, and the B3 emitted map is weaker than E3. The representation and end-to-end promotion gates remain closed.

### 2.4 Reading it

- SoftGroup motivates retaining a bounded semantic alternative before grouping. SSTNet motivates testing local instance fragmentation and connected mixtures. V32 uses a measured, bounded implementation with existing frozen outputs. [SoftGroup](https://arxiv.org/abs/2203.01509) · [SSTNet](https://arxiv.org/abs/2108.07478)
- The official side-transfer control continues to gain 3,225 correct bins relative to official original side, with zero damage in both scopes. Severe residual side limitations remain distinct from mixed grouping and ranking.
- High-quality whole alternatives on s1391 and s0885 exercise acceptance. On other difficult cases the remaining fixed-cluster or candidate gap is substantial. Per-case choices use measured evidence and generic rules.

### 2.5 Files

- [Per-anatomy metrics](PHASE1_MODEL_B_V32_PER_ANATOMY.csv)
- [Per-cohort metrics](PHASE1_MODEL_B_V32_PER_COHORT.csv)
- [Native semantic audit](PHASE1_MODEL_B_V32_SEMANTIC.csv)
- [Side audit](PHASE1_MODEL_B_V32_SIDE.csv)
- [Achieved preservation](PHASE1_MODEL_B_V32_PRESERVATION.csv)

## 3. Acquisition and sequence — did complementary measured observations resolve ambiguity?

**Criterion.** Compare both acquisitions at the same attempted positions and also at positions with accepted frames in both arms. A pose counts only after existing motion, contact and calibrated capture checks. Independent fitting-side improvement in completed-map discrimination is required before actor integration.

### 3.1 Method

- Select eight D28 development anatomies using archived command availability and measured C1 status in one fold, with five fitting and three inner validation roles. Original simulator home placement, contact mask and command limits remain the declared anatomy-assisted setup. The route selector reads achieved public waypoints and observed actor Sacrum estimates. CT target identities and reference errors are unavailable to route selection.
- At 48 shared physical waypoint commands per arm, compare recorded raster yaw against a complementary schedule of 16 transition, 16 transverse-intended and 16 oblique/articular-intended poses. The complementary commands target the original yaw, a 90° rotation and a 30° oblique rotation respectively, within the archived mechanical range. Record achieved unsigned plane angles, physical coverage and frame rejection. The word “intended” identifies the planned view category. It does not assert that a specific facet or interlaminar structure was visible.
- Verify public geometry by hash-matching archived acquisition images to their A2 pose records. Use the frozen A2 network and threshold on accepted new frames. Project only measured echo hits in the same public robot-base frame and report the fixed-domain coverage contribution. Require the public home displacement check to pass. Compare geometry gains again on accepted common waypoint IDs.
- Audit the actual normal angle distribution on all 44 archived acquisitions and count continuous observed segments. Sequence comparison uses the same measured support for each candidate, an explicit null option and the archived C1 lineage. The preference sign is sign of fixed joint utility difference multiplied by measured score difference, both oriented candidate i minus candidate j. Synthetic shifts, missing observations and wrong seeds are sensitivity checks. Repeated paths are not independent test anatomies.
- Karmakar and Loggia motivate complementary anatomical windows and a transition-first hypothesis. SLIDE motivates sequence events. Gao, MVPNet and Van Assche motivate multiview and orientation controls. China motivates qualified registered surfaces. Tins and Balain show why local lumbosacral images may leave vertebral numbering ambiguous. The pilot is simulator research. [Karmakar](https://pmc.ncbi.nlm.nih.gov/articles/PMC3474051/) · [Loggia](https://pubmed.ncbi.nlm.nih.gov/41701612/) · [Hetherington](https://pubmed.ncbi.nlm.nih.gov/28361323/) · [Gao](https://pubmed.ncbi.nlm.nih.gov/42384571/) · [MVPNet](https://arxiv.org/abs/1909.13603) · [Van Assche](https://doi.org/10.1109/TMRB.2025.3550662) · [China](https://pubmed.ncbi.nlm.nih.gov/40516484/) · [Tins and Balain](https://link.springer.com/article/10.1007/s13244-016-0468-7)

### 3.2 Setup

The capture uses one L4 and four CPUs. Existing public raster setup for each case comes from the sealed V10.1 acquisition. V32 reuses the frozen A2 reconstruction convention for the separate pilot. A dependency blocks the four one-CPU actor replay shards until capture returns its resources.

```bash
sbatch hpg/jobs/stage1_model_b_v32.sbatch "$runtime" "$root" "$out" pilot-prepare
profile="$root/stage1-model-b-v10-1-20261207/cases/s1123/capture-job-54497325/context/machine-config.env"
sbatch hpg/jobs/stage1_model_b_v32_capture.sbatch "$runtime" "$root" "$out" "$profile"
sbatch --array=0-3%4 hpg/jobs/stage1_model_b_v32.sbatch "$runtime" "$root" "$out" pilot-actor --workers 4
sbatch hpg/jobs/stage1_model_b_v32.sbatch "$runtime" "$root" "$out" pilot-score
```

### 3.3 Results

| Case | Role | Raster accepted | Complementary accepted | Matched waypoint IDs | New fixed matches, raster / complementary | Matched-budget new fixed matches | Complementary plane span |
| --- | --- | --- | --- | --- | --- | --- | --- |
| s0703 | fit | 48 | 30 | 30 | 0 / 0 | 0 / 0 | 36.1° |
| s0720 | fit | 46 | 29 | 29 | 0 / 0 | 0 / 0 | 33.2° |
| s1267 | fit | 48 | 30 | 30 | 0 / 0 | 0 / 0 | 34.5° |
| s1373 | fit | 42 | 29 | 27 | 0 / 0 | 0 / 0 | 32.9° |
| s1403 | fit | 48 | 29 | 29 | 0 / 0 | 0 / 0 | 36.9° |
| s0358 | inner | 43 | 29 | 27 | 0 / 0 | 0 / 0 | 36.7° |
| s0726 | inner | 42 | 27 | 27 | 0 / 0 | 0 / 0 | 34.2° |
| s1374 | inner | 47 | 30 | 30 | 0 / 0 | 0 / 0 | 33.0° |

The pilot physical coverage counts apply only to the observed subset. New candidate utility and actual joint output were not estimated from additional geometry alone.

The complementary arm accepts 233 of 384 commanded frames versus 364 of 384 for raster. Its 128 transverse-intended commands yield zero accepted frames. The 229 matched waypoint pairs reobserve 650 previously matched bins with complementary poses and 573 with raster. Both arms add zero new fixed correspondences. The complementary result includes only the accepted longitudinal and oblique views.

V32 checks 37,405 registered archived frames in 44 anatomies. It identifies 976 continuous segments, 787 with measured Sacrum support, and 63 accepted paths. The natural archive contains 4 matched uniform-shift pairs on 3 anatomies. The sequence favors the higher-joint candidate in 3 pairs and S2 in 2. Explicit candidate i-minus-j sign verification reproduces the V31 CSV and report. The 189 synthetic score checks and 63 wrong-seed checks establish sensitivity and do not add independent test anatomies.

**Verdict.** The pilot characterizes the measured observations and availability of complementary views. The tested sequence evidence cannot support a new calibrated selector. Pilot geometry remains separate from 44-case actual joint accuracy.

### 3.4 Reading it

- The same physical waypoint budget isolates the effect of rotation as far as feasible on the measured subset. Real motion rejections alter the retained sample. The common-waypoint result uses the identical accepted position list.
- Orientation diversity and new coverage are measurements of observability. This pilot does not supply verified label utility for independently held numbering shifts. A new end-to-end actor does not consume the pilot data.
- Historical cases without eligible C1 routes remain unsupported for sequence evidence.

### 3.5 Files

- [Pilot outcomes](PHASE1_MODEL_B_V32_PILOT.csv)
- [Archived orientation and continuity audit](PHASE1_MODEL_B_V32_OBSERVATION.csv)
- [Matched natural sequence pairs](PHASE1_MODEL_B_V32_SEQUENCE.csv)

## 4. Selector and targeted training — are the supervision gates supported?

**Criterion.** Fitting a selector requires independently eligible nested candidate inventories with at least eight fitting and four validation anatomies per route. Targeted Model B fine-tuning requires at least eight fitting anatomies per fold each with at least 64 verified hard points spanning four anatomical instances. Initial hard sampling has a 10–20% target only after adequate diversity exists.

### 4.1 Method

Build completed-map gain/damage records from existing inner E3 archives. Keep evaluator utility masks separate. Audit Model A, Model B and inherited graph assembly separately for the excluded anatomy. Preserve exact E0 + S1 as an independent selectable map. Estimate the Model B qualification funnel with frozen fitting-only predictions, qualified ownership, original ray/boundary quality receipts, multiple observed lanes and 1.2 mm raw-to-fused uncertainty. Pairs retain the existing anonymous same-instance and different-instance logic.

### 4.2 Setup

```bash
sbatch hpg/jobs/stage1_model_b_v32.sbatch "$runtime" "$root" "$out" nested
sbatch --array=0-3%2 hpg/jobs/stage1_model_b_v32.sbatch "$runtime" "$root" "$out" hard-fold
sbatch hpg/jobs/stage1_model_b_v32.sbatch "$runtime" "$root" "$out" hard-summary
```

### 4.3 Results

| Fitting fold | Labeled hard | Excluded by rays | Excluded by view | Excluded by spread | Qualified draws before repeats | Anatomies meeting gate |
| --- | --- | --- | --- | --- | --- | --- |
| fold-0 | 373 | 184 | 97 | 0 | 92 | 0 |
| fold-1 | 526 | 259 | 118 | 0 | 149 | 0 |
| fold-2 | 174 | 86 | 55 | 0 | 33 | 0 |
| fold-3 | 193 | 93 | 59 | 0 | 41 | 0 |

No fold supports the planned sampling density across enough anatomies. V32 did not activate H1/H2 or fit an observation-aware extension.

Across 68 fitting appearances, 1,266 labeled hard points drop to 644 after ray and boundary reliability checks and to 315 after measured view qualification. The bounded pair miner supplies 1,344 qualified positive pairs and 80 adjacent negative pairs across fitting appearances. Repeated anatomy appearances across folds are not independent observations.

**Verdict.** No clean nested selector inventory is available under the frozen reconstruction and graph lineage. This blocks selector fitting. The final actor emits exact E0 + S1 and achieves 100% same-route preservation.

### 4.4 Reading it

- Candidate map receipts on 16 nested inner appearances produce 488 held-score-independent development pair rows. A2 saw the corresponding inner anatomy and the cross-fold A2 archives have dependencies intersecting the current outer holdout. The scoped actor dependencies and missing exact nested E0 control preclude a clean gain/damage fit.
- In the final actor, a fallback resolves to the original reconstruction, part, side, instance membership and level map. Case IDs index data, never determine an override.

### 4.5 Files

- [Nested lineage and eligibility](PHASE1_MODEL_B_V32_NESTED.csv)
- [Hard-example qualification](PHASE1_MODEL_B_V32_HARD_FUNNEL.csv)
- The offline bundle includes development utility records and the sealed whole-map fallback manifest.

## 5. Replay and final decision

**Criterion.** Exact vertex alignment, verified reconstruction and map switch, separately fetched evaluator overlays, and completed regression and Chromium runs.

### 5.1 Method

Reuse the calibrated Pipeline Replay. Expose the exact E0 + S1 fallback, the official archive and measured B3 trial. Expose an archived or measured alternative where available, including local level changes, revised memberships and readmitted support. The viewer uses the physical vertex order of each source reconstruction. Reference errors are fetched only through the evaluator control.

### 5.2 Setup

```bash
sbatch hpg/jobs/stage1_model_b_v32.sbatch "$runtime" "$root" "$out" verify
sbatch hpg/jobs/stage1_model_b_v32.sbatch "$runtime" "$root" "$out" viewer
sbatch hpg/jobs/stage1_model_b_v32.sbatch "$runtime" "$root" "$out" package
```

### 5.3 Results

| Stage | HiPerGator job | Receipt |
| --- | --- | --- |
| Whole-map inventory and fixed scoring | 55730942, 55731433 | Four shards each, all 44 cases. Maximum shard times 0:56 and 0:11 |
| Round 1 preservation oracle and nested audit | 55731434, 55731435 | 0:05 and 0:10. Exact integer optima and 84 fold-role lineage records |
| B1–B3 and local repair actors | 55731823 | Twelve shards, 44 complete case receipts. Maximum shard 2:57 |
| Repair scoring and first synthesis | 55732643, 55732645 | Eight shards at 0:10–0:13 and exact constrained optima at 0:06 |
| Plane/sequence diagnostics and summary | 55732646, 55733710 | 44 pose audits, 7 seconds for summary |
| Matched pilot preparation | 55733186 | Eight locked case routes, 16 sealed command plans |
| Matched pilot capture | 55733190 | L4, four CPUs, 6:59, 16 terminal capture receipts |
| Corrected frozen A2 replay and pilot scoring | 55734842, 55734843 | Four shards taking 8–10 seconds, score 5 seconds |
| Hard-example funnel and gate | 55733696, 55733712 | Four shards taking 47–53 seconds, gate 5 seconds |
| Final decision and comparison tables | 55733697 | 11 seconds |
| Actor-only eligibility and expanded utility-lineage receipt | 55735549, 55735895 | 1:06 and 0:11. All 132 archived route flags reproduce. |
| Regression | 55733711 | 472 landmark tests and 12 Model A tests pass, 11 seconds elapsed |
| Pipeline Replay and Chromium | 55733713 | Completed in 5:41. All 132 V32 views on 44 anatomies and separate reference loading pass. |

The first pilot planning preflight found only three available inner capture archives. The final plan used five fitting and three inner cases. The capture environments preserved every terminal motion failure. An inline A2 replay lacked its Stage 1 Python dependency. A separate replay then exposed a frame-normalization mismatch. The final A2 result used the original F7 quantile preprocessing and stored float16 input precision on the same captured frames. No capture was repeated for those engineering fixes.


**Verdict.** Component changes do not meet end-to-end advancement requirements. Retain Model A V3 A2, archived E0, V30 E0 + S1 as the actual-joint comparator, and official R2/G0. Phase 1 remains open. Clinical validation remains NOT_ESTABLISHED.

### 5.4 Reading it

- The remaining candidate-capacity deficiency comes from both fixed representation and assignment search. The largest clearly identified engineering blockers are measured part/side evidence, difficult connected instances, and observed support for an absolute level. The constrained oracle also exposes a practical limit to a decision-only intervention.
- Final V32 preserves 100% of shared correct bins in both E0 + S1 scopes. Against archived E0 it gains 3,541 joint bins with zero damage. Against the original official route it gains 4,745 lumbar bins, damages 637 and preserves 96.67% of shared lumbar-correct and 98.34% of shared full-correct bins. It produces zero new sub-20% cases under all three comparisons.
- Useful candidate maps remain available, while the dependency overlap prevents training and validating a release selector on these nested records.

### 5.5 Files

- Offline entry point is viewer/index.html.
- Package path is /orange/lampotan/shared/vinhnguyen1/sonogym-v32/MODEL_B_V32_OPERATION_95_REVIEW.zip.
