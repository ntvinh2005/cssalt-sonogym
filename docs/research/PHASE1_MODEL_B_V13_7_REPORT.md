# Phase 1 Model B V13.7

V13.7 tests whether local edits can combine existing numbering hypotheses while preserving the remainder of the measured G0 map. The measured D28 folds and previously exposed historical cohorts use their original clouds, cluster memberships, Sacrum evidence and candidate pools.

**Decision.** Retain R2/G0. Local maps recover some complementary
assignments with little damage, and the measured D28 oracle falls
below the matched whole-map oracle. The training gate fails for both
representations.

## 1. Measure feasible local repair

`stage1_landmark_v137_run` seals locally repaired maps before computing their qualified point utility.

**Criterion.** Authorize a local ranker if a structurally valid repair pool adds at least 171/34,023 correct points over the matched whole-map pool, unrestricted or at the same 1% aggregate damage budget, with gains on at least two anatomies.

### 1.1 Method

For each contiguous interval of one or two lumbar levels, replace the G0 labels in the interval with labels from a single sealed donor. A separate width-three extension uses the same checks. Allow two variants for a G0 cluster in the interval that is missing from the donor. Retain its baseline assignment or make it unresolved. Check both old and new levels of each changed cluster. Reject a donor when an existing assignment crosses the edit boundary. Deduplicate exact full-map signatures and keep the exact baseline as a no-repair option. For an accepted interval \(I\), each cluster with a
nonzero baseline or donor level outside \(I\) keeps its baseline label. Both nonzero endpoints of every changed label belong to \(I\).
A composed map uses the disjoint union of these edits and repeats the structural checks.

Use reliability-weighted cluster correspondences. Reject a dominant nonzero donor shift on at least two shared reliable levels at 75% agreement. Reuse the V13.6 strong within-track order check with 0.70 reliability and 0.55 spacing fractions. Require ordered group centers and spacing between occupied groups of 0.25 to 2.30 times fitted spacing per lumbar level. Widely separated same-track clusters at one level are incompatible beyond 0.90 fitted spacing when both have reliability at least 0.70. Reuse the measured Sacrum anchor and V13.6 standardized residual limit of 5.5 on the repaired map. Soft geometric and neighboring-level compatibility guide proposal scoring. A baseline has no structural change when no edit is applied.

Run the archived `local_repairs()` function with its two identical unaffected groups, one- or two-level interval and original hybrid limit. Use the same measured donor pool and feasibility checks for L1 and score it using the archived whole-map `ranked_pool` verifier. This replay isolates the historical repair rule on the new study inputs.

In the raw comparison, start at the raw G0 winner and use raw donors. In the emitted comparison, start at exact emitted G0 and use the archive's matched cautiously propagated donors. Splicing never runs propagation over unaffected clusters. Add the emitted G0 no-op to every emitted comparison. Optimize the preservation-constrained Oracle exactly with one full map per parent and the floor of 1% of the original correct points as a shared integer budget. For each anatomy choose one complete map and maximize the sum of its
correct points subject to the stated sum-of-damage bound. Count
improvements and damage against the matching baseline on the original
qualified vertices. Evaluate two disjoint intervals only after useful single edits are observed, and validate the complete stitched map again.

### 1.2 Setup

| Item | Value |
| --- | --- |
| Base | `997b352a78b8179913d573e9d52bb23e9f64d253` |
| Source artifacts | `stage1-model-b-v13-{4b,5a,6,6b}-20261208` under the SonoGym artifacts root |
| New output | `stage1-model-b-v13-7-20261208` |
| D28 | Four original outer folds, seven held anatomies each |
| Slurm | Single `54655148`, single Oracle `54655352`, composed `54655778`, locked finish `54655810` |
| Runtime | `cssalt-sonogym-runtime/envs/sonogym` with pinned stage1 Python modules, `anest-dept` |
| Protocol and commands | [Reproduce V13.7](../../experiments/multi_anatomy/stage1_model_b_v13_7/REPRODUCE.md) |

All 28 D28 parents and both representations are scored with 34,023 qualified target points each. Original vertex ordering and Perfect Oracle mask arrays are checked before comparisons.

### 1.3 Results

**Verdict: the training gate fails on R2 and JH.** Both
unrestricted and 1%-constrained optima have the same correct counts.

| Representation and stage | Perfect | Whole set | Historical local | One interval | One interval, up to 3 levels | Up to two intervals |
| --- | --- | --- | --- | --- | --- | --- |
| R2 raw | 33,254 | 30,127 | 28,205 | 28,795 | 28,807 | 28,868 |
| R2 emitted | 33,254 | 30,261 | 28,469 | 28,816 | 28,830 | 28,890 |
| JH raw | 33,300 | 31,359 | 27,198 | 27,824 | 27,831 | 27,986 |
| JH emitted | 33,300 | 31,387 | 27,469 | 27,825 | 27,832 | 27,849 |

Counts are correct points out of 34,023. The R2 emitted two-interval
Oracle gains 532 points over L0 with two damaged correct labels, and
falls 1,371 points below the whole-map Oracle with 25 damaged labels.
JH gains 914 points over L0 with zero damage and falls 3,538 points
below its whole-map Oracle with 18 damaged labels. The shared
budgets are 283 R2 and 269 JH points. Neither budget binds at these
optima. The one-interval emitted Oracle beats unrestricted
whole-map selection on four anatomies in each representation.
This establishes some complementary local evidence.

R2 single repair feasibility improves on 13 anatomies relative to G0.
JH improves on 18. These gains justify measuring two-interval
composition. Cross-interval ownership conflicts are the most frequent
rejection in both representations. R2 `s1029` reaches 135/561 after
two edits versus 538/561 from a whole donor, and `s1391` reaches
82/885 versus 884/885. Relative partitions on R2 `s1123` and
`s1373` still have no correct admissible absolute map. The archived
anchor residual and absent measured anchor diagnoses respectively
still apply.

### 1.4 Reading it

- Candidate-Pool Oracles use reference correctness only after actor proposal sealing. The Oracle selects whole feasible maps or whole feasible repairs.
- The width-three extension and two-edit Oracle have independent map inventories.
- A structurally unavailable absolute start cannot be introduced by any of these edits.

### 1.5 Files

| File | Contents |
| --- | --- |
| `single_gate.json`, `gate.json` | Unrestricted and constrained Oracle decisions with exact map choices |
| `fold-*/actor` | Actual repair maps, donor levels, interval closure, support and rejection evidence |
| `fold-*/evaluator` | References and resulting level transitions at original vertex indices |

## 2. Select an actor policy on D28

L0 copies emitted G0. L1 is the replayed historical local verifier. L2 uses a fixed local score with a no-repair action. L3 and L4 are conditional measured-only statistical arms for net utility and calibrated gain-versus-damage acceptance.

**Criterion.** Improve both point-micro and anatomy-macro accuracy, stay at or below 1% damage to correct G0 labels, preserve strict and high-coverage recovery, and add no catastrophic errors, complete abstentions or shifts. Engineering targets are 80% overall, 90% assigned-only, 80% correct eligible L5 and at most 10% systematic shifts.

### 2.1 Method

Compute repair deltas in same-level compatibility, adjacent conflict, family-capped votes, within-track agreement and local and boundary spacing. Add the shared unchanged support fraction, absolute-anchor support, reliability-weighted changed, removed and added support, and the donor vote change. The fixed L2 decision compares a positive weighted sum in `deterministic()` against no repair and requires a boundary score of at least 0.40. Reference labels and anatomy IDs are absent from the score.

The conditional statistical implementation uses a parent-balanced linear model fit to measured normalized net benefit, correct gains and correct damage. It considers 0.05 and 0.50 ridge penalties on archived grouped inner partitions. No-repair remains an explicit action. If authorized, L4 calibrates minimum net gain, maximum damage and boundary consistency with the protocol's inner grid. The outer folds retain their original seven held parents throughout.

### 2.2 Setup

| Item | Value |
| --- | --- |
| Held predictions | `fold-0` through `fold-3` |
| Existing inner split | Three groups of 14 fitting and seven held parents per outer fold |
| Uncertainty | 10,000 paired anatomy-bootstrap draws, seed 6137 |
| Exact maps | Baseline and each tested method in evaluator transition NPZ |

### 2.3 Results

**Verdict: retain L0 on R2 and JH.** R2 L2 reaches 28,408/34,023
(83.50%) versus 28,358/34,023 (83.35%) for G0. The difference is
+0.15 percentage points with a paired 95% interval of −0.28 to +0.74.
Two of 24 accepted edits improve correctness. They contribute 87
new correct points against 37 previously correct points lost. No
unaffected label changes. The systematic-shift rate remains 3/27.
L1 loses 72 correct points and two strict structures.

JH L1 gains 212 points over L0, reaching 27,147/34,023 (79.79%),
with paired 95% interval −0.84 to +2.06 percentage points. JH L2
gains 68 points, with only five of 25 accepted edits beneficial.
Neither method clears the engineering thresholds.

The emitted R2 error accounting separates 769 points unavailable
under frozen membership, 2,993 further points absent from the
whole-map Oracle, 1,371 points between whole-map and two-interval
optima, and 482 points between the two-interval Oracle and L2.
Within the one-interval search actually available to L2, the
remaining recognition gap is 408 points. These are differences
between measured ceilings and actor counts. They do not identify
unique causal contributions of anchoring, association and ranking.
The gate did not authorize training L3 or L4.

### 2.4 Reading it

- A local verifier can improve a repair while the best available whole map has much higher utility on a different anatomy.
- Improvement and preservation of cluster labels are measured on the exact original vertex indices.

### 2.5 Files

| File | Contents |
| --- | --- |
| `selection.json` | Frozen representation policy, training decision and development summary |
| `summary.json`, `per_anatomy.csv` | Numeric tables and diagnostic proposal records |
| `regression.txt` | Landmark regression results |

## 3. Evaluate historical cases and measured review maps

`stage1_landmark_v137_train historical` freezes development decisions before generating and evaluating four calibration and twelve retrospective cases. The review pairs show exact measured clouds, baseline numbering, accepted edits and evaluator-only Oracle overlays.

**Criterion.** Reproduce the frozen R2 historical baseline and quantify correct labels gained or damaged, including the caudal segment of s1233. Preserve the protected-data boundary.

### 3.1 Method

Use the sealed V13.6-B historical candidate pools. R2 uses the exact archived head. JH uses the previously frozen diagnostic ensemble from four archived outer heads because an exact archived all-D28 JH head is unavailable. Report 14 focused review cases across development and retrospective cohorts. Green highlights preserved baseline assignments and orange highlights changed clusters. The evaluator page adds qualified references and the local-repair and Perfect Oracle.

### 3.2 Setup

| Item | Value |
| --- | --- |
| Calibration | Four already exposed anatomies and 6,268 qualified points |
| Retrospective | Twelve already exposed anatomies and 14,083 qualified points |
| Review | `MODEL_B_V13_7_REVIEW.zip` with separate actor and evaluator indexes |

### 3.3 Results

**Verdict: preserve G0 and keep the historical local improvements
as diagnostics.** R2 L2 matches G0 on calibration at 6,014/6,268
correct. On the twelve retrospective anatomies it gains 14 points
net (11,647/14,083), with 88.3% assigned-only accuracy, 9/12 correct
L5 starts and 196/239 strict structures. R2 G0 remains the locked
method. Its retrospective total is 11,633/14,083. The protected
split was outside the evaluation.

- **s1233.** The best single replacement is L2–L3. Remove clusters
  30 and 60 from L2, add 56 at L2, move 76 from L3 to L2 and add 78
  at L3. This yields 998/1,443 correct, gains 125, and damages five.
  The L4–L3 center gap is 1.06 times fitted spacing and the anchor
  residual is −1.10 standardized units. The width-three and the
  L1 plus L2–L3 possibilities each reach 1,031/1,443. All these
  optima preserve 292 correct L4 points and 276 correct L5 points.
  The full five-cluster L3 donor remains outside the feasible local
  pool. The stronger donor moves cluster 92 from L4 to L3, which
  crosses the boundary even if the edit is expanded to L1–L3.
  The deterministic verifier picks an L1–L2 edit with zero net
  correct gain and leaves the case at 878/1,443.
- **s1372.** The best feasible repair and L2 add clusters 13 and
  103 at L5, reaching 99/1,168, with 13 new correct points and
  zero damage. The propagated whole-map Oracle reaches 852/1,168.
  G0 places clusters 91, 97 and 99 at L4. Moving them to L3 from
  the available donors also entails changes across the cranial
  and caudal boundaries. For example, a L2–L4 splice has remaining
  crossings at both L1 and L5. No tested repair resolves this
  broader disagreement. The complete clean four-cluster L3
  donor remains absent.
- **Preservation.** Among the eight requested successful R2
  retrospective cases, L2 preserves all correct labels except
  for one point on s0963. It adds two correct points on s1287.
  The selected L0 configuration preserves the complete G0 map.

The 314 landmark regression tests pass. Original-index before-and-after
transition files are available for each scored anatomy. The diagnostic
Oracle transition exports for s1233 and s1372 remain evaluator-only.

### 3.4 Reading it

- Historical performance is development-exposed.
- Phase 1 remains open with R2/H0 as the retained scientific reference and clinical validation `NOT_ESTABLISHED`.

### 3.5 Files

| File | Contents |
| --- | --- |
| `historical/*/actor`, `historical/*/evaluator` | Sealed maps and exact original-index point transitions |
| `review/actor/index_actor.html`, `review/evaluator/index.html` | Paired actor and evaluator maps |
| `SHA256SUMS` | Package file inventory |

[Per-anatomy results](PHASE1_MODEL_B_V13_7_PER_ANATOMY.md)

## 4. Numerical tables

### D28 R2

Original cohort 28 anatomies, 34,023 qualified target points. Perfect Oracle 33,254/34,023 (97.7%).

| Arm | Correct / target | Correct / assigned | Coverage | Oracle-conditioned | Strict · 75% | L5 | Systematic shifts | Macro | Worst · median | Below 20% · 50% · 80% · blank | Exact chain | Preservation | Engineering | Paired difference 95% (pp) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| L0 | 28,358/34,023 (83.3%) | 28,358/31,083 (91.2%) | 31,083/34,023 (91.4%) | 28,353/33,254 (85.3%) | 443/526 · 427/526 | 23/28 (82.1%) | 3/27 (11.1%) | 80.8% | 0.0% · 97.4% | 4 · 4 · 6 · 1 | 22/28 | True | False | +0.0 to +0.0 |
| L1 | 28,286/34,023 (83.1%) | 28,286/31,064 (91.1%) | 31,064/34,023 (91.3%) | 28,284/33,254 (85.1%) | 441/526 · 426/526 | 23/28 (82.1%) | 3/27 (11.1%) | 80.5% | 0.0% · 97.3% | 4 · 4 · 6 · 1 | 21/28 | False | False | -0.7 to +0.2 |
| L2 | 28,408/34,023 (83.5%) | 28,408/31,102 (91.3%) | 31,102/34,023 (91.4%) | 28,405/33,254 (85.4%) | 443/526 · 427/526 | 23/28 (82.1%) | 3/27 (11.1%) | 80.9% | 0.0% · 97.4% | 4 · 4 · 6 · 1 | 21/28 | True | False | -0.3 to +0.7 |

| Stage | Pool | Different measured maps | Unrestricted correct | Damage | Constrained correct | Damage | Budget | Anatomies improved over whole |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| raw | whole | 1272 | 30127 | 33 | 30127 | 33 | 281 | 0 |
| raw | restricted | 51 | 28205 | 0 | 28205 | 0 | 281 | 0 |
| raw | single | 1217 | 28795 | 2 | 28795 | 2 | 281 | 8 |
| raw | width_three | 535 | 28807 | 3 | 28807 | 3 | 281 | 8 |
| raw | double | 18662 | 28868 | 2 | 28868 | 2 | 281 | 8 |
| emitted | whole | 1272 | 30261 | 25 | 30261 | 25 | 283 | 0 |
| emitted | restricted | 117 | 28469 | 4 | 28469 | 4 | 283 | 0 |
| emitted | single | 603 | 28816 | 2 | 28816 | 2 | 283 | 4 |
| emitted | width_three | 249 | 28830 | 3 | 28830 | 3 | 283 | 4 |
| emitted | double | 4778 | 28890 | 2 | 28890 | 2 | 283 | 7 |

| Arm | Accepted anatomies | No repair | Beneficial among accepted | Newly correct | Correct damaged | New errors | Unassigned recovered | Mean interval width | Gap to single Oracle |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| L1 | 17 | 11 | 1/17 (5.9%) | 30 | 102 | 105 | 0 | 1.12 | 530 |
| L2 | 24 | 4 | 2/24 (8.3%) | 87 | 37 | 0 | 87 | 1.12 | 408 |

Raw proposal dispositions
| Reason | Count |
| --- | --- |
| crosses_interval_boundary | 12360 |
| dominant_donor_shift | 3780 |
| duplicate_map | 3941 |
| duplicate_position | 335 |
| local_or_boundary_spacing | 53 |
| no_change | 2988 |
| within_track_order_or_group_centers | 240 |

Emitted proposal dispositions
| Reason | Count |
| --- | --- |
| crosses_interval_boundary | 11848 |
| dominant_donor_shift | 3456 |
| duplicate_map | 2110 |
| duplicate_position | 365 |
| local_or_boundary_spacing | 22 |
| no_change | 2321 |
| within_track_order_or_group_centers | 110 |

| Damage limit | Point budget | Oracle | Correct | Damage |
| --- | --- | --- | --- | --- |
| 0.00% | 0 | whole | 30161 | 0 |
| 0.00% | 0 | restricted | 28443 | 0 |
| 0.00% | 0 | single | 28794 | 0 |
| 0.00% | 0 | double | 28862 | 0 |
| 0.10% | 28 | whole | 30261 | 25 |
| 0.10% | 28 | restricted | 28469 | 4 |
| 0.10% | 28 | single | 28816 | 2 |
| 0.10% | 28 | double | 28890 | 2 |
| 0.25% | 70 | whole | 30261 | 25 |
| 0.25% | 70 | restricted | 28469 | 4 |
| 0.25% | 70 | single | 28816 | 2 |
| 0.25% | 70 | double | 28890 | 2 |
| 0.50% | 141 | whole | 30261 | 25 |
| 0.50% | 141 | restricted | 28469 | 4 |
| 0.50% | 141 | single | 28816 | 2 |
| 0.50% | 141 | double | 28890 | 2 |
| 1.00% | 283 | whole | 30261 | 25 |
| 1.00% | 283 | restricted | 28469 | 4 |
| 1.00% | 283 | single | 28816 | 2 |
| 1.00% | 283 | double | 28890 | 2 |

### D28 JH

Original cohort 28 anatomies, 34,023 qualified target points. Perfect Oracle 33,300/34,023 (97.9%).

| Arm | Correct / target | Correct / assigned | Coverage | Oracle-conditioned | Strict · 75% | L5 | Systematic shifts | Macro | Worst · median | Below 20% · 50% · 80% · blank | Exact chain | Preservation | Engineering | Paired difference 95% (pp) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| L0 | 26,935/34,023 (79.2%) | 26,935/31,484 (85.6%) | 31,484/34,023 (92.5%) | 26,920/33,300 (80.8%) | 432/526 · 408/526 | 23/28 (82.1%) | 3/28 (10.7%) | 81.0% | 0.0% · 94.9% | 3 · 3 · 6 · 0 | 21/28 | True | False | +0.0 to +0.0 |
| L1 | 27,147/34,023 (79.8%) | 27,147/31,882 (85.1%) | 31,882/34,023 (93.7%) | 27,132/33,300 (81.5%) | 433/526 · 408/526 | 23/28 (82.1%) | 3/28 (10.7%) | 81.4% | 0.0% · 97.1% | 3 · 3 · 6 · 0 | 20/28 | True | False | -0.8 to +2.1 |
| L2 | 27,003/34,023 (79.4%) | 27,003/31,636 (85.4%) | 31,636/34,023 (93.0%) | 26,988/33,300 (81.0%) | 433/526 · 410/526 | 23/28 (82.1%) | 3/28 (10.7%) | 81.1% | 0.0% · 94.9% | 3 · 3 · 6 · 0 | 21/28 | True | False | -1.0 to +1.4 |

| Stage | Pool | Different measured maps | Unrestricted correct | Damage | Constrained correct | Damage | Budget | Anatomies improved over whole |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| raw | whole | 1187 | 31359 | 23 | 31359 | 23 | 267 | 0 |
| raw | restricted | 103 | 27198 | 19 | 27198 | 19 | 267 | 1 |
| raw | single | 1170 | 27824 | 0 | 27824 | 0 | 267 | 8 |
| raw | width_three | 490 | 27831 | 0 | 27831 | 0 | 267 | 9 |
| raw | double | 18483 | 27986 | 0 | 27986 | 0 | 267 | 10 |
| emitted | whole | 1187 | 31387 | 18 | 31387 | 18 | 269 | 0 |
| emitted | restricted | 138 | 27469 | 4 | 27469 | 4 | 269 | 2 |
| emitted | single | 604 | 27825 | 0 | 27825 | 0 | 269 | 4 |
| emitted | width_three | 213 | 27832 | 0 | 27832 | 0 | 269 | 5 |
| emitted | double | 4856 | 27849 | 0 | 27849 | 0 | 269 | 5 |

| Arm | Accepted anatomies | No repair | Beneficial among accepted | Newly correct | Correct damaged | New errors | Unassigned recovered | Mean interval width | Gap to single Oracle |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| L1 | 18 | 10 | 9/18 (50.0%) | 477 | 265 | 186 | 477 | 1.33 | 678 |
| L2 | 25 | 3 | 5/25 (20.0%) | 320 | 252 | 84 | 320 | 1.08 | 822 |

Raw proposal dispositions
| Reason | Count |
| --- | --- |
| crosses_interval_boundary | 10248 |
| dominant_donor_shift | 3526 |
| duplicate_map | 4403 |
| duplicate_position | 382 |
| local_or_boundary_spacing | 138 |
| no_change | 3504 |
| within_track_order_or_group_centers | 106 |

Emitted proposal dispositions
| Reason | Count |
| --- | --- |
| crosses_interval_boundary | 9358 |
| dominant_donor_shift | 3456 |
| duplicate_map | 2750 |
| duplicate_position | 404 |
| local_or_boundary_spacing | 97 |
| no_change | 2768 |
| within_track_order_or_group_centers | 69 |

| Damage limit | Point budget | Oracle | Correct | Damage |
| --- | --- | --- | --- | --- |
| 0.00% | 0 | whole | 29531 | 0 |
| 0.00% | 0 | restricted | 27394 | 0 |
| 0.00% | 0 | single | 27825 | 0 |
| 0.00% | 0 | double | 27849 | 0 |
| 0.10% | 26 | whole | 31387 | 18 |
| 0.10% | 26 | restricted | 27469 | 4 |
| 0.10% | 26 | single | 27825 | 0 |
| 0.10% | 26 | double | 27849 | 0 |
| 0.25% | 67 | whole | 31387 | 18 |
| 0.25% | 67 | restricted | 27469 | 4 |
| 0.25% | 67 | single | 27825 | 0 |
| 0.25% | 67 | double | 27849 | 0 |
| 0.50% | 134 | whole | 31387 | 18 |
| 0.50% | 134 | restricted | 27469 | 4 |
| 0.50% | 134 | single | 27825 | 0 |
| 0.50% | 134 | double | 27849 | 0 |
| 1.00% | 269 | whole | 31387 | 18 |
| 1.00% | 269 | restricted | 27469 | 4 |
| 1.00% | 269 | single | 27825 | 0 |
| 1.00% | 269 | double | 27849 | 0 |

### calibration R2

Original cohort 4 anatomies, 6,268 qualified target points. Perfect Oracle 6,092/6,268 (97.2%).

| Arm | Correct / target | Correct / assigned | Coverage | Oracle-conditioned | Strict · 75% | L5 | Systematic shifts | Macro | Worst · median | Below 20% · 50% · 80% · blank | Exact chain | Preservation | Engineering | Paired difference 95% (pp) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| L0 | 6,014/6,268 (95.9%) | 6,014/6,063 (99.2%) | 6,063/6,268 (96.7%) | 6,013/6,092 (98.7%) | 83/84 · 79/84 | 4/4 (100.0%) | 0/4 (0.0%) | 95.9% | 89.5% · 97.7% | 0 · 0 · 0 · 0 | 4/4 | True | True | +0.0 to +0.0 |
| L1 | 5,998/6,268 (95.7%) | 5,998/6,047 (99.2%) | 6,047/6,268 (96.5%) | 5,997/6,092 (98.4%) | 82/84 · 78/84 | 4/4 (100.0%) | 0/4 (0.0%) | 95.6% | 89.5% · 97.1% | 0 · 0 · 0 · 0 | 4/4 | False | True | -0.9 to +0.0 |
| L2 | 6,014/6,268 (95.9%) | 6,014/6,061 (99.2%) | 6,061/6,268 (96.7%) | 6,013/6,092 (98.7%) | 83/84 · 79/84 | 4/4 (100.0%) | 0/4 (0.0%) | 95.9% | 89.5% · 97.7% | 0 · 0 · 0 · 0 | 4/4 | True | True | +0.0 to +0.0 |

| Stage | Pool | Different measured maps | Unrestricted correct | Damage | Constrained correct | Damage | Budget | Anatomies improved over whole |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| raw | whole | 208 | 6014 | 0 | 6014 | 0 | 60 | 0 |
| raw | restricted | 4 | 6014 | 0 | 6014 | 0 | 60 | 0 |
| raw | single | 223 | 6015 | 0 | 6015 | 0 | 60 | 1 |
| raw | width_three | 106 | 6015 | 0 | 6015 | 0 | 60 | 1 |
| raw | double | 3527 | 6015 | 0 | 6015 | 0 | 60 | 1 |
| emitted | whole | 208 | 6018 | 0 | 6018 | 0 | 60 | 0 |
| emitted | restricted | 21 | 6014 | 0 | 6014 | 0 | 60 | 0 |
| emitted | single | 106 | 6019 | 0 | 6019 | 0 | 60 | 1 |
| emitted | width_three | 43 | 6019 | 0 | 6019 | 0 | 60 | 1 |
| emitted | double | 854 | 6019 | 0 | 6019 | 0 | 60 | 1 |

| Arm | Accepted anatomies | No repair | Beneficial among accepted | Newly correct | Correct damaged | New errors | Unassigned recovered | Mean interval width | Gap to single Oracle |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| L1 | 4 | 0 | 0/4 (0.0%) | 0 | 16 | 0 | 0 | 1.25 | 21 |
| L2 | 4 | 0 | 0/4 (0.0%) | 0 | 0 | 0 | 0 | 1.00 | 5 |

Raw proposal dispositions
| Reason | Count |
| --- | --- |
| crosses_interval_boundary | 2172 |
| dominant_donor_shift | 411 |
| duplicate_map | 781 |
| duplicate_position | 14 |
| no_change | 625 |
| within_track_order_or_group_centers | 2 |

Emitted proposal dispositions
| Reason | Count |
| --- | --- |
| crosses_interval_boundary | 2010 |
| dominant_donor_shift | 409 |
| duplicate_map | 489 |
| duplicate_position | 17 |
| no_change | 336 |
| within_track_order_or_group_centers | 2 |

### calibration JH

Original cohort 4 anatomies, 6,268 qualified target points. Perfect Oracle 6,099/6,268 (97.3%).

| Arm | Correct / target | Correct / assigned | Coverage | Oracle-conditioned | Strict · 75% | L5 | Systematic shifts | Macro | Worst · median | Below 20% · 50% · 80% · blank | Exact chain | Preservation | Engineering | Paired difference 95% (pp) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| L0 | 6,047/6,268 (96.5%) | 6,047/6,121 (98.8%) | 6,121/6,268 (97.7%) | 6,041/6,099 (99.0%) | 79/84 · 74/84 | 4/4 (100.0%) | 0/4 (0.0%) | 96.2% | 93.5% · 96.0% | 0 · 0 · 0 · 0 | 4/4 | True | True | +0.0 to +0.0 |
| L1 | 6,024/6,268 (96.1%) | 6,024/6,138 (98.1%) | 6,138/6,268 (97.9%) | 6,018/6,099 (98.7%) | 78/84 · 73/84 | 4/4 (100.0%) | 0/4 (0.0%) | 95.9% | 93.0% · 95.8% | 0 · 0 · 0 · 0 | 3/4 | False | True | -1.0 to +0.3 |
| L2 | 5,907/6,268 (94.2%) | 5,907/5,981 (98.8%) | 5,981/6,268 (95.4%) | 5,901/6,099 (96.8%) | 77/84 · 72/84 | 4/4 (100.0%) | 0/4 (0.0%) | 94.1% | 92.1% · 92.9% | 0 · 0 · 0 · 0 | 4/4 | False | True | -5.4 to +0.0 |

| Stage | Pool | Different measured maps | Unrestricted correct | Damage | Constrained correct | Damage | Budget | Anatomies improved over whole |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| raw | whole | 211 | 6056 | 0 | 6056 | 0 | 60 | 0 |
| raw | restricted | 18 | 6055 | 0 | 6055 | 0 | 60 | 0 |
| raw | single | 187 | 6055 | 0 | 6055 | 0 | 60 | 0 |
| raw | width_three | 110 | 6056 | 0 | 6056 | 0 | 60 | 0 |
| raw | double | 2181 | 6056 | 0 | 6056 | 0 | 60 | 0 |
| emitted | whole | 211 | 6056 | 0 | 6056 | 0 | 60 | 0 |
| emitted | restricted | 27 | 6055 | 0 | 6055 | 0 | 60 | 0 |
| emitted | single | 66 | 6055 | 0 | 6055 | 0 | 60 | 0 |
| emitted | width_three | 20 | 6056 | 0 | 6056 | 0 | 60 | 0 |
| emitted | double | 385 | 6056 | 0 | 6056 | 0 | 60 | 0 |

| Arm | Accepted anatomies | No repair | Beneficial among accepted | Newly correct | Correct damaged | New errors | Unassigned recovered | Mean interval width | Gap to single Oracle |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| L1 | 4 | 0 | 1/4 (25.0%) | 8 | 31 | 40 | 8 | 1.75 | 31 |
| L2 | 4 | 0 | 0/4 (0.0%) | 0 | 140 | 0 | 0 | 1.25 | 148 |

Raw proposal dispositions
| Reason | Count |
| --- | --- |
| crosses_interval_boundary | 1454 |
| dominant_donor_shift | 721 |
| duplicate_map | 760 |
| duplicate_position | 109 |
| local_or_boundary_spacing | 5 |
| no_change | 708 |
| within_track_order_or_group_centers | 5 |

Emitted proposal dispositions
| Reason | Count |
| --- | --- |
| crosses_interval_boundary | 1310 |
| dominant_donor_shift | 685 |
| duplicate_map | 268 |
| duplicate_position | 113 |
| local_or_boundary_spacing | 5 |
| no_change | 368 |
| within_track_order_or_group_centers | 6 |

### retrospective R2

Original cohort 12 anatomies, 14,083 qualified target points. Perfect Oracle 13,241/14,083 (94.0%).

| Arm | Correct / target | Correct / assigned | Coverage | Oracle-conditioned | Strict · 75% | L5 | Systematic shifts | Macro | Worst · median | Below 20% · 50% · 80% · blank | Exact chain | Preservation | Engineering | Paired difference 95% (pp) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| L0 | 11,633/14,083 (82.6%) | 11,633/13,107 (88.8%) | 13,107/14,083 (93.1%) | 11,592/13,241 (87.5%) | 195/239 · 181/239 | 9/12 (75.0%) | 0/12 (0.0%) | 81.9% | 7.4% · 96.2% | 1 · 1 · 4 · 0 | 8/12 | True | False | +0.0 to +0.0 |
| L1 | 11,565/14,083 (82.1%) | 11,565/13,108 (88.2%) | 13,108/14,083 (93.1%) | 11,524/13,241 (87.0%) | 194/239 · 180/239 | 9/12 (75.0%) | 0/12 (0.0%) | 81.3% | 7.4% · 96.2% | 1 · 1 · 4 · 0 | 8/12 | False | False | -1.6 to +0.1 |
| L2 | 11,647/14,083 (82.7%) | 11,647/13,191 (88.3%) | 13,191/14,083 (93.7%) | 11,607/13,241 (87.7%) | 196/239 · 182/239 | 9/12 (75.0%) | 0/12 (0.0%) | 82.0% | 8.5% · 96.2% | 1 · 1 · 4 · 0 | 8/12 | True | False | -0.0 to +0.3 |

| Stage | Pool | Different measured maps | Unrestricted correct | Damage | Constrained correct | Damage | Budget | Anatomies improved over whole |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| raw | whole | 590 | 12641 | 170 | 12466 | 92 | 115 | 0 |
| raw | restricted | 17 | 11526 | 0 | 11526 | 0 | 115 | 0 |
| raw | single | 852 | 11953 | 21 | 11953 | 21 | 115 | 4 |
| raw | width_three | 412 | 12002 | 21 | 12002 | 21 | 115 | 5 |
| raw | double | 22293 | 12011 | 21 | 12011 | 21 | 115 | 5 |
| emitted | whole | 590 | 12787 | 201 | 12586 | 91 | 116 | 0 |
| emitted | restricted | 76 | 11642 | 0 | 11642 | 0 | 116 | 0 |
| emitted | single | 435 | 11867 | 21 | 11867 | 21 | 116 | 3 |
| emitted | width_three | 194 | 11901 | 21 | 11901 | 21 | 116 | 3 |
| emitted | double | 6104 | 11908 | 21 | 11908 | 21 | 116 | 3 |

| Arm | Accepted anatomies | No repair | Beneficial among accepted | Newly correct | Correct damaged | New errors | Unassigned recovered | Mean interval width | Gap to single Oracle |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| L1 | 8 | 4 | 1/8 (12.5%) | 3 | 71 | 69 | 3 | 1.38 | 302 |
| L2 | 12 | 0 | 2/12 (16.7%) | 15 | 1 | 75 | 15 | 1.17 | 220 |

Raw proposal dispositions
| Reason | Count |
| --- | --- |
| crosses_interval_boundary | 6224 |
| dominant_donor_shift | 995 |
| duplicate_map | 2820 |
| duplicate_position | 104 |
| local_or_boundary_spacing | 37 |
| no_change | 1163 |
| within_track_order_or_group_centers | 100 |

Emitted proposal dispositions
| Reason | Count |
| --- | --- |
| crosses_interval_boundary | 5988 |
| dominant_donor_shift | 907 |
| duplicate_map | 1363 |
| duplicate_position | 121 |
| local_or_boundary_spacing | 16 |
| no_change | 891 |
| within_track_order_or_group_centers | 38 |

### retrospective JH

Original cohort 12 anatomies, 14,083 qualified target points. Perfect Oracle 13,398/14,083 (95.1%).

| Arm | Correct / target | Correct / assigned | Coverage | Oracle-conditioned | Strict · 75% | L5 | Systematic shifts | Macro | Worst · median | Below 20% · 50% · 80% · blank | Exact chain | Preservation | Engineering | Paired difference 95% (pp) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| L0 | 11,780/14,083 (83.6%) | 11,780/13,327 (88.4%) | 13,327/14,083 (94.6%) | 11,745/13,398 (87.7%) | 190/239 · 180/239 | 10/12 (83.3%) | 0/12 (0.0%) | 83.5% | 5.9% · 96.5% | 1 · 1 · 3 · 0 | 9/12 | True | False | +0.0 to +0.0 |
| L1 | 11,709/14,083 (83.1%) | 11,709/13,261 (88.3%) | 13,261/14,083 (94.2%) | 11,675/13,398 (87.1%) | 189/239 · 179/239 | 10/12 (83.3%) | 0/12 (0.0%) | 82.8% | 6.0% · 96.5% | 1 · 1 · 4 · 0 | 9/12 | False | False | -1.8 to +0.1 |
| L2 | 11,783/14,083 (83.7%) | 11,783/13,311 (88.5%) | 13,311/14,083 (94.5%) | 11,749/13,398 (87.7%) | 190/239 · 180/239 | 10/12 (83.3%) | 0/12 (0.0%) | 83.5% | 6.0% · 96.5% | 1 · 1 · 3 · 0 | 9/12 | True | False | -0.0 to +0.1 |

| Stage | Pool | Different measured maps | Unrestricted correct | Damage | Constrained correct | Damage | Budget | Anatomies improved over whole |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| raw | whole | 536 | 12482 | 101 | 12482 | 101 | 115 | 0 |
| raw | restricted | 43 | 11615 | 1 | 11615 | 1 | 115 | 0 |
| raw | single | 482 | 11980 | 5 | 11980 | 5 | 115 | 1 |
| raw | width_three | 219 | 12056 | 5 | 12056 | 5 | 115 | 1 |
| raw | double | 6040 | 12078 | 5 | 12078 | 5 | 115 | 1 |
| emitted | whole | 536 | 12588 | 266 | 12528 | 71 | 117 | 0 |
| emitted | restricted | 64 | 11812 | 0 | 11812 | 0 | 117 | 1 |
| emitted | single | 187 | 12090 | 3 | 12090 | 3 | 117 | 1 |
| emitted | width_three | 109 | 12160 | 3 | 12160 | 3 | 117 | 2 |
| emitted | double | 976 | 12112 | 3 | 12112 | 3 | 117 | 1 |

| Arm | Accepted anatomies | No repair | Beneficial among accepted | Newly correct | Correct damaged | New errors | Unassigned recovered | Mean interval width | Gap to single Oracle |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| L1 | 8 | 4 | 2/8 (25.0%) | 5 | 76 | 8 | 3 | 1.25 | 381 |
| L2 | 12 | 0 | 3/12 (25.0%) | 5 | 2 | 1 | 3 | 1.08 | 307 |

Raw proposal dispositions
| Reason | Count |
| --- | --- |
| crosses_interval_boundary | 5098 |
| dominant_donor_shift | 1515 |
| duplicate_map | 1935 |
| duplicate_position | 303 |
| local_or_boundary_spacing | 6 |
| no_change | 1584 |
| within_track_order_or_group_centers | 11 |

Emitted proposal dispositions
| Reason | Count |
| --- | --- |
| crosses_interval_boundary | 5014 |
| dominant_donor_shift | 1307 |
| duplicate_map | 993 |
| duplicate_position | 278 |
| local_or_boundary_spacing | 2 |
| no_change | 1350 |
| within_track_order_or_group_centers | 24 |
