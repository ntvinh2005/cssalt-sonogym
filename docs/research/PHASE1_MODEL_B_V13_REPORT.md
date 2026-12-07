# Model B V13 — Sacrum-Anchored Rule-Based Vertebral Labeling

V13 tests whether observed measured TP and SAP instances can jointly
support lumbar numbering. It compares three frozen point-cloud
representations and the V12 R2 graph output under the same rules.

## Result

**The measured clusters support relative anatomical ordering, and
the tested sacral anchor is insufficient for dependable absolute
numbering. Retain G0 as the established clustering reference without
freezing the clustering module for a completed Phase 1 workflow.**

The calibration-selected research comparator `R2/C1` achieved
3,015/48,624 (6.2%) total lumbar-owner accuracy and
3,015/3,396 (88.8%) assigned-only accuracy across
12 development-exposed anatomies. It correctly identified the L5
start in **1/12** and produced an exact observed
chain in **1/12**. No method met the calibration
guards. Replacing the observed sacral edge offline increased the
number of correctly numbered strict matches from 21/239 to 148/239.
This intervention isolates a substantial anchor limitation.
The result requires independent confirmation before Phase 1 acceptance.

## 1. Source verification — do arm totals agree with the measured memberships?

`workflows.multi_anatomy.stage1_landmark_v13_data` checks the sealed
releases and repeats scoring with the existing V8 evaluator.

**Criterion.** Preserve source geometry, measured indices, class and
instance memberships. Reconcile the per-anatomy counts without
changing any reference definition or aggregate denominator.

### 1.1 Method

- Verify V10.1 roles and the V11.1 actor/model seals. Verify the
  V12 targeted J-Hard checkpoint, affinity checkpoint, calibration
  predictions and retrospective prediction freeze against SHA-256.
- Use the 16 original D16 fitting anatomies to estimate spacing.
  Fitting geometrical diagnostics use archived A0 and J0. J-Hard
  and R2 are available as frozen maps on all four calibration and
  twelve retrospective cases. The latter have development exposure.
- Use explicit arm names to read all per-case V12 counts. Report
  values in the calibration header order. Independently recompute
  A0, J0, JH and R2 at 50% and 75% coverage, and check that per-class
  counts sum to the sealed aggregate.

### 1.2 Setup

| Item | Value |
| --- | --- |
| Base commit | `1d1be608b0b44d10729a3a9c4af76466bdff8922` |
| Frozen V12 input | `/blue/lampotan/share/vinhnguyen1/cssalt-sonogym/artifacts/stage1-model-b-v12-20261207/with-target` |
| Fitting and calibration measurements | `/blue/lampotan/share/vinhnguyen1/cssalt-sonogym/artifacts/stage1-model-b-v10-1-20261207` |
| Retrospective measurements | `/blue/lampotan/share/vinhnguyen1/cssalt-sonogym/artifacts/stage1-model-b-v11-1-20261207` |
| Output | `/blue/lampotan/share/vinhnguyen1/cssalt-sonogym/artifacts/stage1-model-b-v13-20261207` |

```bash
project=/blue/lampotan/share/vinhnguyen1/cssalt-sonogym
runtime="$project-runtime"
artifacts="$project/artifacts"
out="$artifacts/stage1-model-b-v13-20261207"
cpu=hpg/jobs/multi_anatomy_stage1_cpu.sbatch
args=(--account=anest-dept --qos=anest-dept-b --cpus-per-task=2 --mem=8G --time=00:24:00)
sbatch "${args[@]}" "$cpu" "$runtime" -m workflows.multi_anatomy.stage1_landmark_v13_data fit "$artifacts" "$out"
sbatch "${args[@]}" "$cpu" "$runtime" -m workflows.multi_anatomy.stage1_landmark_v13_data baseline "$artifacts" "$out"
```

### 1.3 Results

**Pass.** All four frozen arms reproduced on calibration and
retrospective data. The V12 per-anatomy retrospective rows had used
their own iteration order with the calibration header. The updated
V12 report uses a shared, checked order. Every independently sealed per-class aggregate also agreed with
its per-anatomy sum. Numerical receipts and published aggregate
tables are unchanged.

| V12 input | Calibration 50% | Calibration 75% | Retrospective 50% | Retrospective 75% |
| --- | --- | --- | --- | --- |
| A0 | 78/84 | 69/84 | 196/239 | 179/239 |
| J0 | 83/84 | 77/84 | 213/239 | 197/239 |
| JH | 79/84 | 74/84 | 211/239 | 198/239 |
| R2 | 83/84 | 79/84 | 217/239 | 200/239 |

### 1.4 Reading it

- R2 has the greatest strict V12 cluster recovery of the four inputs.
- No frozen measurement, checkpoint or instance membership was changed.
- No reserved source or unused confirmation anatomy was opened.

### 1.5 Files

| File | Value |
| --- | --- |
| `source_manifest.json` | SHA-256, source path and allowed roles |
| `v12_reconciled.csv`, `v12_reconciled.md`, `v12_part_totals.json` | Named per-anatomy V12 metrics and aggregate checks |

## 2. Anatomical sequencing — does supplemental evidence resolve numbering?

`stage1_landmark_v13_rules` computes measured cluster descriptors,
robust Sacrum support, independent sequences and alternative starting
identities. `stage1_landmark_v13_run` records and locks calibration
before retrospective labels or Oracle results are computed.

**Criterion.** Require 90% accuracy among assigned qualified lumbar
observations and 80% accuracy over all qualified lumbar observations.
The research targets are provisional. The protocol also requires at
least 80% correct L5 starts on anatomies with observed eligible L5
and at most 10% of anatomies with a systematic shift.

### 2.1 Method

- Use documented public coordinates with cranial direction `-X`,
  lateral `+Y` and posterior `+Z`. Keep complete cluster membership and
  quantiles, density, cohesion, semantic confidence and measured
  lane/frame support. The geometric side output requires a valid
  anchor and a lateral separation of at least 5 mm.
- Reuse V7.1's broad contiguous support-profile search at three
  probability thresholds. Two or more supported profiles may be
  separated by at most 14 mm. Define the edge by the established
  cranial percentile of the broad supported region. Qualified
  measured sacral evidence is a reference surface edge.
- Estimate fitting spacing and family offsets from robust observed
  structure positions. Use relative lattices with a bounded range of
  scale, in order to represent missing positions. Each lattice
  position supports at most one primary cluster per side. Bilateral
  members remain distinct, and plausible duplicates can share a
  level. Long SAP predictions keep their original extent. A long
  cluster with plausible support at multiple positions abstains.
- Align TP and SAP independently by monotone dynamic programming.
  Compare their support, agreement, bilateral evidence and anchor
  consistency. Use the secondary chain to add a supported missing
  position when relative alignment is consistent. Corroborated SP
  evidence can confirm or supply a missing internal position.
- Evaluate C0 ordered counting, C1 TP, C2 SAP, C3 TP plus SAP, and C4
  C3 plus SP, across A0, J0, JH and R2. Compare three predeclared
  starting-hypothesis margins on calibration. The chosen method is
  the highest-ranked eligible one or the best calibration research
  comparator if all fail. Preserve ambiguity rather than forcing
  an absolute label. Include abstentions in the total denominator.
- Number each existing cluster at most once. V8 numbered strict
  and 75%-coverage matches also require part and level compatibility.

### 2.2 Setup

| Item | Value |
| --- | --- |
| Fitting inter-level spacing | 28.84 mm median |
| Fitting observed sacral-edge to L5 gap | 38.46 mm median, 5.57 mm robust scale |
| Fitting longitudinal offsets, TP, SAP and SP | 0.00, +11.22 and −10.93 mm |
| Calibration margin | 1.25, `R2/C1` locked before retrospective numbering |
| Output seal | `selection.json` and `actor_freeze.json` |

```bash
sbatch "${args[@]}" "$cpu" "$runtime" -m workflows.multi_anatomy.stage1_landmark_v13_run select "$artifacts" "$out"
sbatch "${args[@]}" "$cpu" "$runtime" -m workflows.multi_anatomy.stage1_landmark_v13_run evaluate "$artifacts" "$out"
```

### 2.3 Results

**Target not met.** The selected research comparator was `R2/C1`.
The strongest retrospective total score across all registered arms
was the naive J0/C0 at **10,933/48,624 (22.5%)**, with **10,933/26,277
(41.6%)** accuracy among assigned measurements. It serves as an
error analysis comparator and was not the calibration-selected
robust method.

| Input | Rule | Calibration total | Retro total | Retro assigned accuracy | Retro coverage | Numbered V8 strict | Numbered V8 75% | Correct L5 start |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A0 | C0 | 3,843/23,210 (16.6%) | 9,177/48,624 (18.9%) | 9,177/24,765 (37.1%) | 24,765/48,624 (50.9%) | 53/239 | 49/239 | 9/12 |
| A0 | C1 | 0/23,210 (0.0%) | 2,966/48,624 (6.1%) | 2,966/3,371 (88.0%) | 3,371/48,624 (6.9%) | 20/239 | 19/239 | 1/12 |
| A0 | C2 | 0/23,210 (0.0%) | 0/48,624 (0.0%) | 0/0 (undefined) | 0/48,624 (0.0%) | 0/239 | 0/239 | 0/12 |
| A0 | C3 | 0/23,210 (0.0%) | 3,014/48,624 (6.2%) | 3,014/3,424 (88.0%) | 3,424/48,624 (7.0%) | 20/239 | 19/239 | 1/12 |
| A0 | C4 | 0/23,210 (0.0%) | 2,966/48,624 (6.1%) | 2,966/3,371 (88.0%) | 3,371/48,624 (6.9%) | 20/239 | 19/239 | 1/12 |
| J0 | C0 | 4,593/23,210 (19.8%) | 10,933/48,624 (22.5%) | 10,933/26,277 (41.6%) | 26,277/48,624 (54.0%) | 65/239 | 60/239 | 8/12 |
| J0 | C1 | 2,190/23,210 (9.4%) | 2,872/48,624 (5.9%) | 2,872/3,268 (87.9%) | 3,268/48,624 (6.7%) | 20/239 | 20/239 | 1/12 |
| J0 | C2 | 0/23,210 (0.0%) | 0/48,624 (0.0%) | 0/0 (undefined) | 0/48,624 (0.0%) | 0/239 | 0/239 | 0/12 |
| J0 | C3 | 2,063/23,210 (8.9%) | 2,872/48,624 (5.9%) | 2,872/3,268 (87.9%) | 3,268/48,624 (6.7%) | 20/239 | 20/239 | 1/12 |
| J0 | C4 | 2,063/23,210 (8.9%) | 5,159/48,624 (10.6%) | 5,159/6,017 (85.7%) | 6,017/48,624 (12.4%) | 38/239 | 38/239 | 2/12 |
| JH | C0 | 2,896/23,210 (12.5%) | 10,371/48,624 (21.3%) | 10,371/26,693 (38.9%) | 26,693/48,624 (54.9%) | 60/239 | 55/239 | 8/12 |
| JH | C1 | 0/23,210 (0.0%) | 3,106/48,624 (6.4%) | 3,106/3,606 (86.1%) | 3,606/48,624 (7.4%) | 21/239 | 20/239 | 1/12 |
| JH | C2 | 0/23,210 (0.0%) | 0/48,624 (0.0%) | 0/0 (undefined) | 0/48,624 (0.0%) | 0/239 | 0/239 | 0/12 |
| JH | C3 | 0/23,210 (0.0%) | 3,013/48,624 (6.2%) | 3,013/3,488 (86.4%) | 3,488/48,624 (7.2%) | 20/239 | 19/239 | 1/12 |
| JH | C4 | 0/23,210 (0.0%) | 3,013/48,624 (6.2%) | 3,013/3,488 (86.4%) | 3,488/48,624 (7.2%) | 20/239 | 19/239 | 1/12 |
| R2 | C0 | 2,707/23,210 (11.7%) | 4,093/48,624 (8.4%) | 4,093/18,995 (21.5%) | 18,995/48,624 (39.1%) | 26/239 | 21/239 | 7/12 |
| R2 | C1 | 2,447/23,210 (10.5%) | 3,015/48,624 (6.2%) | 3,015/3,396 (88.8%) | 3,396/48,624 (7.0%) | 21/239 | 21/239 | 1/12 |
| R2 | C2 | 0/23,210 (0.0%) | 0/48,624 (0.0%) | 0/0 (undefined) | 0/48,624 (0.0%) | 0/239 | 0/239 | 0/12 |
| R2 | C3 | 2,141/23,210 (9.2%) | 3,005/48,624 (6.2%) | 3,005/3,386 (88.7%) | 3,386/48,624 (7.0%) | 21/239 | 21/239 | 1/12 |
| R2 | C4 | 2,141/23,210 (9.2%) | 3,005/48,624 (6.2%) | 3,005/3,386 (88.7%) | 3,386/48,624 (7.0%) | 21/239 | 21/239 | 1/12 |

#### Retrospective results by anatomy

| Anatomy | R2/C1 correct/all | Coverage | Numbered strict | J0/C0 correct/all |
| --- | --- | --- | --- | --- |
| s0344 | 0/4,995 (0.0%) | 0/4,995 (0.0%) | 0/23 | 3,507/4,995 (70.2%) |
| s0727 | 0/2,927 (0.0%) | 0/2,927 (0.0%) | 0/17 | 131/2,927 (4.5%) |
| s0912 | 3,015/4,562 (66.1%) | 3,396/4,562 (74.4%) | 21/21 | 628/4,562 (13.8%) |
| s0963 | 0/3,985 (0.0%) | 0/3,985 (0.0%) | 0/20 | 926/3,985 (23.2%) |
| s0965 | 0/4,409 (0.0%) | 0/4,409 (0.0%) | 0/22 | 733/4,409 (16.6%) |
| s1233 | 0/4,070 (0.0%) | 0/4,070 (0.0%) | 0/23 | 808/4,070 (19.9%) |
| s1287 | 0/3,325 (0.0%) | 0/3,325 (0.0%) | 0/17 | 605/3,325 (18.2%) |
| s1372 | 0/4,881 (0.0%) | 0/4,881 (0.0%) | 0/19 | 245/4,881 (5.0%) |
| s1383 | 0/5,363 (0.0%) | 0/5,363 (0.0%) | 0/21 | 571/5,363 (10.6%) |
| s1387 | 0/4,340 (0.0%) | 0/4,340 (0.0%) | 0/20 | 876/4,340 (20.2%) |
| s1395 | 0/2,063 (0.0%) | 0/2,063 (0.0%) | 0/17 | 795/2,063 (38.5%) |
| s1404 | 0/3,704 (0.0%) | 0/3,704 (0.0%) | 0/19 | 1,108/3,704 (29.9%) |

#### Retrospective levels for the locked comparator

| Level | Correct over qualified owners | Numbered coverage | Off by one | Off by more |
| --- | --- | --- | --- | --- |
| L1 | 227/5,729 (4.0%) | 284/5,729 (5.0%) | 57 | 0 |
| L2 | 596/8,984 (6.6%) | 733/8,984 (8.2%) | 137 | 0 |
| L3 | 759/10,377 (7.3%) | 796/10,377 (7.7%) | 37 | 0 |
| L4 | 664/10,794 (6.2%) | 814/10,794 (7.5%) | 150 | 0 |
| L5 | 769/12,740 (6.0%) | 769/12,740 (6.0%) | 0 | 0 |

#### Paired across independent anatomy IDs within the exposed cohort

| Contrast | Paired anatomy-macro difference (pp) | 95% bootstrap interval (pp) |
| --- | --- | --- |
| A0/C1-C0 | -14.54 | -26.88 to +1.86 |
| A0/C2-C0 | -19.95 | -27.63 to -13.01 |
| A0/C3-C1 | +0.09 | +0.00 to +0.26 |
| A0/C3-C2 | +5.51 | +0.00 to +16.52 |
| A0/C4-C3 | -0.09 | -0.26 to +0.00 |
| J0-A0/C1 | -0.17 | -0.52 to +0.00 |
| J0/C1-C0 | -17.31 | -31.66 to -1.34 |
| J0/C2-C0 | -22.56 | -33.12 to -14.06 |
| J0/C3-C1 | +0.00 | +0.00 to +0.00 |
| J0/C3-C2 | +5.25 | +0.00 to +15.74 |
| J0/C4-C3 | +5.15 | +0.00 to +15.44 |
| JH-J0/C1 | +0.43 | +0.00 to +1.28 |
| JH/C1-C0 | -14.80 | -26.15 to +0.68 |
| JH/C2-C0 | -20.48 | -26.90 to -14.55 |
| JH/C3-C1 | -0.17 | -0.51 to +0.00 |
| JH/C3-C2 | +5.50 | +0.00 to +16.51 |
| JH/C4-C3 | +0.00 | +0.00 to +0.00 |
| R2-J0/C1 | +0.26 | +0.00 to +0.78 |
| R2/C1-C0 | -3.01 | -10.68 to +9.06 |
| R2/C2-C0 | -8.52 | -11.51 to -5.87 |
| R2/C3-C1 | -0.02 | -0.05 to +0.00 |
| R2/C3-C2 | +5.49 | +0.00 to +16.47 |
| R2/C4-C3 | +0.00 | +0.00 to +0.00 |

### 2.4 Reading it

- Independent SAP abstained on absolute numbering across all twelve
  anatomies, despite observed SAP chain positions in each. TP-only
  identified five eligible vertebral positions on one anatomy for
  each input. TP/SAP fusion recovered no additional absolute level
  beyond the union of the independent chains. No family was wholly
  absent. Both chains failed to establish a number on eleven of
  twelve anatomies.
- C4 gave five more correctly numbered supported levels than C3
  on J0, and added no absolute level on the other representations.
  J0's total score increased from 2,872 to 5,159 and strict numbered
  structures from 20 to 38. The paired anatomy-macro difference was
  +5.15 pp with a 95% interval of 0.00 to +15.44 pp.
- The locked comparator ordered 1,347/1,616
  different-level matched pairs and associated 296/333
  same-level pairs correctly. It combined 10 different-level
  pairs into duplicate positions. On 21/239 numbered strict
  structures, TP contributed 10/112, SAP 6/72 and SP 5/55.
  Relative-level evidence remained observable even when absolute
  identity was unresolved.
- It correctly identified part and level for 1,288/14,083 (9.1%)
  qualified target instance points. Correct part, strict instance
  match and level jointly held for 1,271/14,083 (9.0%).
  Of 48,624 qualified owner points, 45,228 remained unresolved.
  All 381 assigned errors were off by one. The geometric
  side check was 7,274/7,612 (95.6%)
  on the independently qualified bilateral points where side was emitted.
- R2 had the highest V12 cluster recall. J0/C0 had the highest
  observed owner accuracy across all arms, and JH/C4 and R2/C4
  did not surpass selected R2/C1. Among robust arms, J0/C4 achieved
  the highest retrospective total accuracy. R2/C1 preserved 0/4,093
  correct owner points from its own naive R2/C0 because the methods
  numbered different cases and regions.

| Input | TP-only | SAP-only | Both independently correct | Fused | New beyond both | Lost from union | SP change | Aligned chain positions |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A0 | 5 | 0 | 0 | 5 | 0 | 0 | 0 | 48 |
| J0 | 5 | 0 | 0 | 5 | 0 | 0 | 5 | 48 |
| JH | 5 | 0 | 0 | 5 | 0 | 0 | 0 | 48 |
| R2 | 5 | 0 | 0 | 5 | 0 | 0 | 0 | 50 |

### 2.5 Files

| File | Contents |
| --- | --- |
| `fitting_statistics.json` | Fitting-only medians and per-anatomy spacing samples |
| `calibration.json`, `selection.json` | All bounded candidates and selected guard results |
| `retrospective.json`, `levels_per_anatomy.csv` | Owner, joint, level, relative, chain and instance metrics |

## 3. Diagnostics — what still prevents dependable absolute numbering?

`stage1_landmark_v13_evaluate` runs partial-reference interventions
offline. `stage1_landmark_v13_run diagnose` applies perturbations of
existing fitting and calibration evidence.

**Criterion.** Compare with the unmodified measured pipeline.
An isolated loss or duplicate should not shift an otherwise
supported cranial sequence.

### 3.1 Method

- Oracle A provides the qualified measured sacral edge. Oracle C
  provides characterized anonymous reference instance membership.
  Oracle AC supplies both. A separate Oracle additionally provides
  the correct level of the first represented position where
  determined. The actor never receives these data.
- Drop an instance, a unilateral chain, one TP level, both families
  at one level, or cranial sacral support. Test a duplicate using
  an existing cluster and an existing measured outlier against an
  outlier-withheld comparator. Displace the observed edge by 8 mm.
  No perturbation invents new measured points.

### 3.2 Setup

```bash
sbatch "${args[@]}" "$cpu" "$runtime" -m workflows.multi_anatomy.stage1_landmark_v13_run diagnose "$artifacts" "$out"
```

### 3.3 Results

**Anchor and grouping both limit numbering.** For the locked R2/C1
comparison, the actor anchor passed its internal support criterion
on all twelve retrospective anatomies. Its measured boundary was
cranial to the qualified reference on every anatomy, with median
error **+22.1 mm**. Only **1/12** was within 10 mm. Oracle A recovered
**20,206/48,624 (41.6%)** owner points and **148/239** numbered
strict structures. With both offline interventions, **210/239**
strict structures were recovered. The first-position level
intervention did not add recovery under Oracle AC on this cohort.

| Cohort | Input | Scored edges | Median signed mm | Median absolute mm | Within 10 mm |
| --- | --- | --- | --- | --- | --- |
| Calibration | A0 | 4 | +27.6 | 27.6 | 0/4 |
| Calibration | J0 | 4 | +18.6 | 18.6 | 0/4 |
| Calibration | JH | 4 | +21.3 | 21.3 | 1/4 |
| Calibration | R2 | 4 | +18.6 | 18.6 | 0/4 |
| Retrospective | A0 | 12 | +24.6 | 24.6 | 1/12 |
| Retrospective | J0 | 12 | +22.1 | 22.1 | 1/12 |
| Retrospective | JH | 12 | +20.9 | 20.9 | 1/12 |
| Retrospective | R2 | 12 | +22.1 | 22.1 | 1/12 |

| Input | Offline intervention | Anatomies | Total owner correct | Assigned-only correct | Numbered strict |
| --- | --- | --- | --- | --- | --- |
| A0 | A | 12 | 15,199/48,624 (31.3%) | 15,199/21,752 (69.9%) | 109/239 |
| A0 | C | 12 | 1,294/48,624 (2.7%) | 1,294/1,294 (100.0%) | 20/239 |
| A0 | AC | 12 | 12,800/48,624 (26.3%) | 12,800/13,298 (96.3%) | 211/239 |
| A0 | AC_start | 12 | 12,800/48,624 (26.3%) | 12,800/13,298 (96.3%) | 211/239 |
| J0 | A | 12 | 20,076/48,624 (41.3%) | 20,076/27,607 (72.7%) | 147/239 |
| J0 | C | 12 | 2,270/48,624 (4.7%) | 2,270/2,270 (100.0%) | 38/239 |
| J0 | AC | 12 | 12,698/48,624 (26.1%) | 12,698/13,196 (96.2%) | 210/239 |
| J0 | AC_start | 12 | 12,698/48,624 (26.1%) | 12,698/13,196 (96.2%) | 210/239 |
| JH | A | 12 | 22,152/48,624 (45.6%) | 22,152/29,185 (75.9%) | 151/239 |
| JH | C | 12 | 3,000/48,624 (6.2%) | 3,000/3,000 (100.0%) | 52/239 |
| JH | AC | 12 | 12,698/48,624 (26.1%) | 12,698/13,196 (96.2%) | 210/239 |
| JH | AC_start | 12 | 12,698/48,624 (26.1%) | 12,698/13,196 (96.2%) | 210/239 |
| R2 | A | 12 | 20,206/48,624 (41.6%) | 20,206/27,104 (74.5%) | 148/239 |
| R2 | C | 12 | 2,270/48,624 (4.7%) | 2,270/2,270 (100.0%) | 38/239 |
| R2 | AC | 12 | 12,698/48,624 (26.1%) | 12,698/13,196 (96.2%) | 210/239 |
| R2 | AC_start | 12 | 12,698/48,624 (26.1%) | 12,698/13,196 (96.2%) | 210/239 |

The instance interventions restrict membership to qualified target
instance points. Their broad owner-mask coverage is therefore
intrinsically lower, even when strict structure recovery rises.
Use per-structure counts and assigned-only accuracy to compare the
Oracle evidence against the actor.

#### Perturbations with fixed measured geometry

| Cohort | Input | Perturbation | Numbered comparator scans | Applied scans | Changed retained clusters | Lost levels | Whole cranial shifts |
| --- | --- | --- | --- | --- | --- | --- | --- |
| calibration | R2 | both_families_one_level | 1 | 4 | 15 | 1 | 1 |
| calibration | R2 | duplicate | 1 | 4 | 0 | 0 | 0 |
| calibration | R2 | measured_outlier | 1 | 4 | 0 | 0 | 0 |
| calibration | R2 | one_SAP | 1 | 4 | 0 | 0 | 0 |
| calibration | R2 | one_TP | 1 | 4 | 0 | 0 | 0 |
| calibration | R2 | one_TP_level | 1 | 4 | 15 | 3 | 1 |
| calibration | R2 | reduced_sacrum | 1 | 4 | 0 | 0 | 0 |
| calibration | R2 | sacral_edge_8mm | 1 | 4 | 0 | 37 | 0 |
| calibration | R2 | unilateral_chain | 1 | 4 | 0 | 5 | 0 |
| fitting | A0 | both_families_one_level | 1 | 16 | 4 | 7 | 0 |
| fitting | A0 | duplicate | 1 | 16 | 0 | 0 | 0 |
| fitting | A0 | measured_outlier | 1 | 16 | 0 | 0 | 0 |
| fitting | A0 | one_SAP | 1 | 16 | 0 | 0 | 0 |
| fitting | A0 | one_TP | 1 | 16 | 0 | 4 | 0 |
| fitting | A0 | one_TP_level | 1 | 16 | 4 | 9 | 0 |
| fitting | A0 | reduced_sacrum | 1 | 16 | 0 | 0 | 0 |
| fitting | A0 | sacral_edge_8mm | 1 | 16 | 0 | 29 | 0 |
| fitting | A0 | unilateral_chain | 1 | 16 | 0 | 0 | 0 |
| fitting | J0 | both_families_one_level | 0 | 16 | 0 | 0 | 0 |
| fitting | J0 | duplicate | 0 | 16 | 0 | 0 | 0 |
| fitting | J0 | measured_outlier | 0 | 16 | 0 | 0 | 0 |
| fitting | J0 | one_SAP | 0 | 16 | 0 | 0 | 0 |
| fitting | J0 | one_TP | 0 | 16 | 0 | 0 | 0 |
| fitting | J0 | one_TP_level | 0 | 16 | 0 | 0 | 0 |
| fitting | J0 | reduced_sacrum | 0 | 16 | 0 | 0 | 0 |
| fitting | J0 | sacral_edge_8mm | 0 | 16 | 0 | 0 | 0 |
| fitting | J0 | unilateral_chain | 0 | 16 | 0 | 0 | 0 |

For the R2/C1 calibration comparator, removing one TP or SAP
instance or introducing a duplicate caused no whole cranial shift
on the one already numbered scan. Removing both families for one
level or the full TP support at one level each caused one observed
whole cranial shift. An 8 mm edge displacement removed all 37
previously accepted cluster levels. Low starting coverage limits
what zero-shift outcomes can establish.

### 3.4 Reading it

- These interventions diagnose errors conditional on currently
  observed support. They provide no independent validation.

### 3.5 Files

| File | Contents |
| --- | --- |
| `evaluator_oracles.json` | Per-arm, per-anatomy partial-reference interventions |
| `robustness.json`, `fitting_diagnostics.json` | Controlled missing, extra and perturbed evidence |

## 4. Verification — were the measured results preserved?

`stage1_landmark_v13_review` checked the numerical maps and the
evaluator/actor boundary before the report-only delivery scope was
confirmed.

**Criterion.** Keep measured coordinates, original indices and
frozen source memberships exact. Verify that the reference and
Oracle arrays stay outside actor outputs.

### 4.1 Method

- Verify each NPZ, CSV and PLY map against the frozen XYZ,
  measured index and actor cluster membership.
- Run the unchanged prior tests and the new V13 regressions.
  Inspect representative calibration and retrospective outputs
  in actual Chromium WebGL. Report the scientific findings
  and reproduction commands in this document.

### 4.2 Setup

```bash
sbatch hpg/jobs/stage1_landmark_v13_review.sbatch "$project" "$out"
```

The two measured scoring jobs completed in 2 min 20 s for
retrospective and Oracle scoring and 2 min 35 s for the controlled
perturbations. Calibration ran for 1 min 7 s. All jobs used CPU
resources in `anest-dept`.

### 4.3 Results

**Pass.** The sixteen reviewed anatomies contained 210,962 original
measured vertices. All 960 numerical exports preserved XYZ and
indices exactly. The 216 tests passed. The native Chromium checks
passed for s0885 and s0344 after resolving a JavaScript scope
collision and updating the browser harness for the V13 readout.
These presentation fixes changed no numerical output.

### 4.4 Reading it

- Additional evidence for Phase 1 acceptance must demonstrate an
  accurate observed sacral transition, broader absolute coverage,
  and limited global shifts on previously unexposed anatomies.
- The archive-level anatomical clustering reference remains G0.
  Clinical validation remains `NOT_ESTABLISHED`.

### 4.5 Files

| File | Contents |
| --- | --- |
| `v13_report_evidence.json` | Published run paths, job IDs, and result hashes |
| `review/review_manifest.json` | Verified measured output inventory retained on HiPerGator |
| `regression.txt` | Regression suite receipt |
