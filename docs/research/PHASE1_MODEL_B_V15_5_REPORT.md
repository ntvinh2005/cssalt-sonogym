# V15.5 · Fragmentation-robust anatomical transition association

V15.5 tests whether fragments of ordinary lumbar transitions explain weak candidate discrimination. All four association methods score the same archived numbering maps and the same local margin pairs within each observation scenario.

## Result

**Correcting fragmentation did not improve discrimination enough to authorize new candidate generation.** On D28 acquisition-compatible observations, identity-correct grouping lowered anatomy-balanced pairwise preference accuracy from 69.62% to 69.17%. The bounded anonymous method reached 69.77%, while its top-ranked maps lost 1,346 correct points compared with the original transition scorer. The original V15.2 s1391 recovery reproduced at 884/885. The expanded Model C training gate remains closed.

| Hypothesis | Supporting evidence | Contradicting evidence | Verdict |
|---|---|---|---|
| H1 · Fragmentation bottleneck | V15.4 split 169 ideal physical transitions into 392 groups. Splitting bundles without changing observations altered T0 rankings. | Correct physical grouping reduced D28 pairwise preference accuracy in both scenarios. It still placed the best s1405 candidate 21st with ideal geometry. | Fragmentation affects scores. Its correction alone did not materially improve discrimination. |
| H2 · Many-to-one representation | Anonymous T2 and T3 accepted multiple locally ordered groups for the same candidate transition. Acquisition-compatible rankings of s1372 improved at the top from 0 to 425 correct. | Both anonymous methods lowered acquisition-compatible D28 top-ranked utility. Neither selected the 548-point candidate on s1372. | Local improvements did not translate into dependable candidate choice. |
| H3 · Redundant evidence | T3 kept identical scores and rankings after duplicate, split and compatible merge interventions. | Removing observations or shifting their coordinates still changed rankings and sometimes the top map. | Exact representation invariance demonstrated. Spatial robustness remains limited. |
| H4 · Downstream utility | The frozen union contains better feasible candidates for several cases. | No arm met the D28 discrimination gate. T3 damaged 3,133 previously correct A1 points under top-score selection in the acquisition-compatible scenario. | Candidate generation and selection advancement stopped. |

## 1. Evidence and rationale

`stage1_transition_v155.py scores` verifies the archived inputs and seals scores before loading reference correctness. V15.4 found ordinary posterior margin pairs in 2,222 archived B-mode frames and multiple transitions in 1,047 frames. The proposed mechanism was that one-to-one matching makes distinct measured portions of one anatomical transition compete for a single slot. Normalization by the observed group count also changes the weight of this term against other search evidence. For the same inventory, that denominator is constant across candidates and alone cannot change their ordering.

**Criterion.** Reproduce the observation groups, archived candidate ceilings, A1 maps and qualification domains before interpreting new rankings.

### 1.1 Method

A local observation retains two calibrated three-dimensional endpoints and available frame, lane and station provenance. TP, SAP and SP retain distinct measured relationships to each endpoint. Transition observations supply no planar boundaries and never relabel or remove clusters. The original family-and-side compatibility profiles use fitting anatomies only. Their local scale, longitudinal uncertainty and reliability handling stay fixed.

The candidate union contains every archived A1, V15.3 G2-control and G2, and V15.4 M0–M2 map under B1 and B2. Exact raw and completed label pairs define duplicate candidates. All source and anchor provenance are retained. The original A1 emitted map is scored independently of union candidates. Frozen S2 coefficients score the union with its common inventory-dependent alternative-start feature. S2 here is the top-logit diagnostic control. The archived A1 and M0 S2 emissions are reported separately.

### 1.2 Setup

| Item | Evidence |
|---|---|
| Base | `3312c64ea98e7e45c0c369ea34fabdb659ead2e7` |
| Cohorts | 28 grouped out-of-fold development anatomies, four historical calibration anatomies and twelve retrospective anatomies |
| Inputs | V14.1 A1, V15.2 C1/U3, V15.3 and V15.4 sealed releases under the project artifact root |
| CPU study | Slurm `55005323`, four cores, 12 GB requested, exit `0:0`, 2 min 6 s elapsed, 596,696 KiB batch MaxRSS |
| Runtime | Python 3.10.22, NumPy 1.26.4, SciPy 1.15.3, Matplotlib 3.10.9 |
| Protocol | `experiments/multi_anatomy/stage1_model_b_v15_5/protocol.json`, frozen before scoring |
| Score and evaluator order | Anonymous T0/T2/T3 scores sealed before identity grouping, all candidate scores sealed before accessing qualified correctness, D28 decision sealed before historical scoring |

No anatomy was dropped. The replay used stored synchronized observations and the original measured vertex domain.

### 1.3 Results

| Reproduced D28 inventory | Completed correct / qualified |
|---|---:|
| V15.4 M0 | 32,315 / 34,023 |
| V15.4 M1 ideal | 32,434 / 34,023 |
| V15.4 M2 ideal | 32,341 / 34,023 |
| V15.4 M2 acquisition-compatible | 32,438 / 34,023 |

| Cohort | A1 emitted | A1 completed ceiling | Union raw ceiling | Union completed ceiling | Perfect Cluster Oracle | Distinct candidate pairs |
|---|---:|---:|---:|---:|---:|---:|
| D28, 34,023 qualified | 30,353 | 31,937 | 31,976 | 32,438 | 33,509 | 1,390 |
| Calibration, 6,268 qualified | 5,928 | 5,930 | 5,928 | 5,930 | 6,097 | 172 |
| Retrospective, 14,083 qualified | 11,609 | 12,264 | 11,965 | 12,277 | 13,428 | 693 |

**Verdict.** All 44 archived A1 outputs and domain counts reproduced. Raw and completed ceilings reproduce from exact archived assignments. The seven-anatomy detector replay reproduced 7,979/8,372 and the s1391 transition from 0/885 to 884/885 at the original vertex indices.

### 1.4 Reading it

- The union's D28 ceiling is 1,071 points below the Perfect Cluster Oracle. That residual includes structural and search limitations.
- The union includes candidates from reference-conditioned generators. Its ceiling measures fixed-inventory availability.
- A1, R2/G0 and R2/H0 respectively remain the retained research configuration, official method and scientific reference.

### 1.5 Files

| File | Contents |
|---|---|
| `anonymous/*/seal.json` | Candidate and anonymous score hashes |
| `identity_evaluator/*/seal.json` | Identity grouping scores and evaluation-only provenance |
| `ceilings.csv` | Per-anatomy archived and union ceilings |
| `detector_reproduction.json` | Exact V15.2 held-fold replay |

## 2. Fragmentation and controlled association

`stage1_transition_v155_association.py` implements the anonymous methods with the V15.4 compatibility matrix.

**Criterion.** Demonstrate a material T1 benefit before attributing poor discrimination to fragmentation. Require a material anonymous benefit on acquisition-compatible observations and invariant scores and rankings under representation-only perturbations before extending generation.

### 2.1 Method

| Arm | Association and normalization |
|---|---|
| T0 | Original V15.4 complete-linkage groups and one-to-one ordered matching. Normalize by the number of groups. |
| T1 | Combine all observations sharing a reference identity. Strip identities before the original matcher. Keep each unique pair of local coordinates. |
| T2 | Retain the V15.4 groups. Within each 21 mm lateral band, maximize summed compatibility over nondecreasing gap assignments. Several groups can support the same gap. A group can support one gap or remain unmatched. Normalize by the number of groups. |
| T3 | Rebuild the same V15.4 groups from exact unique pairs before T2 matching. Count only the strongest contribution of each gap in each lateral band. Divide by four possible ordinary gaps and the number of observed bands, then multiply by the matched group fraction. |

The 21 mm width is half the inherited measured lateral grouping scale. It limits order constraints to observations with nearby lateral support while allowing different views to support the same candidate pair. The bounds in T3 limit the contribution of a single transition while keeping missing and unmatched evidence explicit. The 2 mm longitudinal allowance and both endpoint compatibility terms are inherited. These geometric scores do not estimate probability.

### 2.2 Setup

B1 uses ideal reference geometry. B2 uses the archived acquisition-compatible local pairs that passed the finite field-of-view and paired-echo checks. Local coordinates are unchanged within each T0–T3 comparison. All methods use the same raw numbering assignments, and their utility is measured on the archived cautiously completed maps.

A meaningful preference compares candidates whose utility differs by at least 1% of the respective anatomy's qualified points. A tied comparison receives half credit at absolute tolerance `1e-10`. Top maps rank scores rounded to the same precision, break ties using frozen union S2 logits, and then use the original union order. The gate requires at least a one percentage-point gain in anatomy-balanced pairwise accuracy, positive preference gains on at least two D28 anatomies and no aggregate loss in top-ranked correct points relative to T0. An anonymous method must additionally preserve scores and order under representation-only stress. These are research decision criteria.

### 2.3 Results

| Scenario | Physical identities | Anonymous groups | Local pairs before deduplication | Unique local pairs | Fragmented identities | Mixed groups |
|---|---:|---:|---:|---:|---:|---:|
| B1 ideal | 169 | 392 | 2,058 | 2,058 | 142 | 0 |
| B2 acquisition-compatible | 147 | 201 | 2,603 | 789 | 50 | 0 |

All 44 ideal inventories contain a fragmented identity. On s1405, the four ideal reference identities become groups in counts of 2, 4, 4 and 3. The acquisition-compatible inventory contains 13 unique margin pairs in three groups covering three identities.

### 2.4 Reading it

- T1 removes grouping fragmentation directly, so a failure of T1 weakens the claim that geometry-only grouping is the principal bottleneck.
- T2 preserves local order without requiring disjoint lateral views to agree on a single ordering.
- The comparison uses frozen anatomical evidence. It does not establish whether other transition-to-cluster compatibility measures would be useful.

### 2.5 Files

| File | Contents |
|---|---|
| `association_inventory_evaluator.csv` | Counts by anatomy, frame and lane support, fragmented and mixed groups |
| `review/anonymous/` | Measured pairs with anonymous assignment colors |
| `review/evaluator/` | Matched identity, compatibility and measured point panels |

## 3. Fixed-inventory discrimination

**Criterion.** Upgrade candidate generation only if the predeclared D28 discrimination and preservation conditions in §2 pass. The existing generation criterion would then require at least 171 completed points beyond the strongest matched control, with gains on at least two anatomies.

### 3.1 Method

Every candidate is ranked on the same inventory. Preference is anatomy-balanced across informative candidate pairs. The same-support stratum holds the raw assigned cluster ID set constant. Ranking agreement also includes smaller nonzero utility differences. The best candidate's rank is its earliest occurrence among equally correct maps. Regret subtracts the top candidate's utility from the fixed completed ceiling.

### 3.2 Setup

T0–T3 use ordinary transition compatibility. S2 uses its frozen numerical head. Top-ranked maps are diagnostics without conservative replacement. Historical cohorts are scored after the D28 decision has been sealed.

### 3.3 Results

| D28 arm | Ideal preference | Ideal top correct | B2 preference | B2 top correct | B2 regret | B2 median rank of best |
|---|---:|---:|---:|---:|---:|---:|
| Frozen S2 | 80.74% | 30,353 | 80.74% | 30,353 | 2,085 | 1 |
| T0 | 76.07% | 30,354 | 69.62% | 29,191 | 3,247 | 2 |
| T1 | 74.31% | 30,374 | 69.17% | 29,108 | 3,330 | 2 |
| T2 | 75.17% | 29,890 | 69.75% | 28,709 | 3,729 | 2 |
| T3 | 75.63% | 30,346 | 69.77% | 27,845 | 4,593 | 2 |

On B2, same-support pair accuracy was 81.49% for S2 and 55.25%, 54.40%, 54.92% and 54.92% for T0–T3. For changed support, the corresponding values were 80.68%, 69.74%, 69.27%, 69.87% and 69.89%. The weak same-support discrimination persists even after replacing fragmentation with correct identities. This locates a limitation in what the present compatibility terms can distinguish on the available local evidence. It does not identify a single faulty anatomical feature.

| Cohort and scenario | S2 top | T0 top | T1 top | T2 top | T3 top |
|---|---:|---:|---:|---:|---:|
| Calibration, B1 | 5,928 | 5,918 | 5,918 | 5,928 | 5,928 |
| Calibration, B2 | 5,928 | 5,918 | 5,918 | 5,918 | 5,917 |
| Retrospective, B1 | 11,683 | 11,570 | 11,370 | 10,133 | 10,207 |
| Retrospective, B2 | 11,683 | 9,915 | 10,307 | 10,570 | 11,144 |

**Verdict.** The D28 gate failed. T1 changed preference accuracy by −1.76 and −0.45 percentage points in B1 and B2. The anonymous B2 gains of +0.13 points for T2 and +0.15 points for T3 were accompanied by losses of 482 and 1,346 top-map correct points. M3 was ineligible. No generation budget was spent and there is no measured M3 result.

### 3.4 Reading it

- In B2, T3 improved pair preference on 12 D28 anatomies while worsening the selected top maps in aggregate. Pair preference alone is inadequate as an advancement criterion.
- S2 is strongest in both support strata on D28 and has unchanged D28 top utility. Its retrospective top utility includes the already archived s1233 S2 improvement.

### 3.5 Files

| File | Contents |
|---|---|
| `cohort_metrics.csv` | Accuracy, coverage, preference strata, regret and preservation |
| `per_anatomy_discrimination.csv` | Candidate count, ranking and numbering metrics by anatomy |
| `diagnostic_candidate_rankings.csv` | Candidate rank, raw and completed utility, landmark score and S2 logit |
| `paired_bootstrap.json` | Paired anatomy bootstrap for each diagnostic top map versus A1 |

## 4. Fragmentation and duplicate sensitivity

**Criterion.** Identical local pairs should ideally produce the same scores and ranks after changing only their bundle representation.

### 4.1 Method

Duplicate the existing bundles, split the largest bundle into two, or merge existing neighboring bundles. The evidence-changing tests retain alternating pairs within groups, move all endpoints +2 mm cranially or +5 mm laterally, or insert one copy of a local bundle displaced +18 mm cranially. No geometric perturbation alters a candidate. The same utility is used at every perturbation.

### 4.2 Setup

The original whole-extent merge allowed one additional lateral grouping span and found zero eligible group pairs. That stress condition was a no-op. The supplementary geometrical check permits merging the two closest bundles when at least one pair of local observations is within the inherited pair-endpoint distance. It changes the grouping only, verifies exact equality of the unique observation coordinates and seals new scores before evaluating them. This supplement does not change the ranking or advancement results in §3.

### 4.3 Results

| Perturbation | T0 top changed B1 / B2 | T2 top changed B1 / B2 | T3 top changed B1 / B2 |
|---|---:|---:|---:|
| Duplicate | 0 / 0 | 0 / 0 | 0 / 0 |
| Split | 4 / 7 | 6 / 9 | 0 / 0 |
| Merge touching bundles | 1 / 4 | 7 / 2 | 0 / 0 |
| Remove observations | 9 / 12 | 5 / 9 | 13 / 11 |
| Cranial displacement | 11 / 9 | 9 / 11 | 19 / 12 |
| Lateral displacement | 15 / 12 | 12 / 13 | 22 / 22 |
| Insert spurious group | 5 / 9 | 6 / 14 | 6 / 10 |

Each scenario contains 44 anatomies. The supplementary merge audit completed in 25 s on four CPU cores (Slurm `55006413`). The merger was applicable to 43 ideal and 15 acquisition-compatible anatomies. Across duplicate, split and these 58 merge comparisons, all T3 scores were exactly unchanged. T0 duplicate scores changed by up to 0.179 on B2 even though its top map remained unchanged. B2 splits changed the score ordering for 1,419 T0 and 1,898 T2 candidate pairs. T3 eliminates this representation dependence by recomputing its fixed groups from the unchanged set of local coordinates.

### 4.4 Reading it

- Exact invariance applies to grouping, duplication and order of unchanged pairs. T3 is still sensitive to missing, displaced and spurious measured evidence.
- T3's lateral bands make nearby measurements locally comparable. A shift can change band membership as well as residuals, so this perturbation does not isolate the source of spatial sensitivity.

### 4.5 Files

| File | Contents |
|---|---|
| `stress_summary.csv` | Score change, candidate-order change and top-map change |
| `stress_by_anatomy.csv` | Same diagnostics by anatomy |
| `merge_audit/` | Frozen supplementary merge scores and separate evaluator summaries |

## 5. Selection, preservation and diagnostic cases

**Criterion.** Compare preservation to A1 and R2/G0 independently using the existing 1% damage guard. Top-score diagnostic changes are not production replacements.

### 5.1 Method

Count gained and damaged labels at exact original vertex indices. A newly catastrophic diagnostic result falls below 20% correct on an anatomy at or above that threshold in A1. Measure accuracy, assignments, L5 starts, systematic shifts and strict structures using the archived evaluator.

### 5.2 Setup

The B2 top-ranked diagnostic maps below use the original measured XYZ and memberships. s1233's previously archived expanded-search S2 map and s1391's sealed C1/U3 map are provided as separate exact-index emissions.

### 5.3 Results

| D28 B2 comparison | Overall | Assigned-only | Coverage | L5 starts | Shifts | Strict structures | A1 gain / damage | New catastrophes |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| A1 / S2 top | 89.21% | 93.20% | 95.72% | 25 | 1 | 468 | 0 / 0 | 0 |
| T0 top | 85.80% | 91.65% | 93.61% | 24 | 3 | 447 | 448 / 1,610 | 2 |
| T1 top | 85.55% | 91.63% | 93.37% | 24 | 3 | 446 | 448 / 1,693 | 2 |
| T2 top | 84.38% | 91.55% | 92.17% | 24 | 3 | 441 | 448 / 2,092 | 2 |
| T3 top | 81.84% | 89.69% | 91.25% | 23 | 4 | 427 | 625 / 3,133 | 3 |

The diagnostic T3 outcome damages 10.32% of the correct A1 points. A1 already damages 904 of 28,358 R2/G0-correct D28 points (3.19%). Its inherited damage is 188/6,014 on calibration and 432/11,633 on retrospective. No diagnostic top-score result justifies replacing A1 or R2/G0.

| Anatomy | A1 actual | A1 completed ceiling | Frozen union | Perfect Cluster | B2 T0 / T1 / T2 / T3 top correct |
|---|---:|---:|---:|---:|---|
| s1405 | 763 | 773 | 896 | 1,327 | 896 / 896 / 896 / 896 |
| s1123 | 368 | 437 | 815 | 1,111 | 0 / 0 / 0 / 0 |
| s1372 | 104 | 548 | 548 | 1,077 | 0 / 425 / 425 / 425 |
| s1233 | 770 | 836 | 849 | 1,337 | 681 / 681 / 836 / 831 |
| s1391 | 0 | 884 | 884 | 884 | 0 / 0 / 0 / 0 |
| s0344 | 1,437 | 1,437 | 1,437 | 1,437 | 1,329 / 1,329 / 1,329 / 1,329 |
| s0912 | 1,257 | 1,302 | 1,302 | 1,303 | 1,195 / 1,195 / 1,302 / 1,302 |

### 5.4 Reading it

- On s1405, the 773-, 892- and 896-point maps have T1 ideal compatibility of 0.238, 0.159 and 0.223. A 772-point map scores 0.309 and wins T1. When reevaluating the same candidates with the three acquisition-compatible groups, T0 and T1 both assign 0.213 to the 896-point map and 0.117 to the 892-point map. Correcting group identity on ideal geometry does not reproduce the B2 ordering. The 896-point map changes raw assignments for clusters 38, 42, 45, 46 and 50 relative to the 892-point map. After cautious propagation the changed IDs are 17, 38, 46 and 50. Which local pairs enter the score matters. Their individual effects were not isolated.
- On s1123, every ideal transition arm ranks a 717-point map first, while the 815-point map ranks 39th. The B2 evidence is insufficient for this scorer and the first-ranked map has zero correct points. The current candidate ceiling remains 296 points below the Perfect Cluster Oracle.
- On s1372, T2/T3 improve the B2 top-map diagnostic from 0 to 425 correct, while the 548-point map ranks 30th for T2 and 28th for T3. The 529 points beyond the fixed ceiling are a distinct generation limitation.
- On s1233, frozen S2 keeps the archived increase from 770 to 844 correct. B2 ordinary transitions do not surpass that actual result. The union ceiling is 849. No diagnostic ranking replaces the archived improvement.
- On s1391, ordinary transitions do not select the 884-point map. Replaying the independent calibrated L5–S1 evidence from V15.2 reproduces the original C1/U3 selection.
- Successful controls can regress. In B2 s0344 loses 108 points under all four top-ranked diagnostic choices. At cohort level s1029 and s1123 cross the catastrophic threshold under T0–T3, and s0726 also crosses it under T3.

### 5.5 Files

| File | Contents |
|---|---|
| `anatomy_heatmap.png` | Separate emitted maps, diagnostic top maps and evaluator ceilings for 44 anatomies |
| `maps/` | Original measured geometry and assignments, exact indices, evaluator arrays alongside the corresponding maps |
| `review/evaluator/*_measured_maps.png` | Measured before-and-after diagnostics |

## 6. Limitations, decision and reproduction

**Criterion.** Expand Model C only after evidence demonstrates downstream utility under the approved experiment. V15.5 does not authorize training.

### 6.1 Method

The T1 comparison supports a mechanism test under one fixed family-conditioned scorer. It cannot establish an upper bound on all methods that could use correctly associated margin pairs. B2 uses acquisition-compatible simulator-derived oracle observations and shares reference construction with V15.4. None of the 44 subjects supplies independent confirmation.

### 6.2 Setup

From the repository checkout on HiPerGator, use the original artifact root and runtime. Use a fresh output directory for reproduction so that the published receipts remain intact.

```bash
base=/blue/lampotan/share/vinhnguyen1/cssalt-sonogym
out="$base/artifacts/stage1-model-b-v15-5-reproduction"
mkdir -p "$out"
sbatch --output="$out/study-%j.log" hpg/jobs/stage1_model_b_v15_5.sbatch "$base-runtime" "$base/artifacts" "$out"
# After the study finishes
sbatch --output="$out/merge-%j.log" hpg/jobs/stage1_model_b_v15_5.sbatch "$base-runtime" "$base/artifacts" "$out" merge
# After the merge audit finishes
bash hpg/jobs/multi_anatomy_stage1_cpu.sbatch "$base-runtime" -m unittest discover -s tests -p 'test_stage1*.py'
bash hpg/jobs/multi_anatomy_stage1_cpu.sbatch "$base-runtime" experiments/multi_anatomy/stage1_model_b_v15_5/review.py "$base/artifacts" "$out" review
bash hpg/jobs/multi_anatomy_stage1_cpu.sbatch "$base-runtime" experiments/multi_anatomy/stage1_model_b_v15_5/review.py "$base/artifacts" "$out" package
```

Run the review and packaging commands in an allocated CPU session. The study and supplement use at most four CPU workers. The ZIP contains the checksummed input observations, fitting receipts, frozen union, scores, results, maps, review panels and reproduction code. Upstream sealed prediction arrays remain in their original artifact releases.

### 6.3 Results

**Decision.** Keep V14.1 A1 as the research configuration, R2/G0 as the official method and R2/H0 as the scientific reference. The fixed-inventory test does not justify extending the generator or training an expanded Model C. Model C C1/U3 remains experimental. Phase 1 remains open. Phase 2 remains outside scope. Clinical validation is `NOT_ESTABLISHED`.

### 6.4 Reading it

- The observed failure is downstream discrimination with these local compatibility terms. Adequate simulated supervision alone does not resolve it.
- The diagnostic maps expose errors that an actual selection rule would need to prevent. The campaign did not change the retained outputs.

### 6.5 Files

| File | Contents |
|---|---|
| `START_HERE.md` | Review order and interpretation |
| `development.json` | Frozen D28 generation decision |
| `regression.txt` | All 396 Stage 1 regression tests passed |
| `SHA256SUMS` | Inventory for the extracted ZIP |
