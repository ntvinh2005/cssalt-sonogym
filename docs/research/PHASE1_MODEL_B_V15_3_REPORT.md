# V15.3 · Landmark-conditioned candidate generation

This experiment tests whether L5–S1 transition evidence improves the attainable candidate pool on frozen measured anatomy. The primary comparison is the completed candidate ceiling against matched no-landmark search. All cohort results use the original exposed anatomies.

## Result

**Landmark conditioning produced one new useful grouping and failed the advancement criterion.** G2 with the ideal landmark added 119 completed-ceiling points beyond matched search on s1405. The frozen ranker and verifiers kept its emitted map unchanged. Expanded no-landmark search recovered most of the aggregate ceiling gain, including s1123.

| Step | Criterion | Observed result | Verdict |
|---|---|---|---|
| Archived baseline | Exact A1 and C1/U3 replay | 44 A1 inventories and seven detector-held maps reproduced | Pass |
| G1 absolute admission | At least 171 D28 points and two improved anatomies over control | 0 points, zero anatomies | Did not pass |
| G2 alignment search | Same criterion | +119 points, one anatomy | Did not pass |
| Emission | Preserve 99% of correct labels under separate comparisons | Zero additional A1 damage. Every cohort exceeds the R2/G0 damage limit. | No promotion |

## 1. Baseline and pruning diagnosis

`stage1_landmark_v151.reproduce` checks the archived A1 evaluation. `stage1_landmark_v153_evaluate diagnose` replays the archived ranking and each completed map, then measures the original search stages with evaluator-only labels.

**Criterion.** Require exact agreement with the sealed A1 inventory, completed maps and qualified point domains. The V15.2 seven-anatomy baseline replay must recover 7,979/8,372 points using C1/U3.

### 1.1 Method

Count qualified reference labels on the original clusters. For each track, evaluate independent legal starts before the direction-specific output cap, on retained forward and backward paths, on merged direction options and on locally repaired alignment options. Compare the sum of the independent maxima with the best common assignment among the retained relative alignments. Each track maximum is evaluated separately. The sum permits incompatible starts across tracks and is an upper bound for those options.

Record qualified support unavailable to tracked clusters, positional order inversions among clusters with at least 80% majority support, and the effect of the original Sacrum and per-generator inventory gates. A track cap loss can be identified between the pre-cap states and the retained paths. A loss between per-track maxima and the retained common alignments can arise from cross-track compatibility, beam pruning or the lack of a jointly feasible combination. The Perfect Cluster Oracle ignores those constraints.

### 1.2 Setup

| Input | Value |
|---|---|
| Base commit | `9de38e252b76a6aeb8cec7ef4f938d756c73c330` |
| Baseline | `stage1-model-b-v14-1-20261208/*/actor_freeze.json`, V14.2 frozen A1 ranking, V15.0 evaluator receipts |
| Partition | Four D28 folds, four calibration and twelve retrospective anatomies |
| V15.2 replay | `stage1-model-b-v15-2-20261209/inference_freeze.json`, original C1 checkpoint receipt, and original seven held anatomies |
| Original search | Eight directional paths per track, beam width 14, twelve alignments per local or longitudinal branch, standardized Sacrum residual limit 3, 48 starts per generator where applied |
| Measured domain | Frozen XYZ, vertex indices, G0 memberships, family offsets, qualification and evaluator masks |

The exact commands and artifact paths are in §4.

### 1.3 Results

| Cohort | A1 correct | Completed candidate ceiling | Perfect Cluster Oracle |
|---|---:|---:|---:|
| D28 | 30,353/34,023 | 31,937/34,023 | 33,509/34,023 |
| Calibration | 5,928/6,268 | 5,930/6,268 | 6,097/6,268 |
| Retrospective | 11,609/14,083 | 12,264/14,083 | 13,428/14,083 |

**Verdict.** All 44 archived A1 pools and their completed maps reproduced exactly. The stage-by-stage diagnostic table was written before the study opened new candidate results.

| Anatomy | Track-eligible cluster ceiling | Per-track before output cap | Forward / backward retained | Independent / repaired options | Before final alignment beam | Retained legal starts | After Sacrum / after start cap | G0 raw / completed |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| s1123 | 1,103 | 740 | 728 / 728 | 728 / 691 | 711 | 711 | 128 / 128 | 128 / 437 |
| s1372 | 1,077 | 811 | 748 / 436 | 604 / 597 | 506 | 506 | 506 / 506 | 506 / 548 |
| s1405 | 1,316 | 920 | 849 / 872 | 911 / 794 | 788 | 761 | 761 / 761 | 773 / 773 |
| s1233 | 1,337 | 1,039 | 875 / 875 | 875 / 898 | 657 | 657 | 657 / 657 | 681 / 836 |
| s0727 | 552 | 459 | 369 / 459 | 459 / 459 | 426 | 426 | 426 / 426 | 548 / 551 |
| s1395 | 759 | 681 | 671 / 674 | 674 / 676 | 673 | 673 | 673 / 673 | 676 / 748 |
| s1391 | 884 | 884 | 884 / 884 | 884 / 884 | 884 | 884 | 884 / 884 | 884 / 884 |

### 1.4 Reading it

- The s1123 Sacrum filter removed the best raw starts from retained alignments, a gap of 583 correct points at that stage. The best legal start was still 400 short of the Perfect Cluster Oracle before propagation.
- The s1405 final cross-track beam lost 27 potentially correct assignments from the set tested immediately before its pruning. Its much larger loss before the final beam spans within-track search and earlier structural and alignment constraints.
- The chosen majority identities of well-supported eligible clusters showed zero same-track order inversions on all seven cases at the 80% purity threshold. This leaves fragment joins, gaps, path scores and earlier beam pruning as possible causes. The per-track pre-cap ceiling already conditions on the within-track beam.
- The original Sacrum gate and start cap left the best retained raw alignment unchanged for s1372, s1405, s1233, s0727 and s1395. The final A1 raw pool also contains the original non-alignment sources, so its ceiling can exceed the alignment-only ceiling.
- Propagation raised the completed inventory ceiling by 309 points on s1123, 42 on s1372 and 155 on s1233. Propagation changed the candidate inventory ceiling measured at completion and cannot establish that its extra assignments were structurally present in the raw paths.

### 1.5 Files

| File | Contents |
|---|---|
| `reproduction.json` | Exact A1 cohort totals and original evaluator hashes |
| `diagnostics.csv` and `diagnostics/*.json` | Staged counts, anchors, legal starts, cluster support and pruning |
| `detector_reproduction.json` | Existing V15.2 decision and score replay for every detector-held anatomy |

## 2. Matched landmark generation and selection

`stage1_landmark_v153.actor_study` seals the candidate inventories before evaluator scoring. `stage1_landmark_v153_evaluate evaluate` measures each candidate and each emitted map.

**Criterion.** A guided method must exceed its paired control by at least 0.5 percentage points of the D28 point domain and improve at least two D28 anatomies to enter the detector feasibility check. This predeclared minimum requires 171 net correct points at the frozen denominator. All new candidates must use valid cluster IDs, levels, track order and frozen geometry. The 1% damage checks against A1 and R2/G0 are separate.

### 2.1 Method

| Hypothesis | Controlled comparison | Falsification |
|---|---|---|
| H1 · Absolute admission | G1 and G1-control retain the same existing relative alignments and enumerate all legal starts, including ones rejected by Sacrum. Only G1 uses landmark compatibility to prioritize proposals. | The best legal starts remain poor, or the control yields the same gain. |
| H2 · Relative search | G2 and G2-control keep absolute starts in the alignment beam. Both draw from the same directional and repaired track paths with identical capacities. Only G2 uses landmark compatibility before pruning. | An oracle landmark yields no gain over the control, or useful relative associations were already present. |
| H3 · Information limitation | Compare both ideal-landmark inventories to their controls and to the Perfect Cluster Oracle. | New candidates reproducibly recover the missing qualified associations. |
| H4 · Search-budget confounding | Preserve archived A1 candidates in every arm and apply the same budget and Sacrum relaxation within each pair. | Guided gains remain after subtracting the matched control gains. |

The absolute search keeps a first level when adding tracks. A more caudal new slot shifts the first level and every previously assigned level stays fixed. The same-family model, spacing, centroids, fragments, omissions and monotonic order checks remain in the search. The legacy relative search uses its original representation.

The landmark contribution is a bounded bonus computed once per state. It uses the existing V15.0 family-specific L5 residuals and requires at least two comparable families. The largest mean family cost at the ends of the ±2 mm longitudinal interval determines the bonus, which decreases linearly from 1 at zero cost to 0 at cost 2.5. The absolute-residual cost is convex along this axis. Missing L5 evidence receives no bonus and can still survive in either branch. Beam scoring uses representative clusters and final proposal ranking includes the original fragment assignments. Both controls use the same search without the bonus. Both arms can retain structurally valid alternatives whose original Sacrum residual fails, with the full residual and provenance recorded. Proposals without positive landmark evidence have no claim of landmark-supported admission.

Both pairs append up to 24 distinct raw label assignments, preserving every archived completed map. G2 uses beam width and per-branch output width 24. G1 uses the original completed beam and its widths. The widths and damage criteria were sealed before held evaluation. The treatment and control can generate different numbers of distinct candidates when the same budget yields different duplicates or archived matches.

Emitted maps retain A1 unless a new S2 winner beats the rescored A1 candidate by the archived margin, or U2/U3 accepts a replacement. S2 coefficients and propagation stay fixed. Its pool-dependent `absolute_start_alternatives` feature is recomputed jointly for old and new candidates in each expanded inventory. Cross-inventory score shifts are audited on the old candidates and are excluded as direct evidence for replacement. Within each pair U2 and U3 receive the same landmark at verification, so the control differs only during generation. U2 and U3 reuse the V15.1 comparability, gain and cost checks, including abstention where hypotheses disagree in relative grouping. U3 relaxes omitted support for diagnosis. Emitted results using ideal landmarks remain oracle-conditioned even though label selection uses no reference correctness.

### 2.2 Setup

| Input | Value |
|---|---|
| Protocol | `experiments/multi_anatomy/stage1_model_b_v15_3/protocol.json` |
| Landmark | V15.0 independent transition center and declared half-extent from each sealed observability inventory |
| Offset statistics | V15.0 fitting-only `oracle/<stage>/freeze.json` |
| Ranking and propagation | Archived `S2/configuration.json` for each cohort or fold |
| Sensitivity grid | Cranial shifts −5, −2, +2 and +5 mm, lateral shift −22 mm, and ±5 mm assumed longitudinal uncertainty at the nominal center |
| Accounting | Raw and completed exact-assignment maxima, strict structures, point denominators, candidate branches, used and unused measured support, CPU seconds, worker peak resident memory |

### 2.3 Results

| Cohort | Qualified | G0 raw / completed | G1-control raw / completed | G1 raw / completed | G2-control raw / completed | G2 raw / completed | Perfect Cluster Oracle |
|---|---:|---:|---:|---:|---:|---:|---:|
| D28 | 34,023 | 31,378 / 31,937 | 31,961 / 32,230 | 31,961 / 32,230 | 31,961 / 32,315 | 31,976 / 32,434 | 33,509 |
| Calibration | 6,268 | 5,928 / 5,930 | 5,928 / 5,930 | 5,928 / 5,930 | 5,928 / 5,930 | 5,928 / 5,930 | 6,097 |
| Retrospective | 14,083 | 11,924 / 12,264 | 11,924 / 12,264 | 11,924 / 12,264 | 11,961 / 12,277 | 11,961 / 12,277 | 13,428 |
| Seven detector-held anatomies, ideal-landmark subset | 8,372 | 8,175 / 8,255 | 8,175 / 8,255 | 8,175 / 8,255 | 8,175 / 8,255 | 8,175 / 8,255 | 8,290 |

**Verdict.** G1 has zero gain over its matched control. G2 adds 119 completed-ceiling points on D28 over its control (+0.350 percentage points) on one anatomy. Both guided arms fail the frozen detector advancement criterion. The difference between the Perfect Cluster Oracle and the best V15.3 completed ceiling remains 1,075 points on D28, 167 on calibration and 1,151 on the retrospective cohort.

| Anatomy | Current result | Original pool ceiling | Control ceiling G1 / G2 | Guided ceiling G1 / G2 | Perfect cluster ceiling | Main bottleneck |
|---|---:|---:|---:|---:|---:|---|
| s1123 | 368/1,125 | 437 | 730 / 815 | 730 / 815 | 1,111 | The Sacrum filter rejects useful raw starts. The wider control recovers more through an alternative alignment and the existing propagation. Ranking and relative comparability still limit selection. |
| s1372 | 104/1,168 | 548 | 548 / 548 | 548 / 548 | 1,077 | A 444-point selection gap coexists with a 529-point gap between the completed and cluster ceilings. The independent paths and shared alignment limit generation before the Sacrum gate. |
| s1405 | 763/1,436 | 773 | 773 / 773 | 773 / 892 | 1,327 | An ideal landmark preserves a previously pruned repaired alignment. The frozen ranker and absolute-shift verifier leave A1 unchanged. The completed ceiling remains 435 points below the cluster ceiling. |
| s1233 | 770/1,443 | 836 | 836 / 849 | 836 / 849 | 1,337 | Wider search alone improves the completed ceiling. S2 emits 844 correct points after expansion with either G2 variant. The best new candidate has zero dominant shift. |
| s0727 | 548/765 | 551 | 551 / 551 | 551 / 551 | 623 | The frozen representation loses 142 points before generation, and 69 points of the remaining cluster potential belong to untracked clusters. Guided search leaves a 72-point completed-to-cluster gap. |
| s1395 | 673/916 | 748 | 748 / 748 | 748 / 748 | 783 | Frozen representation and path support limit the available pool. Existing ranking still leaves 75 attainable points unused. |
| s1391 | 0/885 A1, 884/885 existing C1/U3 | 884 | 884 / 884 | 884 / 884 | 884 | The correct map was already available. Existing U3 still selects it. |

| Cohort and emitted policy | Correct / qualified | Assigned-only accuracy | Coverage | Correct L5 starts | Systematic shifts | Strict structures | A1 gained / damaged | R2/G0 damaged / prior correct |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| D28 A1, or any expanded S2 or ideal U2 | 30,353/34,023 (89.21%) | 30,353/32,568 (93.20%) | 32,568/34,023 (95.72%) | 25/28 | 1 | 468/526 | 0 / 0 | 904/28,358 (3.19%) |
| D28 any expanded ideal U3 | 31,237/34,023 (91.81%) | 31,237/32,568 (95.91%) | 32,568/34,023 (95.72%) | 26/28 | 0 | 479/526 | 884 / 0 | 904/28,358 (3.19%) |
| Calibration all policies | 5,928/6,268 (94.58%) | 5,928/5,981 (99.11%) | 5,981/6,268 (95.42%) | 4/4 | 0 | 80/84 | 0 / 0 | 188/6,014 (3.13%) |
| Retrospective A1, G1 S2 and all ideal verifiers | 11,609/14,083 (82.43%) | 11,609/12,990 (89.37%) | 12,990/14,083 (92.24%) | 11/12 | 0 | 189/239 | 0 / 0 | 432/11,633 (3.71%) |
| Retrospective G2 or G2-control S2 | 11,683/14,083 (82.96%) | 11,683/13,067 (89.41%) | 13,067/14,083 (92.79%) | 11/12 | 0 | 190/239 | 74 / 0 | 368/11,633 (3.16%) |

No evaluated policy produced a new catastrophic failure. The paired anatomy bootstrap gives a +2.60 percentage-point D28 micro improvement for U3 with a 95% interval of [0.00, 8.54] points. All gain comes from the already available s1391 candidate. For retrospective G2 S2 the paired change is +0.53 points with a 95% interval of [0.00, 1.60] points. It also occurs with G2-control. Each reported emission stays within the A1 damage guard. All three cohorts remain above the R2/G0 damage guard, even after the retrospective gain. The full policy results and intervals are in `results.json` and `emissions.csv`.

### 2.4 Reading it

- The best newly admitted G1 hypothesis on s1123 has standardized Sacrum residuals −8.13, +5.59 and +3.31 across the original anchors. Its L5 landmark cost is 4.12, above the 2.5 positive-bonus boundary. G1 gains 293 points over G0 with the same gain in the control. G2's 815-point completion starts at L4 and receives no L5 bonus. The best raw ceiling in both G2 variants stays at 711. The frozen S2 comparison leaves s1123 at 368 points. Its best G1 option also fails the 75% relative-agreement rule and the best G2 option has no dominant absolute shift.
- The new s1405 candidate did not appear among any original retained legal starts. The local branch preserved it at level L5 with original Sacrum residual −1.26, inside the gate. Its landmark cost was 0.584 and its beam bonus was 0.767. The completed map adds 130 correct qualified points and loses 11 relative to the original best candidate. The S2 rank is 11 of the expanded inventory. Its score is 10.339 against the rescored A1 candidate's 10.983. U2 and U3 reject the new candidate because its dominant shift is zero. This isolates a grouping and coverage intervention followed by a selection bottleneck.
- Both G2 branches recover a retrospective s1233 candidate that raises the completed ceiling by 13 points. The two branches also emit a 74-point gain over A1 using S2. The gain needs search capacity, and the verifier has no nonzero absolute shift to check. s1372 retains both its generation and selection gaps, consistent with the need for evidence beyond the local transition to resolve its remaining associations.
- No G1 arm hit the 24-addition cap. Both retained the same 47 additions across 44 anatomies. G2-control retained 856 and G2 retained 907. These counts reflect duplicate and archived matches under a common beam and cap. The ranker inventory feature changed for 107 of 978 original hypotheses in either G1 variant, 389 in G2-control and 366 in G2. The largest shifts were 0.25 for G1 and 0.50 for G2. Changes to the other archived S2 features were checked as errors.
- The guidance is diagnostic evidence for one development anatomy and one declared beam configuration. The data do not establish that information from L5–S1 resolves the upper-level association gaps in the other difficult cases.

### 2.5 Files

| File | Contents |
|---|---|
| `actors/ideal/` | Sealed assignments, proposal provenance, original Sacrum residuals and candidate decisions |
| `evaluation/ideal/` | Per-anatomy raw and completed ceilings, correct points gained and lost, emitted map metrics |
| `development.json` | Paired D28 criterion and decision, sealed before the historical generator runs |
| `anatomy_heatmap.png` | Separate emitted and ceiling panels for all 44 anatomies |
| `maps/` and `map_panels/` | Before-and-after measured coordinates, membership and index, with separate evaluator arrays |
| `per_anatomy.csv`, `emissions.csv`, `results.json` | Exact counts, damage guards and paired uncertainty |

## 3. Detector feasibility and landmark sensitivity

`study.sbatch followup` reads the frozen D28 decision before running any follow-up. It keeps the seven-anatomy detector replay separate from ideal information on the full cohort.

**Criterion.** Run a new detector generation arm only if it passes §2. A positive matched-control difference triggers the prespecified ideal-landmark perturbations without changing search settings.

### 3.1 Method

The existing C1/U3 result is replayed directly from its sealed held scores and the original ranking. It uses the fixed V15.2 fitting-derived extent and original seven held anatomies. The ideal sensitivity study reuses G2 and its declared search budgets and evaluates the same fixed displacement grid. Only the landmark center or longitudinal uncertainty changes.

### 3.2 Setup

The original V15.2 C1 checkpoint is sealed under `stage1-model-b-v15-2-20261209/models/C1` with SHA-256 `228bd9b653b31f5076ce88da96af158c6fa201cd0d971ca94eb501c9e22a1bd8`. The archived held predictions are used for replay. There is no new detector inference or training. The G2 follow-up is CPU-only.

### 3.3 Results

| Source and subset | Correct / qualified | Interpretation |
|---|---:|---|
| A1, seven original detector-held anatomies | 7,095/8,372 (84.75%) | Exact archived baseline |
| Existing C1/U3 replay, same seven | 7,979/8,372 (95.31%) | Exact reproduction at the measured point indices. The only gain is s1391, 0/885 → 884/885. |
| New C1-conditioned generation | — | Neither guided arm met the advancement criterion, so this arm was not run. |

The sensitivity endpoints are candidate ceilings. Displacements apply to the supplied ideal landmark and use ±2 mm longitudinal uncertainty unless otherwise specified.

| Ideal landmark condition | D28 completed ceiling | D28 gain vs G2-control | s1405 ceiling | s1123 ceiling | Calibration ceiling | Retrospective ceiling |
|---|---:|---:|---:|---:|---:|---:|
| Nominal | 32,434 | +119 | 892 | 815 | 5,930 | 12,277 |
| Cranial +2 mm | 32,434 | +119 | 892 | 815 | 5,930 | 12,277 |
| Cranial +5 mm | 32,434 | +119 | 892 | 815 | 5,930 | 12,338 |
| Caudal 2 mm | 32,341 | +26 | 799 | 815 | 5,930 | 12,277 |
| Caudal 5 mm | 32,256 | −59 | 799 | 730 | 5,930 | 12,264 |
| Lateral −22 mm | 32,341 | +26 | 799 | 815 | 5,930 | 12,277 |
| Nominal, ±5 mm uncertainty | 32,434 | +119 | 892 | 815 | 5,930 | 12,277 |

**Verdict.** The observed G2 advantage survives the sampled cranial shifts and the larger nominal interval. It shrinks with the tested lateral and caudal shifts, and reverses on D28 at 5 mm caudal displacement. These results do not establish robustness outside the sampled conditions.

### 3.4 Reading it

- The unchanged detector pilot shows that Model C can still verify the old s1391 candidate under U3. The seven detector-held anatomies do not include s1123 or s1405, the two D28 anatomies with generation gains against G0.
- The G2 landmark steers a fixed-size beam. On s1123, a caudal shift can remove the better no-L5 alignment that the control preserved. On s1233 the +5 mm cranial evaluation retains a different candidate and lifts its ceiling to 910. This is perturbation sensitivity, with no setting selection based on the result.
- The channel for stage-level gains on s1405 is candidate availability. Its emitted map still needs a selection rule capable of evaluating alternative groupings. No such rule was trained or adopted here.

### 3.5 Files

| File | Contents |
|---|---|
| `detector_reproduction.json` | Exact C1/U3 replay and reference to the original sealed integration |
| `actors/sensitivity/` | Candidate inventories sealed before perturbation scoring |
| `evaluation/sensitivity/` | Point ceilings for every anatomy and perturbation |

## 4. Reproducibility, cost and decision

**Criterion.** Reproduce the frozen baseline and preserve the study scope, with separate evaluator labels and no change to the retained method.

### 4.1 Method

All candidate operations were performed on CPU using existing measured geometry and semantic descriptors. Peak resident memory is measured in the worker process and includes imported libraries. Arm timing excludes artifact loading and the shared original relative alignment.

### 4.2 Setup

| Work | Slurm job | State and elapsed |
|---|---|---|
| Reproduce baseline | `54966015` | Completed, 35 s |
| First study invocation | `54967564` | Stopped after 24 s when the seal check compared raw file formatting to normalized JSON |
| Diagnose, generate and score | `54968237` | Completed, 2 min 22 s |
| Ideal G2 sensitivity | `54968614` | Completed, 1 min 50 s |

Use the project CPU runtime on HiPerGator. Wait for each job to complete before starting the dependent stage.

```bash
root=/blue/lampotan/share/vinhnguyen1/cssalt-sonogym/artifacts
runtime=/blue/lampotan/share/vinhnguyen1/cssalt-sonogym-runtime
out="$root/stage1-model-b-v15-3-reproduction"
study=experiments/multi_anatomy/stage1_model_b_v15_3
cpu=hpg/jobs/multi_anatomy_stage1_cpu.sbatch
mkdir -p "$out"
sbatch --output="$out/reproduce-%j.log" experiments/multi_anatomy/stage1_model_b_v15_1/audit.sbatch "$runtime" "$root" "$out" reproduce
sbatch --time=00:12:00 --output="$out/study-%j.log" "$study/study.sbatch" "$runtime" "$root" "$out" study
sbatch --time=00:08:00 --output="$out/followup-%j.log" "$study/study.sbatch" "$runtime" "$root" "$out" followup
bash "$cpu" "$runtime" -m unittest discover -s tests -p 'test_stage1*.py'
bash "$cpu" "$runtime" "$study/review.py" "$out" tables
bash "$cpu" "$runtime" "$study/review.py" "$out" package
```

### 4.3 Results

| Arm, across 44 anatomies | Legal starts visited after alignment | Alignment attempts | Absolute states expanded | Unique states pruned by beam | Cap pruned | Total arm runtime | Median arm runtime | Peak worker RSS |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| G1-control | 1,159 | Shared legacy alignments | Shared | Shared | 0 | 1.17 s | 0.009 s | 505 MiB |
| G1 | 1,159 | Shared legacy alignments | Shared | Shared | 0 | 0.45 s | 0.009 s | 505 MiB |
| G2-control | 2,112 | 509,673 | 86,579 | 74,083 | 24 | 22.62 s | 0.527 s | 505 MiB |
| G2 | 2,112 | 509,673 | 86,450 | 73,953 | 35 | 19.11 s | 0.433 s | 505 MiB |

**Verdict.** The four required main arms and prescribed sensitivity analysis are complete. All 387 Stage 1 tests passed. The study does not meet the criteria for detector-conditioned generation or a change in the retained method.

### 4.4 Reading it

- The wider no-landmark search exposes the Sacrum admission problem at s1123 and a search-capacity gain at s1233. The s1405 result demonstrates that an ideal landmark can preserve one feasible new grouping in this beam. Its sensitivity and unchanged emitted map make it a mechanistic finding.
- The candidate-generation experiment stops here. A separate selection investigation could assess the already generated grouping alternatives without changing the absolute-shift guard or searching a larger inventory.
- V14.1 A1 remains the research configuration. R2/G0 remains the official method and R2/H0 remains the scientific reference. Model C and U3 remain experimental. Phase 1 is open, Phase 2 remains outside scope, and clinical validation is `NOT_ESTABLISHED`.

### 4.5 Files

| File | Contents |
|---|---|
| `START_HERE.md` | Review order and label boundaries |
| `slurm.psv`, `regression.txt`, `SHA256SUMS` | Job receipts, regression results and ZIP member hashes |
| `MODEL_B_V15_3_REVIEW.zip.sha256` | Archive checksum stored next to the ZIP |
