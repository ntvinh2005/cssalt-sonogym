# Phase 1 Model B V19 — Evidence-aware anatomical factor graph

V19 tested a common anatomical energy across the complete sealed V18 R2 actor candidate inventory. Model A V3 A2, fitting-selected V17 Model B, G0 memberships, E2 edges, learned signed distributions, recorded scans and the evaluation domains were frozen.

## Result

**Retain archived E0. F5 emitted the exact R2 baseline on all 44 anatomies. The unrestricted factor graph damaged 1,682 D28 lumbar bins and triggered three additional lumbar catastrophes.**

| Step | Criterion | Measured | Verdict |
|---|---|---|---|
| Archive reproduction | Exact D28 R2 native, fixed full and fixed lumbar output | 28,652 / 35,401; 43,920 / 51,113; 11,479 / 17,592 | Pass |
| Evidence replay | Sealed probability and embedding match within 0.001 absolute and relative tolerance | Exact on L4, 44 / 44 | Pass |
| Fixed-pool discrimination | Positive lower D28 paired 95% bound for F4 vs S2 | −2.41 pp [−5.88, +0.65] | Fail |
| Risk-aware selection | Positive D28 lumbar gain, multiple improved cases, both preservation floors | 0 bins gained, 0 damaged, 100% preserved vs R2 | Fail |
| Promotion | Full requirements vs E0 and zero new lumbar catastrophes | D28 −1,128 lumbar bins, 83.02% shared lumbar preservation, two catastrophes | Fail |
| Generation | Fixed-pool component gate passes | Gate closed | Ineligible |

## 1. Reproduction and evidence — Can the frozen representation be recovered?

`workflows.multi_anatomy.stage1_landmark_v19` verifies candidate maps and constructs measured evidence. `stage1_landmark_v19_features` reproduces the pre-head features. `stage1_landmark_v19_evaluate` independently recomputes native and fixed correctness for each candidate.

**Criterion.** Reproduce every eligible primary candidate on the original measured indices and recover compatible neural descriptors.

### 1.0 Quantities

| Symbol | Definition | Source |
|---|---|---|
| `z_i` | L1–L5 or unresolved designation of G0 node `i` | Sealed completed assignment |
| `p_{ij}` | Nine signed offset probabilities, ordered from −4 to +4 | Sealed V17 R2 E2 edge |
| `s_i`, `d` | Corrected longitudinal cluster location and fitting-derived lumbar spacing in mm | Sealed geometry priors |
| `N` | Fixed node count of one anatomy | Frozen E2 graph |
| `B` | Fixed reference bin support, qualified native vertices, or common physical support | V17 evaluator archive |

### 1.1 Method

- Reconstruct emitted arrays from G0 membership and candidate assignments. Verify candidate point hashes and compare F0 with its archived emitted array.
- Keep exact V18 candidate identities and raw provenance. E0, R1 and R3 retain their own measured geometry and enter only as experimental comparators.
- Recover semantic mean, median, quantiles, entropy, margin and disagreement occupancy. Reuse the original family, track, confidence, geometry and support fields. Add robust embedding dispersion, covariance, nearby same-part separation, physical fragment sizes, 3 mm occupancy and supported principal axes. An axis of a sufficiently planar observed surface is a normal proxy. Local curvature is unavailable.
- Recover 56 features from the frozen J-Long context MLP. Export the mean, maximum and standard deviation for 168 values per cluster. Preserve checkpoint-local feature coordinates.
- Trace measured raw returns through the exact 1.5 mm voxel membership. Join archived row, column, frame, image hashes, confidence, NONE probability, pose and lane. Use 8 mm origin and 12° beam-direction cells as a descriptive count of distinct views. Record within-lane center and extent. These cells do not establish independent measurements.
- Export median normalized echo intensity, contrast against samples four pixels on either side, the anterior–posterior intensity difference as a shadow proxy, predicted depth and margin over NONE. The archive lacks the full depth distribution, so depth uncertainty and competing surface peak margins are unavailable. The actor reads only measured pose keys from the supervision file. Acoustic statistics are inspection-only and carry no absolute-level preference.

### 1.2 Setup

| What | Value | Spec |
|---|---|---|
| Baseline commit | `0d6aa2d861f17128dba8a3cd2ff7e30f383270e3` | V18 |
| V19 protocol SHA-256 | `494ab1ab7c8293b1c9fb7fc53f971c1b5b3e91f8f172c0d329f8b98c287df858` | `experiments/multi_anatomy/stage1_model_b_v19/protocol.json` |
| Inputs | `artifacts/stage1-model-b-v18/actor/R2`, `artifacts/stage1-model-b-v17-20261211/evaluation`, `artifacts/stage1-model-a-v3-20261211/supervision` | Sealed files identified per case |
| Checkpoints and splits | Four sealed V17 outer-fold checkpoints plus final D28 checkpoint. A2 routing follows the V17 plan | `actor/*.json` and `neural/*.json` |
| CPU actor | 55357999 array and 55358414 array, one core per shard | `stage1_model_b_v19_actor.sh` |
| Descriptor recovery | 55358262 and 55358412, one NVIDIA L4 and one CPU core per job, V17 `high` matmul precision | `stage1_landmark_v19_features` |
| Evaluator | 55358263 and 55358420 | D28 method lock precedes historical jobs |

See [exact commands](../../experiments/multi_anatomy/stage1_model_b_v19/REPRODUCE.md).

### 1.3 Results

| Cohort | Cases retained | Nodes | E2 edges | Candidate maps | Validated 168-d descriptors |
|---|---:|---:|---:|---:|---:|
| D28 | 28 | 1,376 | 3,377 | 772 | 1,376 |
| Calibration | 4 | 185 | 448 | 89 | 185 |
| Retrospective | 12 | 575 | 1,410 | 306 | 575 |
| Total | 44 | 2,136 | 5,235 | 1,167 | 2,136 |

**Verdict.** All 44 R2 archives and 1,167 candidate metrics reproduced. CPU float32 differed from the original GPU numerical path. The L4 replay with V17 precision reproduced stored probabilities and embeddings exactly. The replay features were exported for inspection and were outside the selector.

### 1.4 Reading it

- Direct evidence includes the measured pose, normalized raster and registered point samples. Model A confidence and semantic probabilities are model outputs.
- There was no new fitting. Held outcomes, reference identities and evaluation masks enter only the evaluator.
- All 44 anatomies retain development exposure. The four-fold routing is inherited from V17.

### 1.5 Files

| File | Contents |
|---|---|
| `actor/*.json` | Point and archive hashes, node evidence, observation provenance, E2 probabilities, energy terms and decisions |
| `neural/*.json` | Checkpoint hashes, measured-cloud hashes, comparison tolerances and 168-dimensional vectors |
| `evaluator/*.json` | Native and fixed measurements for every scored candidate |
| `inventory/*.json` | Measured candidate identity, raw provenance, completed map and original admission |

## 2. Energy and ablation — Does measured evidence order existing candidates?

`stage1_landmark_v19_factors` scores every admitted completed map. Lower energy is preferred. Only the evaluator compares that ranking with observed correctness.

**Criterion.** Positive lower 95% paired anatomy-bootstrap bound for D28 F4 discrimination relative to frozen S2, accompanied by an emitted-map improvement under preservation.

### 2.1 Method

```text
E = U + V + O + 0.20 G + 0.20 A
```

- F1 reproduces V16 `costs` and `energy` divided by `N`. `V` uses the existing offset log-probability ratios, 0.001 floor, fragment adjustment and degree normalization. `O` is the existing 0.5 soft inversion term within eligible tracks. The unresolved cost retains its original 3.0 coefficient. Every scored map is checked against the original energy function.
- F2 scales unresolved `U` by `1+0.25(2r_i-1)`, where `r_i` averages the median semantic margin, inverse robust embedding dispersion `1/(1 + median centered L2 distance)`, and the largest connected spatial fragment fraction. Assigned unary cost is zero at all five lumbar levels. The separate F2-edge control reweights the signed edge term by bounded center precision with the same total edge-weight mass.
- F3 adds `G`. A family first contributes one median `s_i` per level, including when split into fragments. With at least three observed families, each is compared to the median of the others, scaled by `0.35d`, using `ρ(x) = x²/(1+x²)`. Group cost is the mean of these residual costs. Sequence cost compares observed spacing from at least two shared families at adjacent *occupied* slots and respects skipped slots. The group sum plus 0.25 times the sequence sum is divided by five. Absent families have no explicit penalty. This tests higher-order longitudinal geometry. Lateral and posterior geometry are exported descriptors and do not enter this factor.
- F4 adds `A`. Measured Sacrum hypotheses within 2 mm are deduplicated by support. Each complete map chooses one admissible hypothesis for its caudal group under the frozen standardized start gap, bias and admission limit. Its cost is the smallest `ρ` of the admissible residuals, or 1 when unavailable. Anchor position is perturbed by half its archived uncertainty in either direction for sensitivity only. C1 availability remains diagnostic.
- Shift a complete assignment while remaining within L1–L5 and `U`, `V`, `O`, and `G` remain equal. Relative evidence has no independent absolute preference. Multiple measured geometry factors may still share information. The ablations assess incremental value in this model.
- F5 requires a total margin of 0.02, plausible measured absolute admission under all three scenarios, a total assigned vertex count of at least 98% of the original map’s assigned count, votes from two of edge, group and anchor, and unchanged top rank under individual ±20% factor perturbations. Otherwise emit the exact R2 map. The count guard allows new assignments to offset removals. The disagreement receipts identify individual removed and added clusters. Bounded scores are unnormalized energies.

### 2.2 Setup

| What | Value |
|---|---|
| Pool | All 1,167 archived completed maps on their own V17 R2 geometry |
| Ranking comparator | Frozen S2 top map of the same pool, with archived S2 scores and deterministic ties |
| Pair benchmark | Both candidates have numeric S2 scores and differ by at least 10 qualified native correct points |
| Pair statistics | Correct direction earns 1, tie 0.5. Macro first averages within anatomy. 10,000 paired anatomy bootstraps, seed 61 |
| Factor controls | Remove rich unary adjustment, group, anchor or signed probabilities individually. The no-edge control retains track order |
| Fixed arms | The fixed-pool routine scores all candidates. F0 and F5 emit a single map each |

### 2.3 Results

All counts are D28 on 35,401 native vertices, 51,113 fixed full bins and 17,592 fixed lumbar bins.

| Arm | Native correct | Fixed full | Fixed lumbar | Native top 3 / top 5 oracle | Pair wins, anatomy macro |
|---|---:|---:|---:|---:|---:|
| F0 exact R2 | 28,652 | 43,920 | 11,479 | — | — |
| S2 top | 29,821 | 44,318 | 11,877 | 30,337 / 30,347 | 74.93% |
| F1 V16 energy | 27,435 | 43,358 | 10,917 | 27,623 / 27,635 | 71.06% |
| F2 rich unary | 27,435 | 43,358 | 10,917 | 27,623 / 27,639 | 70.99% |
| F2-edge precision control | 27,435 | 43,358 | 10,917 | 27,623 / 27,639 | 70.94% |
| F3 plus groups | 27,400 | 43,350 | 10,909 | 27,528 / 27,640 | 71.25% |
| F4 complete | 27,398 | 43,351 | 10,910 | 27,593 / 27,632 | 72.51% |
| F4 without rich unary | 27,398 | 43,351 | 10,910 | 27,593 / 27,632 | 72.89% |
| F4 without groups | 27,587 | 43,431 | 10,990 | 27,625 / 27,630 | 71.99% |
| F4 without anchor | 27,400 | 43,350 | 10,909 | 27,528 / 27,640 | 71.25% |
| F4 without signed edges | 27,398 | 43,352 | 10,911 | 27,600 / 27,617 | 71.15% |
| F5 conservative | 28,652 | 43,920 | 11,479 | — | — |

**Verdict.** F4 loses 569 fixed lumbar bins and 1,254 native correct points against F0. Its pair discrimination does not clear S2. F5 accepts zero replacements.

### 2.4 Reading it

- Among 7,819 D28 matched pairs, F4 trails S2 by 2.41 pp [−5.88, +0.65]. The strongest native candidate has median rank 7.5 under F4 and 2.5 under S2. It ranks first on six anatomies under F4 and ten under S2.
- Among 50 exact-shift pairs across 19 anatomies, F1–F3 tie every pair. Measured Sacrum raises F4 to 69.85% versus S2 at 72.92%. Among the 6,791 grouping-difference pairs, F4 scores 71.53% versus 74.66%. On the 7,499 assigned-support-difference pairs, the scores are 73.51% and 75.11%.
- Against their respective drop-factor controls, the group, anchor and signed-edge factors add +0.53, +1.26 and +1.37 pp in D28 macro pair judgment. The group factor simultaneously costs 80 top-map lumbar bins. Rich unary and precision weighting leave F1 top-map scores unchanged. Rich unary lowers F4 macro pair wins by 0.38 pp.
- The conservative rule rejects 22 alternatives for fewer than two favorable families, seven for anchor instability, five for margin and one for perturbed rank. The original is the minimum on nine cases. The factor margin is a decision heuristic and was never calibrated as probability.

### 2.5 Files

| File | Contents |
|---|---|
| [Per anatomy](PHASE1_MODEL_B_V19_PER_ANATOMY.csv) | F0, S2, F1–F5, drop-factor arms, denominator, preservation and regret |
| [Per cohort](PHASE1_MODEL_B_V19_PER_COHORT.csv) | Pooled, macro, median, worst-case, assignment and paired uncertainty |
| [Pairwise](PHASE1_MODEL_B_V19_PAIRWISE.csv) | Matched pair strata, ties, margins and paired uncertainty |
| `actor/*.json` | Candidate energy and factor decomposition, chosen anchors, groups, changed edges and shared-assigned energy |

## 3. Preservation and outcome — Can selection alone satisfy the gate?

**Criterion.** F5 requires a positive D28 lumbar gain on at least two anatomies, full identity maintained, at least 99% preservation in both scopes, no new lumbar catastrophe and no historical full or lumbar loss. Compare separately with same-representation F0 and archived E0. Catastrophe means crossing below 20% fixed lumbar correctness.

### 3.1 Method

Select one sealed map per anatomy in an evaluator-only multiple-choice MILP. Restrict simultaneously the number of damaged full and lumbar matched bins to the floored fraction of previously correct matched bins. Exclude any candidate newly catastrophic against the reference. Optimize each identity objective with the other as tie break. The joint promotion feasibility test includes the four damage constraints, catastrophe exclusions against both baselines and exact fixed-domain improvement thresholds. An optimal result certifies the frozen inventory search.

### 3.2 Setup

| What | Value |
|---|---|
| D28 evaluator job and lock | 55358263, `d28_lock.json` |
| Final evaluator | 55358420 |
| Preservation budgets | 0, 25, 50 and 100 basis points |
| Full / lumbar fixed denominator | D28 51,113 / 17,592. Calibration 8,190 / 2,998. Retrospective 23,485 / 7,548 |
| Native denominators | R2 35,401 / 6,519 / 14,797. Retained E0 33,796 / 6,268 / 14,083 |

### 3.3 Results

| Cohort | E0 full / lumbar correct | F0 and F5 full / lumbar correct | F4 full / lumbar correct | F5 native correct | F5 vs E0 preservation full / lumbar |
|---|---:|---:|---:|---:|---:|
| D28 | 45,058 / 12,607 | 43,920 / 11,479 | 43,351 / 10,910 | 28,652 / 35,401 | 93.74% / 83.02% |
| Calibration | 7,221 / 2,198 | 7,393 / 2,262 | 7,409 / 2,278 | 6,079 / 6,519 | 96.03% / 87.68% |
| Retrospective | 20,103 / 4,874 | 20,733 / 5,129 | 20,146 / 4,542 | 12,208 / 14,797 | 97.27% / 91.34% |

| D28 same-R2 maximum damage fraction | Best fixed full | Best fixed lumbar | Gross gain | Gross damage |
|---|---:|---:|---:|---:|
| 0% | 45,171 | 12,730 | 1,251 | 0 |
| 0.25% | 45,178 | 12,737 | 1,261 | 3 |
| 0.5% | 45,238 | 12,797 | 1,357 | 39 |
| 1% | 45,238 | 12,797 | 1,357 | 39 |

**Verdict.** Both advancement gates fail. The R2 inventory can improve R2 under simultaneous preservation. No selection from this inventory satisfies the joint E0 promotion requirements on any cohort. D28 is infeasible before the damage constraints because s1123 reaches only 42 / 687 fixed lumbar bins even with its best sealed map. E0 has 211 / 687 there. The generation budget was unused.

### 3.4 Reading it

- F5 gain and damage are both zero against same-representation F0 across all domains. Against E0 on D28, it gains 1,350 and damages 2,815 shared full bins. It gains 889 and damages 2,136 shared lumbar bins. s1123 and s1379 are newly catastrophic against E0.
- F4 D28 gains 1,113 and damages 1,682 lumbar bins vs F0. It preserves 9,797 / 11,479 (85.35%). Fixed lumbar paired gain is −3.23 pp [−15.25, +8.95]. New F4 catastrophes are s0058, s1029 and s1361.
- The D28 native candidate oracle has 32,040 / 35,401, and the perfect cluster oracle has 33,955 / 35,401. F5 leaves 3,388 native candidate-to-output points. F4 leaves 4,642.
- At 1% simultaneous same-R2 damage the historical oracle reaches 7,444 full and 2,313 lumbar on calibration and 21,031 full and 5,427 lumbar on retrospective. Its selections never return to the actor.

### 3.5 Files

| File | Contents |
|---|---|
| [Oracle frontier](PHASE1_MODEL_B_V19_ORACLE_FRONTIER.csv) | Both optimization objectives, damage budgets, certificates and selection receipts |
| `results/summary.json` | Full gate, pairwise and bootstrap results, all cohort and oracle tables |

## 4. Difficult cases — Which factors explain the proposed change?

**Criterion.** Trace every listed case on its own frozen geometry. Use the full-pool candidate oracle and structurally constrained oracle only for diagnosis.

### 4.1 Method

Compare F4 to F0. Changed assignments identify the relevant incident relationships, observed families and absolute hypotheses. Differences listed below use proposal minus original, so a negative term favors the proposed map. `ΔU` accounts for assigned support, `ΔV` for signed evidence, `ΔG` for group geometry and `ΔA` for anchor compatibility. The total also includes the track order term. The original fallback passes through all 44 cases exactly.

### 4.2 Setup

Every row uses the sealed R2 candidates and exact actor/evaluator receipts from §1. The most accurate native candidates and ideal assignments can differ from the most accurate fixed-lumbar maps.

### 4.3 Results

| Case | F0 → F4 → F5 native | Pool / ideal constrained native | Changed clusters | ΔU / ΔV / ΔG / ΔA | F4 fixed lumbar gain / damage | F5 decision |
|---|---:|---:|---:|---|---:|---|
| s1379 | 4 → 1,621 → 4 | 1,928 / 1,920 | 52 | −.694 / +.065 / +.050 / −.096 | 656 / 1 | Fewer than two factor votes |
| s1391 | 2 → 819 → 2 | 887 / 886 | 28 | −.604 / +.080 / +.009 / −.002 | 290 / 0 | Fewer than two factor votes |
| s1372 | 83 → 83 → 83 | 614 / 935 | 3 | −.066 / +.012 / −.002 / .000 | 0 / 0 | Fewer than two factor votes |
| s1123 | 0 → 14 → 0 | 86 / 1,157 | 49 | −1.072 / +.155 / +.038 / +.042 | 11 / 0 | Fewer than two factor votes |
| s1233 | 697 → 670 → 697 | 779 / 1,234 | 1 | .000 / −.020 / −.008 / .000 | 0 / 19 | Perturbed ranking reverses |
| s1405 | 898 → 898 → 898 | 898 / 1,238 | 0 | .000 / .000 / .000 / .000 | 0 / 0 | Original minimum |
| s1403 | 1,544 → 1,544 → 1,544 | 1,545 / 1,552 | 0 | .000 / .000 / .000 / .000 | 0 / 0 | Original minimum |
| s0519 | 1,107 → 1,288 → 1,107 | 1,288 / 1,283 | 12 | −.668 / +.109 / +.032 / −.080 | 2 / 0 | Fewer than two factor votes |
| s0058 | 878 → 81 → 878 | 878 / 872 | 41 | −.850 / +.134 / +.038 / −.000 | 7 / 417 | Fewer than two factor votes |
| s0720 | 804 → 804 → 804 | 806 / 796 | 0 | .000 / .000 / .000 / .000 | 0 / 0 | Original minimum |
| s0344 | 1,493 → 556 → 1,493 | 1,493 / 1,499 | 35 | −.769 / +.118 / +.015 / +.033 | 0 / 471 | Fewer than two factor votes |
| s0763 | 1,295 → 1,200 → 1,295 | 1,298 / 1,282 | 23 | −.725 / +.112 / +.041 / +.086 | 1 / 45 | Perturbed anchor loses admission |

**Verdict.** The same reduction in unresolved cost favors useful fills on s1379 and s1391 and damaging broad assignments on s0058 and s0344. The conservative rule prevents both outcomes. Identification of s1123 is limited by candidate availability in the frozen pool.

### 4.4 Reading it

- s1379 and s1391 had usable alternatives. Their signed and group terms prefer the sparse original because assigning a difficult node adds incident relationship and group residuals. The reduced unresolved penalty rewards the additional coverage with little independent discrimination.
- s1372 is selection- and generation-limited. F1 reaches 321 native correct points, but the group and anchor terms do not move the best available 614-point map to the top. E2 structural capacity of 935 leaves additional headroom.
- s1233 has weak candidate headroom and a destabilizing one-cluster change. s1405 attains its entire current pool ceiling. The constrained ideal assignments use evaluator information and a different feasible set, so the ideal and pool oracle values need not be ordered.
- Perturbations preserve the admitted anchor for all three s0519 scenarios, selecting a physically different anchor for one scenario under the original map. The absolute and coverage gains are insufficient under the other-family rule. s0763 loses one admissible scenario entirely.
- s1403 and s0720 retain their already strong maps. The V17 E5 ranking failure on s1403 does not recur under F4.

### 4.5 Files

Actor receipts retain group membership, anchor residuals across hypotheses, affected edges and node evidence for the proposed and chosen maps. Evaluator receipts retain the corresponding candidate IDs and matched-support changes.

## 5. Execution and next scientific decision

**Criterion.** Finish the frozen-pool study, preserve replay compatibility and use the preregistered generation gate.

### 5.1 Method

Reuse the existing Pipeline Replay and its calibrated B-mode rendering. The V19 selector uses the exact V17 R2 geometry, loads the factor-derived labeling array from an actor payload, and opens evaluator data only in reference mode. Display measured node, edge, group and anchor evidence in the factor inspector.

### 5.2 Setup

The [reproduction commands](../../experiments/multi_anatomy/stage1_model_b_v19/REPRODUCE.md) include CPU, descriptor, evaluator, regression, Chromium and package entry points. The review manifest verifies original indices, geometry and final labels across all 44 payloads.

### 5.3 Results

The actor took 122.9 summed CPU seconds across the 44 cases, including archive checks and the CPU verification attempt. The L4 replay took 66.4 summed seconds for all neural descriptors. Final historical evaluation took 3.9 seconds within its job. The established V16–V19 regression suite passed 50 tests in job 55358435. The first regression run used an out-of-range synthetic anchor for both test assignments and failed one assertion. Correcting the fixture to compare two admissible assignments left the protocol and actor receipts unchanged. Jobs 55358436 and 55358440 verified all 44 viewer payloads and 37,405 frame slots. Chromium verified case and reconstruction switching, graph evidence, labels, playback, D28, calibration and retrospective frames, native pixels and depth at device-pixel ratios 1 and 2, and the evaluator-only fetch. Screenshots are in `verification/`.

**Verdict.** Preserve Model A V3 A2 as reconstruction champion, archived E0 as end-to-end champion and official R2/G0 under its separate protocol.

### 5.4 Reading it

- The next scientific test should measure whether independent observed support can distinguish credible additions from assignment expansion on the *same* support. Use a matched-support benchmark with explicit omitted-support costs before enlarging the actor search. The present result gives no basis for automatic continuation.
- No Model A, B or C weights were trained. No held identities or existing pipeline decisions were used as factor inputs. The R2 selected map served as the experimental exact no-change option.
- All 44 anatomies retain development exposure. Clinical validation remains `NOT_ESTABLISHED`. Phase 1 remains open. Phase 2 stayed outside scope.

### 5.5 Files

`MODEL_B_V19_ANATOMICAL_FACTOR_GRAPH_REVIEW.zip` contains the offline viewer under `viewer/index.html`, separate actor and evaluator evidence, regression logs and checksummed manifests.
