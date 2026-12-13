# Phase 1 Model B V22 — Landmark-conditioned anatomical graph reasoning

V22 tested whether the posterior L5–S1 observation from the existing C1 detector can supply absolute identity before selection of a complete anatomical map. The experiment held Model A, Model B, measured geometry, G0, E2, signed relationship predictions, and the 1,167 eligible V21 maps fixed.

## Result

**Replicated C1 on all four D28 folds. The locked emitter retained all 28 R2 maps, so the advancement gate failed and candidate generation remained closed.**

| Step | Criterion | Observed |
|---|---|---|
| Detector replication | Four held folds with exact original reproduction | 28 held anatomies, 22 accepted spatial modes |
| Landmark propagation | Additional held improvement with preservation | Unrestricted P5 changed lumbar correctness by −222 bins in the additional 21, with two new catastrophes |
| Guarded emission | Additional gain, ≥99% preservation, zero new catastrophes | 0 net bins, 100% same-R2 full and lumbar preservation, zero new catastrophes |

Across the original seven, unrestricted multi-path inference recovered 378 lumbar bins with zero damage. Direct association already identified the largest recovery on s1391 and the new cohort revealed serious failure modes. Further work should evaluate landmark identity and graph correspondence against verified wrong-gap and competing-mode cases before enlarging the candidate search.

## 1. Baseline and detector replication — does C1 localize on the rest of D28?

`workflows.multi_anatomy.stage1_landmark_v22_detector` reuses the V15.2 detector and finite-slab supervision with the V17 D28 partitions.

**Criterion.** Reproduce the original seven, cover all 28 D28 anatomies with anatomy-held detection, and exclude the seven corresponding held anatomies from each fold's weight fitting and calibration. Recognition and localization are diagnostic.

### 1.1 Method

Each C1 fit uses a normalized B-mode image, the 37,059-parameter convolutional detector with two margin heatmaps, 1,000 AdamW updates, the archived V15.2 sampler and loss, and anatomy-balanced supervision. The original C1 threshold search uses 0.35, 0.50, 0.65, 0.80 and 0.90 on four inner calibration anatomies. No graph outcomes enter those decisions. V15.2 supervision reproduces the original finite-slab protocol. The V15.4 acquisition-compatible geometry serves the evaluator. Missing margins and competing modes are retained in the detector audit.

### 1.2 Setup

| Item | Resolved value |
|---|---|
| Starting revision | `94adc14b7a08d97dc358a2a905bcb0f88944bacc` |
| Artifact root `ROOT` | `/blue/lampotan/share/vinhnguyen1/cssalt-sonogym/artifacts` |
| Output `OUT` | `$ROOT/stage1-model-b-v22` |
| Public B-mode and annotations | `$ROOT/stage1-model-b-v15-2-20261209/{public,annotations}` |
| A2 frame alignment | V17 plan and A2 per-frame hashes, frame IDs, lane IDs, origin and basis at an absolute tolerance of 1e-6 |
| Fold order | 0, 2, 3 for replicas and the original fold 1 for reproduction |
| Fitting and calibration | 17 weight fitting, four calibration and seven detector-held anatomies in each fold |
| Training / lock / held inference | Slurm `55477877`, `55478323`, `55478324` |
| Scope | 44 scenes, 37,405 synchronized frames, 28 D28 held detector routes, 16 historical scenes with no eligible C1 route |

Use the tracked config and run from the pinned checkout through the project runtime. Each replica `fold` is one of `fold-0`, `fold-2`, `fold-3`. The graph lock is written after all fits complete and before the 21 additional actor predictions are generated.

```bash
python -m workflows.multi_anatomy.stage1_landmark_v22_detector "$ROOT" "$OUT" fit "$fold"
python -m workflows.multi_anatomy.stage1_landmark_v22 "$ROOT" "$OUT" lock
python -m workflows.multi_anatomy.stage1_landmark_v22_detector "$ROOT" "$OUT" held "$fold"
```

The GPU wrapper `hpg/jobs/stage1_model_b_v22_c1.sh` runs each action as a three-task array with two concurrent elements, two CPUs and one GPU per element. The lock and held array had an `afterok` dependency on the preceding stage.

### 1.3 Results

| Detector-held scope | Matched-window AP | Precision | Recall | Matched L4–L5 false detections | Accepted spatial mode |
|---|---:|---:|---:|---:|---:|
| Original 7 | 0.92520 | 228 / 266 | 228 / 280 | 6 / 30 | 5 / 7 |
| Additional 21 | 0.78673 | 697 / 887 | 697 / 1,036 | 4 / 157 | 17 / 21 |
| Combined D28 | 0.81651 | 925 / 1,153 | 925 / 1,316 | 10 / 187 | 22 / 28 |

Full-scan AP was 0.92122, 0.77551 and 0.80763 across the same three scopes. The additional held routes produced 148 matched-window detections on 3,026 sacral hard negatives and no detections on 630 other lumbar-gap negatives. In all 44 scans, 2,529 of 37,405 frames intersected the strict transition field, 2,273 had paired first-hit visibility, 2,186 had verified echo support and 2,185 qualified. Qualified evidence occurred in 42 of 44 anatomies. In D28, 1,410 of 23,942 frames in 26 anatomies qualified under the V15.4 proxy. The threshold is the per-fold V15.2 policy, and the machine-readable detector receipts include per-axis median, P90 and maximum error.

On 623 accepted positive windows in the additional held scope, L5 Euclidean localization error had median 1.85 mm, P90 6.01 mm and maximum 48.04 mm. S1 error was 2.84, 18.49 and 47.05 mm. Midpoint error was 2.17, 13.32 and 47.49 mm. Absolute median errors along cranial, lateral and posterior axes were 1.18, 0.38 and 0.96 mm for L5 and 1.71, 0.39 and 1.89 mm for S1. Only qualified matches passing margin checks enter these summaries. They do not measure the lateral gap between one observed region and the full anatomical region. On s1391 this latter lateral displacement was −22.04 mm.

| C1 fold | Detection threshold | CUDA training time | Checkpoint SHA-256 |
|---|---:|---:|---|
| 0 | 0.50 | 19.24 s | `c8e8c33cca1f15a456abb96991f16f41604581335c3fdad71192939a11d9073d` |
| 1, archived | 0.35 | 19.29 s | `228bd9b653b31f5076ce88da96af158c6fa201cd0d971ca94eb501c9e22a1bd8` |
| 2 | 0.50 | 19.05 s | `6363d81603478e8953cb6acece49d9fbea83a8a11d3a76f863e694365f7fb108` |
| 3 | 0.80 | 17.45 s | `e4ba003ac836e9e668dd7d32b4f03f9a7d47e762817f8abefc777c630dde7e82` |

Each fit processed 42,000 center-window exposures and used 402,473,984 peak CUDA bytes on NVIDIA L4 with Torch 2.5.1 and CUDA 12.1. Across 44 cases, actor elapsed time summed to 23.76 seconds and evaluator case elapsed time to 90.56 seconds across three CPU shards.

**Verdict — detector reproduction and split coverage passed.** The 21 additional held anatomies had lower matched-window AP and recall than the original pilot.

### 1.4 Reading it

- The original seven form the reproduction and method-development scope. The additional 21 form the test of the locked graph rules.
- AP and recall count frames. An accepted spatial mode additionally needs measured support across lanes. Phase 1 remains development-exposed.
- Full-scan and complete matched-window recognition have different denominators. The scan is the unit of spatial-mode availability and the anatomy is the unit of paired inference uncertainty.
- Geometric first-hit visibility and qualified paired margin echoes are tracked separately under the V15.4 proxy reference.

### 1.5 Files

| File | Contents |
|---|---|
| `results/detector_lineage.json` | Fit, calibration and held anatomy IDs, exact checkpoint hashes, inference seals and thresholds |
| `results/detector.csv` | Full-scan and matched-window frame metrics and hard-negative confusion |
| `results/observability.csv` | Geometric, first-hit and paired echo availability across all 44 |
| `evaluator/s*.json` | Per-axis error, spatial mode composition and matched-window score receipts |

## 2. Inference — does absolute evidence travel beyond a directly associated node?

`workflows.multi_anatomy.stage1_landmark_v22_graph` builds the association profile and computes graph marginals independently of every candidate.

**Criterion.** Compare direct association, distribution-aware single-path inference, and multi-path inference on equal candidate inventories. Measure matched common-support discrimination, accuracy by graph distance, incorrect high-confidence levels, ambiguity, and exact V21 hard-path reproduction.

### 2.0 Quantities

| Symbol | Definition | Source |
|---|---|---|
| `z_i` | State of measured node i in U, L1, L2, L3, L4, L5 | Sealed R2 cluster |
| `p_e` | Full nine-offset probability vector from −4 to +4 | Frozen directed E2 prediction |
| `h` | One L5 node and observed spatial mode, or the null hypothesis | Candidate-independent Model C association |
| `c_h` | Standardized local L5 margin compatibility residual | Fitting-derived family offsets and observation extent |
| `b_i`, `b_i^0` | Six-state marginal with and without Model C | One of P3, P4 or P5 |
| `w_i` | Number of original measured vertices in a node | Frozen membership |
| `d_i(l)` | Change in conditional lumbar-level support due to C1 | Difference of marginals conditional on assignment |

### 2.1 Method

Per detected mode, candidate-independent association compares the local observed pair with TP, SAP and SP clusters using fitting-derived family offsets, longitudinal displacement, lateral and posterior residuals, and robust local extent. It retains at most two L5 associations per track under cost 2.5, flags a gap of at most 0.35 as competing, and records the S1 residual against each measured Sacrum region. C1 scores are used as bounded evidence weights. S1 residuals are available for inspection and share their evidence source with Sacrum geometry.

The unary prior gives U a weight of 0.20 and each lumbar state a weight of 0.16. Each measured Sacrum region contributes a robust standardized absolute cost. The Sacrum unary averages over the same admitted measured regions for the scene. Its bounded log weight uses half of the 0.8-nat absolute scale. A Model C mode and node hypothesis uses the other half through the positive L5 log factor (0.4\,\mathrm{confidence}_h/(1+c_h)) at its associated node. The normalized mode mixture reserves 25% for a null C1 hypothesis. Each non-null draw contributes its unary once. The Sacrum factor uses averaged compatibility as a fixed approximation to uncertainty in the regional anchor.

For an assigned pair, the frozen signed edge potential is

$$
\psi_e(z_i,z_j) = \exp\left(3w_e\,\left[\log\max(p_e(z_j-z_i),0.001)-\max_d\log\max(p_e(d),0.001)-o_e(z_j-z_i)\right]\right).
$$

Here (w_e\) is fragment- and degree-adjusted V19 edge weight with floor 0.015. The 0.5 order cost (o_e\) applies to offsets that oppose measured, same-track order when separation reaches 0.65 times fitting-derived spacing. A pair involving U is neutral. A selected near-aligned three-track wedge replaces its two pair factors with a single ternary factor. It allocates 15% of that factor's assigned-state log weight to equal-level consistency. The U slice retains the pair potentials.

P4 propagates the full signed distribution on a candidate-independent strongest route for each possible L5 seed. P5 computes exact sum-product within each acyclic factorization, then averages up to four distinct diversified spanning forests. The alternative forests share observations and are averaged once. Their marginals are an approximation to graph-wide support. Finite-domain and Sacrum-only effects are canceled in the candidate score. A connected path without C1 produces no C1 attribution. Signed edge compatibility on fully assigned nodes depends on differences and anatomical order.

$$
d_i(l)=b_i(l\mid z_i\ne U)-b_i^0(l\mid z_i\ne U),\qquad d_i(U)=0.
$$

$$
\mathrm{score}(C,B) = \frac{\sum_i w_i\big[d_i(C_i)-d_i(B_i)\big]}{\sum_i w_i}.
$$

The score records common-support reassignments, additions, and removals independently. It uses the C1 marginal contrast once. S2 and the original graph costs are not added to the same score. The uncalibrated level beliefs and their entropy describe uncertainty under this inference model.

### 2.2 Setup

| Arm | Rule on the frozen pool |
|---|---|
| P0 | Exact R2 output, V21 O0 |
| P1 | Archived V21 joint diagnostic for original fold 1 |
| P2 | Archived V21 E5 with modal signed offset and minimum edge probability 0.65 |
| P3 | Candidate-independent L5 association, without relative propagation |
| P4 | Candidate-independent deterministic single route with full edge distributions |
| P5 | Sum-product over diversified acyclic factor graphs, averaged over routes |
| P6 | P5 with exact R2 fallback and prespecified uncertainty checks |

```bash
python -m workflows.multi_anatomy.stage1_landmark_v22 "$ROOT" "$OUT" actor --workers 3 --shard "$shard"
```

Slurm `55478340` ran all three shards. The graph and threshold files were hashed under Slurm `55478323`. Eligible ownership in the evaluator requires at least six qualified vertices and 80% modal level purity. Matched pair strata use at least ten native labels of difference on common support and a C1 information contribution of at least 0.004 nats on at least one changed node. Paired 95% intervals use 10,000 anatomy bootstrap draws with seed 61.

### 2.3 Results

| D28 model | Correct qualified node argmax / 551 | Same calculation without C1 | Median conditional entropy, nats | Max C1 information among qualified nodes, nats |
|---|---:|---:|---:|---:|
| P3 | 397 | 395 | 1.5880 | 0.001382 |
| P4 | 412 | 408 | 1.5647 | 0.002047 |
| P5 | 400 | 397 | 1.5514 | 0.001444 |

The 215 retained association hypotheses covered 25 D28 anatomies when the competing-mode mixture is included. Of 125 hypotheses with eligible ownership, 116 were L5, with 28 of 28 in the original seven and 88 of 97 in the additional 21. The remaining 90 had insufficient qualified ownership for this metric. Each count is a hypothesis, and multiple hypotheses can come from one anatomy or node.

P5 was correct on 19 / 22 nodes at distance zero, 63 / 79 at one hop, 110 / 132 at two hops, 92 / 125 at three hops, 66 / 100 at four hops and 44 / 63 at five or more hops. These strata use the candidate-independent display-route seed. On 13 qualified matched nodes selected by the historical V21 hard-path witness, V21's candidate assignment was correct on 13 and P5's conditional argmax on one. The V21 set is conditioned on a previously selected diagnostic candidate, so that comparison measures a selected scope rather than coverage on all nodes. No conditional argmax in the D28 P3–P5 node benchmark was confidently wrong at the descriptive 0.65 level. Margins were typically weak. At the locked 0.004-nat criterion there were zero informative matched pairs, so an anatomy-macro pairwise comparison against S2 or V20 was unavailable at that operating point.

**Verdict — conditional propagation provided a small node-level change, with insufficient assignment-specific evidence for release.** P4 improved four node argmaxes over its no-C control. P5 improved three and had a lower median entropy than P4.

### 2.4 Reading it

- The route count is the number of distinct paths through the selected forests. Routes often share factors and measured support.
- Reported node argmax uses the conditional distribution over L1–L5, with U mass reported separately. A node with weak conditional preference, substantial U or conflicting hypotheses can remain unresolved.
- A uniform absolute shift of resolved states leaves the relative potential unchanged where both shifts are admissible. Finite-domain occupancy still changes null marginals. The C1 contrast controls for this.
- Observed mode spread is used to widen the uncertainty extent. Detector bias, correspondence bias, and calibrated absolute probabilities remain separate measurement questions.

### 2.5 Files

| File | Contents |
|---|---|
| `reasoning_lock.json` | Checksums recorded before additional held predictions |
| `actor/s*.json` | Association evidence, initial level beliefs, null controls, selected paths, all candidate scores, acceptance and stress receipts |
| `results/associations.csv` | Actual, full ideal and acquisition-compatible associations with evaluator ownership in separate rows |
| `results/propagation.csv` | Matched path/route, coverage, entropy and correctness strata |
| `results/matched_pairs.csv` | Matched-support discrimination against frozen S2 and V20 |
| `results/hard_path.csv` | V21 reachability and unsupported measured point mass |

## 3. Emission and stress — can the graph safely change the fixed map?

`workflows.multi_anatomy.stage1_landmark_v22_evaluate` compares sealed decisions with native and fixed-domain labels, then runs separate ideal-landmark and wrong-gap diagnostics.

**Criterion.** P6 must gain at least 25 fixed lumbar bins in the additional 21, improve at least two of those anatomies, and have a positive lower bound in the paired anatomy bootstrap interval. It must exceed P3 lumbar correctness on that same subset while maintaining fixed full-identity correctness, 99% shared full and lumbar preservation and zero new lumbar catastrophes. The combined D28 result must also improve lumbar, preserve full correctness and both shared scopes, and have zero new catastrophes. A new catastrophe crosses from at least 20% to below 20% fixed lumbar correctness. Historical deployment requires a separately eligible detector route.

### 3.1 Method

P6 considers the full candidate inventory from the P5 ranking. A replacement requires positive scene-wide marginal score, average support of at least 0.025 on changed measured points, at least 60% common assigned measured support, and zero assignment removals. Each changed node needs at least 0.004 nats of C1 information and a contrast no worse than −0.035. With one usable landmark mode the replacement must retain its margin under both signed 5 mm cranial perturbations, deletion of the strongest edge, dominant track, fragment edges and missing intermediate connections. When a competing association exists the policy also tests removal of the strongest landmark link. P6 returns exact P0 on abstention. These rules act on actor data.

Ideal full-region and paired-echo-supported landmarks are evaluated separately for all 44 anatomies. The stress grid displaces landmarks cranially by 0, ±2, ±5, ±10 and ±15 mm. V15.4 geometry supplies evaluator-only L4–L5 inputs. Missing either margin or independent lane corroboration makes the observation unavailable. Competing modes are evaluated jointly during ranking and are ineligible for P6 emission. The measured C1 error distribution from §1 provides the engineering context for these controlled perturbations.

Fixed identity preserves denominators for all reference bins. Native numbering uses the eligible measured points of R2. Shared preservation divides the previously correct matched labels still correct by all previously correct matched labels on the corresponding domain. Comparisons to E0 use the same aligned physical references and keep E0 outside inference. Error attribution distinguishes missing detector route, unavailable localization, inadequate association or propagation evidence, and a fixed-pool ceiling.

### 3.2 Setup

| Item | Resolved value |
|---|---|
| Maps and geometry | `$ROOT/stage1-model-b-v19/{actor,inventory}` and `$ROOT/stage1-model-b-v21/{actor,evaluator,bridge}` |
| Fixed domain | `$ROOT/stage1-model-b-v17-20261211/evaluation/s*.npz` |
| Reference landmarks | `$ROOT/stage1-model-b-v15-4-20261210/annotations` |
| Actor, evaluation and review | `55478340`, `55479065`, `55479088` |
| Comparators | Exact R2, native-optimal actor candidate oracle, perfect cluster oracle, V19 F4, V20 S6, S2 and E0 |
| Released decision | P6 only. P3 through P5 and every ideal-landmark or oracle output serve diagnosis |

```bash
python -m workflows.multi_anatomy.stage1_landmark_v22_evaluate "$ROOT" "$OUT" cases --workers 3 --shard "$shard"
python -m workflows.multi_anatomy.stage1_landmark_v22_evaluate "$ROOT" "$OUT" summarize
```

### 3.3 Results

| Arm | Original 7 native / 8,586 | Original 7 fixed full / 12,514 | Original 7 fixed lumbar / 4,093 | Additional 21 native / 26,815 | Additional 21 fixed full / 38,599 | Additional 21 fixed lumbar / 13,499 | D28 fixed lumbar / 17,592 |
|---|---:|---:|---:|---:|---:|---:|---:|
| P0 | 7,265 | 10,995 | 2,919 | 21,387 | 32,925 | 8,560 | 11,479 |
| P1 | 8,276 | 11,373 | 3,297 | 21,387 | 32,925 | 8,560 | 11,857 |
| P2 | 7,265 | 10,995 | 2,919 | 21,387 | 32,925 | 8,560 | 11,479 |
| P3 | 7,916 | 11,205 | 3,129 | 19,908 | 32,098 | 7,733 | 10,862 |
| P4 | 8,085 | 11,285 | 3,209 | 21,174 | 32,773 | 8,408 | 11,617 |
| P5 | 8,266 | 11,373 | 3,297 | 21,332 | 32,703 | 8,338 | 11,635 |
| P6 | 7,265 | 10,995 | 2,919 | 21,387 | 32,925 | 8,560 | 11,479 |
| S2 top | 7,518 | 11,178 | 3,102 | 22,303 | 33,140 | 8,775 | 11,877 |
| Native-optimal candidate oracle | 8,285 | 11,373 | 3,297 | 23,755 | 33,822 | 9,457 | 12,754 |

P1 and P2 are inherited V21 decisions and preserve R2 outside the original seven. The P5 D28 net gain of 156 fixed lumbar bins comprised 1,352 gains and 1,196 damaged bins. The paired anatomical bootstrap interval was −9.54 to +13.16 percentage points across D28, +0.23 to +29.38 in the original pilot and −14.41 to +13.08 in the additional held subset. Additional held P5 introduced lumbar catastrophes on s1374 and s1405. The guard emitted no map changes. The same-R2 paired anatomical bootstrap interval for the P6 fixed-domain difference is exactly zero. P6 retained 93.74% of shared full and 83.02% of shared lumbar labels previously correct under E0 on D28. s1123 and s1379 remain newly catastrophic relative to E0. Component preservation and E0 promotion therefore have different verdicts. P6 achieved 28,652 / 35,401 native, 43,920 / 51,113 fixed full and 11,479 / 17,592 fixed lumbar on D28. The D28 native perfect-cluster oracle was 33,955 and the best existing candidate oracle was 32,040.

| Cohort | P6 native | P6 fixed full | P6 fixed lumbar | Archived E0 fixed full | Archived E0 fixed lumbar |
|---|---:|---:|---:|---:|---:|
| D28 | 28,652 / 35,401 | 43,920 / 51,113 | 11,479 / 17,592 | 45,058 / 51,113 | 12,607 / 17,592 |
| Calibration, fallback only | 6,079 / 6,519 | 7,393 / 8,190 | 2,262 / 2,998 | 7,221 / 8,190 | 2,198 / 2,998 |
| Retrospective, fallback only | 12,208 / 14,797 | 20,733 / 23,485 | 5,129 / 7,548 | 20,103 / 23,485 | 4,874 / 7,548 |

| 44-scene evaluator diagnostic | Native / 56,717 | Fixed full / 82,788 | Fixed lumbar / 28,138 |
|---|---:|---:|---:|
| R2 | 46,939 | 72,046 | 18,870 |
| Native-optimal existing candidate | 51,044 | 73,670 | 20,494 |
| P5 with full ideal landmark | 48,184 | 72,417 | 19,241 |
| P5 with acquisition-compatible landmark | 48,330 | 72,435 | 19,259 |
| P6 with either ideal landmark | 46,939 | 72,046 | 18,870 |

The unrestricted gap stress produced 24 new lumbar catastrophes across 44 and 13,891 lumbar bins of damage. At exact full-ideal geometry P5 gained 1,430 and damaged 1,059. At signed −5 mm it damaged 1,078 bins and at +5 mm it damaged 1,385. At ±15 mm damage was 3,301 and 8,869, respectively. P6 retained R2 in all stress scenarios, including the zero-displacement control. This shows a fail-closed emission policy with zero sensitivity at this operating point.

| Anatomy | Qualified transition frames | C1 status / strongest L5 hypothesis | R2 → P5 → P6 fixed lumbar | Native candidate oracle | Finding supported by the trace |
|---|---:|---|---:|---:|---|
| s1391 | 24 | Spatial mode, C3 with six hypotheses | 0 → 325 → 0 | 887 | P3 already reached 325. V21 hard paths missed 709 measured points. P5's changed-point mean was 0.00251 with 30 changed nodes and too little independent information for P6. |
| s0878 | 35 | Spatial mode, C28 with seven hypotheses | 504 → 545 → 504 | 1,210 | P3 and P5 improved. The single route retained 504. P5 removed 16 assignments, ineligible for P6. |
| s0461 | 41 | Spatial mode, C27 with seven hypotheses | 248 → 260 → 248 | 982 | All three rankings improved by 12. P5 removed five assignments, ineligible for P6. |
| s1379 | 81 | Spatial mode, C43 with nine hypotheses | 1 → 769 → 1 | 1,928 | All three rankings recovered the 769-bin solution. P5's changed-point mean was 0.00069 across 46 affected nodes. |
| s1372 | 37 | No eligible held route | 41 → 41 → 41 | 614 | Ideal and echo-compatible P5 reached 165 lumbar bins. Measured detector availability and the fixed candidate ceiling both matter. |
| s1123 | 40 | Too few accepted detections | 0 → 0 → 0 | 86 | Ideal P5 reached only four lumbar bins. The native perfect-cluster oracle was 1,170. Candidate availability constrains recovery. |
| s1233 | 8 | No eligible held route | 286 → 286 → 286 | 779 | Ideal P5 reached 267. The native perfect-cluster oracle was 1,332. |
| s1405 | 4 | Spatial mode, C4 with ten hypotheses | 302 → 94 → 302 | 898 | P5 gained 69 bins and damaged 277. Ideal and echo-compatible P5 retained 302. P6 rejected the proposal. |
| s0058 | 21 | Spatial mode, C39 with three hypotheses | 461 → 461 → 461 | 878 | Direct association alone dropped to 51. Both propagation controls returned 461. |
| s0344 | 81 | No eligible held route | 707 → 707 → 707 | 1,493 | Unrestricted ideal P5 dropped to 278 and echo-compatible P5 to 236. |
| s1029 | 0 | No multi-lane consistent cluster | 84 → 84 → 84 | 554 | The full ideal map dropped to 24. The acquisition-compatible control retained 84. |
| s1361 | 43 | Spatial mode, C28 with eight hypotheses | 683 → 602 → 683 | 1,558 | P4 retained 683. P5 damaged 81. The drop also occurred with ideal geometry. |
| s1403 | 70 | Spatial mode, C21 with eight hypotheses | 692 → 692 → 692 | 1,545 | P5 selected exact P0. V21's alternative tied the fixed lumbar score. |
| s0519 | 65 | Competing spatial modes, 24 hypotheses | 345 → 287 → 345 | 1,288 | P3 reached 347. P5 gained two and damaged 60. P6 abstained on competing observations. |
| s1374 | 85 | Spatial mode, C47 with seven hypotheses | 564 → 31 → 564 | 1,182 | P5 damaged 533 lumbar bins despite an accepted landmark. |

**Verdict — advancement failed.** Candidate generation stayed closed. The fixed pool contains useful alternatives, but the tested observation and graph evidence did not reliably distinguish safe whole-map corrections. Prioritize independent wrong-gap and landmark-to-structure correspondence checks under controlled observed-region changes before another selector or generation experiment.

### 3.4 Reading it

- Historical calibration and retrospective anatomies do not have an eligible frozen detector route. Their exact fallback and evaluator-only ideal outcomes are reported separately.
- Wrong-gap stress is a simulator engineering intervention. Surviving one perturbation does not establish a clinically safe threshold.
- An ideal landmark cannot make an absent candidate map appear in the frozen inventory.
- Same-R2 preservation measures the replacement behavior. The retained E0 comparison applies a separate promotion gate.

### 3.5 Files

| File | Contents |
|---|---|
| `results/per_cohort.csv` | Native, fixed full, fixed lumbar, paired CI, shared gains/damage and catastrophes |
| `results/per_anatomy.csv` | Complete per-case ablation, candidate ID, oracle regret and preservation |
| `results/sensitivity.csv` | Wrong-gap, missing margin, single-lane, multimode and displacement results |
| `results/summary.json` | Advancement result and runtime |
| `evaluator/s*.json` | Candidate comparisons and node correctness on the fixed evaluator |
| `review/manifest.json` | All 44 measured geometry, candidate and viewer payload hashes |

## 4. Verification and disposition — what is reproducible from the release?

`workflows.multi_anatomy.stage1_landmark_v22_review` extends the existing V21 Pipeline Replay with the original R2 map, V21 joint map, V22 guarded map, per-node beliefs, measured relationships and the selected propagation route.

**Criterion.** The review must account for every anatomy, preserve measured index and frame alignment, and separate actor and evaluator overlays. Run the focused regression and the Chromium replay test. Conditional candidate generation requires §3.

### 4.1 Method

V22 review data use the existing R2 point cloud, original scan frames and calibrated B-mode renderer. Model C margin coordinates use the same display transform as the prior landmark review. Evaluator results live in separate payloads loaded by Reference. The browser also exercises switching reconstructions, switching cases, Scan playback, native pixel integrity and depth ticks.

### 4.2 Setup

```bash
python -m workflows.multi_anatomy.stage1_landmark_v22_review "$ROOT" "$OUT" viewer
node workflows/multi_anatomy/pipeline_replay/verify_scan.js /apps/chrome/bin/chrome \
  "$ROOT/stage1-pipeline-replay-bmode-20261211/before" "$OUT/review/viewer" "$OUT/verification" \
  V17-frozen V18 V19 V20 V21 V22
python -m workflows.multi_anatomy.stage1_landmark_v22_review "$ROOT" "$OUT" package \
  --destination /orange/lampotan/shared/vinhnguyen1/sonogym-v22
```

The previous V21 evaluator, V19 inventory, archive of signed offsets and index checks remain active. Review and tester jobs each request one CPU. Slurm GPU jobs request one GPU and two CPUs per task with at most two concurrent fits or inference tasks.

### 4.3 Results

**Verdict — engineering verification passed and the scientific advancement gate failed.** All 477 Stage 1 regression tests passed under Slurm `55479281`. Chromium under `55479088` verified the 44-case catalog, V22 margin overlays, V21 and V22 per-cloud vertex alignment, graph inspection, separate evaluator fetch, playback, and the original calibrated B-mode display at desktop DPR 1 and mobile DPR 2. The offline ZIP uses the existing viewer entry point and project Orange storage.

| Job | Outcome |
|---|---|
| `55477877` | Three C1 fits and calibration completed |
| `55478323` | Pre-held graph lock completed |
| `55478324` | Three C1 held inference tasks completed |
| `55478340` | Three 44-case actor shards completed |
| `55479065` | Three evaluator shards completed |
| `55479088` | Summary, 44-case export and Chromium completed |
| `55479281` | 477 tests completed |

The first evaluator run `55478838` stopped while writing the receipt because a path variable was shadowed. Replay used the exact same actor outputs and inference lock. The first regression job `55479038` found no pytest in the pinned runtime. The successful run used the historical unittest entry point.

### 4.4 Reading it

- The workflow and result tables are replayable from the pinned artifacts. The report distinguishes observed failures from untested causal mechanisms.
- Model A V3 A2 remains the reconstruction champion. Archived E0 remains the end-to-end champion and R2/G0 the official retained method.
- Clinical validation remains NOT_ESTABLISHED. All 44 anatomies retain development exposure. Phase 1 remains open.

### 4.5 Files

| File | Contents |
|---|---|
| `review/viewer/index.html` | Offline viewer entry point inside the review ZIP |
| `verification/` | Chromium output, screenshots and browser receipt |
| `reasoning_lock.json` | Pre-held lock of the actor rules and exact graph implementation |
| `tests/test_stage1_landmark_v22.py` | Exact tree control, direction, shift behavior, cycles, repeated paths, missing landmarks and actor boundary |
