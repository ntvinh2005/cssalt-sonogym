# Phase 1 Model B V23 — Joint landmark-to-anatomy correspondence

V23 tests whether the two posterior L5–S1 margins determine a useful absolute origin in the measured graph. It freezes Model A V3 A2, Model B V17, all four C1 weights and detection routes, G0, E2, V22 propagation and the 1,167-map candidate pool.

## Result

**The joint interface reduced damage from wrong-gap stress but did not improve guarded end-to-end numbering.**

| Step | Measured result | Decision |
|---|---|---|
| Frozen V22 replay | All 44 scenes reproduced exactly on the scientific fields | Pass |
| Joint correspondence | J5 linked 100 / 108 qualified unique nodes to the correct L5, with 138 nodes proposed | Similar selectivity and lower coverage than J0 |
| Full-region wrong-gap stress | 9 / 44 new lumbar catastrophes under J5 ranking, compared with 24 / 44 under V22 P5 | Improved, residual risk remains |
| Guarded output | No T5 map replacements and no D28 improvement | Do not promote |

Retain the existing configurations. A more reliable local two-margin identity and correspondence measurement is the next bottleneck to test. Additional propagation complexity by itself is unsupported.

## 1. Reproduction and identity — did C1 observe the intended transition?

`workflows.multi_anatomy.stage1_landmark_v23_evaluate` compares the replayed V22 receipts and audits resolved frames and lane-balanced detected modes.

**Criterion.** Exact replay of archived maps, evidence and rank outputs. No absolute landmark identity threshold was calibrated on the held anatomies. Compare the scripted structured test with V22 spatial acceptance on the same modes and wrong-gap controls.

### 1.0 Quantities

| Quantity | Definition | Source |
|---|---|---|
| Qualified L5 node | Frozen measured cluster with at least six qualified lumbar points and at least 80% at level L5 | V17 native evaluator |
| Mode | Lane-supported spatial cluster of accepted, projected C1 margin pairs | V15.2 aggregation replay |
| Physical plane match | Both projected margins within 7.5 mm of a pair qualified under V15.4 in the same frame | Evaluator |
| Correct mode | A minimum of two reference-supported lanes, each with one vote. A gap requires a 75% agreement at frame-to-lane and lane-to-mode levels | Evaluator |

### 1.1 Method

The original V22 actor and evaluator run from their pinned source on all 44 scenes. Actor receipts verify exact projected frame and margin coordinates, observations, mode mixture, null and C1 beliefs, pool ranks and fallback. V22 evaluator receipts verify native and fixed scores, frame-level recognition/localization, and ideal, echo-qualified and wrong-gap stress. Receipt time fields and Slurm metadata are outside equality checks.

A detector frame receives a reference identity first from the closest qualified V15.4 posterior pair if both margins satisfy the 7.5 mm engineering match. Otherwise its V15.2 finite-slab positive, specific wrong-gap or sacral-only label is retained when present. Other annotation states remain unresolved. Signed error at positive finite-slab frames is reported independently of mode identity. The median or peak over many frames does not create an extra vote when they come from the same recorded lane. The resulting purity measures are proxy measurements and angle independence is not established.

### 1.2 Setup

| Item | Resolved value |
|---|---|
| Reference | `37745883ed334cb63dca5d08eeb464adbc86b4d9` |
| `ROOT` | `/blue/lampotan/share/vinhnguyen1/cssalt-sonogym/artifacts` |
| `V22` and `OUT` | `$ROOT/stage1-model-b-v22` and `$ROOT/stage1-model-b-v23` |
| C1 routes | Original fold 1 from V15.2 and replicas 0, 2, 3 from V22 |
| Case scope | 44 scenes and 37,405 frames. 28 D28 detector-held and 16 historical cases with no eligible C1 route |
| Actor graph | 2,136 measured nodes, 5,235 E2 edges, 1,167 existing admissible candidate maps |
| Anatomical reference | `$ROOT/stage1-model-b-v15-2-20261209/annotations` and `$ROOT/stage1-model-b-v15-4-20261210/annotations` |
| Replay | Slurm array `55514677`, one CPU per task, no new neural inference |

Run from the pinned V23 checkout with the HiPerGator SonoGym runtime and the V22 lock and detector replica paths linked into `$OUT/reproduction`.

```bash
python -m workflows.multi_anatomy.stage1_landmark_v22 "$ROOT" "$OUT/reproduction" actor --workers 3 --shard "$shard"
python -m workflows.multi_anatomy.stage1_landmark_v22_evaluate "$ROOT" "$OUT/reproduction" cases --workers 3 --shard "$shard"
```

### 1.3 Results

| Matched-window C1 scope | AP | Precision | Recall | L4–L5 called positive | Sacral-only called positive |
|---|---:|---:|---:|---:|---:|
| Original 7 | 0.92520 | 228 / 266 | 228 / 280 | 6 / 30 | 21 / 884 |
| Additional 21 | 0.78673 | 697 / 887 | 697 / 1,036 | 4 / 157 | 148 / 3,026 |
| Combined D28 | 0.81651 | 925 / 1,153 | 925 / 1,316 | 10 / 187 | 169 / 3,910 |

All four C1 checkpoint bytes matched their archived hashes. Every fold excludes the seven corresponding detector-held cases from both the 17 fitting and four calibration cases. Frame-level L5/S1 Euclidean P90 error conditional on accepted correctly labeled positive frames was 4.11/7.86 mm in the original seven and 6.01/18.49 mm in the additional 21. Detailed per-axis and per-mode errors are in the evaluator receipts.

| Spatial mode class | Original 7 found / V22 pass / J5 pass | Additional 21 found / V22 pass / J5 pass | D28 found / V22 pass / J5 pass |
|---|---:|---:|---:|
| Correct L5–S1 | 6 / 5 / 5 | 12 / 10 / 11 | 18 / 15 / 16 |
| Incorrect transition | 1 / 0 / 0 | 5 / 1 / 1 | 6 / 1 / 1 |
| Mixed observations | 2 / 0 / 1 | 11 / 6 / 6 | 13 / 6 / 7 |
| Unresolved identity | 0 / 0 / 0 | 3 / 0 / 1 | 3 / 0 / 1 |

The mode denominator includes recorded competing modes. A J5 pass here is an association admitted to diagnostic inference. T5 still abstains on competing observations or insufficient change evidence. The full-region controlled wrong L4–L5 gap passed 19 of 44 times, with nine ensuing catastrophes under unrestricted J5 ranking. The all-44 correct full-region control passed 37 times, with zero new catastrophes. On qualified local views, J5 admitted 18 / 39 wrong-gap and 35 / 41 correct-gap cases. Local wrong-gap ranking still produced eight new catastrophes. The 24-case V22 wrong-gap regression was reproduced exactly.

**Verdict — replay passed.** The engineering gate rejected some wrong-gap inputs, but admitted one of six verified incorrect actual modes and seven of 13 mixed actual modes. Structured proximity alone is insufficient for identity verification.

### 1.4 Reading it

- A geometrically precise pair of margins can describe the wrong gap.
- Lateral variation between the observed slice and the full reference region is outside the local localization error.
- Actual C1 results use the four held routes. Geometry-only comparisons can cover up to 44 cases.
- All 44 anatomies have development exposure. Detector-held does not imply untouched V23 validation.

### 1.5 Files

| File | Contents |
|---|---|
| `results/detector_lineage.json` | Frozen fit, calibration and held IDs and checkpoint SHA-256 |
| `results/identity_frames.csv` | Actual accepted C1 frame margins stratified by anatomical identity |
| `results/modes.csv` | Mode acceptance and agreement by anatomy scope |
| `evaluator/s*.json` | Per-frame identity, signed margin errors, mode votes and replay evidence |

## 2. Correspondence — do both margins identify the measured structures?

`workflows.multi_anatomy.stage1_landmark_v23_association` constructs alternative measured L5 groups and Sacrum regions without reading candidate labels or reference ownership.

**Criterion.** No absolute accuracy threshold was fitted. Compare L5 precision, recall, family match, group purity, Sacrum support and availability across J0–J5 at the same evidence budget. Compare simulator wrong-gap rejection and correct-transition admission separately.

### 2.1 Method

For each lane-median observed pair, L5 cost uses the existing fitting-derived part offset translated from the midpoint to the posterior L5 endpoint. Its standardized axial deviation plus one-quarter of the sum of lateral and posterior deviations reuses the V21 cost form. Minimum per-axis scales are 3, 5 and 4 mm. Within-mode spread is capped by the scale of that axis. At least four measured points and reliability of at least 0.12 are required. The best lane-normalized local fit supplies the node cost. The existing cost ceiling is 2.5.

Start with one plausible L5 node and expand through frozen E2 edges with zero-offset probability at least 0.20. All members stay within 0.35 times fitting-derived spacing longitudinally. Each anatomical family may contribute two fragments with an existing same-level edge and axial separation at most 5 mm. Deduplicate identical groups and retain at most 12 hypotheses per mode. Missing families are permitted. For S1, use actual vertices belonging to an existing measured Sacrum region. Deduplicate supports at Jaccard overlap 0.80. Select the measured patch within 12 mm laterally. Four nearby vertices establish local support. S1 cost is the maximum of standardized near-surface distance and deviation from the local 90th-percentile cranial envelope. The envelope uses 12 mm slack plus capped regional uncertainty. This accommodates the anatomical offset between the detected posterior S1 margin and a global cranial boundary.

L5 cost is averaged across measured families and within-family fragments. J4 and J5 take the equal-weight mean of L5 and S1 costs. For J5 the ordered pair has a separation of 3–22 mm in at least 75% of local views. At least two views must have S1 cost **≤1** under the 5/5/4 mm surface scale and boundary test. Disjoint hypotheses within the V22 0.35 cost gap and multiple surviving modes remain explicit ambiguities. These are engineering rules, with no fitted held-set threshold.

The latent hypothesis contains one mode, one measured L5 group and at most one measured Sacrum region. A group splits its single landmark factor equally across families and then across their fragments. Within a mode, hypothesis mass is proportional to the exponentiated negative cost divided by the number of region alternatives for that group. Mode mass is proportional to detector confidence, with 25% reserved for the V22 null hypothesis. S1 affects joint plausibility without adding another absolute factor. The Sacrum prior already present in V22 is held fixed in all comparisons.

### 2.2 Setup

| Ablation | Measured correspondence |
|---|---|
| J0 | Archived V22 single node and diagnostic S1 residual |
| J1 | Lane-median local L5 cost and single node |
| J2 | L5 single node and S1 surface correspondence |
| J3 | Connected L5 group |
| J4 | Connected L5 group and measured S1 surface |
| J5 | J4 with explicit identity-evidence and ambiguity rules |

```bash
python -m workflows.multi_anatomy.stage1_landmark_v23 "$ROOT" "$OUT" lock
python -m workflows.multi_anatomy.stage1_landmark_v23 "$ROOT" "$OUT" actor --workers 3 --shard "$shard"
```

Slurm `55514850` used the pre-evaluation lock of all V23 association and actor code. No reference label or retained E0 result enters those modules.

### 2.3 Results

| Arm | D28 available cases / 28 | Hypotheses | Multi-node hypotheses | Unique qualified L5 / qualified nodes | Proposed unique nodes | Correct part and side among qualified L5 |
|---|---:|---:|---:|---:|---:|---:|
| J0 | 25 | 215 | 0 | 104 / 113 | 193 | 88 / 104 |
| J1 | 25 | 165 | 0 | 109 / 117 | 157 | 91 / 109 |
| J2 | 24 | 182 | 0 | 105 / 113 | 151 | 88 / 105 |
| J3 | 25 | 75 | 59 | 109 / 117 | 157 | 91 / 109 |
| J4 | 24 | 87 | 69 | 105 / 113 | 151 | 88 / 105 |
| J5 | 22 | 73 | 60 | 100 / 108 | 138 | 83 / 100 |

The V22 counted-hypothesis result is 116 correct of 125 supported hypotheses, with 90 of 215 unqualified. Counting the same node once per anatomy yields the J0 unique-node row. D28 has 125 distinct qualified L5 nodes. Unique-node recall is 104 / 125 under J0, 109 / 125 under J1 and J3, 105 / 125 under J4 and 100 / 125 under J5. J5 supports 21 / 21 qualified predictions in the original seven and 79 / 87 in the additional 21. The remaining 30 of 138 unique proposed nodes do not have qualified ownership. Local S1 oracle concordance was 68 / 68 for J5 on hypotheses with a finite, reference-compatible measured region. This subset uses measured surface locality in its eligibility definition and cannot establish general Sacrum localization accuracy.

On the 22 anatomies with qualified associations under both J0 and J5, the anatomy-macro precision change was +3.32 percentage points with a paired 95% interval of +0.15 to +8.85. Comparing J4 against J3 on their 24 jointly evaluable anatomies gave an exact zero precision change. The J5–J0 comparison conditions on both methods producing evaluable associations and does not count its reduced recall.

**Verdict — the local interface improved precision on matched available cases.** The joint grouping and S1 term did not show a separate precision benefit. J5's coverage and recall fell, including correct observations with unavailable local S1 evidence.

### 2.4 Reading it

- Hypotheses can share the same observed mode and measured nodes. Unique-node and anatomy-macro denominators avoid interpreting them as independent samples.
- A cortical patch can support proximity without proving the anatomical level. J5 uses it as a conservative gate with retained ambiguity.
- Candidates and their ranks are never inputs to the construction of hypotheses.

### 2.5 Files

| File | Contents |
|---|---|
| `interface_lock.json` | Exact hashes of the actor interface and fixed rules |
| `results/associations.csv` | Group and unique-node metrics, coverage, family and Sacrum correspondence |
| `results/sensitivity.csv` | Correct- and wrong-gap intervention results |
| `actor/s*.json` | All measured hypotheses, local residuals and graph evidence |

## 3. Perfect association and information flow — where is information lost?

`workflows.multi_anatomy.stage1_landmark_v23_evaluate` changes only the identity input to the V22 inference interface and evaluates the fixed pool.

**Criterion.** No absolute threshold for the oracle. Keep the V22 prior, likelihood scale, graph weights, forest construction, candidate score and null treatment matched. Use the unchanged candidate and cluster ceilings to interpret residual errors.

### 3.1 Method

O0 is R2. O1 is the unrestricted best existing candidate. O2 and O3 are the V22 full ideal and echo-qualified geometry diagnostics. G2 and G3 evaluate the new joint interface on the same ideal positions. O4 supplies separate associations to correctly owned measured L5 nodes. O5 supplies a shared group containing the qualified measured L5 nodes and a reference-compatible measured Sacrum region. O6 further requires direct vertex support within 7.5 mm of a locally observed reference margin or a fitting-derived indirect anatomical offset at cost ≤2.5. A region qualifies for oracle use when at least six qualified region vertices support Sacrum, that fraction is at least 80%, and at least one relevant local S1 contact qualifies.

O4–O6 use the same minimum measured J4 cost for their respective geometry, or the legacy cost ceiling if no measured hypothesis fits. They use the same 0.4-nat upper budget and 25% null as actual inference. They never provide the level of other graph nodes. The correct-mode actual-geometry diagnostic supplies ideal membership at the observed C1 location and confidence when both sides of the matched view are evaluable.

O7 first restricts the pool to candidates assigning every member of at least one provided ideal group to L5. Candidate maps have no separate predicted S1 label. Region compatibility is audited in the oracle input. Native and fixed-lumbar optima are computed independently, and unavailable or empty constrained pools are counted explicitly. An all-scene convenience aggregate replaces unavailable O7 outputs with exact R2. These constrained evaluator optima must not be interpreted as selector output.

A hypothesis contributes an L5 log-odds change of (0.4 \,\mathrm{confidence}/(1+\mathrm{cost})) divided among its member families and fragments. The resulting unary factors enter the existing frozen single-path update and the same four diversified forests. Candidate scores use the V22 measured-point-weighted marginal contrast between inference with and without C1, conditional on assigned levels. Entropy, top-two margin and KL are calculated per node. Distance uses the strongest displayed group representative, and nodes directly supported by another group member are identified separately.

### 3.2 Setup

```bash
python -m workflows.multi_anatomy.stage1_landmark_v23_evaluate "$ROOT" "$OUT" cases --workers 3 --shard "$shard"
python -m workflows.multi_anatomy.stage1_landmark_v23_evaluate "$ROOT" "$OUT" summarize
```

V17 physical reference domains come from `$ROOT/stage1-model-b-v17-20261211/evaluation`. The original measured cluster and candidate identities are checked against the V19 and V20 evaluator archives. Anatomy bootstrap uses 10,000 paired draws and seed 61.

### 3.3 Results

| Arm | D28 native / 35,401 | D28 fixed lumbar / 17,592 | All 44 native / 56,717 | All 44 fixed lumbar / 28,138 |
|---|---:|---:|---:|---:|
| O0 · R2 | 28,652 | 11,479 | 46,939 | 18,870 |
| O1 · Unrestricted best native candidate | 32,040 | 12,754 | 51,044 | 20,494 |
| O2 · V22 full ideal geometry | 31,092 | 12,292 | 48,184 | 19,241 |
| O3 · V22 observed-region ideal geometry | 31,291 | 12,352 | 48,330 | 19,259 |
| O4 · Correct measured L5 singleton alternatives | 31,266 | 12,381 | 48,955 | 19,496 |
| O5 · Correct L5 group and measured Sacrum | 29,525 | 11,673 | 47,187 | 18,769 |
| O6 · Acquisition-compatible ideal joint association | 29,526 | 11,676 | 47,215 | 18,791 |
| O7 · Best native candidate constrained by O4 | 32,009 | 12,751 | 51,013 | 20,491 |
| O7 · Best native candidate constrained by O5, with R2 fallback | 29,862 | 11,869 | 48,866 | 19,609 |
| O7 · Best native candidate constrained by O6, with R2 fallback | 29,871 | 11,869 | 48,875 | 19,609 |

The D28 Perfect Cluster Oracle was **33,955** native points. O4 supplied correct measured singleton associations in all 28 D28 cases and at least one compatible candidate in every case. O5 was available in 23 D28 cases and six of those had no fully group-compatible candidate. O6 was available in 22, with 18 compatible cases. Across 44, O5 was available in 39 and compatible in 32. O6 was available in 38 and compatible in 33. On the **same 23 D28 cases** where O5 was available, the fixed lumbar values were 10,518 for R2, 10,548 for T4, 10,708 for O4 and 10,712 for O5. The matched unrestricted O1 was 10,983. The actual-geometry perfect association diagnostic covered 16 correctly identified cases with evaluable S1. R2, T4 and that oracle achieved 7,872, 8,077 and 8,115 on the same 10,535 bins.

| D28 association input | P5 level argmax correct / 551 | No C1 control | Maximum C1 KL, nats | Qualified nodes ≥0.004 nats |
|---|---:|---:|---:|---:|
| J0 · V22 observed | 400 | 397 | 0.001444 | 0 |
| J3 · Observed L5 graph group | 398 | 397 | 0.001469 | 0 |
| J5 · Observed gated joint group | 398 | 397 | 0.001550 | 0 |
| O4 · Perfect measured singletons | 399 | 397 | 0.001561 | 0 |
| O5 · Perfect measured joint group | 400 | 397 | 0.000784 | 0 |
| O6 · Acquisition-compatible perfect group | 400 | 397 | 0.000773 | 0 |

Single-path inference was correct on 412 / 551 nodes for J0, 407 / 551 for J5, 414 / 551 for O5 and 413 / 551 for O6. The full information-by-distance tables retain the changing denominators. The joint factor reproduces an isolated node exactly when supplied with the same singleton and cost. Splitting the shared log budget among correct group members reduces per-node concentration. The matched O5–O4 map difference is four D28 lumbar bins in the 23 cases. Neither scope supports a general advantage from spending the same budget jointly.

**Verdict — correspondence affects some selections, and a substantial downstream residual remains.** Even when the evaluator provides correct measured L5 membership, the soft graph ranks only a fraction of the available gains first. Full joint constraints also leave empty pools in several anatomies.

### 3.4 Reading it

- A perfect association can remove a correspondence error while leaving relative relationships or candidate rank ambiguous.
- Acquired and full-region oracle coverage differ. Correct measured L5 nodes can be outside the landmark's qualified echo support.
- A nonzero increase in marginal concentration does not demonstrate better absolute labels.

### 3.5 Files

| File | Contents |
|---|---|
| `results/oracles.csv` | Available and compatible cases, constrained ceilings, comparably scoped unconstrained ceilings and selection |
| `results/flow.csv` | Native-node correctness, margins, entropy and KL by graph distance |
| `evaluator/s*.json` | Annotated associations, matched reference membership, ideal beliefs, and first-stage versus propagated selections |

## 4. End-to-end and review — should the joint interface be retained?

The V23 actor evaluates the original sealed candidates and exports one association inspector in the existing Pipeline Replay.

**Criterion.** The V22 promotion gate requires at least 25 fixed lumbar bins of gain, at least two anatomies improved, a positive paired lower confidence bound and no regression in fixed full identity. The original 99% full and lumbar preservation and zero-new-catastrophe requirements apply. E0 remains a separate evaluation comparator. The engineering gate verifies Stage 1 regression, Chromium and all 44 viewer identities.

### 4.1 Method

T0 is R2. T1 and T2 reuse the archived direct and multi-path V22 arms. T3 and T4 use J5 with direct and frozen multi-path inference respectively. T5 applies the existing V22 changed-support, averaged margin, per-node information, regret, and uncertainty tests. A rejected C1 identity or unresolved correspondence returns exact T0. The V22 uncertainty trials are ±5 mm axial displacement, the edge and track removal controls, and removal of the dominant link. Comparisons to E0 never affect inference.

The viewer reads actual correspondences separately from the perfect-association payload and overlays the measured local Sacrum contact points. The evaluator payload loads only under Reference. B-mode raster, projection, depth scale, overlay coordinates, clusters and vertex indices remain aligned with V22.

### 4.2 Setup

```bash
python -m unittest discover -s tests -p 'test_stage1*.py'
python -m workflows.multi_anatomy.stage1_landmark_v23_review "$ROOT" "$OUT" viewer
node workflows/multi_anatomy/pipeline_replay/verify_scan.js /apps/chrome/bin/chrome \
  "$ROOT/stage1-pipeline-replay-bmode-20261211/before" "$OUT/review/viewer" "$OUT/verification" \
  V17-frozen V18 V19 V20 V21 V22 V23
python -m workflows.multi_anatomy.stage1_landmark_v23_review "$ROOT" "$OUT" package \
  --destination /orange/lampotan/shared/vinhnguyen1/sonogym-v23
```

Each actor and evaluation shard requested one CPU. A single CPU handled viewer and regression jobs. There was no neural fitting or new acquisition during V23. Across 44 anatomy shards, measured case runtime summed to 15.24 seconds for V23 actor inference and 30.04 seconds for evaluation and oracle tests. The successful exact V22 replay job was `55514677`, V23 actor `55514850`, evaluator `55515636` and Stage 1 tests `55515426`.

### 4.3 Results

| Actual arm | Original 7 lumbar / 4,093 | Additional 21 lumbar / 13,499 | D28 lumbar / 17,592 | D28 fixed full / 51,113 | D28 native / 35,401 |
|---|---:|---:|---:|---:|---:|
| T0 | 2,919 | 8,560 | 11,479 | 43,920 | 28,652 |
| T1 | 3,129 | 7,733 | 10,862 | 43,303 | 27,824 |
| T2 | 3,297 | 8,338 | 11,635 | 44,076 | 29,598 |
| T3 | 3,088 | 8,042 | 11,130 | 43,571 | 28,039 |
| T4 | 3,256 | 8,253 | 11,509 | 43,950 | 29,167 |
| T5 | 2,919 | 8,560 | 11,479 | 43,920 | 28,652 |

The unrestricted T4 diagnostic gained 463 and damaged 433 D28 lumbar bins. Its net gain was 30 across D28 and net loss was 307 in the additional 21. It had zero new lumbar catastrophes and retained 96.23% of R2's previously correct lumbar labels. The paired 95% interval for T4 versus T0 was −3.15 to +5.20 percentage points on D28 and −4.65 to −0.27 on the additional 21. T5 assigned 33,167 of 35,401 qualified native points. Its D28 fixed lumbar anatomy-macro accuracy was 64.47%, median 77.04% and minimum 0%. T5 accepted zero replacements and preserved 100% of R2's full and lumbar correctness. The paired T5 difference and its confidence interval are zero. T5 retains 93.74% full and 83.02% lumbar identity on shared support relative to E0 on D28. The inherited D28 catastrophic cases versus E0 are s1123 and s1379. Historical T5 is explicit fallback with 2,262 / 2,998 lumbar bins on calibration and 5,129 / 7,548 on retrospective. These domains have no eligible held C1 route.

| Anatomy | Observed mode and joint outcome | R2 → T4 → T5 lumbar | O4 / O5 / O6 lumbar | Supported bottleneck |
|---|---|---:|---:|---|
| s1391 | Correct, admitted | 0 → 325 → 0 | 325 / 325 / 325 | V23 recovered the existing candidate, with weak per-node change evidence under the frozen guard |
| s1379 | Correct primary mode, J5 did not admit | 1 → 1 → 1 | 769 / 1 / 1 | Missing compatible measured S1 region under the local test, with a recoverable existing L5-only candidate |
| s0878 | Correct, J5 did not admit | 504 → 504 → 504 | 545 / 545 / 545 | Actual local correspondence rejected useful evidence; ideal correspondence supplies it |
| s0461 | Correct primary and mixed alternative | 248 → 260 → 248 | 260 / 260 / 260 | Twelve-bin diagnostic gain vetoed by the unchanged emission criteria |
| s1374 | Mixed mode admitted to ranking | 564 → 438 → 564 | 564 / 564 / 564 | Mixed identity damaged 126 bins in T4; T5 retained R2 |
| s1405 | Mixed mode admitted to ranking | 302 → 302 → 302 | 302 / 302 / 302 | Propagation restored 48 bins relative to T3; no two-lane observed oracle |
| s1361 | Correct mode; ambiguous correspondence | 683 → 602 → 683 | 602 / 602 / 602 | O7 can retain 683 with the constraint; a ranking limitation survives perfect association |
| s0519 | Two correct modes and one unresolved | 345 → 347 → 345 | 347 / 347 / 347 | Competing-mode evidence and insufficient emission confidence |
| s1123 | No admitted spatial mode | 0 → 0 → 0 | 4 / 0 / 0 | Best available native candidate 86 versus Perfect Cluster Oracle 1,170 |
| s1372 | No eligible historical detector route | 41 → 41 → 41 | 165 / 165 / 165 | Existing native oracle reaches 303 fixed lumbar bins, so association and ranking both limit recovery |
| s1233 | No eligible historical detector route | 286 → 286 → 286 | 286 / 267 / 286 | Small existing pool opportunity and imperfect soft ranking |
| s0058 | Mixed, J5 did not admit | 461 → 461 → 461 | 461 / 461 / 461 | Appropriate abstention in a V22 preservation control |
| s0344 | No eligible historical detector route | 707 → 707 → 707 | 278 / 278 / 278 | Ideal association still favors a worse map than an available baseline |
| s1029 | No localized C1 mode | 84 → 84 → 84 | 24 / 84 / 84 | No qualified paired echo support in the observed-region oracle |
| s1403 | Correct primary, rejected L4–L5 alternative | 692 → 692 → 692 | 692 / 692 / 692 | Preservation with measurable wrong-mode rejection |

The bottleneck CSV and per-case JSON record local coordinate errors, proposed associations, alternatives, per-node initial and propagated beliefs, oracle compatibility, gain and damage and the exact failed guard conditions. Missing detector results remain unavailable.

Stage 1 regression passed 486 tests in job `55515426`. Chromium job `55515427` covered the existing calibrated replay, all 44 case routes, exact point alignment, measured versus perfect association controls and loading evaluator data only when Reference is enabled. The OnDemand job `55515647` served the index, configuration and s1391 actor asset with HTTP 200. The proxy redirected to UF authentication. The first two evaluator attempts failed on archived receipt and public-frame field locations. The successful evaluation preserved the pre-evaluation actor seal and compared all original scientific fields exactly.

**Verdict — no promotion.** The strongest evidence is a combination of unresolved identity or local S1 correspondence and limited transfer of absolute evidence into safe whole-map changes. Perfect inputs demonstrate a ranking limitation on cases such as s1361 and s0344. Candidate availability independently limits s1123. Prioritize a targeted held audit of wrong-gap discrimination and observed-region correspondence, with both margins measured separately, before revisiting graph propagation.

### 4.4 Reading it

- Model A V3 A2 remains the reconstruction champion. Archived E0 and R2/G0 retain their end-to-end champion and official method roles.
- Clinical validation is NOT_ESTABLISHED. Phase 1 remains open.

### 4.5 Files

| File | Contents |
|---|---|
| `results/per_anatomy.csv` and `results/per_cohort.csv` | All matched arms and both baseline comparisons |
| `results/bottlenecks.csv` | Mode identity, local errors, direct and indirect support, proposal checks and anatomy-specific limitations |
| `results/summary.json` | Advancement, oracle availability and execution timings |
| `review/manifest.json` and `verification/` | All 44 case fingerprints and Chromium evidence |
| `viewer/index.html` | Existing offline entry point inside the review ZIP |
