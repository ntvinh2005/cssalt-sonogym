# Phase 1 Model B V25 — Hierarchical semantic routing and lumbar support recovery

V25 audits frozen Model B scores and tests bounded semantic admission on sealed Model A V3 A2 point clouds. All original vertices, models, G0 density parameters, and evaluation domains are preserved.

## Result

**Retain S0. The new admission policies recover useful lumbar support, but each eligible variant fails the instance gate. Most retrospective lumbar points routed to Sacrum receive a confident Sacrum score.**

| Test | Measured result | Decision |
|---|---|---|
| Exact replay | All 44 anatomy scenes, including 33,955 / 35,401 D28 and 13,898 / 14,797 retrospective | Pass |
| Recoverable probabilities | Only 3 / 431 Sacrum-routed retrospective lumbar points have a summed lumbar majority. 103 / 121 confidence omissions meet a 0.50 cutoff | Confidence admission offers the larger opportunity |
| S1 confidence | +285 D28 and +88 retrospective level-oracle points. D28 strict instances fall from 495 to 491 | Do not retain |
| S4 combined | +264 D28 and +99 retrospective. D28 strict instances fall to 489 | Do not retain |
| Conditional compatibility | Every eligible candidate fails instance quality | Not activated |

The strongest retrospective diagnostic reaches 13,997 / 14,797 (94.59%). The official R2/G0 ceiling remains 13,898 / 14,797 (93.92%).

## 1. Baseline and probability audit — which omissions have recoverable evidence?

`stage1_landmark_v25.py` verifies archived geometry and reproduces G0 before evaluating V25.

**Criterion.** The S0 actor must reproduce membership, eligibility, center attributes, original Sacrum support, exact per-anatomy V24 error reconciliation and fixed-domain potential.

### 1.0 Quantities

| Quantity | Meaning |
|---|---|
| `p_S`, `p_L` | Original Sacrum softmax score, and sum of original TP, SAP and SP scores |
| `q_k` | Original part score divided by the lumbar sum, where the sum is positive |
| Level oracle | `sum_k max_l n[k,l]`, the evaluator assigns one level per measured cluster, with lowest-level ties |
| Gain and damage | Newly correct and newly incorrect original vertices relative to S0 oracle correctness |
| Strict, coverage-75 | V24 reference-instance matches at ≥85% purity and at least 50% or 75% coverage |

### 1.1 Method

The active V9.1 decoder uses argmax, excludes Sacrum and requires 0.60 maximum confidence. Its fitting-selected D1-M1 bandwidth, 2.5 mm measured voxel pooling, minimum support of six, two refinements, final distance 2.20 and margin 0.08 remain fixed. Replay checks exact center attributes and terminal routing reasons. R1 and R2 share XYZ, vertex IDs, raw-to-fused correspondence, evaluator ownership and nearest fixed-bin indices. The native denominator includes all qualified measured lumbar points, including points with no accepted cluster. The level oracle gap equals unclustered qualified points plus cross-level minority points.

Use original probabilities and entropy, nearest same-suggested-part accepted seed in the normalized embedding and physical spaces, and distances to measured high-confidence Sacrum. Evaluator-only measures add proximity to qualified Sacrum and L5 and a 5 mm band around the reference-supported boundary.

### 1.2 Setup

| Item | Value |
|---|---|
| Starting commit | `7b47f70ade6d54738eb57992d842d16aa3c8f302` |
| `ROOT` | `/blue/lampotan/share/vinhnguyen1/cssalt-sonogym/artifacts` |
| `OUT` | `/orange/lampotan/shared/vinhnguyen1/sonogym-v25` |
| Sealed data | `$ROOT/stage1-model-b-v17-20261211`, `$ROOT/stage1-model-b-v18`, `$ROOT/stage1-model-b-v24` |
| Runner | `hpg/jobs/stage1_model_b_v25.sbatch` with runtime `/blue/lampotan/share/vinhnguyen1/cssalt-sonogym-runtime` |
| Jobs | Lock `55559231`, held `55559803_0/_1`, summary `55559809` |

```bash
python -m workflows.multi_anatomy.stage1_landmark_v25 "$ROOT" "$OUT" lock
# Run §2 first. For SHARD=0 and SHARD=1 after selection is sealed:
python -m workflows.multi_anatomy.stage1_landmark_v25 "$ROOT" "$OUT" held --workers 2 --shard "$SHARD"
python -m workflows.multi_anatomy.stage1_landmark_v25_summary "$ROOT" "$OUT"
```

Attempted and included all 28 D28, four calibration and 12 retrospective cases. No anatomy or qualified denominator was dropped.

### 1.3 Results

| S0 cohort | Level oracle | Sacrum-routed | Confidence rejected | Final rejection | Mixed minorities | Exact gap |
|---|---:|---:|---:|---:|---:|---:|
| D28 | 33,955 / 35,401 | 736 | 360 | 105 | 245 | 1,446 |
| Calibration | 6,187 / 6,519 | 242 | 31 | 24 | 35 | 332 |
| Retrospective | 13,898 / 14,797 | 431 | 121 | 62 | 285 | 899 |
| All 44 | 54,040 / 56,717 | 1,409 | 512 | 191 | 565 | 2,677 |

| Misrouted lumbar population | Strict lumbar majority | `p_S ≤ .50` | `(.50, .55]` | `(.55, .75]` | `>.75` | `≥.90` |
|---|---:|---:|---:|---:|---:|---:|
| D28, 736 | 15 | 15 | 49 | 176 | 496 | 317 |
| Calibration, 242 | 1 | 1 | 14 | 39 | 188 | 134 |
| Retrospective, 431 | 3 | 3 | 17 | 90 | 321 | 259 |

Retrospective Sacrum-routed lumbar medians are `p_S=.9442`, `p_L=.0558`, best unconditional lumbar part .0508 and best conditional part .9436. Median nearest seed distances are 0.1556 G0 units and 1.39 mm, independently measured. Of 40,952 true qualified Sacrum points, 39,969 score at least .90, 542 originally route lumbar, and 135 have original maximum confidence below .60. There are 26 true Sacrum points in `(.50, .55]` and 173 in `(.55, .75]`.

All 121 confidence-rejected retrospective lumbar points have a summed lumbar majority. Median lumbar support is .9758 and median top original part score is .5397. Exactly 103 meet .50. Median nearest seed distances are 0.1304 G0 units and 1.12 mm.

**Verdict — exact replay passed.** Confidence rejection has measurable recoverable model evidence. A summed-lumbar decision cannot recover most high-confidence Sacrum routing errors.

### 1.4 Reading it

- R1 on the same retrospective A2 geometry reaches 14,169 / 14,797. The V24 perfect-part direction reaches 14,364 / 14,797 under evaluator intervention.
- V24 matched nearby embedding AUROC improves from 0.8228 to 0.8376 in R2. The evidence does not establish a generalized instance embedding failure.
- Softmax values are frozen uncalibrated model scores.

### 1.5 Files

| File | Contents |
|---|---|
| `lineage.json`, `protocol_lock.json` | Weights, upstream split hashes, G0 and protocol code seal |
| `results/probability*.csv`, `results/binary.csv` | Score strata, entropy, per-anatomy probability/geometry distributions and region discrimination |
| `results/routing.csv` | Exact terminal exclusions |
| `actor/s*.npz`, `evaluator/s*.npz` | Sealed vertex arrays and evaluator-only ownership and diagnostics |

## 2. Fitting — which bounded admission rules enter evaluation?

**Criterion.** Select from the frozen grid using four split-compatible inner cases per fold. Prefer rules consuming ≤0.5% qualified true Sacrum with valid anchors preserved and ≤2 mm raw edge movement. S4 requires incremental inner macro gain over each component and positive gains on at least two anatomies.

### 2.1 Method

| Arm | Frozen comparison |
|---|---|
| S0 | Original G0 |
| S1 | Confidence cutoff .55 or .50, original part argmax |
| S2 | Retain original admissions and add bounded hierarchical evidence. The joint minima for `(p_L, max q, p_selected)` are (.57, .58, .32) or (.52, .55, .29), with `p_S<.60` |
| S3 | S0 seeds and a single bounded context pass |
| S3E | Same as S3 with the positive 3 mm lumbar support requirement removed. Diagnostic |
| S4 | One fitting-supported S1 or S2 route with S3. Context seeds must be original high-confidence points assigned by the selected route |

S2 logs lumbar, Sacrum and uncertain status separately from the nominal part score. It supplies explicit part and admission masks to V9.1. Density always uses the original unconditional probability for that part. The raw vectors are preserved.

S3 requires `p_L≥.46`, `max q≥.52`, original selected-part score ≥.26, and `p_S<.60`. A point within 2.5 mm of measured `p_S≥.65` Sacrum core is ineligible. Within a 0.40 G0-normalized embedding radius, at least three same-proposed-part seed points must agree on one instance. At least three must also be within 3 mm for S3. Rank by third nearest eligible embedding distance and original index. Growth is capped at 4% of scene size and 10% of each cluster, rounded down. The pass is nonrecursive with no new IDs, and existing members cannot be moved by that pass.

For Sacrum extraction, mask vertices explicitly diverted to lumbar on a copy of the original probabilities. Reuse the original multithreshold Sacrum profiles, regions and alternate admission conditions. Each point has at most one integrated route.

### 2.2 Setup

```bash
# Run fit for SHARD=0 and SHARD=1 before evaluating held scenes.
python -m workflows.multi_anatomy.stage1_landmark_v25 "$ROOT" "$OUT" fit --workers 2 --shard "$SHARD"
python -m workflows.multi_anatomy.stage1_landmark_v25 "$ROOT" "$OUT" select
```

The initial array `55559237` duplicated shard 0. The valid fold-0 and fold-2 seals were retained. Corrected shard `55559510_1` evaluated folds 1 and 3. Selection job `55559531` sealed all choices before held replay. Each fold verifies that Model A, Model B and the target geometry derive from its allowed outer fitting partition. The historical routing rule is transferred from 16 inner predictions across 14 distinct D28 anatomies, weighting each anatomy equally across its occurrences. Historical calibration and retrospective outcomes enter no fitting.

### 2.3 Results

| Route | S1 | S2 | S4 |
|---|---:|---|---|
| Folds 0, 1, 2 | .50 | Less restrictive | S1 + context |
| Fold 3 | .50 | More restrictive | S2 + context |
| Historical final | .50 | Less restrictive | S1 + context |

**Verdict — fitting isolation passed.** The compatible inner archives support bounded rule selection. Historical inference uses the final neural checkpoint rather than any of the outer-fold checkpoints.

### 2.4 Reading it

- Inner cases were already used inside V17 fitting. They are fitting-side observations.
- An anatomy can be inner in one outer fold and held in another. Each held route uses its own fold seal.
- Measured spatial support is a gate applied after embedding compatibility. It is never added to an embedding distance as if the sources were equivalent.

### 2.5 Files

| File | Contents |
|---|---|
| `fitting/fold-*.json`, `selection.json` | Fitting cases, scores, hashes and selected rules |
| `results/fit.csv` | Fit outcomes for all locked options |

## 3. Held outcomes — is the additional support usable?

**Criterion.** D28 must gain ≥25 points across at least two anatomies with positive lower paired 95% bound. Retrospective must improve. Each cohort must preserve strict and coverage-75 recovery, singleton and tiny counts, and limit cluster and fragmentation growth to 5%. Sacrum macro precision/recall/F1 may drop by at most .25 p.p. with no lost valid anchor, ≤2 mm edge shift and ≤1 mm paired reference-boundary P90 regression. Fixed full and lumbar potential must both be preserved.

### 3.1 Method

Seal actor payloads before accessing evaluator arrays. Compare original vertex identities for gains and damage, and bootstrap paired anatomy units with 10,000 resamples and seed 61. Fixed-domain potential applies archived geometric side and one reference-optimal level per measured cluster to the original physical bins. Missing correspondence remains in the denominator. For contextual instance attribution, the recovered point must agree with the majority qualified reference instance among already assigned points of its target cluster. Part agreement is recorded independently.

Sacrum boundary error is computed against the original extractor run on simulator-qualified measured Sacrum vertices. This reference-supported proxy has a different support mask. The residual is an engineering diagnostic rather than a clinical estimate.

### 3.2 Setup

Apply §1 held commands with the choices sealed in §2. D28 uses 28 outer-held outputs; the historical cohorts use 16 final-model outputs. Each arm sees the same physical domain and arrays.

### 3.3 Results

| Arm | D28 / 35,401 | D28 gain / damage | D28 Δ p.p. [95% CI] | Calibration / 6,519 | Retro / 14,797 | Retro gain / damage | Retro Δ p.p. [95% CI] | All44 / 56,717 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| S0 | 33,955 | 0 / 0 | 0.00 | 6,187 | 13,898 | 0 / 0 | 0.00 | 54,040 |
| S1 | 34,240 | 332 / 47 | +0.81 [0.62, 1.00] | 6,215 | 13,986 | 105 / 17 | +0.59 [0.41, 0.80] | 54,441 |
| S2 | 34,166 | 245 / 34 | +0.60 [0.41, 0.79] | 6,206 | 13,958 | 81 / 21 | +0.41 [0.23, 0.64] | 54,330 |
| S3 | 34,048 | 93 / 0 | +0.26 [0.19, 0.34] | 6,195 | 13,927 | 29 / 0 | +0.20 [0.14, 0.24] | 54,170 |
| S3E | 34,104 | 149 / 0 | +0.42 [0.32, 0.53] | 6,200 | 13,954 | 56 / 0 | +0.38 [0.25, 0.52] | 54,258 |
| S4 | 34,219 | 305 / 41 | +0.75 [0.55, 0.95] | 6,218 | 13,997 | 114 / 15 | +0.67 [0.48, 0.88] | 54,434 |

S1 and S4 each improve 27 / 28 D28 and 12 / 12 retrospective anatomies. S0 is 456 and 604 points short of 97% and 98%. S4 leaves 357 and 505 points, respectively. Its 99-point net gain recovers 21.2% of the 466-point V24 perfect-part opportunity. S1 recovers 18.9%.

| Arm | D28 strict / coverage-75 | D28 fragments / tiny | Retro strict / coverage-75 | Retro fragments / tiny | Retro unclustered / mixed | Retro fixed full / lumbar potential |
|---|---:|---:|---:|---:|---:|---:|
| S0 | 495 / 470 | 6 / 146 | 222 / 210 | 1 / 52 | 614 / 285 | 21,446 / 5,842 |
| S1 | 491 / 470 | 5 / 155 | 222 / 210 | 1 / 53 | 517 / 294 | 21,459 / 5,855 |
| S2 | 491 / 468 | 6 / 153 | 221 / 209 | 1 / 53 | 537 / 302 | 21,453 / 5,851 |
| S3 | 494 / 471 | 6 / 143 | 221 / 209 | 1 / 52 | 584 / 286 | 21,449 / 5,845 |
| S3E | 492 / 470 | 6 / 140 | 221 / 209 | 1 / 50 | 554 / 289 | 21,456 / 5,854 |
| S4 | 489 / 467 | 6 / 155 | 222 / 210 | 1 / 53 | 506 / 294 | 21,462 / 5,858 |

Instance denominators are 530 D28 and 242 retrospective. All arms have zero singletons. Fixed retrospective denominators are 23,485 full and 7,548 lumbar. Each S1–S4 variant also raises both fixed potentials on D28 and calibration. S4 removes 108 retrospective omissions and adds nine mixed minorities. Density rediscovery can alter memberships of previously clustered points.

| Retrospective arm | Sacrum macro precision / recall / F1 | Qualified true Sacrum diverted | New true-Sacrum lumbar memberships |
|---|---|---:|---:|
| S0 | 98.890% / 98.675% / 98.777% | 0 | 0 |
| S1 | 98.890% / 98.675% / 98.777% | 0 | 50 |
| S2 | 98.895% / 98.668% / 98.776% | 3 | 48 |
| S3 | 98.909% / 98.670% / 98.784% | 2 | 3 |
| S3E | 98.914% / 98.664% / 98.784% | 4 | 5 |
| S4 | 98.909% / 98.670% / 98.784% | 2 | 52 |

New memberships include true Sacrum points the original head already labeled lumbar. S1 changes admission while preserving class predictions. All arms reproduce all 44 raw anchors and measured region records, with zero mm displacement. Reference-supported median / P90 / worst absolute raw residuals in mm are 19.26 / 32.71 / 34.12 on D28, 24.40 / 36.64 / 37.95 on calibration and 23.87 / 31.92 / 37.60 on retrospective. The baseline-to-variant change is zero. Region coverage, component counts, centroids and extents appear per anatomy in the Sacrum CSV.

| Retrospective recovered oracle points | S1 | S2 | S3 | S3E | S4 |
|---|---:|---:|---:|---:|---:|
| From Sacrum route | 0 | 2 | 8 | 10 | 8 |
| From confidence exclusion | 91 | 65 | 21 | 45 | 92 |
| From final assignment rejection | 14 | 12 | 0 | 1 | 14 |
| New members with correct part and compatible reference instance | 65 | 57 | 25 | 42 | 73 |

Any difference between recovery totals and full gain includes changes among already assigned points. The per-event table distinguishes membership, admission, part correctness, reference instance compatibility, unmatched instance attribution, and oracle damage. Fewer points advance under S3's spatial condition than under S3E. Both lose one retrospective strict and one coverage-75 match.

**Verdict — no advancement.** S1–S4 fail instance quality on D28 and retrospective. The locked gate selects S0, so no downstream compatibility diagnostic or candidate generation was run.

### 3.4 Reading it

- Stable Sacrum anchor extraction does not imply that no genuine Sacrum support has entered lumbar clusters.
- Oracle voting can improve while instance purity or fragmentation worsens.
- These are representation results on development-exposed anatomy. They do not demonstrate achieved numbering improvement.

### 3.5 Files

| File | Contents |
|---|---|
| `results/cohort.csv`, `results/per_anatomy.csv` | Exact reconciliation, preservation, bootstrap, fixed and instance metrics |
| `results/semantic*.csv`, `results/sacrum*.csv` | Per-part precision/recall/F1/IoU, confusion matrices and Sacrum boundary |
| `results/recovery_attribution.csv`, `results/recovery_events.csv` | Point-level routing and aggregate recovery analysis |
| `results/representation_gate.json` | Gate outcome |

## 4. Difficult cases — what limits recovery?

**Criterion.** Account for the specified cases and controls using original point provenance and the same frozen evaluator.

### 4.1 Method

Compare Sacrum-route omissions and lumbar-majority counts, confidence omissions, mixing and oracle gains / damage. Use the per-point probability and embedding-distance traces for association diagnostics. Hold downstream assignment fixed.

### 4.2 Setup

Read the `55559803` held receipts, `results/per_anatomy.csv`, `results/probability.csv`, `results/sacrum.csv` and `results/recovery_events.csv`. No rule uses anatomy IDs.

### 4.3 Results

| Anatomy | Sacrum-route omissions / lumbar majority | Confidence omissions | S0 mixed | S1 gain / damage | S2 gain / damage | S3 gain / damage | S4 gain / damage |
|---|---:|---:|---:|---:|---:|---:|---:|
| s1233 | 89 / 1 | 17 | 86 | 15 / 2 | 12 / 11 | 5 / 0 | 16 / 2 |
| s1372 | 65 / 0 | 13 | 91 | 14 / 3 | 8 / 1 | 2 / 0 | 14 / 2 |
| s0727 | 97 / 1 | 19 | 14 | 15 / 2 | 13 / 1 | 1 / 0 | 16 / 2 |
| s1395 | 49 / 0 | 21 | 48 | 15 / 4 | 16 / 3 | 3 / 0 | 15 / 3 |
| s1383 | 68 / 1 | 11 | 11 | 5 / 0 | 5 / 0 | 2 / 0 | 6 / 0 |
| s1123 | 67 / 1 | 30 | 4 | 29 / 6 | 10 / 0 | 7 / 0 | 15 / 0 |
| s1379 | 40 / 1 | 13 | 2 | 13 / 1 | 10 / 1 | 3 / 0 | 11 / 1 |
| s1391 | 24 / 1 | 5 | 2 | 5 / 0 | 4 / 0 | 1 / 0 | 5 / 0 |
| s1405 | 60 / 1 | 37 | 66 | 26 / 5 | 18 / 6 | 13 / 0 | 27 / 5 |
| s1403, preservation control | 8 / 0 | 11 | 2 | 8 / 3 | 6 / 5 | 4 / 0 | 8 / 3 |
| s0344, preservation control | 5 / 0 | 8 | 1 | 9 / 0 | 6 / 0 | 3 / 0 | 9 / 0 |

- s1233 and s1372 retain substantial mixing. S2 on s1233 damages 11 previously correct points for a one-point net gain. S2 diverts two genuine Sacrum points on s1372.
- s0727, s1383 and s1395 have 214 Sacrum omissions with just two lumbar-majority scores. Their unchanged anchors and confidence gains leave most routing losses unresolved.
- s1123 and s1379 combine low mixing and substantial exclusion. Their original reference-supported raw boundary residuals of 0.15 and 0.30 mm remain unchanged.
- s1391 gains one point with S3 and diverts one genuine Sacrum point. s1405 still has large mixture and support gaps after its 22-point net S4 gain.
- s1403 has concurrent gains and damage. s0344 has low starting mixture and gains with no oracle damage.

**Verdict — a targeted, separately approved semantic study is justified.** Existing scores seldom contain sufficient lumbar evidence on the dominant misrouting stratum. A future semantic-head study should measure true-Sacrum errors and boundary preservation, and recompute the embeddings. The current instance head consumes semantic probabilities, so freezing its weights does not freeze its outputs.

### 4.4 Reading it

- Confidence admission has practical signal with an unresolved instance-purity tradeoff.
- Model A V3 A2, archived E0 and official R2/G0 are retained.
- All 44 anatomy cases have prior development exposure. Clinical validation is NOT_ESTABLISHED. Phase 1 remains open and Phase 2 is outside scope.

### 4.5 Files

| File | Contents |
|---|---|
| `results/per_anatomy.csv`, `results/recovery_events.csv` | All original-indexed comparisons |
| `review/manifest.json` | All 44 actor/evaluator payload hashes and vertex counts |

## 5. Review and runtime — does the export preserve the measured replay?

**Criterion.** Pass regression, verify all 44 cases in Chromium, and preserve the calibrated scan, vertices and evaluator isolation.

### 5.1 Method

The existing Pipeline Replay adds V25 to Reconstruction and uses its method selector for S0–S4 and S3E. The representation inspector exposes original and conditional scores, measured vertex routing, uncertainty, recovery and Sacrum change. Experimental memberships have no inherited graph or numbering. Reference switches evaluator-only overlays on separately.

### 5.2 Setup

```bash
bash hpg/jobs/stage1_model_b_v25.sbatch "$RUNTIME" "$ROOT" "$OUT" tests
bash hpg/jobs/stage1_model_b_v25.sbatch "$RUNTIME" "$ROOT" "$OUT" viewer
python -m workflows.multi_anatomy.stage1_landmark_v25_review "$ROOT" "$OUT" package --destination "$OUT"
```

`RUNTIME=/blue/lampotan/share/vinhnguyen1/cssalt-sonogym-runtime`. The 44 held cases total 66.33 case-seconds. Both final held array elements completed in 38 s elapsed, summary in 5 s and viewer verification in 103 s. All tasks used one CPU each and no GPUs.

### 5.3 Results

Slurm regression `55559791` passed 442 tests. Viewer `55559816` loaded all 44 V25 actor payloads in Chromium, checked original indices and aligned array lengths, toggled the routing inspector and verified separate evaluator loading. Fusion replay checked 37,405 frame slots and exact cloud representatives. Chromium passed both calibrated B-mode shapes, DPR 1/2, physical depth ticks, overlay geometry and playback. Open OnDemand job `55559855` returned HTTP 200 for V25's viewer and actor assets, with the external proxy redirecting to federated sign-in.

**Verdict — engineering verification passed.** The release is a diagnostic review of measured routing alternatives.

### 5.4 Reading it

- Viewer entry point is `viewer/index.html`. The Open OnDemand session is time limited.
- The full per-point outputs and verification receipts are in the Orange ZIP. The Git branch contains concise machine-readable results.

### 5.5 Files

| File | Contents |
|---|---|
| `verification/browser-audit.json` | Chromium receipt and 44 loaded case IDs |
| `MODEL_B_V25_HIERARCHICAL_SEMANTIC_ROUTING_REVIEW.zip.sha256` | Offline archive digest |

| Execution defect | Recovery |
|---|---|
| Initial array used shard 0 twice and first selection missed two seals | Passed the array index, checked valid shards, replayed missing folds and sealed selection in `55559531` |
| Initial held job `55559532` exceeded Blue quota | Moved failed partial outputs to Orange and reran both shards from the identical selection and protocol seals |
