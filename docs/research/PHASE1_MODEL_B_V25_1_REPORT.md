# Phase 1 Model B V25.1 — End-to-end validation of semantic routing

V25.1 directly tests S1, S3 and S4 with the frozen R2 numbering recipe. It is a newly authorized diagnostic continuation. The V25 intermediate gate and its negative result remain part of the record.

## Result

**Retain S0 for continued research and official R2/G0. Confidence admission recovers end-to-end numbering across cohorts, but no variant meets the final advancement criteria.**

| Question | Measured outcome | Decision |
|---|---|---|
| Does representation capacity improve? | All three interventions improve the cluster oracle in all cohorts | Yes |
| Does S1 improve the emitted maps? | +954 native and +405 fixed lumbar labels across 44 anatomy cases | Yes, with damage |
| Does S3's zero representation damage survive numbering? | 141 D28 native and 68 fixed lumbar labels damaged | No |
| Can S4's improved candidate pool guarantee improved numbering? | D28 candidate ceiling +822, actual native −90 | No |
| Does any arm advance against D0 or E0? | S1 misses lumbar preservation and D28 paired efficacy, S3 loses D28 native correctness and selected anchor accuracy, S4 loses D28 fixed accuracy | No |

D1 (S1) is the leading diagnostic comparison. Its D28 fixed lumbar preservation is 11,364 / 11,479 (98.9982%) and retrospective preservation is 5,027 / 5,129 (98.01%). Model A V3 A2, the archived E0 champion and official R2/G0 remain in place.

## 1. Reproduction — is every routing and scoring input unchanged?

**Criterion.** Reproduce the four V25 representations and the complete archived D0 R2 output before evaluating alternatives. Use identical measured vertices, acquisition and evaluator denominators.

### 1.0 Quantities

| Quantity | Definition |
|---|---|
| D0, D1, D2, D3 | S0, S1, S3, S4 routed memberships, respectively, each with independently rebuilt R2 numbering |
| Native | Correct vertebral level on the originally qualified measured lumbar domain |
| Fixed full and lumbar | Part, level and side agreement on sealed physical reference bins, with Sacrum included only in full |
| Cluster oracle | Maximum correct native assignments with one evaluator-chosen level per measured cluster |
| Candidate oracle | Highest native correctness in the arm's own completed actor-only candidate inventory |
| Preservation | Previously correct fixed labels retained on the original shared measured support, divided by originally correct labels on that support |
| Strict / high coverage | V24/V25 85% purity and 50% / 75% minimum coverage with one-to-one matching |

### 1.1 Method

Verify checkpoint and prediction lineage against immutable V25 and V17 receipts. Load original B-mode-indexed A2 point coordinates and raw-to-fused correspondence. Compare frozen semantic probabilities and eight-dimensional embedding byte-for-byte. Replay the four sealed choices and compare vertex-aligned semantics, raw score, admission, routing trace, membership and every V25-recorded center attribute. Reproduce physical Sacrum regions and anchor hypotheses. The V25 omitted-support and mixed-cluster accounting must reconcile per anatomy.

The original V17 actor rebuilds measured family and track descriptors, reliability, Sacrum alternatives, E2 topology, signed learned relationship probabilities, A1/H2/H3 hypotheses where available, cautious completions, S2 rank and P2 acceptance. It computes each arm independently from its own cluster membership, with no cross-pipeline predictions or reference identities as actor input. The original probabilities continue to weight the rebuilt anatomical part descriptors. For every arm, the archived multithreshold Sacrum extractor returns exactly the same raw hypotheses when V25's re-routed points are masked as when the frozen score matrix enters the original R2 actor. The reroutes lie outside the extractor's accepted Sacrum support.

D0 compares original raw and emitted labels, side, A1 fallback, P2 choice, anchors, topology, probabilities at 1e-12 absolute tolerance, and completed candidate point fingerprints, ranks and anchor provenance. D1–D3 begin only after all D0 case receipts match.

### 1.2 Setup

| Input or action | Path or job |
|---|---|
| Starting revision | `af2181f3ea3eb5421ee4ec61d4fdb1ce8b948084` |
| `ROOT` | `/blue/lampotan/share/vinhnguyen1/cssalt-sonogym/artifacts` |
| `V25` | `/orange/lampotan/shared/vinhnguyen1/sonogym-v25` |
| `OUT` | `/orange/lampotan/shared/vinhnguyen1/sonogym-v25-1` |
| Source numbering | `$ROOT/stage1-model-b-v17-20261211` and `$ROOT/stage1-model-b-v18` |
| Runtime | `/blue/lampotan/share/vinhnguyen1/cssalt-sonogym-runtime` |
| Stage A/B | `55575265`, `55575266_0/_1`, `55575267` |
| D0 and gate | `55575268_0–3`, `55575269` |
| D1–D3 | `55575270_0–3` |

Run with the Stage 1 CPU environment selected by `hpg/jobs/stage1_model_b_v25_1.sbatch`. Audit uses shards 0–1 and the actor uses shards 0–3.

```bash
python -m workflows.multi_anatomy.stage1_landmark_v25_1 "$ROOT" "$V25" "$OUT" lock
python -m workflows.multi_anatomy.stage1_landmark_v25_1 "$ROOT" "$V25" "$OUT" audit --workers 2 --shard "$AUDIT_SHARD"
python -m workflows.multi_anatomy.stage1_landmark_v25_1 "$ROOT" "$V25" "$OUT" audit-gate
python -m workflows.multi_anatomy.stage1_landmark_v25_1 "$ROOT" "$V25" "$OUT" baseline --workers 4 --shard "$ACTOR_SHARD"
python -m workflows.multi_anatomy.stage1_landmark_v25_1 "$ROOT" "$V25" "$OUT" baseline-gate
python -m workflows.multi_anatomy.stage1_landmark_v25_1 "$ROOT" "$V25" "$OUT" variants --workers 4 --shard "$ACTOR_SHARD"
```

All 28 D28, four calibration and 12 retrospective scenes were attempted. Four outer-fold and final historical routes are preserved. Actor eligibility and thresholds remain frozen without fitting.

### 1.3 Results

| Cluster oracle | D28 / 35,401 | Calibration / 6,519 | Retrospective / 14,797 |
|---|---:|---:|---:|
| D0 | 33,955 | 6,187 | 13,898 |
| D1 | 34,240 | 6,215 | 13,986 |
| D2 | 34,048 | 6,195 | 13,927 |
| D3 | 34,219 | 6,218 | 13,997 |

D0 reproduced exactly for all 44 anatomy cases. The gate opened before any rerouted actor was run.

**Verdict — representation and D0 reproduction passed.**

### 1.4 Reading it

- Rerouted variants differ only in the V25 inputs already sealed in their respective routes.
- E0 is an evaluator comparator with a different native reconstruction. Direct E0 advancement comparisons use fixed and shared support.
- All anatomy cases retain development exposure.

### 1.5 Files

| File | Contents |
|---|---|
| `protocol_lock.json` | Locked experiment code and prior route/lineage hashes |
| `representation_audit.json`, `baseline_replay.json` | All 44 exact audit and baseline receipts |
| `actor/D*/s*/` | Independent final maps, graph, signed probabilities, solvers and candidate provenance |

## 2. Instance-quality audit — which strict matches were lost?

**Criterion.** Reproduce strict and coverage-75 matching and account for gross losses and gains separately. Distinguish overlap, purity, coverage, fragmentation and matching competition.

### 2.1 Method

Retain the V8/V9 one-to-one assignment and V24 target qualification. An arm-local cluster competes for a reference instance by purity and coverage. Record all original and proposed member vertices, part/level/side ownership, overlap competitors, physical center, extent, gains and losses. A marginal purity outcome has a new same-part purity within 0.02 of the 0.85 threshold with sufficient coverage. Separately record actual purity change, which can exceed that threshold proximity. A tiny cluster has fewer than 12 measured points. Exact unchanged tiny sets are recognized by original membership overlap, independently of renumbered IDs.

### 2.2 Setup

The audit runs before any downstream actor. It uses `$V25/actor`, `$V25/evaluator`, and jobs `55575266_0/_1`. Numbering effects are joined only after generation.

### 2.3 Results

| Cohort and arm | Gross strict losses | Gross strict recoveries | Marginal purity losses | Larger purity losses |
|---|---:|---:|---:|---:|
| D28 D1 | 5 | 1 | 1 | 4 |
| D28 D2 | 1 | 0 | 1 | 0 |
| D28 D3 | 7 | 1 | 2 | 5 |
| Calibration D1/D2/D3 | 0 each | 0 each | 0 each | 0 each |
| Retrospective D1 | 1 | 1 | 1 | 0 |
| Retrospective D2 | 1 | 0 | 1 | 0 |
| Retrospective D3 | 1 | 1 | 1 | 0 |

All lost strict matches failed purity with coverage still above 50%. No loss was first explained by missing support or one-to-one competition. The D28 SAP on s0878 retains full coverage but purity drops from 92.86% to 68.42% on D1 and D3. The D28 SP on s1405 and retrospective SAP on s1287 retain their S0 coverage while purity crosses slightly below 85%. Their losses occur even under D2. D3 loses six net D28 strict matches and three net coverage-75 matches, with seven lost strict matches concealed by one recovery in the net count.

Of the D28 tiny clusters in D1 and D3, 103 and 98 have changed point sets or newly appear relative to S0. The net tiny inventory rises from 146 to 155 for both arms. All 201 changed/new sets participate in E2 with at least one incident edge. Respectively 90 and 84 appear in a completed candidate, and 47 and 39 receive a final level. The audit shows that these clusters enter reasoning. It does not isolate their causal effect on downstream selection.

Model B's part mistakes explain specific purity changes. The s0878 D1 left L4 SAP cluster maintains 13 target vertices and adds three L3 SP and two L4 SP qualified vertices. The s1405 D2 L2 SP cluster retains its 64 qualified target points and accumulates one extra left L3 SAP among other support. On s1287 D2, the left L5 SAP retains 47 true points and adds a left L5 TP, a cross-part change within the same level. On s1400 D1, left L3 SAP purity falls from 85.71% to 75.00% with the addition of a qualified left L2 TP. The detailed receipts preserve all transitions, including cross-side and nonqualified vertices.

**Verdict — strict deterioration was heterogeneous.** Large and marginal purity failures coexist. A strict loss is neither necessary nor sufficient for end-to-end damage. On s0878 D1 loses a strict instance while native correctness rises by 106 and fixed lumbar by 42. On s1400 D2 loses no strict match while damaging 89 previously correct native labels.

### 2.4 Reading it

- Threshold proximity does not imply a small change from the original purity.
- A weak fragment can alter a global candidate decision without containing many qualified reference points.
- Evaluator identities and lost-match diagnoses cannot influence actor routes.

### 2.5 Files

| File | Contents |
|---|---|
| `representation/s*.json` | Strict and coverage-75 transitions, original vertices, contamination ownership and competing clusters |
| `results/strict_instances.csv`, `results/tiny_clusters.csv` | Native graph participation and numbering context |

## 3. End-to-end validation — does added support survive generation and selection?

**Criterion.** Same-representation advancement requires a positive D28 native gain, at least 25 additional D28 fixed lumbar labels across two anatomies, a positive lower paired 95% D28 lumbar bound, and nonnegative fixed full and lumbar change in every cohort. Historical native performance must be preserved. Both fixed scopes need at least 99% shared-support preservation in every cohort and zero new catastrophes. A catastrophe is a transition from at least 20% to below 20% fixed lumbar correctness. Sacrum macro metrics may fall at most 0.25 percentage points, with no lost selected valid anchor and at most 2 mm raw shift or increase in selected boundary error. Complete E0 promotion additionally requires the separate E0 fixed/shared comparison. The official R2/G0 protocol stays separate.

### 3.1 Method

Score the completed actor inventory using V18 point labels and immutable native level ownership. The candidate oracle takes the highest scoring single complete map, with smallest ID as tie-break. For each newly measured membership, separately check if any complete candidate gives that point its correct level. The set-wise per-point availability and whole-map oracle are different diagnostics. Candidate rank is the original S2 rank for its completed map. Exact A1 fallback may lack an S2 rank. Report ranked/total completed candidates, solver states, graph components, edge agreement under qualified node ownership, feasible anchor/start pairs and P2 dispositions.

Aligned edge additions and removals compare variant endpoints to D0 through the largest original overlap of each measured node. This diagnostic tolerates membership changes and does not assume cluster IDs match. Numbering is evaluated directly on all measured qualified points and the exact original fixed bins. Relative offsets, dominant systematic signed shifts and L5 nodes use the V18 eligibility and shift rules. Count gains and damage against both D0 and E0 with the original V18 shared-support logic. Use 10,000 paired anatomy-bootstrap draws with seed 61. All reference data are opened only by the evaluator.

### 3.2 Setup

Use the completed actor receipts from §1 and the locked evaluator.

```bash
python -m workflows.multi_anatomy.stage1_landmark_v25_1_evaluate "$ROOT" "$V25" "$OUT"
```

Evaluation job `55575580`. All four arms use 35,401, 6,519 and 14,797 qualified native points respectively. E0 uses 33,796, 6,268 and 14,083. All arms use fixed full denominators 51,113, 8,190 and 23,485 and fixed lumbar denominators 17,592, 2,998 and 7,548.

### 3.3 Results

| Cohort | Arm | Cluster oracle | Candidate oracle | Correct native / qualified | Fixed full | Fixed lumbar |
|---|---|---:|---:|---:|---:|---:|
| D28 | E0 | 33,282 | 32,290 | 30,506 / 33,796 | 45,058 | 12,607 |
| D28 | D0 | 33,955 | 32,040 | 28,652 / 35,401 | 43,920 | 11,479 |
| D28 | D1 | 34,240 | 32,108 | 29,064 / 35,401 | 44,086 | 11,645 |
| D28 | D2 | 34,048 | 32,117 | 28,645 / 35,401 | 43,926 | 11,486 |
| D28 | D3 | 34,219 | 32,862 | 28,562 / 35,401 | 43,845 | 11,405 |
| calibration | E0 | 6,097 | 5,937 | 5,934 / 6,268 | 7,221 | 2,198 |
| calibration | D0 | 6,187 | 6,164 | 6,079 / 6,519 | 7,393 | 2,262 |
| calibration | D1 | 6,215 | 6,193 | 6,168 / 6,519 | 7,445 | 2,314 |
| calibration | D2 | 6,195 | 6,172 | 6,087 / 6,519 | 7,396 | 2,265 |
| calibration | D3 | 6,218 | 6,205 | 6,171 / 6,519 | 7,448 | 2,317 |
| retrospective | E0 | 13,428 | 12,268 | 11,625 / 14,083 | 20,103 | 4,874 |
| retrospective | D0 | 13,898 | 12,840 | 12,208 / 14,797 | 20,733 | 5,129 |
| retrospective | D1 | 13,986 | 13,298 | 12,661 / 14,797 | 20,920 | 5,316 |
| retrospective | D2 | 13,927 | 12,865 | 12,230 / 14,797 | 20,747 | 5,143 |
| retrospective | D3 | 13,997 | 13,309 | 12,671 / 14,797 | 20,926 | 5,322 |
| all44 | E0 | 52,807 | 50,495 | 48,065 / 54,147 | 72,382 | 19,679 |
| all44 | D0 | 54,040 | 51,044 | 46,939 / 56,717 | 72,046 | 18,870 |
| all44 | D1 | 54,441 | 51,599 | 47,893 / 56,717 | 72,451 | 19,275 |
| all44 | D2 | 54,170 | 51,154 | 46,962 / 56,717 | 72,069 | 18,894 |
| all44 | D3 | 54,434 | 52,376 | 47,404 / 56,717 | 72,219 | 19,044 |

| Cohort | Arm | Native gain / damage vs D0 | Fixed lumbar gain / damage vs D0 | Full / lumbar preservation vs D0 | Full / lumbar preservation vs E0 | Fixed lumbar Δ vs D0, p.p. [95% CI] |
|---|---|---:|---:|---:|---:|---:|
| D28 | D1 | 640 / 228 | 281 / 115 | 99.73816% / 98.99817% | 94.19% / 84.61% | +0.94 [-0.41, +2.46] |
| D28 | D2 | 134 / 141 | 75 / 68 | 99.84290% / 99.40761% | 93.74% / 83.02% | +0.04 [-0.64, +0.55] |
| D28 | D3 | 437 / 527 | 185 / 259 | 99.40801% / 97.74371% | 93.65% / 82.71% | -0.42 [-3.10, +1.25] |
| calibration | D1 | 101 / 12 | 55 / 3 | 99.95942% / 99.86737% | 96.67% / 89.78% | +1.73 [+0.26, +4.07] |
| calibration | D2 | 8 / 0 | 3 / 0 | 100.00000% / 100.00000% | 96.07% / 87.82% | +0.10 [+0.00, +0.28] |
| calibration | D3 | 104 / 12 | 58 / 3 | 99.95942% / 99.86737% | 96.71% / 89.92% | +1.83 [+0.45, +4.07] |
| retrospective | D1 | 709 / 256 | 289 / 102 | 99.50803% / 98.01131% | 97.39% / 91.84% | +2.48 [-0.98, +7.78] |
| retrospective | D2 | 22 / 0 | 14 / 0 | 100.00000% / 100.00000% | 97.33% / 91.59% | +0.19 [+0.08, +0.32] |
| retrospective | D3 | 719 / 256 | 295 / 102 | 99.50803% / 98.01131% | 97.42% / 91.96% | +2.56 [-0.91, +7.86] |
| all44 | D1 | 1,450 / 496 | 625 / 220 | 99.69464% / 98.83413% | 95.33% / 86.98% | +1.44 [+0.04, +3.23] |
| all44 | D2 | 164 / 141 | 92 / 68 | 99.90423% / 99.63964% | 94.97% / 85.68% | +0.09 [-0.34, +0.41] |
| all44 | D3 | 1,260 / 795 | 538 / 364 | 99.49338% / 98.07101% | 95.01% / 85.80% | +0.62 [-1.41, +2.60] |

| Cohort | Arm | Outside cluster oracle | Cluster-to-candidate | Candidate-to-output | Completed candidates | P2 A1 fallbacks |
|---|---|---:|---:|---:|---:|---:|
| D28 | D0 | 1,446 | 1,915 | 3,388 | 772 | 20 |
| D28 | D1 | 1,161 | 2,132 | 3,044 | 741 | 20 |
| D28 | D2 | 1,353 | 1,931 | 3,472 | 774 | 20 |
| D28 | D3 | 1,182 | 1,357 | 4,300 | 749 | 22 |
| calibration | D0 | 332 | 23 | 85 | 89 | 3 |
| calibration | D1 | 304 | 22 | 25 | 104 | 3 |
| calibration | D2 | 324 | 23 | 85 | 86 | 3 |
| calibration | D3 | 301 | 13 | 34 | 104 | 3 |
| retrospective | D0 | 899 | 1,058 | 632 | 306 | 8 |
| retrospective | D1 | 811 | 688 | 637 | 305 | 8 |
| retrospective | D2 | 870 | 1,062 | 635 | 310 | 8 |
| retrospective | D3 | 800 | 688 | 638 | 304 | 8 |
| all44 | D0 | 2,677 | 2,996 | 4,105 | 1,167 | 31 |
| all44 | D1 | 2,276 | 2,842 | 3,706 | 1,150 | 31 |
| all44 | D2 | 2,547 | 3,016 | 4,192 | 1,170 | 31 |
| all44 | D3 | 2,283 | 2,058 | 4,972 | 1,157 | 33 |

**Preservation.** No rerouted variant creates a new catastrophe relative to D0. Every variant still carries the D28 catastrophes on s1123 and s1379 relative to E0. D1 is 115 D28 lumbar damaged labels out of 11,479 previously correct, one label above the integer 1% damage budget. Its D28 lumbar point estimate gains 166, with the paired interval crossing zero. Its retrospective lumbar gains are concentrated on s1233. Excluding s1233 removes 501 of D1's 453 net native gains and 190 of its 187 net fixed lumbar gains. D3 similarly loses 39 native points relative to D0 across the other 11 retrospective scenes.

**Generation and selection.** D3 reduces the D28 generation gap by 558 points while raising the selection gap by 912. D1 gains 412 D28 native points with just 68 points of candidate-oracle increase and lowers selection regret by 344. D3 retrospective native numbering rises from 12,208 to 12,671 of 14,797 (85.63%), and its candidate ceiling is 13,309, nine points below the 90% native threshold of 13,318. Neither the achieved accuracy nor the candidate ceiling establishes performance on unseen anatomy. D28 D0/D1/D2/D3 assign 33,167/33,686/33,327/33,359 native points. Their correct among assigned are 86.39%/86.28%/85.95%/85.62%. The all-44 solver fallback counts are 2/2/1/3 and the distinct feasible anchor/start counts summed per scene are 51/52/50/52. The candidate receipts carry selected ranks, relative edge correctness and solver status. Relative-conditioned systematic shifts occur on s1123 and s1391 under D1, and on those two plus s1379 under D0, D2 and D3.

**Recovered points.** D1 recovers 509 qualified lumbar memberships across 44 scenes. The actor inventory can correctly assign 455 of them pointwise, P2 correctly assigns 338 levels and 230 full identities, and 324 have independently compatible part and instance ownership. D2's corresponding counts are 135, 123, 106, 86 and 116. D3's are 493, 460, 340, 238 and 316. D2 retains the V25 zero-damage representation oracle, but loses 141 previously correct native labels and 68 fixed lumbar labels on D28. The same D2 arm preserves every retrospective correct native and fixed label while adding 22 native and 14 fixed lumbar.

**Sacrum.** All measured regions and raw anchor coordinates are identical. On s0014, D2 and D3 select a different pre-existing anchor, moving the selected edge from −46.62 to −64.07 mm while the raw edge remains −28.12 mm. The selected absolute residual against the measured-support proxy worsens by 16.02 mm. D1's selected anchors are unchanged throughout. Retrospective Sacrum macro precision/recall/F1 is 98.890%/98.675%/98.777% for D0 and D1 and 98.909%/98.670%/98.784% for D2 and D3. The added genuine Sacrum lumbar memberships on D28/calibration/retrospective are 249/10/50 for D1, 4/0/3 for D2, and 230/10/52 for D3. This co-occurs with representation and graph changes. The study does not isolate the Sacrum contamination as the cause of any particular numbering change.

**Verdict — downstream efficacy and preservation did not jointly pass.** D1 improves all three end-to-end metrics in every cohort, yet fails D28 and retrospective preservation and the D28 lower confidence bound. D2 narrowly improves all-44 numbering but loses D28 native points and selects a poorer Sacrum anchor. D3 has the largest candidate headroom and regresses on D28 actual, full and lumbar correctness. No arm passes E0 promotion.


### 3.4 Reading it

- The oracle gaps are descriptive and depend on each arm's cluster partition and inventory.
- Raw Sacrum stability and selected Sacrum stability are separate checks. The selected boundary is compared to the measured-support proxy from V25 rather than clinical truth.

### 3.5 Files

| File | Contents |
|---|---|
| `results/cohort.csv`, `results/per_anatomy.csv` | Native, fixed, oracle, graph, solver, bootstrap and preservation outcomes |
| `results/recovered_points.csv` | Original routing exclusion through reconstructed node, candidate and final identity |
| `evaluator/candidates/D*/s*.json` | Every valid completed candidate, S2 rank and evaluator correctness |
| `results/decision.json` | Independent capacity, same-representation and E0 decisions |

## 4. Difficult cases and recommendation — which trade-offs matter?

**Criterion.** Trace the candidate-generation and selection pathways in the named cases and preserve the predeclared gate.

### 4.1 Method

Measure the per-case cluster oracle, candidate oracle, native and fixed lumbar output, strict-match changes, graph nodes/edges and selected-anchor changes. Interpret the larger ceilings alongside paired gain and damage. Use the stage explanations as diagnostics.

### 4.2 Setup

Read all-arm `results/per_anatomy.csv`, the original-indexed representation audit and sealed candidate receipts. Anatomy IDs are used only for reporting.

### 4.3 Results

Each cell reports cluster oracle / candidate oracle / native correct / fixed lumbar correct.

| Anatomy | D0 | D1 | D2 | D3 | Fixed lumbar denominator |
|---|---:|---:|---:|---:|---:|
| s1233 | 1332/779/697/286 | 1345/1198/1198/476 | 1337/782/699/287 | 1346/1199/1199/476 | 745 |
| s1372 | 1028/614/83/41 | 1039/621/2/1 | 1030/615/83/41 | 1040/622/2/1 | 623 |
| s0727 | 753/717/717/372 | 766/706/706/376 | 754/718/718/373 | 767/707/707/377 | 549 |
| s1395 | 832/799/795/241 | 843/809/809/246 | 835/801/796/242 | 844/810/810/247 | 502 |
| s1383 | 1686/1685/1685/789 | 1691/1690/1689/789 | 1688/1687/1687/789 | 1692/1691/1690/789 | 893 |
| s1123 | 1170/86/0/0 | 1193/178/0/0 | 1177/87/0/0 | 1185/927/0/0 | 687 |
| s1379 | 1932/1928/4/1 | 1944/1629/208/106 | 1935/1931/4/1 | 1942/1628/5/1 | 938 |
| s1391 | 888/887/2/0 | 893/891/2/0 | 889/888/2/0 | 893/891/2/0 | 414 |
| s1405 | 1321/898/898/302 | 1342/1075/805/258 | 1334/910/910/304 | 1343/1076/806/258 | 782 |
| s1403 | 1556/1545/1544/692 | 1561/1551/1549/692 | 1560/1549/1548/693 | 1561/1551/1549/692 | 743 |
| s0344 | 1504/1493/1493/707 | 1513/1500/1500/709 | 1507/1496/1496/709 | 1513/1500/1500/709 | 748 |
| s0878 | 1213/1210/1107/504 | 1214/1213/1213/546 | 1214/1211/1108/505 | 1214/1213/1213/546 | 565 |
| s0058 | 882/878/878/461 | 889/814/814/419 | 883/879/879/462 | 889/814/517/275 | 512 |
| s1400 | 1611/1605/1605/706 | 1614/1611/1607/708 | 1613/1607/1518/661 | 1614/1611/1607/708 | 789 |

- **s1233.** D1 changes 50/122 nodes/edges to 48/119 and raises candidate and actual native correctness to 1,198. Its fixed lumbar map gains 190 net, with 634 native gains and 133 damage. Selection of the rebuilt A1 delivers the highest available native result. Substantial representation loss remains.
- **s1372.** D1 changes 57/138 to 59/143. The candidate ceiling rises seven and actual falls 81. The highest-native candidate is rank 4 and lacks a positive measured S2 difference. The residual failure includes selection and unavailable complete mappings.
- **s0727, s1383 and s1395.** D1's graph grows by six, three and six edges respectively. On s0727 clustered capacity rises by 13 while available and actual native correctness each fall 11. The 14 gains and 25 losses differ from the four-bin fixed lumbar improvement. On s1383 the candidate ceiling improves five and fixed lumbar is unchanged. On s1395 one strict match is recovered and the fourteen-point native improvement includes selection of the strongest available map.
- **s1123.** D3 moves from 56/136 nodes/edges to 57/138. Candidate oracle rises 86 → 927, while actual remains zero. The best map is rank 27 with no positive measured S2 difference. D3 converts a large generation deficit into an unresolved selection deficit.
- **s1379 and s1391.** D1 s1379 actual improves by 204 despite a 299-point loss of candidate availability. It remains below the fixed catastrophic threshold relative to E0. On s1391, D1 adds three nodes and eight edges with output still two and candidate ceiling 891, preserving a large selection deficit.
- **s1405.** D1 loses a strict SP match and changes 46/115 nodes/edges to 48/114. Candidate oracle rises 177 while actual falls 93 through 16 gained and 109 damaged labels. Rank 12 is the highest-native candidate and lacks a positive measured S2 difference. D2 loses the same strict match while native rises 12.
- **s1403 and s0344.** D1 s1403 recovers one strict match and changes 49/121 to 55/138 while fixed lumbar stays 692. On s0344 D1 changes 50/126 to 52/130 and adds seven native and two fixed lumbar labels without native damage. All graphs in these named controls remain connected.
- **s0878, s0058 and s1400.** On s0878 D1's strict loss coexists with selection of the rank-one candidate and +106 actual native points. On s0058 D3 combines a 64-point candidate loss with 297 points of selection regret. On s1400 D2 has no strict loss, a two-point candidate improvement and an 87-point actual regression. Its selected fill-only map differs from the best available candidate. Selected anchor positions are unchanged for all named cases in the table. Per-case physical center, membership, contamination and fixed gain/damage are available in the tables and per-vertex receipts.

**Verdict — retain S0 for the starting representation in a separately approved semantic study.** Keep S1 as a matched admission comparator because it demonstrates that recovered support can reach final numbering. Use S3 as a conservative diagnostic and S4 to probe the selection gap. Target confident lumbar-versus-Sacrum errors as well as the cross-part contamination in weakened instances. Evaluate recalculated embeddings and paired downstream preservation before changing the official route.


### 4.4 Reading it

- The long-term target is independent held-anatomy numbering performance. These 44 scenes remain development-exposed.
- The instance head consumes semantic probabilities. Freezing its weights alone cannot hold embeddings fixed if a future training study changes the semantic predictions.
- Model A V3 A2 remains reconstruction champion. Clinical validation remains NOT_ESTABLISHED. Phase 1 stays open and Phase 2 stays outside scope.

### 4.5 Files

| File | Contents |
|---|---|
| `results/strict_instances.csv`, `results/recovered_points.csv` | Per-instance and per-point diagnostic traces |

## 5. Pipeline Replay and release — can all four independent maps be inspected?

**Criterion.** Preserve calibrated B-mode, exact vertices and actor/evaluator separation. Chromium must load all 44 cases in all four V25.1 variants.

### 5.1 Method

The existing Reconstruction selector offers numbered S0, S1, S3 and S4. The current variant has its independent measured graph, selected P2/A1 map, candidate ID/rank and Sacrum edge. Representation audit colors recovered support. The Reference toggle reveals lost strict-instance support and evaluation results. The measured graph remains attached to its own memberships and vertices.

### 5.2 Setup

```bash
bash hpg/jobs/stage1_model_b_v25_1.sbatch "$RUNTIME" "$ROOT" "$V25" "$OUT" tests
bash hpg/jobs/stage1_model_b_v25_1.sbatch "$RUNTIME" "$ROOT" "$V25" "$OUT" viewer
python -m workflows.multi_anatomy.stage1_landmark_v25_1_review "$ROOT" "$V25" "$OUT" package
```

### 5.3 Results

Regression job `55575874` passed 445 tests, including candidate fingerprint validation, arm-local graph endpoints and fixed shared-support comparison. Chromium job `55575875` loaded 176 numbered variants across 44 anatomy cases and checked edge endpoints, signed offset rows, P2 labels, evaluator switching, calibrated native and trapezoid scan views, playback and DPR 1/2. Fusion verification reproduced 37,405 frame slots and exact measured representatives.

Actor work totaled 1,386.54 case-seconds across 176 runs. The longest variant shard took 7 min 45 s on a single CPU. The evaluator took 29 s. Renderer export and Chromium took 1 min 54 s. Jobs used up to four CPUs across independent shards and no GPU.

**Verdict — engineering verification passed.** The ZIP recreates the scene, arm selector and evaluation overlays locally.

### 5.4 Reading it

- Offline entry point is `viewer/index.html`.
- The release includes frozen actor receipts, evaluator domains and the report.
- The generic V17 runner preserves two unused legacy archive fields, `center_accepted` and `center_status`, inherited from original G0. For the rerouted arms use the sealed V25 center ID, support, part and coordinates or the rebuilt actor node table for geometry and membership. The legacy flags do not enter the graph, evaluation or viewer.

### 5.5 Files

| File | Contents |
|---|---|
| `review/manifest.json`, `verification/browser-audit.json` | All arm-specific payload hashes and browser coverage |
| `MODEL_B_V25_1_END_TO_END_ROUTING_REVIEW.zip.sha256` | Offline archive checksum |
