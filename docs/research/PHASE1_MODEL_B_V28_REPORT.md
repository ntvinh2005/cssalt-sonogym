# Phase 1 Model B V28 — Representation capacity and reliable anatomical decisions

V28 transfers the four-solve V27 generator to sealed J-Long/S1 and traces ranking and acceptance on three frozen representations. The target remains strictly above 90% native vertebral level correctness on every anatomy.

## Result

**J-Long/S1 gives sufficient cluster capacity on all 44 development anatomies. Generation reaches a candidate above 90% on 37, and P2 emits a map above 90% on 34. The proposed D1 guard accepts zero replacements on all three representations.**

| Step | Measured | Decision |
|---|---|---|
| Capacity | J-Long/S1 cluster oracle over 90% on 44/44, over 95% on 36/44 | Strongest worst-case representation control in this campaign |
| Generation | J-Long/S1 candidate oracle +131 points, 36 → 37 cases over 90% | Retain the bounded search comparison |
| Ranking and acceptance | J-Long best-of-S2/P2 50,904 vs emitted 47,332 native correct | Acceptance opportunity, conditional on having a high-ranking candidate |
| D1 | Identical to D0 on 132 held routes | No advancement |
| D2/D3 | Nested ranker inventories unavailable | Ineligible |

Retain Model A V3 A2, archived E0 and official R2/G0. No neural fitting took place. Clinical validation remains `NOT_ESTABLISHED`. Phase 1 remains open.

## 1. Capacity and generation — can J-Long use its stronger representation?

`stage1_landmark_v28_capacity` verifies original J-Long/S1 scores and transfers the unchanged V27 search.

**Criterion.** Reproduce the 44 original cluster, candidate, native and fixed scores. Search four times per anatomy with the original hard constraints and completion. Preserve the full original inventory.

### 1.0 Quantities

| Quantity | Definition |
|---|---|
| Native | Correct level on the original qualified measured lumbar points |
| Fixed full and lumbar | Correct part, level and side on the original aligned physical bins |
| Cluster oracle | Best one-level assignment per measured cluster under evaluator ownership |
| Structural ceiling | Best level assignment under V27 hard constraints on that measured graph |
| Candidate oracle | Highest native correctness of a complete map in the specified pool |
| Above 90% and 95% | Strict integer tests `10 * correct > 9 * n` and `20 * correct > 19 * n` |
| Tail | Mean accuracy over the lowest `ceil(anatomies / 4)` anatomy accuracies |
| Preservation | Retained correct labels on the matching measured support |
| Catastrophe | Crossing below 20% from at least 20%, with native and fixed lumbar evaluated separately |

### 1.1 Method

- Reuse V26 CPU predictions for J-Long/S1. Verify actor seals, checkpoint identities, measured XYZ, vertex IDs, raw-to-fused correspondence, graph nodes and original map signatures. Reconstruct S2/P2 on those exact arrays. No CPU/GPU substitution or new network inference.
- Apply the same signed E2 costs, H3 edge-drop cap, V27 unary budgets, four-second time limits, hard track precedence and candidate completion as V27. Keep null landmark hypotheses and allow one structured C1 hypothesis within the shared anchor budget. Deduplicate complete point-label maps.
- Audit all J-Long scenes at or below 95% cluster accuracy. Use archived point routing to exhaustively partition misses into unclustered support and cross-level mixing. Measure embedding and XYZ distance discrimination between same-level and different-level pairs within the largest mixed cluster. An AUC there is descriptive and uses correlated within-scene pairs.
- The archived J-Long checkpoint and inherited fit artifacts have D28 overlap. The historical C1 route is explicitly unavailable. Fold-specific Model A, Model B, relative-head and S2 dependencies remain in the [lineage](PHASE1_MODEL_B_V28_LINEAGE.json). All 44 cases are development-exposed.

### 1.2 Setup

| Item | Resolved input |
|---|---|
| Base revision | `2e24c6aff704401b10a1818aa5f9a245d21051d7` |
| `ROOT` | `/blue/lampotan/share/vinhnguyen1/cssalt-sonogym/artifacts` |
| `OUT` | `/orange/lampotan/shared/vinhnguyen1/sonogym-v28` |
| Frozen Model B | `$OUT/../sonogym-v26/lineage.json` and `held/actor/<fold>/JLong/S1/<sid>` |
| Reference domain | `$ROOT/stage1-model-b-v17-20261211/evaluation` |
| Prior search | `experiments/multi_anatomy/stage1_model_b_v27/protocol.json` and V27 method lock |
| Run | `55672406` seal and `55672407_0–7` four-solve transfer |

```bash
python -m workflows.multi_anatomy.stage1_landmark_v28_lock "$OUT" capacity
python -m workflows.multi_anatomy.stage1_landmark_v28_capacity "$ROOT" "$OUT" --workers 8 --shard "$SHARD"
```

The 44 original cases all remain in the analysis. A2 denominators are 35,401 native points on D28, 6,519 on calibration and 14,797 on retrospective. Fixed full denominators are 51,113, 8,190 and 23,485. Fixed lumbar denominators are 17,592, 2,998 and 7,548.

### 1.3 Results

| J-Long/S1 | Correct / native denominator | Above 90% | Worst | Tail |
|---|---:|---:|---:|---:|
| Cluster and certified structural oracle | 55,480 / 56,717 | 44/44 | 90.83% | 94.51% |
| Original candidate pool | 52,457 / 56,717 | 36/44 | 45.03% | 75.86% |
| Expanded candidate pool | 52,588 / 56,717 | 37/44 | 45.03% | 76.88% |
| Original P2 | 47,207 / 56,717 | 33/44 | 0% | 46.29% |
| Expanded P2 | 47,332 / 56,717 | 34/44 | 0% | 46.78% |

All 44 original scores reproduced. All 44 structural feasibility runs certified and retained the original cluster ceiling. The qualified V18 ideal-relative controls reach 51,740 points with a measured anchor and 54,883 with ideal absolute identity. Their qualified node subdomain restricts direct numerical comparison with unrestricted candidate capacity.

The pool grows from 1,260 to 1,389 distinct scene maps. All 176 solves yield an incumbent and 129 certify. Original S2/P2 compatibility passes on all 44. Search takes 2:48 wall time at up to four CPUs. Expanded P2 gains 125 native points on D28, concentrated on s0703 (1,387 → 1,512), and leaves the worst case at zero. The candidate oracle gains 128 D28 points and three retrospective points. Calibration is unchanged. Relative to the original J-Long P2, the expansion retains all previously correct shared labels in both fixed scopes. It gains 50 full and 50 lumbar bins. No selected anchor is lost. The largest increase in selected anchor error is 0.00 mm. There are 0 new fixed lumbar catastrophes and 0 newly failing successful anatomies.

| J-Long case at or below 95% | Cluster / qualified | Points needed for >95% | Unclustered | Mixed | Sacrum / confidence / assignment rejection | Local embedding AUC |
|---|---:|---:|---:|---:|---:|---:|
| s0762 | 1,572 / 1,669 | 14 | 65 | 32 | 48 / 4 / 13 | 0.908 |
| s1405 | 1,410 / 1,492 | 8 | 38 | 44 | 30 / 1 / 7 | 0.686 |
| s1123 | 1,212 / 1,277 | 2 | 64 | 1 | 37 / 2 / 25 | 0.971 |
| s0727 | 821 / 889 | 24 | 49 | 19 | 28 / 3 / 18 | 0.850 |
| s0928 | 1,598 / 1,695 | 13 | 76 | 21 | 62 / 2 / 12 | 0.888 |
| s1233 | 1,434 / 1,539 | 29 | 47 | 58 | 23 / 2 / 22 | 0.674 |
| s1372 | 1,134 / 1,206 | 12 | 44 | 28 | 30 / 5 / 9 | 0.833 |
| s1395 | 872 / 960 | 41 | 33 | 55 | 20 / 1 / 12 | 0.849 |

**Verdict.** Cluster capacity meets the 90% necessary condition on every existing anatomy. Engineering headroom remains limited by both semantic exclusion and local mixing. The eight cases need 143 additional correctable points in total to exceed 95% individually. Generation improves the candidate tail and leaves seven anatomies below or at the 90% candidate threshold.

### 1.4 Reading it

- J-Long/S1 has usable representation headroom on s1372, but expanded generation still reaches only 600 / 1,206 and P2 emits 111.
- s1233 and s1405 have particularly low local embedding ranking AUC relative to their measured XYZ distances in the largest mixed cluster.
- Yields from shared anatomical observations and distance pairs are descriptive. J-Long's pre-existing training exposure prevents independent D28 generalization claims.

### 1.5 Files

[J-Long generation counts](PHASE1_MODEL_B_V28_JLONG_CAPACITY.csv), [solver receipts](PHASE1_MODEL_B_V28_JLONG_SOLVER.csv), [error decomposition](PHASE1_MODEL_B_V28_REPRESENTATION.csv). The review archive retains all measured graph and pool provenance.

## 2. P2 trace and evaluator bounds — is the loss in ranking or acceptance?

`stage1_landmark_v28_decisions` independently reconstructs every original P2 condition. `stage1_landmark_v28_evaluate` scores the complete candidate map once on the original domains.

**Criterion.** Recover all S2 ranks, scores, map signatures and P2 decisions from the sealed inventories. Reproduce the V27 reference-chooses-S2-or-P2 checks of 48,137 and 48,476 native points, each with 31/44 cases above 90%.

### 2.1 Method

- Recover the original A1 comparison score, required margin, adjusted score after reassignment, provenance count, measured anchor gain and shared signed-edge agreement. Record every failed or unavailable condition. Exact A1 and the positive-score fill-only branch are distinct from reassignment.
- Anchor gain under original P2 requires the exact same measured caudal node set. Disagreement in topology can therefore leave the comparison unavailable even with measured Sacrum regions. Negative measured edge and anchor differences retain their explicit evidence status.
- For each evaluator bound, choose the highest native utility within the named alternatives; ties retain actual P2 where possible. Evaluate the corresponding point labels on the full and lumbar fixed domains. For each leave-one-condition-out diagnostic, replay original priority with that condition removed. The maximum benefit uses the same relaxed candidate set with evaluator selection. An improving or worsening candidate is judged relative to D0 native correctness.

### 2.2 Setup

```bash
python -m workflows.multi_anatomy.stage1_landmark_v28_lock "$OUT" decisions
python -m workflows.multi_anatomy.stage1_landmark_v28_decisions "$ROOT" "$OUT" fitting --workers 4 --shard "$SHARD"
python -m workflows.multi_anatomy.stage1_landmark_v28_evaluate "$ROOT" "$OUT" score fitting --workers 4 --shard "$SHARD"
python -m workflows.multi_anatomy.stage1_landmark_v28_decisions "$ROOT" "$OUT" held --workers 8 --shard "$SHARD"
python -m workflows.multi_anatomy.stage1_landmark_v28_evaluate "$ROOT" "$OUT" score held --workers 8 --shard "$SHARD"
python -m workflows.multi_anatomy.stage1_landmark_v28_evaluate "$ROOT" "$OUT" summary
```

Fit traces use the original V27 sealed nested-route diagnostics on V25.1/S1 and E4/S1. Held traces use the original V27 pools for both and the V28 J-Long transfer. The first fitting-score wrapper placed the optional phase after the shard option and failed before scoring. The fixed command rescored the existing traces. Jobs `55672969`, `55672971`, `55673392`, `55673423`, `55673428` and `55673429`.

### 2.3 Results

| Representation | Map or oracle | Native correct | Macro | Worst | Tail | >90% | Shared full / lumbar vs D0 |
|---|---|---|---|---|---|---|---|
| V25.1/S1 | Exact A1 | 47,433/56,717 | 84.03% | 0.00% | 49.61% | 30 | 99.712% / 98.916% |
| V25.1/S1 | S2 top | 43,923/56,717 | 79.20% | 0.17% | 28.88% | 30 | 97.373% / 90.128% |
| V25.1/S1 | Original P2 | 47,898/56,717 | 84.73% | 0.00% | 50.74% | 30 | 100.000% / 100.000% |
| V25.1/S1 | D1 output | 47,898/56,717 | 84.73% | 0.00% | 50.74% | 30 | 100.000% / 100.000% |
| V25.1/S1 | Best A1 or S2 | 48,115/56,717 | 85.12% | 0.17% | 50.99% | 31 | 99.952% / 99.818% |
| V25.1/S1 | Best A1, S2 or P2 | 48,137/56,717 | 85.17% | 0.17% | 51.20% | 31 | 99.960% / 99.850% |
| V25.1/S1 | Best S2 or P2 | 48,137/56,717 | 85.17% | 0.17% | 51.20% | 31 | 99.960% / 99.850% |
| V25.1/S1 | Best P2-eligible | 47,917/56,717 | 84.76% | 0.00% | 50.75% | 30 | 100.000% / 100.000% |
| V25.1/S1 | Unrestricted pool | 52,747/56,717 | 93.09% | 51.49% | 81.02% | 33 | 99.953% / 99.824% |
| E4/S1 | Exact A1 | 45,495/56,717 | 81.33% | 0.00% | 40.36% | 28 | 99.844% / 99.385% |
| E4/S1 | S2 top | 46,371/56,717 | 81.20% | 0.22% | 37.20% | 29 | 99.374% / 97.541% |
| E4/S1 | Original P2 | 45,763/56,717 | 81.80% | 0.00% | 40.44% | 28 | 100.000% / 100.000% |
| E4/S1 | D1 output | 45,763/56,717 | 81.80% | 0.00% | 40.44% | 28 | 100.000% / 100.000% |
| E4/S1 | Best A1 or S2 | 48,476/56,717 | 85.22% | 0.22% | 51.40% | 31 | 99.959% / 99.839% |
| E4/S1 | Best A1, S2 or P2 | 48,476/56,717 | 85.22% | 0.22% | 51.40% | 31 | 99.959% / 99.839% |
| E4/S1 | Best S2 or P2 | 48,476/56,717 | 85.22% | 0.22% | 51.40% | 31 | 99.959% / 99.839% |
| E4/S1 | Best P2-eligible | 45,783/56,717 | 81.84% | 0.00% | 40.44% | 28 | 100.000% / 100.000% |
| E4/S1 | Unrestricted pool | 51,849/56,717 | 91.55% | 38.84% | 74.50% | 34 | 99.884% / 99.546% |
| J-Long/S1 | Exact A1 | 46,824/56,717 | 83.39% | 0.00% | 46.18% | 31 | 99.764% / 99.061% |
| J-Long/S1 | S2 top | 49,119/56,717 | 85.97% | 9.20% | 53.86% | 33 | 99.329% / 97.330% |
| J-Long/S1 | Original P2 | 47,332/56,717 | 84.34% | 0.00% | 46.78% | 34 | 100.000% / 100.000% |
| J-Long/S1 | D1 output | 47,332/56,717 | 84.34% | 0.00% | 46.78% | 34 | 100.000% / 100.000% |
| J-Long/S1 | Best A1 or S2 | 50,845/56,717 | 90.29% | 9.20% | 69.80% | 36 | 99.928% / 99.713% |
| J-Long/S1 | Best A1, S2 or P2 | 50,904/56,717 | 90.44% | 9.20% | 69.80% | 36 | 99.966% / 99.865% |
| J-Long/S1 | Best S2 or P2 | 50,904/56,717 | 90.44% | 9.20% | 69.80% | 36 | 99.966% / 99.865% |
| J-Long/S1 | Best P2-eligible | 47,355/56,717 | 84.38% | 0.00% | 46.78% | 34 | 99.993% / 99.972% |
| J-Long/S1 | Unrestricted pool | 52,588/56,717 | 93.09% | 45.03% | 76.88% | 37 | 99.915% / 99.663% |

All 3,987 candidate decisions across 132 held routes reproduce S2 and P2. The best-of-S2/P2 reference choices as published are exactly 48,137 and 48,476 for V25.1/S1 and E4/S1. Both have 31/44 cases above 90%. J-Long/S1 reaches 50,904 and 36/44. Compared with actual D0, acceptance within this restricted choice has headroom of **239 / 2,713 / 3,572** native points for primary / E4 / J-Long. A broader ranking change is required to reach the unrestricted pool. The residual from best-of-A1/S2/P2 to the unrestricted candidate oracle is **4,610 / 3,373 / 1,684**. The best maps that already pass all original P2 eligibility conditions add just **19 / 20 / 23** points.

| One-condition stress | Primary V25.1/S1 | E4/S1 | J-Long/S1 |
|---|---:|---:|---:|
| Remove positive S2, newly eligible | 78 | 53 | 121 |
| Better / worse than D0 among new eligibles | 32 / 4 | 24 / 7 | 69 / 8 |
| Replayed native gain under original priority | +140 | +144 | +375 |
| Oracle gain under relaxed eligibility | +176 | +170 | +410 |
| New catastrophic or newly failing >90% cases in the replay | 0 | 0 | 0 |
| Remove anchor, newly eligible | 0 | 1 | 0 |
| Remove margin, risk, provenance or relative-edge gate one at a time | 0 | 0 | 0 |

A changed caudal group makes original P2 anchor evidence unavailable for 121/154 primary, 130/151 E4 and 101/129 J-Long generated maps with reassignment. It is the only failed applicable gate for zero generated maps. The positive-score stress changes mostly fill-only proposals. Worst-case stays zero on all three. Its favorable points come from a held diagnostic with both better and worse newly eligible candidates.

**Verdict.** Acceptance and ranking are both consequential. Removing one structural veto does not unlock the severe reassignment cases. Removing P2 entirely creates fixed-lumbar catastrophes on s0762 and s0928 for the primary, s0928 for E4 and s1287 for J-Long.

### 2.4 Reading it

- Families record the route that generated a map. Family multiplicity does not establish independent support.
- On E4 s1379, rank-one candidate 14 gives 1,942 / 1,992 native correct. It passes positive S2, the required score margin and the reassignment-adjusted score. It fails provenance multiplicity (H2 alone), lacks an anchor comparison because the caudal sets differ, and contradicts the relative-edge condition (mean signed probability change −0.04398 across 97 shared edges). P2 emits 2 correct.
- On primary s1123, candidate 37 gives 1,172 / 1,277 but S2 ranks it 20th. Score difference is −0.29927. Its risk score, margin, provenance, caudal comparison and relative-edge checks also fail.
- On primary s1391, candidate 5 gives 891 / 919 but is eighth and scores −0.50950 below A1. Its relative evidence is slightly favorable. J-Long solves the ranking subproblem on this case: S2 top gives 914 / 919. The accepted map remains zero because single-family provenance, caudal comparability and relative consistency fail.

### 2.5 Files

[Acceptance oracle table](PHASE1_MODEL_B_V28_ACCEPTANCE_ORACLES.csv), [per-candidate P2 audit](PHASE1_MODEL_B_V28_P2_CONDITIONS.csv), [counterfactual gate stress](PHASE1_MODEL_B_V28_COUNTERFACTUAL.csv). Full candidate maps, per-condition states and original P2 scores are in `traces/`.

## 3. Decision policy — does affirmative evidence support replacing P2?

**Criterion.** Require strictly improved pooled, macro, worst and lower-quartile native accuracy, more cases above 90%, a positive paired macro lower bound and ≥99% preservation on full and lumbar shared support. Require zero new catastrophes, no drop of a previously successful case, zero historical regression and no lost selected anchor or increase above 2 mm in anchor error. R2 and E0 fixed-domain checks remain separate.

### 3.1 Method

- Compare candidates on common measured support. Use changed incident edges when assignments disagree. Count disagreements on measured contradictory modal triangles and average available within-track contrasts. Evaluate the strongest favorable edge removed and removal of evidence tied to each sole-lane dependency. Record tiny nodes and axial IQR relative to fitted spacing for interpretation. These are correlated acquisition and graph perturbations.
- Evaluate fixed incremental preference on pairs with measured-point Jaccard overlap ≥0.95 and native utility gap ≥2 pp. The low-margin diagnostic uses the extra preference only within half the archived S2 margin unit and only if the feature has a non-tied score. Count each anatomy once and use 10,000 paired bootstrap resamples with seed 61. Compare severe and threshold pairs separately in the CSV.
- D0 is frozen S2/P2. D1 considers the same top-ranked S2 proposal against D0. It requires strictly positive S2 difference, Jaccard ≥0.95, no removed assignments, at least three witnesses, nonnegative common-edge changes under both stresses and at least 0.25 improvement for every admitted unambiguous structured Model C hypothesis. Null or ambiguous correspondence does not qualify. Historical cases use no assigned Model C route. The shifted-gap control reuses V27's measured one-spacing cranial proxy and remains diagnostic.
- D2 and D3 have no eligible disjoint nested ranking archives. Available fitting scenes contributed to their upstream S2 and relative heads. Recombining outer folds also includes held cases in inherited dependencies. No fitted selector, combination weights or historical threshold tuning is performed.

### 3.2 Setup

The complete numerical policy is sealed in the V28 protocol before actor replay. Run the trace, score and summary commands in §2.2. Historical 16 cases stay outside all estimator fitting and policy selection.

### 3.3 Results

On 1,495 matched primary fitting pairs from 14 anatomies, standalone signed edges score 53.53% versus 70.91% paired S2. The fixed low-margin contrast changes S2 preference from 70.91% to 71.25%, with a paired 95% incremental interval of −0.37 to +1.12 pp. Lane-robust evidence adds 0.17 pp on its 1,031 eligible pairs with an interval of −0.90 to +1.18 pp. The measured-cycle switch loses 0.63 pp. C1 has no eligible fitting pairs. On held J-Long matched pairs with usable C1, the fixed switch improves from 79.95% to 80.99% on 1,045 pairs across 17 anatomies (paired 95% interval +0.10 to +2.20 pp). This development diagnostic does not authorize a fitted selector or replacement release.

| D0 = D1 | Native pooled | Anatomy-macro | Worst | Tail | >90% | <20% | Fixed full / lumbar |
|---|---:|---:|---:|---:|---:|---:|---:|
| V25.1/S1 | 47,898 / 56,717 (84.451%) | 84.732% | 0% | 50.741% | 30/44 | 4/44 | 72,452 / 19,276 |
| E4/S1 | 45,763 / 56,717 (80.687%) | 81.799% | 0% | 40.438% | 28/44 | 5/44 | 70,975 / 18,055 |
| J-Long/S1 | 47,332 / 56,717 (83.453%) | 84.337% | 0% | 46.783% | 34/44 | 4/44 | 70,792 / 17,792 |

| D0 = D1 | Cohort | Native pooled | Macro | Tail | >90% | Fixed full | Fixed lumbar |
|---|---|---|---|---|---|---|---|
| V25.1/S1 | D28 | 29,064/35,401 (82.099%) | 83.117% | 45.447% | 19/28 | 44,086/51,113 | 11,645/17,592 |
| V25.1/S1 | calibration | 6,168/6,519 (94.616%) | 94.484% | 85.782% | 3/4 | 7,445/8,190 | 2,314/2,998 |
| V25.1/S1 | retrospective | 12,666/14,797 (85.598%) | 85.248% | 52.475% | 8/12 | 20,921/23,485 | 5,317/7,548 |
| E4/S1 | D28 | 28,432/35,401 (80.314%) | 81.731% | 44.044% | 16/28 | 43,674/51,113 | 11,286/17,592 |
| E4/S1 | calibration | 6,348/6,519 (97.377%) | 97.314% | 92.861% | 4/4 | 7,197/8,190 | 2,105/2,998 |
| E4/S1 | retrospective | 10,983/14,797 (74.225%) | 76.788% | 16.974% | 8/12 | 20,104/23,485 | 4,664/7,548 |
| J-Long/S1 | D28 | 28,950/35,401 (81.777%) | 83.215% | 41.608% | 21/28 | 43,242/51,113 | 10,674/17,592 |
| J-Long/S1 | calibration | 6,190/6,519 (94.953%) | 95.068% | 92.094% | 4/4 | 7,334/8,190 | 2,262/2,998 |
| J-Long/S1 | retrospective | 12,192/14,797 (82.395%) | 83.377% | 44.231% | 9/12 | 20,216/23,485 | 4,856/7,548 |

D1 retains every D0 shared correct label, never drops a previously successful case and adds no catastrophe. There is zero selected-anchor loss or error increase. The paired native gains are [0, 0] pp. Native scores describe level assignment on measured qualified lumbar points. Cross-representation preservation uses shared fixed physical support. Primary, E4 and J-Long lumbar preservation vs R2 is 98.845%, 89.210% and 85.559%, and vs E0 is 86.980%, 83.186% and 84.495%.

The strongest-margin Model C check fails on 44/44 primary, 43/44 E4 and 42/44 J-Long paths, including paths where S2 and P2 already agree. None of the affirmative cases passes the complete policy. Usable Model C correspondence is available on 16/28, 17/28 and 18/28 D28 routes, respectively. The shifted-gap proxy retains local support in 2, 2 and 1 cases respectively. These proxy results are diagnostic.

**Verdict.** D1 does not advance in any representation. Availability, ranking and acceptance remain distinct limitations. The oracle improvement for acceptance on J-Long is larger than the improvement still requiring ranking among lower-ranked maps.

### 3.4 Reading it

| J-Long/S1 | Qualified | Cluster | Structural | Candidate before → after | S2 top | P2 | D1 |
|---|---|---|---|---|---|---|---|
| s1372 | 1206 | 1134 | 1134 | 600 → 600 | 111 | 111 | 111 |
| s1391 | 919 | 915 | 915 | 914 → 914 | 914 | 0 | 0 |
| s1123 | 1277 | 1212 | 1212 | 575 → 575 | 421 | 0 | 0 |
| s1379 | 1992 | 1957 | 1957 | 1955 → 1955 | 1644 | 1 | 1 |
| s1233 | 1539 | 1434 | 1434 | 898 → 901 | 831 | 525 | 525 |
| s1395 | 960 | 872 | 872 | 858 → 858 | 780 | 858 | 858 |
| s0762 | 1669 | 1572 | 1572 | 1446 → 1446 | 1415 | 1446 | 1446 |
| s1405 | 1492 | 1410 | 1410 | 944 → 944 | 842 | 842 | 842 |
| s1374 | 1360 | 1336 | 1336 | 1334 → 1334 | 1238 | 1238 | 1238 |
| s0928 | 1695 | 1598 | 1598 | 1571 → 1571 | 1571 | 1571 | 1571 |
| s0727 | 889 | 821 | 821 | 817 → 817 | 806 | 806 | 806 |
| s0344 | 1519 | 1509 | 1509 | 1419 → 1419 | 849 | 1419 | 1419 |
| s1287 | 948 | 923 | 923 | 919 → 919 | 347 | 919 | 919 |

s1233 and s0762 retain their protected primary outputs at 1,198 and 1,364. The primary S2-only alternatives on those cases give 658 and 247 correct. On s1287, J-Long S2 top gives 347 and P2 preserves 919. s0344 and s0727 illustrate that a primary representation limit and a control's acceptance failure can coexist. s1405, s1395 and s0762 still have J-Long candidate ceilings below 90%. s1374 and s0928 already exceed 90% on J-Long after P2.

### 3.5 Files

[Per-anatomy CSV](PHASE1_MODEL_B_V28_PER_ANATOMY.csv), [per-cohort CSV](PHASE1_MODEL_B_V28_PER_COHORT.csv), [evidence](PHASE1_MODEL_B_V28_EVIDENCE.csv), [advancement outcomes](PHASE1_MODEL_B_V28_ADVANCEMENT.json).

## 4. Verification — did the review recover the exact measured maps and evidence?

**Criterion.** Preserve all 44 scenes and measured vertex correspondence, calibrated B-mode display, candidate-specific audit and evaluator isolation. Run regression and Chromium, then verify the package CRC and SHA-256.

### 4.1 Method

Reuse the existing Pipeline Replay. Provide original J-Long and expanded D0/D1 for the principal three representations. The new candidate selector previews any measured map in the chosen pool and shows its individual P2 conditions. A separate reference fetch displays evaluator correctness.

### 4.2 Setup

```bash
sbatch hpg/jobs/stage1_model_b_v28.sbatch "$RUNTIME" "$ROOT" "$OUT" tests
sbatch hpg/jobs/stage1_model_b_v28.sbatch "$RUNTIME" "$ROOT" "$OUT" viewer
sbatch hpg/jobs/stage1_model_b_v28.sbatch "$RUNTIME" "$ROOT" "$OUT" package
```

`RUNTIME=/blue/lampotan/share/vinhnguyen1/cssalt-sonogym-runtime`. Viewer entry `viewer/index.html`. The first viewer run regenerated all assets but the shell lacked the configuration script. Scan checks passed in that run and the V28 comparison checks were absent. The corrected shell preserves the configuration script and the verifier requires it.

### 4.3 Results

**Verdict.** Regression and viewer verification passed. Job `55673814` passed all 459 tests. Chromium `55674383` took 3:34 and loaded all 308 V28 views on 44 anatomies. It verified candidate-specific condition inspection, measured preview labels, and separate evaluator fetching. The original Scan suite retained calibrated native and trapezoid depth, playback, frame parity and desktop and mobile checks.

Held P2 tracing `55673423` took 0:49 and held scoring `55673428` took 0:28. Aggregate `55673429` took 0:17. The final review archive and the matching SHA-256 sidecar are on Orange under `$OUT`.

### 4.4 Reading it

- New candidate previews share the original measured geometry.
- No evaluator ownership or oracle score enters an actor payload.

### 4.5 Files

[Primary heatmap](PHASE1_MODEL_B_V28_HEATMAP_PRIMARY.png), [E4 heatmap](PHASE1_MODEL_B_V28_HEATMAP_E4.png), [J-Long heatmap](PHASE1_MODEL_B_V28_HEATMAP_JLONG.png), [Slurm receipts](PHASE1_MODEL_B_V28_JOBS.psv). The archive `MODEL_B_V28_RELIABLE_ANATOMICAL_DECISIONS_REVIEW.zip` includes `verification/browser-audit.json`, `review/manifest.json` and all scientific receipts.
