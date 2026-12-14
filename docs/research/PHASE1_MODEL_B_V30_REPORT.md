# Phase 1 Model B V30 — Geometric recovery and anatomical evidence validation

V30 retains fixed lumbar joint identity as its primary endpoint over 28,138 physical bins. It uses frozen predictions and the original measured vertices to recover side, transfer geometric side to archived E0, and measure separate limits of the existing anatomical graph.

## Result

**Legacy fill restores all 242 V29 losses and yields 22,617 / 28,138 joint bins. On archived E0 it yields 23,220 / 28,138 with every original E0-correct label retained. The geometric graph variants fail the fitting gate.**

| Step | Comparison | Measured | Verdict |
|---|---|---|---|
| V29 recovery | Exact damaged-bin audit | All 242 V29 losses were unresolved side. Legacy fill restores all 242 | Pass |
| E0 transfer | Preserve the archived maps and improve joint identity | +3,541 bins with 100% original full and lumbar preservation | Research advancement |
| Candidate inventory | Joint accuracy on sealed maps | Best primary pool 24,829 versus emitted 22,617 | Ranking and generation limits remain |
| Relative geometry | Positive fitting evidence with coverage preserved | Neither G2 nor G3 passes | No V27 solver transfer |
| Full promotion | Joint gain and the complete preservation protocols | E0 S1 preserves 96.67% official shared lumbar labels. The primary also misses E0 and official preservation | Retain champions |

Model A V3 A2 stays reconstruction champion, archived E0 stays end-to-end champion, and R2/G0 stays official. All 44 anatomies have development exposure. Clinical validation remains `NOT_ESTABLISHED`. Phase 1 stays open and Phase 2 is outside scope.

## 1. Side recovery and E0 transfer — which side abstentions can be recovered?

`stage1_landmark_v30.py` seals actor outputs. `stage1_landmark_v30_evaluate.py` audits matching fixed labels and incorrect fills.

**Criterion.** Reproduce every V29 A0 and A1 count and E0's perfect-side ceiling. Require positive paired gain, at least 25 additional joint bins across at least two anatomies, an improved lower tail, and the 22,511-bin milestone. Promotion further requires ≥99% shared preservation in both scopes, zero catastrophes crossing below 20%, no historical regression, no drop above two points on a ≥75% baseline case, and Sacrum and anchor protection. Test the arm-local, E0 and original official R2/G0 comparisons separately.

### 1.0 Quantities

| Quantity | Definition |
|---|---|
| Fixed lumbar joint | Original reference bin with corresponding measured vertex within 2 mm and jointly correct part, level and side. All 28,138 bins remain in the denominator |
| Fixed component | Correct part, level or side with measured correspondence on the same fixed denominator |
| Fixed full | Original 82,788-bin physical domain with an unnumbered Sacrum category |
| Native level | Correct level on qualified measured lumbar vertices, 56,717 on A2 and 54,147 on E0 |
| Macro and lower tail | Mean anatomy accuracy and mean of the 11 lowest all-cohort anatomy scores |
| Reversed fill | Newly filled left or right side against the opposite reference on a previously unresolved fixed bin |

### 1.1 Method

- Verify physical coordinates, nearest vertex indices, raw-to-fused mappings, membership and every archived actor field. Reproduce V29 geometric sides and evaluator masks. Fit E0 bilateral offsets only on its own eligible D0 reconstructions, with 17 fitting cases per fold and all 28 D28 cases for the frozen historical route.
- **S0** uses the V29 B2 measured geometry. **S1** fills only previously unresolved TP/SAP points with an original lateral label. **S2** requires three resolved neighbors from the same cluster within 6 mm with no observed opposing side, at least 1 mm signed distance, a centerline witness within 30 mm and consistency with any original side. S1 is the predeclared primary recovery. Freeze levels, part, Sacrum and selected anchors for all three policies.
- Record damaged-bin direction, uncertainty, nearest centerline witness, original cluster, geometric neighbors and acquisition lanes. The original-actor receipt records side differences against S0. Only recovered unresolved labels under S1 or S2 count as fills.
- Assess official preservation using the actual sealed V13.6-B E0/G0 rule on its original R2 measured predictors. Compare on shared support. Use 10,000 paired anatomy bootstrap draws with seed 30.

### 1.2 Setup

| Input | Resolved value |
|---|---|
| Base revision | `4a4fe32efb04baba335487616749b328c5064e35` |
| `ROOT` | `/blue/lampotan/share/vinhnguyen1/cssalt-sonogym/artifacts` |
| `OUT` | `/orange/lampotan/shared/vinhnguyen1/sonogym-v30` |
| Sealed prior results | `$OUT/../sonogym-v29`, `$OUT/../sonogym-v28/traces/held`, `$ROOT/stage1-model-b-v17-20261211/evaluation` |
| Official comparator | `$ROOT/stage1-model-b-v13-6b-20261208` with original R2 measured predictors |
| Jobs | Lock `55701243`, offset fitting `55702294_0–3`, inner actors `55702295_0–3`, gate `55702296`, actors `55702297_0–7`, evaluation `55702298_0–7`, aggregation `55702733` |

```bash
python -m workflows.multi_anatomy.stage1_landmark_v30 "$ROOT" "$OUT" lock
python -m workflows.multi_anatomy.stage1_landmark_v30 "$ROOT" "$OUT" fit-e0 --workers 4 --shard "$SHARD"
python -m workflows.multi_anatomy.stage1_landmark_v30 "$ROOT" "$OUT" fit-actor --workers 4 --shard "$SHARD"
python -m workflows.multi_anatomy.stage1_landmark_v30_evaluate "$ROOT" "$OUT" fit-gate
python -m workflows.multi_anatomy.stage1_landmark_v30 "$ROOT" "$OUT" held-actor --workers 8 --shard "$SHARD"
python -m workflows.multi_anatomy.stage1_landmark_v30_evaluate "$ROOT" "$OUT" score --workers 8 --shard "$SHARD"
python -m workflows.multi_anatomy.stage1_landmark_v30_evaluate "$ROOT" "$OUT" summary
```

All 28 D28, four calibration and 12 retrospective cases remain in all three representations. The fitting graph gate uses 16 inner routes and 14 distinct anatomies.

### 1.3 Results

| Configuration | Correspondence | Part | Side | Level | Actual joint | Macro | Worst | Bottom quartile | >90% |
|---|---|---|---|---|---|---|---|---|---|
| E0 original | 27,610/28,138 (98.12%) | 26,561/28,138 (94.40%) | 22,186/28,138 (78.85%) | 24,175/28,138 (85.92%) | 19,679/28,138 (69.94%) | 67.95% | 0.00% | 28.38% | 9/44 |
| E0 + geometry | 27,610/28,138 (98.12%) | 26,561/28,138 (94.40%) | 25,917/28,138 (92.11%) | 24,175/28,138 (85.92%) | 23,022/28,138 (81.82%) | 80.42% | 0.00% | 46.26% | 23/44 |
| E0 + legacy fill | 27,610/28,138 (98.12%) | 26,561/28,138 (94.40%) | 26,129/28,138 (92.86%) | 24,175/28,138 (85.92%) | 23,220/28,138 (82.52%) | 81.29% | 0.00% | 47.47% | 25/44 |
| E0 + supported fill | 27,610/28,138 (98.12%) | 26,561/28,138 (94.40%) | 26,152/28,138 (92.94%) | 24,175/28,138 (85.92%) | 23,244/28,138 (82.61%) | 81.49% | 0.00% | 48.74% | 24/44 |
| V27 original | 27,966/28,138 (99.39%) | 26,289/28,138 (93.43%) | 22,357/28,138 (79.45%) | 23,336/28,138 (82.93%) | 19,276/28,138 (68.51%) | 67.24% | 0.00% | 25.16% | 10/44 |
| V29 A1 | 27,966/28,138 (99.39%) | 26,289/28,138 (93.43%) | 25,741/28,138 (91.48%) | 23,336/28,138 (82.93%) | 22,375/28,138 (79.52%) | 78.41% | 0.00% | 38.42% | 23/44 |
| V30 primary + legacy fill | 27,966/28,138 (99.39%) | 26,289/28,138 (93.43%) | 26,043/28,138 (92.55%) | 23,336/28,138 (82.93%) | 22,617/28,138 (80.38%) | 79.42% | 0.00% | 41.03% | 23/44 |
| V30 primary + supported fill | 27,966/28,138 (99.39%) | 26,289/28,138 (93.43%) | 25,924/28,138 (92.13%) | 23,336/28,138 (82.93%) | 22,520/28,138 (80.03%) | 79.08% | 0.00% | 40.67% | 23/44 |
| J-Long original | 27,966/28,138 (99.39%) | 26,880/28,138 (95.53%) | 21,735/28,138 (77.24%) | 23,116/28,138 (82.15%) | 17,792/28,138 (63.23%) | 62.72% | 0.00% | 20.49% | 9/44 |
| J-Long + geometry | 27,966/28,138 (99.39%) | 26,880/28,138 (95.53%) | 26,346/28,138 (93.63%) | 23,116/28,138 (82.15%) | 22,052/28,138 (78.37%) | 77.80% | 0.00% | 32.01% | 27/44 |
| J-Long + legacy fill | 27,966/28,138 (99.39%) | 26,880/28,138 (95.53%) | 26,523/28,138 (94.26%) | 23,116/28,138 (82.15%) | 22,211/28,138 (78.94%) | 78.40% | 0.00% | 32.99% | 28/44 |
| J-Long + supported fill | 27,966/28,138 (99.39%) | 26,880/28,138 (95.53%) | 26,570/28,138 (94.43%) | 23,116/28,138 (82.15%) | 22,262/28,138 (79.12%) | 78.77% | 0.00% | 34.84% | 27/44 |

| Representation / arm | D28 | Calibration | Retrospective | Full identity all | Native level all |
|---|---|---|---|---|---|
| E0 original | 12,607/17,592 (71.66%) | 2,198/2,998 (73.32%) | 4,874/7,548 (64.57%) | 72,382/82,788 (87.43%) | 48,065/54,147 (88.77%) |
| E0 + geometry | 14,729/17,592 (83.73%) | 2,699/2,998 (90.03%) | 5,594/7,548 (74.11%) | 75,725/82,788 (91.47%) | 48,065/54,147 (88.77%) |
| E0 + legacy fill | 14,775/17,592 (83.99%) | 2,699/2,998 (90.03%) | 5,746/7,548 (76.13%) | 75,923/82,788 (91.71%) | 48,065/54,147 (88.77%) |
| E0 + supported fill | 14,848/17,592 (84.40%) | 2,707/2,998 (90.29%) | 5,689/7,548 (75.37%) | 75,947/82,788 (91.74%) | 48,065/54,147 (88.77%) |
| V27 original | 11,645/17,592 (66.19%) | 2,314/2,998 (77.18%) | 5,317/7,548 (70.44%) | 72,452/82,788 (87.52%) | 47,898/56,717 (84.45%) |
| V29 A1 | 13,372/17,592 (76.01%) | 2,757/2,998 (91.96%) | 6,246/7,548 (82.75%) | 75,551/82,788 (91.26%) | 47,898/56,717 (84.45%) |
| V30 primary + legacy fill | 13,584/17,592 (77.22%) | 2,787/2,998 (92.96%) | 6,246/7,548 (82.75%) | 75,793/82,788 (91.55%) | 47,898/56,717 (84.45%) |
| V30 primary + supported fill | 13,484/17,592 (76.65%) | 2,786/2,998 (92.93%) | 6,250/7,548 (82.80%) | 75,696/82,788 (91.43%) | 47,898/56,717 (84.45%) |
| J-Long original | 10,674/17,592 (60.68%) | 2,262/2,998 (75.45%) | 4,856/7,548 (64.33%) | 70,792/82,788 (85.51%) | 47,332/56,717 (83.45%) |
| J-Long + geometry | 13,434/17,592 (76.36%) | 2,785/2,998 (92.90%) | 5,833/7,548 (77.28%) | 75,052/82,788 (90.66%) | 47,332/56,717 (83.45%) |
| J-Long + legacy fill | 13,561/17,592 (77.09%) | 2,785/2,998 (92.90%) | 5,865/7,548 (77.70%) | 75,211/82,788 (90.85%) | 47,332/56,717 (83.45%) |
| J-Long + supported fill | 13,547/17,592 (77.01%) | 2,785/2,998 (92.90%) | 5,930/7,548 (78.56%) | 75,262/82,788 (90.91%) | 47,332/56,717 (83.45%) |

| Anatomy | V29 damage | S1 recovered | S2 recovered |
|---|---|---|---|
| s1364 | 111 | 111 | 20 |
| s1029 | 57 | 57 | 16 |
| s1374 | 36 | 36 | 31 |
| s0928 | 27 | 27 | 19 |
| s0812 | 8 | 8 | 2 |
| s0885 | 3 | 3 | 0 |

| Configuration | Local full / lumbar | E0 full / lumbar | Official full / lumbar | Joint gained | Joint damaged | Reversed fills |
|---|---|---|---|---|---|---|
| E0 + geometry | 99.73% / 98.99% | 99.73% / 98.99% | 98.17% / 96.02% | 3541 | 198 | 0 |
| E0 + legacy fill | 100.00% / 100.00% | 100.00% / 100.00% | 98.34% / 96.67% | 3541 | 0 | 351 |
| E0 + supported fill | 99.84% / 99.42% | 99.84% / 99.42% | 98.29% / 96.47% | 3679 | 114 | 17 |
| V29 A1 | 99.67% / 98.74% | 95.83% / 88.83% | 95.96% / 89.40% | 3341 | 242 | 0 |
| V30 primary + legacy fill | 100.00% / 100.00% | 96.06% / 89.70% | 96.19% / 90.27% | 3341 | 0 | 280 |
| V30 primary + supported fill | 99.79% / 99.20% | 95.91% / 89.12% | 96.05% / 89.75% | 3398 | 154 | 0 |
| J-Long + geometry | 99.78% / 99.11% | 96.04% / 89.31% | 96.05% / 89.88% | 4419 | 159 | 0 |
| J-Long + legacy fill | 100.00% / 100.00% | 96.25% / 90.07% | 96.22% / 90.49% | 4419 | 0 | 342 |
| J-Long + supported fill | 99.90% / 99.62% | 96.16% / 89.75% | 96.15% / 90.23% | 4538 | 68 | 0 |

Primary S1 gains 242 relative to V29 A1 with no damage to V29 A1. Paired 95% interval **+0.13 to +1.89 pp**. S1 fills 818 matched lumbar bins, including 280 reversed fills. Primary S2 gains 145 relative to V29 A1, recovers 88 of the 242 original losses and adds zero reversed fills. E0 S1 gains 3,541 relative to E0, paired interval **+8.56 to +16.96 pp**, and stays below the **23,867-bin** perfect-side ceiling. E0 S2 gains 24 bins over S1 but damages 114 previously correct E0 bins and reduces the >90% count from 25 to 24.

**Verdict.** Legacy fill reaches the 80% research milestone in the primary and E0. Full promotion fails. E0 S1 protects its own output but official shared lumbar preservation is 96.67%. It also crosses the declared strong-case tolerance on s1374 and s0058 relative to official maps. The primary fails the E0 and official preservation tests.

### 1.4 Reading it

- The gain is in side. The part, native vertebral numbering and selected Sacrum anchor of each representation remain exact.
- Pairing the outcomes by anatomy supports the average gain. The worst joint score is still zero on all three representations.

### 1.5 Files

[Per anatomy](PHASE1_MODEL_B_V30_PER_ANATOMY.csv), [per cohort and preservation](PHASE1_MODEL_B_V30_PER_COHORT.csv), [damaged-bin audit](PHASE1_MODEL_B_V30_SIDE_DAMAGE.csv), [method lock](PHASE1_MODEL_B_V30_METHOD_LOCK.json), [dependency lineage](PHASE1_MODEL_B_V30_LINEAGE.json), [advancement](PHASE1_MODEL_B_V30_ADVANCEMENT.json).

## 2. Existing candidate inventories — is the joint potential already present?

`stage1_landmark_v30_evaluate.candidate_rows` grades all sealed candidates on each representation's S1 side.

**Criterion.** Measure the joint gap from emitted to best admissible pool, unrestricted pool and fixed representation ceilings. Oracle selection remains evaluator-only.

### 2.1 Method

- Verify every available candidate fingerprint while keeping its original level map and the same part and recovered side. Reuse the original S2 top and original P2 admissibility. E0 eligibility uses the archived decision reasons. Primary and J-Long use the exact sealed lists.
- For the fixed-cluster bound, choose only one ideal level per cluster with side and part fixed. For perfect level, allow every matched bin with correct part and side to receive its true level.

### 2.2 Setup

Run score and summary as in §1.2. Sources are the V27 primary, V28 J-Long/S1 and E0 actor inventories. All 3,838 emitted and competing maps are scored with audited measured indices.

### 2.3 Results

| Joint capacity · cases >80 / >85 / >90% | V30 primary S1 | E0 S1 | J-Long S1 |
|---|---|---|---|
| Emitted | 22,617/28,138 (80.38%) · 32 / 28 / 23 | 23,220/28,138 (82.52%) · 33 / 32 / 25 | 22,211/28,138 (78.94%) · 33 / 31 / 28 |
| Frozen S2 top | 20,755/28,138 (73.76%) · 31 / 28 / 22 | 22,854/28,138 (81.22%) · 32 / 29 / 23 | 23,278/28,138 (82.73%) · 34 / 32 / 28 |
| Best P2-eligible | 22,617/28,138 (80.38%) · 32 / 28 / 23 | 23,220/28,138 (82.52%) · 33 / 32 / 25 | 22,214/28,138 (78.95%) · 33 / 31 / 28 |
| Best pool | 24,829/28,138 (88.24%) · 35 / 31 / 24 | 24,408/28,138 (86.74%) · 35 / 34 / 29 | 24,659/28,138 (87.64%) · 36 / 34 / 33 |
| Best level per fixed cluster | 25,474/28,138 (90.53%) · 39 / 33 / 28 | 25,462/28,138 (90.49%) · 38 / 36 / 32 | 25,955/28,138 (92.24%) · 40 / 38 / 35 |
| Perfect level per bin | 25,788/28,138 (91.65%) · 40 / 37 / 30 | 25,877/28,138 (91.96%) · 40 / 38 / 35 | 26,270/28,138 (93.36%) · 40 / 39 / 37 |

**Verdict.** The original P2 eligibility ceiling equals emitted joint on the primary and E0. The unrestricted primary pool exposes 2,212 additional correct bins but supports only 24/44 cases over 90%. Better selection alone on these inventories cannot achieve the per-anatomy objective.

### 2.4 Reading it

- Perfect level with fixed S1 part and side reaches 30/44 primary, 35/44 E0 and 37/44 J-Long above 90%. J-Long's inherited D28 exposure remains explicit.
- Fixed-cluster and unconstrained level bounds address different restrictions. Neither describes achieved anatomical identity.

### 2.5 Files

[Per-anatomy candidate capacity](PHASE1_MODEL_B_V30_CANDIDATE_PER_ANATOMY.csv), [all candidate maps](PHASE1_MODEL_B_V30_CANDIDATE_MAPS.csv), [cohort capacity](PHASE1_MODEL_B_V30_CANDIDATE_CAPACITY.csv).

## 3. Geometric tracks and anchor interventions — what helps relative numbering?

`stage1_landmark_v30_graph.py` compares E2 topologies and a transparent signed spacing model. `stage1_landmark_v30_oracles.py` restricts reference interventions to qualified measured nodes.

**Criterion.** A generator transfer requires positive paired fitting lower bounds on matched signed correctness and on correct qualified pair opportunities, at least six eligible fitting anatomies and no coverage loss. Compare anchor and relative interventions on each intervention's matched eligibility set.

### 3.1 Method

- **G0** replays original E2. **G1** uses evaluator-only qualified unmixed side on original coordinates. **G2** uses measured side with original coordinates. **G3** uses measured side and projected local coordinates. A lateral track requires ≥75% concordance and no opposite resolved points. SP retains its own track. Reference level qualification requires at least six qualified points and ≥80% dominant ownership.
- Each topology uses the same raw signed spacing evidence. Compute signed deltas from axial position divided by fitting spacing, rounded to the nearest integer. Baseline learned E2 predictions remain archived and are scored separately on their original feature contract. Do not pass G2/G3 geometry into that estimator.
- The relative-only intervention supplies ideal offsets within eligible components and keeps measured anchor-admitted translations and original ordering. Anchor-only identifies one qualified measured L5 node and translates its existing relative component without fabricating another level assignment. Both combines the two on eligible support. The observed control is the emitted map restricted to the qualified node population.
- The observed anchor witness uses a measured Sacrum hypothesis within 8 mm of a qualified measured reference boundary and at least 50% true Sacrum in its vertex set. Its L5 association is within 12 mm of the fitting gap expectation. Unavailable anchors and incompatible translations remain explicit.

### 3.2 Setup

Use the original E2 context and the actor seals in §1.2. Hold the sealed choice in `$OUT/fitting_gate.json`. The original V27 four-solve transfer is conditional on that gate.

### 3.3 Results

| Arm | Signed correct / qualified edges | Matched original pair correct | Same-level correct / predicted | Adjacent confused / available | Correct tracks / eligible | Connected / qualified nodes | Contradictory cycles |
|---|---|---|---|---|---|---|---|
| G0 | 1470 / 1539 | 1470 / 1539 | 861 / 896 | 36 / 644 | 816 / 839 | 869 / 882 | 1 / 359 |
| G1 | 1511 / 1583 | 1470 / 1539 | 831 / 867 | 38 / 715 | 839 / 839 | 872 / 882 | 0 / 363 |
| G2 | 1458 / 1530 | 1470 / 1539 | 830 / 864 | 35 / 654 | 717 / 839 | 863 / 882 | 0 / 395 |
| G3 | 1452 / 1524 | 1464 / 1539 | 827 / 859 | 33 / 649 | 717 / 839 | 861 / 882 | 3 / 405 |

G2 retains 99.10% fitting qualified-edge coverage and has zero matched signed gain. G3 retains 92.41% and loses correct signed opportunities, with paired 95% interval **−8.72 to −0.75 pp**. The original archived learned estimator gives 1,464/1,539 correct on G0 edges.

| Intervention | Eligible anatomies | Fixed joint | Observed on same anatomies | Native level | Qualified measured vertices | Assigned | Joint >90% |
|---|---|---|---|---|---|---|---|
| observed | 44/44 | 22,304/28,138 (79.27%) | 22,304/28,138 (79.27%) | 47,288/56,717 (83.38%) | 53,839 | 52,828 | 21 |
| relative_only | 44/44 | 23,637/28,138 (84.00%) | 22,304/28,138 (79.27%) | 50,473/56,717 (88.99%) | 53,839 | 51,352 | 26 |
| anchor_only | 19/44 | 11,020/12,278 (89.75%) | 10,696/12,278 (87.12%) | 23,519/25,184 (93.39%) | 24,166 | 23,965 | 10 |
| both | 20/44 | 11,819/13,060 (90.50%) | 11,066/13,060 (84.73%) | 25,247/26,676 (94.64%) | 25,441 | 25,441 | 13 |

| Scene | V30 primary actual | Unrestricted pool | Fixed-cluster level | Perfect level | Relative-only | Anchor-only | Both |
|---|---|---|---|---|---|---|---|
| s1372 | 1 | 303 | 509 | 551 | 455 | Unavailable | Unavailable |
| s1391 | 0 | 325 | 325 | 325 | 324 | 324 | 324 |
| s1123 | 0 | 600 | 602 | 609 | 0 | Unavailable | Unavailable |
| s1379 | 106 | 792 | 906 | 907 | 62 | Unavailable | Unavailable |
| s1233 | 567 | 567 | 618 | 660 | 577 | 526 | 577 |
| s1405 | 375 | 517 | 619 | 635 | 609 | Unavailable | 609 |
| s0762 | 607 | 607 | 705 | 711 | 705 | 607 | 705 |
| s1395 | 400 | 400 | 403 | 438 | 342 | Unavailable | Unavailable |
| s1364 | 625 | 625 | 625 | 632 | 622 | Unavailable | Unavailable |
| s1029 | 120 | 120 | 120 | 120 | 120 | Unavailable | Unavailable |
| s1374 | 573 | 573 | 580 | 588 | 580 | 573 | 580 |
| s0928 | 648 | 648 | 650 | 656 | 643 | Unavailable | Unavailable |

**Verdict.** The improvement in side does not support these two E2 redesigns. No new candidate generation runs. Ideal eligible relative grouping with measured anchor admission adds 1,333 fixed joint bins on all 44 qualified controls. A single correct absolute witness adds 324 bins on its 19 evaluable anatomies with the emitted relative offsets held fixed. Both interventions can matter, and the relative and anchor deltas apply to different support.

### 3.4 Reading it

- Perfect side on original geometry improves track assignment and connectivity while same-level correct E2 links decrease from 861 to 831. This bounds the tested topology and leaves other graph formulations unresolved.
- Relative offsets and insufficient absolute evidence both contribute. Missing or incompatible anchors do not have an imposed reference answer.
- A raw geometric score or a perfect-side graph is not used as a substitute learned actor feature or deployable policy.

### 3.5 Files

[Graph per anatomy](PHASE1_MODEL_B_V30_GRAPH.csv), [graph per cohort](PHASE1_MODEL_B_V30_GRAPH_COHORT.csv), [fitting gate](PHASE1_MODEL_B_V30_FITTING_GATE.json), [oracle per anatomy](PHASE1_MODEL_B_V30_COMPONENT_ORACLES.csv), [oracle cohort](PHASE1_MODEL_B_V30_COMPONENT_ORACLE_COHORT.csv).

## 4. Frozen semantic evidence — what would justify a targeted training study?

`stage1_landmark_v30_evaluate.semantic` audits probabilities and uses the existing V24 embedding evaluator on aligned A2 measurements.

**Criterion.** Distinguish moderate ambiguity, confident wrong routing and adjacent-instance overlap. A future study requires specific informative examples that are missing from the current measured evidence.

### 4.1 Method

- Score top one and top two labels, correct-class confidence, wrong confidence, confusion, and equal-width ten-bin reliability. The locked gate records raw fitting-side reliability. Held reliability is descriptive. No new calibration enters the actor.
- Reuse V24's anatomy-local hard-pair sampler. Compare frozen embedding, measured XYZ and their existing combined diagnostic. Treat each eligible anatomy as one summary for AUC.
- Track ambiguous TP/SAP pairs within 0.15 confidence and high-confidence wrong Sacrum admission at ≥0.90. Leave qualification and fixed support unchanged.

### 4.2 Setup

Run score and summary as in §1.2 with V17 and J-Long using identical A2 geometry. The raw semantic probability arrays come from their sealed upstream checkpoints. There is no Model B training.

### 4.3 Results

| Model | Part | Top 1 | Top 2 | Mean true-class score | True class <0.05 | Wrong at ≥0.90 |
|---|---|---|---|---|---|---|
| Selected | TP | 28,114/28,912 (97.24%) | 28,793/28,912 (99.59%) | 0.966 | 360 | 412 |
| Selected | SAP | 6,994/7,685 (91.01%) | 7,537/7,685 (98.07%) | 0.902 | 372 | 388 |
| Selected | SP | 18,820/20,120 (93.54%) | 19,947/20,120 (99.14%) | 0.926 | 501 | 568 |
| Selected | Sacrum | 138,365/140,897 (98.20%) | 140,585/140,897 (99.78%) | 0.978 | 988 | 1150 |
| JLong | TP | 28,387/28,912 (98.18%) | 28,849/28,912 (99.78%) | 0.978 | 249 | 286 |
| JLong | SAP | 7,149/7,685 (93.03%) | 7,521/7,685 (97.87%) | 0.925 | 318 | 318 |
| JLong | SP | 19,548/20,120 (97.16%) | 20,088/20,120 (99.84%) | 0.967 | 274 | 322 |
| JLong | Sacrum | 137,903/140,897 (97.88%) | 140,666/140,897 (99.84%) | 0.976 | 1271 | 1506 |

| Representation | Anatomies with hard pairs | Embedding AUC | XYZ AUC | Combined AUC |
|---|---|---|---|---|
| Selected | 40 | 0.8946 | 0.3594 | 0.6317 |
| JLong | 40 | 0.8882 | 0.3594 | 0.6364 |

The correct class is still in the top two on 2,349 of 2,789 primary lumbar top-one errors. Primary qualified lumbar predictions include 710 confident misroutes to Sacrum and 1,233 true-class scores below 0.05. J-Long reduces these strata to 225 and 841 on the same A2 support. Held descriptive ECE is 1.38% for the primary and 1.34% for J-Long on native support.

**Verdict.** The measured ambiguity supports testing context or calibration for some cases, while confident wrong Sacrum routing calls for different evidence. The current results do not justify another broad fine-tuning run.

### 4.4 Reading it

- A targeted supervised investigation would need verified lumbar positives confusable with cranial Sacrum and genuine Sacrum hard negatives in comparable views. Inspect transferred labels, boundary uncertainty and missing view support before selecting the examples.
- For the instance bottleneck, collect reliable measured pairs of nearby same-part structures from adjacent levels and matched same-instance pairs. Judge any proposed change on joint identity, instance recovery and Sacrum preservation.

### 4.5 Files

[Semantic and confusion](PHASE1_MODEL_B_V30_SEMANTIC.csv), [semantic by case](PHASE1_MODEL_B_V30_SEMANTIC_CASE.csv), [reliability](PHASE1_MODEL_B_V30_SEMANTIC_RELIABILITY.csv), [embedding by case](PHASE1_MODEL_B_V30_EMBEDDING.csv).

## 5. Review verification — do the exported maps reproduce the measured results?

The export reuses SonoGym Pipeline Replay with separate actor and evaluator payloads.

**Criterion.** Pass regression, Chromium alignment and B-mode checks for the existing 44-case viewer. Verify ZIP CRC and SHA-256 on Orange.

### 5.1 Method

- Display original and recovered side, restored vertices, side uncertainty and measured track and edge changes. Load G1 and fixed-domain error colors only when Reference is enabled.
- Check coordinate and vertex alignment, frozen part and level, and that all resolved side assignments remain unchanged under fallback.

### 5.2 Setup

```bash
RUNTIME=/blue/lampotan/share/vinhnguyen1/cssalt-sonogym-runtime
sbatch hpg/jobs/stage1_model_b_v30.sbatch "$RUNTIME" "$ROOT" "$OUT" tests
sbatch hpg/jobs/stage1_model_b_v30.sbatch "$RUNTIME" "$ROOT" "$OUT" viewer
sbatch hpg/jobs/stage1_model_b_v30.sbatch "$RUNTIME" "$ROOT" "$OUT" package
```

### 5.3 Results

The held actor and scoring batches take 42 and 34 seconds wall time respectively at up to four CPUs. Regression job `55702734` passes 476 tests, including seven new V30 tests. Chromium job `55702739` takes 3:29, verifies all 132 V30 reconstruction views across 44 anatomies, and explicitly checks exact vertex alignment, fixed numbering, resolved-side immutability, graph switching and separate reference loading. The Scan checks reproduce 37,405 frame slots with unchanged calibrated depth rendering.

**Verdict.** The measured maps, actor/evaluator loading boundaries and browser checks pass. The package job independently checks every ZIP entry and the resulting SHA-256.

### 5.4 Reading it

- The E0 transfer demonstrates a strong arm-local gain with exact side-only changes. The distinct official and external preservation results still govern promotion.
- The study retains fixed-domain uncertainty and oracle eligibility. It opens no independent evaluation cohort and begins no further training or acquisition.

### 5.5 Files

[Slurm job receipts](PHASE1_MODEL_B_V30_JOBS.psv), [Chromium receipt](PHASE1_MODEL_B_V30_BROWSER.json). The offline ZIP is `MODEL_B_V30_GEOMETRIC_EVIDENCE_REVIEW.zip` and the entry point is `viewer/index.html`.
