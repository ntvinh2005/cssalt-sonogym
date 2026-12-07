# Model B V10 — Supervised Anatomical Graph Refinement with Hard Example Mining

V10 initializes a sparse measured anatomical graph from G0 and refines
anonymous TP, SAP and SP instances with a signed edge objective.
It uses only existing authorized acquisitions and reference releases.

**A2 passed the development selection, with two calibration duplicate
clusters removed and no changes to its 15/16 strict or 14/16
higher-coverage recovery. Held results do not support replacing G0.
A4 shows a useful hard-mining signal, with a calibration merge
regression.**

| Cohort | A0 strict | A2 strict | A4 strict | Oracle strict |
|---|---:|---:|---:|---:|
| Fitting | 133/145 | 135/145 | 136/145 | 138/145 |
| Calibration | 15/16 | 15/16 | 15/16 | 15/16 |
| Historical validation | 35/44 | 34/44 | 37/44 | 40/44 |
| Retrospective | 38/43 | 39/43 | 39/43 | 40/43 |

Phase 1 remains open. Phase 2 was outside scope. Clinical validation
is `NOT_ESTABLISHED`.

## 1. Graph representation and Oracle — can the measured graph represent the desired partition?

`workflows.multi_anatomy.stage1_landmark_v10_run prepare` replays G0,
builds the graph, audits supported relationships, and scores geometric
and evaluator-only reference-assisted refinements.

**Criterion.** Reproduce the immutable membership and center arrays and
the published V8 strict and 75%-coverage metrics. Check node-level mixing
and within-identity connectivity before training. Compare the partial
reference Oracle against G0 using the same graph and solver.

### 1.0 Quantities

| Quantity | Definition |
|---|---|
| Strict recovery | One-to-one V8 matching at 85% qualified purity and 50% qualified surface coverage |
| 75%-coverage recovery | The same matching with 75% minimum coverage |
| Mixed node | A node with multiple complete verified identities or, where reported separately, multiple verified lumbar owners |
| Hard positive identity | A distinct qualified structure supplying at least one difficult positive candidate edge on one fitting anatomy |
| Hard negative identity pair | An unordered pair of qualified individual structures supplying at least one difficult negative edge on one fitting anatomy |
| Ownership pair | An unordered pair of qualified lumbar owners in one predicted part and fitting anatomy |
| Local boundary count | Unique qualified identity pairs or owner pairs represented by a local negative edge within one part and fitting anatomy |

### 1.1 Method

- G0 is the archived V9.1 D1-M1 with the original 0.60 R2 eligibility.
  Replay checks the stored V9.3 G0 and V9.1 memberships and all center
  arrays. Geometry, R2 probabilities and M1 embedding remain frozen.
- Partition eligible vertices into 3 mm voxels separated by predicted
  part and initial G0 membership. A node preserves original indices,
  including eligible vertices initially unassigned. Canonical node
  ordering uses the first measured index, independent of G0 ID values.
  The voxel width is below the historical 4 mm connectivity radius.
- Use up to 12 local candidates within 6 mm centroid distance and up
  to 16 additional longer candidates per origin. The TP/SAP/SP search
  ranges are 40/42/40 mm. V8 and V7.3 measured same-owner fragments
  separated by up to 26.0/40.6/38.9 mm motivated this range. The shared
  unordered graph can give a node more incoming candidates than its
  origin budget. Stratify long candidates by distance and axis direction
  and retain G0-disagreeing candidates.
- Local edges have robust measured surface separation at most 4 mm.
  Surface separation is the lower quartile of bidirectional nearest
  measured distances on up to 12 deterministic samples per node.
  Pair features include absolute per-axis and centroid distances,
  surface distance, observed normal compatibility and reliability,
  curvature, density, M1 distance, R2 confidence and G0 agreement.
  The S2 Other score is available for inspection. All actor arms share
  G0 eligibility.
- Offline supervision requires one known matching-part identity with
  at least 25% qualified representation in the node for full labels.
  Both endpoints need reliable membership for full positive or negative
  edges. Two reliable different lumbar owners provide extra negatives
  when the complete instance pair is unavailable. Mixed known identities,
  mixed ownership and verified sacral conflicts are ignored.
- The Oracle assigns 0.995 to verified positives, 0.005 to verified
  negatives and 0.5 to unknown edges. All graph nodes remain present.
  This intervention uses partial references and an approximate solver.

### 1.2 Setup

| Item | Resolved setting |
|---|---|
| Base revision | `2c0ee00dabccfd71f3ecbe8de02cec2dc3f47ee5` |
| Measured release | `stage1-model-b-v8-2-20261206/release` under the artifact root |
| New output | `stage1-model-b-v10-20261207/run` under the artifact root |
| GPU usage | Zero. Two CPU cores per job under anest-dept on hpg-default |
| Fitting | s0010, s0878, s0461, s1361, s0058, s1391, s0014, s0015 |
| Calibration | s1365 |
| Held historical validation | s0629 and s1371 |
| Held retrospective | s1336, s1082 and s1082_recovery, with two sessions from s1082 |
| Dependency versions | Python 3.10, NumPy 1.26.4, SciPy 1.15.2, Matplotlib 3.10.9 |

```bash
project=/blue/lampotan/share/vinhnguyen1/cssalt-sonogym
a="$project/artifacts"
runtime="${project}-runtime"
release="$a/stage1-model-b-v8-2-20261206/release"
v9="$a/stage1-model-b-v9-20261206/run"
v91="$a/stage1-model-b-v9-1-20261206/run"
v92="$a/stage1-model-b-v9-2-20261206/run"
v93="$a/stage1-model-b-v9-3-20261206/run"
out="$a/stage1-model-b-v10-20261207/run"
cpu=(sbatch --qos=anest-dept-b --cpus-per-task=2 hpg/jobs/multi_anatomy_stage1_cpu.sbatch "$runtime")
entry=(-m workflows.multi_anatomy.stage1_landmark_v10_run)
inputs=("$release" "$v9" "$v91" "$v92" "$v93" "$out")
"${cpu[@]}" "${entry[@]}" prepare "${inputs[@]}"
```

### 1.3 Results

The eight fitting clouds reproduce 92,690 measured vertices, 9,427
qualified instance vertices, 32,397 reliable lumbar-owner vertices,
153 observed reference identities and 145 evaluable reference identities.
All 159,902 measured vertices remain available across the 14 sessions.

| Fitting audit | TP | SAP | SP |
|---|---:|---:|---:|
| Nodes | 5,796 | 4,535 | 6,777 |
| Candidate edges, local / long | 17,871 / 78,566 | 14,753 / 61,665 | 16,343 / 86,315 |
| Qualified positive edges | 8,289 | 1,705 | 10,290 |
| Qualified complete negatives | 2,238 | 206 | 3,840 |
| Additional cross-owner negatives | 9,622 | 14,646 | 7,696 |
| Additional cross-owner negatives within 8 mm | 209 | 2,981 | 814 |
| Unknown edges | 76,288 | 59,861 | 80,832 |
| Mixed complete identity nodes / mixed lumbar owner nodes | 0 / 1 | 0 / 26 | 0 / 5 |
| Observed identities with no usable pure nodes | 1/61 | 2/54 | 0/38 |
| Observed identities with multiple positive-graph components | 0/61 | 7/54 | 0/38 |
| Identities with hard positives | 40 | 23 | 38 |
| Identities with measured disconnected positive edges | 22 | 21 | 36 |
| Hard negative complete identity pairs | 0 | 1 | 23 |
| Hard negative ownership-only pairs | 22 | 31 | 32 |
| Local complete-identity boundaries | 0 | 1 | 7 |
| Local cross-owner boundaries, including qualified complete edges | 8 | 29 | 17 |

**Verdict.** The graph can express meaningful corrections, especially for
SP. The Oracle increases fitting strict recovery from 133/145 to 138/145
and 75%-coverage recovery from 129/145 to 135/145. Calibration strict
remains 15/16 while 75%-coverage recovery increases from 14/16 to 15/16.
Geometric A1 reduces both recovery counts, to 131/145 and 109/145 on
fitting and 13/16 and 10/16 on calibration.

### 1.4 Reading it

- Zero nodes mix observed complete reference IDs. Thirty-two nodes
  contain conflicting lumbar owner evidence. Reference sparsity limits
  what this check can say about unlabelled points within nodes.
- The 3 mm graph was retained after the audit. The largest observed
  representation gap is SAP, where seven observed structures have
  multiple supervised positive components and two offer no usable pure
  node. Unqualified paths may still support an actor merge.
- Qualified ownership supplies 2,981 nearby SAP negatives, yet only
  four such complete-label edges span one independent SAP identity pair.
  Edge draws from that pair are correlated. Owner pairs are counted
  per class and anatomy. They do not imply a known exact TP, SAP or SP
  identity on both endpoints.
- Oracle SP strict increases from 32/38 to 37/38 on fitting, with all
  133 G0 strict matches preserved across parts. Its SP substantial merges
  fall from five to zero and fragmentation from five to one.
- A1 can reduce substantial merges by splitting too much. Fitting SP
  fragmentation increases from five to 19, with large losses in surface
  coverage.

### 1.5 Files

| File | Contents |
|---|---|
| `run/pretraining.json` | Exact reference totals, per-class and per-session graph audit, source hashes and development Oracle |
| `run/graph/` | Measured actor-compatible graph arrays and features |
| `run/privileged/edge_targets/` | Separate qualified targets, source tier, hard status and independent sampling groups |
| `run/privileged/oracle_actions/` | Evaluator-only partition actions |

## 2. Affinity and partitioning — do supervision and hard mining improve grouping?

`workflows.multi_anatomy.stage1_landmark_v10_run complete` fits A2–A4,
selects a development arm, freezes actor predictions and only then
scores held references.

**Criterion.** Retain 90% strict recovery per class. Select with
fitting and calibration only. Require preserved fitting TP strict and
75%-coverage counts. On calibration require no loss of either recovery
count in any class, at most three percentage points loss of largest-cluster
coverage in any class, and no increase in aggregate counts of
fragmentation, merges or pure duplicates. Require a SAP or SP recovery
gain, a reduction in these calibration error counts, or at least two
percentage points mean SAP/SP largest-cluster coverage gain. If no arm
passes, keep A0 and freeze the best diagnostic graph arm.

### 2.1 Method

| Arm | Affinity | Edge sources and draw policy |
|---|---|---|
| A0 | Frozen G0 | Unchanged replay |
| A1 | Handcrafted | Soft distance, local shape and weak G0 agreement |
| A2 | Logistic | Complete membership edges, D8-Standard |
| A3 | Logistic | Complete plus ownership negatives, D8-Standard |
| A4 | Logistic | Same sources and sample budget as A3, D8-Hard-Mined |
| Oracle | Reference-assisted | Qualified edges evaluated offline |

- A2–A4 each draw 4,096 edges per part and target with replacement
  from the eight fitting graphs, for 24,576 weighted-loss draws.
  The draw hierarchy balances anatomy, source tier and distinct identity
  or owner pair within a stratum. A4 reserves 65% of draws for hard
  examples where present. The remaining draws use the same ordinary
  distribution. L2 is 0.03, seed 100, standardization uses fitting only,
  and the two standardized G0 agreement features are multiplied by 0.33
  before optimization to penalize reliance on the initial partition.
  All arms use the same maximum L-BFGS-B iteration budget and
  convergence tolerances. A2, A3 and A4 converged after 16, 16 and 22
  iterations respectively. No data augmentation was used.
- Hard positives include measured 4 mm disconnected support, different
  assigned G0 clusters, an unassigned endpoint and large separation
  of at least 12 mm or 0.5 M1 units. Hard negatives cover near
  separation at most 8 mm and different supported structures assigned
  the same G0 cluster. Repeated draws do not add independent evidence.
- Two anatomy-disjoint fitting folds assess edge precision and recall.
  The score uses a balanced training prior without an additional
  probability calibrator. s1365 is used for partition selection.
- Start the approximate solver from G0 and singleton latent groups for
  originally unassigned nodes. Optimize signed edge costs across all
  latent nodes. For an edge with probability clipped to
  `[0.0001, 0.9999]`, joining costs `-log(p)` and separating costs
  `-log(1-p)`. Absent edges contribute zero. Split proposals use up to three strongest internal
  negative seeds and positive-capacity cuts for up to two passes.
  Agglomeration and two node reassignment passes evaluate the net signed
  objective. Require cost reduction above 0.5 per partition move and
  veto merges or moves opposed by edges at or below probability 0.10.
  Refined groups need six measured vertices, with two nodes for new
  instances wholly from unassigned vertices. Intact G0 groups may
  retain their original members. Unsupported latent groups remain
  unresolved in the measured exports.
- Score each proposed action on qualified endpoint pairs in its affected
  groups. Pair counts assess changes in exact same-instance or
  different-instance relationships. Discovery additionally uses measured
  qualified purity and coverage. These actions may overlap. Strict
  matched-instance transitions are counted once per reference.
- Count a repaired incorrect G0 cluster when a substantial merged or
  otherwise scoreable unmatched cluster overlaps a newly matched
  reference. Count damage when a previously matched reference loses
  its strict match. Use actor action logs and evaluator transitions
  separately.

### 2.2 Setup

```bash
"${cpu[@]}" "${entry[@]}" complete "${inputs[@]}"
# Resolve to development, held and plot in that order.
```

| Measure | Value |
|---|---|
| Frozen graph and solver | Same construction, features and decoder for A1–A4 and Oracle |
| Reference denominators | Fitting 145, calibration 16, historical validation 44, retrospective 43 |
| Selection seal | `run/selection.json`, written before held actor outputs and held reference access |
| Held evaluation | All five actor arms and the separate Oracle |

### 2.3 Results

Each recovery cell shows strict count, 75%-coverage count, and the
common eligible reference denominator.

| Cohort | Arm | TP | SAP | SP | Total |
|---|---|---:|---:|---:|---:|
| Fitting | A0 | 57, 57 / 60 | 44, 42 / 47 | 32, 30 / 38 | 133, 129 / 145 |
|  | A1 | 58, 55 / 60 | 44, 38 / 47 | 29, 16 / 38 | 131, 109 / 145 |
|  | A2 | 57, 57 / 60 | 44, 42 / 47 | 34, 31 / 38 | 135, 130 / 145 |
|  | A3 | 57, 57 / 60 | 44, 42 / 47 | 33, 28 / 38 | 134, 127 / 145 |
|  | A4 | 57, 57 / 60 | 44, 42 / 47 | 35, 32 / 38 | 136, 131 / 145 |
|  | Oracle | 57, 57 / 60 | 44, 41 / 47 | 37, 37 / 38 | 138, 135 / 145 |
| Calibration | A0 | 5, 5 / 6 | 5, 5 / 5 | 5, 4 / 5 | 15, 14 / 16 |
|  | A1 | 4, 3 / 6 | 5, 5 / 5 | 4, 2 / 5 | 13, 10 / 16 |
|  | A2 | 5, 5 / 6 | 5, 5 / 5 | 5, 4 / 5 | 15, 14 / 16 |
|  | A3 | 5, 5 / 6 | 5, 5 / 5 | 5, 3 / 5 | 15, 13 / 16 |
|  | A4 | 5, 5 / 6 | 5, 5 / 5 | 5, 4 / 5 | 15, 14 / 16 |
|  | Oracle | 5, 5 / 6 | 5, 5 / 5 | 5, 5 / 5 | 15, 15 / 16 |
| Historical validation | A0 | 15, 14 / 17 | 13, 11 / 17 | 7, 6 / 10 | 35, 31 / 44 |
|  | A1 | 15, 14 / 17 | 13, 12 / 17 | 5, 2 / 10 | 33, 28 / 44 |
|  | A2 | 15, 14 / 17 | 13, 11 / 17 | 6, 6 / 10 | 34, 31 / 44 |
|  | A3 | 15, 13 / 17 | 14, 11 / 17 | 6, 6 / 10 | 35, 30 / 44 |
|  | A4 | 15, 13 / 17 | 14, 12 / 17 | 8, 7 / 10 | 37, 32 / 44 |
|  | Oracle | 16, 15 / 17 | 14, 12 / 17 | 10, 8 / 10 | 40, 35 / 44 |
| Retrospective | A0 | 19, 19 / 21 | 12, 11 / 13 | 7, 6 / 9 | 38, 36 / 43 |
|  | A1 | 21, 18 / 21 | 11, 10 / 13 | 6, 2 / 9 | 38, 30 / 43 |
|  | A2 | 19, 19 / 21 | 12, 11 / 13 | 8, 5 / 9 | 39, 35 / 43 |
|  | A3 | 19, 19 / 21 | 12, 11 / 13 | 8, 5 / 9 | 39, 35 / 43 |
|  | A4 | 19, 19 / 21 | 12, 11 / 13 | 8, 6 / 9 | 39, 36 / 43 |
|  | Oracle | 19, 19 / 21 | 12, 11 / 13 | 9, 9 / 9 | 40, 39 / 43 |

| Cohort | Part | Largest-cluster coverage A0 → A2 | Mean qualified purity A0 → A2 | Merges A0 → A2 | Fragmented A0 → A2 | Pure duplicates A0 → A2 | Unsupported A0 → A2 |
|---|---|---:|---:|---:|---:|---:|---:|
| Fitting | TP | 99.2% → 99.2% | 94.7% → 94.9% | 0 → 0 | 0 → 0 | 0 → 0 | 63 → 80 |
|  | SAP | 93.5% → 93.6% | 97.1% → 97.3% | 0 → 0 | 0 → 0 | 0 → 0 | 38 → 50 |
|  | SP | 91.2% → 90.2% | 92.9% → 94.7% | 5 → 4 | 5 → 6 | 3 → 8 | 102 → 167 |
| Calibration | TP | 85.0% → 88.8% | 86.3% → 85.5% | 0 → 0 | 0 → 0 | 1 → 0 | 6 → 10 |
|  | SAP | 92.7% → 92.7% | 97.5% → 97.5% | 0 → 0 | 0 → 0 | 0 → 0 | 5 → 5 |
|  | SP | 80.7% → 82.2% | 73.5% → 78.8% | 1 → 1 | 1 → 1 | 1 → 0 | 7 → 15 |
| Historical validation | TP | 93.7% → 93.7% | 88.9% → 89.3% | 1 → 1 | 0 → 0 | 0 → 0 | 21 → 36 |
|  | SAP | 83.0% → 83.0% | 78.7% → 83.0% | 0 → 0 | 0 → 0 | 0 → 0 | 10 → 14 |
|  | SP | 79.5% → 75.5% | 81.0% → 86.7% | 3 → 3 | 3 → 3 | 0 → 3 | 32 → 55 |
| Retrospective | TP | 97.1% → 97.2% | 90.1% → 90.0% | 0 → 0 | 0 → 0 | 0 → 0 | 20 → 23 |
|  | SAP | 92.8% → 92.8% | 91.1% → 91.1% | 0 → 0 | 0 → 0 | 0 → 0 | 11 → 17 |
|  | SP | 85.2% → 86.0% | 79.2% → 84.2% | 3 → 2 | 2 → 3 | 0 → 3 | 31 → 58 |

Anatomy-disjoint fitting edge classification uses one common hard-edge
denominator across arms, including the extra ownership negatives.

| Arm | TP hard positive / negative correct | SAP hard positive / negative correct | SP hard positive / negative correct | Unique sampled edges | Hard draws / all draws |
|---|---:|---:|---:|---:|---:|
| A2 | 595/624 · 352/966 | 101/105 · 1,452/5,169 | 2,547/3,959 · 835/2,333 | 10,931 | 2,894/24,576 |
| A3 | 500/624 · 696/966 | 99/105 · 2,401/5,169 | 2,448/3,959 · 1,065/2,333 | 14,202 | 3,610/24,576 |
| A4 | 570/624 · 727/966 | 93/105 · 3,274/5,169 | 2,321/3,959 · 1,464/2,333 | 11,471 | 17,254/24,576 |

| Actor arm, held cohorts pooled | G0 incorrect clusters repaired | G0 matched identities preserved | G0 matched identities damaged | New strict recoveries | Merges improved / harmed | Splits improved / harmed | Reassignments improved / harmed |
|---|---:|---:|---:|---:|---:|---:|---:|
| A1 | 0 | 68 | 5 | 3 | 14 / 0 | 11 / 24 | 54 / 218 |
| A2 | 2 | 72 | 1 | 1 | 25 / 8 | 8 / 4 | 33 / 30 |
| A3 | 2 | 72 | 1 | 2 | 18 / 5 | 14 / 5 | 33 / 21 |
| A4 | 3 | 73 | 0 | 3 | 18 / 7 | 16 / 10 | 29 / 33 |

**Verdict.** A2 is the frozen development choice and beats geometric
A1 on strict and 75%-coverage recovery in all cohorts. It does not
improve strict recovery pooled across the two held cohorts, and
its higher-coverage count decreases by one. A3 and A4 fail the
calibration selection. No actor arm reaches 90% strict recovery in
every held anatomical class.

### 2.4 Reading it

- A2 preserves the s1365 strict and 75%-coverage results and removes
  two pure duplicates. It improves calibration largest-cluster coverage
  for TP from 85.0% to 88.8% and for SP from 80.7% to 82.2%.
  Unsupported SP predictions rise from seven to 15 despite the duplicate
  improvement.
- On the fully qualified fitting-fold SP edges, average precision is
  0.979 for A2, 0.975 for A3 and 0.979 for A4. For SAP the scores lie
  between 0.997 and 0.999. The common full-label scoring distribution
  contains very few hard SAP negatives.
- In anatomy-disjoint fitting tests, A3 improves hard negative
  classification in all classes. It drops fitting SP strict from
  34/38 to 33/38 relative to A2 and s1365 SP at 75% from 4/5 to 3/5.
  Added ownership strengthens some separation evidence while hurting
  consolidation. The downstream effect is mixed.
- A4 hard mining further improves difficult negative classification
  against A3. SP hard-positive recall falls from 2,448/3,959 to
  2,321/3,959. A4 improves fitting SP strict from 33/38 to 35/38
  and reduces fitting SP merges from four to two and fragmentation
  from seven to five. On historical validation A4 recovers a SAP and
  two SP structures beyond A3, with fewer high-coverage TP matches
  than G0 and higher unsupported cluster counts. s1365 still has
  two SP merges versus one for G0. These held observations do not
  change the selected configuration.
- For A2, seven scoreable incorrect G0 clusters are repaired across
  all cohorts and two previously matched identities are damaged.
  Fitting contributes five repaired clusters, three new strict
  matches and one loss. Held contributes two repaired clusters,
  one new strict match and one loss. Two baseline clusters may
  contribute to recovery of the same reference instance.
- s1082_recovery SP improves largest-cluster support for the L5 reference
  from 46/107 to 72/107, recovering a strict match. On s0629 the L3 SP
  reference loses its strict match as largest-cluster support falls
  from 57/113 to 55/113 amid a mixed prediction. Actor IDs remain anonymous.
- A2 historical-validation SAP largest-cluster coverage remains
  83.0% with no added SAP fragmentation. SP coverage falls from 79.5%
  to 75.5%. Correct consolidation of disconnected SP reference fragments
  decreases from 6/9 to 5/9 there despite scored coverage increasing
  from 7/9 to 8/9. Retrospective SP coverage improves from 85.2%
  to 85.9% with one additional fragmented structure and one fewer merge.
- A2 unassigned measured counts are 52,743 fitting, 4,729 calibration,
  14,277 historical validation and 16,784 retrospective, versus
  52,919, 4,774, 14,462 and 16,878 for A0. A2 emits five groups from
  entirely unassigned observations. None meets the qualified
  discovery diagnostic. This leaves open their identity on unqualified
  surfaces.
- The Oracle reaches 40/44 on historical validation and 40/43 on the
  retrospective cohort. Historical-validation SP rises from 7/10 to
  10/10 and neighboring SP separation from 2/8 to 7/8. The gap
  supports investigating discriminative features and qualified
  boundary supervision on this graph. It does not establish exact
  solver optimality, full annotation or a limit on future data.
- Supported SAP adjacency examples with exact identities for both
  endpoints remain particularly scarce. The seven disconnected
  supervised SAP cases indicate a candidate-path and annotation
  coverage limitation. The evidence supports seeking more independent
  nearby SAP identity boundaries and same-instance separated fragments
  if existing archives cannot supply them. Similar measured SP
  boundaries are useful for transfer across anatomies. This study
  cannot establish that new acquisitions are required. It reuses
  frozen semantics, so absent or misrouted target support remains
  outside the graph's corrective reach.
- G0 remains the reference pipeline. These results do not establish
  a representation reliable enough for vertebral counting.

### 2.5 Files

| File | Contents |
|---|---|
| `run/training_manifests.json` | D8-Standard and D8-Hard-Mined manifests and sampled counts |
| `run/training.json` and `run/checkpoints/` | Three model receipts, fitting anatomy-disjoint scores and frozen weights |
| `run/training_curves.png` | Objective traces and precision-recall |
| `run/selection.json` and `run/freeze.json` | Frozen choice and actor output checksums |
| `run/evaluation.json` | Full cohort metrics and qualified partition action analysis |

## 3. Measured review — can the results be reproduced and inspected?

`workflows.multi_anatomy.stage1_landmark_v10_review` emits the actor
and evaluator viewers, measured comparisons and exact-index maps.

**Criterion.** Verify all 159,902 original XYZ values and indices in
NPZ, CSV and PLY across the 14 authorized sessions. Test both HTML
files in native Chromium WebGL. Verify the package and checksums.

### 3.1 Method

- The viewer retains all measured points and compares G0 with A1–A4.
  Modes include semantic classes, voxel nodes, both edge types,
  candidate affinities, final instances, merges, splits, reassignment,
  discovery and unresolved points. Selecting a node displays its
  incident evidence. The evaluator separately adds references and
  errors. Actor exports use anonymous cluster IDs.
- WebGL displayed coordinates and pair features are quantized for
  compact inspection. The numerical exports preserve the original
  measured XYZ and indices.
- The package records the baseline replay, solver actions, checkpoint
  seals, graph supervision audits, locked evaluation and exact files
  from the native browser check. Full graph and privileged training
  arrays stay in their respective HiPerGator directories.

### 3.2 Setup

| Item | Resolved setting |
|---|---|
| Baseline audit and Oracle | 54492300 |
| Training, development freeze, held evaluation and plot | 54492462 |
| Regression | 54492311 |
| Final combined review | 54492463 |
| Browser runtime | `stage1-model-b-v7-20261205/browser_runtime` under the artifact root |

```bash
sbatch hpg/jobs/stage1_landmark_v10_review.sbatch "$runtime" "$release" "$out" \
  "$a/stage1-model-b-v7-20261205/browser_runtime"
"${cpu[@]}" -m unittest discover -s tests -p 'test_stage1_landmark_v*.py'
```

### 3.3 Results

| Check | Observed result |
|---|---|
| Machine-readable geometry | 159,902 / 159,902 exact XYZ and indices in NPZ, CSV and PLY |
| Native Chromium WebGL | Both HTML files loaded, 14 actor scene and cluster inspections, 168 graph layer checks, no WebGL error |
| Separate actor and evaluator inputs | Actor payload verified to omit reference arrays and Oracle |
| Regression suite | 175 tests passed |
| Measured case panels | s0014, s0629, s1336, s1365 and s1371 |
| Slurm runtime | Final audit 41 s, regression 18 s, training and held replay 61 s, browser and exports 99 s |

**Verdict.** Pass for inspectability and numerical preservation.
The reviewed V10 predictions preserve all original measured vertices.

### 3.4 Reading it

- Job 54492134 generated the development graphs and per-case scores,
  then stopped in the inherited summary's V8 arm assertions. The V10
  caller now uses the same scorer with its own exact G0 regression
  assertions. The audit was rerun with unchanged graph parameters,
  solver and masks.
- Five scheduled jobs used two CPU cores each. Peak concurrency was
  four CPU cores. Zero GPUs were used.
- The held cohorts have prior development exposure, and frozen upstream
  models have anatomy lineage dependencies. The report supports
  within-dataset comparisons.

### 3.5 Files

| File | Contents |
|---|---|
| `MODEL_B_V10_REVIEW.zip` and `MODEL_B_V10_REVIEW.zip.sha256` | Review archive and SHA-256 |
| `run/review/review_manifest.json` | Graph, source cloud and numerical export checksums |
| `run/review/viewer_test.json` | Native Chromium WebGL and viewer hash checks |
| `run/actions/` | Actor-visible optimization logs |
| `regression.txt`, `slurm_accounting.psv`, `REPRODUCE.md` | Runtime receipts and commands |
