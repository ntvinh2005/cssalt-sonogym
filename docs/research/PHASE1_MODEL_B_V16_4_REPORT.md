# Phase 1 Model B — V16.4 Preservation-Constrained Candidate Selection

V16.4 tests replacement decisions over the sealed A1, H2 and available
H3 numbering maps. All 44 original anatomies have development exposure.
The measured reconstruction, topology, relative predictions, Sacrum
evidence, candidate generation and cautious propagation stay frozen.

## Result

**Outcome C. Retain V16.4 P2 as the research configuration.** The fixed
conservative actor reaches 30,713/34,023 on D28 (90.27%). It adds 360
correct points across seven anatomies, preserves every A1-correct
point and creates no newly catastrophic case. The official R2/G0
replacement fails its independent preservation criterion. The
evaluator-only actor-candidate ceiling reaches 32,502/34,023 (95.53%)
with 99.14% A1 preservation. The actual actor remains below 95%.

## 1. Inventory and lineage — Which complete maps are eligible?

**Criterion.** Reproduce the archived A1, V16.2 R4 and V16.3 H4 outputs and
their point-index and ownership domains. Admit only sealed whole maps
from actor-only generators.

### 1.1 Method

Verify every V16.2 and V16.3 actor seal, measured NPZ digest and original
point-index order. Reproduce the archived nine S2 features and scores in
the A1 pool and replay both graph replacement results against their held
receipts. The actor inventory stores exact A1 first. Add the existing
raw and cautiously completed A1, H2 and available H3 records. Check each
graph candidate against one previously admitted relative partition, with
an allowed start for every included component under the same archived
anchor. Retain explicit statuses for certified, uncertified and forest
fallback provenance. Seal the maps and identities before joining
reference ownership.

Use separate raw assignment, completed assignment and point-level
identities. Deduplicate completed maps and retain source aliases.
For scoring S2, retain aliases that differ by raw assignments, completed
assignments or measured anchor. The S2 rank of a completed map is the
first occurrence of that map in this order. An exact A1 map can remain
available as a no-change option even if no raw candidate emits it.

### 1.2 Setup

| Item | Source |
|---|---|
| Base code | `2a9f3f244154c53ca8170c1f56640475cc8f7c29` |
| V16.3 read-only archive | `artifacts/stage1-model-b-v16-3-20261211/` |
| V16.2 read-only archive | `artifacts/stage1-model-b-v16-2-20261211/` |
| Protocol | `experiments/multi_anatomy/stage1_model_b_v16_4/protocol.json` |
| Reproduction entry | `hpg/jobs/stage1_model_b_v16_4.sbatch` |

```bash
rt=/blue/lampotan/share/vinhnguyen1/cssalt-sonogym-runtime
root=/blue/lampotan/share/vinhnguyen1/cssalt-sonogym/artifacts
out="$root/stage1-model-b-v16-4-20261211"
sbatch --output="$out/study-%j.log" hpg/jobs/stage1_model_b_v16_4.sbatch "$rt" "$root" "$out" all
```

### 1.3 Results

| Cohort | Exact replay | Distinct completed maps, including A1 | H3 available |
|---|---:|---:|---:|
| D28 | 28/28 | 810 | 14/28 |
| Calibration | 4/4 | 70 | 0/4 |
| Retrospective | 12/12 | 265 | 0/12 |
| All | 44/44 | 1,145 | 14/44 |

**Verdict.** Archived outputs, preservation, original indices,
memberships and qualification masks reproduced. Every admitted
completed map is traceable to the original measured actor receipts.

### 1.4 Reading it

- Candidate identity and eligibility are fixed before evaluator utilities.
- The V15.5 reference-conditioned union remains an external diagnostic
  ceiling. It does not contribute predictions, features or selection.
- H3 availability is inherited from V16.3. No missing held H3 case was
  generated in this campaign.
- Existing V16.2 maps are used for reproduction. They do not enter the
  primary V16.4 actor inventory.

### 1.5 Files

`inventory/`, `candidate_inventory.csv`, `candidate_provenance.json`,
`split_isolation.json`, `development_inventory.json`, `historical_inventory.json`.

## 2. Exact preservation frontier — What could selection recover?

**Criterion.** On D28, at least 171 net points, 30,524/34,023 correct,
improvement on at least two anatomies, at most 303 damaged labels and no
new catastrophic anatomy. Separately test 32,322/34,023.

### 2.0 Quantities

| Symbol | Definition |
|---|---|
| \(G_a(c)\) | Qualified points corrected relative to the A1 output |
| \(D_a(c)\) | Qualified A1-correct points no longer correct, including points made unresolved |
| \(M_a(c)\) | All measured vertices whose assignment changes, available without evaluator masks |
| \(C_a\) | Number of correct A1 labels on the archived qualified domain |

### 2.1 Method

Choose one completed candidate for every anatomy. Maximize
\(\sum_a[G_a(c)-D_a(c)]\) under the sum of damage and an exact 20% cutoff
for newly catastrophic cases. A1 is always feasible. A negative-net
replacement is dominated by A1 under an upper damage limit. Dynamic
programming tracks exact damage and the number of improved anatomies
capped at two. Remove dominated states within this coordinate. At ties,
prefer lower damage and then more improved anatomies. The separate
minimum-improved constraint is evaluated directly, including if its
solution differs from the unrestricted optimum at the same budget.

For each cohort and each candidate-source expansion, use integer budgets
\(\lfloor b\sum_a C_a/10000\rfloor\), where \(b\) is in basis points.
Archive the complete attainable frontier, selected identities, gain
and damage. Top-three and top-five checks include the exact A1 option
and use unique completed maps ranked by their best frozen S2 alias.

### 2.2 Setup

Actor identities use the original 28 D28, four calibration and 12
retrospective anatomies. The signed relation weights, H2/H3 optimizers
and qualification domains are fixed. The oracle emits ID and correctness
records only to its evaluator directory. The aggregate D28 gate is the
only oracle result that determines whether the prespecified actor
comparisons are run. Historical inventories and actor decisions follow
the D28 lock. See §1.2 for the CPU invocation.

### 2.3 Results

| D28 damage limit | Integer budget | A1 only | A1 + H2 | A1 + H2 + available H3 | Full inventory gain / damage | Preserved | Improved / worsened |
|---|---:|---:|---:|---:|---:|---:|---:|
| Zero | 0 | 31,807 | 31,955 | 31,963 | 1,610 / 0 | 100.00% | 17 / 0 |
| 0.25% | 75 | 31,905 | 31,975 | 31,983 | 1,693 / 63 | 99.79% | 19 / 0 |
| 0.5% | 151 | 31,937 | 32,007 | 32,015 | 1,810 / 148 | 99.51% | 20 / 0 |
| 1% | 303 | 31,937 | 32,007 | 32,502 | 2,410 / 261 | 99.14% | 19 / 0 |
| 2% | 607 | 31,937 | 32,007 | 32,512 | 2,482 / 323 | 98.94% | 20 / 0 |
| 5% | 1,517 | 31,937 | 32,007 | 32,512 | 2,482 / 323 | 98.94% | 20 / 0 |
| Unconstrained damage | — | 31,937 | 32,007 | 32,512 | 2,482 / 323 | 98.94% | 20 / 0 |

Totals use the same 34,023-point denominator. Each bound excludes newly
catastrophic cases. Without a damage limit, choosing the most correct
map independently also reaches 32,512 because exact A1 is available.
The 1% oracle improves 19 anatomies with zero worsened cases.

| Cohort and complete measured pool | Zero damage | 1% damage | Unconstrained |
|---|---:|---:|---:|
| D28 /34,023 | 31,963 | 32,502 | 32,512 |
| Calibration /6,268 | 5,937 | 5,937 | 5,937 |
| Retrospective /14,083 | 11,763 | 12,268 | 12,268 |

**Verdict.** The advancement gate passes. Under 99% preservation the
actor-only inventory exceeds the 95% target by 180 points. The
unconstrained ceiling is 95.56%. The zero-damage ceiling is 93.95%.

### 2.4 Reading it

- H2 adds 148 correct points at zero damage and 70 at the 1% budget. H3 adds a further eight and 495 points respectively. The additional unconstrained contributions are 70 and 505.
- The best of the first three S2-ranked maps with A1 fallback reaches 30,818. The first five reach 30,909. The entire pool reaches 32,512. Strong options lie outside S2's usual decision range.
- The previously sealed H4 completed ceiling is 32,004. The V15.5 reference-conditioned diagnostic union reaches 32,438. Neither provides maps to the actor in this comparison.
- The Perfect Cluster Oracle is 33,509. The remaining errors decompose into 514 outside that oracle's capacity, 997 from actor candidate availability within that ceiling, and 1,799 from the gap between P2 and the best actor candidate inventory. The preservation constraint accounts for only 10 of the 1,799 points at the 1% limit. The other 1,789 are selection headroom under that constraint.

### 2.5 Files

`oracle_frontier.csv`, `oracle_full_frontier.csv`, `oracle_gate.json`,
`oracle/` and `candidate_gain_damage.csv`.

## 3. Risk-aware acceptance — Can existing measured evidence identify safe gains?

**Criterion.** Positive D28 actual gain of at least 171 on two or more
anatomies, ≥99% retention and ≤303 damage, no new catastrophic
anatomies, with the four original engineering thresholds.

### 3.1 Method

P0 emits exact A1. P1a uses frozen S2 on the common inventory with
inventory-dependent features recomputed and emits its top completed
map. P1b applies the original score margin and replacement procedure.
If legacy consensus would create a map outside the sealed set of
completed maps, P1b records the incompatibility and falls back to A1.

P2 evaluates two measured-evidence paths. A fill-only change can pass
with positive S2 advantage when every assigned A1 label is preserved.
A reassignment can pass with score advantage over the existing margin,
a same-support caudal comparison with an improved measured anchor
residual by the existing translation margin and agreement from all
valid measured anchors. Require nondecreasing observed E2
compatibility on common support and provenance from at least two
source families. This permits a broad reassignment with sufficient
measured evidence. Maximize S2 advantage in archived margin-scale
units minus the fraction of A1-assigned measured points changed among
eligible candidates. S2 and then the stable ID break ties. If none
passes, return exact A1. The reassigned-point count is an upper bound
on qualified A1 damage. The composite acceptance score is a heuristic.

P2 is the single preregistered fixed baseline using existing margins.
The archives do not support valid refitting or threshold selection
with complete nested upstream isolation. The archived signed heads
for the other outer folds were trained with all seven currently held
anatomies. V16.3 fitting receipts use their own outer-trained relation
head and provide measured grouping proxies. The original inner
geometry and S2 pools exist. Complete nested J-Long inputs, A1 emitted
and completed maps, signed predictions and admitted H2/H3 inventories
under those splits are unavailable. P3 is ineligible. There are no
fitted gain or damage models, uncertainty estimates or calibration
plots. Rebuilding frozen neural representations is outside this study.

### 3.2 Setup

The P2 rule and P3 eligibility conditions are sealed before D28 scoring.
All comparisons use the same measured inventory. The historical cohorts
run only after locking the D28 method. Use 2,000 paired anatomy
bootstrap replicates and seed 61. Score against A1 and the official
R2/G0 map independently.

### 3.3 Results

| Method | D28 /34,023 | Calibration /6,268 | Retrospective /14,083 | D28 gain / damage | D28 retained |
|---|---:|---:|---:|---:|---:|
| P0 · A1 | 30,353 | 5,928 | 11,609 | 0 / 0 | 30,353 |
| P1a · S2 top candidate | 30,173 | 5,934 | 11,439 | 545 / 725 | 29,628 |
| P1b · Archived replacement | 30,173 | 5,934 | 11,439 | 545 / 725 | 29,628 |
| P2 · Fixed conservative acceptance | 30,713 | 5,934 | 11,625 | 360 / 0 | 30,353 |
| P3 · Learned gain and damage | Ineligible | — | — | — | — |

| D28 P2 engineering measure | Result | Required |
|---|---:|---:|
| Correct of all qualified | 30,713/34,023 (90.27%) | ≥80% |
| Correct among assigned | 30,713/33,049 (92.93%) | ≥90% |
| Eligible L5 starts | 25/28 (89.29%) | ≥80% |
| Systematic shifts | 1/28 (3.57%) | ≤10% |

P2 coverage is 33,049/34,023 (97.14%). Anatomy-macro accuracy rises
from 88.64% to 89.58%. The median rises from 97.20% to 98.04% and
the worst case remains 0%. Correct part and level moves from 30,106
to 30,455. Strict recovery rises from 468 to 472 and high-coverage
recovery from 455 to 459. Paired point-micro gain is +1.06 percentage
points with an anatomy-bootstrap 95% interval of [+0.13, +2.27].
The corresponding macro interval is [+0.14, +2.09] points. Calibration
gains six and retrospective gains 16, with zero A1 damage in both.
Historical micro intervals include zero.

P2 accepts 11 D28 replacements, including seven beneficial and four
neutral on the qualified domain. The 17 other cases retain exact A1.
Across 782 distinct D28 alternatives, P2 chooses none of the 433
harmful options and leaves 214 beneficial options unchosen. These
counts pool competing candidates within anatomies and are descriptive.
Low damage for this diagnostic means no more than the floor of 1%
of the case's A1-correct points. P1a and P1b each accept four harmful
maps and make s1123 newly catastrophic. P1b falls back on two
consensus outputs outside the sealed candidate set. Those two
decisions do not change the D28 correct-point count.

**Verdict.** P2 passes every A1 research promotion gate. Official
replacement fails separately with 646/28,358 previously R2/G0-correct
points damaged (2.28%). The A1 reference already damages 904 on this
comparison. P2 still leaves 1,799 points of regret to the completed
actor inventory. Measured P2 benefits come from fills. The
anchor-supported reassignment path accepts no held case.

### 3.4 Reading it

| Case | A1 | Best in complete inventory, S2 rank | P1a / P1b | P2 | Attribution |
|---|---:|---:|---:|---:|---|
| s1391 /885 | 0 | 884, 13 | 0 / 0 | 0 | The A1 alternative gains 884 with zero damage. It changes 3,556 measured assignments, scores 3.939 versus 4.335 and lacks a same-support anchor comparison. P2 lacks adequate evidence for the correction. |
| s1123 /1,125 | 368 | 934, 17 | 199 / 199 | 368 | H3 is available and gains 741 while damaging 175. Its changed caudal support denies the comparable-anchor test. The 1% oracle can use it. P2 avoids the S2 catastrophe. |
| s0344 /1,462 | 1,437 | 1,437, 10 | 1,329 / 1,329 | 1,437 | No replacement improves A1. Both S2 policies accept 108 damaged labels and P2 preserves A1. |
| s0519 /1,236 | 1,088 | 1,235, 16 | 1,235 / 1,235 | 1,235 | The chosen alternative matches the best point count and adds 147 with zero damage. Candidate rank refers to the first maximizer in inventory order. |
| s0703 /1,575 | 1,468 | 1,557, 9 | 1,358 / 1,358 | 1,557 | P2 selects H2's fill and adds 89. S2 selects H3 and removes 110 correct labels. |
| s1405 /1,436 | 763 | 773, 2 | 763 / 763 | 763 | H2 has no admitted start. An archived A1 alternative adds 11 and damages one but ranks below the top. |
| s1372 /1,168 | 104 | 548, 7 | 104 / 104 | 104 | An archived alternative gains 453 and damages nine. S2 still prefers the archive's emitted map and P2 has insufficient reassignment evidence. |
| s1233 /1,443 | 770 | 836, 11 | 763 / 763 | 770 | Both S2 policies select a harmful map. P2 rejects that change while leaving the better low-ranked option unused. |
| s1379 /1,916 | 1,858 | 1,858, 1 | 1,858 / 1,858 | 1,858 | No eligible alternative improves A1 and all measured policies preserve it. |
| s0727 /765 | 548 | 551, 2 | 548 / 548 | 548 | The retained pool offers three more points. Limited measured representation and candidate availability dominate. |
| s1395 /916 | 673 | 748, 5 | 684 / 684 | 684 | The available H2 map adds 11 without damage. A lower-ranked A1 alternative leaves another 64 points recoverable. |

The separately archived C1/U3 comparison remains 884/885 on s1391.
It supplies independent landmark evidence in that experiment.
V16.4 uses neither that evidence nor the oracle-selected identities.

### 3.5 Files

`acceptance.csv`, `per_anatomy.csv`, `per_cohort.csv`,
`cohort_metrics.json`, `selector_calibration.json`, `evaluated_maps/`.

## 4. Review and decision — What should be pursued next?

**Criterion.** Validate the exact archival replay, preserve evaluator
separation, verify 44 aligned viewer payloads and publish reproducible
results. Keep the existing configuration when prospective engineering
gates are unmet.

### 4.1 Method

Extend the existing V16.3 viewer with candidate and map controls.
Separate point-level evaluator overlays from actor payloads.
Verify CPU regression tests, a browser smoke test and all SHA-256
inventory entries and compare the ZIP against its sidecar.

### 4.2 Setup

```bash
bash hpg/jobs/multi_anatomy_stage1_cpu.sbatch "$rt" \
  -m unittest discover -s tests -p 'test_stage1_landmark_v1*.py'
sbatch --job-name=sg-v164-review --cpus-per-task=1 --output="$out/review-%j.log" \
  hpg/jobs/multi_anatomy_stage1_cpu.sbatch "$rt" \
  experiments/multi_anatomy/stage1_model_b_v16_4/review.py "$root" "$out" export
/apps/nodejs/22.12.0/bin/node experiments/multi_anatomy/stage1_model_b_v16_1/verify_viewer.js \
  /apps/chrome/bin/chrome "$out/review/viewer/index.html" "$out/review/figures/viewer.png"
bash hpg/jobs/multi_anatomy_stage1_cpu.sbatch "$rt" \
  experiments/multi_anatomy/stage1_model_b_v16_4/review.py "$root" "$out" package
```

### 4.3 Results

| Check | Result |
|---|---|
| HiPerGator study | Job 55262848 completed with exit 0, 1m23s, four CPUs |
| HiPerGator review export | Job 55263925 completed with exit 0, 16s, one CPU |
| CPU regressions | 215 passed |
| Chromium smoke test | 44-case catalog, measured alignment, candidate and graph controls, and evaluator-only oracle loading passed |

**Verdict.** Both jobs completed. The main job waited at the burst QoS
CPU cap. Its pending allocation was updated to the `anest-dept` QoS
and `hpg-dev` partition within the same account, with the CPU count
unchanged and a 10-minute time limit.

The CPU environment comes from
`/blue/lampotan/share/vinhnguyen1/cssalt-sonogym-runtime/envs/sonogym`.
To reproduce the executed job placement, use
`sbatch --account=anest-dept --qos=anest-dept --partition=hpg-dev --time=00:10:00`
with the study command in §1.2 and the original output argument.
The review job overrides the CPU count to one under the same
account, QoS and partition.

### 4.4 Reading it

- Retain P2 as the Phase 1 research configuration and A1 as its exact fallback. R2/G0 remains the official method. R2/H0 remains the scientific reference. C1/U3 remains experimental.
- Prioritize an independently scoped confirmation of the P2 fill policy over another conventional ranker on these same 44 cases. The measured experiment shows safe filling and the oracle identifies substantial remaining headroom. The unresolved broad shifts need distinctly informative anatomical evidence, such as a discriminating measured landmark, before further decision tuning.
- All 44 anatomies have development exposure. The paired intervals measure repeatability across those anatomies and do not establish prospective generalization. No confirmation data were accessed. Clinical validation remains `NOT_ESTABLISHED`. Phase 1 remains open. Phase 2 remains outside scope. V16.5 was not initiated.

### 4.5 Files

`MODEL_B_V16_4_REVIEW.zip`, SHA-256 sidecar, `START_HERE.md`,
`tests.log`, `viewer-verification.log`, `review/figures/`.
