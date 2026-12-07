# Model B V11.2 — Semantic-Aware Conservative Graph Refinement

V11.2 tests graph refinement using the frozen V11.1 anatomical
representations and initial G0 partitions. Both retrospective cohorts
were evaluated before this experiment. Phase 1 remains open and
clinical validation is `NOT_ESTABLISHED`.

## Result

**Verdict.** Keep A0 as the reference and retain B0 and J0 as
unrefined research comparators. No graph arm passed the frozen
calibration criteria. On the V11.1 retrospective cohort, J1 and J2
each improved from J0's 213/239 to 216/239 strict and from 197/239
to 199/239 at 75% coverage. This gain came from same-class grouping.
Allowing class changes added no recovery. J2 increased SAP
cross-semantic merges from five to six and SP pure duplicates from
two to four. Its SAP (64/72) and SP (49/55) strict rates remained
below 90%. The study does not advance a refinement pipeline.

## 1. Graph and supervision — where can the graph correct errors?

`stage1_landmark_v112_graph` reuses V10 measured geometry, superpoint
construction and sparse local and long-range edges. It adds candidate
edges between initially different predicted classes.

**Criterion.** Reproduce the frozen baselines and verify the D16
fitting inventory, with no change to measured alignment or graph
eligibility. Compare partial-reference Oracle interventions under the
same evaluator.

### 1.1 Method

- Verify the four archived checkpoints, measured source receipts,
  predictions and frozen G0 configuration. Reuse exact memberships
  and re-evaluate with the unchanged V8 evaluator. R2, M1 and the
  V11.1 B2-D16 and J1-D16 checkpoints receive no updates.
- Make 3 mm superpoints keyed by original predicted class and G0
  membership. V10 same-class searches retain their 6 mm local
  search, 12 nearest local candidates, and up to 16 longer
  candidates within part-specific radii of 40, 42 and 40 mm.
  Add up to eight neighbors per alternate predicted class within
  16 mm. Identify measured surface-local edges within 4 mm.
- Derive shared affinity features from relative position, measured
  surface distance, normal reliability and compatibility, local
  shape and density, embedding distance, class probability
  compatibility, original membership agreement, and residuals to
  original cluster centroids in physical and embedding space.
  Both refinement modes for a representation share this graph.
- Use a node identity only with at least 25% qualified measured
  support and no competing qualified identity, owner, or semantic
  evidence. Positive edges identify the same qualified anatomical
  instance across or within predicted classes. Additional negatives
  use different reliable lumbar owners or qualified target versus
  Other. Missing supervision is masked. Candidate graphs and the
  actor input never contain qualified reference labels.
- Report nontrivial examples by independent identity or unordered
  pair within each anatomy. Disconnected support uses measured
  4 mm components. Nearby negatives use 8 mm surface distance.
- Oracle I supplies same-instance and different-instance evidence
  with classes fixed. Oracle S changes qualified originally eligible
  semantics offline and reruns G0 on the frozen embedding. It can
  suppress qualified Sacrum and Other points from target routing
  and cannot promote originally ineligible vertices. Oracle SI
  supplies graph affinities and qualified target semantics to joint
  refinement. Oracle affinity is 0.99 for known same, 0.01 for
  known different, and 0.50 for unknown. These capacity diagnostics
  use incomplete reference evidence.

### 1.2 Setup

| Item | Setting |
|---|---|
| Base commit | `a76263a58c45edcff30e5b894d15745a8fbe9c7f` |
| Implementation | `85752fc` |
| V10.1 dataset | `/blue/lampotan/share/vinhnguyen1/cssalt-sonogym/artifacts/stage1-model-b-v10-1-20261207` |
| V11.1 actor inputs | `/blue/lampotan/share/vinhnguyen1/cssalt-sonogym/artifacts/stage1-model-b-v11-1-20261207` |
| Output | `/blue/lampotan/share/vinhnguyen1/cssalt-sonogym/artifacts/stage1-model-b-v11-2-20261207` |
| Fitting inventory | 16 anatomies, 199,498 measured points, 18,328 qualified identity points, 68,141 archived lumbar owner points |
| Calibration | 4 anatomies |
| Retrospective | 12 previously evaluated V10.1 anatomies and 12 previously evaluated V11.1 anatomies |
| Source receipt | `source_audit.json` |
| Successful development array | `54531065`, one task per frozen representation |

```bash
project=/blue/lampotan/share/vinhnguyen1/cssalt-sonogym
runtime="${project}-runtime"
data="$project/artifacts/stage1-model-b-v10-1-20261207"
previous="$project/artifacts/stage1-model-b-v11-1-20261207"
out="$project/artifacts/stage1-model-b-v11-2-20261207"
job=hpg/jobs/stage1_landmark_v112.sbatch
sbatch --array=0-1%2 --output="$out/develop-%A_%a.log" "$job" "$runtime" "$data" "$previous" "$out" develop
```

### 1.3 Results

**Verdict.** Source replay and fitting inventory passed. Oracle S
increased calibration SAP recovery at 75% coverage from 24/27 to
26/27 for both starting representations. Oracle I left B0 at 24/27
and reduced J0 to 23/27. The joint Oracle kept strict SAP at 26/27
for both representations. Correcting semantic routing therefore
has measurable room to help SAP coverage, while the conservative
graph alone did not realize that improvement in the diagnostic.

| Initial arm | Cohort | Nodes | Edges | Local edges | Cross-predicted edges | Conflicting nodes | Qualified identity points | Reliable owner points used | Qualified points outside target eligibility | Scorable references with under 50% eligible |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| B0 | fitting | 42963 | 1053115 | 169579 | 357750 | 301 | 18328 | 68141 | 10 | 0 |
| B0 | calibration | 10565 | 261705 | 43311 | 89302 | 105 | 6268 | 23210 | 106 | 1 |
| J0 | fitting | 41241 | 1003634 | 155349 | 338993 | 337 | 18328 | 68141 | 138 | 0 |
| J0 | calibration | 10195 | 250188 | 40492 | 84104 | 103 | 6268 | 23210 | 139 | 1 |

| Initial arm | Cohort | Relationship | Edges | Identity groups across anatomies | Anatomies with examples |
| --- | --- | --- | --- | --- | --- |
| B0 | fitting | SAP Other contamination | 2586 | 100 | 15 |
| B0 | fitting | SAP SP contamination | 0 | 0 | 0 |
| B0 | fitting | disconnected SAP | 257 | 46 | 15 |
| B0 | fitting | disconnected SP | 3073 | 66 | 16 |
| B0 | fitting | nearby distinct SAP | 48 | 3 | 3 |
| B0 | fitting | nearby distinct SP | 923 | 43 | 14 |
| B0 | fitting | same instance cross prediction | 5 | 1 | 1 |
| B0 | calibration | SAP Other contamination | 833 | 37 | 4 |
| B0 | calibration | SAP SP contamination | 5 | 5 | 3 |
| B0 | calibration | disconnected SAP | 62 | 12 | 4 |
| B0 | calibration | disconnected SP | 678 | 17 | 4 |
| B0 | calibration | nearby distinct SAP | 0 | 0 | 0 |
| B0 | calibration | nearby distinct SP | 386 | 11 | 3 |
| B0 | calibration | same instance cross prediction | 878 | 24 | 4 |
| J0 | fitting | SAP Other contamination | 2552 | 114 | 15 |
| J0 | fitting | SAP SP contamination | 11 | 5 | 4 |
| J0 | fitting | disconnected SAP | 257 | 47 | 15 |
| J0 | fitting | disconnected SP | 2768 | 66 | 16 |
| J0 | fitting | nearby distinct SAP | 49 | 3 | 3 |
| J0 | fitting | nearby distinct SP | 992 | 42 | 14 |
| J0 | fitting | same instance cross prediction | 970 | 28 | 10 |
| J0 | calibration | SAP Other contamination | 829 | 37 | 4 |
| J0 | calibration | SAP SP contamination | 8 | 2 | 2 |
| J0 | calibration | disconnected SAP | 50 | 10 | 4 |
| J0 | calibration | disconnected SP | 626 | 17 | 4 |
| J0 | calibration | nearby distinct SAP | 4 | 1 | 1 |
| J0 | calibration | nearby distinct SP | 387 | 11 | 3 |
| J0 | calibration | same instance cross prediction | 1142 | 14 | 4 |

| Initial arm | Cohort | Arms | Strict | At 75% | TP strict | SAP strict | SP strict |
| --- | --- | --- | --- | --- | --- | --- | --- |
| B0 | training | B0 | 277/285 (97.2%) | 269/285 (94.4%) | 112/116 (96.6%) | 96/96 (100.0%) | 69/73 (94.5%) |
| B0 | training | Oracle I | 280/285 (98.2%) | 276/285 (96.8%) | 113/116 (97.4%) | 96/96 (100.0%) | 71/73 (97.3%) |
| B0 | training | Oracle S | 284/285 (99.6%) | 277/285 (97.2%) | 116/116 (100.0%) | 96/96 (100.0%) | 72/73 (98.6%) |
| B0 | training | Oracle SI | 280/285 (98.2%) | 276/285 (96.8%) | 113/116 (97.4%) | 96/96 (100.0%) | 71/73 (97.3%) |
| B0 | calibration | B0 | 80/84 (95.2%) | 73/84 (86.9%) | 36/37 (97.3%) | 26/27 (96.3%) | 18/20 (90.0%) |
| B0 | calibration | Oracle I | 82/84 (97.6%) | 74/84 (88.1%) | 36/37 (97.3%) | 26/27 (96.3%) | 20/20 (100.0%) |
| B0 | calibration | Oracle S | 80/84 (95.2%) | 78/84 (92.9%) | 37/37 (100.0%) | 26/27 (96.3%) | 17/20 (85.0%) |
| B0 | calibration | Oracle SI | 83/84 (98.8%) | 77/84 (91.7%) | 37/37 (100.0%) | 26/27 (96.3%) | 20/20 (100.0%) |
| J0 | training | J0 | 280/285 (98.2%) | 279/285 (97.9%) | 111/116 (95.7%) | 96/96 (100.0%) | 73/73 (100.0%) |
| J0 | training | Oracle I | 280/285 (98.2%) | 278/285 (97.5%) | 111/116 (95.7%) | 96/96 (100.0%) | 73/73 (100.0%) |
| J0 | training | Oracle S | 285/285 (100.0%) | 284/285 (99.6%) | 116/116 (100.0%) | 96/96 (100.0%) | 73/73 (100.0%) |
| J0 | training | Oracle SI | 280/285 (98.2%) | 278/285 (97.5%) | 111/116 (95.7%) | 96/96 (100.0%) | 73/73 (100.0%) |
| J0 | calibration | J0 | 83/84 (98.8%) | 77/84 (91.7%) | 37/37 (100.0%) | 26/27 (96.3%) | 20/20 (100.0%) |
| J0 | calibration | Oracle I | 83/84 (98.8%) | 76/84 (90.5%) | 37/37 (100.0%) | 26/27 (96.3%) | 20/20 (100.0%) |
| J0 | calibration | Oracle S | 83/84 (98.8%) | 81/84 (96.4%) | 37/37 (100.0%) | 26/27 (96.3%) | 20/20 (100.0%) |
| J0 | calibration | Oracle SI | 83/84 (98.8%) | 77/84 (91.7%) | 37/37 (100.0%) | 26/27 (96.3%) | 20/20 (100.0%) |

| Initial arm | OOF qualified edges | Raw Brier | Calibrated Brier | Calibration slope | Intercept |
| --- | --- | --- | --- | --- | --- |
| B0 | 181157 | 0.0566 | 0.0495 | 1.7304 | -0.6599 |
| J0 | 176230 | 0.0512 | 0.0427 | 1.7643 | -0.6962 |

### 1.4 Reading it

- J0 fitting provided eleven SAP–SP contamination edges across
  five qualified identity pairs and four anatomies. B0 had zero
  fitting examples of that kind. Each representation had nearby
  distinct SAP examples from only three qualified identity pairs.
- Target/Other contamination is better supported by fitting labels.
  The actor's fixed foreground and moves among TP, SAP and SP
  allow Other evidence to oppose a merge. They supply no destination
  class for removing a qualified Other observation.
- G0 eligibility removed 106 qualified calibration identity
  points for B0 and 139 for J0. One eligible reference per arm
  could not attain the 50% coverage threshold from its remaining
  target-eligible points.
- Oracle S removed J0's calibration SAP merge, while Oracle SI
  retained it. Under B0, Oracle S increased SP merges from two
  to four despite improving overall 75% recovery.
- The calibrated Brier scores use held fitting folds of the
  affinity task. The qualification and early representation fitting
  are shared limitations.

### 1.5 Files

| File | Contents |
|---|---|
| `source_audit.json` | Verified source checkpoint hashes, source prediction seals and roles |
| `B0/supervision.json`, `J0/supervision.json` | Fitting and calibration support, edge and eligibility audits |
| `B0/*-oracle.json`, `J0/*-oracle.json` | Cohort summaries and per-anatomy Oracle comparisons |

## 2. Affinity and refinement — do semantic edits add useful capacity?

`stage1_landmark_v112_run` trains each logistic affinity and runs the
same approximate partition procedure with or without class moves.

**Criterion.** Preserve strict, TP and 75% recovery versus the arm's
own baseline and A0. Improve at least one SAP or SP measure without
adding SAP or SP merges, fragments or pure duplicates. Preserve J0
SP grouping. Apply the V11.1 unsupported-count allowance of five
clusters or 20% per part, whichever is greater. Evaluate the 90%
per-part strict target separately.

### 2.1 Method

| Arm | Representation and initialization | Graph policy |
|---|---|---|
| A0 | Archived R2 and M1 with G0 | Frozen |
| B0 | B2-D16 with G0 | Frozen |
| J0 | J1-D16 with G0 | Frozen |
| B1 | B0 | Same-class |
| J1 | J0 | Same-class |
| B2 | B0 | Semantic-aware |
| J2 | J0 | Semantic-aware |

- Draw up to 4,096 examples per target and relationship stratum with
  seed 112061. Where available, allocate 65% of draws to hard
  relationships. Sample across anatomies, qualified evidence sources
  and local identity groups. Normalize features with the V10 0.33
  downweighting of initial agreement, and apply L2 penalty 0.03.
- Fit one prespecified logistic head per representation. Calibrate
  its slope and intercept using two anatomy-disjoint fitting folds
  and qualified edges. Upstream representations had already seen
  D16. This calibrates affinity scores and does not estimate the
  generalization of the upstream representation.
- Score the partition with negative log frozen class evidence,
  degree-weighted signed edge affinity, and penalties for changes
  to initial class or incident grouping. Use degree weight at most
  one and otherwise 12 divided by the geometric mean degree.
  Semantic and edge edit penalties are both 0.20. Unresolved points
  start as singleton graph nodes, and formerly assigned measurements
  cannot be discarded by refinement.
- Use V10 signed cuts for split proposals. Merge requires total
  positive evidence and vetoes any cross-edge at or below 0.10.
  Refinement uses two passes and at most 48 accepted operations per
  scene and arm. A split leaves at least six measured points in
  each group. Discovery needs at least six measured points across
  two superpoints. Every emitted group has one semantic class.
- An accepted ordinary edit must reduce the measured objective by
  more than 0.65. A class-changing move requires reduction greater
  than 1.30, mean frozen probability at least 0.10 for its alternative,
  and at least two distinct neighbors in the destination group
  with affinity at least 0.85. No edit can add previously excluded
  target points or alter Sacrum.
- Seal calibration selection, both checkpoints, protocol, and code
  digests. Seal all four refined outputs on both retrospective
  cohorts before either cohort is scored. Use 10,000 paired
  bootstrap resamples of anatomies with seed 112061.

### 2.2 Setup

```bash
sbatch "$job" "$runtime" "$data" "$previous" "$out" select
sbatch --array=0-1%2 "$job" "$runtime" "$data" "$previous" "$out" predict
sbatch --array=0-1%2 "$job" "$runtime" "$data" "$previous" "$out" score
```

Each line depends on the preceding job's successful completion.
The actual array commands and Slurm IDs are listed in the reproduction
recipe and the accounting receipt. The final actor comparisons cover
every anatomy in the calibration and retrospective manifests.
Selection ran as 54531070, inference as 54531071 and scoring as
54531072. An initial array, 54530791, inherited the wrong Slurm
account and its two tasks stopped with a loader error after 15
seconds each. No checkpoint from that submission entered the
experiment. The replacement script pins the project allocation.

### 2.3 Results

Both affinity heads completed. The B0-initialized task ran in
2 minutes 55 seconds and the J0-initialized task in 2 minutes
18 seconds, with two CPU cores per task. The final fitting logistic
objectives were 0.3695 and 0.3844. These objectives use distinct
representation-specific edge samples and are reported for
reproduction rather than as a comparison of anatomical recovery.

**Calibration verdict.** No arm advanced. B1 and B2 each retained
B0's 80/84 strict and 73/84 high-coverage results. J1 and J2 each
retained J0's 83/84 strict and 77/84 high-coverage results. The
four refinements did not increase SAP strict or high-coverage
recovery. B1 and B2 each accepted 179 edits, including 97 splits,
and increased the number of unsupported TP/SAP/SP clusters from
28/18/31 to 70/50/53. J2 accepted 168 edits, including 90 splits
and one class-changing move of two unqualified points. Its
unsupported TP/SAP/SP counts increased from 46/19/46 to 84/47/70.
Its SP fragmentation fell from two to one, while pure duplicates
rose from one to two. The SAP cross-semantic merge on s0928 remained.
Unsupported clusters cannot be interpreted as verified false positives.

| Cohort | Arm | Anatomies | Strict micro | Strict anatomy macro | At 75% | Unassigned vertices |
| --- | --- | --- | --- | --- | --- | --- |
| training | A0 | 16 | 253/285 (88.8%) | 88.4% | 234/285 (82.1%) | 109409 |
| training | B0 | 16 | 277/285 (97.2%) | 96.1% | 269/285 (94.4%) | 105438 |
| training | J0 | 16 | 280/285 (98.2%) | 98.6% | 279/285 (97.9%) | 107253 |
| training | B1 | 16 | 281/285 (98.6%) | 98.6% | 272/285 (95.4%) | 105136 |
| training | J1 | 16 | 285/285 (100.0%) | 100.0% | 283/285 (99.3%) | 107048 |
| training | B2 | 16 | 281/285 (98.6%) | 98.6% | 272/285 (95.4%) | 105136 |
| training | J2 | 16 | 285/285 (100.0%) | 100.0% | 283/285 (99.3%) | 107047 |
| calibration | A0 | 4 | 78/84 (92.9%) | 92.6% | 69/84 (82.1%) | 29776 |
| calibration | B0 | 4 | 80/84 (95.2%) | 95.1% | 73/84 (86.9%) | 28683 |
| calibration | J0 | 4 | 83/84 (98.8%) | 98.8% | 77/84 (91.7%) | 29209 |
| calibration | B1 | 4 | 80/84 (95.2%) | 95.1% | 73/84 (86.9%) | 28623 |
| calibration | J1 | 4 | 83/84 (98.8%) | 98.8% | 77/84 (91.7%) | 29154 |
| calibration | B2 | 4 | 80/84 (95.2%) | 95.1% | 73/84 (86.9%) | 28623 |
| calibration | J2 | 4 | 83/84 (98.8%) | 98.8% | 77/84 (91.7%) | 29154 |
| historical | A0 | 12 | 221/241 (91.7%) | 91.9% | 191/241 (79.3%) | 81294 |
| historical | B0 | 12 | 226/241 (93.8%) | 94.0% | 200/241 (83.0%) | 79216 |
| historical | J0 | 12 | 226/241 (93.8%) | 94.0% | 210/241 (87.1%) | 81269 |
| historical | B1 | 12 | 227/241 (94.2%) | 94.3% | 202/241 (83.8%) | 78987 |
| historical | J1 | 12 | 228/241 (94.6%) | 94.8% | 209/241 (86.7%) | 81114 |
| historical | B2 | 12 | 227/241 (94.2%) | 94.3% | 202/241 (83.8%) | 78987 |
| historical | J2 | 12 | 228/241 (94.6%) | 94.8% | 209/241 (86.7%) | 81113 |
| fresh | A0 | 12 | 196/239 (82.0%) | 81.5% | 179/239 (74.9%) | 88225 |
| fresh | B0 | 12 | 206/239 (86.2%) | 85.2% | 189/239 (79.1%) | 85974 |
| fresh | J0 | 12 | 213/239 (89.1%) | 88.0% | 197/239 (82.4%) | 88322 |
| fresh | B1 | 12 | 209/239 (87.4%) | 86.7% | 190/239 (79.5%) | 85719 |
| fresh | J1 | 12 | 216/239 (90.4%) | 89.5% | 199/239 (83.3%) | 88146 |
| fresh | B2 | 12 | 209/239 (87.4%) | 86.7% | 190/239 (79.5%) | 85719 |
| fresh | J2 | 12 | 216/239 (90.4%) | 89.5% | 199/239 (83.3%) | 88144 |

#### Per-part recovery and grouping

| Cohort | Part | Arm | Strict micro | Strict macro | At 75% | Largest cluster coverage | Qualified purity | Fragmented | Same-part merges | Cross-semantic merges | Pure duplicates | Unsupported | Neighboring separation | Disconnected consolidation |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| training | TP | A0 | 109/116 (94.0%) | 94.3% | 106/116 (91.4%) | 96.6% | 91.9% | 0 | 0 | 0 | 0 | 141 | 77/77 of 85 | 48/50 of 54 |
| training | TP | B0 | 112/116 (96.6%) | 96.4% | 111/116 (95.7%) | 99.1% | 96.6% | 1 | 1 | 0 | 3 | 140 | 82/83 of 85 | 53/53 of 54 |
| training | TP | J0 | 111/116 (95.7%) | 96.5% | 110/116 (94.8%) | 99.6% | 92.9% | 0 | 2 | 0 | 0 | 187 | 83/83 of 85 | 53/53 of 54 |
| training | TP | B1 | 115/116 (99.1%) | 98.4% | 113/116 (97.4%) | 99.0% | 97.1% | 4 | 0 | 0 | 4 | 271 | 82/83 of 85 | 50/54 of 54 |
| training | TP | J1 | 116/116 (100.0%) | 100.0% | 115/116 (99.1%) | 99.5% | 93.2% | 0 | 0 | 0 | 0 | 348 | 83/83 of 85 | 53/53 of 54 |
| training | TP | B2 | 115/116 (99.1%) | 98.4% | 113/116 (97.4%) | 99.0% | 97.1% | 4 | 0 | 0 | 4 | 271 | 82/83 of 85 | 50/54 of 54 |
| training | TP | J2 | 116/116 (100.0%) | 100.0% | 115/116 (99.1%) | 99.5% | 93.2% | 0 | 0 | 0 | 0 | 349 | 83/83 of 85 | 53/53 of 54 |
| training | SAP | A0 | 83/96 (86.5%) | 87.6% | 77/96 (80.2%) | 90.2% | 90.6% | 0 | 0 | 4 | 0 | 95 | 60/61 of 68 | 37/44 of 51 |
| training | SAP | B0 | 96/96 (100.0%) | 100.0% | 95/96 (99.0%) | 98.5% | 98.6% | 1 | 0 | 0 | 1 | 92 | 67/68 of 68 | 50/51 of 51 |
| training | SAP | J0 | 96/96 (100.0%) | 100.0% | 96/96 (100.0%) | 98.8% | 93.4% | 1 | 0 | 0 | 0 | 108 | 65/65 of 68 | 47/48 of 51 |
| training | SAP | B1 | 96/96 (100.0%) | 100.0% | 94/96 (97.9%) | 98.6% | 98.7% | 2 | 0 | 0 | 1 | 200 | 67/68 of 68 | 50/51 of 51 |
| training | SAP | J1 | 96/96 (100.0%) | 100.0% | 95/96 (99.0%) | 98.7% | 95.5% | 1 | 0 | 0 | 0 | 231 | 65/65 of 68 | 47/48 of 51 |
| training | SAP | B2 | 96/96 (100.0%) | 100.0% | 94/96 (97.9%) | 98.6% | 98.7% | 2 | 0 | 0 | 1 | 200 | 67/68 of 68 | 50/51 of 51 |
| training | SAP | J2 | 96/96 (100.0%) | 100.0% | 95/96 (99.0%) | 98.7% | 95.5% | 1 | 0 | 0 | 0 | 230 | 65/65 of 68 | 47/48 of 51 |
| training | SP | A0 | 61/73 (83.6%) | 79.4% | 51/73 (69.9%) | 84.0% | 88.7% | 12 | 6 | 2 | 9 | 233 | 32/47 of 57 | 57/60 of 66 |
| training | SP | B0 | 69/73 (94.5%) | 90.0% | 63/73 (86.3%) | 90.3% | 94.9% | 9 | 6 | 0 | 4 | 120 | 37/49 of 57 | 63/66 of 66 |
| training | SP | J0 | 73/73 (100.0%) | 100.0% | 73/73 (100.0%) | 97.2% | 98.3% | 0 | 0 | 0 | 2 | 142 | 53/53 of 57 | 65/65 of 66 |
| training | SP | B1 | 70/73 (95.9%) | 96.2% | 65/73 (89.0%) | 90.6% | 96.2% | 8 | 7 | 0 | 4 | 222 | 41/54 of 57 | 62/66 of 66 |
| training | SP | J1 | 73/73 (100.0%) | 100.0% | 73/73 (100.0%) | 97.2% | 99.5% | 0 | 0 | 0 | 2 | 258 | 53/53 of 57 | 66/66 of 66 |
| training | SP | B2 | 70/73 (95.9%) | 96.2% | 65/73 (89.0%) | 90.6% | 96.2% | 8 | 7 | 0 | 4 | 222 | 41/54 of 57 | 62/66 of 66 |
| training | SP | J2 | 73/73 (100.0%) | 100.0% | 73/73 (100.0%) | 97.2% | 99.5% | 0 | 0 | 0 | 2 | 258 | 53/53 of 57 | 66/66 of 66 |
| calibration | TP | A0 | 36/37 (97.3%) | 97.5% | 33/37 (89.2%) | 97.3% | 89.1% | 0 | 0 | 0 | 0 | 26 | 26/26 of 29 | 9/9 of 11 |
| calibration | TP | B0 | 36/37 (97.3%) | 96.9% | 34/37 (91.9%) | 98.2% | 89.8% | 1 | 0 | 0 | 0 | 28 | 27/27 of 29 | 8/9 of 11 |
| calibration | TP | J0 | 37/37 (100.0%) | 100.0% | 35/37 (94.6%) | 98.5% | 89.7% | 0 | 0 | 0 | 0 | 46 | 26/26 of 29 | 8/9 of 11 |
| calibration | TP | B1 | 36/37 (97.3%) | 96.9% | 34/37 (91.9%) | 98.0% | 91.9% | 1 | 0 | 0 | 0 | 70 | 27/27 of 29 | 8/9 of 11 |
| calibration | TP | J1 | 37/37 (100.0%) | 100.0% | 35/37 (94.6%) | 98.5% | 89.8% | 0 | 0 | 0 | 0 | 84 | 26/26 of 29 | 8/9 of 11 |
| calibration | TP | B2 | 36/37 (97.3%) | 96.9% | 34/37 (91.9%) | 98.0% | 91.9% | 1 | 0 | 0 | 0 | 70 | 27/27 of 29 | 8/9 of 11 |
| calibration | TP | J2 | 37/37 (100.0%) | 100.0% | 35/37 (94.6%) | 98.5% | 89.8% | 0 | 0 | 0 | 0 | 84 | 26/26 of 29 | 8/9 of 11 |
| calibration | SAP | A0 | 25/27 (92.6%) | 92.7% | 24/27 (88.9%) | 88.9% | 94.3% | 0 | 0 | 0 | 0 | 14 | 16/16 of 19 | 10/11 of 13 |
| calibration | SAP | B0 | 26/27 (96.3%) | 95.8% | 24/27 (88.9%) | 90.5% | 96.9% | 0 | 0 | 0 | 0 | 18 | 17/17 of 19 | 11/12 of 13 |
| calibration | SAP | J0 | 26/27 (96.3%) | 95.8% | 24/27 (88.9%) | 92.6% | 93.9% | 0 | 0 | 1 | 0 | 19 | 17/17 of 19 | 11/12 of 13 |
| calibration | SAP | B1 | 26/27 (96.3%) | 95.8% | 24/27 (88.9%) | 89.6% | 99.4% | 0 | 0 | 0 | 0 | 50 | 17/17 of 19 | 11/12 of 13 |
| calibration | SAP | J1 | 26/27 (96.3%) | 95.8% | 24/27 (88.9%) | 92.6% | 93.7% | 0 | 0 | 1 | 0 | 47 | 17/17 of 19 | 11/12 of 13 |
| calibration | SAP | B2 | 26/27 (96.3%) | 95.8% | 24/27 (88.9%) | 89.6% | 99.4% | 0 | 0 | 0 | 0 | 50 | 17/17 of 19 | 11/12 of 13 |
| calibration | SAP | J2 | 26/27 (96.3%) | 95.8% | 24/27 (88.9%) | 92.6% | 93.7% | 0 | 0 | 1 | 0 | 47 | 17/17 of 19 | 11/12 of 13 |
| calibration | SP | A0 | 17/20 (85.0%) | 85.0% | 12/20 (60.0%) | 80.9% | 90.1% | 8 | 3 | 1 | 4 | 62 | 9/14 of 16 | 13/17 of 17 |
| calibration | SP | B0 | 18/20 (90.0%) | 90.0% | 15/20 (75.0%) | 87.8% | 91.2% | 4 | 2 | 0 | 2 | 31 | 8/14 of 16 | 14/16 of 17 |
| calibration | SP | J0 | 20/20 (100.0%) | 100.0% | 18/20 (90.0%) | 92.3% | 98.6% | 2 | 0 | 0 | 1 | 46 | 10/15 of 16 | 16/16 of 17 |
| calibration | SP | B1 | 18/20 (90.0%) | 90.0% | 15/20 (75.0%) | 86.4% | 90.8% | 5 | 2 | 1 | 3 | 53 | 8/15 of 16 | 13/16 of 17 |
| calibration | SP | J1 | 20/20 (100.0%) | 100.0% | 18/20 (90.0%) | 92.2% | 98.9% | 1 | 0 | 0 | 2 | 70 | 10/15 of 16 | 16/16 of 17 |
| calibration | SP | B2 | 18/20 (90.0%) | 90.0% | 15/20 (75.0%) | 86.4% | 90.8% | 5 | 2 | 1 | 3 | 53 | 8/15 of 16 | 13/16 of 17 |
| calibration | SP | J2 | 20/20 (100.0%) | 100.0% | 18/20 (90.0%) | 92.2% | 98.9% | 1 | 0 | 0 | 2 | 70 | 10/15 of 16 | 16/16 of 17 |
| historical | TP | A0 | 104/108 (96.3%) | 96.7% | 96/108 (88.9%) | 94.5% | 94.0% | 2 | 0 | 0 | 2 | 70 | 78/78 of 85 | 34/39 of 42 |
| historical | TP | B0 | 107/108 (99.1%) | 99.2% | 100/108 (92.6%) | 95.5% | 95.1% | 2 | 0 | 0 | 2 | 85 | 80/80 of 85 | 36/41 of 42 |
| historical | TP | J0 | 106/108 (98.1%) | 98.3% | 100/108 (92.6%) | 95.0% | 94.8% | 2 | 0 | 1 | 2 | 114 | 78/78 of 85 | 37/41 of 42 |
| historical | TP | B1 | 107/108 (99.1%) | 99.2% | 100/108 (92.6%) | 95.2% | 93.6% | 2 | 0 | 0 | 3 | 175 | 80/80 of 85 | 36/41 of 42 |
| historical | TP | J1 | 106/108 (98.1%) | 98.3% | 99/108 (91.7%) | 94.7% | 95.1% | 3 | 0 | 1 | 4 | 226 | 78/78 of 85 | 36/41 of 42 |
| historical | TP | B2 | 107/108 (99.1%) | 99.2% | 100/108 (92.6%) | 95.2% | 93.6% | 2 | 0 | 0 | 3 | 175 | 80/80 of 85 | 36/41 of 42 |
| historical | TP | J2 | 106/108 (98.1%) | 98.3% | 99/108 (91.7%) | 94.7% | 95.1% | 3 | 0 | 1 | 4 | 226 | 78/78 of 85 | 36/41 of 42 |
| historical | SAP | A0 | 69/80 (86.2%) | 85.6% | 60/80 (75.0%) | 85.2% | 89.8% | 0 | 1 | 2 | 1 | 49 | 44/46 of 56 | 27/31 of 37 |
| historical | SAP | B0 | 70/80 (87.5%) | 87.4% | 59/80 (73.8%) | 87.1% | 89.1% | 2 | 0 | 3 | 1 | 47 | 49/54 of 56 | 30/33 of 37 |
| historical | SAP | J0 | 72/80 (90.0%) | 89.9% | 65/80 (81.2%) | 90.2% | 89.8% | 1 | 0 | 2 | 1 | 55 | 51/53 of 56 | 31/34 of 37 |
| historical | SAP | B1 | 72/80 (90.0%) | 90.0% | 61/80 (76.2%) | 86.2% | 91.2% | 3 | 0 | 2 | 1 | 130 | 49/54 of 56 | 28/32 of 37 |
| historical | SAP | J1 | 73/80 (91.2%) | 90.8% | 65/80 (81.2%) | 90.1% | 90.2% | 1 | 0 | 2 | 1 | 131 | 51/53 of 56 | 31/34 of 37 |
| historical | SAP | B2 | 72/80 (90.0%) | 90.0% | 61/80 (76.2%) | 86.2% | 91.2% | 3 | 0 | 2 | 1 | 130 | 49/54 of 56 | 28/32 of 37 |
| historical | SAP | J2 | 73/80 (91.2%) | 90.8% | 65/80 (81.2%) | 90.1% | 90.2% | 1 | 0 | 2 | 1 | 131 | 51/53 of 56 | 31/34 of 37 |
| historical | SP | A0 | 48/53 (90.6%) | 90.5% | 35/53 (66.0%) | 80.3% | 87.6% | 13 | 4 | 1 | 10 | 189 | 21/34 of 42 | 32/44 of 46 |
| historical | SP | B0 | 49/53 (92.5%) | 91.8% | 41/53 (77.4%) | 84.5% | 86.0% | 9 | 6 | 0 | 8 | 105 | 26/38 of 42 | 35/43 of 46 |
| historical | SP | J0 | 48/53 (90.6%) | 89.5% | 45/53 (84.9%) | 86.7% | 94.6% | 3 | 1 | 0 | 4 | 134 | 30/40 of 42 | 40/45 of 46 |
| historical | SP | B1 | 48/53 (90.6%) | 90.0% | 41/53 (77.4%) | 84.5% | 87.2% | 8 | 6 | 0 | 8 | 191 | 28/40 of 42 | 35/43 of 46 |
| historical | SP | J1 | 49/53 (92.5%) | 91.8% | 45/53 (84.9%) | 86.3% | 94.5% | 4 | 1 | 0 | 4 | 195 | 30/40 of 42 | 39/45 of 46 |
| historical | SP | B2 | 48/53 (90.6%) | 90.0% | 41/53 (77.4%) | 84.5% | 87.2% | 8 | 6 | 0 | 8 | 191 | 28/40 of 42 | 35/43 of 46 |
| historical | SP | J2 | 49/53 (92.5%) | 91.8% | 45/53 (84.9%) | 86.3% | 94.5% | 4 | 1 | 0 | 4 | 195 | 30/40 of 42 | 39/45 of 46 |
| fresh | TP | A0 | 97/112 (86.6%) | 86.2% | 93/112 (83.0%) | 91.6% | 86.8% | 0 | 5 | 0 | 1 | 88 | 68/70 of 87 | 47/51 of 58 |
| fresh | TP | B0 | 102/112 (91.1%) | 90.2% | 98/112 (87.5%) | 93.1% | 90.2% | 0 | 2 | 0 | 0 | 106 | 80/81 of 87 | 50/53 of 58 |
| fresh | TP | J0 | 105/112 (93.8%) | 93.1% | 94/112 (83.9%) | 92.7% | 90.1% | 0 | 1 | 2 | 0 | 134 | 74/75 of 87 | 49/52 of 58 |
| fresh | TP | B1 | 104/112 (92.9%) | 92.1% | 99/112 (88.4%) | 92.6% | 89.1% | 0 | 2 | 0 | 1 | 215 | 80/81 of 87 | 49/53 of 58 |
| fresh | TP | J1 | 103/112 (92.0%) | 91.3% | 94/112 (83.9%) | 92.5% | 91.0% | 0 | 1 | 2 | 0 | 254 | 74/75 of 87 | 48/52 of 58 |
| fresh | TP | B2 | 104/112 (92.9%) | 92.1% | 99/112 (88.4%) | 92.6% | 89.1% | 0 | 2 | 0 | 1 | 215 | 80/81 of 87 | 49/53 of 58 |
| fresh | TP | J2 | 103/112 (92.0%) | 91.3% | 94/112 (83.9%) | 92.5% | 91.0% | 0 | 1 | 2 | 0 | 254 | 74/75 of 87 | 48/52 of 58 |
| fresh | SAP | A0 | 58/72 (80.6%) | 80.0% | 51/72 (70.8%) | 84.9% | 87.5% | 0 | 2 | 5 | 0 | 78 | 38/39 of 43 | 26/32 of 37 |
| fresh | SAP | B0 | 58/72 (80.6%) | 78.4% | 55/72 (76.4%) | 88.0% | 87.6% | 0 | 1 | 5 | 0 | 67 | 38/39 of 43 | 26/32 of 37 |
| fresh | SAP | J0 | 59/72 (81.9%) | 79.6% | 58/72 (80.6%) | 89.6% | 86.2% | 0 | 1 | 5 | 0 | 78 | 37/38 of 43 | 27/34 of 37 |
| fresh | SAP | B1 | 61/72 (84.7%) | 83.9% | 56/72 (77.8%) | 87.5% | 89.1% | 0 | 1 | 6 | 0 | 140 | 38/39 of 43 | 26/32 of 37 |
| fresh | SAP | J1 | 64/72 (88.9%) | 88.2% | 60/72 (83.3%) | 89.5% | 86.6% | 0 | 1 | 6 | 0 | 158 | 37/38 of 43 | 26/33 of 37 |
| fresh | SAP | B2 | 61/72 (84.7%) | 83.9% | 56/72 (77.8%) | 87.5% | 89.1% | 0 | 1 | 6 | 0 | 140 | 38/39 of 43 | 26/32 of 37 |
| fresh | SAP | J2 | 64/72 (88.9%) | 88.2% | 60/72 (83.3%) | 89.5% | 86.6% | 0 | 1 | 6 | 0 | 158 | 37/38 of 43 | 26/33 of 37 |
| fresh | SP | A0 | 41/55 (74.5%) | 76.2% | 35/55 (63.6%) | 80.1% | 81.1% | 12 | 8 | 1 | 4 | 226 | 16/35 of 43 | 34/42 of 48 |
| fresh | SP | B0 | 46/55 (83.6%) | 84.6% | 36/55 (65.5%) | 85.5% | 79.6% | 9 | 4 | 1 | 3 | 137 | 24/40 of 43 | 38/44 of 48 |
| fresh | SP | J0 | 49/55 (89.1%) | 90.0% | 45/55 (81.8%) | 87.3% | 89.4% | 1 | 2 | 0 | 2 | 153 | 30/39 of 43 | 42/43 of 48 |
| fresh | SP | B1 | 44/55 (80.0%) | 81.2% | 35/55 (63.6%) | 85.4% | 82.4% | 9 | 4 | 0 | 5 | 231 | 24/42 of 43 | 37/44 of 48 |
| fresh | SP | J1 | 49/55 (89.1%) | 90.0% | 45/55 (81.8%) | 86.9% | 90.4% | 1 | 2 | 0 | 4 | 231 | 30/41 of 43 | 42/43 of 48 |
| fresh | SP | B2 | 44/55 (80.0%) | 81.2% | 35/55 (63.6%) | 85.4% | 82.4% | 9 | 4 | 0 | 5 | 231 | 24/42 of 43 | 37/44 of 48 |
| fresh | SP | J2 | 49/55 (89.1%) | 90.0% | 45/55 (81.8%) | 86.9% | 90.4% | 1 | 2 | 0 | 4 | 229 | 30/41 of 43 | 42/43 of 48 |

#### Recovery by anatomy

| Cohort | Anatomy | Eligible TP / SAP / SP | A0 | B0 | J0 | B1 | J1 | B2 | J2 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| training | s0010 | 10 / 8 / 5 | 21 | 23 | 23 | 23 | 23 | 23 | 23 |
| training | s0014 | 9 / 8 / 5 | 14 | 21 | 21 | 22 | 22 | 22 | 22 |
| training | s0015 | 9 / 6 / 5 | 20 | 20 | 20 | 20 | 20 | 20 | 20 |
| training | s0058 | 4 / 6 / 5 | 15 | 14 | 15 | 14 | 15 | 14 | 15 |
| training | s0358 | 5 / 4 / 4 | 9 | 13 | 13 | 13 | 13 | 13 | 13 |
| training | s0461 | 8 / 8 / 5 | 20 | 21 | 21 | 21 | 21 | 21 | 21 |
| training | s0513 | 3 / 0 / 1 | 3 | 3 | 4 | 4 | 4 | 4 | 4 |
| training | s0519 | 8 / 7 / 5 | 20 | 20 | 20 | 20 | 20 | 20 | 20 |
| training | s0703 | 9 / 7 / 5 | 16 | 20 | 21 | 20 | 21 | 20 | 21 |
| training | s0812 | 9 / 8 / 5 | 20 | 21 | 22 | 21 | 22 | 21 | 22 |
| training | s0878 | 8 / 5 / 4 | 17 | 17 | 17 | 17 | 17 | 17 | 17 |
| training | s1123 | 4 / 5 / 5 | 12 | 13 | 14 | 13 | 14 | 13 | 14 |
| training | s1361 | 8 / 3 / 5 | 15 | 16 | 16 | 16 | 16 | 16 | 16 |
| training | s1364 | 9 / 8 / 5 | 19 | 20 | 18 | 22 | 22 | 22 | 22 |
| training | s1374 | 9 / 10 / 5 | 21 | 24 | 24 | 24 | 24 | 24 | 24 |
| training | s1391 | 4 / 3 / 4 | 11 | 11 | 11 | 11 | 11 | 11 | 11 |
| calibration | s0885 | 10 / 5 / 5 | 19 | 20 | 20 | 20 | 20 | 20 | 20 |
| calibration | s0915 | 8 / 8 / 5 | 19 | 19 | 21 | 19 | 21 | 19 | 21 |
| calibration | s0928 | 9 / 6 / 5 | 17 | 18 | 19 | 18 | 19 | 18 | 19 |
| calibration | s1206 | 10 / 8 / 5 | 23 | 23 | 23 | 23 | 23 | 23 | 23 |
| historical | s0720 | 6 / 8 / 5 | 17 | 19 | 19 | 18 | 19 | 18 | 19 |
| historical | s0726 | 10 / 5 / 5 | 17 | 18 | 18 | 19 | 18 | 19 | 18 |
| historical | s0762 | 10 / 9 / 5 | 23 | 21 | 21 | 22 | 22 | 22 | 22 |
| historical | s0763 | 10 / 8 / 5 | 20 | 21 | 22 | 21 | 22 | 21 | 22 |
| historical | s0970 | 10 / 5 / 4 | 19 | 19 | 19 | 19 | 19 | 19 | 19 |
| historical | s1029 | 5 / 4 / 0 | 9 | 9 | 9 | 9 | 9 | 9 | 9 |
| historical | s1267 | 10 / 7 / 5 | 21 | 21 | 21 | 21 | 21 | 21 | 21 |
| historical | s1373 | 10 / 8 / 5 | 21 | 22 | 22 | 22 | 22 | 22 | 22 |
| historical | s1379 | 9 / 8 / 5 | 22 | 22 | 22 | 22 | 22 | 22 | 22 |
| historical | s1400 | 10 / 5 / 5 | 20 | 20 | 20 | 20 | 20 | 20 | 20 |
| historical | s1403 | 10 / 7 / 5 | 19 | 21 | 19 | 21 | 19 | 21 | 19 |
| historical | s1405 | 8 / 6 / 4 | 13 | 13 | 14 | 13 | 15 | 13 | 15 |
| fresh | s0344 | 10 / 8 / 5 | 20 | 22 | 23 | 22 | 23 | 22 | 23 |
| fresh | s0727 | 8 / 4 / 5 | 8 | 9 | 9 | 11 | 12 | 11 | 12 |
| fresh | s0912 | 10 / 6 / 5 | 21 | 21 | 21 | 21 | 21 | 21 | 21 |
| fresh | s0963 | 10 / 5 / 5 | 13 | 17 | 20 | 17 | 20 | 17 | 20 |
| fresh | s0965 | 10 / 7 / 5 | 20 | 21 | 22 | 21 | 22 | 21 | 22 |
| fresh | s1233 | 10 / 8 / 5 | 16 | 20 | 21 | 19 | 21 | 19 | 21 |
| fresh | s1287 | 9 / 7 / 1 | 15 | 15 | 15 | 15 | 15 | 15 | 15 |
| fresh | s1372 | 9 / 6 / 4 | 11 | 11 | 14 | 13 | 14 | 13 | 14 |
| fresh | s1383 | 9 / 7 / 5 | 20 | 20 | 20 | 20 | 20 | 20 | 20 |
| fresh | s1387 | 9 / 6 / 5 | 19 | 19 | 19 | 19 | 19 | 19 | 19 |
| fresh | s1395 | 8 / 4 / 5 | 14 | 12 | 11 | 12 | 11 | 12 | 11 |
| fresh | s1404 | 10 / 4 / 5 | 19 | 19 | 18 | 19 | 18 | 19 | 18 |

#### Paired anatomy differences

| Cohort | Contrast | Strict difference, pp | 95% paired interval, pp | At-75% difference, pp | 95% paired interval, pp |
| --- | --- | --- | --- | --- | --- |
| training | B1-B0 | +2.4 | +0.0 to +5.8 | +2.0 | -0.6 to +5.5 |
| training | J1-J0 | +1.4 | +0.0 to +4.0 | +1.1 | +0.0 to +3.1 |
| training | B2-B1 | +0.0 | +0.0 to +0.0 | +0.0 | +0.0 to +0.0 |
| training | J2-J1 | +0.0 | +0.0 to +0.0 | +0.0 | +0.0 to +0.0 |
| training | J2-J0 | +1.4 | +0.0 to +4.0 | +1.1 | +0.0 to +3.1 |
| training | B2-A0 | +10.1 | +4.7 to +16.0 | +12.9 | +6.5 to +19.3 |
| training | J2-A0 | +11.6 | +6.2 to +17.3 | +16.8 | +10.2 to +23.3 |
| calibration | B1-B0 | +0.0 | +0.0 to +0.0 | +0.0 | +0.0 to +0.0 |
| calibration | J1-J0 | +0.0 | +0.0 to +0.0 | +0.0 | +0.0 to +0.0 |
| calibration | B2-B1 | +0.0 | +0.0 to +0.0 | +0.0 | +0.0 to +0.0 |
| calibration | J2-J1 | +0.0 | +0.0 to +0.0 | +0.0 | +0.0 to +0.0 |
| calibration | J2-J0 | +0.0 | +0.0 to +0.0 | +0.0 | +0.0 to +0.0 |
| calibration | B2-A0 | +2.5 | +0.0 to +5.0 | +4.9 | +1.2 to +8.7 |
| calibration | J2-A0 | +6.1 | +2.4 to +9.8 | +9.6 | +4.7 to +15.5 |
| historical | B1-B0 | +0.3 | -1.0 to +1.6 | +0.8 | +0.0 to +1.9 |
| historical | J1-J0 | +0.8 | +0.0 to +2.0 | -0.4 | -1.3 to +0.0 |
| historical | B2-B1 | +0.0 | +0.0 to +0.0 | +0.0 | +0.0 to +0.0 |
| historical | J2-J1 | +0.0 | +0.0 to +0.0 | +0.0 | +0.0 to +0.0 |
| historical | J2-J0 | +0.8 | +0.0 to +2.0 | -0.4 | -1.3 to +0.0 |
| historical | B2-A0 | +2.4 | +0.2 to +4.7 | +4.7 | +1.0 to +7.8 |
| historical | J2-A0 | +3.0 | +0.4 to +5.7 | +7.0 | +3.6 to +10.3 |
| fresh | B1-B0 | +1.5 | -0.7 to +4.3 | +0.4 | +0.0 to +1.3 |
| fresh | J1-J0 | +1.5 | +0.0 to +4.4 | +0.9 | +0.0 to +2.3 |
| fresh | B2-B1 | +0.0 | +0.0 to +0.0 | +0.0 | +0.0 to +0.0 |
| fresh | J2-J1 | +0.0 | +0.0 to +0.0 | +0.0 | +0.0 to +0.0 |
| fresh | J2-J0 | +1.5 | +0.0 to +4.4 | +0.9 | +0.0 to +2.3 |
| fresh | B2-A0 | +5.2 | +0.4 to +10.1 | +4.1 | -1.4 to +10.2 |
| fresh | J2-A0 | +7.9 | +0.2 to +15.8 | +7.4 | -0.7 to +15.6 |

#### SAP semantic precision and recall

| Cohort | Arm | Qualified SAP precision | Qualified SAP recall | Changed points | Corrected | Incorrect | Previously correct harmed | Unqualified |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| training | A0 | 2373/2677 (88.6%) | 2373/2613 (90.8%) | 0 | 0 | 0 | 0 | 0 |
| training | B0 | 2611/2651 (98.5%) | 2611/2613 (99.9%) | 0 | 0 | 0 | 0 | 0 |
| training | J0 | 2597/2761 (94.1%) | 2597/2613 (99.4%) | 0 | 0 | 0 | 0 | 0 |
| training | B1 | 2611/2651 (98.5%) | 2611/2613 (99.9%) | 0 | 0 | 0 | 0 | 0 |
| training | J1 | 2597/2761 (94.1%) | 2597/2613 (99.4%) | 0 | 0 | 0 | 0 | 0 |
| training | B2 | 2611/2651 (98.5%) | 2611/2613 (99.9%) | 0 | 0 | 0 | 0 | 0 |
| training | J2 | 2597/2761 (94.1%) | 2597/2613 (99.4%) | 3 | 0 | 0 | 0 | 3 |
| calibration | A0 | 691/760 (90.9%) | 691/779 (88.7%) | 0 | 0 | 0 | 0 | 0 |
| calibration | B0 | 709/746 (95.0%) | 709/779 (91.0%) | 0 | 0 | 0 | 0 | 0 |
| calibration | J0 | 731/794 (92.1%) | 731/779 (93.8%) | 0 | 0 | 0 | 0 | 0 |
| calibration | B1 | 709/746 (95.0%) | 709/779 (91.0%) | 0 | 0 | 0 | 0 | 0 |
| calibration | J1 | 731/794 (92.1%) | 731/779 (93.8%) | 0 | 0 | 0 | 0 | 0 |
| calibration | B2 | 709/746 (95.0%) | 709/779 (91.0%) | 0 | 0 | 0 | 0 | 0 |
| calibration | J2 | 731/794 (92.1%) | 731/779 (93.8%) | 2 | 0 | 0 | 0 | 2 |
| historical | A0 | 1799/2195 (82.0%) | 1799/2085 (86.3%) | 0 | 0 | 0 | 0 | 0 |
| historical | B0 | 1875/2219 (84.5%) | 1875/2085 (89.9%) | 0 | 0 | 0 | 0 | 0 |
| historical | J0 | 1911/2408 (79.4%) | 1911/2085 (91.7%) | 0 | 0 | 0 | 0 | 0 |
| historical | B1 | 1875/2219 (84.5%) | 1875/2085 (89.9%) | 0 | 0 | 0 | 0 | 0 |
| historical | J1 | 1911/2408 (79.4%) | 1911/2085 (91.7%) | 0 | 0 | 0 | 0 | 0 |
| historical | B2 | 1875/2219 (84.5%) | 1875/2085 (89.9%) | 0 | 0 | 0 | 0 | 0 |
| historical | J2 | 1911/2408 (79.4%) | 1911/2085 (91.7%) | 9 | 0 | 0 | 0 | 9 |
| fresh | A0 | 1587/2081 (76.3%) | 1587/1838 (86.3%) | 0 | 0 | 0 | 0 | 0 |
| fresh | B0 | 1643/2163 (76.0%) | 1643/1838 (89.4%) | 0 | 0 | 0 | 0 | 0 |
| fresh | J0 | 1672/2383 (70.2%) | 1672/1838 (91.0%) | 0 | 0 | 0 | 0 | 0 |
| fresh | B1 | 1643/2163 (76.0%) | 1643/1838 (89.4%) | 0 | 0 | 0 | 0 | 0 |
| fresh | J1 | 1672/2383 (70.2%) | 1672/1838 (91.0%) | 0 | 0 | 0 | 0 | 0 |
| fresh | B2 | 1643/2163 (76.0%) | 1643/1838 (89.4%) | 0 | 0 | 0 | 0 | 0 |
| fresh | J2 | 1672/2383 (70.2%) | 1672/1838 (91.0%) | 6 | 0 | 0 | 0 | 6 |

#### Qualified instance transitions and operation outcomes

| Cohort | Arm | Preserved | Damaged | New recovery | Initial bad clusters repaired | Accepted operations | Correct moved vertices | Incorrect moved vertices | Unqualified moved vertices |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| training | B1 | 277 | 0 | 4 | 1 | 688 | 35 | 0 | 143 |
| training | B2 | 277 | 0 | 4 | 1 | 688 | 35 | 0 | 143 |
| training | J1 | 280 | 0 | 5 | 2 | 672 | 2 | 0 | 172 |
| training | J2 | 280 | 0 | 5 | 2 | 673 | 2 | 0 | 172 |
| calibration | B1 | 80 | 0 | 0 | 0 | 179 | 29 | 0 | 56 |
| calibration | B2 | 80 | 0 | 0 | 0 | 179 | 29 | 0 | 56 |
| calibration | J1 | 83 | 0 | 0 | 0 | 167 | 1 | 1 | 79 |
| calibration | J2 | 83 | 0 | 0 | 0 | 168 | 1 | 1 | 81 |
| historical | B1 | 224 | 2 | 3 | 1 | 546 | 7 | 1 | 144 |
| historical | B2 | 224 | 2 | 3 | 1 | 546 | 7 | 1 | 144 |
| historical | J1 | 226 | 0 | 2 | 1 | 489 | 8 | 2 | 174 |
| historical | J2 | 226 | 0 | 2 | 1 | 495 | 8 | 2 | 182 |
| fresh | B1 | 204 | 2 | 5 | 1 | 549 | 5 | 0 | 90 |
| fresh | B2 | 204 | 2 | 5 | 1 | 549 | 5 | 0 | 90 |
| fresh | J1 | 211 | 2 | 5 | 1 | 526 | 7 | 0 | 187 |
| fresh | J2 | 211 | 2 | 5 | 1 | 528 | 7 | 0 | 191 |

### 2.4 Reading it

- B1 and B2 added one strict recovery (227 vs 226/241) and two
  at 75% coverage (202 vs 200/241) in the V10.1 cohort. They
  gained three strict and one high-coverage recovery in the V11.1
  cohort, while SP strict dropped by two.
- J1 and J2 added two strict recoveries in the V10.1 cohort, with
  a loss of one at 75% coverage. In the V11.1 cohort, their
  anatomy-macro strict difference versus J0 was +1.5 percentage
  points, with a 95% paired bootstrap interval from 0.0 to +4.4.
  Both cohorts are exposed; these intervals do not support claiming
  consistent superiority.
- Same-class and semantic-aware pairs have identical strict and
  high-coverage counts in both cohorts. B2 made no class edits.
  J2 changed nine points in the V10.1 cohort and six in the V11.1
  cohort. All changed between TP and SP, with no qualified reference
  for any of them and no demonstrated correct SAP correction.
  Its V11.1 SAP semantic precision and recall remained 70.2% and
  91.0%, respectively, exactly as in J0.
- J2's V11.1 per-part strict results were TP 103/112 (92.0%),
  SAP 64/72 (88.9%), and SP 49/55 (89.1%). SP fragmented count
  stayed at one and same-part merges stayed at two. The extra pure
  duplicates and decline in largest-cluster coverage from 87.3%
  to 86.9% show a grouping cost despite unchanged SP recall.
- On the V11.1 cohort J2 kept 211 of 213 prior strict
  recoveries, gained five SAP matches and lost two TP matches. For
  example, J2 recovered three pre-existing qualified SAP identities
  on s0727 and lost L3 right TP on s1233 and L1 left TP on s1372.
  B2 gained five and lost two, including loss of L4 SP on s1233
  and s1395.
- The main source of edits was splitting, including 90 J2 splits
  on calibration and 279 on the V11.1 cohort. Weak or contradictory
  locally learned affinity subdivided large parts of the initial
  partition, including many clusters without enough qualified
  references to validate the edit. Under the frozen eligibility
  policy, qualified Other can discourage a merge but cannot be
  reclassified outside the target stream.
- The calibration Oracle demonstrates room for qualified semantic
  correction. Fitting included very few verified SAP–SP
  contaminations and very few nearby distinct SAP boundaries, and
  the actor never met its class-change evidence requirement for an
  SAP move. The experiment therefore does not establish the value
  of a more permissive policy. The selection stays fixed and no
  additional campaign was started.

### 2.5 Files

| File | Contents |
|---|---|
| `B0/affinity.npz`, `J0/affinity.npz` | Calibrated logistic weights and feature scaling |
| `*/affinity.json` | Training loss, sampled strata and fitting-only calibration |
| `selection.json` | Frozen settings, source hashes and per-arm advancement guards |
| `{historical,fresh}-predictions.json` | Per-anatomy frozen actor prediction and graph hashes |
| `{training,calibration,historical,fresh}.json` | Exact metrics, semantic correction matrices and operation outcomes |
| `*/*/*-operations.json` | Objective reductions, affected regions and supporting affinities |

## 3. Release — are the final measured predictions inspectable?

`stage1_landmark_v112_review` exports actor and evaluator views and
numerical maps using the indexed V11.1 review infrastructure.

**Criterion.** Show all seven final actor arms on all 28 calibration
and retrospective anatomies, with exact-index exports, distinct actor
and evaluator payloads and native Chromium WebGL verification.

### 3.1 Method

- Open the indexed case page and choose a method, anatomical part or
  instance. Inspect semantic and instance edits separately. Choose an
  accepted operation to see supporting graph edges, affinity,
  objective reduction and class evidence. The evaluator adds
  qualified correction outcomes.
- Preserve unassigned measurements and export both the refined and
  original class and cluster arrays in NPZ. Verify XYZ, vertex
  indices and memberships in NPZ, CSV and PLY. Viewer positions use
  the inherited 0.1 mm display grid.
- Run Chromium WebGL checks for a representative case from each
  cohort. Include per-file SHA-256 and ZIP member integrity checks.

### 3.2 Setup

```bash
browser="$project/artifacts/stage1-model-b-v7-20261205/browser_runtime"
sbatch "$job" "$runtime" "$data" "$previous" "$out" review "$browser"
# On a compute node, with the experiment checkout as the working directory.
python3 experiments/multi_anatomy/stage1_model_b_v11_2/package_review.py "$out"
(cd "$out" && sha256sum -c MODEL_B_V11_2_REVIEW.zip.sha256)
```

### 3.3 Results

**Verdict.** Job 54531073 verified all seven arms on all 28 evaluation
anatomies. The 588 NPZ, CSV and PLY maps preserve 355,175 measured
XYZ rows and their original vertex indices across the 28 clouds.
All 204 Python tests passed. Native Chromium WebGL loaded and
verified both indexed views on s1206, s1405 and s0965, including
instance hiding, pan, zoom, rotation, operation evidence and
side-by-side comparison. The review archive verifies its numerical
and viewer hashes, actor/evaluator isolation, SHA-256 inventory and
ZIP member integrity.

### 3.4 Reading it

- The actor review contains measured geometry and model outputs.
  Qualified identities and correct or incorrect reassignment
  overlays appear in the evaluator view.
- Phase 1 remains open. Both retrospective cohorts are exposed and
  do not provide fresh independent confirmation.

### 3.5 Files

| File | Contents |
|---|---|
| `review/index_actor.html`, `review/index.html` | Indexed per-anatomy WebGL pages |
| `review/review_manifest.json` | Exact-index and page verification |
| `MODEL_B_V11_2_REVIEW.zip` | Full review bundle under the output root |

```powershell
scp "vinhnguyen1@hpg.rc.ufl.edu:/blue/lampotan/share/vinhnguyen1/cssalt-sonogym/artifacts/stage1-model-b-v11-2-20261207/MODEL_B_V11_2_REVIEW.zip" "$env:USERPROFILE\Downloads\MODEL_B_V11_2_REVIEW.zip"
```
