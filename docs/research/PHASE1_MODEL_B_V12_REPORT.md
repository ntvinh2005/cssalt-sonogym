# Model B V12 — Hard Example Learning and Anatomical Clustering Finalization

V12 measures whether out-of-fold natural errors and conservative edits
improve measured anatomical instance recovery. It uses source-guided fitting acquisitions and a matched training
budget to isolate the effect of D16-Hard.

## Result

**Retain archived G0 as the anatomical clustering reference.** No
new candidate passed the locked calibration guards. The independent
confirmation cohort stayed unopened and anatomical clustering is
not ready to freeze for vertebral counting.

The campaign completed four joint out-of-fold runs, acquired and
qualified the targeted pilot, and trained matched J-Control and
J-Hard checkpoints. On the twelve previously exposed anatomies,
targeted affinity with the original graph policy (R2) recovered
217/239 structures strictly versus 216/239 with natural affinity
(R1) and 213/239 with unrefined J0. The single additional R2 success
was SAP. The stricter preservation policy suppressed most splits
and retained the original J0 strict count.

J-Hard obtained 211/239 strict matches and 198/239 at 75% coverage
versus J-Control's 213/239 and 197/239. J-Hard improved SP to 51/55
from 48/55, while TP and SAP declined from 106/112 and 59/72 to
104/112 and 56/72. The combined JH-R arm produced no additional
strict or high-coverage match over J-Hard.

## 1. Cohorts and hard relationships — does the graph receive realistic errors?

`stage1_landmark_v12_train` freezes the roles and trains four joint models.
`stage1_landmark_v12_data` constructs and audits measured graph supervision.

**Criterion.** All eight additional fitting anatomies must be scored by
a joint checkpoint that excluded the anatomy from initialization and
fitting. Hold the original G0/V8 definitions fixed and count anatomy
identity groups rather than edges. Collection goals are at least 20
SAP–SP contaminations, 20 nearby distinct SAP pairs, and twice the
useful disconnected SAP coverage, across multiple anatomies.

### 1.1 Method

- Freeze the 16 D16-Core fitting anatomies, 12 prior V10.1 cases for
  D12-Graph, four calibration cases and 12 prior V11.1 retrospective
  cases. D12-Graph does not enter any upstream joint-training fold.
  The 11 protected IDs appear only in the authorization check.
- Keep the original eight fitting cases in each fold, and exclude two
  of the additional eight in the archived D16 order. Train on 14 cases
  from independently verified R2 and M1 weights with V11 settings,
  seed 61 and 36 epochs. Run frozen G0 on each excluded case.
- Count qualified target-instance positives and negatives, owner-only
  negatives, target–Other negatives and disjoint 4 mm fragments with
  exact measured vertex indices. Use the V11.2 same/cross-class
  graph and 8 mm nearby boundary criterion. Deduplicate by anatomy
  and named reference identity or identity pair.
- Replay archived actor memberships and score through the unchanged
  V8 evaluator. For the D16 J0 error diagnosis, record every qualified
  wrong vertex and the failed proposal conditions. The blocker counts
  overlap. Review the partial-reference Oracles separately.

### 1.2 Setup

| Item | Setting |
|---|---|
| Base commit | `fd4a8edf3826b9598ee5ad469f4bf45078cc7dce` |
| V10.1 dataset | `/blue/lampotan/share/vinhnguyen1/cssalt-sonogym/artifacts/stage1-model-b-v10-1-20261207` |
| V11.1 actor inputs | `/blue/lampotan/share/vinhnguyen1/cssalt-sonogym/artifacts/stage1-model-b-v11-1-20261207` |
| V11.2 graph inputs | `/blue/lampotan/share/vinhnguyen1/cssalt-sonogym/artifacts/stage1-model-b-v11-2-20261207` |
| V12 outputs | `/blue/lampotan/share/vinhnguyen1/cssalt-sonogym/artifacts/stage1-model-b-v12-20261207` |
| Roles and checkpoint SHA-256 | `roles.json`, job 54534181 |
| Four OOF folds | Job 54534193, 504 updates per fold |
| Archived and OOF hard-error mining | Jobs 54535034 and 54534720 |

```bash
project=/blue/lampotan/share/vinhnguyen1/cssalt-sonogym
runtime="${project}-runtime"
data="$project/artifacts/stage1-model-b-v10-1-20261207"
previous="$project/artifacts/stage1-model-b-v11-1-20261207"
refinement="$project/artifacts/stage1-model-b-v11-2-20261207"
out="$project/artifacts/stage1-model-b-v12-20261207"
sbatch --time=00:22:00 --mem=2304M --output="$out/fold-%j.log" \
  hpg/jobs/stage1_landmark_v12_train.sbatch "$runtime" fold-loop "$data" "$previous" "$refinement" "$out"
for tier in core fold graph; do
  sbatch hpg/jobs/stage1_landmark_v12_data.sbatch "$runtime" "$tier" "$data" "$previous" "$refinement" "$out"
done
```

The job dependency and concurrency settings are in the reproduction
recipe. The CPU QoS has no GPU allowance. All GPU jobs in this study
use the alternative enrolled QoS of the same project account.

### 1.3 Results

**Verdict.** Out-of-fold prediction broadens natural error examples.
Nearby different-SAP boundaries remain sparse.

| Relationship | Same eight on in-sample J0 | Same eight out of fold | D12-Graph | Graph-Hard natural total |
|---|---:|---:|---:|---:|
| SAP–SP contamination | 2 | 6 | 12 | 18 |
| Nearby distinct SAP | 2 | 2 | 3 | 5 |
| Same instance across predicted classes | 18 | 62 | 62 | 124 |
| Disconnected SAP | 24 | 24 | 31 | 55 |
| SAP–Other contamination | 63 | 73 | 94 | 167 |
| Nearby distinct SP | 20 | 20 | 33 | 53 |
| Disconnected SP | 31 | 31 | 46 | 77 |

The six out-of-fold SAP–SP contaminations came from four anatomies.
Together with D12-Graph, the 18 contamination pairs span nine
anatomies. The five nearby distinct SAP pairs span five anatomies.
The full in-sample D16 archived graph has five SAP–SP, three nearby
SAP and 47 disconnected SAP groups. These group inventories do not
equate additional opportunities of geometry with model errors.

| Archived J0 fitting diagnostic | Qualified vertices |
|---|---:|
| Semantic errors audited | 17,399 |
| No Other destination | 16,919 |
| Missing target eligibility | 5,520 |
| Protected Sacrum | 340 |
| Affinity or veto failed | 50 |
| Original alternative probability too low | 15 |
| Candidate satisfying all archived constraints | 0 |

### 1.4 Reading it

- The measured positions and anatomical references are identical in
  the matched eight-case comparison. Changes in the opportunity
  counts reflect model predictions and G0 routing.
- Out-of-fold prediction added many verified opportunities for
  restoring cross-predicted-class fragments. It added no nearby SAP
  boundary to the identical eight anatomical sources.
- The absence of an Other destination dominates the archived error
  audit. It can coexist with other blocks and is distinct from a
  target-to-target SAP correction.
- The frozen cache audit found five unused compatible sources after
  removing all V11.1 staged sources, previously used roles and
  protected cases. These cases remain metadata-only in this study.

### 1.5 Files

| File | Contents |
|---|---|
| `roles.json` | Roles, folds, original checkpoint paths and SHA-256 values |
| `joint/fold-*/prediction.json` | Actor output indices, checkpoint and anatomy exclusion receipts |
| `graph_data/{core,fold,graph}/*.json` | Qualified hard relationships and candidate blockers |

## 2. Targeted acquisition — how many scarce relationships did it add?

`stage1_landmark_v12_acquire` stages localized SonoGym sweeps from
the original processed anatomy packages and pinned CT subregions.

**Criterion.** Acquire valid synchronized ultrasound, reconstruct
through frozen Model A, apply unchanged reference qualification and
review source-only patches before counting new hard relationships.

### 2.1 Method

- Stage six principal fitting anatomies with the pinned lumbar source atlas.
  Plan SAP–SP, neighboring SAP, SAP–IAP/lamina and partial-fragment
  footprints by native source geometry, without reading calibration
  or retrospective errors. Keep the home preflight unchanged.
- Preserve simulator and echo physics. The targeted raster uses
  12–15 mm lateral half-width, 24–30 mm longitudinal half-width,
  3 or 6 mm lane spacing, 2 or 3 mm sampling, alternate scan
  direction, and alternating ±7.5° view angle.
- Require original ray, frame, column and conflict checks. Use
  source-only ultrasound/CT panels for uncertainty review. Compare
  identity group yield against the same anatomy's original scans.

### 2.2 Setup

```bash
sbatch --mem=6G --output="$out/target-%j.log" hpg/jobs/stage1_landmark_v12_target.sbatch "$project" "$data" "$out" pilot
sbatch hpg/jobs/stage1_landmark_v12_data.sbatch "$runtime" qualify "$data" "$previous" "$refinement" "$out"
```

### 2.3 Results

All six principal fitting acquisitions completed. Exact source and
training receipts are in `with-target/`. The pilot produced 1,011
valid raster frames, 136,003 raw Model A returns and 20,398 fused
measured vertices. Every case preserved raw-to-fused correspondence
and exact original indices. Five views met the scene-admission
criterion and contributed 2,810 qualified target-instance and 3,197
qualified Other points. The s0513 view remained in the acquisition
inventory. It lacked qualified support across two target parts.

| Fitting anatomy | Source-guided priority | Planned poses | Valid raster frames | Fused vertices | Admitted |
| --- | --- | --- | --- | --- | --- |
| s1374 | SAP–SP interface | 187 | 187 | 3,324 | Yes |
| s0703 | Neighboring SAP instances | 150 | 145 | 3,417 | Yes |
| s0812 | SAP–Other interface | 187 | 187 | 4,329 | Yes |
| s0513 | Partial same-instance support | 125 | 111 | 2,665 | No |
| s1364 | Mixed difficult scene | 231 | 231 | 4,325 | Yes |
| s0519 | Neighboring SAP instances | 150 | 150 | 2,338 | Yes |

The natural-data snapshot was frozen while the 6 GiB GPU request
waited on an aggregate memory limit. Capture was then split from
CPU reference generation. Five acquisitions used 4,480 MiB, and
s0812 used 4,608 MiB with a measured process peak of 4.27 GiB.
All used one L4 and two CPU cores per GPU job. The unused 6 GiB
fallback was canceled after all six measured sessions were sealed.
No acquisition parameters or reference definitions were changed
for the memory reduction.

Source-based review examined 43 prediction-blinded CT and B-mode
patches across the six cases. No annotation was promoted from
unresolved. Sampled SAP/IAP interfaces remained unqualified, and
s0812's sampled SP/lamina interface supplied one qualified point
without a two-sided relationship. These remain simulator-supported
references.

| Deduplicated relationship | Natural | Natural and targeted | New groups |
| --- | ---: | ---: | ---: |
| SAP–SP contamination in G0 | 18 | 19 | 1 |
| Nearby distinct SAP | 5 | 5 | 0 |
| Disconnected SAP | 55 | 56 | 1 |
| Other in SAP-predicted groups | 167 | 175 | 8 |
| Same instance across predicted classes | 124 | 136 | 12 |
| Nearby distinct SP | 53 | 53 | 0 |
| Disconnected SP | 77 | 77 | 0 |

### 2.4 Reading it

The additional SAP–SP pair was observed in s1374. Other in
SAP-predicted groups is a routing category. It can include a
misclassified qualified TP or SP paired with Other. The subset
paired with a qualified SAP identity stayed at 131 groups. Nearby
SAP support stayed at five independent boundaries across five
anatomies. The existing scans and first targeted batch therefore
left the hardest separation evidence sparse. The added scans
expanded same-instance examples across predicted classes without
adding independent subjects to D16.

A preplanned fitting-only extension acquired s0358 and s1123 with
312 valid raster frames and 5,502 measured vertices. Both views
met scene admission and supplied 743 qualified target-instance
points and 625 qualified Other points. Their out-of-fold graph
audit added four SAP–SP pairs, all from s0358, two neighboring SP
boundaries, two disconnected SP identities, and four cross-class
fragment groups. It added no nearby different-SAP pair and no
disconnected SAP identity. Including this separate measurement
brings available SAP–SP groups to 23 across nine anatomies. It
leaves the scarce nearby
SAP subset at five and falls short of the dispersed support goal.
The extension is released as a fitting-data diagnostic. The matched checkpoints and calibration selection stayed sealed.

### 2.5 Files

| File | Contents |
|---|---|
| `extension_receipt.json` | Separate fitting-only extension with measured source and relationship audit |
| `target/cases/*/target_plan.json` | Sealed source priority, region and angle |
| `target/cases/*/raster.json` | Exact target trajectory settings |
| `D16-Hard.json` | Qualified target views admitted to the joint training loop |
| `acquisition_inventory.json`, `target_panel_review.json` | Completed scans, lower-memory execution, admitted measured views and prediction-blinded review |

## 3. Affinity and refinement — do hard examples and conservative edits improve clustering?

`stage1_landmark_v12_run` fits compact models, freezes the calibration
decision, and tests actual final G0/graph assignments.

**Criterion.** Preserve TP and overall high-coverage recovery, improve
SAP or SP, preserve SP grouping and obey the V11.2 merge, fragment,
duplicate and unsupported-count guards. Evaluate 90% strict recall
per class separately. Reserve fresh confirmation for the candidate
that passes calibration.

### 3.1 Method

- The upstream controls share V11's 36 epochs, seed 61, architecture
  and optimizer budget. For each available qualified target view,
  J-Hard substitutes the anatomy's original view in alternate
  epochs. J-Control and J-Hard each retain 576 updates.
- Fit logistic affinity with the V11.2 measured features, edge draw
  counts and regularization. Fitting groups are anatomy-disjoint
  for probability calibration. Fit a separate four-label
  multinomial correction head for TP, SAP, SP and supported Other.
  Verify class-change reliability separately from instance affinity.
- Compare R1 and R2 using the archived graph policy on natural and
  combined supervision. R3 constrains edits using measured child
  support, internal cohesion and at least three disjoint cut
  relationships at low affinity. Limit the optimizer to 12 edits
  and at most two discoveries or splits. Keep the initial cluster
  partition when evidence is insufficient.
- R4 uses the correction head in addition to the R3 safeguards.
  The alternative requires probability at least 0.90, margin
  0.50, a three-vertex patch, positive local destination evidence
  and objective reduction. R5 enables Other at probability at
  least 0.98 along with internal contradiction and measured-neighbor support.
  The principal experiment protects Sacrum and never admits excluded
  vertices.
- Lock fitting hashes and the full calibration decision before
  scoring the retrospective actor arrays. Use V8 one-to-one
  matching at purity 85%, coverage 50% and coverage 75%.
  Calculate 10,000 paired anatomy resamples using the V11.2 rule.

### 3.2 Setup

```bash
sbatch --mem=2304M hpg/jobs/stage1_landmark_v12_train.sbatch "$runtime" JC "$data" "$previous" "$refinement" "$out"
for phase in heads select retrospective; do
  sbatch hpg/jobs/stage1_landmark_v12_cpu.sbatch "$runtime" "$phase" "$data" "$previous" "$refinement" "$out"
done
```

See the dependency chain and exact executable paths in
`experiments/multi_anatomy/stage1_model_b_v12/REPRODUCE.md`.

### 3.3 Results

| Cohort | Arm | Strict micro | Strict macro | At 75% | Unassigned vertices |
| --- | --- | --- | --- | --- | --- |
| calibration | A0 | 78/84 (92.9%) | 92.6% | 69/84 (82.1%) | 29776 |
| calibration | B0 | 80/84 (95.2%) | 95.1% | 73/84 (86.9%) | 28683 |
| calibration | J0 | 83/84 (98.8%) | 98.8% | 77/84 (91.7%) | 29209 |
| calibration | R0 | 83/84 (98.8%) | 98.8% | 77/84 (91.7%) | 29154 |
| calibration | R1 | 83/84 (98.8%) | 98.8% | 79/84 (94.0%) | 29165 |
| calibration | R2 | 83/84 (98.8%) | 98.8% | 79/84 (94.0%) | 29161 |
| calibration | R3 | 83/84 (98.8%) | 98.8% | 77/84 (91.7%) | 29196 |
| calibration | R4 | 83/84 (98.8%) | 98.8% | 77/84 (91.7%) | 29196 |
| calibration | R5 | 83/84 (98.8%) | 98.8% | 77/84 (91.7%) | 29274 |
| calibration | JC | 82/84 (97.6%) | 97.6% | 75/84 (89.3%) | 28608 |
| calibration | JH | 79/84 (94.0%) | 93.9% | 74/84 (88.1%) | 28172 |
| calibration | JH-R | 79/84 (94.0%) | 93.9% | 74/84 (88.1%) | 28151 |
| retrospective | A0 | 196/239 (82.0%) | 81.5% | 179/239 (74.9%) | 88225 |
| retrospective | B0 | 206/239 (86.2%) | 85.2% | 189/239 (79.1%) | 85974 |
| retrospective | J0 | 213/239 (89.1%) | 88.0% | 197/239 (82.4%) | 88322 |
| retrospective | JC | 213/239 (89.1%) | 88.1% | 197/239 (82.4%) | 86393 |
| retrospective | JH | 211/239 (88.3%) | 87.6% | 198/239 (82.8%) | 84985 |
| retrospective | JH-R | 211/239 (88.3%) | 87.6% | 198/239 (82.8%) | 84921 |
| retrospective | R0 | 216/239 (90.4%) | 89.5% | 199/239 (83.3%) | 88144 |
| retrospective | R1 | 216/239 (90.4%) | 89.3% | 199/239 (83.3%) | 88154 |
| retrospective | R2 | 217/239 (90.8%) | 89.8% | 200/239 (83.7%) | 88147 |
| retrospective | R3 | 213/239 (89.1%) | 88.0% | 196/239 (82.0%) | 88272 |
| retrospective | R4 | 213/239 (89.1%) | 88.0% | 196/239 (82.0%) | 88278 |
| retrospective | R5 | 213/239 (89.1%) | 88.0% | 197/239 (82.4%) | 88447 |

#### Per-class outcome

| Cohort | Part | Arm | Strict micro | Strict macro | At 75% | Largest cluster coverage | Qualified purity | Fragmented | Same-part merges | Cross-semantic merges | Pure duplicates | Unsupported | Neighbor separation | Disconnected consolidation |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| calibration | TP | A0 | 36/37 (97.3%) | 97.5% | 33/37 (89.2%) | 97.3% | 89.1% | 0 | 0 | 0 | 0 | 26 | 26/26 of 29 | 9/9 of 11 |
| calibration | TP | B0 | 36/37 (97.3%) | 96.9% | 34/37 (91.9%) | 98.2% | 89.8% | 1 | 0 | 0 | 0 | 28 | 27/27 of 29 | 8/9 of 11 |
| calibration | TP | J0 | 37/37 (100.0%) | 100.0% | 35/37 (94.6%) | 98.5% | 89.7% | 0 | 0 | 0 | 0 | 46 | 26/26 of 29 | 8/9 of 11 |
| calibration | TP | R0 | 37/37 (100.0%) | 100.0% | 35/37 (94.6%) | 98.5% | 89.8% | 0 | 0 | 0 | 0 | 84 | 26/26 of 29 | 8/9 of 11 |
| calibration | TP | R1 | 37/37 (100.0%) | 100.0% | 37/37 (100.0%) | 98.6% | 90.0% | 0 | 0 | 0 | 0 | 78 | 26/26 of 29 | 8/9 of 11 |
| calibration | TP | R2 | 37/37 (100.0%) | 100.0% | 37/37 (100.0%) | 98.6% | 90.0% | 0 | 0 | 0 | 0 | 79 | 26/26 of 29 | 8/9 of 11 |
| calibration | TP | R3 | 37/37 (100.0%) | 100.0% | 35/37 (94.6%) | 98.5% | 89.7% | 0 | 0 | 0 | 0 | 52 | 26/26 of 29 | 8/9 of 11 |
| calibration | TP | R4 | 37/37 (100.0%) | 100.0% | 35/37 (94.6%) | 98.5% | 89.7% | 0 | 0 | 0 | 0 | 52 | 26/26 of 29 | 8/9 of 11 |
| calibration | TP | R5 | 37/37 (100.0%) | 100.0% | 35/37 (94.6%) | 98.5% | 89.7% | 0 | 0 | 0 | 0 | 52 | 26/26 of 29 | 8/9 of 11 |
| calibration | TP | JC | 37/37 (100.0%) | 100.0% | 34/37 (91.9%) | 98.3% | 90.0% | 0 | 0 | 0 | 1 | 51 | 25/25 of 29 | 8/9 of 11 |
| calibration | TP | JH | 37/37 (100.0%) | 100.0% | 34/37 (91.9%) | 98.4% | 89.7% | 0 | 0 | 0 | 0 | 35 | 28/28 of 29 | 9/10 of 11 |
| calibration | TP | JH-R | 37/37 (100.0%) | 100.0% | 34/37 (91.9%) | 98.4% | 89.7% | 0 | 0 | 0 | 0 | 38 | 28/28 of 29 | 9/10 of 11 |
| calibration | SAP | A0 | 25/27 (92.6%) | 92.7% | 24/27 (88.9%) | 88.9% | 94.3% | 0 | 0 | 0 | 0 | 14 | 16/16 of 19 | 10/11 of 13 |
| calibration | SAP | B0 | 26/27 (96.3%) | 95.8% | 24/27 (88.9%) | 90.5% | 96.9% | 0 | 0 | 0 | 0 | 18 | 17/17 of 19 | 11/12 of 13 |
| calibration | SAP | J0 | 26/27 (96.3%) | 95.8% | 24/27 (88.9%) | 92.6% | 93.9% | 0 | 0 | 1 | 0 | 19 | 17/17 of 19 | 11/12 of 13 |
| calibration | SAP | R0 | 26/27 (96.3%) | 95.8% | 24/27 (88.9%) | 92.6% | 93.7% | 0 | 0 | 1 | 0 | 47 | 17/17 of 19 | 11/12 of 13 |
| calibration | SAP | R1 | 26/27 (96.3%) | 95.8% | 24/27 (88.9%) | 92.6% | 94.9% | 0 | 0 | 1 | 0 | 47 | 17/17 of 19 | 11/12 of 13 |
| calibration | SAP | R2 | 26/27 (96.3%) | 95.8% | 24/27 (88.9%) | 92.6% | 94.9% | 0 | 0 | 1 | 0 | 46 | 17/17 of 19 | 11/12 of 13 |
| calibration | SAP | R3 | 26/27 (96.3%) | 95.8% | 24/27 (88.9%) | 92.6% | 93.3% | 0 | 0 | 1 | 0 | 19 | 17/17 of 19 | 11/12 of 13 |
| calibration | SAP | R4 | 26/27 (96.3%) | 95.8% | 24/27 (88.9%) | 92.6% | 93.3% | 0 | 0 | 1 | 0 | 19 | 17/17 of 19 | 11/12 of 13 |
| calibration | SAP | R5 | 26/27 (96.3%) | 95.8% | 24/27 (88.9%) | 92.6% | 93.3% | 0 | 0 | 1 | 0 | 19 | 17/17 of 19 | 11/12 of 13 |
| calibration | SAP | JC | 26/27 (96.3%) | 95.8% | 24/27 (88.9%) | 93.3% | 97.4% | 0 | 0 | 0 | 0 | 21 | 16/16 of 19 | 11/12 of 13 |
| calibration | SAP | JH | 24/27 (88.9%) | 89.6% | 23/27 (85.2%) | 91.2% | 96.7% | 0 | 0 | 1 | 0 | 18 | 17/17 of 19 | 11/12 of 13 |
| calibration | SAP | JH-R | 24/27 (88.9%) | 89.6% | 23/27 (85.2%) | 91.2% | 96.7% | 0 | 0 | 1 | 0 | 18 | 17/17 of 19 | 11/12 of 13 |
| calibration | SP | A0 | 17/20 (85.0%) | 85.0% | 12/20 (60.0%) | 80.9% | 90.1% | 8 | 3 | 1 | 4 | 62 | 9/14 of 16 | 13/17 of 17 |
| calibration | SP | B0 | 18/20 (90.0%) | 90.0% | 15/20 (75.0%) | 87.8% | 91.2% | 4 | 2 | 0 | 2 | 31 | 8/14 of 16 | 14/16 of 17 |
| calibration | SP | J0 | 20/20 (100.0%) | 100.0% | 18/20 (90.0%) | 92.3% | 98.6% | 2 | 0 | 0 | 1 | 46 | 10/15 of 16 | 16/16 of 17 |
| calibration | SP | R0 | 20/20 (100.0%) | 100.0% | 18/20 (90.0%) | 92.2% | 98.9% | 1 | 0 | 0 | 2 | 70 | 10/15 of 16 | 16/16 of 17 |
| calibration | SP | R1 | 20/20 (100.0%) | 100.0% | 18/20 (90.0%) | 92.2% | 98.5% | 1 | 0 | 0 | 2 | 67 | 10/15 of 16 | 16/16 of 17 |
| calibration | SP | R2 | 20/20 (100.0%) | 100.0% | 18/20 (90.0%) | 92.2% | 98.5% | 1 | 0 | 0 | 2 | 69 | 10/15 of 16 | 16/16 of 17 |
| calibration | SP | R3 | 20/20 (100.0%) | 100.0% | 18/20 (90.0%) | 92.3% | 98.6% | 2 | 0 | 0 | 1 | 48 | 10/15 of 16 | 16/16 of 17 |
| calibration | SP | R4 | 20/20 (100.0%) | 100.0% | 18/20 (90.0%) | 92.3% | 98.6% | 2 | 0 | 0 | 1 | 48 | 10/15 of 16 | 16/16 of 17 |
| calibration | SP | R5 | 20/20 (100.0%) | 100.0% | 18/20 (90.0%) | 92.3% | 98.6% | 2 | 0 | 0 | 1 | 48 | 10/15 of 16 | 16/16 of 17 |
| calibration | SP | JC | 19/20 (95.0%) | 95.0% | 17/20 (85.0%) | 91.9% | 94.8% | 2 | 0 | 0 | 3 | 40 | 10/13 of 16 | 17/17 of 17 |
| calibration | SP | JH | 18/20 (90.0%) | 90.0% | 17/20 (85.0%) | 93.5% | 87.4% | 2 | 3 | 1 | 2 | 57 | 11/15 of 16 | 15/17 of 17 |
| calibration | SP | JH-R | 18/20 (90.0%) | 90.0% | 17/20 (85.0%) | 93.8% | 87.6% | 2 | 3 | 1 | 2 | 62 | 11/15 of 16 | 15/17 of 17 |
| retrospective | TP | A0 | 97/112 (86.6%) | 86.2% | 93/112 (83.0%) | 91.6% | 86.8% | 0 | 5 | 0 | 1 | 88 | 68/70 of 87 | 47/51 of 58 |
| retrospective | TP | B0 | 102/112 (91.1%) | 90.2% | 98/112 (87.5%) | 93.1% | 90.2% | 0 | 2 | 0 | 0 | 106 | 80/81 of 87 | 50/53 of 58 |
| retrospective | TP | J0 | 105/112 (93.8%) | 93.1% | 94/112 (83.9%) | 92.7% | 90.1% | 0 | 1 | 2 | 0 | 134 | 74/75 of 87 | 49/52 of 58 |
| retrospective | TP | JC | 106/112 (94.6%) | 94.1% | 97/112 (86.6%) | 93.5% | 89.1% | 0 | 1 | 0 | 0 | 124 | 76/77 of 87 | 53/54 of 58 |
| retrospective | TP | JH | 104/112 (92.9%) | 92.5% | 96/112 (85.7%) | 92.5% | 89.8% | 1 | 1 | 0 | 0 | 98 | 78/80 of 87 | 51/54 of 58 |
| retrospective | TP | JH-R | 104/112 (92.9%) | 92.5% | 96/112 (85.7%) | 92.4% | 89.9% | 1 | 1 | 0 | 0 | 109 | 78/80 of 87 | 50/54 of 58 |
| retrospective | TP | R0 | 103/112 (92.0%) | 91.3% | 94/112 (83.9%) | 92.5% | 91.0% | 0 | 1 | 2 | 0 | 254 | 74/75 of 87 | 48/52 of 58 |
| retrospective | TP | R1 | 105/112 (93.8%) | 93.1% | 95/112 (84.8%) | 92.6% | 91.7% | 0 | 1 | 2 | 0 | 241 | 74/75 of 87 | 49/53 of 58 |
| retrospective | TP | R2 | 105/112 (93.8%) | 93.1% | 95/112 (84.8%) | 92.6% | 91.7% | 0 | 1 | 2 | 0 | 243 | 74/75 of 87 | 48/53 of 58 |
| retrospective | TP | R3 | 105/112 (93.8%) | 93.1% | 94/112 (83.9%) | 92.6% | 90.1% | 0 | 1 | 2 | 0 | 147 | 74/75 of 87 | 48/52 of 58 |
| retrospective | TP | R4 | 105/112 (93.8%) | 93.1% | 94/112 (83.9%) | 92.6% | 90.1% | 0 | 1 | 2 | 0 | 146 | 74/75 of 87 | 48/52 of 58 |
| retrospective | TP | R5 | 105/112 (93.8%) | 93.1% | 94/112 (83.9%) | 92.6% | 90.1% | 0 | 1 | 2 | 0 | 145 | 74/75 of 87 | 48/52 of 58 |
| retrospective | SAP | A0 | 58/72 (80.6%) | 80.0% | 51/72 (70.8%) | 84.9% | 87.5% | 0 | 2 | 5 | 0 | 78 | 38/39 of 43 | 26/32 of 37 |
| retrospective | SAP | B0 | 58/72 (80.6%) | 78.4% | 55/72 (76.4%) | 88.0% | 87.6% | 0 | 1 | 5 | 0 | 67 | 38/39 of 43 | 26/32 of 37 |
| retrospective | SAP | J0 | 59/72 (81.9%) | 79.6% | 58/72 (80.6%) | 89.6% | 86.2% | 0 | 1 | 5 | 0 | 78 | 37/38 of 43 | 27/34 of 37 |
| retrospective | SAP | JC | 59/72 (81.9%) | 80.6% | 55/72 (76.4%) | 89.8% | 85.1% | 0 | 1 | 5 | 0 | 69 | 37/39 of 43 | 28/34 of 37 |
| retrospective | SAP | JH | 56/72 (77.8%) | 77.0% | 55/72 (76.4%) | 89.9% | 85.2% | 0 | 0 | 5 | 0 | 78 | 37/38 of 43 | 28/33 of 37 |
| retrospective | SAP | JH-R | 56/72 (77.8%) | 77.0% | 55/72 (76.4%) | 89.9% | 85.2% | 0 | 0 | 5 | 0 | 78 | 37/38 of 43 | 28/33 of 37 |
| retrospective | SAP | R0 | 64/72 (88.9%) | 88.2% | 60/72 (83.3%) | 89.5% | 86.6% | 0 | 1 | 6 | 0 | 158 | 37/38 of 43 | 26/33 of 37 |
| retrospective | SAP | R1 | 62/72 (86.1%) | 84.8% | 59/72 (81.9%) | 89.5% | 87.1% | 0 | 1 | 5 | 0 | 151 | 37/38 of 43 | 27/34 of 37 |
| retrospective | SAP | R2 | 63/72 (87.5%) | 86.2% | 60/72 (83.3%) | 89.5% | 88.3% | 0 | 1 | 5 | 0 | 151 | 37/38 of 43 | 27/34 of 37 |
| retrospective | SAP | R3 | 59/72 (81.9%) | 79.6% | 58/72 (80.6%) | 89.6% | 86.2% | 0 | 1 | 5 | 0 | 79 | 37/38 of 43 | 27/34 of 37 |
| retrospective | SAP | R4 | 59/72 (81.9%) | 79.6% | 58/72 (80.6%) | 89.6% | 86.2% | 0 | 1 | 5 | 0 | 79 | 37/38 of 43 | 27/34 of 37 |
| retrospective | SAP | R5 | 59/72 (81.9%) | 79.6% | 58/72 (80.6%) | 89.6% | 86.2% | 0 | 1 | 5 | 0 | 79 | 37/38 of 43 | 27/34 of 37 |
| retrospective | SP | A0 | 41/55 (74.5%) | 76.2% | 35/55 (63.6%) | 80.1% | 81.1% | 12 | 8 | 1 | 4 | 226 | 16/35 of 43 | 34/42 of 48 |
| retrospective | SP | B0 | 46/55 (83.6%) | 84.6% | 36/55 (65.5%) | 85.5% | 79.6% | 9 | 4 | 1 | 3 | 137 | 24/40 of 43 | 38/44 of 48 |
| retrospective | SP | J0 | 49/55 (89.1%) | 90.0% | 45/55 (81.8%) | 87.3% | 89.4% | 1 | 2 | 0 | 2 | 153 | 30/39 of 43 | 42/43 of 48 |
| retrospective | SP | JC | 48/55 (87.3%) | 87.9% | 45/55 (81.8%) | 90.0% | 81.7% | 1 | 3 | 0 | 1 | 140 | 29/39 of 43 | 43/46 of 48 |
| retrospective | SP | JH | 51/55 (92.7%) | 93.3% | 47/55 (85.5%) | 91.0% | 76.8% | 3 | 2 | 0 | 2 | 206 | 30/40 of 43 | 44/46 of 48 |
| retrospective | SP | JH-R | 51/55 (92.7%) | 93.3% | 47/55 (85.5%) | 91.2% | 76.5% | 3 | 2 | 0 | 1 | 219 | 32/42 of 43 | 44/46 of 48 |
| retrospective | SP | R0 | 49/55 (89.1%) | 90.0% | 45/55 (81.8%) | 86.9% | 90.4% | 1 | 2 | 0 | 4 | 229 | 30/41 of 43 | 42/43 of 48 |
| retrospective | SP | R1 | 49/55 (89.1%) | 90.0% | 45/55 (81.8%) | 87.2% | 90.4% | 1 | 2 | 0 | 4 | 229 | 30/41 of 43 | 42/43 of 48 |
| retrospective | SP | R2 | 49/55 (89.1%) | 90.0% | 45/55 (81.8%) | 87.2% | 90.4% | 1 | 2 | 0 | 4 | 230 | 30/41 of 43 | 42/43 of 48 |
| retrospective | SP | R3 | 49/55 (89.1%) | 90.0% | 44/55 (80.0%) | 87.4% | 89.4% | 2 | 2 | 0 | 1 | 163 | 30/41 of 43 | 42/43 of 48 |
| retrospective | SP | R4 | 49/55 (89.1%) | 90.0% | 44/55 (80.0%) | 87.6% | 89.2% | 2 | 3 | 0 | 1 | 162 | 30/41 of 43 | 42/43 of 48 |
| retrospective | SP | R5 | 49/55 (89.1%) | 90.0% | 45/55 (81.8%) | 87.6% | 89.2% | 1 | 3 | 0 | 1 | 161 | 30/40 of 43 | 42/43 of 48 |

#### Anatomy-level strict recovery

| Cohort | Anatomy | Eligible TP / SAP / SP | A0 | B0 | J0 | R0 | R1 | R2 | R3 | R4 | R5 | JC | JH | JH-R |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| calibration | s0885 | 10 / 5 / 5 | 19 | 20 | 20 | 20 | 20 | 20 | 20 | 20 | 20 | 20 | 20 | 20 |
| calibration | s0915 | 8 / 8 / 5 | 19 | 19 | 21 | 21 | 21 | 21 | 21 | 21 | 21 | 20 | 18 | 18 |
| calibration | s0928 | 9 / 6 / 5 | 17 | 18 | 19 | 19 | 19 | 19 | 19 | 19 | 19 | 19 | 18 | 18 |
| calibration | s1206 | 10 / 8 / 5 | 23 | 23 | 23 | 23 | 23 | 23 | 23 | 23 | 23 | 23 | 23 | 23 |
| retrospective | s0344 | 10 / 8 / 5 | 20 | 22 | 23 | 23 | 23 | 23 | 23 | 23 | 23 | 23 | 23 | 23 |
| retrospective | s0727 | 8 / 4 / 5 | 8 | 9 | 9 | 12 | 11 | 11 | 9 | 9 | 9 | 9 | 12 | 12 |
| retrospective | s0912 | 10 / 6 / 5 | 21 | 21 | 21 | 21 | 21 | 21 | 21 | 21 | 21 | 21 | 21 | 21 |
| retrospective | s0963 | 10 / 5 / 5 | 13 | 17 | 20 | 20 | 20 | 20 | 20 | 20 | 20 | 20 | 20 | 20 |
| retrospective | s0965 | 10 / 7 / 5 | 20 | 21 | 22 | 22 | 22 | 22 | 22 | 22 | 22 | 22 | 19 | 19 |
| retrospective | s1233 | 10 / 8 / 5 | 16 | 20 | 21 | 21 | 22 | 22 | 21 | 21 | 21 | 20 | 19 | 19 |
| retrospective | s1287 | 9 / 7 / 1 | 15 | 15 | 15 | 15 | 15 | 15 | 15 | 15 | 15 | 15 | 15 | 15 |
| retrospective | s1372 | 9 / 6 / 4 | 11 | 11 | 14 | 14 | 14 | 15 | 14 | 14 | 14 | 13 | 12 | 12 |
| retrospective | s1383 | 9 / 7 / 5 | 20 | 20 | 20 | 20 | 20 | 20 | 20 | 20 | 20 | 20 | 20 | 20 |
| retrospective | s1387 | 9 / 6 / 5 | 19 | 19 | 19 | 19 | 19 | 19 | 19 | 19 | 19 | 19 | 19 | 19 |
| retrospective | s1395 | 8 / 4 / 5 | 14 | 12 | 11 | 11 | 11 | 11 | 11 | 11 | 11 | 12 | 12 | 12 |
| retrospective | s1404 | 10 / 4 / 5 | 19 | 19 | 18 | 18 | 18 | 18 | 18 | 18 | 18 | 19 | 19 | 19 |

#### Paired anatomy-macro differences

| Cohort | Contrast | Strict difference, pp | 95% interval | At 75% difference, pp | 95% interval |
| --- | --- | --- | --- | --- | --- |
| calibration | R1-J0 | +0.0 | +0.0 to +0.0 | +2.5 | +0.0 to +5.0 |
| calibration | R2-R1 | +0.0 | +0.0 to +0.0 | +0.0 | +0.0 to +0.0 |
| calibration | R3-R1 | +0.0 | +0.0 to +0.0 | -2.5 | -5.0 to +0.0 |
| calibration | R3-R2 | +0.0 | +0.0 to +0.0 | -2.5 | -5.0 to +0.0 |
| calibration | R4-R3 | +0.0 | +0.0 to +0.0 | +0.0 | +0.0 to +0.0 |
| calibration | R5-R4 | +0.0 | +0.0 to +0.0 | +0.0 | +0.0 to +0.0 |
| calibration | R5-A0 | +6.1 | +2.4 to +9.8 | +9.6 | +4.7 to +15.5 |
| calibration | R5-J0 | +0.0 | +0.0 to +0.0 | +0.0 | +0.0 to +0.0 |
| calibration | JH-JC | -3.6 | -7.3 to +0.0 | -1.2 | -3.6 to +0.0 |
| calibration | JH-J0 | -4.8 | -10.7 to +0.0 | -3.5 | -14.3 to +3.8 |
| calibration | JH-R-JH | +0.0 | +0.0 to +0.0 | +0.0 | +0.0 to +0.0 |
| calibration | JH-R-A0 | +1.3 | -2.4 to +5.0 | +6.1 | +2.2 to +10.0 |
| retrospective | R1-J0 | +1.3 | +0.0 to +3.4 | +0.9 | +0.0 to +2.1 |
| retrospective | R2-R1 | +0.4 | +0.0 to +1.3 | +0.4 | +0.0 to +1.3 |
| retrospective | R3-R1 | -1.3 | -3.4 to +0.0 | -1.3 | -2.7 to +0.0 |
| retrospective | R3-R2 | -1.8 | -4.0 to +0.0 | -1.7 | -3.9 to +0.0 |
| retrospective | R4-R3 | +0.0 | +0.0 to +0.0 | +0.0 | +0.0 to +0.0 |
| retrospective | R5-R4 | +0.0 | +0.0 to +0.0 | +0.4 | +0.0 to +1.3 |
| retrospective | R5-A0 | +6.5 | -0.7 to +14.1 | +6.5 | -1.9 to +14.9 |
| retrospective | R5-J0 | +0.0 | +0.0 to +0.0 | +0.0 | +0.0 to +0.0 |
| retrospective | JH-JC | -0.5 | -4.0 to +3.6 | +0.9 | -2.5 to +4.7 |
| retrospective | JH-J0 | -0.3 | -4.6 to +4.2 | +0.9 | -3.3 to +5.9 |
| retrospective | JH-R-JH | +0.0 | +0.0 to +0.0 | +0.0 | +0.0 to +0.0 |
| retrospective | JH-R-A0 | +6.1 | -0.4 to +13.5 | +7.4 | +0.8 to +14.8 |

#### Qualified current semantic predictions

| Cohort | Arm | Part | Precision | Recall | F1 |
| --- | --- | --- | --- | --- | --- |
| calibration | A0 | TP | 3245/3339 (97.2%) | 3245/3321 (97.7%) | 97.4% |
| calibration | A0 | SAP | 691/760 (90.9%) | 691/779 (88.7%) | 89.8% |
| calibration | A0 | SP | 2126/2215 (96.0%) | 2126/2168 (98.1%) | 97.0% |
| calibration | B0 | TP | 3268/3341 (97.8%) | 3268/3321 (98.4%) | 98.1% |
| calibration | B0 | SAP | 709/746 (95.0%) | 709/779 (91.0%) | 93.0% |
| calibration | B0 | SP | 2135/2195 (97.3%) | 2135/2168 (98.5%) | 97.9% |
| calibration | J0 | TP | 3284/3360 (97.7%) | 3284/3321 (98.9%) | 98.3% |
| calibration | J0 | SAP | 731/794 (92.1%) | 731/779 (93.8%) | 92.9% |
| calibration | J0 | SP | 2084/2116 (98.5%) | 2084/2168 (96.1%) | 97.3% |
| calibration | R0 | TP | 3284/3360 (97.7%) | 3284/3321 (98.9%) | 98.3% |
| calibration | R0 | SAP | 731/794 (92.1%) | 731/779 (93.8%) | 92.9% |
| calibration | R0 | SP | 2084/2116 (98.5%) | 2084/2168 (96.1%) | 97.3% |
| calibration | R1 | TP | 3288/3364 (97.7%) | 3288/3321 (99.0%) | 98.4% |
| calibration | R1 | SAP | 731/793 (92.2%) | 731/779 (93.8%) | 93.0% |
| calibration | R1 | SP | 2084/2113 (98.6%) | 2084/2168 (96.1%) | 97.4% |
| calibration | R2 | TP | 3288/3364 (97.7%) | 3288/3321 (99.0%) | 98.4% |
| calibration | R2 | SAP | 731/793 (92.2%) | 731/779 (93.8%) | 93.0% |
| calibration | R2 | SP | 2084/2113 (98.6%) | 2084/2168 (96.1%) | 97.4% |
| calibration | R3 | TP | 3284/3360 (97.7%) | 3284/3321 (98.9%) | 98.3% |
| calibration | R3 | SAP | 731/794 (92.1%) | 731/779 (93.8%) | 92.9% |
| calibration | R3 | SP | 2084/2116 (98.5%) | 2084/2168 (96.1%) | 97.3% |
| calibration | R4 | TP | 3284/3360 (97.7%) | 3284/3321 (98.9%) | 98.3% |
| calibration | R4 | SAP | 731/794 (92.1%) | 731/779 (93.8%) | 92.9% |
| calibration | R4 | SP | 2084/2116 (98.5%) | 2084/2168 (96.1%) | 97.3% |
| calibration | R5 | TP | 3284/3360 (97.7%) | 3284/3321 (98.9%) | 98.3% |
| calibration | R5 | SAP | 731/794 (92.1%) | 731/779 (93.8%) | 92.9% |
| calibration | R5 | SP | 2084/2116 (98.5%) | 2084/2168 (96.1%) | 97.3% |
| calibration | JC | TP | 3288/3377 (97.4%) | 3288/3321 (99.0%) | 98.2% |
| calibration | JC | SAP | 726/779 (93.2%) | 726/779 (93.2%) | 93.2% |
| calibration | JC | SP | 2107/2153 (97.9%) | 2107/2168 (97.2%) | 97.5% |
| calibration | JH | TP | 3275/3361 (97.4%) | 3275/3321 (98.6%) | 98.0% |
| calibration | JH | SAP | 712/761 (93.6%) | 712/779 (91.4%) | 92.5% |
| calibration | JH | SP | 2153/2249 (95.7%) | 2153/2168 (99.3%) | 97.5% |
| calibration | JH-R | TP | 3275/3361 (97.4%) | 3275/3321 (98.6%) | 98.0% |
| calibration | JH-R | SAP | 712/761 (93.6%) | 712/779 (91.4%) | 92.5% |
| calibration | JH-R | SP | 2153/2249 (95.7%) | 2153/2168 (99.3%) | 97.5% |
| retrospective | A0 | TP | 7095/7514 (94.4%) | 7095/7618 (93.1%) | 93.8% |
| retrospective | A0 | SAP | 1587/2081 (76.3%) | 1587/1838 (86.3%) | 81.0% |
| retrospective | A0 | SP | 4376/4840 (90.4%) | 4376/4627 (94.6%) | 92.4% |
| retrospective | B0 | TP | 7155/7550 (94.8%) | 7155/7618 (93.9%) | 94.3% |
| retrospective | B0 | SAP | 1643/2163 (76.0%) | 1643/1838 (89.4%) | 82.1% |
| retrospective | B0 | SP | 4399/4787 (91.9%) | 4399/4627 (95.1%) | 93.5% |
| retrospective | J0 | TP | 7150/7544 (94.8%) | 7150/7618 (93.9%) | 94.3% |
| retrospective | J0 | SAP | 1672/2383 (70.2%) | 1672/1838 (91.0%) | 79.2% |
| retrospective | J0 | SP | 4264/4493 (94.9%) | 4264/4627 (92.2%) | 93.5% |
| retrospective | JC | TP | 7204/7616 (94.6%) | 7204/7618 (94.6%) | 94.6% |
| retrospective | JC | SAP | 1669/2264 (73.7%) | 1669/1838 (90.8%) | 81.4% |
| retrospective | JC | SP | 4353/4722 (92.2%) | 4353/4627 (94.1%) | 93.1% |
| retrospective | JH | TP | 7147/7541 (94.8%) | 7147/7618 (93.8%) | 94.3% |
| retrospective | JH | SAP | 1689/2369 (71.3%) | 1689/1838 (91.9%) | 80.3% |
| retrospective | JH | SP | 4441/5104 (87.0%) | 4441/4627 (96.0%) | 91.3% |
| retrospective | JH-R | TP | 7147/7541 (94.8%) | 7147/7618 (93.8%) | 94.3% |
| retrospective | JH-R | SAP | 1689/2369 (71.3%) | 1689/1838 (91.9%) | 80.3% |
| retrospective | JH-R | SP | 4441/5104 (87.0%) | 4441/4627 (96.0%) | 91.3% |
| retrospective | R0 | TP | 7150/7544 (94.8%) | 7150/7618 (93.9%) | 94.3% |
| retrospective | R0 | SAP | 1672/2383 (70.2%) | 1672/1838 (91.0%) | 79.2% |
| retrospective | R0 | SP | 4264/4493 (94.9%) | 4264/4627 (92.2%) | 93.5% |
| retrospective | R1 | TP | 7149/7542 (94.8%) | 7149/7618 (93.8%) | 94.3% |
| retrospective | R1 | SAP | 1672/2383 (70.2%) | 1672/1838 (91.0%) | 79.2% |
| retrospective | R1 | SP | 4264/4495 (94.9%) | 4264/4627 (92.2%) | 93.5% |
| retrospective | R2 | TP | 7149/7542 (94.8%) | 7149/7618 (93.8%) | 94.3% |
| retrospective | R2 | SAP | 1672/2383 (70.2%) | 1672/1838 (91.0%) | 79.2% |
| retrospective | R2 | SP | 4264/4495 (94.9%) | 4264/4627 (92.2%) | 93.5% |
| retrospective | R3 | TP | 7150/7544 (94.8%) | 7150/7618 (93.9%) | 94.3% |
| retrospective | R3 | SAP | 1672/2383 (70.2%) | 1672/1838 (91.0%) | 79.2% |
| retrospective | R3 | SP | 4264/4493 (94.9%) | 4264/4627 (92.2%) | 93.5% |
| retrospective | R4 | TP | 7146/7540 (94.8%) | 7146/7618 (93.8%) | 94.3% |
| retrospective | R4 | SAP | 1672/2370 (70.5%) | 1672/1838 (91.0%) | 79.5% |
| retrospective | R4 | SP | 4276/4510 (94.8%) | 4276/4627 (92.4%) | 93.6% |
| retrospective | R5 | TP | 7146/7540 (94.8%) | 7146/7618 (93.8%) | 94.3% |
| retrospective | R5 | SAP | 1672/2374 (70.4%) | 1672/1838 (91.0%) | 79.4% |
| retrospective | R5 | SP | 4272/4506 (94.8%) | 4272/4627 (92.3%) | 93.6% |

#### Edit effectiveness

| Cohort | Arm | Split | Merge | Reassign | Discover | Preserved | New strict | Damaged | Qualified correct-class proposals | Accepted qualified proposals | Changed vertices | Verified correct | Verified incorrect | Unqualified | Qualified Other removed | Qualified target removed |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| calibration | R0 | 90 | 38 | 38 | 1 | 83 | 0 | 0 | 0 | 0 | 2 | 0 | 0 | 2 | 0 | 0 |
| calibration | R1 | 82 | 30 | 10 | 1 | 83 | 0 | 0 | 0 | 0 | 103 | 4 | 21 | 78 | 0 | 0 |
| calibration | R2 | 84 | 34 | 7 | 1 | 83 | 0 | 0 | 0 | 0 | 98 | 4 | 22 | 72 | 0 | 0 |
| calibration | R3 | 8 | 0 | 17 | 0 | 83 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| calibration | R4 | 8 | 0 | 17 | 0 | 83 | 0 | 0 | 3305 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| calibration | R5 | 8 | 0 | 13 | 0 | 83 | 0 | 0 | 3305 | 46 | 75 | 46 | 0 | 29 | 46 | 0 |
| calibration | JH-R | 8 | 0 | 18 | 0 | 79 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| retrospective | R0 | 279 | 146 | 97 | 1 | 211 | 5 | 2 | 0 | 0 | 6 | 0 | 0 | 6 | 0 | 0 |
| retrospective | R1 | 257 | 129 | 22 | 1 | 213 | 3 | 0 | 0 | 0 | 263 | 1 | 36 | 226 | 0 | 0 |
| retrospective | R2 | 259 | 134 | 25 | 1 | 213 | 4 | 0 | 0 | 0 | 244 | 1 | 25 | 218 | 0 | 0 |
| retrospective | R3 | 23 | 0 | 66 | 0 | 213 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| retrospective | R4 | 21 | 0 | 59 | 0 | 213 | 0 | 0 | 5297 | 12 | 100 | 12 | 9 | 79 | 0 | 0 |
| retrospective | R5 | 19 | 0 | 45 | 0 | 213 | 0 | 0 | 5297 | 99 | 239 | 99 | 9 | 131 | 91 | 0 |
| retrospective | JH-R | 23 | 0 | 71 | 0 | 211 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |

### 3.4 Reading it

- **Targeted affinity added one SAP recovery.** Relative to J0, R1
  recovered s0727 L3 SAP on both sides and s1233 L5 right SAP. R2
  also recovered s1372 L5 right SAP and preserved all 213 existing
  J0 strict matches. The R2-to-R1 anatomy-macro change was +0.4
  percentage points, with a paired 95% bootstrap interval of 0.0
  to +1.3. R2 kept TP at 105/112 and SP at 49/55. It increased
  unsupported clusters from 365 with J0 to 624, and SP pure
  duplicates from two to four. Both graph arms gained two
  high-coverage TP matches on calibration and did not improve
  strict SAP or SP there.
- **Matched upstream training.** J-Control and J-Hard each used
  36 epochs, seed 61, 576 optimizer updates per module and instance
  weight 4. J-Hard used 18 alternating updates for each admitted
  targeted view. Calibration strict recall and high-coverage counts
  changed from 82/84 and 75/84 for J-Control to 79/84 and 74/84 for
  J-Hard. On retrospective data, the paired strict anatomy-macro
  change was -0.5 percentage points with a 95% interval of -4.0
  to +3.6. The SP strict increase was accompanied by fragmentation
  rising from one to three and unsupported SP clusters rising
  from 140 to 206. The strongest SP result does not establish a
  net anatomical improvement.
- **Preservation reduced splitting.** R3 accepted 23 splits on the
  retrospective cohort, down from 259 in R2. Unsupported clusters
  fell from 624 to 389. Strict matches fell from 217 to 213, and
  high-coverage matches from 200 to 196. Relative to J0, R3 and
  R4 lost one high-coverage SP match. R5 restored that match.
  JH-R matched the J-Hard scores and raised unsupported clusters
  from 382 to 406. Refinement therefore did not improve its own
  J-Hard initialization.
- **Semantic corrections and Other.** R4 rerouted 12 qualified
  SP points predicted as SAP, with nine incorrect and 79
  unqualified changed points. No verified point was corrected
  into SAP under R4, and no whole structure was recovered by the
  correction head. R5 removed 46 qualified Other points on
  calibration and 91 on the retrospective cohort, 73 of the latter
  from the SAP stream. Zero qualified TP, SAP or SP points were
  moved into Other. R5 also made nine incorrect target-to-target
  changes on qualified references. Five cross-semantic SAP merges
  remained, and same-part SP merging rose from two to three
  relative to J0.
- **Oracle and eligibility.** J-Hard calibration gave 79/84 strict
  and 74/84 high-coverage matches. Partial-reference Oracle I
  gave 81/84 and 75/84, Oracle S gave 83/84 and 81/84, and Oracle
  SI gave 83/84 and 79/84. On the hash-verified archived fitting
  evidence, J0 gave 280/285 and 279/285, and Oracle S gave 285/285
  and 284/285. The natural-only J0 calibration replay was 83/84
  strict and 77/84 high-coverage with the same reference protocol.
  Retrospective G0 eligibility alone prevented 50% coverage for
  four J0 identities and three J-Hard identities. The primary
  study retained fixed eligibility. These partial-reference
  interventions estimate the remaining opportunity and carry no
  deployable performance claim.
- **Advancement.** The guarded refinements did not improve SAP or
  SP on their own unrefined calibration initialization. J-Hard
  lost overall strict and high-coverage matches relative to its
  matched control, and failed the SP preservation requirements
  against J0. R2's retrospective SAP increase remained below the
  90% engineering target and used the archived policy that
  increased unsupported clusters and duplicates. No genuinely new
  cohort was evaluated. The limited independent SAP evidence and
  the sensitivity of grouping to semantic routing still block
  acceptance for vertebral-counting research.

### 3.5 Files

| File | Contents |
|---|---|
| `heads/*.npz`, `heads/*.json` | Affinity and correction checkpoints and calibration |
| `Graph-Hard.json` | Deduplicated supervision provenance |
| `archived_fitting_oracles.json`, `calibration_oracles.json` | SHA-256-verified D16 fitting replay and separate V12 calibration diagnostics |
| `selection.json` | Advancement guards and frozen code and model hashes |
| `retrospective_predictions.json` | Sealed measured membership receipts |
| `calibration.json`, `retrospective.json` | Per-anatomy and per-part metrics |
| `eval/*/*/{operations,proposals}.json` | Accepted and rejected operations |

## 4. Release — are the measured clusters inspectable?

`stage1_landmark_v12_review` renders physically separate measured
actor and evaluator views using the indexed WebGL infrastructure.

**Criterion.** Preserve exact XYZ, original point indices and final
memberships in NPZ, CSV and PLY, and verify representative reviews in
native Chromium.

### 4.1 Method

- Inspect original G0, unrefined joint G0, and model-specific
  refinements. The graph selector shows observed edges and affinities,
  while the evaluator adds received reference labels and recoveries
  or losses.
- Export figure comparisons, SHA-256 receipts, actor/reference
  isolation checks and full ZIP verification.

### 4.2 Setup

```bash
browser="$project/artifacts/stage1-model-b-v7-20261205/browser_runtime"
sbatch hpg/jobs/stage1_landmark_v12_cpu.sbatch "$runtime" review "$data" "$previous" "$refinement" "$out" "$browser"
# On a compute node with the V12 checkout as the working directory.
python3 experiments/multi_anatomy/stage1_model_b_v12/package_review.py "$out"
(cd "$out" && sha256sum -c MODEL_B_V12_REVIEW.zip.sha256)
```

### 4.3 Results

The final indexed viewer has 21 measured scenes comprising four
calibration cases, twelve previously exposed retrospective cases,
and five admitted targeted fitting views. All 228,695 measured
vertices were checked in 756 exact-index NPZ, CSV and PLY maps
across twelve arms. Actor payloads exclude offline identities and
reference arrays. Evaluator pages provide qualified overlays,
source-based evidence and intervention comparisons.

The first visualization job stopped on a NumPy integer in a newly
computed edit record. Normalizing the browser payload resolved the
issue while preserving the already sealed evaluation results. The
retry (`54541997`) passed all 208 regression tests and native
Chromium WebGL on calibration s0885, retrospective s0344, and
s0519-target. The rendered pages verified indexed navigation,
side-by-side comparison, rotation, pan, zoom, and actor/evaluator
isolation. Chromium used the ANGLE SwiftShader renderer.

Slurm elapsed times include 3 min 35 s for four out-of-fold folds,
1 min 15 s for J-Control and 1 min 3 s for J-Hard. The three primary
capture jobs totaled 8 min 26 s of elapsed GPU allocation. Graph
construction took 26 s after the targeted views qualified, head
training 28 s, calibration 1 min 59 s, retrospective score generation
3 min 16 s and the successful review job 2 min 57 s. The raw timing
and resource records distinguish queue waiting from active work.
The protected reserved anatomies remain unaccessed.

### 4.4 Reading it

- Phase 1 remains open. Clinical validation is `NOT_ESTABLISHED`.

### 4.5 Files

| File | Contents |
|---|---|
| `review/index_actor.html`, `review/index.html` | Indexed exact-measurement WebGL views |
| `with-target/MODEL_B_V12_REVIEW.zip` | Verified final release with SHA-256 inventory |
| Root `MODEL_B_V12_REVIEW.zip` | Preserved natural-only snapshot with its original checksum |

```powershell
scp "vinhnguyen1@hpg.rc.ufl.edu:/blue/lampotan/share/vinhnguyen1/cssalt-sonogym/artifacts/stage1-model-b-v12-20261207/with-target/MODEL_B_V12_REVIEW.zip" "$env:USERPROFILE\Downloads\MODEL_B_V12_REVIEW.zip"
```
