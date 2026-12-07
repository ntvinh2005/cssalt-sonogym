# Model B V11.1 — Final Anatomical Instance Clustering and Independent Confirmation

V11.1 compares D16 separate and joint learning through the frozen G0
decoder. The four V11 internal-test cases now belong to fitting.
The independent confirmation rule is fixed before calibration.

## Result

**Verdict.** Retain frozen B0 (R2-61, M1 and G0). Both D16 models
completed training, inference and G0 decoding. B2-D16 advanced from
calibration and recovered 206/239 fresh structures strictly and 189/239
at 75% coverage, compared with B0 at 196/239 and 179/239. Its SAP
(58/72, 80.6%) and SP (46/55, 83.6%) recovery fell below the
90% per-part requirement. TP reached 102/112 (91.1%). J1-D16 had the
highest fresh point estimates at 213/239 and 197/239. It failed
calibration and was never eligible for advancement. Pairwise fresh
strict anatomy-bootstrap intervals all include zero.

The indexed actor and evaluator review presents all three final G0
partitions on 4 calibration, 12 historical and 12 fresh anatomies.
Phase 1 remains open. Clinical validation is `NOT_ESTABLISHED`.

## 1. Source and partitions — are the confirmation anatomies unused?

`workflows.multi_anatomy.stage1_landmark_v111_source` uses the sealed
V10.1 compatible-source pool and preserves its four depth strata.

**Criterion.** Confirm D16, preserve the eleven reserved anatomy IDs,
and freeze twelve fresh cases and replacement order without using
model outcomes.

### 1.1 Method

- Use the original D16 ordered fitting subset. The four calibration
  anatomies remain outside optimization. Evaluate the twelve
  previous V10.1 held cases as a development-exposed comparison.
- Verify the V10.1 archive MD5, source screen, measured release and
  R2/M1 lineages. Check potential fresh subjects against prior IDs,
  raw CT hashes, L5 fingerprints and normalized CT fingerprints.
- Rank unused cases by SHA-256 with the fixed sampling key within
  each original source-only posterior depth stratum. Take three
  per stratum. Freeze the remaining ranks for source, simulator or
  reference incompatibilities.
- Reuse the official V2.0.1 archive subset without downloading new
  files. Reuse the native conversion, posterior raster, Model A,
  Spine_Subregions and qualified ray reference procedures.
- No patient-level cross-source alias linkage is available.
  Spine_Subregions is a pretrained reference source with incomplete
  patient-level linkage to the TotalSegmentator cases. Its outputs
  remain evaluator evidence.

### 1.2 Setup

| Item | Value |
|---|---|
| Base | `6580bc8c2dd55c39d219377c67b90a0a566e5efd` |
| Implementation and calibration freeze | `0945a6d77639d08f89b0746fde3f7885a14d2b8b` |
| Source | Official TotalSegmentator V2.0.1 subset 10047263 |
| Verified subset MD5 | `6b5524af4b15e6ba06ef2d700c0c73e0` |
| Prior dataset | `/blue/lampotan/share/vinhnguyen1/cssalt-sonogym/artifacts/stage1-model-b-v10-1-20261207` |
| Prior model experiment | `/blue/lampotan/share/vinhnguyen1/cssalt-sonogym/artifacts/stage1-model-b-v11-20261207` |
| Outputs | `/blue/lampotan/share/vinhnguyen1/cssalt-sonogym/artifacts/stage1-model-b-v11-1-20261207` |
| Source job | 54523883 |

```bash
project=/blue/lampotan/share/vinhnguyen1/cssalt-sonogym
runtime="${project}-runtime"
data="$project/artifacts/stage1-model-b-v10-1-20261207"
previous="$project/artifacts/stage1-model-b-v11-20261207"
out="$project/artifacts/stage1-model-b-v11-1-20261207"
sbatch --cpus-per-task=2 --mem=8G --time=00:12:00 \
  hpg/jobs/multi_anatomy_stage1_cpu.sbatch "$runtime" \
  -m workflows.multi_anatomy.stage1_landmark_v111_source "$data" "$out"
```

### 1.3 Results

| Partition | Anatomies | Status |
|---|---:|---|
| Fitting | 16 | 199,498 measured, 18,328 qualified complete instance points, 68,141 lumbar ownership points |
| Calibration | 4 | s0915, s1206, s0885, s0928 |
| Development-exposed historical comparison | 12 | Original V10.1 held partition |
| Fresh initial cohort | 12 | Three source-ranked cases per stratum |
| Frozen replacements | 10 | Ordered within the same strata |

| Stratum | Initially selected | Replacement order |
|---|---|---|
| 1 | s0727, s0912, s1287 | s1124, s0477, s0859 |
| 2 | s0965, s1388, s1404 | s0250, s1387, s0950 |
| 3 | s0591, s1372, s0344 | s0963, s1086 |
| 4 | s1366, s1233, s0777 | s1395, s1383 |

**Verdict.** 12 fresh anatomies produced 156,530 measured fused vertices.

| Fresh anatomy | Valid raster poses | Raw returns | Fused vertices |
| --- | --- | --- | --- |
| s0344 | 890 | 98890 | 15383 |
| s0727 | 568 | 66008 | 15512 |
| s0912 | 911 | 104755 | 12774 |
| s0963 | 888 | 86470 | 13383 |
| s0965 | 867 | 93752 | 12754 |
| s1233 | 858 | 98308 | 12271 |
| s1287 | 718 | 70410 | 9538 |
| s1372 | 819 | 105419 | 15215 |
| s1383 | 885 | 101768 | 13894 |
| s1387 | 914 | 93371 | 13501 |
| s1395 | 634 | 57324 | 9512 |
| s1404 | 907 | 81644 | 12793 |

Successful case times had median 170.5 seconds and range 138–259 seconds.

| Source visibility stage | Anatomical identities |
| --- | --- |
| Native subregion present | 300 |
| First-visible measured ray with part support | 285 |
| Qualified echo rays with source part support | 285 |
| Measured vertices on qualified part rays | 280 |
| Qualified transferred identity has points | 272 |

Eight initially assigned cases completed. Four reproduced a failed
simulator motion preflight on other nodes. The frozen minimum was six
valid raster poses across two or more lanes. No model scores were used
for substitution.

| Initial anatomy | Repeated preflight issue | Recorded replacement |
|---|---|---|
| s1388 | No raster frames after home-return convergence failure | s1387, after first-ranked s0250 also reproduced this failure |
| s0591 | Five valid raster poses | s0963 |
| s1366 | Two valid raster poses | s1395 |
| s0777 | No raster frames after home-return convergence failure | s1383 |

All replacements came from the frozen stratum of the original case.
The source and acquisition stage occupied 42 minutes 45 seconds from
the start of the source audit to the last successful acquisition and
transfer job. Each sustained capture job used two CPU cores and one L4,
with at most two jobs in flight. Successful preparation and transfer
durations include simulator and reconstruction time and exclude
queue time. The original batch nonzero exit codes preserve the failed
preflights.

### 1.4 Reading it

- The four former V11 test anatomies are now part of D16 training.
  The historical comparison remains development exposed.
- The 22 unused cases came from the audited compatible subset. The
  official source archive and extraction receipts are unchanged.
  [TotalSegmentator V2.0.1 subset](https://zenodo.org/records/10047263).
  [Wasserthal et al.](https://doi.org/10.1148/ryai.230024).

### 1.5 Files

| File | Contents |
|---|---|
| `confirmation_plan.json` | Source ancestry, fingerprints, strata, fixed assignments and replacement order |
| `split.json` | D16 actor/reference manifests and original checkpoint dependencies |
| `fresh_actor_manifest.json` | Successfully measured fresh cases, XYZ hashes and prediction seal |

## 2. D16 optimization — is the joint model trained comparably?

`stage1_landmark_v111_train` runs the V11 architecture, objectives
and per-module budgets with the full D16 data.

**Criterion.** Complete both arms with 576 updates per trained module,
identical initial R2 and M1 weights and nonzero joint gradients to
the shared encoder.

### 2.1 Method

- Hold frozen R2-61 and M1 fixed in B0. Update the same R2 and M1
  modules sequentially in B2-D16 and jointly in J1-D16, both from the
  original archived checkpoints. Their combined size is 74,648
  trainable parameters when both modules are enabled.
- Use 36 epochs with one update per case per scheduled module.
  AdamW uses R2 learning rate 0.0003, M1 learning rate 0.0005 and decay
  0.0001. Keep the V11 instance dropout, coordinate jitter and 92%
  retention. Keep the frozen semantic and instance masks separate.
- The fitting-only initial shared gradient diagnostic uses the V11
  unit-weight range 0.25–4. A ratio outside that range is clipped
  to its nearest endpoint. Keep the last epoch for each seed.
- Seed 61 is the principal checkpoint. Seeds 113 and 257 quantify
  fitting-loss and calibration variability. They never determine
  the selected candidate or enter fresh inference.

### 2.2 Setup

```bash
sbatch --cpus-per-task=2 --mem=8G --time=00:10:00 \
  hpg/jobs/multi_anatomy_stage1_cpu.sbatch "$runtime" \
  -m workflows.multi_anatomy.stage1_landmark_v111_train prepare "$data" "$previous" "$out"
sbatch hpg/jobs/stage1_landmark_v111_train.sbatch "$runtime" "$out" B2
sbatch hpg/jobs/stage1_landmark_v111_train.sbatch "$runtime" "$out" J1
```

### 2.3 Results

| Arm | Seed | Updates / module | L4 runtime, seconds | Final semantic loss | Final instance loss | Joint instance weight |
| --- | --- | --- | --- | --- | --- | --- |
| B2-D16 | 61 | 576 | 51.5 | 0.0077 | 0.0271 | — |
| J1-D16 | 61 | 576 | 51.4 | 0.0270 | 0.0107 | 4.0 |
| B2-D16 | 113 | 576 | 48.6 | 0.0084 | 0.0268 | — |
| J1-D16 | 113 | 576 | 49.5 | 0.0195 | 0.0068 | 4.0 |
| B2-D16 | 257 | 576 | 48.5 | 0.0077 | 0.0255 | — |
| J1-D16 | 257 | 576 | 48.7 | 0.0118 | 0.0058 | 4.0 |

| J1 seed 61 shared R2 gradient measurement | Semantic | Instance |
| --- | --- | --- |
| Initial median of 16 cases | 2.8551 | 0.4645 |
| Epoch 1 on s0519 | 1.8210 | 0.7621 |
| Epoch 18 on s1361 | 0.7162 | 0.3267 |
| Epoch 36 on s0015 | 0.6736 | 0.0717 |

**Verdict.** All six runs passed the fixed update count and produced
sealed checkpoints. B2-D16 and J1-D16 used 65,744 R2 and 8,904 M1
parameters. The initial gradient ratio was about 6.15, so the
prespecified rule fixed the joint instance weight at 4.0. The
shared encoder received nonzero instance gradients at all audited
steps. Jobs 54523920 and 54523921 took 2 minutes 51 seconds each,
running concurrently on two L4 GPUs.

### 2.4 Reading it

- Both primary arms use the same two modules and supervision. Separate
  optimization uses a frozen semantic representation for its M1 phase.
  Joint optimization updates shared features and semantic probabilities
  through both losses.

### 2.5 Files

| File | Contents |
|---|---|
| `training_inputs.json` | Masked D16 supervision and source receipts |
| `checkpoints/` | Final checkpoints, training curves and gradient receipts for all six runs |
| `models.json` | Principal and calibration-only checkpoint hashes and frozen numerical protocol |

## 3. Recovery — does the representation advance through the frozen gates?

`stage1_landmark_v111_run` produces complete G0 predictions with
original XYZ and indices. It seals calibration selection and all fresh
actor predictions before any opening of fresh reference arrays.

**Criterion.** Apply the V11 calibration guards. Require no loss in
strict overall, strict TP or overall 75% recovery versus B0, a SAP/SP
improvement and no new SAP/SP fragment, substantial merge or pure
duplicate burden. The unsupported-count allowance is five clusters
or 20% per part, whichever is larger. J1-D16 must also preserve both
B2-D16 overall recovery totals to receive preference. The fresh gate
adds 90% strict micro recovery per part and preserves TP fragment
and duplicate counts. A failed calibration decision preserves the
fresh reference embargo.

### 3.1 Method

- Rerun the archived V9.1 G0 decoder at probability 0.60 and bandwidth
  factor 1.0. Preserve the archived bandwidths, embedding scale,
  density, assignment and support settings. Check the exact archived
  B0 memberships on calibration and the historical comparison.
- Use V8 one-to-one matching at 85% qualified purity and both 50% and
  75% measured-reference coverage. Separate anatomy-macro and
  structure-micro estimates. Use 10,000 paired bootstrap resamples
  of anatomies with seed 111061 for uncertainty intervals.
- Compare archived D12 seed 61 checkpoints on identical calibration
  and historical measured clouds to assess the D16 training change.
  Keep these comparisons outside model selection. Thirty-six epochs
  yield 432 updates per module on D12 and 576 on D16, so the comparison
  measures the expanded dataset and its extra updates together.
- Report separate semantic accuracy and qualified Other routing.
  Measure reference-supported fragmentation, adjacent separation and
  disconnected consolidation. Distinguish cross-semantic contamination
  from verified same-part merges inside each predicted cluster.
- Keep source visibility, semantic confidence rejection, physical
  center correspondence and assignment diagnostics distinct.

### 3.2 Setup

```bash
sbatch --cpus-per-task=2 --mem=10G --time=00:15:00 \
  hpg/jobs/multi_anatomy_stage1_cpu.sbatch "$runtime" \
  -m workflows.multi_anatomy.stage1_landmark_v111_run calibrate "$data" "$previous" "$out"
sbatch hpg/jobs/stage1_landmark_v111_finish.sbatch "$runtime" "$data" "$previous" "$out" \
  "$project/artifacts/stage1-model-b-v7-20261205/browser_runtime"
```

### 3.3 Results

B2-D16 cleared calibration with 80/84 strict and 73/84 high-coverage
matches, against B0 at 78/84 and 69/84. J1-D16 reached 83/84 and 77/84.
It added one SAP merge and increased unsupported TP clusters from 26
to 46, beyond the predeclared allowance of six additional clusters.
The SAP-predicted cluster on s0928 contained verified points from
L3 left SAP and L3 SP, a cross-semantic merge.
B2-D16 was selected before fresh actor inference. Its SP fragmentation,
merges and pure duplicates each fell on calibration, from 8 to 4,
4 to 2 and 4 to 2, respectively.

Finish job 54527029 stopped before the fresh prediction seal because a
CPU replay on s0727 differed from the archived R2 argmax at one near
tie, with maximum confidence 0.370913. The
recovery retained the archived R2 probabilities and existing 0.60 G0
confidence cutoff. It permits replay differences only within the
original numerical tolerance and below the decoder confidence cutoff.
Job 54527886 reproduced the same calibration predictions, metric values,
guard results and selection before fresh inference.
`replay_preservation.json` links the original and updated receipts.

| Cohort | Arm | Strict micro | At 75% micro | Strict anatomy macro | 95% macro interval | Median strict | Anatomy range | Unassigned measured vertices |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| training | B0 | 253/285 (88.8%) | 234/285 (82.1%) | 88.4% | 82.7% to 93.7% | 91.1% | 63.6% to 100.0% | 109409 |
| training | B2-D16 | 277/285 (97.2%) | 269/285 (94.4%) | 96.1% | 92.6% to 98.7% | 100.0% | 75.0% to 100.0% | 105438 |
| training | J1-D16 | 280/285 (98.2%) | 279/285 (97.9%) | 98.6% | 96.0% to 100.0% | 100.0% | 81.8% to 100.0% | 107253 |
| calibration | B0 | 78/84 (92.9%) | 69/84 (82.1%) | 92.6% | 87.5% to 97.6% | 92.7% | 85.0% to 100.0% | 29776 |
| calibration | B2-D16 | 80/84 (95.2%) | 73/84 (86.9%) | 95.1% | 90.2% to 100.0% | 95.2% | 90.0% to 100.0% | 28683 |
| calibration | J1-D16 | 83/84 (98.8%) | 77/84 (91.7%) | 98.8% | 96.2% to 100.0% | 100.0% | 95.0% to 100.0% | 29209 |
| historical | B0 | 221/241 (91.7%) | 191/241 (79.3%) | 91.9% | 87.0% to 96.2% | 93.4% | 72.2% to 100.0% | 81294 |
| historical | B2-D16 | 226/241 (93.8%) | 200/241 (83.0%) | 94.0% | 89.1% to 97.8% | 95.6% | 72.2% to 100.0% | 79216 |
| historical | J1-D16 | 226/241 (93.8%) | 210/241 (87.1%) | 94.0% | 89.7% to 97.7% | 95.7% | 77.8% to 100.0% | 81269 |
| fresh | B0 | 196/239 (82.0%) | 179/239 (74.9%) | 81.5% | 71.8% to 90.4% | 87.6% | 47.1% to 100.0% | 88225 |
| fresh | B2-D16 | 206/239 (86.2%) | 189/239 (79.1%) | 85.2% | 75.9% to 93.4% | 91.6% | 52.9% to 100.0% | 85974 |
| fresh | J1-D16 | 213/239 (89.1%) | 197/239 (82.4%) | 88.0% | 78.8% to 95.7% | 94.9% | 52.9% to 100.0% | 88322 |

#### Training part-level structure recovery

| Part | Arm | Anatomies | Strict micro | Strict macro | At 75% micro | Largest-cluster coverage | Qualified purity | Fragmented | Merged | Pure duplicates | Unsupported |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| TP | B0 | 16 | 109/116 (94.0%) | 94.3% | 106/116 (91.4%) | 96.6% | 91.9% | 0 | 0 | 0 | 141 |
| TP | B2-D16 | 16 | 112/116 (96.6%) | 96.4% | 111/116 (95.7%) | 99.1% | 96.6% | 1 | 1 | 3 | 140 |
| TP | J1-D16 | 16 | 111/116 (95.7%) | 96.5% | 110/116 (94.8%) | 99.6% | 92.9% | 0 | 2 | 0 | 187 |
| SAP | B0 | 15 | 83/96 (86.5%) | 87.6% | 77/96 (80.2%) | 90.2% | 90.6% | 0 | 4 | 0 | 95 |
| SAP | B2-D16 | 15 | 96/96 (100.0%) | 100.0% | 95/96 (99.0%) | 98.5% | 98.6% | 1 | 0 | 1 | 92 |
| SAP | J1-D16 | 15 | 96/96 (100.0%) | 100.0% | 96/96 (100.0%) | 98.8% | 93.4% | 1 | 0 | 0 | 108 |
| SP | B0 | 16 | 61/73 (83.6%) | 79.4% | 51/73 (69.9%) | 84.0% | 88.7% | 12 | 8 | 9 | 233 |
| SP | B2-D16 | 16 | 69/73 (94.5%) | 90.0% | 63/73 (86.3%) | 90.3% | 94.9% | 9 | 6 | 4 | 120 |
| SP | J1-D16 | 16 | 73/73 (100.0%) | 100.0% | 73/73 (100.0%) | 97.2% | 98.3% | 0 | 0 | 2 | 142 |

#### Calibration part-level structure recovery

| Part | Arm | Anatomies | Strict micro | Strict macro | At 75% micro | Largest-cluster coverage | Qualified purity | Fragmented | Merged | Pure duplicates | Unsupported |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| TP | B0 | 4 | 36/37 (97.3%) | 97.5% | 33/37 (89.2%) | 97.3% | 89.1% | 0 | 0 | 0 | 26 |
| TP | B2-D16 | 4 | 36/37 (97.3%) | 96.9% | 34/37 (91.9%) | 98.2% | 89.8% | 1 | 0 | 0 | 28 |
| TP | J1-D16 | 4 | 37/37 (100.0%) | 100.0% | 35/37 (94.6%) | 98.5% | 89.7% | 0 | 0 | 0 | 46 |
| SAP | B0 | 4 | 25/27 (92.6%) | 92.7% | 24/27 (88.9%) | 88.9% | 94.3% | 0 | 0 | 0 | 14 |
| SAP | B2-D16 | 4 | 26/27 (96.3%) | 95.8% | 24/27 (88.9%) | 90.5% | 96.9% | 0 | 0 | 0 | 18 |
| SAP | J1-D16 | 4 | 26/27 (96.3%) | 95.8% | 24/27 (88.9%) | 92.6% | 93.9% | 0 | 1 | 0 | 19 |
| SP | B0 | 4 | 17/20 (85.0%) | 85.0% | 12/20 (60.0%) | 80.9% | 90.1% | 8 | 4 | 4 | 62 |
| SP | B2-D16 | 4 | 18/20 (90.0%) | 90.0% | 15/20 (75.0%) | 87.8% | 91.2% | 4 | 2 | 2 | 31 |
| SP | J1-D16 | 4 | 20/20 (100.0%) | 100.0% | 18/20 (90.0%) | 92.3% | 98.6% | 2 | 0 | 1 | 46 |

#### Historical part-level structure recovery

| Part | Arm | Anatomies | Strict micro | Strict macro | At 75% micro | Largest-cluster coverage | Qualified purity | Fragmented | Merged | Pure duplicates | Unsupported |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| TP | B0 | 12 | 104/108 (96.3%) | 96.7% | 96/108 (88.9%) | 94.5% | 94.0% | 2 | 0 | 2 | 70 |
| TP | B2-D16 | 12 | 107/108 (99.1%) | 99.2% | 100/108 (92.6%) | 95.5% | 95.1% | 2 | 0 | 2 | 85 |
| TP | J1-D16 | 12 | 106/108 (98.1%) | 98.3% | 100/108 (92.6%) | 95.0% | 94.8% | 2 | 1 | 2 | 114 |
| SAP | B0 | 12 | 69/80 (86.2%) | 85.6% | 60/80 (75.0%) | 85.2% | 89.8% | 0 | 2 | 1 | 49 |
| SAP | B2-D16 | 12 | 70/80 (87.5%) | 87.4% | 59/80 (73.8%) | 87.1% | 89.1% | 2 | 3 | 1 | 47 |
| SAP | J1-D16 | 12 | 72/80 (90.0%) | 89.9% | 65/80 (81.2%) | 90.2% | 89.8% | 1 | 2 | 1 | 55 |
| SP | B0 | 11 | 48/53 (90.6%) | 90.5% | 35/53 (66.0%) | 80.3% | 87.6% | 13 | 5 | 10 | 189 |
| SP | B2-D16 | 11 | 49/53 (92.5%) | 91.8% | 41/53 (77.4%) | 84.5% | 86.0% | 9 | 6 | 8 | 105 |
| SP | J1-D16 | 11 | 48/53 (90.6%) | 89.5% | 45/53 (84.9%) | 86.7% | 94.6% | 3 | 1 | 4 | 134 |

#### Fresh part-level structure recovery

| Part | Arm | Anatomies | Strict micro | Strict macro | At 75% micro | Largest-cluster coverage | Qualified purity | Fragmented | Merged | Pure duplicates | Unsupported |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| TP | B0 | 12 | 97/112 (86.6%) | 86.2% | 93/112 (83.0%) | 91.6% | 86.8% | 0 | 5 | 1 | 88 |
| TP | B2-D16 | 12 | 102/112 (91.1%) | 90.2% | 98/112 (87.5%) | 93.1% | 90.2% | 0 | 2 | 0 | 106 |
| TP | J1-D16 | 12 | 105/112 (93.8%) | 93.1% | 94/112 (83.9%) | 92.7% | 90.1% | 0 | 3 | 0 | 134 |
| SAP | B0 | 12 | 58/72 (80.6%) | 80.0% | 51/72 (70.8%) | 84.9% | 87.5% | 0 | 6 | 0 | 78 |
| SAP | B2-D16 | 12 | 58/72 (80.6%) | 78.4% | 55/72 (76.4%) | 88.0% | 87.6% | 0 | 6 | 0 | 67 |
| SAP | J1-D16 | 12 | 59/72 (81.9%) | 79.6% | 58/72 (80.6%) | 89.6% | 86.2% | 0 | 6 | 0 | 78 |
| SP | B0 | 12 | 41/55 (74.5%) | 76.2% | 35/55 (63.6%) | 80.1% | 81.1% | 12 | 9 | 4 | 226 |
| SP | B2-D16 | 12 | 46/55 (83.6%) | 84.6% | 36/55 (65.5%) | 85.5% | 79.6% | 9 | 5 | 3 | 137 |
| SP | J1-D16 | 12 | 49/55 (89.1%) | 90.0% | 45/55 (81.8%) | 87.3% | 89.4% | 1 | 2 | 2 | 153 |

#### Strict recovery by measured anatomy

| Cohort | Anatomy | Eligible TP / SAP / SP | B0 | B2-D16 | J1-D16 |
| --- | --- | --- | --- | --- | --- |
| training | s0010 | 10 / 8 / 5 | 21 | 23 | 23 |
| training | s0014 | 9 / 8 / 5 | 14 | 21 | 21 |
| training | s0015 | 9 / 6 / 5 | 20 | 20 | 20 |
| training | s0058 | 4 / 6 / 5 | 15 | 14 | 15 |
| training | s0358 | 5 / 4 / 4 | 9 | 13 | 13 |
| training | s0461 | 8 / 8 / 5 | 20 | 21 | 21 |
| training | s0513 | 3 / 0 / 1 | 3 | 3 | 4 |
| training | s0519 | 8 / 7 / 5 | 20 | 20 | 20 |
| training | s0703 | 9 / 7 / 5 | 16 | 20 | 21 |
| training | s0812 | 9 / 8 / 5 | 20 | 21 | 22 |
| training | s0878 | 8 / 5 / 4 | 17 | 17 | 17 |
| training | s1123 | 4 / 5 / 5 | 12 | 13 | 14 |
| training | s1361 | 8 / 3 / 5 | 15 | 16 | 16 |
| training | s1364 | 9 / 8 / 5 | 19 | 20 | 18 |
| training | s1374 | 9 / 10 / 5 | 21 | 24 | 24 |
| training | s1391 | 4 / 3 / 4 | 11 | 11 | 11 |
| calibration | s0885 | 10 / 5 / 5 | 19 | 20 | 20 |
| calibration | s0915 | 8 / 8 / 5 | 19 | 19 | 21 |
| calibration | s0928 | 9 / 6 / 5 | 17 | 18 | 19 |
| calibration | s1206 | 10 / 8 / 5 | 23 | 23 | 23 |
| historical | s0720 | 6 / 8 / 5 | 17 | 19 | 19 |
| historical | s0726 | 10 / 5 / 5 | 17 | 18 | 18 |
| historical | s0762 | 10 / 9 / 5 | 23 | 21 | 21 |
| historical | s0763 | 10 / 8 / 5 | 20 | 21 | 22 |
| historical | s0970 | 10 / 5 / 4 | 19 | 19 | 19 |
| historical | s1029 | 5 / 4 / 0 | 9 | 9 | 9 |
| historical | s1267 | 10 / 7 / 5 | 21 | 21 | 21 |
| historical | s1373 | 10 / 8 / 5 | 21 | 22 | 22 |
| historical | s1379 | 9 / 8 / 5 | 22 | 22 | 22 |
| historical | s1400 | 10 / 5 / 5 | 20 | 20 | 20 |
| historical | s1403 | 10 / 7 / 5 | 19 | 21 | 19 |
| historical | s1405 | 8 / 6 / 4 | 13 | 13 | 14 |
| fresh | s0344 | 10 / 8 / 5 | 20 | 22 | 23 |
| fresh | s0727 | 8 / 4 / 5 | 8 | 9 | 9 |
| fresh | s0912 | 10 / 6 / 5 | 21 | 21 | 21 |
| fresh | s0963 | 10 / 5 / 5 | 13 | 17 | 20 |
| fresh | s0965 | 10 / 7 / 5 | 20 | 21 | 22 |
| fresh | s1233 | 10 / 8 / 5 | 16 | 20 | 21 |
| fresh | s1287 | 9 / 7 / 1 | 15 | 15 | 15 |
| fresh | s1372 | 9 / 6 / 4 | 11 | 11 | 14 |
| fresh | s1383 | 9 / 7 / 5 | 20 | 20 | 20 |
| fresh | s1387 | 9 / 6 / 5 | 19 | 19 | 19 |
| fresh | s1395 | 8 / 4 / 5 | 14 | 12 | 11 |
| fresh | s1404 | 10 / 4 / 5 | 19 | 19 | 18 |

#### Cohort comparisons at the anatomy level

| Cohort | Contrast | Strict macro difference, pp | 95% paired interval, pp | At-75% macro difference, pp | 95% paired interval, pp | Strict improved / tied / worse |
| --- | --- | --- | --- | --- | --- | --- |
| training | B2-D16-B0 | +7.7 | +2.9 to +13.2 | +10.9 | +4.9 to +17.2 | 10 / 5 / 1 |
| training | J1-D16-B0 | +10.2 | +4.8 to +15.9 | +15.6 | +9.2 to +22.1 | 10 / 5 / 1 |
| training | J1-D16-B2-D16 | +2.4 | -0.5 to +6.2 | +4.7 | +1.2 to +8.7 | 5 / 10 / 1 |
| calibration | B2-D16-B0 | +2.5 | +0.0 to +5.0 | +4.9 | +1.2 to +8.7 | 2 / 2 / 0 |
| calibration | J1-D16-B0 | +6.1 | +2.4 to +9.8 | +9.6 | +4.7 to +15.5 | 3 / 1 / 0 |
| calibration | J1-D16-B2-D16 | +3.6 | +0.0 to +7.3 | +4.7 | -2.5 to +11.8 | 2 / 2 / 0 |
| historical | B2-D16-B0 | +2.1 | -0.6 to +4.8 | +3.9 | +0.3 to +7.1 | 5 / 6 / 1 |
| historical | J1-D16-B0 | +2.1 | -0.6 to +4.9 | +7.4 | +3.9 to +10.6 | 5 / 6 / 1 |
| historical | J1-D16-B2-D16 | +0.1 | -1.9 to +1.8 | +3.5 | +0.0 to +6.5 | 2 / 9 / 1 |
| fresh | B2-D16-B0 | +3.7 | -0.9 to +8.6 | +3.7 | -2.0 to +9.9 | 5 / 6 / 1 |
| fresh | J1-D16-B0 | +6.5 | -1.0 to +14.2 | +6.5 | -2.2 to +15.1 | 6 / 4 / 2 |
| fresh | J1-D16-B2-D16 | +2.7 | -0.8 to +6.6 | +2.8 | -3.4 to +8.2 | 5 / 5 / 2 |

#### Matched D12, D16 and secondary calibration seeds

| Cohort | Arm | Strict micro | At 75% micro | SP fragmented | SP merged |
| --- | --- | --- | --- | --- | --- |
| calibration | B2-D16 | 80/84 (95.2%) | 73/84 (86.9%) | 4 | 2 |
| calibration | J1-D16 | 83/84 (98.8%) | 77/84 (91.7%) | 2 | 0 |
| calibration | B2-D12 | 78/84 (92.9%) | 72/84 (85.7%) | 3 | 1 |
| calibration | J1-D12 | 83/84 (98.8%) | 78/84 (92.9%) | 1 | 1 |
| calibration | B2-D16-seed-113 | 80/84 (95.2%) | 72/84 (85.7%) | 6 | 4 |
| calibration | J1-D16-seed-113 | 81/84 (96.4%) | 77/84 (91.7%) | 2 | 0 |
| calibration | B2-D16-seed-257 | 80/84 (95.2%) | 75/84 (89.3%) | 1 | 3 |
| calibration | J1-D16-seed-257 | 82/84 (97.6%) | 75/84 (89.3%) | 2 | 1 |
| historical | B2-D16 | 226/241 (93.8%) | 200/241 (83.0%) | 9 | 6 |
| historical | J1-D16 | 226/241 (93.8%) | 210/241 (87.1%) | 3 | 1 |
| historical | B2-D12 | 217/241 (90.0%) | 198/241 (82.2%) | 10 | 3 |
| historical | J1-D12 | 225/241 (93.4%) | 212/241 (88.0%) | 2 | 4 |

#### Qualified semantic masks and contamination

Cells for semantic classes show precision / recall / F1. Full confusion matrices are in the evaluation receipts.

| Cohort | Arm | TP | SAP | SP | Sacrum | Macro F1 | Qualified Other routed |
| --- | --- | --- | --- | --- | --- | --- | --- |
| training | B0 | 95.2% / 97.3% / 96.2% | 88.6% / 90.8% / 89.7% | 95.1% / 94.9% / 95.0% | 99.0% / 98.5% / 98.8% | 94.9% | 10924/16919 |
| training | B2-D16 | 98.7% / 100.0% / 99.3% | 98.5% / 99.9% / 99.2% | 98.4% / 100.0% / 99.2% | 100.0% / 99.4% / 99.7% | 99.4% | 11761/16919 |
| training | J1-D16 | 97.7% / 99.7% / 98.7% | 94.1% / 99.4% / 96.7% | 99.2% / 98.6% / 98.9% | 99.9% / 99.3% / 99.6% | 98.5% | 11544/16919 |
| calibration | B0 | 97.2% / 97.7% / 97.4% | 90.9% / 88.7% / 89.8% | 96.0% / 98.1% / 97.0% | 99.1% / 98.8% / 98.9% | 95.8% | 4139/6712 |
| calibration | B2-D16 | 97.8% / 98.4% / 98.1% | 95.0% / 91.0% / 93.0% | 97.3% / 98.5% / 97.9% | 99.3% / 99.2% / 99.3% | 97.1% | 4505/6712 |
| calibration | J1-D16 | 97.7% / 98.9% / 98.3% | 92.1% / 93.8% / 92.9% | 98.5% / 96.1% / 97.3% | 99.2% / 99.2% / 99.2% | 96.9% | 4364/6712 |
| historical | B0 | 96.8% / 96.6% / 96.7% | 82.0% / 86.3% / 84.1% | 92.9% / 94.4% / 93.6% | 99.0% / 98.6% / 98.8% | 93.3% | 6876/11163 |
| historical | B2-D16 | 98.0% / 97.3% / 97.7% | 84.5% / 89.9% / 87.1% | 94.5% / 95.3% / 94.9% | 99.4% / 99.1% / 99.2% | 94.7% | 7352/11163 |
| historical | J1-D16 | 97.8% / 97.1% / 97.4% | 79.4% / 91.7% / 85.1% | 96.4% / 92.5% / 94.4% | 99.2% / 99.1% / 99.1% | 94.0% | 7203/11163 |
| fresh | B0 | 94.4% / 93.1% / 93.8% | 76.3% / 86.3% / 81.0% | 90.4% / 94.6% / 92.4% | 98.9% / 98.1% / 98.5% | 91.4% | 6249/9648 |
| fresh | B2-D16 | 94.8% / 93.9% / 94.3% | 76.0% / 89.4% / 82.1% | 91.9% / 95.1% / 93.5% | 99.2% / 98.1% / 98.6% | 92.1% | 6517/9648 |
| fresh | J1-D16 | 94.8% / 93.9% / 94.3% | 70.2% / 91.0% / 79.2% | 94.9% / 92.2% / 93.5% | 99.1% / 98.3% / 98.7% | 91.4% | 6269/9648 |

#### Anatomical grouping challenges and merge composition

| Cohort | Part | Arm | Close separation | Consecutive-level separation | Disconnected consolidation | Cross-semantic merges | Same-predicted-part merges |
| --- | --- | --- | --- | --- | --- | --- | --- |
| training | TP | B0 | 0/0 of 0 | 77/77 of 85 | 48/50 of 54 | 0 | 0 |
| training | TP | B2-D16 | 0/0 of 0 | 82/83 of 85 | 53/53 of 54 | 0 | 1 |
| training | TP | J1-D16 | 0/0 of 0 | 83/83 of 85 | 53/53 of 54 | 0 | 2 |
| training | SAP | B0 | 0/1 of 2 | 60/61 of 68 | 37/44 of 51 | 4 | 0 |
| training | SAP | B2-D16 | 1/2 of 2 | 67/68 of 68 | 50/51 of 51 | 0 | 0 |
| training | SAP | J1-D16 | 1/1 of 2 | 65/65 of 68 | 47/48 of 51 | 0 | 0 |
| training | SP | B0 | 19/33 of 39 | 32/47 of 57 | 57/60 of 66 | 2 | 6 |
| training | SP | B2-D16 | 22/32 of 39 | 37/49 of 57 | 63/66 of 66 | 0 | 6 |
| training | SP | J1-D16 | 36/36 of 39 | 53/53 of 57 | 65/65 of 66 | 0 | 0 |
| calibration | TP | B0 | 0/0 of 0 | 26/26 of 29 | 9/9 of 11 | 0 | 0 |
| calibration | TP | B2-D16 | 0/0 of 0 | 27/27 of 29 | 8/9 of 11 | 0 | 0 |
| calibration | TP | J1-D16 | 0/0 of 0 | 26/26 of 29 | 8/9 of 11 | 0 | 0 |
| calibration | SAP | B0 | 0/0 of 1 | 16/16 of 19 | 10/11 of 13 | 0 | 0 |
| calibration | SAP | B2-D16 | 0/0 of 1 | 17/17 of 19 | 11/12 of 13 | 0 | 0 |
| calibration | SAP | J1-D16 | 0/0 of 1 | 17/17 of 19 | 11/12 of 13 | 1 | 0 |
| calibration | SP | B0 | 4/9 of 11 | 9/14 of 16 | 13/17 of 17 | 1 | 3 |
| calibration | SP | B2-D16 | 3/9 of 11 | 8/14 of 16 | 14/16 of 17 | 0 | 2 |
| calibration | SP | J1-D16 | 5/10 of 11 | 10/15 of 16 | 16/16 of 17 | 0 | 0 |
| historical | TP | B0 | 0/0 of 0 | 78/78 of 85 | 34/39 of 42 | 0 | 0 |
| historical | TP | B2-D16 | 0/0 of 0 | 80/80 of 85 | 36/41 of 42 | 0 | 0 |
| historical | TP | J1-D16 | 0/0 of 0 | 78/78 of 85 | 37/41 of 42 | 1 | 0 |
| historical | SAP | B0 | 0/2 of 4 | 44/46 of 56 | 27/31 of 37 | 2 | 1 |
| historical | SAP | B2-D16 | 0/4 of 4 | 49/54 of 56 | 30/33 of 37 | 3 | 0 |
| historical | SAP | J1-D16 | 0/2 of 4 | 51/53 of 56 | 31/34 of 37 | 2 | 0 |
| historical | SP | B0 | 13/24 of 30 | 21/34 of 42 | 32/44 of 46 | 1 | 4 |
| historical | SP | B2-D16 | 17/28 of 30 | 26/38 of 42 | 35/43 of 46 | 0 | 6 |
| historical | SP | J1-D16 | 19/29 of 30 | 30/40 of 42 | 40/45 of 46 | 0 | 1 |
| fresh | TP | B0 | 2/3 of 3 | 68/70 of 87 | 47/51 of 58 | 0 | 5 |
| fresh | TP | B2-D16 | 2/3 of 3 | 80/81 of 87 | 50/53 of 58 | 0 | 2 |
| fresh | TP | J1-D16 | 2/3 of 3 | 74/75 of 87 | 49/52 of 58 | 2 | 1 |
| fresh | SAP | B0 | 0/1 of 1 | 38/39 of 43 | 26/32 of 37 | 5 | 2 |
| fresh | SAP | B2-D16 | 0/1 of 1 | 38/39 of 43 | 26/32 of 37 | 5 | 1 |
| fresh | SAP | J1-D16 | 0/1 of 1 | 37/38 of 43 | 27/34 of 37 | 5 | 1 |
| fresh | SP | B0 | 9/27 of 35 | 16/35 of 43 | 34/42 of 48 | 1 | 8 |
| fresh | SP | B2-D16 | 18/32 of 35 | 24/40 of 43 | 38/44 of 48 | 1 | 4 |
| fresh | SP | J1-D16 | 22/31 of 35 | 30/39 of 43 | 42/43 of 48 | 0 | 2 |

### 3.4 Reading it

**D12 to D16.** With matched evaluation anatomy, B2 improved from
78/84 to 80/84 strict and 72/84 to 73/84 high-coverage on calibration.
On the historical comparison B2 went from 217/241 to 226/241 strict
and 198/241 to 200/241 high-coverage. J1 kept 83/84 strict on
calibration and went from 225/241 to 226/241 strict historically.
Its coverage-75 counts declined by one and two, respectively.
The D16 change therefore helped the separate arm more consistently
than the joint arm on these comparison cohorts.

**Historical comparison.** Frozen B0 reproduced 221/241 strict
and 191/241 high-coverage. Both trained arms reached 226/241 strict.
J1 yielded 210/241 high-coverage versus 200/241 for B2.
J1 reduced fragmented SP references from 13 to 3, SP merges from 5
to 1, and SP pure duplicates from 10 to 4 against B0. High-coverage
SP recovery rose from 35/53 to 45/53. These cases were previously
evaluated during V10.1.

**Fresh confirmation.** B2-D16 improved strict recovery on five of
twelve anatomies, tied on six and worsened on one. Its strict
anatomy-macro difference was +3.7 percentage points versus B0
(95% paired bootstrap interval −0.9 to +8.6), and its per-anatomy
strict recovery ranged from 52.9% to 100.0%. J1-D16 exceeded B2-D16
by seven strict structures and eight at 75% coverage. The paired
strict difference was +2.7 points (−0.8 to +6.6). J1's higher point
estimates therefore do not establish joint-training superiority.
B2 preserves the fresh overall, TP and grouping guards. Only the
SAP and SP strict thresholds failed. B0 remains the reference.

**SP grouping.** The grouping improvement persisted on fresh cases.
B0, B2-D16 and J1-D16 fragmented 12, 9 and 1 SP references and
produced 4, 3 and 2 pure duplicates. Their counts of SP clusters
containing multiple substantial SP identities were 8, 4 and 2.
SP largest-cluster coverage rose from 80.1% to 85.5% and 87.3%.
On a fixed set of 35 close SP neighbor pairs, successful separation
rose from 9 to 18 and 22. Across 48 eligible disconnected SP
references, consolidation succeeded on 34, 38 and 42. The tables
separate the number of successes from each arm's scored denominator.

**Remaining error.** Each fresh arm produced five substantial
cross-semantic merges in SAP-predicted clusters. Each produced one
or zero cross-semantic merges in SP-predicted clusters. Those are
distinct from the 8, 4 and 2 same-part SP merges. For the 33 B2
strict misses, the primary categories were 11 substantial merges,
8 incorrect semantic classes, 8 assignment or qualified-purity
failures, 3 unmatched accepted centers, 2 confidence rejections
and 1 substantial fragmentation. Source evidence supported 300
native part identities and 272 identities with some qualified
measured support. Of the latter, 239 reached the six-point
evaluation threshold. Neither source-only identities nor sparse
identity support enter the missed-structure denominator. The
center and held-reference embedding diagnostics in the receipts
assist attribution where the frozen actor alone cannot distinguish
representation failure from center assignment.

**Anatomy-level examples.** B2-D16 gained 17 strict recoveries and
lost 7 that B0 had recovered, preserving 189. It repaired a
cluster with qualified L4 left SAP support on s0344, and separated
L3 and L4 SP on s1233. On s1395 it recovered L4 SP but lost L4 left
TP and L5 right SAP. The former fell in a same-part L4/L5 TP merge.
The latter fell in a cross-semantic SAP cluster with nine qualified
L4 SP points. J1-D16 gained 26, lost 9 and preserved 187. On s0963
its recovery rose from B0's 13/20 to 20/20. On s1395 it fell from
14/17 to 11/17 and mixed L2 and L3 SP. Adjacent same-part merges,
cross-semantic SAP contamination, and confidence rejection of
sparsely measured parts could all disrupt future counting.

**Semantic comparison.** Four-class macro F1 on fresh cases was
91.4%, 92.1% and 91.4% for B0, B2-D16 and J1-D16. B2-D16 routed
72,381 measurements through G0, including 6,517 of 9,648 qualified
Other observations, against 70,055 and 6,249 for B0. J1's SAP
recall rose to 91.0% from 86.3%, while precision fell to 70.2%
from 76.3%. Unsupported clusters may contain measurements of
unknown anatomical identity. They are not verified false positives.

### 3.5 Files

| File | Contents |
|---|---|
| `calibration_evaluation.json`, `selection.json` | Four-anatomy selection with frozen guard failures and seed diagnostics |
| `training_evaluation.json`, `historical_evaluation.json` | Detailed measured references, per-anatomy outcomes and identified errors |
| `benchmark/freeze.json`, `confirmation.json` | Fresh actor prediction seal and confirmation decision |

## 4. Review and integrity — can every predicted structure be inspected?

The indexed WebGL review renders measured points and final G0
memberships for the calibration, historical and fresh cohorts.

**Criterion.** Keep exact XYZ and original measured indices in NPZ,
CSV and PLY. Verify indexed access and actor/reference isolation in
native Chromium. Keep unopened fresh references absent from pages
and numerical exports.

### 4.1 Method

- Open `review/index_actor.html` for the actor-only viewer and
  `review/index.html` for evaluator pages. Select a measured case
  to load only that anatomy.
- Switch among B0, B2-D16 and J1-D16. Use the part and instance
  filters for TP, SAP, SP and Sacrum. The selected instance shows
  measured point count. Hide or restore individual instances and
  open the side-by-side view against B0.
- On scored anatomies the evaluator shows qualified identity,
  semantic errors, purity, coverage, mixed clusters and fragmented
  or missed structures. All projected and interactive data derive
  from measured points.

### 4.2 Setup

The finish job in §3 runs export and browser verification. Reproduction
and independent archive verification commands are in
`experiments/multi_anatomy/stage1_model_b_v11_1/REPRODUCE.md`.

### 4.3 Results

Exports preserve 355,175 measured vertices on all 28 reviewed
anatomies. Each of the three arms has measured NPZ, CSV and PLY maps
for each anatomy, yielding 252 files. Export verification reread the
files and compared XYZ, source vertex indices and final cluster
membership. The archived actor predictions also preserve exact
measured geometry on all 44 fitting, calibration and evaluation
anatomies. Compressed viewer display uses the inherited 0.1 mm grid
while numerical exports preserve original XYZ.

The replay passed 200 Python regressions. Native Chromium WebGL
verification passed for calibration s0885, historical s0720 and fresh
s0344 in job 54528891. The harness loaded both indexed pages, checked
method arrays against measured vertex order, tested instance hiding
and restoration, and exercised pan, zoom, rotation, instance picking
and side-by-side loading. The packaging check audits reference
isolation and layer hashes for every page.

After extracting the ZIP, open either index under the `review/`
directory. Select a case and choose a model and coloring mode.
Representative successes and mixed outcomes are shown in the
s0963 and s1395 comparison figures. The underlying full-size fresh
dataset remains in the artifact root under `cases/` and `privileged/`.

### 4.4 Reading it

Phase 1 remains open. Clinical validation is `NOT_ESTABLISHED`.

### 4.5 Files

`MODEL_B_V11_1_REVIEW.zip` and its SHA-256 inventory are stored
with the V11.1 artifact root.

```powershell
scp "vinhnguyen1@hpg.rc.ufl.edu:/blue/lampotan/share/vinhnguyen1/cssalt-sonogym/artifacts/stage1-model-b-v11-1-20261207/MODEL_B_V11_1_REVIEW.zip" "$env:USERPROFILE\Downloads\MODEL_B_V11_1_REVIEW.zip"
```
