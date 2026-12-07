# Model B V10.1 — Large-Scale TotalSegmentator Multi-Anatomy Benchmark

The study measures transfer of frozen G0 and V10 graph affinity to
previously unused SonoGym anatomies. A matched V10 A4 training comparison
tests whether adding fitting anatomies improves TP, SAP and SP recovery.

V10.1 processed all 24 new anatomies and established D8, D12 and D16,
four new calibration anatomies and twelve unused held anatomies. The
four-anatomy calibration selected T16 before held scoring. On the new
held cohort T16 and frozen G0 each recovered 221/241 structures at the
strict threshold and 191/241 at 75% measured-reference coverage. The
paired strict anatomy-macro difference was +0.2 percentage points
(95% interval −2.8 to +3.6). The study preserves G0 as the reference
pipeline and retains T16 as the preselected scaling result.

## 1. Source and partitions — is there enough unused source anatomy?

`workflows.multi_anatomy.stage1_landmark_v101_source` verifies the archive,
screens the native source and seals roles before model inference.

**Criterion.** Use V2.0.1, preserve all historical and reserved identities,
and stage eight fitting, four calibration and twelve held anatomies
meeting the existing longitudinal, grid and posterior tissue rules.

### 1.1 Method

- Verify the cached official 102-subject subset against the published MD5
  before opening its indexed members. The full source record contains
  1,228 CTs, 117 classes and a 23.6 GB archive. The subset contains
  enough compatible cases for all target roles.
- Exclude documented or configured prior IDs before new anatomy staging.
  Exclude the eleven reserved identities by metadata. Raw CT SHA-256,
  canonical L5 geometry fingerprints and L5-centered normalized HU
  fingerprints check duplicate candidates against available archival
  fingerprints. The normalized fingerprint samples clipped integer HU
  at 4 mm on a fixed grid. It checks available same-source historical CTs.
- Check archived native lumbar mask/CT alignment, L1–L5/S1 coverage,
  sacrum content and alignment, superior–inferior order, lumbar boundary
  margins and posterior skin depth. The acquisition package retains all
  117 required masks where present, including tissue and muscle inputs.
- Stratify by quartiles of the source-only posterior skin-depth proxy.
  SHA-256 of a fixed sampling key and the source ID orders each stratum.
  Assign two fitting, one calibration and three held anatomies per
  quartile. D12 adds one fitting anatomy per quartile and D16 adds two.
- Model A has six historical fitting/checkpoint dependencies. R2-61 and
  E1-61 use the historical semantic fitting and selection lineage,
  including s1365. M1, S2 and the V10 affinity arms use the archived
  eight fitting cases and historical development lineage. The new IDs
  are outside all documented fitting and selection dependencies.
- The Spine_Subregions source is separate from actor inputs. The external
  authors describe training and validation on the VerSe collection.
  Patient-level linkage to TotalSegmentator and some historical assets
  is unavailable. The audit establishes disjoint recorded source IDs
  and available fingerprints.

### 1.2 Setup

| Item | Value |
|---|---|
| Base commit | `78bf6c59e1805ad5d56993322aa96107ac30583f` |
| Implementation and frozen partition commit | `bfb3e0144295baa0ffee6d44b53f3aaa2301bd0b` |
| Full record | [Zenodo 10047292](https://zenodo.org/records/10047292), DOI 10.5281/zenodo.10047292 |
| Cached subset | [Zenodo 10047263](https://zenodo.org/records/10047263), DOI 10.5281/zenodo.10047263 |
| Full archive MD5 | `fe250e5718e0a3b5df4c4ea9d58a62fe`, verified against official record metadata |
| Cached archive MD5 | `6b5524af4b15e6ba06ef2d700c0c73e0`, verified locally over 3,244,617,817 bytes |
| Original paper | [Wasserthal et al., Radiology: Artificial Intelligence (2023)](https://doi.org/10.1148/ryai.230024) |
| Dataset license | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| External source model | [Spine_Subregions](https://github.com/MICN-Lab/Spine_Subregions) pinned V1 fold 0 |
| Source job | 54495796, anest-dept-b, 2 CPU, 12 GB |
| Partition SHA-256 | `0976b782f9ec766b6a8435851b3ab7a61cfc2c3bbd43fec994283ef418215f5b` |

```bash
project=/blue/lampotan/share/vinhnguyen1/cssalt-sonogym
runtime="${project}-runtime"
artifacts="$project/artifacts"
output="$artifacts/stage1-model-b-v10-1-20261207"
cache="${project}-data/TotalSegmentator/v2.0.1-subset-10047263"
sbatch --qos=anest-dept-b --cpus-per-task=2 --mem=12G --time=00:25:00 \
  hpg/jobs/multi_anatomy_stage1_cpu.sbatch "$runtime" \
  -m workflows.multi_anatomy.stage1_landmark_v101_source \
  "$cache/Totalsegmentator_dataset_small_v201.zip" "$cache/zenodo.json" \
  "$artifacts/multi-anatomy-010738/catalog" "$artifacts" "$output"
```

### 1.3 Results

| Screening or staging item | Count |
|---|---:|
| Indexed official subset | 102 |
| Reserved IDs present in subset, metadata only | 2 |
| Documented/configured prior IDs excluded in subset | 16 |
| Unused candidates screened | 84 |
| New compatible candidates | 46 |
| Assigned and staged versioned CT sources | 24 |
| Fitting / calibration / held source assignments | 8 / 4 / 12 |
| Additional eligible replacement candidates | 22 |
| Newly downloaded bytes | 0 |

**Verdict.** Source availability and anatomy-level allocation pass.
Simulation and reference qualification determine the usable benchmark
denominator separately.

### 1.4 Reading it

- Forty-six is the audited capacity of the cached 102-case subset.
  The full 1,228-case archive was not screened.
- Eligibility and allocation use source geometry and metadata. The
  accepted candidates span a posterior skin-depth proxy of 6–94.5 mm.
- The source staging and screening process took 62.3 seconds inside a
  74-second Slurm job. Extracted selected native files use about 1.2 GiB.
- The project stores this open, licensed source cache and derived
  data on HiPerGator. The review package omits native CT volumes
  and full acquisitions. [UF HiPerGator usage policies](https://it.ufl.edu/rc/documentation/policies/hipergator-usage-policies/)
  and [UF data classification policy](https://policy.ufl.edu/policy/data-classification-policy/)
  distinguish open research data and regulated storage.

### 1.5 Files

| File | Contents |
|---|---|
| `source.json` | Official archive hash, attribution and cache receipt |
| `screening.json` | Per-candidate compatibility, exclusion reasons and fingerprints |
| `dependency_audit.json` | Historical code/data identities and verified manifest lineage |
| `partitions.json` | Fixed anatomy roles, nested fitting order and eligible replacement lists |
| `native/<case>/provenance.json` | Exact extracted CT and mask SHA-256 inventory |

## 2. Pilot and production — does the frozen measurement and reference path work?

The V10.1 case wrapper uses the existing TotalSegmentator converter,
posterior raster, frozen Model A and Spine_Subregions. Reference transfer
reuses V8.1 qualified ray matching and V9.2 supported Other rules.

**Criterion.** Pass native-to-simulator geometry, synchronized capture
and exact fused-index checks before building references. Confirm
qualified source transfer on two fitting pilot cases before releasing
the same protocol to the remaining cases.

### 2.1 Method

- Convert to the established 1.5 mm RAS grid. Preserve the body split,
  skin placement, probe orientation, acoustic labels, raster poses,
  nominal spacing and 15-lane acquisition pattern.
- Preflight verifies at least six valid samples on two or more lanes.
  V10.1 permits up to 300 seconds for cold IsaacSim preflight startup
  after one 95-second process timeout. Raster settings and the preflight
  sample criterion remain fixed.
- Use Model A F7 at 0.53 and the frozen R2/E1 semantic checkpoints.
  Rebuild raw-to-fused correspondence and verify original XYZ,
  indices and source frames. Actor manifests exclude reference paths.
- Map measured surfaces from qualified first-visible same-frame,
  same-column echoes. Use qualified ray depth, distance and exterior
  checks, vertebral ownership, conflict exclusions, CT subregion
  inference and laterality deadband. Mark unknown and boundary evidence
  separately. Qualified Other uses the existing corroborated native
  subtype protocol. It is physically separate from actor data.
- Review compact prediction-blinded panels with native CT and subregion
  overlays, selected B-mode rays and measured local geometry. Keep the
  automated source-supported and reviewed provisional tiers distinct.

### 2.2 Setup

```bash
sbatch --account=anest-dept --qos=anest-dept --partition=hpg-turin \
  --gres=gpu:l4:1 --cpus-per-task=2 --mem=14G --time=00:18:00 \
  hpg/jobs/stage1_landmark_v101_case.sbatch "$project" "$output" s1374 reference
# Run the same command for s0703, within the aggregate 4-CPU, 2-GPU cap.
```

| Item | Resolved setting |
|---|---|
| Fitting pilot | s1374 and s0703 |
| Designated later cohorts | Eight total new fitting, four new calibration and twelve new held |
| Pilot GPU | One 23 GB NVIDIA L4 per job |
| Independent evidence | Per-case source, preparation, capture, reconstruction, spine and reference seals |

### 2.3 Results

| Fitting pilot | s1374 | s0703 |
|---|---:|---:|
| Native conversion | 572.1 s | 52.5 s |
| Valid raster frames / planned | 915/915 | 902/915 |
| Observed scan lanes | 15 | 15 |
| Raw Model A returns | 119,026 | 103,092 |
| Exact fused measured vertices | 13,549 | 13,502 |
| Qualified lumbar ownership vertices | 5,354 | 4,967 |
| Complete qualified lumbar identities, vertices | 1,277 | 1,575 |
| Qualified Other vertices | 1,435 | 961 |
| Eligible TP / SAP / SP | 9 / 10 / 5 | 9 / 7 / 5 |
| Frozen B0 strict | 21/24 | 16/21 |
| Frozen B1 strict | 21/24 | 16/21 |
| Frozen B2 strict | 21/24 | 17/21 |

**Pilot verdict.** Pass. Two authorized anatomies completed geometry,
capture, Model A, qualified reference transfer and graph inference.
The prediction-blinded review supported 13/18 patches and marked 5/18
equivocal, with zero contradictory transfers. No ambiguous point gained
a new label through this review.

The new release contains 24 anatomy sessions and 305,453 measured fused vertices. The original 14 sessions and 159,902 vertices bring the combined archive to 465,355 measured fused vertices.

| New cohort | Sessions | Raw returns | Fused vertices | Fine references | Lumbar ownership | Complete identities | Identity density | Other | Unresolved | Eligible TP / SAP / SP | Sparse TP / SAP / SP |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Fitting | 8 | 798,523 | 106,808 | 29,617 | 35,744 | 8,901 | 8.3% | 9,559 | 67,632 | 56 / 49 / 35 | 0 / 9 / 0 |
| Calibration | 4 | 428,137 | 54,432 | 18,865 | 23,210 | 6,268 | 11.5% | 6,712 | 28,855 | 37 / 27 / 20 | 3 / 8 / 0 |
| Held | 12 | 1,053,513 | 144,213 | 54,900 | 51,367 | 15,695 | 10.9% | 11,163 | 78,150 | 108 / 80 / 53 | 1 / 14 / 2 |

| New cohort | Valid frames | Lane range | Native target identities | With first-visible part return | With qualifying part echo | With measured point on qualifying part ray | With transferred identity |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Fitting | 6896 | 10 to 15 | 184 | 158 | 157 | 155 | 149 |
| Calibration | 3604 | 15 to 15 | 100 | 97 | 97 | 96 | 95 |
| Held | 10193 | 8 to 15 | 300 | 266 | 264 | 263 | 258 |

The 22 successful production case runs took a median of 197 seconds each, with a range of 161 to 352 seconds. Aggregate case time was 78.8 minutes across worker slots.

| Instrumented stage | Cases | Median seconds | Range seconds | Total case-minutes |
| --- | --- | --- | --- | --- |
| Native conversion | 24 | 25.4 | 12.8 to 572.1 | 20.4 |
| Simulator application, preflight + raster | 24 | 89.0 | 48.5 to 178.0 | 39.2 |
| Model A and measured reconstruction | 24 | 3.8 | 2.2 to 4.2 | 1.5 |
| Frozen semantics and geometric baseline | 24 | 4.1 | 2.2 to 5.5 | 1.6 |
| Spine_Subregions | 24 | 21.1 | 16.4 to 43.3 | 9.0 |
| Qualified reference transfer | 24 | 14.3 | 10.5 to 37.4 | 6.1 |

The cohorts include all 24 source-compatible cases assigned to
production. All measured anatomies had eligible structure support.
s0513 had no eligible TP. s1029 had no eligible SP. Neither was
excluded. The identity observability table counts source-supported
identities by acquisition stage. Separate per-level plane intersection
counts, first interfaces, qualified echoes and matched measured
points are recorded per case in the study manifests.

Two production workers each used two CPU cores and one NVIDIA L4.
Together they processed the ten post-pilot development cases and twelve
held cases between 03:41:24 and 04:24:32 EST. Both held workers started
at 04:00:27 after the development dependencies cleared at 03:59:09.
The first development slots waited 5 minutes 14 seconds after
submission. The two CPU jobs for benchmark and blinded QC began after
production. The simulator took the most instrumented aggregate case
time. The 572-second s1374 conversion was the largest individual
conversion outlier. Reference transfer time includes the measured
integrity checks and excludes review panel rendering. These times
describe observed throughput with two worker slots.

### 2.4 Reading it

- Both pilot affine round-trip maximum errors were zero at the tested
  positions. Label projection mismatches were at most 3 and 2 pixels
  per frame, respectively. Transform drift was about 0.00011 mm or less.
- Pilot s0703 first timed out during IsaacSim startup. Its successful
  retry used a different L4 with the same acquisition physics. The
  increased process bound distinguishes infrastructure variability
  from model performance.
- s1374 spent 572 s on native conversion and 222 s in scheduled
  capture, inference and reference work. s0703 spent 53 s on
  conversion and 168 s on the equivalent successful scheduled
  capture/inference/reference job. CPU transfer with panels took
  22.3 and 17.5 s. Conversion was the largest observed outlier.
  Two paired workers perform each case end to end with two CPU
  cores and one L4 each to amortize scheduler and environment startup.
- The new samples add measured support where available. For example,
  s0703 lacks qualified observations for three target identities
  without matched first-visible part returns. The accounting retains
  native presence, observed interfaces, qualifying echoes, recovered
  measurement and final reference support separately.
- The additional blinded fitting check sampled seven patches on
  s0513, a case with 164 qualified lumbar identity vertices over
  16,384 measured vertices. Four patches corroborated source transfer
  and three remained equivocal, including the SP–lamina interface.
  No review changed a label. Three transferred TP identities remained
  below the six-point eligibility threshold. The anatomy stays in D16.

### 2.5 Files

| File | Contents |
|---|---|
| `cases/<id>/` | Geometry, acquisition, frozen inference and exact source receipts |
| `release/actor_manifest.json` | Historical exact-index and newly completed actor-compatible sessions |
| `privileged/{fitting,calibration,held}/` | Reference arrays and visibility/accounting receipts |
| `privileged/reference_policy.json` | Prediction-blinded pilot review and locked transfer policy |

## 3. Frozen comparison and scaling — does fitting diversity improve recovery?

`workflows.multi_anatomy.stage1_landmark_v101_benchmark` reproduces the
historical V10 data, establishes new calibration selection, then freezes
all held actor predictions before opening held references.

**Criterion.** Match the V10 historical evidence exactly. Retain the
85% purity, 50% and 75% coverage rules and the provisional target of
90% strict recovery per part. Evaluate selection and generalization by
independent anatomy.

### 3.0 Quantities

| Quantity | Definition |
|---|---|
| Structure-micro recall | Total matched qualifying structures divided by total eligible structures |
| Anatomy-macro recall | Mean of per-anatomy recovery fractions where the class has eligible support |
| Paired anatomy interval | Percentile interval from 10,000 paired same-anatomy bootstrap resamples |

### 3.1 Method

- Frozen B0, B1 and B2 are V10 G0, A2 and A4. Their semantic encoder,
  M1 checkpoint, graph nodes, feature extraction, graph optimization,
  model weights and decoder settings remain fixed. S2 is available
  for inspection.
- T8, T12 and T16 train the same V10 A4 logistic affinity and
  hard-mining recipe on D8, D12 and D16. The anatomy-balanced draw
  count, regularization, graph and optimizer remain matched. Seed 100 is
  the predeclared principal model. Seeds 101 and 102 measure calibration
  variability.
- Depend on the four new calibration anatomies to select an arm.
  Require preserved anatomy-macro strict and 75%-coverage recall by
  class and overall, at most three points of largest-cluster coverage
  loss per class, and no increase in mean SAP/SP fragmentation, merges
  and pure duplicates. Rank passing arms by strict macro recall,
  macro 75%-coverage recall, fewer SP merges, less burden and fixed
  arm order. B0 is the fallback.
- Freeze all evaluated checkpoints and the selection before producing
  held actor graphs and memberships. Recheck every exact-index
  actor receipt before loading held qualified references.
- Bootstrap at the independent anatomy level and retain the same
  qualified reference support across every arm. Report availability,
  strict and high-coverage recovery, purity, fragmentation, merging,
  duplicates, unsupported clusters and paired anatomy differences.
- For the unchanged V9 diagnostics, neighboring separation uses the
  nearest qualified pair from different same-part structures. The
  close-contact subset is within 8 mm. The consecutive-level subset
  compares same-side structures when applicable. Disconnected
  consolidation compares the predominant assignments of the two
  largest qualified 4 mm components per structure. Each challenge
  keeps both the scored and eligible denominators.

### 3.2 Setup

```bash
bash hpg/jobs/multi_anatomy_stage1_cpu.sbatch "$runtime" \
  -m workflows.multi_anatomy.stage1_landmark_v101_benchmark baseline "$artifacts" "$output"
sbatch hpg/jobs/stage1_landmark_v101_finish.sbatch "$project" "$output"
```

| Item | Resolved setting |
|---|---|
| B1 checkpoint SHA-256 | `1673e20d4bb52f81c2b6f6613b5d5d1af71e1ca4b0420c97d35aca25dbdc94c0` |
| B2 checkpoint SHA-256 | `12136580ca52877b0f79c98ec15fbe49ffb73cb9c09ed10972b112cd69eb9aa8` |
| Evaluation seed | Anatomy bootstrap 1012026 |
| Training seeds | 100 primary, 101 and 102 calibration variability |
| GPU use for affinity | Zero |

### 3.3 Results

The historical V10 replay reproduced all 159,902 original XYZ values
and indices, all 14 sealed graph arrays, exact memberships and scores.

| Historical replay cohort | B0 strict | B1 strict | B2 strict |
|---|---:|---:|---:|
| D8 | 133/145 | 135/145 | 136/145 |
| s1365 | 15/16 | 15/16 | 15/16 |
| Historical validation | 35/44 | 34/44 | 37/44 |
| Retrospective | 38/43 | 39/43 | 39/43 |

| Arm | Calibration strict | Calibration at 75% | Held strict | Held at 75% | Held anatomy macro | 95% macro interval | Median | SD, points | Range |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| B0 | 78/84 | 69/84 | 221/241 | 191/241 | 91.9% | 87.1% to 96.0% | 93.4% | 8.5 | 72.2% to 100.0% |
| B1 | 79/84 | 70/84 | 220/241 | 187/241 | 91.6% | 87.9% to 95.2% | 91.1% | 6.7 | 80.0% to 100.0% |
| B2 | 80/84 | 68/84 | 221/241 | 190/241 | 92.2% | 87.7% to 96.2% | 94.9% | 8.0 | 77.8% to 100.0% |
| T8 | 80/84 | 68/84 | 221/241 | 190/241 | 92.2% | 87.7% to 96.2% | 94.9% | 8.0 | 77.8% to 100.0% |
| T12 | 80/84 | 70/84 | 224/241 | 191/241 | 93.2% | 90.1% to 96.2% | 94.9% | 5.7 | 83.3% to 100.0% |
| T16 | 80/84 | 71/84 | 221/241 | 191/241 | 92.1% | 88.5% to 95.5% | 92.8% | 6.5 | 81.8% to 100.0% |

| Held anatomy | TP / SAP / SP eligible | B0 | B1 | B2 | T8 | T12 | T16 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| s0720 | 6 / 8 / 5 | 17 | 17 | 18 | 18 | 18 | 18 |
| s0726 | 10 / 5 / 5 | 17 | 16 | 19 | 19 | 19 | 19 |
| s0762 | 10 / 9 / 5 | 23 | 23 | 23 | 23 | 23 | 23 |
| s0763 | 10 / 8 / 5 | 20 | 20 | 19 | 19 | 20 | 20 |
| s0970 | 10 / 5 / 4 | 19 | 19 | 19 | 19 | 19 | 19 |
| s1029 | 5 / 4 / 0 | 9 | 9 | 9 | 9 | 9 | 9 |
| s1267 | 10 / 7 / 5 | 21 | 20 | 20 | 20 | 21 | 20 |
| s1373 | 10 / 8 / 5 | 21 | 21 | 19 | 19 | 21 | 20 |
| s1379 | 9 / 8 / 5 | 22 | 22 | 22 | 22 | 22 | 22 |
| s1400 | 10 / 5 / 5 | 20 | 19 | 20 | 20 | 18 | 18 |
| s1403 | 10 / 7 / 5 | 19 | 19 | 19 | 19 | 19 | 18 |
| s1405 | 8 / 6 / 4 | 13 | 15 | 14 | 14 | 15 | 15 |

| Arm | Part | Eligible anatomies | Strict | At 75% | Anatomy macro | Largest-cluster micro coverage | Qualified purity | Fragmented | Merged | Pure duplicates | Unsupported | Unassigned |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| B0 | TP | 12 | 104/108 | 96/108 | 96.7% | 94.5% | 94.0% | 2 | 0 | 2 | 70 | 1199 |
| B0 | SAP | 12 | 69/80 | 60/80 | 85.6% | 85.2% | 89.8% | 0 | 2 | 1 | 49 | 1126 |
| B0 | SP | 11 | 48/53 | 35/53 | 90.5% | 80.3% | 87.6% | 13 | 5 | 10 | 189 | 1717 |
| B1 | TP | 12 | 102/108 | 94/108 | 95.0% | 94.6% | 93.0% | 2 | 1 | 2 | 95 | 1081 |
| B1 | SAP | 12 | 70/80 | 60/80 | 87.0% | 85.1% | 90.2% | 0 | 1 | 1 | 59 | 1072 |
| B1 | SP | 11 | 48/53 | 33/53 | 90.9% | 79.0% | 88.0% | 17 | 9 | 11 | 292 | 1676 |
| B2 | TP | 12 | 103/108 | 96/108 | 95.8% | 94.3% | 95.1% | 2 | 0 | 2 | 165 | 1628 |
| B2 | SAP | 12 | 69/80 | 60/80 | 86.2% | 82.3% | 91.0% | 3 | 4 | 2 | 164 | 1572 |
| B2 | SP | 11 | 49/53 | 34/53 | 92.7% | 80.1% | 87.5% | 16 | 8 | 8 | 349 | 2123 |
| T8 | TP | 12 | 103/108 | 96/108 | 95.8% | 94.3% | 95.1% | 2 | 0 | 2 | 165 | 1628 |
| T8 | SAP | 12 | 69/80 | 60/80 | 86.2% | 82.3% | 91.0% | 3 | 4 | 2 | 164 | 1572 |
| T8 | SP | 11 | 49/53 | 34/53 | 92.7% | 80.1% | 87.5% | 16 | 8 | 8 | 349 | 2123 |
| T12 | TP | 12 | 104/108 | 96/108 | 96.7% | 94.5% | 94.4% | 2 | 0 | 2 | 148 | 1472 |
| T12 | SAP | 12 | 72/80 | 60/80 | 89.7% | 83.6% | 90.0% | 1 | 3 | 2 | 137 | 1545 |
| T12 | SP | 11 | 48/53 | 35/53 | 90.9% | 80.9% | 89.5% | 16 | 8 | 8 | 341 | 1999 |
| T16 | TP | 12 | 103/108 | 96/108 | 95.8% | 94.5% | 94.3% | 2 | 0 | 2 | 148 | 1497 |
| T16 | SAP | 12 | 71/80 | 61/80 | 88.5% | 83.9% | 89.8% | 1 | 3 | 2 | 131 | 1512 |
| T16 | SP | 11 | 47/53 | 34/53 | 89.1% | 81.2% | 87.5% | 18 | 9 | 6 | 332 | 1937 |

| Held comparison | Strict macro change, pp | 95% paired interval, pp | High-coverage macro change, pp | 95% paired interval, pp | Improved / tied / worse |
| --- | --- | --- | --- | --- | --- |
| B1-B0 | -0.3 | -2.4 to +2.4 | -1.6 | -3.6 to +0.0 | 1 / 8 / 3 |
| B2-B0 | +0.3 | -2.5 to +3.1 | -0.3 | -1.6 to +1.0 | 3 / 6 / 3 |
| T8-B0 | +0.3 | -2.5 to +3.1 | -0.3 | -1.6 to +1.0 | 3 / 6 / 3 |
| T12-B0 | +1.4 | -1.6 to +4.4 | +0.0 | -3.3 to +2.4 | 3 / 8 / 1 |
| T16-B0 | +0.2 | -2.8 to +3.6 | +0.0 | -2.1 to +1.7 | 3 / 5 / 4 |
| T12-T8 | +1.1 | -1.5 to +3.4 | +0.3 | -1.8 to +2.2 | 4 / 7 / 1 |
| T16-T8 | +0.0 | -2.4 to +2.0 | +0.3 | -0.9 to +1.4 | 3 / 7 / 2 |
| T16-T12 | -1.1 | -2.3 to +0.0 | +0.0 | -1.4 to +1.3 | 0 / 9 / 3 |

| Arm | Part | Near-neighbor separation | Consecutive-level separation | Disconnected consolidation |
| --- | --- | --- | --- | --- |
| B0 | TP | 0/0 of 0 | 78/78 of 85 | 34/39 of 42 |
| B0 | SAP | 0/2 of 4 | 44/46 of 56 | 27/31 of 37 |
| B0 | SP | 13/24 of 30 | 21/34 of 42 | 32/44 of 46 |
| B1 | TP | 0/0 of 0 | 78/78 of 85 | 34/39 of 42 |
| B1 | SAP | 0/2 of 4 | 46/48 of 56 | 26/31 of 37 |
| B1 | SP | 13/28 of 30 | 23/39 of 42 | 26/43 of 46 |
| B2 | TP | 0/0 of 0 | 75/75 of 85 | 33/37 of 42 |
| B2 | SAP | 0/2 of 4 | 44/46 of 56 | 25/30 of 37 |
| B2 | SP | 13/27 of 30 | 22/38 of 42 | 29/45 of 46 |
| T8 | TP | 0/0 of 0 | 75/75 of 85 | 33/37 of 42 |
| T8 | SAP | 0/2 of 4 | 44/46 of 56 | 25/30 of 37 |
| T8 | SP | 13/27 of 30 | 22/38 of 42 | 29/45 of 46 |
| T12 | TP | 0/0 of 0 | 75/75 of 85 | 34/38 of 42 |
| T12 | SAP | 0/2 of 4 | 45/47 of 56 | 27/31 of 37 |
| T12 | SP | 13/26 of 30 | 22/37 of 42 | 28/45 of 46 |
| T16 | TP | 0/0 of 0 | 75/75 of 85 | 33/38 of 42 |
| T16 | SAP | 0/2 of 4 | 44/46 of 56 | 27/31 of 37 |
| T16 | SP | 15/28 of 30 | 24/39 of 42 | 30/45 of 46 |

| Arm | G0 strict matches preserved | G0 matches lost | New strict matches | Incorrect G0 clusters repaired |
| --- | --- | --- | --- | --- |
| B1 | 217 | 4 | 3 | 4 |
| B2 | 217 | 4 | 4 | 3 |
| T8 | 217 | 4 | 4 | 3 |
| T12 | 219 | 2 | 5 | 4 |
| T16 | 216 | 5 | 5 | 4 |

| Arm | Strict macro | At 75% macro | Calibration guards |
| --- | --- | --- | --- |
| B0 | 92.6% | 81.7% | Pass |
| B1 | 93.9% | 83.0% | merged |
| B2 | 95.1% | 80.5% | overall:coverage_75:lower, SAP:coverage_75:lower |
| T12 | 95.1% | 83.0% | Pass |
| T16 | 95.1% | 84.2% | Pass |
| T8 | 95.1% | 80.5% | overall:coverage_75:lower, SAP:coverage_75:lower |

Challenges are shown as correct / scored of eligible. Purity is over
adequately referenced predicted clusters. Unsupported predictions
have insufficient qualified references for evaluation. Unassigned
counts are measured vertices within the actor-predicted part.

#### Hard supervision and affinity scaling

| Subset | Instance points | Ownership points |
| --- | --- | --- |
| D8 | 9,427 | 32,397 |
| D12 | 14,103 | 49,793 |
| D16 | 18,328 | 68,141 |

| Subset | Part | Same | Different | Owner negative | Hard same | Hard different | Hard same identities | Hard different identity pairs | Hard different owner pairs | Local verified pairs |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| D8 | TP | 8,289 (8 cases) | 2,238 (8 cases) | 9,622 (8 cases) | 624 (8 cases) | 966 (8 cases) | 40 (8 cases) | 0 (0 cases) | 22 (8 cases) | 0 (0 cases) |
| D8 | SAP | 1,705 (8 cases) | 206 (8 cases) | 14,646 (8 cases) | 105 (8 cases) | 5,169 (8 cases) | 23 (8 cases) | 1 (1 cases) | 31 (8 cases) | 1 (1 cases) |
| D8 | SP | 10,290 (8 cases) | 3,840 (8 cases) | 7,696 (8 cases) | 3,959 (8 cases) | 2,333 (8 cases) | 38 (8 cases) | 23 (7 cases) | 32 (8 cases) | 7 (4 cases) |
| D12 | TP | 13,305 (12 cases) | 3,278 (11 cases) | 14,227 (12 cases) | 1,249 (12 cases) | 1,783 (12 cases) | 65 (12 cases) | 1 (1 cases) | 39 (12 cases) | 0 (0 cases) |
| D12 | SAP | 2,616 (12 cases) | 312 (11 cases) | 22,658 (12 cases) | 174 (11 cases) | 7,945 (12 cases) | 38 (11 cases) | 2 (2 cases) | 45 (12 cases) | 2 (2 cases) |
| D12 | SP | 14,617 (12 cases) | 5,098 (11 cases) | 11,609 (12 cases) | 5,973 (12 cases) | 3,596 (12 cases) | 54 (12 cases) | 33 (10 cases) | 50 (12 cases) | 14 (6 cases) |
| D16 | TP | 16,725 (16 cases) | 3,938 (15 cases) | 20,420 (16 cases) | 1,944 (16 cases) | 2,658 (16 cases) | 85 (16 cases) | 1 (1 cases) | 52 (16 cases) | 0 (0 cases) |
| D16 | SAP | 3,439 (16 cases) | 430 (15 cases) | 31,960 (16 cases) | 236 (15 cases) | 11,057 (16 cases) | 49 (15 cases) | 3 (3 cases) | 62 (16 cases) | 3 (3 cases) |
| D16 | SP | 20,663 (16 cases) | 7,148 (15 cases) | 15,399 (16 cases) | 8,644 (16 cases) | 4,472 (16 cases) | 70 (16 cases) | 44 (14 cases) | 66 (16 cases) | 16 (7 cases) |

| Arm | Part | Calibration hard-edge AP | Hard positives correct | Hard negatives correct | Fitting out-of-fold hard-edge AP |
| --- | --- | --- | --- | --- | --- |
| T8 | TP | 58.1% | 496/731 | 498/771 | 82.3% |
| T8 | SAP | 4.9% | 35/43 | 2144/3326 | 8.6% |
| T8 | SP | 78.3% | 1678/2744 | 919/1458 | 76.8% |
| T12 | TP | 54.7% | 499/731 | 442/771 | 74.9% |
| T12 | SAP | 4.2% | 40/43 | 1944/3326 | 5.7% |
| T12 | SP | 76.3% | 1741/2744 | 789/1458 | 75.6% |
| T16 | TP | 55.8% | 490/731 | 466/771 | 74.1% |
| T16 | SAP | 4.4% | 40/43 | 1878/3326 | 4.8% |
| T16 | SP | 77.3% | 1819/2744 | 790/1458 | 78.5% |

Each relationship cell gives the graph or independent-unit count
followed by the number of contributing anatomies. Complete identity
pairs and ownership pairs are separate supervision tiers. Local
verified pairs count independent anatomical contacts. D16 adds two
local complete-reference SAP contacts and nine SP contacts over D8.
Independent identities supplying hard positives increased from
40 to 85 for TP, 23 to 49 for SAP and 38 to 70 for SP. The fitting
sampler used the same 4,096 draws per class and target in all arms.
T8 seed 100 reproduced the archived A4 scaler and coefficients exactly.
The three seeds produced equal strict calibration macro recovery
within each subset. The T8 macro 75% coverage scores spanned 80.5–81.7%.
T12 and T16 each reproduced 83.0% and 84.2%, respectively, across the
three seeds.

### 3.4 Reading it

- **Calibration changed the selected arm.** The archived s1365 decision
  selected A2 after A4 incurred one additional SP merge. On the four
  new calibration anatomies, B2 added no SP merges and removed one on
  s0928. B2 failed the 75%-coverage guard overall and for SAP. B1
  added one SP merge on s0915 and failed the merge guard. The frozen-only
  selection was B0. T16 passed all guards and had the best high-coverage
  result among the tied strict-recall scaling arms. The leave-one-out
  decision retained T16 three times and chose T12 when s0928 was omitted.
  Selection is still sensitive to anatomy. The historical V10 decision
  stays fixed.
- **More fitting anatomy increased supervision and changed the operating
  tradeoff.** Compared with T8, T16 recognized 40/43 versus 35/43 SAP
  hard-positive calibration edges and 1,819/2,744 versus 1,678/2,744 SP
  positives. SAP hard-negative accuracy fell from 2,144/3,326 to
  1,878/3,326 and SP fell from 919/1,458 to 790/1,458. Hard-edge
  average precision on the same calibration examples changed from
  58.1% to 55.8% for TP, 4.9% to 4.4% for SAP and 78.3% to 77.3%
  for SP. The larger fitting cohort increased positive sensitivity.
  It did not improve edge discrimination uniformly.
- **Held recovery did not improve reliably with training size.** T12
  recovered 224/241, three more structures than T8. The paired strict
  anatomy-macro difference was +1.1 points with a 95% interval of
  −1.5 to +3.4. T16 tied T8 in strict recovery and added one match at
  75% coverage. T16 improved SAP from 69/80 to 71/80 against G0 and
  lost one TP and one SP. The best held aggregate arm was T12. This
  descriptive comparison leaves the calibration-selected arm fixed.
- **The new anatomies exposed substantial SP tradeoffs.** T16
  separated 15/28 scored close SP neighbors versus 13/24 for G0, out
  of 30 eligible pairs. SP fragmentation increased from 13 to 18,
  merges from 5 to 9 and recovery at 75% coverage fell from 35/53
  to 34/53. In the accounting for T16, five of six strictly missed SP
  structures overlapped a merged prediction, compared with two of
  five misses for G0. SP semantic support was identical across arms.
  The changes implicate grouping on the same measured evidence.
  SAP still supplies only four eligible held close-neighbor pairs.
  Every arm separated 0/2 scored pairs.
- **Engineering target and next experiment.** T16 reaches 103/108
  TP, 71/80 SAP and 47/53 SP on the held cohort. T12 reaches 90%
  SAP micro recall with 72/80 and has 89.7% SAP anatomy-macro recall.
  Higher-coverage SP recovery remains substantially below strict
  recovery. Independent data scaling is justified for measuring that
  variability and underrepresented difficult boundaries. This study
  does not show that more acquisitions under the same protocol
  consistently improve clustering. The current representation
  remains insufficient for reliable sacrum-anchored counting.
- **Scope of the estimate.** The held anatomies are unused under the
  recorded SonoGym training and selection lineage. Unknown cross-source
  aliases and external annotation-model dependencies limit the claim.
  The intervals resample twelve anatomies with the shared references.
  The findings describe simulated, measured posterior surfaces.

### 3.5 Files

| File | Contents |
|---|---|
| `benchmark/legacy_reproduction.json` | Exact frozen historical array and score replay |
| `benchmark/hard_supervision.json` | D8/D12/D16 relationship and independent anatomy/identity counts |
| `benchmark/training.json`, `benchmark/checkpoints/` | Training manifests, curves, model weights and seed variability |
| `benchmark/calibration.json`, `benchmark/selection.json` | Four-anatomy selection and leave-one-anatomy-out diagnostic |
| `benchmark/freeze.json`, `benchmark/evaluation.json` | Held actor seal and qualified held benchmark |

## 4. Verification and handoff

**Regression.** The final 191-test suite passed on Slurm job 54498479.
The historical replay reproduced 159,902 measured vertices and graph
memberships across 14 sessions. Actor release verified the new source,
acquisition and raw-to-fused receipts. The exported 24 new maps verified
all 305,453 XYZ coordinates and indices through NPZ, CSV and PLY. The
actor payloads omit offline reference arrays.

**Browser.** Job 54497488 opened both actor and evaluator indexed
pages for s0358, s0885 and s0720 in native Chromium. Each tested rotation,
pan, zoom, instance selection, graph edge inspection and twelve graph
display modes. All three reported WebGL error code zero. Chromium used
the established ANGLE SwiftShader runtime. Measured comparison panels
include s1405, where strict recovery increased from 13/18 to 15/18,
and s1400, where SP recovery declined from 5/5 to 3/5.

**Execution receipts.** Source screening began at 03:15:41 EST.
Training, selection, prediction freeze and held scoring completed
in CPU job 54497486 at 04:29:26. Browser verification ended at
04:33:48, 1 hour 18 minutes after source screening began.
Slurm receipts record the pilot startup failure and successful retry.
At packaging time the shared data directories used about 1.2 GiB for
native assets, 7.0 GiB for per-case preparation and acquisition,
15 MiB for the separate released reference folder, 267 MiB for the
benchmark, and 352 MiB for the uncompressed review pages and maps.

Open `review/index_actor.html` for frame/lane filtering, actor instances,
graph affinities and refinement operations. Open `review/index.html` for
the separate reference and error layers. Each index loads a session only
when selected. The numerical maps preserve exact XYZ and original indices.
The browser display uses the existing V10 0.1 mm visualization grid.

The full versioned release is at
`/blue/lampotan/share/vinhnguyen1/cssalt-sonogym/artifacts/stage1-model-b-v10-1-20261207/release/actor_manifest.json`.
Reference manifests and arrays are under `privileged/{fitting,calibration,held}/`
beside the release, with the historical V8.2 arrays at their prior paths.
`REPRODUCE.md` describes archive and dataset verification.

Download the review ZIP from PowerShell with the established HiPerGator
login. The ZIP keeps the review maps and their checksums with the report.

```powershell
scp "vinhnguyen1@hpg.rc.ufl.edu:/blue/lampotan/share/vinhnguyen1/cssalt-sonogym/artifacts/stage1-model-b-v10-1-20261207/MODEL_B_V10_1_REVIEW.zip" "$env:USERPROFILE\Downloads\MODEL_B_V10_1_REVIEW.zip"
```

Phase 1 remains open. Clinical validation is `NOT_ESTABLISHED`.
