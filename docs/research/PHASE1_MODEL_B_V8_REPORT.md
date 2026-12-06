# Model B V8 anatomical part instance clustering

Recover individual measured TP, SAP and SP structures using frozen R2-61 semantics and measured geometry. Sacrum stays a separate semantic structure. The actor assigns anonymous identifiers.

## Result

**Selective splitting improves measured structure recovery. The calibration-selected C1 remains below the 90% target and is not ready for complementary TP/SAP counting.**

| Cohort | Same reference denominator | Historical C0 | Selected C1 | Reference subdivision and consolidation |
|---|---:|---:|---:|---:|
| Calibration s1365 | 16 | 12/16 (75.0%) | 13/16 (81.3%) | 15/16 (93.8%) |
| Retrospective | 43 | 34/43 (79.1%) | 36/43 (83.7%) | 42/43 (97.7%) |

Historical checkpoints, Model A clouds, acquisition, reference masks and selected anatomical partitions stay frozen. The retrospective sessions come from two previously examined anatomies. Phase 1 remains incomplete. Phase 2 was not initiated. Clinical validation remains **NOT_ESTABLISHED**.

## 1. Reference and historical baseline — which individual structures are supported?

`stage1_landmark_v8_audit` reproduces baseline arrays and seals the reference and measured feature audit before evaluation of new clustering arms.

**Criterion.** Preserve original vertex identity and qualified masks. Match anonymous clusters one-to-one by part, qualified purity ≥0.85 and coverage ≥0.50. Also report ≥0.75 coverage. The 90% research target uses all eligible references.

### 1.0 Quantities

| Quantity | Definition |
|---|---|
| Part instance | [V8 anatomical part instance](../notation.md#v8-anatomical-part-instance) |
| Strict recall | [V8 structure recovery](../notation.md#v8-structure-recovery) |
| Comparisons | [V8 clustering comparisons](../notation.md#v8-clustering-comparisons) |

### 1.1 Method

An eligible measured reference has ≥6 qualified vertices for one owner, part and applicable side, including disconnected evidence. SP uses its midline reference. A cluster's qualified purity uses all verified anatomical memberships within it, including verified Sacrum contamination. Unlabelled, unresolved S1, and unknown-side TP/SAP are not taken as positive or negative membership. A cluster with fewer than six qualified vertices is flagged as unsupported. Part recall by reference side is reported separately from matching the actor's side. Conditional recall uses the same purity criterion and the correctly recognized semantic portion for coverage, with ≥6 correctly recognized reference vertices per eligible structure.

C0 is the original 4 mm same-class connected-component extraction at R2-61 probability ≥0.60 and ≥6 vertices. V7-consolidated represents the historical grouping of pre-count eligible observations. Q0-observations pools the frozen Q0 sequence observations after the archived proposal subdivision, with counting assignments omitted. The original V7.3 Q0 arrays are regenerated and checked for exact equality on all ten sessions. Q0 counts and V8 recalls use different denominators.

Flag substantial fragmentation when at least two clusters each contain ≥3 and ≥18% of the qualified points for one reference. Flag substantial mixing when at least two references each contribute ≥3 points and ≥18% of the qualified membership of one cluster. Record smaller or unknown patches separately.

### 1.2 Setup

| Item | Value |
|---|---|
| Base and historical receipt | `f74c48d45f3f413d33e9e115c4e669c0be6bee89`, V7.3 archived ZIP and SHA-256 verified |
| Fitting | s0010, s0878, s0461, s1361, s0058, s1391 |
| Calibration | s1365 |
| Retrospective | s1336, s1082 original and s1082 recovery |
| Baseline job | 54448530, HiPerGator `anest-dept`, `anest-dept-b`, `hpg-default`, 4 CPUs, 12 GB, CPU-only |
| Runtime | Archived `$rt/envs/sonogym/bin/python` Python 3.10, NumPy, SciPy, original PyTorch runtime |
| Medical-technical reference | `MBB_POC_MEDICAL_TECHNICAL_REFERENCE_v1.0.md`, SHA-256 `fb402b21569c04a0b0ec868a81104d9a87378f9cde9d9b509aebda16a736ea71` |

Set the archived paths from the V8 implementation checkout. Use a new output directory for reproduction.

```bash
root=/blue/lampotan/share/vinhnguyen1/cssalt-sonogym
art="$root/artifacts"
rt="${root}-runtime"
source="$art/stage1-3d-landmark-detection-20261204"
v6="$art/stage1-model-b-v6-20261204"
old="$art/stage1-model-b-v7-20261205"
base="$art/stage1-model-b-v7-3-20261205"
out="$art/stage1-model-b-v8-reproduction"
mkdir -p "$out"
sbatch --parsable --job-name=sg-v8-audit --qos=anest-dept-b --cpus-per-task=4 --mem=12G \
  --time=00:05:00 --output="$out/audit-%j.log" hpg/jobs/multi_anatomy_stage1_cpu.sbatch \
  "$rt" -m workflows.multi_anatomy.stage1_landmark_v8_audit "$source" "$v6" "$old" "$base" "$out"
```

All 107,125 points were retained for actor input and output. Reference-bearing analysis used fitting and s1365 until actor outputs were frozen. The denominator rule was fixed in the repository evaluation protocol before developing split and merge settings.

### 1.3 Results

| Cohort | Qualified measured TP / SAP / SP references | C0 strict TP / SAP / SP | V7 consolidated | Q0 observations |
|---|---|---|---|---|
| Fitting | 42 / 32 / 28 | 42 / 20 / 15 | 42 / 20 / 14 | 42 / 24 / 14 |
| Calibration | 6 / 5 / 5 | 5 / 5 / 2 | 5 / 5 / 2 | 5 / 5 / 2 |
| Retrospective | 21 / 13 / 9 | 21 / 9 / 4 | 21 / 9 / 4 | 21 / 9 / 4 |
| All measured sessions | 69 / 50 / 42 | 68 / 34 / 21 | 68 / 34 / 20 | 68 / 38 / 20 |

There are **161** qualified session-structure observations and **155** distinct verified anatomy-and-identity combinations across repeated sessions. The distinct counts are **65 TP, 48 SAP and 42 SP**. Ten additional SAP identities have fewer than six qualified vertices within their session. Across the clouds, 3,531 S1 vertices remain unresolved. The 26,072 verified lumbar vertices without a qualified part label and 42,291 other vertices without qualified lumbar or sacral ownership stay outside part-instance scoring. The actor receives the whole measured cloud, including unresolved and sparse returns.

Historical C0 has five fragmented TP references and zero substantially mixed TP clusters. SAP has two fragmented references and five mixed clusters. SP has six fragmented references and ten substantially mixed clusters. SAP and SP misses are mainly associated with multi-structure mixing. TP is more affected by fragmentation and insufficient semantic coverage in a single calibration structure.

**Verdict: baseline reproduction passes.** Historic clustering on the new denominator recovers 123/161 structures.

### 1.4 Reading it

- Positive structure references consist of qualified measured returns. Anatomical identities with no qualified return are outside the denominator.
- A C0 cluster can contain an entire qualified structure and still fail purity because it also contains another structure.
- Unsupported predictions are unjudged. They are not counted as confirmed false positives.

### 1.5 Files

| File | Contents |
|---|---|
| `baseline_clustering.json` | Exact reproduction, reference support, baseline scores, oracle scores and measured feature distributions |
| `reference_accounting.json` | Separate counts for qualified part ownership, verified Sacrum, unresolved S1, unknown owner, and unverified lumbar part or side |
| `protocol/evaluation.json` | Eligibility and recovery definitions |

## 2. Measured feature audit — what separates fragments and merged structures?

`stage1_landmark_v8_audit` compares nearby pairs and graph edges within verified mixed components.

**Criterion.** Use geometry supported on fitting data. Run provenance or learned affinity only with evidence that can improve the structure-level task.

### 2.1 Method

Use original 4 mm components. Require ≥3 qualified vertices and ≥85% dominant qualified reference for a pair label. Keep both positive and negative pairs within 50 mm longitudinal, 22 mm lateral and 25 mm posterior center displacement. Compare minimum measured separation, 15th percentile bidirectional nearest-surface distance, displacement by axis, overlap, extent, and robust differences in part dimensions. At 5 and 9 mm, estimate unoriented normals, curvature and planarity from up to 32 same-semantic neighbors. Retain a normal only where ≥6 returns and the measured eigenvalue distribution support a plane.

For original component edges of length ≤4 mm, compare within-owner and cross-owner spanned edges where both endpoints have qualified membership. Audit density and normal compatibility separately. Count shared raw frame/lane observations using verified raw-to-fused membership. Retain actual region boundaries and original measured data in figures and the interactive maps. Frame gap is computed within a common lane.

### 2.2 Setup

The fitting and calibration audits ran in job 54448530 with the same data and command as §1.2. Separability summaries use fitting anatomies only. The raw per-session evidence is in `baseline_clustering.json`.

### 2.3 Results

| Part | Fitting same / different pairs | Median longitudinal gap, same / different mm | Median 15th percentile surface gap, same / different mm | Measured interpretation |
|---|---:|---:|---:|---|
| TP | 5 / 40 | 3.7 / 31.0 | 7.9 / 22.7 | Small longitudinal displacement and tangent continuation jointly support merging close fragments |
| SAP | 1 / 15 | 6.0 / 31.1 | 6.0 / 16.1 | One positive pair is insufficient to fit a merge affinity |
| SP | 10 / 29 | 11.5 / 31.4 | 14.1 / 17.7 | Longitudinal separation is stronger than surface gap alone. Large depth offsets can occur within one SP. |

Low longitudinal displacement separates the verified fitting pairs more consistently than centroid distance or surface gap for SP. For TP, 9 mm tangent continuation is informative in the five eligible positives. Normal agreement and curvature are weak or scale-sensitive for SP fragments. Within SP components, the **40** qualified cross-owner edges have median length **3.60 mm**, reliable-normal agreement **0.85**, and local neighbor count **23**. The **16,755** within-owner edges have medians **2.65 mm**, **0.98**, and **28** respectively. Only **four** qualified SAP cross-owner edges were visible in the fitting samples. Those edge normals do not establish a reliable SAP splitter. The candidate splitter therefore requires both a density valley and a weak local cut.

TP and SAP positive fragment pairs often lack common frames or lanes. SP frame/lane signals overlap considerably. The TP historical strict fitting score already reaches 42/42, and the incremental effect of provenance is untested. No C4 or C5 was run. Five TP, one SAP and ten SP positive pairs and the within-region origin of the largest SAP/SP errors do not support learning an anatomy-separated affinity that addresses the main bottleneck.

**Verdict: measured geometry supports a bounded split and merge comparison.** Strong apparent single-feature separation on these sparse verified pairs is a fitting diagnostic and does not establish performance on ambiguous unlabelled boundaries.

### 2.4 Reading it

- Strongly separated selected positives can coexist with ambiguous mixed regions that never produced a separate candidate pair.
- Scan-lane and frame provenance remains visible to assist inspection. Its incremental contribution remains unverified.
- Weak local connectivity and a density valley provide evidence for a split. A valley alone is insufficient.

### 2.5 Files

| File | Contents |
|---|---|
| `baseline_clustering.json` | Per-pair features, within-region edges, quantiles and ROC area by part |
| `fitting_feature_distributions.png` | Individual measured pair values by part |

## 3. Controlled clustering — does splitting or merging improve observed structure recovery?

`stage1_landmark_v8_study` evaluates C0–C3 on fixed references, seals the s1365 selection, writes all actor outputs and scores retrospective labels afterwards.

**Criterion.** At least 90% strict recall for each part, at least 85% qualified purity with 90% preferred, high surface coverage and reduced fragmentation and mixing.

### 3.1 Method

C1 searches 2 mm-spaced longitudinal cuts within SAP or SP components. Require measured span ≥19 mm, two sides each ≥16 points and at least 15% of the component, and ≥8 measured points on each cut shoulder. In the 4 mm radius graph, require a density ratio ≤0.48 and crossing affinity relative to local internal affinity ≤0.16. Supported normal disagreement can weaken a graph edge. Protect coherent tangent-continuous sheets and require each accepted side's largest connected measured subgraph to represent at least 80% of its vertices.

C2 merges TP or SP only with compatible measured geometric sides, bounded longitudinal and posterior extent, robust surface separation, and sufficiently supported normal continuation. TP limits are 9 mm longitudinal displacement, 10 mm minimum separation, 12 mm robust gap and 25 mm combined robust longitudinal span. SP limits are 18.5, 15, 18 and 30 mm. Use complete-link evidence and recheck the combined span, preserving uncertain alternatives separately. Do not rejoin split siblings in C3. SAP merging is disabled given the fitting evidence.

Select by s1365 strict matches, 75%-coverage matches, fewer substantially mixed clusters, fewer excess fragments and simpler arm. Selection excludes oracles. Oracle-Split partitions substantial qualified owners while preserving unqualified points separately. Oracle-Merge pools dominant compatible references across fragments. These evaluator-only versions preserve semantic predictions and measured points.

### 3.2 Setup

Study job 54449386 ran on the same CPU allocation with coding, thresholds and evaluation definitions sealed before retrospective scoring. The V8 preflight tests use measured-scale examples based on the fitting audit.

```bash
PYTHONPATH="$rt/envs/stage1-python:$PWD:$PWD/workflows/two_stage_navigation:$PWD/source/spinal_surgery/spinal_surgery/evaluation" \
  OPENBLAS_NUM_THREADS=1 "$rt/envs/sonogym/bin/python" -m unittest -v tests.test_stage1_landmark_v8
study_job=$(sbatch --parsable --job-name=sg-v8-study --qos=anest-dept-b --cpus-per-task=4 --mem=12G \
  --time=00:06:00 --output="$out/study-%j.log" hpg/jobs/multi_anatomy_stage1_cpu.sbatch \
  "$rt" -m workflows.multi_anatomy.stage1_landmark_v8_study "$source" "$v6" "$old" "$base" "$out")
```

### 3.3 Results

| Arm | Fitting strict | Calibration strict / 75% | Retrospective strict / 75% |
|---|---:|---:|---:|
| C0 | 77/102 | 12/16 / 10/16 | 34/43 / 33/43 |
| **C1** | **85/102** | **13/16 / 11/16** | **36/43 / 35/43** |
| C2 | 76/102 | 12/16 / 10/16 | 34/43 / 33/43 |
| C3 | 84/102 | 13/16 / 11/16 | 36/43 / 35/43 |
| Oracle-Split | 99/102 | 15/16 / 13/16 | 42/43 / 41/43 |
| Oracle-Merge | 77/102 | 12/16 / 12/16 | 34/43 / 33/43 |
| Oracle-Split-Merge | 99/102 | 15/16 / 15/16 | 42/43 / 41/43 |

| Part | C1 calibration strict / 75% | C1 retrospective strict / 75% | C1 conditional strict, calibration / retrospective | Mean qualified purity, calibration / retrospective |
|---|---:|---:|---:|---:|
| TP | 5/6 / 4/6 | 21/21 / 21/21 | 6/6 / 21/21 | 87.3% / 87.5% |
| SAP | 5/5 / 5/5 | 10/13 / 9/13 | 5/5 / 11/13 | 100.0% / 89.7% |
| SP | 3/5 / 2/5 | 5/9 / 5/9 | 3/5 / 5/9 | 82.3% / 85.4% |

Qualified purity averages scoreable predicted clusters with ≥6 verified points, including those that failed the primary matching cutoff. For C1, retrospective recall is 6/6 on s1082 original, 14/16 on s1082 recovery and 16/21 on s1336. Pooling the two s1082 sessions before the anatomy mean gives **83.5% anatomy-macro recall**. TP-L, TP-R, SAP-L and SAP-R retrospective recalls by reference side are **13/13, 8/8, 7/8 and 3/5**. Exact actor side agrees for **5, 8, 2 and 3** of those matched groups respectively. Strong anonymous TP recovery leaves substantial left-side identification uncertainty.

| Right target reference | Historical C0, points in strict match | C1, points in strict match | Oracle-Split-Merge |
|---|---:|---:|---:|
| L4_TP_R | 112/115 | 112/115 | 112/115 |
| L4_SAP_R | 38/64 | 38/64 | 64/64 |
| L5_TP_R | 57/58 | 57/58 | 57/58 |
| L5_SAP_R | 0/48 | 47/48 | 47/48 |
| Combined | 207/285 | 254/285 | 280/285 |

These right-target numbers measure anonymous membership. Absolute labeling has not been evaluated or emitted.

**Verdict: C1 improves recovery and remains below target.** C1 leads C3 on the frozen selection only through the simplicity tie-break. Merging improves some structure coverage without improving strict calibration or retrospective recall. Across ten sessions, C2 improves TP from 66 to 67 matches at ≥75% coverage and reduces fragmented TP references from five to one, with zero substantial TP merges. SP merging improves best-cluster coverage from 3,702 to 3,774 of 4,098 points and reduces fragmented SP from six to four, while strict SP recovery drops from 21 to 20 of 42. C3 gains relative to C0 and does not gain strict recall beyond C1 on the calibration or retrospective cohorts.

### 3.4 Reading it

- C1 cuts some meaningful SAP boundaries. Fitting SAP strict recall rises from 20/32 to 28/32, with substantial mixed SAP clusters across all sessions decreasing from five to three. Fragmented SAP references remain at two. C1 increases fragmented SP references from six to seven across all sessions.
- The calibration TP miss is L5 left. Only 24/60 qualified points have the frozen TP semantic class, making 50% surface coverage impossible without fixing semantics. The two missed SP references retain 212/226 L4 and 107/135 L5 points in one cluster with only 66.3% dominant qualified purity. The latter is a clustering and boundary problem.
- On s1336, C1 leaves a SAP region containing 26 qualified L4 right and ten qualified L3 right points. L3 left SAP has six correctly recognized points out of 16. Four retrospective SP references remain missed, including the merged L4/L5 SP pairs on s1336 and s1082 recovery.
- C1 outputs 693 anonymous clusters across all sessions. Of these, 507 lack six qualified vertices. There are 5,868 measured vertices without an anatomical cluster, with Sacrum recorded separately. Unsupported clusters remain available for inspection.
- Reference subdivision and consolidation recover 42/43 retrospectively and all nine retrospective SP references without changing frozen measured geometry. Existing measured evidence has substantial headroom. Current graph evidence fails to isolate several broad or ambiguous SP/SAP boundaries. The remaining SAP semantic miss illustrates a distinct failure mode. No additional acquisition requirement is established.
- Stop before complementary TP/SAP counting. SAP is below the recall target, SP is below the target by a wider margin, and side evidence is weak for several correctly recovered left-side structures.

### 3.5 Files

| File | Contents |
|---|---|
| `calibration.json`, `predictions.json`, `evaluation.json` | Ranking, frozen configuration, actor receipts, reference statistics and all arm scores |
| `actor/<session>.npz`, `actor/<session>.json` | Full per-arm actor-only arrays and measured evidence on HiPerGator |
| `protocol/clustering.json` | Resolved split/merge parameters and conditional dispositions |

## 4. Review archive — can the structures and measured geometry be inspected?

`stage1_landmark_v8_review` reuses the V7.3 WebGL renderer and measured provenance controls. The packaging module verifies the archive contents and original measured arrays separately.

**Criterion.** Show all ten scenes with anonymous actor identities, physically separate reference data, exact numerical coordinates and indices, native WebGL verification and ZIP integrity.

### 4.1 Method

Use the same measured WebGL camera and semantically colored fused cloud. Toggle the individual C0–C3 maps, original connected components, split/merge events, evidence, unassigned points and evaluator-only reference identities and errors. Source component, measured frame/lane membership, event history and unresolved alternatives remain inspectable. Figures compare original, fragmented and mixed references, actual C3 measured predictions and remaining errors.

### 4.2 Setup

```bash
sbatch --parsable --dependency=afterok:"$study_job" --time=00:05:00 --output="$out/review-%j.log" \
  hpg/jobs/stage1_landmark_v8_review.sbatch "$rt" "$source" "$v6" "$old" "$base" "$out"
PYTHONPATH="$rt/envs/stage1-python:$PWD:$PWD/workflows/two_stage_navigation:$PWD/source/spinal_surgery/spinal_surgery/evaluation" \
  "$rt/envs/sonogym/bin/python" -m workflows.multi_anatomy.stage1_landmark_v8_package "$source" "$v6" "$out"
(cd "$out" && sha256sum -c MODEL_B_V8_REVIEW.zip.sha256 && unzip -tq MODEL_B_V8_REVIEW.zip)
```

The executed artifact root is `$art/stage1-model-b-v8-20261206`. Preserve the Slurm accounting receipt and review instructions in the artifact directory before packaging.

### 4.3 Results

**Verdict: review engineering checks pass.** Export job 54450673 passed 46 regression tests and five further exact-membership regressions on measured fitting geometries. The native Chromium rerun 54451614 verified both HTML files in WebGL 1.0 with ANGLE SwiftShader. It exercised all ten scenes, anonymous label selection, rotation, pan, zoom, frame/lane and anatomical part filtering, comparison layers and evaluator isolation. WebGL reported zero errors.

All 107,125 original coordinates and measured indices were verified independently in CSV, NPZ and PLY. The actor packager also checks that no reference arrays appear in the actor HTML. The archive verifies every payload checksum and ZIP CRC.

The initial review invocation passed tests and stopped before export due to an obsolete positional argument. The next invocation exported maps and measured regressions. The native rerun corrected the readiness probe for the V8 cluster summary element.

### 4.4 Reading it

- Open the actor HTML for anonymous grouping and geometric evidence. Open the separate evaluator file and select **Offline evaluator** for qualified identities, purity, coverage and errors.
- Use the cluster index, source component and immutable measured vertex index for programmatic inspection.

### 4.5 Files

| File | Contents |
|---|---|
| `anatomical_part_clusters_actor.html`, `anatomical_part_clusters.html` | Standalone measured 3D review |
| `maps/<session>/` | CSV, NPZ, colored PLY and anonymous membership manifest |
| `*_before_after.png`, `fitting_feature_distributions.png` | Measured comparisons and separability figures |
| `viewer_test.json`, `native_webgl_review.png`, `regression.txt`, `measured_regression.json` | Native rendering and measured-scale tests |
| `MODEL_B_V8_REVIEW.zip`, `MODEL_B_V8_REVIEW.zip.sha256` | Integrity-checked archive and detached digest |
