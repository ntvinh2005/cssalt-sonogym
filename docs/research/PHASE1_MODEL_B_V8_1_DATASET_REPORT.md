# Model B V8.1 measured anatomical dataset expansion

This campaign expands the observed posterior ultrasound dataset and the offline references for TP, SAP, SP and Sacrum. It preserves V8 clustering, Model A, R2-61, E1-61, the historical reconstructions and the original split.

## Result

**V8.1 delivered 13 usable recorded anatomies, 14 measured sessions and 159,902 fused vertices. The fitting cohort grew from six to eight.**

| Step | Criterion | Result | Verdict |
|---|---|---|---|
| Anatomy scaling | Preserve historical roles and the reserves | 4/4 newly processed anatomies, including two fitting and two historical validation | Delivered largest installed authorized cohort |
| Reference expansion | Qualified and reproducible measured evidence | 56,676/159,902 fine-labelled vertices, including 48 individually reviewed historical additions | Delivered provisional simulator references |
| Affinity preparation | Verified pairs across anatomies and explicit uncertainty | 246 positive and 822 negative pairs, 174 ambiguous. No new independent within-component boundary | Suitable for a bounded future pilot, with limited SAP boundary support |
| Review | Original coordinates and isolated evaluator data | 14 session manifests and seven interactive development scenes | See §4 for integrity and native test results |

Clinical validation remains **NOT_ESTABLISHED**. Phase 1 remains open. No model was trained.

## 1. Anatomy inventory and measurement

`stage1_landmark_v81_prepare` inventories the installed sets and prepares the established posterior raster. The pilot and follow-on jobs use `stage1_scaled_capture.sbatch` and the frozen inference entry points.

**Criterion.** Preserve the historical and reserved memberships. Acquire synchronized frames and retain the source-to-measurement correspondence for every added anatomy. D12 and D24 require twelve and twenty-four authorized fitting anatomies respectively.

### 1.1 Method

- Inspect the twelve installed SonoGym cases and the twelve locally extracted TotalSegmentator v2.0.1 cases. Classify by the Phase 3.1 split and the external reserve list before opening anatomy content. v3.0.0 is present as release metadata only.
- Use s0014 and s0015 for the new fitting pilot. Their installed CT is on the existing 1.5 mm RAS simulator grid. Keep s0629 and s1371 in historical validation. Both had shortened prior sweeps and were already development-exposed. The prior archives lack a compatible posterior raster for either.
- Check CT content and translation-normalized L5 voxel fingerprints for exact duplicates across available development cases. Patient identifiers across dataset releases cannot be reconciled from the metadata.
- Retain 15 scan lanes from −42 to +42 mm at 6 mm spacing and −90 to +90 mm longitudinal coverage at 3 mm spacing. Use the frozen 0.5 mm image sampling, nominal angle `1.5707963267948966` radians and the existing synchronized B-mode and pose path.
- Keep the simulator's configured skin placement and native affine in the provenance. The frozen Model A actor receives only calibrated public ultrasound and pose data. Cranial is negative robot X, right is positive robot Y and posterior is positive robot Z.
- Keep root partitions and raw acquisition manifests attached to the original session. s1082 and s1082 recovery remain one historical anatomy with separate measured sessions.

### 1.2 Setup

| Item | Value |
|---|---|
| Base revision | `a8e9e458801ffdd5439fd97158984c0e9eef4456` |
| V8.1 implementation | `4ef0551` and any verification amendments in the branch |
| Frozen Model A for added anatomies | `stage1-3d-landmark-detection-20261204/model_a/F7`, SHA-256 `d496f3c393c5a1603faf08053dc0022c68590d8db0450b11f3937ad36771d7bb`, threshold 0.53 |
| Model A fitting, checkpoint selection and calibration dependencies | s0010, s0878, s0461, s1361, s0058, s1391 |
| Semantic dependencies | Frozen R2-61 and E1-61 use the original six fitting anatomies and s1365 for calibration |
| Capture seed | `2026126100 + 4 × case index` for raster, with one added for preflight |
| Anatomy preparation | 54453963 |
| Fitting capture and frozen inference | 54454203, 54454204, 54454432, 54454433 |
| Historical-validation capture and processing | 54454893, 54454894 |

Paths are relative to `/blue/lampotan/share/vinhnguyen1/cssalt-sonogym/artifacts` where indicated. The exact preparation, inference, replay and review invocations are in the archive's `REPRODUCE.md`. The protocol is `experiments/multi_anatomy/stage1_model_b_v8_1/protocol.json`.

### 1.3 Results

**Verdict: all four authorized additional simulator anatomies produced usable measured sessions.** The local inventory had 24 distinct recorded IDs. Eleven were excluded under existing reserve lists based on partition metadata. The usable pool comprised 13 recorded anatomies, including nine historical V8 anatomies, two new fitting anatomies and two existing validation anatomies newly processed for this representation. D6 remains reproducible and the largest nested fitting cohort contains eight anatomies. D12 and D24 require more authorized fitting assets.

| Session | Role | Valid raster frames | Lanes | Raw returns | Fused measured vertices | Qualified lumbar owner |
|---|---|---:|---:|---:|---:|---:|
| s0014 | New fitting | 904/915 | 15/15 | 78,520 | 11,605 | 2,876 |
| s0015 | New fitting | 906/915 | 15/15 | 99,553 | 14,606 | 6,605 |
| s0629 | Historical validation | 908/915 | 15/15 | 104,386 | 13,177 | 5,312 |
| s1371 | Historical validation | 881/915 | 15/15 | 108,734 | 13,389 | 5,326 |
| New sum | Both development roles | 3,599/3,660 | 60/60 | 391,193 | 52,777 | 20,119 |

The full storage manifest contains 14 measured sessions and 159,902 fused vertices. No prospective calibration or independent confirmation cohort was allocated. The historical shape-model archive contains isolated masks and lacks the corresponding full CT and simulator packages needed for this acquisition pipeline.

### 1.4 Reading it

- All historical sessions are indexed by their original measured point cloud. Shorter prior validation observations are recorded as provenance.
- The historical independent reserves retain their prior access boundary. Additional development validation contributes diagnostic data with known development exposure.
- A planned or intersected anatomical structure can fail at first visibility, echo qualification, frozen reconstruction or anatomical transfer. The release records these stages separately.

### 1.5 Files

| File | Contents |
|---|---|
| `dataset/anatomy_inventory.json`, `dataset/partitions.json` | Installed capacity, roles, source preparation and reserved metadata |
| `dataset/acquisitions/<case>_raster` | Original public ultrasound, calibrated poses, planned raster and separate privileged source arrays |
| `release/dataset.json`, `release/actor_manifest.json` | Released sessions and nested fitting cohorts, model dependencies and digests |

## 2. Anatomical reference coverage

`stage1_landmark_v81_data` transfers anatomy evidence through the measured rays. `stage1_landmark_v81_quality` draws blinded source panels, and the release step validates approved points against the sealed panel manifests.

**Criterion.** Preserve reference history. Require qualified first visibility, same-ray correspondence and consistent exterior and fusion ownership for automatic labels. Promote only individually supported historical boundary candidates.

### 2.1 Method

- Reuse V5 same-frame and same-column matching within three pixels in depth and 1.51 mm of the qualified R2 return. Check the first-visible owner in the archived image, the processed exterior voxel, the 2.5 mm surface-distance gate, and same-part exterior neighbors.
- Reproduce raw-to-fused membership at 1.5 mm. Reject conflicts between qualifying raw owners, and mask an exterior owner within 1.5 mm of a qualified competing owner. Keep S1 separate.
- For added acquisitions, transfer frozen Spine Subregions V1 fold 0 labels through the native CT crop affine and the same measured rays. The source is independent of R2-61 and E1-61 predictions. Apply the original TP, SAP and SP label codes and the 2 mm lateral deadband. Allow Sacrum through its separate processed owner. Historical reviewed lamina remains the only qualified Other policy.
- For historical gaps, require agreement on the proposed part and side across raw returns and the representative, at least three frames and two lanes, and the historical fusion and competing-owner checks. Preserve every candidate as unresolved until its own blinded review supports it.
- Examine orthogonal CT with the frozen subregion overlay, the marked B-mode return, its frame and lane, and nearby measured points. Review source-compatible, echo-equivocal and discordant cases separately. These are simulator-supported and provisional project judgments.

### 2.2 Setup

| Item | Value |
|---|---|
| Historical masks | Sealed V5 inventory, V5.1 dataset, V6 ownership and V8 part evaluation |
| Source CT subregions | Frozen archive SHA-256 `384b6ead3dd4df2b34d3fc6dc1d72c845dab76807b237a488c91d56758c06938` |
| V8 complete part identity | Qualified lumbar ownership, TP or SAP with supported side or SP at midline |
| Historical transfer | 54453964 |
| Added fitting transfer | 54454654, 54454655 |
| Blinded panel generation | 54454242, 54454852, 54454887 |
| Boundary decision file | `dataset/privileged/quality/review_decisions.json`, SHA-256 `e6a878916ccfb10b668d92274dc45d50e69f1a077fa9a6c3ec1b23dd57941cc6` |

### 2.3 Results

The V5.1 fine count was 36,385 of 107,125 vertices. V8 uses the more restrictive V6 ownership mask and additionally needs a TP, SAP or SP identity with applicable laterality. Its disjoint accounting is 10,729 complete lumbar target identities, 26,072 qualified lumbar owners without a target part, 24,502 sacral owners, 3,531 unresolved S1 vertices and 42,291 without qualified ownership. There were zero V8 target-part points with missing laterality on the scored joint mask. The 507 V8 observations with fewer than six reference vertices count predicted clusters and include geometry already represented in the point categories.

| Existing scope | Lumbar owner without qualified target part | Candidates reviewed | Provisional additions |
|---|---:|---:|---:|
| Original fitting | 16,098 | 138 | 47 |
| Historical calibration | 3,399 | 28 | 1 |
| Historical retrospective | 6,575 | — | — |
| Authorized existing development | 19,497 | 166 | 48 |

The 48 additions comprise 38 TP, 9 SAP and 1 SP, each with a point-level ledger. Reviewers deferred 118 candidates. Earlier automatic historical labels remain preserved. The two new fitting acquisitions contributed 10,238 automatically source-supported target or sacral labels over 26,211 measured vertices.

| Reference quantity | Historical V8 sessions | V8.1 release | Change |
|---|---:|---:|---:|
| Fused vertices | 107,125 | 159,902 | +52,777 |
| Fine semantic labels | 36,385/107,125 (33.96%) | 56,676/159,902 (35.44%) | +20,291 |
| Verified lumbar ownership | 36,801/107,125 (34.35%) | 56,920/159,902 (35.60%) | +20,119 |
| Complete lumbar part and laterality | 10,729/107,125 (10.02%) | 15,823/159,902 (9.90%) | +5,094 |
| Qualified sacral owners | 24,502 | 39,699 | +15,197 |
| S1 unresolved | 3,531 | 5,117 | +1,586 |
| No verified owner or sacrum | 42,291 | 58,166 | +15,875 |
| Qualified TP structures | 69 | 104 | +35 |
| Qualified SAP structures | 50 | 81 | +31 |
| Qualified SP structures | 42 | 62 | +20 |

**Verdict: more supervision and broader fitting coverage, with sparse boundary gains.** The release contains 247 session-structure observations, or 241 distinct recorded anatomy-and-identity combinations after accounting for the repeated s1082 session. The absolute number of complete lumbar labels grew, while their share of all fused vertices changed from 10.02% to 9.90%. Existing fitting gained 47 complete identities and the historical calibration gained one. The two new fitting sessions contributed 2,382 complete identities and 42 eligible structures. The two validation sessions contributed 2,664 complete identities and 44 eligible structures. Across the release 41,097 verified lumbar vertices still lack a qualified joint part identity.

### 2.4 Reading it

- An automatic label records the evidence of the source pipeline. It carries separate status from a point reviewed by a project agent.
- Missing same-ray evidence, exterior mismatch, fusion conflict, competing owner, unresolved S1 and part boundaries remain explicit.
- The blinded review found no systematic registration or part-code error in either added cohort. In each cohort six of eight automatic samples were visually compatible, two were equivocal, and all eight reproduced the qualified ray checks. Across the two cohorts 12 sampled unresolved observations stayed unresolved. The maximal projection disagreement was two pixels in any frame. The maximal patient-to-base translation drift was 0.00018 mm.
- The remaining sharply bounded historical ambiguities include SAP versus neighboring articular surfaces and SP versus the arch. They account for some of the 118 deferrals. Faint or clipped echoes, competing owners and absence of a target subregion are separately represented in the receipts.

### 2.5 Files

| File | Contents |
|---|---|
| `release/privileged/references` | Per-point reference arrays, raw membership, uncertainties and instance manifests |
| `release/privileged/annotation_change_ledger.json` | Historical additions and new-session supported ownership and labels |
| `dataset/privileged/quality` | Blinded decisions, source-panel digests, case rationale and review receipts |
| `release/coverage_summary.json` | Cohort-level reference and diagnostic accounting |

## 3. Affinity supervision and frozen diagnostics

`stage1_landmark_v81_dataset` exports pair and edge targets and runs V8's evaluator with unchanged actor inputs and matching.

**Criterion.** Report the V8 comparison on at least six qualified reference vertices, at least 85% qualified purity and at least 50% measured reference coverage, with a separate 75% column. Use anatomy-disjoint groups for future partitions. Preserve all ambiguous pairs outside the positive and negative categories.

### 3.1 Method

- Compare frozen C0 components under the historical and expanded masks. Use the historical V8 proximity window of 50 mm longitudinal, 22 mm lateral and 25 mm posterior. A candidate patch needs at least three verified vertices and at least 85% dominant identity. Include disconnected qualified reference components of at least three measured vertices as a separate source of patches.
- Preserve nonoverlapping point memberships, positive and negative pairs and ambiguous relationships. Edges connect measured vertices within 4 mm inside the same C0 component. Count each distinct pair of reference structures within one anatomy once when reporting independent boundaries.
- Evaluate semantics and C0/C1 only on original and added fitting, historical calibration and additional historical validation. Recompute fitting and calibration R2 probabilities and check the frozen C0/C1 memberships using the archived inputs. Compare strict match, recovery at 75% coverage, semantic support, fragmentation, mergers and predictions with insufficient qualified coverage.
- Keep affinity supervision restricted to the fitting cohorts. Prospective independent performance remains unmeasured.

### 3.2 Setup

| Item | Value |
|---|---|
| R2-61, E1-61 | Original sealed V5.1 checkpoints |
| C0/C1 | Unmodified V8 extraction and C1 graph cut |
| Purity and recovery config | `experiments/multi_anatomy/stage1_model_b_v8/evaluation.json` |
| New ray references | Versioned V8.1 arrays in `release/privileged/references` |

### 3.3 Results

| Fitting pair source | TP same / different | SAP same / different | SP same / different |
|---|---:|---:|---:|
| V8 proposal definition, original six | 5 / 40 | 1 / 15 | 10 / 29 |
| V8 proposal definition, expanded eight | 9 / 58 | 1 / 22 | 21 / 54 |
| All eligible measured patches, original six | 28 / 176 | 12 / 89 | 93 / 247 |
| All eligible measured patches, expanded eight | 55 / 279 | 16 / 130 | 175 / 413 |

The expanded positive pairs cover 16 TP identities in five anatomies, 13 SAP identities in eight and 28 SP identities in eight. The negative pairs cover 45 TP, 33 SAP and 38 SP distinct identity pairs, with all eight anatomies contributing to each class. The 174 ambiguous pairs are 12 TP, six SAP and 156 SP.

The verified within-C0 cross-owner evidence remains four SAP edges at one boundary in s1361 and 40 SP edges across seven boundaries in four anatomies. There are no verified TP edges of this kind. The separate actor-independent check links same-part, same-side measured points of adjacent verified owners within 4 mm. It finds 41 SP edges across the same seven distinct boundaries including one outside a common frozen component. It adds zero independent boundaries and provides zero SAP or TP edges under that definition. High-volume near-neighbor counts remain correlated within boundaries.

| Development cohort | C0 strict | C1 strict | C0 / C1 at 75% | C1 TP | C1 SAP | C1 SP |
|---|---:|---:|---:|---:|---:|---:|
| Original six fitting, before and after | 77/102 | 85/102 | 73 / 80 of 102 | 42/42 | 28/32 | 15/28 |
| New fitting | 30/42 | 32/42 | 27 / 29 of 42 | 13/18 | 11/14 | 8/10 |
| All fitting | 107/144 | 117/144 | 100 / 109 of 144 | 55/60 | 39/46 | 23/38 |
| Historical calibration, before and after | 12/16 | 13/16 | 10 / 11 of 16 | 5/6 | 5/5 | 3/5 |
| Additional historical validation | 28/44 | 29/44 | 24 / 25 of 44 | 15/17 | 11/17 | 3/10 |

| Frozen R2-61 | TP correct | SAP correct | SP correct | Sacrum correct |
|---|---:|---:|---:|---:|
| New fitting | 722/747 (96.7%) | 371/443 (83.7%) | 1,151/1,192 (96.6%) | 7,740/7,856 (98.5%) |
| Historical calibration | 372/417 (89.2%) | 164/181 (90.6%) | 606/647 (93.7%) | 1,662/1,698 (97.9%) |
| Additional historical validation | 980/1,034 (94.8%) | 340/406 (83.7%) | 1,164/1,224 (95.1%) | 7,119/7,341 (97.0%) |

**Verdict: enough measured diversity for a bounded future affinity pilot, with independent validation and SAP boundary scaling still unsupported.** The original historical annotations changed no C0/C1 strict match or six-point scoreability decision. In all fitting, C1 had seven fragmented TP references, one SAP and ten SP, with zero, two and seven substantially mixed clusters respectively. The median qualified cluster purity was 100% in each part on all fitting, but the best-cluster surface coverage was 4,196/4,341 TP (96.66%), 1,121/1,211 SAP (92.57%) and 3,211/3,676 SP (87.35%). In additional historical validation, SP semantic correctness was 1,164/1,224, yet only 3/10 SP structures were recovered. That gap is a grouping failure on the measured reference support. Four of the 44 validation structures had less than half their qualified surface semantically recognized, a separate semantic limitation. Acquisition and reference limitations are visible in the weaker ray coverage and in the remaining measured vertices without qualified part support.

On the archived seven development sessions the R2-61 rerun had zero argmax disagreements and a maximum probability delta of about `1.01e-5`. C0 and C1 reproduced exact cluster and side membership using the archived semantic probabilities. No retrospective metrics were recomputed to steer the work.

### 3.4 Reading it

- Edge counts measure sampled local relationships. Independent boundary counts measure distinct anatomical identity pairs within each anatomy.
- Broader reference coverage can expose errors in the same frozen actor outputs.
- The dataset supports future affinity preparation. The appropriateness of a scaling or independent validation claim depends on the distribution of positive fragments and distinct verified boundaries by part and anatomy.

### 3.5 Files

| File | Contents |
|---|---|
| `release/privileged/affinity` | Per-session patches, pair targets, graph edges and measured-index memberships |
| `release/privileged/affinity_statistics.json` | TP/SAP/SP relationship and boundary statistics by anatomy |
| `release/privileged/adjacent_boundaries` | Same-side adjacent-owner measured graph independent of actor components |
| `release/development_diagnostics.json` | Unchanged V8 evaluator output for all authorized development sessions |

## 4. Throughput, integrity and review

The release combines the verified dataset manifest with a compact standalone review package. The actor and evaluator HTML files use the V8 WebGL renderer.

**Criterion.** Verify exact measured arrays and original membership, reproduce source-generated labels, preserve older reference hashes and verify the review ZIP. Exercise the reviewer in native Chromium WebGL.

### 4.1 Method

- Overlap asset preparation and historical annotation. Run the two fitting rasters on two 2-CPU, 1-L4 jobs. Assign manual review independently by anatomy batches. Bundle the later validation stages per anatomy to reduce repeated Slurm handoffs.
- Evaluate byte and index identity of source actor arrays and exact reconstruction of raw-to-fused relations. Replay new reference generation from the qualified archived rays. Verify the old reference files even for retrospective sessions, which remain outside the development review and scoring.
- Package only reports, manifests, representative images, the two offline HTML viewers and quality evidence. The complete measured arrays remain on HiPerGator.

### 4.2 Setup

| Item | Value |
|---|---|
| Allocation | `anest-dept` |
| CPU and GPU concurrency | At most four CPUs and two L4 GPUs |
| Reviewer concurrency | Three project-agent workers at peak |
| Launchers | `hpg/jobs/multi_anatomy_stage1_cpu.sbatch`, `hpg/jobs/stage1_landmark_v81_{case,inference,finalize,review}.sbatch` |
| Accounting | `slurm_accounting.psv` with submission, eligible, start and end times |

### 4.3 Results

| Stage | Observed elapsed or throughput |
|---|---|
| Successful anatomy preparation | 42 s job elapsed. Per-anatomy preparation 7.12, 9.57, 2.90 and 9.09 s |
| Historical candidate search | 17 s job elapsed. The per-case candidate work summed to 1.59 s for seven cases |
| Fitting raster collection | 1,810 frames across 107 s of overlapping preflight and raster execution, 16.92 valid frames/s including preflight |
| Historical-validation raster collection | 1,789 frames across 118 s of overlapping preflight and raster execution, 15.16 valid frames/s including preflight |
| Frozen Model A inference | 15.99 s total for four sessions |
| Frozen semantics and clustering | 17.66 s total for four sessions |
| Frozen CT subregion inference | 90.30 s total for four sessions |
| Automated R2 and anatomical transfer | 51.20 s qualified echo geometry and 14.94 s transfer across four sessions |
| First blinded panel generation | 42 s job elapsed. Seven panel sets with about 28 s of rendering |
| Remaining historical panel generation | 44.43 s summed per-anatomy rendering time |
| Recorded agent source review | About 521 s summed active time across three workers, with overlapping reports. Includes 166 historical boundary decisions plus stratified automatic and unresolved cases |
| Process memory | Acquisition peaked at 4,517,900 KiB resident |
| Successful verification wall time | 36 min 32 s from initial submission to native WebGL verification |
| Scheduler use | 17 job submissions including 6 L4 jobs and 3 failed attempts preserved in the accounting |
| Queue | Eligible-to-start waits reached 3 min 03 s. The first fitting capture jobs waited about 2 min |
| Storage | 792 MiB allocated for the acquisition and reference work, 14 MiB for the versioned release manifests and labels, and 22 MiB for the uncompressed review |

Manual review was the largest parallelizable annotation workload in the pilot. Simulator acquisition was the largest individual scheduled computation stage. Queue and dependency waits dominated elapsed time on several early jobs. Three workers reviewed disjoint groups while the next simulator batches were queued or running. Bundling acquisition and postprocessing for the two later cases removed separate Slurm submissions for their reference stages. The longest recorded worker visual pass was 126 s. Process and worker time in the table are summed observations. The scheduler wall time includes failed attempts, recovery, and release verification.

**Verdict: dataset and native review verified.** The 70 regression tests passed. All four new-session reference arrays reproduced exactly against the acquired ray archives. Source XYZ, measured vertex indices and voxel memberships matched for the 11 development sessions. The three retrospective sessions retained their archived measured clouds and reference hashes. Job 54456060 exercised both standalone HTMLs in Chromium WebGL 1.0 with ANGLE SwiftShader, reported zero WebGL errors, and exercised all seven displayed sessions, cluster selections, frame and lane filters, rotation, pan, zoom and evaluator isolation. The browser-tested files and screenshot are in the ZIP.

Preparation first failed on an absent output parent and was rerun with parent creation. Finalization first stopped on a numerical R2 probability comparison. The rerun recorded the difference and reproduced C0/C1 using the sealed V8 probabilities. The first Chromium run then caught a packing error for the new session coordinates. The viewer was corrected to use the established 0.1 mm display encoding and retested. These display coordinates are separate from the exact measured arrays.

### 4.4 Reading it

- Acquisition, frozen Model A inference, anatomical transfer, review reasoning and scheduler waiting are separately timed. There is no serial comparison for a parallel speedup claim.
- The artifact lifecycle preserves historical references and adds new dataset versions. Every future experiment still needs a new explicit project decision before training.

### 4.5 Files

| File | Contents |
|---|---|
| `MODEL_B_V8_1_DATASET_REVIEW.zip` | Reproduction instructions, representative WebGL views, measured figures, quality and diagnostic results |
| `release/dataset.json`, `dataset_files.sha256` | Complete storage inventory and content hashes |
| `progress.json`, `slurm_accounting.psv` | Jobs, batches, completed data, quality results and execution timing |
