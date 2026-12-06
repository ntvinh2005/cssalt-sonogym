# Model B V8.2 dense anatomical reference and boundary annotation

V8.2 adds 180 independently reviewed provisional anatomical identities on the same eight fitting clouds. One additional SAP structure is eligible for V8 evaluation. The release still contains one positive SAP pair under the original V8 actor-proposal definition and adds no verified independent SAP or SP boundaries. These data support an affinity pipeline check, while a meaningful learned SAP boundary experiment still lacks sufficient independent supervision.

## 1. Missing references and source review

**Criterion.** Preserve measured surfaces, historical references and anatomy-level partitions. Require traceable evidence for each added point and two independent prediction-blinded approvals. Leave each disputed point unresolved.

### 1.1 Method

V8.2 reuses the qualified first-visible R2 return, same-frame and same-column correspondence, processed exterior correspondence, raw-to-fused membership and verified owner from V5, V5.1 and V6. The R2 return is the offline simulator echo source. R2-61 is the frozen semantic predictor used later in evaluation. The correspondence uses the archived three-row and 1.51 mm ray limits and 2.5 mm surface distance. The existing fusion and competing-owner exclusions and the 2 mm side deadband remain in force. S1 remains separate.

Candidate points need an admissible native target subregion, concordant verified vertebral ownership, and at least one measured corroborating raw frame and lane with no qualified part or side conflict. The historical stratum retains the boundary flag and three-frame/two-lane minimum. The additional stratum allows source inspection when fewer views or only boundary-flagged raw returns survive. The new stratum exclusively permits manual review. It does not confer reference status.

Patches are same-owner, same-part, same-side 4 mm measured connected components. A patch wider than 18 mm is broken into connected local tiles for inspection. Each member has its own ray and fusion evidence. Reviewers see orthogonal native CT slices and subregion overlays, sampled archived B-mode returns with measured and qualified echo locations, and the exact patch in three geometric views. Part and side come from the reference sources. Actor labels, model correctness and actor clusters remain hidden during annotation. Reviewers may corroborate a patch or an explicit subset. Promotion uses the intersection of their vertex decisions.

The project uses the external CT subregion source as simulator evidence. The two visual readers verify source agreement and the displayed echo samples. They do not independently delineate every CT voxel or inspect every linked ultrasound frame, so added labels remain provisional. The archived automatic interior labels and ownership masks remain intact.

### 1.2 Setup

| Item | Value |
|---|---|
| Base revision | `60fe88c3e0cec838fedcd08e2e79d464b35d9c2f` |
| Parent release | `artifacts/stage1-model-b-v8-1-20261206` |
| Fitting | s0010, s0878, s0461, s1361, s0058, s1391, s0014, s0015 |
| Separate calibration | s1365 |
| Unchanged held sessions | s0629, s1371, s1336, s1082, s1082_recovery |
| Development protocol | `experiments/multi_anatomy/stage1_model_b_v8_2/protocol.json` |
| Candidate audit jobs | 54457410 and 54457411 |
| Blinded panel jobs | 54457492 and 54457493 |
| Calibration job | 54458158, after the 16:13:52 ET fitting freeze on 2026-12-06 |

The 262 parent release checksums, dataset seal and ZIP integrity were verified. The complete release references 13 anatomies, 14 sessions and 159,902 original measured vertices. Exact fused XYZ and measured indices were checked against the frozen arrays for each session. Raw-to-fused membership was recomputed for reviewed sessions. Held reference hashes were verified without loading held reference arrays for development. There were no reserved anatomy reads, new acquisitions, reconstructions, model training jobs or parameter changes.

### 1.3 Results

The V5.1 fine semantic count, V6 reliable owner count and V8 qualified joint count use different masks. V8.1 has 56,676 fine labels and 56,920 reliable lumbar owners across all 14 sessions. Of those lumbar owners, 15,823 have complete TP, SAP or SP identities and 41,097 lack one. The latter two counts partition the lumbar-owner mask. The V8.2 recovery denominator is the eight fitting clouds and stays fixed.

| Exclusive reason before V8.2 | All 92,690 fitting vertices | Verified lumbar without joint identity |
|---|---:|---:|
| Complete joint identity | 9,247 | 0 |
| Verified Sacrum | 25,074 | 0 |
| Unresolved S1 | 2,935 | 0 |
| Qualified same-ray match absent | 22,278 | 0 |
| Exterior surface or distance mismatch | 8,396 | 0 |
| Competing vertebral owner | 1,043 | 0 |
| Fusion conflict | 567 | 0 |
| Source indicates anatomy outside TP/SAP/SP | 15,000 | 15,000 |
| Native fine subregion absent | 6,003 | 6,003 |
| Qualified raw part or side conflict | 72 | 72 |
| Eligible historical multi-view candidate | 97 | 97 |
| Eligible additional review candidate | 1,978 | 1,978 |
| Missing laterality only | 0 | 0 |
| Total | 92,690 | 23,150 |

The first two owned, incomplete source categories account for 21,003 of 23,150 points (90.7%). The correspondence failures primarily affect observations without qualified lumbar ownership. The per-session audit also records the number of distinct candidate anatomical identities for categories where the source supports an identity.

| Fitting session | Candidate vertices | Independently approved | TP | SAP | SP | Disputed vertices |
|---|---:|---:|---:|---:|---:|---:|
| s0010 | 293 | 23 | 8 | 9 | 6 | 50 |
| s0878 | 244 | 6 | 2 | 1 | 3 | 26 |
| s0461 | 235 | 38 | 7 | 22 | 9 | 44 |
| s1361 | 288 | 26 | 7 | 0 | 19 | 16 |
| s0058 | 229 | 47 | 0 | 9 | 38 | 29 |
| s1391 | 150 | 14 | 7 | 1 | 6 | 49 |
| s0014 | 248 | 6 | 0 | 0 | 6 | 12 |
| s0015 | 388 | 20 | 0 | 8 | 12 | 37 |
| Total | 2,075 | 180 | 31 | 50 | 99 | 263 |

The 445 fitting candidate patches contained 1,088 TP, 601 SAP and 386 SP vertices. Both readers supported at least one point in 75 patches. They agreed to defer 1,632 points and disagreed on 263 across 67 patches. The intersection was 180 of the 443 points that at least one reader supported (40.6%). We also reviewed 24 stratified historical interior control patches covering all eight fitting anatomies and all three classes. Both readers corroborated 110 of 364 control vertices in eight patches. Another 120 had discordant decisions. The limited echo panels sometimes lacked visual confirmation even for historical automatic references. These control results constrain confidence in the review process and do not change the historical labels.

### 1.4 Reading it

- Of the additional candidates, 495 failed the historical view count while retaining historically clear raw support. Review recovered 65 of them. The other 1,483 had only boundary-flagged raw support under the older eligibility rule. Review recovered 115 of them. None of the 97 historical-stratum candidates obtained two corroborating decisions. The added eligibility yielded points without changing the correspondence and owner safeguards, while review disagreement and the limited control corroboration leave their status provisional.
- The priority stratum was SAP or SP with a candidate within 8 mm of a source-supported observation of a neighboring owner. It yielded 34 approved points from 106 candidates (32.1%). The remaining strata yielded 146 from 1,969 (7.4%). Proximity is a queue criterion. The verified edge criteria in Section 2 determine boundary credit.
- Every credible fitting candidate was reviewed twice. Weak or offset echoes, competing local CT subregions and uncertain patch extent drove deferral. Target-external and missing native subregion observations lack a supported target identity under this protocol. The unresolved labels are specific to the available measured and native source evidence. Targeted reinspection of three major disputes retained uncertainty and is documented alongside the two original decisions.

### 1.5 Files

`missing_reference_audit.json` stores exclusive reasons and candidate membership. `privileged/review_adjudication.json` stores both decisions and disputed indices. `privileged/annotation_change_ledger.json` links every added vertex to the review patch, source voxel, qualified echo and viewing support. The release contains no reference withdrawals or replacements. The sealed prior references remain available.

## 2. Density, affinity supervision and frozen diagnostics

**Criterion.** Report the unchanged V8 metrics on the fixed fitting clouds. Measure gains under the original geometry and proposal definitions separately from added reference-derived patches. Count boundaries by anatomy and unordered qualified identity pair.

### 2.1 Method and setup

The release keeps the V8 minimum of six qualified vertices per evaluable instance and 85% qualified purity with at least 50% within-instance point coverage in one-to-one strict matching. It also reports 75% coverage, fragmentation, merging and counts of predictions newly reaching six qualified points. `R2-61`, `C0` and `C1` are loaded from the sealed V8.1 outputs. The actor and fitting-reference manifests are separate. The D6 and D8 fitting datasets share versioned references. Neither includes s1365 or a held session.

The exact V8 pair replay uses three or more dominant-reference vertices, 85% purity among lumbar identities and the archived 50/22/25 mm centroid-distance bounds. It is reported alongside the V8.1 six-point variant for actor-compatible proposals and the expanded mixture of actor and connected reference-derived patches. A separate audit measures 4 mm same-side adjacent-owner edges in the measured reference geometry, even if an edge is outside C0. Edges and fragment pairs with unresolved evidence stay separate from reliable negatives.

### 2.2 Results

Fitting complete lumbar reference density went from **9,247/92,690 (9.98%) to 9,427/92,690 (10.17%)**, an increase of 0.19 percentage points. Coverage within the 32,397 reliable lumbar owners went from 28.54% to 29.10%. Fine semantic labels rose from 35,055 to 35,235. The remaining unresolved lumbar observations totaled 22,970 points after expansion.

| Fitting structure | Eligible before → after | C0 strict before → after | C1 strict before → after | R2 correct before → after |
|---|---:|---:|---:|---:|
| TP | 60 → 60 | 55 → 55 | 55 → 55 | 4,310/4,343 → 4,341/4,374 |
| SAP | 46 → 47 | 31 → 32 | 39 → 40 | 1,153/1,228 → 1,201/1,278 |
| SP | 38 → 38 | 21 → 21 | 23 → 23 | 3,632/3,676 → 3,731/3,775 |

The newly eligible structure is `s0010 L2_SAP_R`, with seven qualified measured vertices after adding six. No C0 or C1 prediction newly reached six qualified points. Of the 180 added vertices, 178 agree with the frozen R2 anatomical part. At 75% coverage, total matches stayed 100 for C0 and 109 for C1. Mean qualified-cluster purity for C0 by TP/SAP/SP was 95.6%/94.5%/92.0% before and 95.6%/94.4%/92.0% after. For C1 it was 95.6%/98.3%/92.9% before and 95.6%/98.2%/92.9% after. C0/C1 counted four/two SAP merges and eight/seven SP merges both times. The additional SP support reduced the counted fragmented SP structures by one per arm.

| Fit part | V8.1 expanded same/different | V8.2 expanded same/different | V8.2 positive identities / anatomies | Neighboring negative identity pairs / anatomies | Exact V8 actor positives before → after | Within-C0 cross-edges and boundaries before → after |
|---|---:|---:|---:|---:|---:|---:|
| TP | 55 / 279 | 55 / 279 | 16 / 5 | 45 / 8 | 9 → 9 | 0 / 0 → 0 / 0 |
| SAP | 16 / 130 | 17 / 132 | 12 / 8 | 34 / 8 | 1 → 1 | 4 / 1 → 4 / 1 |
| SP | 175 / 413 | 175 / 406 | 27 / 8 | 38 / 8 | 21 → 21 | 40 / 7 → 40 / 7 |

Calibration was evaluated separately after fitting was frozen. Two blinded readers reviewed 61 candidate patches covering 246 points and three interior controls. They agreed on 16 vertices (four TP, one SAP and eleven SP), disagreed on 23 and both deferred 207. The complete s1365 lumbar reference increased from 1,245/9,710 to 1,261/9,710, with C0 strict recovery unchanged at 12/16 and C1 unchanged at 13/16. Frozen R2 matched 15 of the newly reviewed vertices. They added no scoreable calibration instance or newly scoreable cluster. The full release now has 56,872 fine labels, 16,019 complete lumbar identities and 248 eligible session-level structures.

The one net added SAP positive is in the reference-only category, which increased from 13 to 14. The mixed actor/reference category stayed at two, and the actor-only category stayed at one. Independent SAP identities represented by positives fell from 13 to 12 when the expanded qualified patches were rebuilt. SP positives stayed at 175 while their independent identities fell from 28 to 27. Across expanded definitions, 185 TP, SAP and SP pairs were ambiguous (12/7/166) and remain excluded from definitive supervision. The actor-independent adjacent-owner audit still finds 41 SP edges at seven boundaries on four fitting anatomies, with zero TP or SAP edges. Within-C0 cross-owner SAP evidence remains one boundary on one anatomy.

### 2.3 Reading it

The 50-positive SAP goal is short by 33 measured-patch positives. Independent SAP and SP boundary growth both fell short of the 15–30 additional boundary goals. The additional points mostly refine measured support within existing regions. The geometry immediately crossing a competing owner remains weakly supported by the archived references. An end-to-end V9 learned-affinity comparison would have little independent evidence for SAP positives or SAP/SP boundary generalization. A bounded implementation check is feasible with these manifests. The scientific comparison needs several independent actor-compatible SAP fragment relationships and qualified SAP/SP boundaries observed across more anatomies. No affinity training was run.

## 3. Workload, validation and handoff

Three parallel review workers handled all first-pass fitting patches and rotated to non-overlapping second-read batches. The lead ran the pilot, independently reviewed one fitting anatomy, adjudicated larger disputes and integrated the releases. At the end of fitting, two workers independently reviewed the separately frozen calibration batch while the lead checked the fitting metrics and package. The third worker stopped after completing their assigned batches.

The visual workload totaled 1,165 worker-seconds for 938 fitting decisions and 123 worker-seconds for 128 calibration decisions. That is roughly 48 fitting patch decisions per summed reviewer-minute. The fitting audit took 33 elapsed seconds per two-CPU job and waited 2 minutes 59 seconds. Blinded panels took 82 and 96 seconds for the two parallel jobs, which waited 2 minutes 47–48 seconds after the audit dependencies were satisfied. The calibration job took 41 seconds after 1 minute 34 seconds in queue. The fitting seal was recorded 14 minutes 51 seconds after first job submission. These are observed stage and worker times. The campaign did not run a serial throughput comparator.

The complete release is stored at `/blue/lampotan/share/vinhnguyen1/cssalt-sonogym/artifacts/stage1-model-b-v8-2-20261206/release`. The review ZIP contains both viewer modes, the source CT/ultrasound panels and the measured reference comparisons for eight fitting sessions and s1365. It omits held reference arrays and acquired ultrasound volumes. Open `dataset_review_actor.html` for actor-compatible data and `dataset_review.html` to inspect reference layers, source patches and unresolved evidence. Select **Blinded annotation** to hide actor predictions during source inspection. Unzip the full archive to retain relative evidence links.

The final CPU job 54458314 completed at 16:19:59 ET, 20 minutes 58 seconds after first submission. Total scheduled usage was six jobs with two CPU cores each and a four-core concurrency peak. The final job passed 75 regression tests and rendered both HTML files in native Chromium WebGL 1.0 using ANGLE SwiftShader. It exercised all nine viewer sessions, region selection, frame and lane filtering, rotation, pan, zoom, evaluator overlays and blinded source patch inspection. WebGL reported zero errors. The verification receipt records the exact tested HTML checksums.

Reproduction commands are in the review archive’s `REPRODUCE.md`. The complete reference release and review ZIP each have SHA-256 inventories.

Clinical validation remains `NOT_ESTABLISHED`. Phase 1 remains open. Phase 2 was outside this campaign.
