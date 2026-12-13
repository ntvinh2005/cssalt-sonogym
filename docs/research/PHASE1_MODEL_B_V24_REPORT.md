# Phase 1 Model B V24 — Representation and clustering bottleneck audit

V24 measures lost capacity before absolute numbering and tests a bounded clustering intervention on sealed Model B outputs. Model A V3 A2, all Model B and C weights, measured coordinates, calibration, and downstream reasoning remain frozen.

## Result

**R2's dominant measured bottleneck is loss of lumbar support at semantic admission. A bounded spatial split improves one difficult retrospective anatomy and fails the instance-quality gate.**

| Step | Measured outcome | Decision |
|---|---|---|
| Exact representation replay | R2 retrospective 13,898 / 14,797 and D28 33,955 / 35,401 | Reproduced |
| Error accounting | Retrospective 614 omissions and 285 mixed-cluster minority points | Reconciled |
| Perfect part routing | Retrospective +466 points with unchanged embeddings and original confidence | Strong semantic-routing opportunity |
| Measured spatial split | Retrospective +61 on one anatomy and D28 +13 on three, with more fragments | Do not retain |
| Dominant limitation | Semantic routing overall, with measured spatial and embedding limitations on individual clusters | Prioritize a controlled lumbar-versus-Sacrum Model B diagnostic |

The 97–98% retrospective objective was attained only under evaluator interventions. Retain archived E0 and official R2/G0.

## 1. Baseline — what does the Perfect Cluster Oracle measure?

`workflows.multi_anatomy.stage1_landmark_v24` replays the active decoder, matches original point arrays and qualification domains, and recomputes the original V18 oracle.

**Criterion.** Exact archived G0 memberships, center attributes, measured geometry, native oracle counts, and fixed-domain baseline results. R1 and R2 must share measured coordinates, indices, raw-to-fused correspondence, native ownership, part/side qualification and fixed-domain nearest vertex indices.

### 1.0 Quantities

| Quantity | Definition |
|---|---|
| R0 | Retained archived Model A routing and J-Long with archived E0 numbering |
| R1 | Model A V3 A2 and archived J-Long, with G0 |
| R2 | Identical A2 geometry with the fitting-selected V17 Model B and unchanged G0 |
| Native qualification | Existing V18 lumbar level ownership and one of the three qualified target parts |
| Fixed support | Original V3 physical bins with measured correspondence within 2 mm, retaining unmatched bins in denominators |
| Perfect Cluster Oracle | One reference-majority vertebral level per measured cluster, with a tie assigned to the lowest level, including all qualified unclustered points in the denominator |

### 1.1 Method

For a measured cluster (k), count qualified points (n_{k,l}) at level (l). The level-only ceiling is (sum_k max_l n_{k,l}). The oracle does not remove semantic errors, recover absent measurements, assign correct anatomical side, split instances, or maximize fixed full identity. An unclustered qualified point contributes zero. A pure component can be fragmented into multiple pure clusters without losing this native level-only capacity.

Check the V18 R0–R2 actor seals against their original V17 routes and saved predictions. Verify raw and fused files and exact index and raw-to-fused values. Compare actual fixed-domain predictions and reconstructed nearest indices against V17. Replay G0 from the sealed four semantic probabilities, eight embedding coordinates and measured XYZ, and check exact equality of memberships and center attributes. Semantic and embedding values are taken from their hash-verified checkpoints' sealed inference arrays. Neural inference is not rerun.

### 1.2 Setup

| Item | Resolved value |
|---|---|
| Starting revision | `03f65edc0873d538dd811e977ed068f3edc4013d` |
| Artifact root `ROOT` | `/blue/lampotan/share/vinhnguyen1/cssalt-sonogym/artifacts` |
| Output `OUT` | `$ROOT/stage1-model-b-v24` |
| Baseline routes and evaluator roles | `$ROOT/stage1-model-b-v18/{actor,evaluator}` |
| Physical domains | `$ROOT/stage1-model-b-v17-20261211/evaluation/s*.npz` |
| V17 weights and split receipts | `$ROOT/stage1-model-b-v17-20261211/{fits,fitting,plan.json}` |
| Lock and replay jobs | `55530374`, `55530375`, one CPU per task |

```bash
python -m workflows.multi_anatomy.stage1_landmark_v24 "$ROOT" "$OUT" lock
python -m workflows.multi_anatomy.stage1_landmark_v24 "$ROOT" "$OUT" audit --workers 3 --shard "$shard"
```

### 1.3 Results

| Cohort | R0 level oracle | R1 level oracle | R2 level oracle |
|---|---:|---:|---:|
| D28 | 33,282 / 33,796 (98.48%) | 34,693 / 35,401 (98.00%) | 33,955 / 35,401 (95.92%) |
| calibration | 6,097 / 6,268 (97.27%) | 6,332 / 6,519 (97.13%) | 6,187 / 6,519 (94.91%) |
| retrospective | 13,428 / 14,083 (95.35%) | 14,169 / 14,797 (95.76%) | 13,898 / 14,797 (93.92%) |
| all44 | 52,807 / 54,147 (97.53%) | 55,194 / 56,717 (97.31%) | 54,040 / 56,717 (95.28%) |

All 44 scenes passed the measured, decoder and reference replay checks. R1 and R2 shared exactly the same A2 geometry, indices, raw-to-fused correspondence, native qualification arrays and fixed nearest indices. R2 retrospective actual numbering was 12,208 / 14,797 and its existing candidate oracle was 12,840. The 90% target on that domain requires 13,318 correct points, 478 more than the current candidate pool supports.

**Verdict — baseline reproduction passed.** The achieved R2 retrospective level ceiling is 93.92%. It is 456 points short of 97% and 604 short of 98%. This is development evidence.

### 1.4 Reading it

- All 44 anatomies have development exposure.
- The R1 archived checkpoint has historical training or initialization exposure on D28. Its paired D28 comparison with R2 measures representation outputs.
- The four outer A2 and V17 routes are split-compatible. Calibration and retrospective are outside the V24 procedure and all new threshold selection.
- Neither the native Perfect Cluster Oracle nor its ceiling measures anatomical numbering on independently unseen cases.

### 1.5 Files

| File | Contents |
|---|---|
| `lineage.json` | Checked F1–F7, A2, archived J-Long, inherited initialization and split-specific V17 routes |
| `protocol_lock.json` | Frozen audit and decoder policy hashes |
| `results/per_anatomy.csv` | Measured domains, representation ceilings and exact loss terms |
| `evaluator/s*.npz` | Original-index-aligned reference, memberships, routing receipts and oracle masks |

## 2. Omission and mixing — where is measured capacity lost?

The audit adds trace data to the active V91 decoder and calculates exactly one terminal loss type for each qualified native point.

**Criterion.** For every anatomy and representation, qualified minus oracle-correct equals unclustered plus cross-level minority mass. Terminal unclustered reasons must also sum to the unclustered total. Overlapping attributes are reported separately.

### 2.1 Method

The active V17 route selects the V9.1 density decoder and fitting-selected D1-M1 bandwidth. V9 complete-linkage cut code is an earlier decoder. G0 routes each point by semantic argmax, excluding Sacrum and scores below 0.60. It bins measured XYZ at 2.5 mm while accumulating confidence-weighted coordinates in the bandwidth-normalized embedding. Peaks are found by Gaussian density ascent. Weak basins below six measured points are rejected, and a sufficiently supported saddle merges duplicate candidates. G0 then refines center and shape twice and assigns by normalized distance ≤2.20 and nearest-versus-second margin ≥0.08. A final center requires at least six measured points. True anatomy is absent from this process.

The optional trace reports the original basin fate and final assignment outcome independently. An original weak basin can later be assigned. A point outside both distance and margin limits receives a combined terminal reason. The terminal priority is semantic exclusion first, confidence second and final assignment afterward. Predicted part error, confidence and same-instance fragmentation can overlap named causes.

For every G0 cluster export its qualified level histogram, per-cluster loss, cross-side attribute, distant-level flag, coordinate median, 10–90% physical extent, 4 mm-connected component count and embedding basin split capacity. Connectivity uses measured XYZ. The component capacity comparison merges subordinate components smaller than 12 points back into the largest accepted group. It is a diagnostic upper bound for this particular partition.

### 2.2 Setup

Run the §1 audit. The audited manifest records the exact bandwidth factor, D1-M1 selection receipt, minimum support and assignment cutoffs. Quality reuses the original V8 qualification and 85%-purity criteria. A strict match also requires at least 50% coverage, with the 75%-coverage version reported independently. Duplicate excess counts additional substantial same-reference fragments. Tiny clusters have fewer than 12 points, including any singletons.

### 2.3 Results

| R2 native error partition | D28 | Calibration | Retrospective | All 44 |
|---|---:|---:|---:|---:|
| Unclustered, Sacrum route | 736 | 242 | 431 | 1,409 |
| Unclustered, below confidence | 360 | 31 | 121 | 512 |
| Unclustered, final margin rejection | 95 | 23 | 59 | 177 |
| Unclustered, final distance rejection | 8 | 1 | 2 | 11 |
| Unclustered, both distance and margin | 2 | 0 | 1 | 3 |
| **Unclustered subtotal** | **1,201** | **297** | **614** | **2,112** |
| **Cross-level mixed-cluster minority** | **245** | **35** | **285** | **565** |
| **Qualified minus level oracle** | **1,446** | **332** | **899** | **2,677** |

The terminal no-surviving-center and final minimum-size categories contain zero qualified R2 points. Initial weak basins and pruned centers remain separately traced. Incorrect predicted part overlaps the terminal partition for 499 retrospective and 892 D28 omissions. On retrospective, R2 has 284 more unclustered points and 13 fewer mixed error points than R1. Sacrum-routed points increase by 277. On D28, the 738-point R2 deficit relative to R1 comprises 671 more unclustered points and 67 more mixed points.

| Anatomy | R1 level oracle | R2 unclustered | R2 mixed | R2 level oracle | R2 O1 | Main observed loss |
|---|---:|---:|---:|---:|---:|---|
| s1233 | 1,410 | 121 | 86 | 1,332 / 1,539 | 1,473 | 89 Sacrum-routed points and a large L4/L5 cluster with 59 points of component opportunity |
| s1372 | 1,116 | 87 | 91 | 1,028 / 1,206 | 1,103 | 65 Sacrum-routed and an L2/L3 cluster with 61 points of component opportunity |
| s0727 | 815 | 122 | 14 | 753 / 889 | 830 | 97 points routed to Sacrum |
| s1395 | 805 | 80 | 48 | 832 / 960 | 889 | Fewer mixed errors than R1 alongside 41 additional omissions |
| s1383 | 1,729 | 85 | 11 | 1,686 / 1,782 | 1,735 | 68 Sacrum-routed omissions |
| s1123 | 1,214 | 103 | 4 | 1,170 / 1,277 | 1,226 | Omitted support dominates representation loss |
| s1379 | 1,955 | 58 | 2 | 1,932 / 1,992 | 1,966 | High representation ceiling relative to actual numbering |
| s1391 | 917 | 29 | 2 | 888 / 919 | 911 | 24 Sacrum-routed points, little mixing |
| s1405 | 1,385 | 105 | 66 | 1,321 / 1,492 | 1,427 | Routing and spatial mixing both contribute |
| s1403, control | 1,556 | 20 | 2 | 1,556 / 1,578 | 1,564 | Equal R1 and R2 native level ceilings |

The first four retrospective cases account for 649 / 899 errors. The case CSVs retain ownership and geometry diagnostics. The review includes both measured representations and separately loaded reference overlays.

**Verdict — exact reconciliation passed.** Omissions dominate R2's aggregate representation loss. Spatial separation is relevant in a subset of the mixed clusters.

### 2.4 Reading it

- Routing to Sacrum is an instance admission decision. Its interpretation as an error requires the evaluator's qualified lumbar point identity.
- A confident but wrong lumbar prediction may enter a valid cluster and still be correctable by the level-only oracle.
- The largest retrospective mixed clusters and spatial opportunities vary by case. The dominant aggregate loss can differ from the dominant loss in an individual anatomy.

### 2.5 Files

| File | Contents |
|---|---|
| `results/audit_cohort.csv` | Exact capacity and loss sums |
| `results/routing.csv` | Mutually exclusive terminal reasons and overlapping attributes |
| `results/clusters.csv` | Cluster histograms, spatial breaks, original basin opportunities and geometry |

## 3. Matched representation — does frozen evidence already separate the anatomy?

The audit compares R1 and R2 on identical A2 vertices with matched supervision pairs and evaluates four anonymous representation interventions plus fixed support.

**Criterion.** No learned threshold or independent test is asserted. Compare semantic routing, embedding retrieval and matched geometric interventions. Keep the causes of the R1/R2 training difference unresolved unless an isolated comparison establishes attribution.

### 3.1 Method

Semantic precision, recall, F1 and IoU use the same qualified labels and include Sacrum. Report disagreement by part, level, side and predicted class. Confidence and entropy use the sealed softmax.

For embedding discrimination, sample at most 48 within-instance draw pairs per eligible reference instance and four nearest measured pairs per eligible distinct instance pair. Pairs are matched exactly between R1 and R2. Distinct groups are same part and level, adjacent level within part, different parts and hard negatives within the same part and 8 mm. AUROC compares how often the same-instance distance is smaller than a chosen negative, giving half credit to ties. Geometry uses physical Euclidean distance. The joint distance combines Euclidean embedding distance and XYZ distance divided by 8 mm in quadrature. Within-reference-part nearest-neighbor purity is counted independently. Embedding coordinate axes are checkpoint-specific. Annotation-based pair mining and neighbor strata are evaluator-only.

O0 is the original measured cluster oracle. O1 permutes the reference part into the semantic routing argmax where the part is known, preserving the original maximum confidence, embeddings and geometry. Unknown and Other routes stay unchanged. O2 separates cross-level mixtures without recovering omitted points. O3 recovers omitted qualified points without changing accepted clusters. O4 supplies reference identity to already measured qualified vertices. Its level, part and jointly qualified point ceilings have distinct denominators. O5 measures fixed correspondence, predicted semantics, predicted side, the native-majority level projected to fixed support, and an independently fixed-optimal level per current cluster. A final diagnostic projects true *measured* part, level and side at the frozen nearest correspondence. This last ceiling retains errors from missing correspondence, evaluation qualification and disagreement between the fixed bin identity and the nearest measured reference identity. Stage differences depend on intervention order.

### 3.2 Setup

```bash
python -m workflows.multi_anatomy.stage1_landmark_v24_summary "$ROOT" "$OUT" audit
```

The analysis uses seed 61, 10,000 paired anatomy-bootstrap draws, and the original point and instance domains in §§1–2. The archived J-Long checkpoint starts from R2 and M1 weights, uses 16 parent anatomies, and has 666 updates per module. V17 starts from scratch, selects E3 or E4 in each D28 fold and E3 for the historical route. Its selected outer models run 1,836 updates and the selected final model 2,856. E3 uses V3 geometry and E4 alternates archived and V3 views. Both recipe families use the existing joint Model B architecture of 74,648 parameters and an instance loss coefficient of 4. V9 instance supervision uses same-part instance pull/push and hard relationships mined up to 12 mm. The 8 mm benchmark is a separate evaluation slice. Parent scores can differ due to fitting data, initialization, observed reconstruction and training schedule.

### 3.3 Results

| Matched A2 scope | Both correctable | R1 only | R2 only | Neither |
|---|---:|---:|---:|---:|
| D28 | 33,514 | 1,179 | 441 | 267 |
| Calibration | 6,083 | 249 | 104 | 83 |
| Retrospective | 13,518 | 651 | 380 | 248 |
| All 44 | 53,115 | 2,079 | 925 | 598 |

| Retrospective macro F1 | TP | SAP | SP | Sacrum |
|---|---:|---:|---:|---:|
| R1 | 93.76% | 80.12% | 88.44% | 98.36% |
| R2 | 94.94% | 82.18% | 91.45% | 98.78% |

The paired anatomy-bootstrap interval for the R2 minus R1 level oracle was −2.96 to −1.34 percentage points on D28 and −3.50 to −0.31 on retrospective. R2's TP, SAP and SP contribute 219, 112 and 100 Sacrum-routed points respectively. SAP remains the lowest F1 target part. R2 improves coverage-50 strict recovery to 222 from 218 out of 242 instances. Coverage-75 counts are 210 and 211. These instance-weighted and directional metrics explain how the macro improvements coexist with concentrated omitted support.

| Scope and representation | Adjacent same-part embedding AUROC | Nearby same-part embedding AUROC | Geometry-only hard AUROC | Joint hard AUROC | Within-part embedding one-neighbor purity |
|---|---:|---:|---:|---:|---:|
| D28 R1 | 0.9912 | 0.9269 | 0.3682 | 0.6764 | 35,276 / 35,401 |
| D28 R2 | 0.9903 | 0.9292 | 0.3682 | 0.6602 | 35,292 / 35,401 |
| Retrospective R1 | 0.9777 | 0.8228 | 0.3674 | 0.5926 | 14,687 / 14,797 |
| Retrospective R2 | 0.9811 | 0.8376 | 0.3674 | 0.6128 | 14,668 / 14,797 |

The hard negative benchmark selects physically nearby pairs. Adding geometry at the benchmark's fixed scale reduces hard-pair discrimination relative to embedding distance alone. The nearest-neighbor figure can be high despite adverse confusion at particular anatomical boundaries. The CSVs carry pair counts and paired anatomy intervals.

| Native representation oracle | D28 R1 / 35,401 | D28 R2 / 35,401 | Retrospective R1 / 14,797 | Retrospective R2 / 14,797 |
|---|---:|---:|---:|---:|
| O0 existing clusters | 34,693 | 33,955 | 14,169 | 13,898 |
| O1 perfect part routing | 34,890 | 34,731 | 14,436 | 14,364 |
| O2 correct mixtures within assigned support | 34,871 | 34,200 | 14,467 | 14,183 |
| O3 recover omitted qualified points | 35,223 | 35,156 | 14,499 | 14,512 |
| O4 perfect measured membership | 35,401 | 35,401 | 14,797 | 14,797 |

O1's R2 gains are 466 retrospective and 776 D28 points. On retrospective O1 gained 495 and damaged 29 points. Its ceiling is 97.07% under the evaluator intervention. The native O4 part and level ceilings are 14,797 on the retrospective qualified domain. The O4 joint ceiling is 14,797 / 14,797 on the narrower domain with a side reference.

| R2 fixed-domain diagnostic | D28 full / 51,113 | D28 lumbar / 17,592 | Retrospective full / 23,485 | Retrospective lumbar / 7,548 |
|---|---:|---:|---:|---:|
| Measured correspondence | 50,913 | 17,482 | 23,398 | 7,499 |
| Predicted part agrees | 48,860 | 16,419 | 22,620 | 7,016 |
| Predicted part and archived geometric side agree | 46,185 | 13,744 | 21,590 | 5,986 |
| Native majority oracle projected to fixed support | 45,997 | 13,556 | 21,440 | 5,836 |
| Best fixed-domain level per existing cluster | 46,007 | 13,566 | 21,446 | 5,842 |
| True measured reference identity via the nearest map | 42,938 | 14,118 | 19,679 | 5,991 |

There are 110 D28 and 49 retrospective lumbar bins without a measured neighbor within 2 mm. Projecting true measured identity also loses native-unqualified or conflicting samples. Its result can be lower than predicted identity under a different qualification condition. These physical controls are order-dependent.

**Verdict — semantic routing dominates the aggregate loss, with mixed local mechanisms.** Correcting routes shrinks the R1/R2 gap from 271 to 72 on retrospective and from 738 to 159 on D28. The matched embedding analysis does not establish a generalized collapse of the instance head. The inherited training recipes differ in initialization, exposures and data as well as measured performance.

### 3.4 Reading it

- The matched pair contrasts compare anonymous representations and do not supply anatomical level labels to an actor.
- G0 hyperparameters are identical. The representations can change which points reach G0 and where the density thresholds and minimum supports bind.
- The archived optimization goals and V17 selection score differ from a point-weighted native vertebral-level oracle. A stronger strict-instance count can coexist with a lower native level ceiling.

### 3.5 Files

| File | Contents |
|---|---|
| `results/semantic.csv` | Confusion, precision, recall, F1 and IoU |
| `results/embedding.csv` and `results/embedding_paired.csv` | Matched-pair distances, AUROCs, purity and paired intervals |
| `results/transitions.csv` | Both, R1-only, R2-only and neither on the exact same native points |
| `results/audit.json` | Pooled results, paired effects and computational cost |

## 4. Bounded changes — can G0 gain without losing usable instances?

The V24 measured decoder reads the sealed Model B predictions, emits original-index assignments and seals them before any reference files are used for scoring.

**Criterion.** Activate a predefined branch only when the corresponding R2 D28 opportunity is at least 20 qualified correct points across at least two anatomies. For advancement require at least 25 positive native oracle points, improvements on at least two anatomies and a positive paired lower confidence bound on D28. Per-cohort strict recovery and fixed identity potential must be preserved. Fragmentation may increase at most 5%, cluster count at most 10%, and tiny or singleton counts must not rise.

### 4.1 Method

G1 divides a cluster where 4 mm measured connectivity produces two substantial components. G2 uses its original embedding density basins and requires clear inter-mode embedding separation. Each proposed split needs two core components with at least 16 points each, at least 15% of the parent cluster per core, 80% combined support and an 8 mm physical center separation. G2 additionally requires center separation over robust embedding spread at least 1.20. Small remaining groups stay assigned via the nearest corresponding measured core. At most four splits are permitted with a per-scene cap of 10% of the original cluster count, rounded down with a minimum of one. G3 uses at least three nearby points within 3 mm and a normalized embedding radius of 0.35. Existing semantic confidence must be at least 0.75 and competing reliable groups veto recovery. Recovery is capped at 4% of measured rows. G4 combines G1 and G3 only if both audit gates are open. All parameters are fixed engineering comparisons and were locked before reading any audit output.

A decoder changes memberships and therefore graph node IDs. V24 evaluates representation potential alone and leaves existing end-to-end candidates and graphs attached to their original memberships. The V24 viewer disables the archived graph when displaying a V24 membership.

### 4.2 Setup

```bash
python -m workflows.multi_anatomy.stage1_landmark_v24 "$ROOT" "$OUT" decode --workers 3 --shard "$shard"
python -m workflows.multi_anatomy.stage1_landmark_v24_summary "$ROOT" "$OUT" decoder
```

Gate `55530511` precedes candidate decoder branch `55530512`. Both use one CPU per task. The auxiliary local evaluator uses `55530861` with the same as-sealed memberships. The run cost was 60.04 case-seconds for the initial audit across three shards, 20 seconds elapsed per decoder shard, and 18 seconds for the local overlap diagnostic. No GPU jobs or model weight updates were required. The gate is an anatomy-aggregated audit summary and selecting active branches does not alter any threshold.

### 4.3 Results

The locked audit gate opened **G1 only**. Its D28 component opportunity was 33 points on three anatomies. The G2 basin opportunity was 16 points on five and G3 conservative-recovery opportunity was 11 points on seven. G4 required both G1 and G3, so it remained closed.

| Scope | G0 → G1 native oracle | Coverage-50 strict matches | Coverage-75 matches | Fragmented instances | Clusters |
|---|---:|---:|---:|---:|---:|
| D28 | 33,955 → 33,968 / 35,401 | 495 → 490 | 470 → 452 | 6 → 29 | 1,376 → 1,468 |
| Calibration | 6,187 → 6,187 / 6,519 | 82 → 82 | 77 → 73 | 1 → 5 | 185 → 199 |
| Retrospective | 13,898 → 13,959 / 14,797 | 222 → 224 | 210 → 207 | 1 → 6 | 575 → 616 |
| All 44 | 54,040 → 54,114 / 56,717 | 799 → 796 | 757 → 732 | 8 → 40 | 2,136 → 2,283 |

The G1 paired 95% oracle effect interval spans 0 to +0.10 percentage points on D28 and 0 to +1.32 on retrospective. Retrospective omissions stay at 614 and mixed-cluster loss decreases from 285 to 224. Only s1372 contributes the retrospective gain. Its mixed L2/L3 cluster splits into measured components and recovers 61 points. The strict parent-level output and its geometry show that this case contains actionable spatial information. s1233 has a 59-point theoretical 4 mm component opportunity but the large mixed cluster was outside G1's accepted bounded split list. G1 does not reproduce the component oracle for every cluster. G1 did not create singletons or increase the tiny cluster count. Fixed-optimal retrospective lumbar potential improved from 5,842 to 5,874, while substantial fragmentation increased.

An evaluator-only post-audit local test scored 388 mixed clusters with at most 48 within-level draw pairs per level and 16 nearest cross-level pairs per level pair. There were 46 retrospective R2 mixed clusters. Twenty-two reached embedding AUROC at least 0.80 and six had nonzero component opportunity. s1372 cluster 0 had within-cluster embedding AUROC 0.519 versus geometry AUROC 0.803. s1395 cluster 34 had embedding AUROC 0.842 with zero tested component opportunity. Different missed structures have different usable evidence.

**Verdict — G1 failed advancement.** D28 gain was below the 25-point requirement, D28 strict match recovery deteriorated, and excessive fragmentation failed on all three cohorts. G1's retrospective representation-only ceiling is 94.34%, 395 points short of 97% and 543 short of 98%. The actor method remains G0. No downstream compatibility run was activated.

### 4.4 Reading it

- A split can raise pointwise level capacity by introducing an extra label. A representation useful for numbering must also improve or preserve strict instance recovery and physical support.
- The graphical state of V24 variants does not reuse selections, graph edges or absolute numbering generated for an incompatible cluster partition.
- A bounded decoder result does not promote E0 or official R2/G0.

### 4.5 Files

| File | Contents |
|---|---|
| `decoder_gate.json` | Exact eligible branches and audit opportunity |
| `decoder/actor` | Sealed measured-only assignments and measured edits |
| `results/decoder_cohort.csv` and `results/decoder_anatomy.csv` | Capacity, fragmentation, coverage and quality |
| `results/decoder.json` | Exact advancement checks |
| `results/mixed_local.csv` | Local embedding, geometry and joint separation per mixed cluster |

## 5. Review and recommendation — what should be tested next?

The existing Pipeline Replay exposes semantic confidence, clusters, rejected measured support, local two-dimensional embedding projections, and reference-only per-cluster oracle loss.

**Criterion.** Verify all 44 measured geometry and vertex arrays and load evaluator data only through Reference. Run Stage 1 regression, Chromium and the offline ZIP manifest check.

### 5.1 Method

Display the V17 and archived J-Long embeddings separately via case-local PCA. The viewer uses the same point coordinates for R1, R2 and any decoder variant. Proposed partitions have no numbered map. The original calibrated B-mode raster, camera, poses and replay propagation remain in the inherited viewer.

### 5.2 Setup

```bash
python -m unittest discover -s tests -p 'test_stage1*.py'
python -m workflows.multi_anatomy.stage1_landmark_v24_review "$ROOT" "$OUT" viewer
node workflows/multi_anatomy/pipeline_replay/verify_scan.js /apps/chrome/bin/chrome \
  "$ROOT/stage1-pipeline-replay-bmode-20261211/before" "$OUT/review/viewer" "$OUT/verification" \
  V17-frozen V18 V19 V20 V21 V22 V23 V24
python -m workflows.multi_anatomy.stage1_landmark_v24_review "$ROOT" "$OUT" package \
  --destination /orange/lampotan/shared/vinhnguyen1/sonogym-v24
```

### 5.3 Results

**Verdict — audit and engineering verification passed. Retain the current representation and downstream champions.** The Stage 1 unittest run passed 493 tests in job `55530680`. The first Chromium runner `55530681` assumed every comparison view exposed a graph. The V24 view intentionally removes graph and graph-details arrays, so its verification now uses dedicated shape and graph-absence checks. Job `55531183` passed all 44 geometry and payload checks, native and trapezoid calibration regression, R1/R2/G1 switching, embedding display and separate ownership loading under Reference. The viewer is served through the existing allocation workflow.

**Primary recommendation — a measured lumbar-versus-Sacrum routing audit in Model B.** Use anatomy-held comparisons with frozen A2 and a preserved Sacrum precision and boundary guard. Quantify whether recoverable low-margin or incorrectly routed lumbar points can be admitted from the existing logits. Score PCO and instance quality on the same measured indices, including the s1233 and s1372 mixed clusters as diagnostic cases. A separately approved Model B training study can target those directional semantic errors if calibrated routing alone is insufficient. Keep evaluation of G0, landmark effects and final numbering as distinct gates. The current archive does not establish performance on genuinely unseen anatomies.

The dominant aggregate limitation is Outcome B. Local spatial separability is measurable in several mixed clusters, including the successful s1372 split. Instance embedding overlap can also occur locally. These mixed cases do not establish a common causal training defect or justify accepting G1's fragmentation.

### 5.4 Reading it

- Model A V3 A2 and archived E0 retain their champion roles. Official R2/G0 remains in place.
- Clinical validation is NOT_ESTABLISHED. Phase 1 remains open.

### 5.5 Files

| File | Contents |
|---|---|
| `viewer/index.html` | Offline replay entry point inside the review ZIP |
| `review/manifest.json` | Per-case vertex alignment, separate payload digests and viewer hashes |
| `verification/` | Chromium receipt and screenshots |
