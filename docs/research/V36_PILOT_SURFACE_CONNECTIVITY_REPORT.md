# V36-Pilot — Physical surface connectivity

**Decision. NO-GO for using the tested connectivity evidence as a new anatomical relationship signal.** Registered cortical returns support real intermediate paths. Within the primary distance- and coverage-matched E0 sample, B1 connects **34/149 same-vertebra pairs and 31/149 adjacent-vertebra pairs**. This is a positive likelihood ratio of **1.10**, **52.31% precision** and **22.82% recall**. The matched AUROC is **0.515**. The frozen embedding distance reaches **0.683** on these same pairs. No B1 score yields 90% precision in this matched sample.

The pilot uses measured simulated ultrasound only. Model checkpoints, numbering, candidate generation and existing maps retain their roles and their original 2 mm fixed-domain evaluation. The benchmark remains **23,272/28,138** lumbar joint bins. All 44 anatomies have prior development exposure. Phase 1 remains open and clinical validation is **NOT_ESTABLISHED**.

## 1. Surface availability — do registered returns cover the space between structures?

**Criterion.** Proceed after the fitting preflight only if the sealed observations contain usable intermediate surface measurements and retain exact frame, pixel, world and fusion correspondence.

### 1.0 Quantities

| Term | Meaning |
|---|---|
| Endpoint | Archived E0 TP, SAP or SP cluster on the exact V34 measured grid |
| Intermediate | An actual measured vertex on a path, outside existing anatomical clusters |
| UNKNOWN | Coverage or linkage is insufficient to adjudicate a path |
| No supported path | A corridor has sufficient sampled support for this test, and the graph does not exhibit a qualified path. The physical relationship remains unresolved |
| Positive and negative | Two distinct physical structures from the same and adjacent lumbar vertebrae, respectively |

### 1.1 Method

Verify E0 fused points, authentic raw-to-fused membership, coordinates, cluster identity, part and side against the V32 E0+S1 inventory, the V34 repair output and the archived E0 actor. Recompute raw 3D echo positions from registered frame, column, depth row, origin and image basis. Read only the pose and frame whitelist from V3 supervision. Verify V31 held A2 archives against the original A2 raw and fused outputs and the exact raw frame/pixel/fusion mapping. The supplementary A2 graph transfers E0 endpoints with 2 mm measured correspondence and an ambiguity check. It uses the same evaluated physical structures and never substitutes a separate anatomical map. Points outside modeled classes remain available for paths.

Measure unassigned intermediate support in a 5 mm corridor between the closest endpoints, using 3.2 mm axial bins. At least 70% occupied bins indicates a sampled corridor. A qualified B1 path also supplies observed intermediate support when the path is curved outside that straight corridor. Partial corridors have at least three raw-registered fused intermediate vertices. A distance-only path with incomplete corridor coverage is reported with uncertain provenance; the remaining group has insufficient support. Separately verify and count the V34 archived virtual complementary and executed transverse echo hits within 2 mm of E0 clusters. These limited transverse captures are not pooled into the primary longitudinal graphs.

### 1.2 Setup

| Item | Source |
|---|---|
| Fitting preflight | s0358 and s0812, both in archived V17 fold-0 fitting |
| Excluded evaluation cases | Remaining 42 anatomies from the locked V3 plan |
| E0 originals | V3 E0 actor and its frozen D0 measured cloud, V32 E0+S1 and V34 repair seals |
| A2 originals | V31 held observations and V3 A2 raw/fused clouds |
| Supplemental transverse | V34 public complementary and robot-transverse echo banks |
| Rules | [Protocol](../../experiments/multi_anatomy/v36_surface/protocol.json) |

The exact submission commands and source receipts are in §4. The two fitting anatomies are used only for engineering checks. The evaluation retains every excluded anatomy.

### 1.3 Results

**Pass for availability.** The two fitting cases yield 450 measured structure-pair opportunities per route. E0 and A2 respectively show supported intermediate measurements on 182 and 133 of these opportunities. When the measured graph is required, 56 E0 and 35 A2 fitting pairs exhibit B1 paths. These fitting numbers carry no evaluator class assignment.

Across all 44 source archives the V31 counts reproduce exactly: **37,405 synchronized frames, 4,029,557 A2 echo hits, 545,847 A2 fused vertices and 140,745 A2 fused vertices with support from multiple scan lanes**. E0 provides **3,993,078 echo hits, 554,673 fused points and 136,260 multi-lane vertices**. Both routes reproduce the registered pixel positions to within **0.000035 mm**. This checks internal registration consistency. It does not independently measure physical transducer pose error.

| Endpoint availability | Anatomies with route | Endpoints checked | Endpoints with matched echoes | Endpoints with multiple lanes |
|---|---:|---:|---:|---:|
| Archived E0 longitudinal raster | 42 | 2,038 | 2,038 | 1,906 |
| V34 virtual complementary | 7 | 329 | 230 | 133 |
| V34 executed robot transverse | 7 | 329 | 217 | 132 |

Of the 3,392 distinct qualified E0 physical pairs, **1,017** show intermediate support, **443** show partial support, **146** show uncertain provenance, and **1,786** show insufficient intermediate observations. The corresponding A2 counts are **1,059**, **521**, **157** and **1,647**, with eight further unmapped endpoints.

### 1.4 Reading it

- The archive contains real intermediate sampling. Endpoint visibility is much more prevalent than a traceable connection.
- The complementary and executed archives cover a limited subset of the cohort. The plane audit measures added endpoint support. It does not establish an acquisition benefit for connectivity.
- Scan lanes and binned pose cells describe provenance diversity. They are correlated and do not count as independent anatomy observations.

### 1.5 Files

[Availability by anatomy](V36_PILOT_SURFACE_AVAILABILITY.csv) · [Archive and echo counts](V36_PILOT_ARCHIVE_AND_PROVENANCE.csv) · [Plane support by anatomy](V36_PILOT_CLUSTER_PLANE_COVERAGE_SUMMARY.csv) · [Artifact hashes](V36_PILOT_ARTIFACTS.csv)

## 2. Connectivity — does measured observation provenance add discrimination?

**Criterion.** On matched pairs, a useful B1 operating region should approach likelihood ratio 3 and precision 90% with at least 30% recall. Advance only with evidence of an incremental effect across anatomies compared with distance-only graphs, geometry and existing relation scores.

### 2.1 Method

- **G0** uses measured centroid separation, with a fixed 28 mm binary operating point. The recorded nearest-vertex distance is also included in matching. The embedding comparator ranks by frozen E0 cluster-mean embedding distance. It has no binary operating point.
- **G1** uses the original archived geometric relationship and E2 offset probabilities for exactly the edges where the archive has a prediction. E2 predicts same-vertebra when its signed relative-offset argmax is zero.
- **B0** connects measured fused neighbors no more than 3.2 mm apart.
- **B1 geometry ablation** retains those edges after a local tangent and normal compatibility check using PCA within 4.5 mm. Poorly defined normals do not become negative evidence.
- **B1** additionally requires an actual pair of adjacent B-mode columns or reciprocal returns in adjacent registered same-lane poses. The return depth change must be within 1.5 mm. Temporal support requires a 0.3–3.2 mm measured pose step and beam angle change within 10°. Edges cannot exceed 3.2 mm in the fused cloud. Frame, lane and pose-cell counts, plus weak steps, are preserved.

No graph uses reference labels. Existing anatomical clusters become endpoints and terminals. Paths have at least three intermediate measured points, cannot travel through another assigned cluster, and are bounded to 64 mm. Path score is exp(−path length/64) divided by the path-to-straight length ratio floored at one. No-observation queries have no evidence of same-vertebra connection. UNKNOWN is reported separately and contributes no positive call in denominator-preserving metrics.

A bounded shortest-path search can choose a short shortcut with fewer than three intermediate nodes in a broad graph and a valid longer route in its edge subset. The control reconciliation offers a found valid path to each edge superset if that path is shorter than the existing qualified witness or supplies the first qualified witness. This changes no B1 path, distance or threshold. It makes the baseline conservative and removes a search-order advantage for B1. The corrected tables supersede the preliminary graph-control metrics. The resulting actor scores were sealed again before final scoring.

Reference adjudication uses the sealed E0 native ownership archive. The original 65%-of-cluster reference coverage floor yields only **two same-vertebra and three adjacent pairs**. That sensitivity remains in the release. The alternative witness qualification uses the published V30 rule, with at least six qualified references and 80% agreement, with additional coherent part, level and side checks. This was verified in the two fitting cases, where the strict floor qualifies 0/24 and 0/48 endpoint clusters, and the sparse witness rule qualifies 13/24 and 22/48. Existing graph scores and thresholds were frozen during the evaluator correction. Mixed clusters remain unadjudicated. This lower support criterion limits the inference to the qualified subset.

Pair outcomes use distinct physical part/side/level identities. Exclude fragments of the same reference structure and choose one representative measured pair per unordered reference pair using larger endpoint cluster support, prior to any pair-score comparison. Use those same E0 representatives on A2. For hard matching, use within-anatomy one-to-one assignment with exact part-pair grouping and calipers on nearest-point and centroid distance, longitudinal/lateral/depth separation, corridor coverage, lane support and log density. The full original denominators retain UNKNOWN. Matched AUROC intervals resample whole anatomies with 2,000 bootstrap replicates. Score-sweep comparisons are descriptive evaluator comparisons and do not establish a new actor operating threshold.

### 2.2 Setup

Jobs 55798231, 55798463, 55798616 and 55798657 seal the graph scores and perform the adjudication and control accounting. The final E0 archive has 15,741 measured cluster pairs. The sparse witness rule leaves **11,951 unadjudicated**, 325 nonadjacent, and ten same-structure fragment pairs. The remaining 3,455 measured same or adjacent pairs deduplicate to **3,392 physical pairs** on 42 anatomies. The E0 matched sample contains 149 positives and 149 hard negatives on 36 anatomies. A2's independent observation-coverage matching yields 122 and 122 on 34 anatomies. E2-specific hard matching yields only two positive and two negative pairs on E0. The larger E2 comparison is separately reported on **the same 754 positive and 559 adjacent pairs with an archived prediction** and is not distance-matched.

### 2.3 Results

**E0 all distinct qualified pairs**

| Method | Same connected / 1,197 | Same rate | Same UNKNOWN | Adjacent connected / 2,195 | False connection rate | Adjacent UNKNOWN | AUROC | Average precision |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| G0 direct distance | 317 | 26.48% | 0 | 460 | 20.96% | 0 | .558 | .434 |
| Frozen embedding distance | — | — | 0 | — | — | 0 | .838 | .726 |
| G1 geometric relations | 732 | 61.15% | 443 | 46 | 2.10% | 1,636 | .766 | .754 |
| G1 E2 | 753 | 62.91% | 443 | 21 | 0.96% | 1,636 | .765 | .747 |
| B0 distance graph | 316 | 26.40% | 833 | 385 | 17.54% | 1,662 | .544 | .379 |
| B1 geometry ablation | 314 | 26.23% | 834 | 365 | 16.63% | 1,673 | .547 | .381 |
| B1 registered observations | 179 | 14.95% | 924 | 163 | 7.43% | 1,800 | .537 | .376 |

**E0 distance- and coverage-matched**

| Method | Same connected / 149 | Same rate | Same UNKNOWN | Adjacent connected / 149 | False connection rate | Adjacent UNKNOWN | AUROC | Average precision |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| G0 direct distance | 61 | 40.94% | 0 | 62 | 41.61% | 0 | .516 | .530 |
| Frozen embedding distance | — | — | 0 | — | — | 0 | .683 | .592 |
| G1 geometric relations | 100 | 67.11% | 49 | 1 | 0.67% | 146 | .832 | .834 |
| G1 E2 | 100 | 67.11% | 49 | 2 | 1.34% | 146 | .831 | .834 |
| B0 distance graph | 43 | 28.86% | 100 | 48 | 32.21% | 92 | .486 | .507 |
| B1 geometry ablation | 43 | 28.86% | 100 | 44 | 29.53% | 94 | .498 | .511 |
| B1 registered observations | 34 | 22.82% | 107 | 31 | 20.81% | 103 | .515 | .523 |

B1 marks 342 of 3,392 qualified E0 pairs positive and is UNKNOWN on 2,724 (80.31%). The rest have enough corridor support for a no-path outcome under the locked rule. On full E0, positive likelihood ratio is **2.01** and precision is **52.34%**. Matching leaves a **2.01 percentage-point** difference between positive and hard negative connection rates. The paired anatomy-macro difference is **+5.03 pp** with 95% interval **[−3.61, +14.78] pp**. B1 connects false adjacent pairs in 163/2,195 overall and 31/149 in the hard matched set. Of the 163 false connections, 88 have support from at least two scan lanes.

At **34/149 matched positives** (22.82% recall), B1 makes **31** false calls, B0 **39**, the geometry ablation **35**, G0 **34**, the embedding **27** and E2 **0** on this pair set. The first three use the same physically admissible path support. The improvements versus the two graph controls do not establish an anatomy-wide gain. B1 minus B0 matched macro AUROC is **+0.018 [−0.006, +0.042]** and B1 minus B1 geometry ablation is **+0.008 [−0.013, +0.029]**. The best precision in the matched B1 score sweep is **5/7 (71.43%)** at **5/149 (3.36%)** recall. There is no threshold at 90% precision, and the graph flags fewer than 30% of the positives even with every path admitted.

On the identical E2-common E0 subset, E2 AUROC is **.985**, embedding distance is **.859** and B1 is **.541**. The coverage of archived E2 edges is selective. This common-support result and the four-pair E2 hard match provide no evidence that B1 adds information above the archived relation model. They do not establish performance on unscored E2 edges.

A2 preserves the same weak effect with more measured surface support. B1 connects **171/1,197 same** and **148/2,195 adjacent** physical pairs on all A2 queries. After matching on A2 support, it connects **28/122** same and **23/122** adjacent, yielding **1.22 LR**, **54.90% precision**, **22.95% recall** and **.519 AUROC**. This supplemental surface source also fails the screen.

**Verdict. NO-GO.** The B1 filter rejects some geometrically plausible false links. The residual matched separation and incremental discrimination are too small to justify adding this signal to numbering or allocating a follow-up training campaign.

### 2.4 Reading it

- Incomplete observation contributes substantially to UNKNOWN. There is also a specificity problem on **observed** paths. The frequent matched adjacent connections and multi-lane false paths prevent treating this exclusively as an acquisition-coverage limitation.
- The frozen measured geometry and embedding already contain stronger relative relationship cues. This pilot says nothing about the connectivity of unmeasured physical bone.
- Native reference ownership is sparse, so the extended result is explicitly conditional on coherent qualified witness clusters. Anatomical identity scores and maps do not change.

### 2.5 Files

[Arm comparisons](V36_PILOT_COMPARISON.csv) · [Strict original qualification](V36_PILOT_STRICT_COMPARISON.csv) · [Matched assignments](V36_PILOT_MATCHES.csv) · [Matched per-pair measurements](V36_PILOT_MATCHED_PAIR_MEASUREMENTS.csv) · [Per-anatomy and part-pair results](V36_PILOT_ANATOMY_AND_PART.csv) · [Paired bootstrap](V36_PILOT_BOOTSTRAP.csv) · [Matched recall](V36_PILOT_MATCHED_RECALL.csv) · [E2 score strata](V36_PILOT_E2_CONDITIONAL.csv) · [Precision–recall plot](v36_surface_examples/matched_precision_recall.png)

The full per-pair archive, including unadjudicated queries and all raw path-score receipts, is `/orange/lampotan/shared/vinhnguyen1/sonogym-v36-surface/final/PAIR_MEASUREMENTS.csv`. All score thresholds are in the sibling `PR_CURVES.csv`. The raw source-frame and path indices remain in the sealed actor JSON files.

## 3. Review — inspect real measured paths and failure cases

**Criterion.** Show E0 endpoints, measured support, actual archived frames and independent ownership overlays for each required outcome.

### 3.1 Method

Use existing sealed E0 measured clouds and the V3 registered B-mode archive to render static review panels. The actor panel uses neither evaluator labels nor reference colors. Each evaluator panel is a separate image. A case without a path shows endpoint observations rather than pretending to display connecting echoes.

### 3.2 Setup

Select one representative per requested outcome from the frozen evaluation rows. Prefer E0 and matched examples. These rows are descriptive and do not choose an operating point.

### 3.3 Results

| Example | Case and cluster IDs | Observation | Measured view | Evaluator |
|---|---|---|---|---|
| Same-vertebra connection | s0727, 5 and 31 | Three intermediate vertices, 11 supporting frames, two lanes | [Measured](v36_surface_examples/same_connection_measured.png) | [Ownership](v36_surface_examples/same_connection_evaluator.png) |
| Adjacent separation under the rule | s1374, 6 and 23 | Sufficient corridor support with no B1 path | [Measured](v36_surface_examples/adjacent_separation_measured.png) | [Ownership](v36_surface_examples/adjacent_separation_evaluator.png) |
| Same vertebra with missing support | s0965, 0 and 28 | B1 abstains | [Measured](v36_surface_examples/missing_surface_measured.png) | [Ownership](v36_surface_examples/missing_surface_evaluator.png) |
| False adjacent connection | s0915, 4 and 27 | Three intermediate vertices, six frames on one lane | [Measured](v36_surface_examples/false_connection_measured.png) | [Ownership](v36_surface_examples/false_connection_evaluator.png) |
| Local improvement over centroid distance | s1403, 6 and 18 | Distance selects an adjacent pair; B1 has no supported path | [Measured](v36_surface_examples/incremental_example_measured.png) | [Ownership](v36_surface_examples/incremental_example_evaluator.png) |
| Same result as distance | s1379, 3 and 19 | Both select the same-vertebra pair | [Measured](v36_surface_examples/unchanged_example_measured.png) | [Ownership](v36_surface_examples/unchanged_example_evaluator.png) |

**Pass for review coverage.** All six outcomes have actual measured and separate evaluator panels. No viewer was added.

### 3.4 Reading it

- The s0915 path passes through measured points and uses genuine registered cortical echoes. Those facts alone do not prove the two endpoint structures share an owner.
- Both successful and false B1 paths occur with support repeated across multiple views. The examples are explanatory observations and do not increase the count of independent anatomies.

### 3.5 Files

[Example manifest](V36_PILOT_EXAMPLES.csv) · [Measured and evaluator images](v36_surface_examples/)

## 4. Resource and reproducibility receipts

**Criterion.** The pilot uses at most four CPU cores concurrently and 15 minutes total allocated elapsed, with zero GPU, zero neural training and zero new ultrasound acquisition.

### 4.1 Method

Execute one CPU job at a time in `anest-dept` from immutable source archives. Score only the frozen actor inventory. Runtime per job includes opening and hashing the archives and, where applicable, static plotting.

### 4.2 Setup

From the study checkout, use the pinned archives listed in the resource table. All starts use the established HPG CPU wrapper.

```bash
r=/blue/lampotan/share/vinhnguyen1/cssalt-sonogym-runtime
a=/blue/lampotan/share/vinhnguyen1/cssalt-sonogym/artifacts
w=/orange/lampotan/shared/vinhnguyen1
o=$w/sonogym-v36-surface
login_checkout=/blue/lampotan/share/vinhnguyen1/cssalt-sonogym

sbatch --chdir="$login_checkout" --job-name=v36-surface-check --output="$o/preflight-%j.log" \
  hpg/jobs/v36_surface.sbatch "$r" "$o/preflight-source.tar.gz" "$a" "$w" "$o/preflight" preflight --revision 17f3adb082cd33eebcbdbf1faa33febc72cf0199
sbatch --dependency=afterok:55798086 --time=00:12:00 --chdir="$login_checkout" --job-name=v36-surface-audit --output="$o/audit-%j.log" \
  hpg/jobs/v36_surface.sbatch "$r" "$o/audit-source.tar.gz" "$a" "$w" "$o/full" full --revision 49134415ad4d612dab77344d02f1fa2430fa624b
sbatch --dependency=afterok:55798231 --time=00:01:00 --chdir="$login_checkout" --job-name=v36-plane-coverage --output="$o/coverage-%j.log" \
  hpg/jobs/v36_surface.sbatch "$r" "$o/coverage-source.tar.gz" "$a" "$w" "$o" coverage 506da4060ea81702830d36cf1da4919b215243a7
sbatch --dependency=afterok:55798324 --time=00:02:00 --chdir="$login_checkout" --job-name=v36-native-eval --output="$o/native-%j.log" \
  hpg/jobs/v36_surface.sbatch "$r" "$o/native-source.tar.gz" "$a" "$w" "$o" adjudicate 8f3d0e3272029f4822cd8223c47b55be39e5ed72
sbatch --dependency=afterok:55798463 --time=00:02:00 --chdir="$login_checkout" --job-name=v36-distinct-pairs --output="$o/distinct-%j.log" \
  hpg/jobs/v36_surface.sbatch "$r" "$o/distinct-source.tar.gz" "$a" "$w" "$o" adjudicate 7186dde786e987106743b1c8ae49f346e0c9b818
sbatch --dependency=afterok:55798616 --time=00:02:00 --chdir="$login_checkout" --job-name=v36-nested-controls --output="$o/nested-%j.log" \
  hpg/jobs/v36_surface.sbatch "$r" "$o/nested-source.tar.gz" "$a" "$w" "$o" nested 9a0fdf504fd50c4c7addae1d34815efa47f7075b
```

The wrapper forces one numerical thread for OpenMP, BLAS and MKL. All four allocated cores are charged for reporting. The six commands refer to the original dependency IDs. A reproduction replaces them with its own corresponding job IDs and uses the matching source revisions.

### 4.3 Results

| HPG job | Step | Runtime |
|---|---|---:|
| 55798086 | Fitting preflight | 00:14 |
| 55798231 | Locked graph scores and strict ownership | 01:12 |
| 55798324 | Longitudinal and transverse coverage audit | 00:12 |
| 55798463 | Sparse archive ownership check | 00:18 |
| 55798616 | Distinct physical pair accounting | 00:16 |
| 55798657 | Nested graph-control consistency and final review | 00:21 |

**Pass for scope and execution.** All six jobs exit zero. Total allocation is **2:33 elapsed and 10:12 CPU-core minutes**, with zero GPUs. No image acquisition or model training ran. The evaluator writes measurement and review artifacts only. Verification checks the terminal-cluster constraint, all 84 pre- and post-reconciliation actor seals, physical-pair uniqueness, nested-control consistency, CSV schemas, figure files and report links.

### 4.4 Reading it

- The post-score work corrects evaluator unit accounting and makes distance control reachability consistent with its broader edge set. It neither tunes nor regenerates the B1 graph.
- The scientific stopping decision is independent of engineering checks passing. This pilot closes with NO-GO and does not launch a follow-up campaign.

### 4.5 Files

[Slurm accounting](V36_PILOT_JOBS.csv) · [Source and artifact SHA-256](V36_PILOT_ARTIFACTS.csv) · [Per-case input hashes](V36_PILOT_INPUT_HASHES.csv)
