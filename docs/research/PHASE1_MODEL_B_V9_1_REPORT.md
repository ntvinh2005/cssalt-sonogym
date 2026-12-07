# Model B V9.1 anatomical instance center discovery

V9.1 compares a variable-count center decoder with frozen individual TP, SAP and SP clustering. It preserves Model A, the measured surfaces, R2-61 semantics and the V9 M1 checkpoint.

## Result

**Center decoding improves SP coverage on frozen M1 embeddings, with no evidence of reliable XYZ-only center discovery across cohorts.** The selected D1-M1 matches 15/16 calibration, 35/44 historical-validation and 38/43 retrospective structures. Frozen M1 matches 13/16, 34/44 and 38/43. Historical-validation SP at 75% coverage doubles from 3/10 to 6/10. The SP calibration coverage guard and the 90% per-class target remain unmet. SP reference-centroid stability fails the D2 gate.

## 1. Frozen replay and center stability — what limits complete-link decoding?

`stage1_landmark_v91_audit` measures physical and embedding extent, reference center stability and held-query assignment. `stage1_landmark_v91_run replay` recomputes M1 and XYZ complete-link memberships and checks equality with the archived arrays on fitting and calibration.

**Criterion.** Reproduce the fixed V8/V9 baselines. Diagnose the bound on qualified points and retain the separate evidence for incomplete semantics, unassigned points and competing identities. Require at least half of the eligible fitting references and at least four contributing anatomies within each class to support stable offset targets before testing D2.

### 1.1 Method

- The complete-link comparison uses the V9 selected distance 1.50 for both M1 and XYZ, per part. The replay keeps the archived semantic acceptance threshold and minimum cluster size. Stored C1 clusters are independently rescored against V8.2.
- Compute a measured reference center as the coordinatewise median of qualified measured support. Compare displacements for 24 half-samples, individual representative-lane removals and six directional omissions of a quarter of the points. Six-point subsamples and largest 4 mm reference component centers provide additional sensitivity measurements. A stable target has at least 12 qualified points, at least one valid representative-lane removal, and all three 90th-percentile displacements within 6 mm and within a quarter of the nearest same-class reference center distance.
- Keep held reference queries at alternating sorted vertex indices. Derive centers from the remaining labelled points, constrain comparisons by the frozen semantic eligibility and distinguish this analysis from actor performance.
- For actor center matching, match accepted centers to these measured reference medians one-to-one within 45% of the nearest reference-center distance, clipped to 4–12 mm. Maximize admissible matches before minimizing their summed distances. Classify unmatched accepted centers that are inside an admissible radius as duplicates. Report other accepted centers as undetermined because qualified reference support is incomplete. A held query can be semantically rejected, lack a matched center, have a matched center but remain unassigned, be assigned to a wrong cluster, or be correctly assigned.

### 1.2 Setup

| Input | Value |
|---|---|
| Parent commit | `82e9ac0826d34bf2bb4508eed11ad30da93ff72e` |
| Dataset | `artifacts/stage1-model-b-v8-2-20261206/release` |
| Frozen archive | `artifacts/stage1-model-b-v9-20261206/run` |
| M1 checkpoint | epoch 60, SHA-256 `1b57231feef5e0accbf294a59970b544fe9c037ed97ae34f96263456031c2a18` |
| Fitting | s0010, s0878, s0461, s1361, s0058, s1391, s0014, s0015 |
| Calibration | s1365 |
| Historical validation | s0629, s1371 |
| Retrospective | s1336, s1082 and s1082 recovery |

Use `python -m workflows.multi_anatomy.stage1_landmark_v91_audit RELEASE V9_RUN OUT --phase development` and `python -m workflows.multi_anatomy.stage1_landmark_v91_run replay RELEASE V9_RUN OUT`. Full paths and command environment appear in `REPRODUCE.md`. The eight fitting and one calibration clouds contribute 161 eligible references. Both dataset-level and per-session input checksums are verified. The scientific evaluation retains all the original clouds.

### 1.3 Results

**Verdict.** The D0 baselines reproduce. The hard bound directly rules out reunifying the current qualified fragmented SP union in six cases. Most fragmented reference unions fit inside the calibrated bound.

M1 has 40 fragmented eligible references across fitting and calibration. Six qualified fragment unions exceed distance 1.50, all in SP. This includes four of 25 fragmented fitting SP references and two of three fragmented calibration SP references. Zero of the 38 fragmented XYZ references have a qualified fragment union above its cut. Full predicted cluster unions across separate complete-link groups always violate the cut, which follows from the clustering procedure. That fact alone does not explain whether their reference support should have shared an instance. Using only frozen-semantic-qualified support, the 1.50 bound did not prove 50% or 75% coverage impossible for either arm when enough semantic support existed.

In an evaluator-only counterfactual, complete-link receives the frozen-semantic-qualified points of one reference identity in isolation. Eight of 28 SP references fragmented by full-scene M1 still miss 75% coverage under the same cap, while 20/28 recover. All 24 SP references fragmented by full-scene XYZ recover at 75% in isolation. Every actually fragmented TP and SAP reference also recovers at least 75% in isolation for both representations. Removing competing and unlabelled surround measurements changes most outcomes, which implicates full-scene grouping and assignment as well as the cap.

| Fitting part | Stable / eligible | Stable anatomies | Median radial P90 spread | Median nearest same-class center distance | Median lane-removal P90 shift | Median six-point P90 shift |
|---|---:|---:|---:|---:|---:|---:|
| TP | 46/60 | 8 | 8.41 mm | 31.57 mm | 2.26 mm | 4.33 mm |
| SAP | 30/47 | 8 | 6.72 mm | 30.03 mm | 2.05 mm | 2.64 mm |
| SP | 11/38 | 6 | 14.13 mm | 27.57 mm | 6.27 mm | 7.09 mm |

Nearest-center displacement by longitudinal, lateral and posterior axis has fitting medians of 30.55, 2.24 and 5.54 mm for TP, 28.69, 3.40 and 6.21 mm for SAP and 26.23, 1.37 and 3.48 mm for SP. Stability on calibration is 4/6 TP, 4/5 SAP and 2/5 SP. These centers summarize observed surfaces, so directional omissions can shift the center of a legitimate anatomical structure.

On frozen-semantic-supported alternating reference queries, both M1 and XYZ obtain 617/617 fitting and 87/87 calibration SAP assignments. SP obtains 1,857/1,880 fitting and 323/327 calibration for M1, compared with 1,846/1,880 and 320/327 for XYZ. These counts demonstrate that suitable labelled centers separate many qualified queries. They do not establish automatic discovery on the unlabelled surface.

### 1.4 Reading it

- For many SP observations fragmentation depends on how other measured points influence clustering or how the point assignment interacts with the semantic mask. Qualified support occupies only part of the measured surface.
- A center target inferred from a few isolated echoes is not a complete anatomical center. D2 needs stable supervision for the difficult SP class as well as TP and SAP.

### 1.5 Files

`phase_a.json`, `d0_reproduction.json` and `linkage_counterfactual.json` with their seals. Per-instance records include measured and embedding extent, semantic eligibility, fragment coverage and competing reference identities.

## 2. Center discovery — does a variable-count decoder improve measured instances?

`stage1_landmark_v91_decoder` searches local density modes, then refines center and shape. `stage1_landmark_v91_run` freezes bounded decoder settings and generates actor-only predictions for all 14 sessions.

**Criterion.** Retain the 90% per-class strict target at 85% qualified purity and 50% reference coverage. Compare the 75% coverage metric, largest-cluster reference coverage, fragmentation, merging, duplicate pure predictions and unassigned points. Prefer settings satisfying the calibration SP coverage and fragment burden guard.

### 2.1 Method

- Retain the frozen category and confidence threshold of 0.60. Pool same-part measured observations at 2.5 mm and compute weighted Gaussian density in the scaled representation with standard deviation 0.50 and support radius 1.25. Ascend within radius 0.70 to density maxima. Keep centers with at least six measured points. Suppress a neighbor within 0.75 scaled units when midpoint density reaches at least 75% of the weaker peak; record rejected hypotheses. This permits a variable number of centers.
- For each center, assign by distance in its own diagonal shape. The 80th-percentile axis deviations determine scale after shrinkage and clipping to 0.72–1.45. Apply a two-step median and shape refinement, maximum compatibility distance 2.20 and nearest-versus-second margin 0.08. This allows noncontiguous measurements to share a center. Low-confidence, ambiguous and insufficiently supported measurements stay unresolved.
- The physical bandwidth along X/Y/Z is 12/16/12 mm for TP, 12/11/13 mm for SAP and 11/10/17 mm for SP. The broader posterior bandwidth for SP reflects elongated observed surfaces and the separate longitudinal evidence in the V8 fitting investigation. D1-M1 uses the full frozen embedding, expands the V9 embedding units by its 24 mm coordinate factor, and scales residual dimensions by the geometric mean physical bandwidth. The selected M1 marker is the closest assigned measured point to the refined embedding center. The XYZ marker is the refined physical coordinate median.
- Search the same three bandwidth multipliers, 0.8/1.0/1.2, for D1-XYZ and D1-M1. Give calibration 55% and fitting 45% of the score. Average part-wise with weights 1.0 for strict recall, 0.8 for 75% recall, 0.20 for largest-cluster reference coverage, minus 0.30 for fragmented instances, 0.25 for merges, 0.10 for pure duplicates and 0.04 for unassigned points. Normalize the instance burdens by reference count and unassigned points by measured count. Rank ahead the settings that keep SP calibration coverage within five percentage points of C1 and add at most one fragmented or duplicate instance. Ties prefer higher calibration score and bandwidth nearer 1.0.
- D2 requires D1 to miss the engineering criterion and the stability gate in §1 to pass. The development gate rejects D2 because only 11/38 eligible fitting SP references are stable. An optional training path was prepared and verified on synthetic regression cases; no optimization, checkpoint selection or incremental learned-vote result is part of the V9.1 experiment.

### 2.2 Setup

Run `python -m workflows.multi_anatomy.stage1_landmark_v91_run d1 RELEASE V9_RUN OUT`, `decide-d2`, `freeze` and `predict` with the same paths. Once `freeze.json` seals every actor prediction, run `python -m workflows.multi_anatomy.stage1_landmark_v91_audit RELEASE V9_RUN OUT --phase final --arms D1-XYZ D1-M1 --freeze OUT/freeze.json`.

| Step | Configuration |
|---|---|
| Development | Fitting and calibration only, two CPU cores, Slurm 54474027 |
| Freeze, replay, held evaluation and browser | Two CPU cores, Slurm 54474077 |
| V9 D0 | C1, M1 complete-link, XYZ complete-link |
| V9.1 | D1-XYZ and D1-M1, same candidate grid |
| Selection inputs | Fitting and calibration evaluation, sealed before any held evaluation |

Held cohorts are development-exposed, and both s1082 scans come from one anatomy. The original R2-61 representation has fitting and historical calibration dependencies. This comparison does not establish independent anatomical transfer.

### 2.3 Results

**Verdict.** D1 on the frozen M1 representation recovers more complete SP instances and reduces several measured fragmentation errors. The calibration coverage guard and 90% per-class gate remain unmet. D1 on XYZ alone is unreliable across cohorts.

| Cohort | C1 strict / fuller | M1 strict / fuller | XYZ strict / fuller | D1-XYZ strict / fuller | D1-M1 strict / fuller | Eligible |
|---|---:|---:|---:|---:|---:|---:|
| Fitting | 118 / 109 | 135 / 105 | 129 / 114 | 126 / 119 | 133 / 129 | 145 |
| Calibration | 13 / 11 | 13 / 10 | 14 / 10 | 12 / 11 | 15 / 14 | 16 |
| Historical validation | 29 / 25 | 34 / 26 | 34 / 30 | 29 / 27 | 35 / 31 | 44 |
| Retrospective | 36 / 35 | 38 / 32 | 39 / 32 | 41 / 37 | 38 / 36 | 43 |

Each pair in the table gives total matches at 50% and 75% coverage on the same eligible denominator.

Both D1 arms selected multiplier 1.0. D1-M1 won the balanced fitting/calibration ranking after all six configurations missed the SP guard. It matched 15/16 structures on calibration and five of five SP references at 50% coverage. Calibration SP largest-cluster coverage was 80.7% versus 88.4% for C1, so the strict gain did not qualify the method under the guard.

| Cohort and part, D1-M1 | Strict | At 75% coverage | Conditional | Largest coverage | Mean qualified purity | Fragments | Merges | Pure duplicates | Unsupported | Unassigned part points |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Fitting TP | 57/60 | 57/60 | 57/58 | 99.2% | 94.7% | 0 | 0 | 0 | 63 | 703 |
| Fitting SAP | 44/47 | 42/47 | 43/43 | 93.5% | 97.1% | 0 | 0 | 0 | 38 | 770 |
| Fitting SP | 32/38 | 30/38 | 33/38 | 91.2% | 92.9% | 5 | 5 | 3 | 102 | 1149 |
| Calibration TP | 5/6 | 5/6 | 6/6 | 85.0% | 86.3% | 0 | 0 | 1 | 6 | 115 |
| Calibration SAP | 5/5 | 5/5 | 5/5 | 92.7% | 97.5% | 0 | 0 | 0 | 5 | 77 |
| Calibration SP | 5/5 | 4/5 | 5/5 | 80.7% | 73.5% | 1 | 1 | 1 | 7 | 137 |
| Historical validation TP | 15/17 | 14/17 | 14/15 | 93.7% | 88.9% | 0 | 1 | 0 | 21 | 338 |
| Historical validation SAP | 13/17 | 11/17 | 14/15 | 83.0% | 78.7% | 0 | 0 | 0 | 10 | 258 |
| Historical validation SP | 7/10 | 6/10 | 7/10 | 79.5% | 81.0% | 3 | 3 | 0 | 32 | 377 |
| Retrospective TP | 19/21 | 19/21 | 19/21 | 97.1% | 90.1% | 0 | 0 | 0 | 20 | 253 |
| Retrospective SAP | 12/13 | 11/13 | 13/13 | 92.8% | 91.1% | 0 | 0 | 0 | 11 | 272 |
| Retrospective SP | 7/9 | 6/9 | 7/9 | 85.2% | 79.2% | 2 | 3 | 0 | 31 | 460 |

All cohort-by-part center scores are in the sealed evaluation. Historical validation center discovery is summarized below.

| Historical validation arm and part | Candidate | Accepted | Matched / reference | Missing | Duplicate | Undetermined | Median center error |
|---|---:|---:|---:|---:|---:|---:|---:|
| D1-XYZ TP | 107 | 58 | 15/17 | 2 | 0 | 43 | 4.49 mm |
| D1-XYZ SAP | 70 | 27 | 15/17 | 2 | 0 | 12 | 6.21 mm |
| D1-XYZ SP | 202 | 76 | 4/10 | 6 | 0 | 72 | 4.75 mm |
| D1-M1 TP | 77 | 38 | 14/17 | 3 | 0 | 24 | 5.08 mm |
| D1-M1 SAP | 64 | 30 | 16/17 | 1 | 0 | 14 | 6.49 mm |
| D1-M1 SP | 121 | 45 | 8/10 | 2 | 1 | 36 | 6.34 mm |

### 2.4 Reading it

- **Geometry without the learned embedding.** D1-XYZ matched 29/44 on historical validation and only 1/10 SP. Retrospective D1-XYZ reached 41/43. This reversal makes the observed success cohort-dependent, and the calibration-frozen primary arm remains D1-M1.
- **SP coverage and fragmentation.** On historical validation, holding M1 embeddings fixed and changing the decoder raises SP from 6/10 to 7/10 strict and from 3/10 to 6/10 at 75% coverage. Largest-cluster reference coverage rises from 61.4% to 79.5%, fragmented references fall from seven to three, pure duplicates from five to zero, and merged groups from four to three. On retrospective SP the 75% metric rises from 3/9 to 6/9 and fragmentation falls from five to two, with merges rising from two to three. C1 still has 88.6% retrospective SP largest-cluster coverage, against 85.2% for D1-M1.
- **Disconnected SAP.** D1-M1 joins the two leading qualified components for 22/25 fitting, 1/3 calibration, 5/7 validation and 6/8 retrospective identities. M1 complete-link achieved 16/25, 1/3, 4/7 and 5/8 respectively. D1-M1 ties C1 and XYZ complete-link on both held cohorts. Validation SAP strict recovery falls from 14/17 under M1 to 13/17 under D1-M1, despite recovery at 75% coverage increasing from 9/17 to 11/17.
- **Left and right remain structurally separate where assignments exist.** The bilateral diagnostic compares closest endpoints from qualified opposite-side instances of the same level. Validation D1-M1 separates 4/7 TP and 5/8 SAP pairs. The remaining pairs have at least one unassigned endpoint. No qualifying bilateral endpoint pair is assigned to a single predicted cluster. This test does not convert the decoder into a laterality classifier.
- **Discovery versus assignment.** On historical validation D1-M1 SP, 35 of 609 held queries fail frozen semantics or confidence, and 160 belong to references without a physically matched center. Of the remaining 414, 349 map to the matched cluster, eight remain unresolved and 57 go to another cluster. The D0 M1 cluster median proxies on the same validation cohort assign only 262/414 correctly. For SAP, all 165 queries with a matched center and valid semantics are assigned correctly, with 30 semantically rejected and three from references with no matched center. These are diagnostic counts. A cluster can meet structural purity and coverage while its physical marker lies outside the admissible center radius.
- **Supervision and D2.** Eleven of 38 fitting SP centers satisfy the stability gate, so the frozen experiment has no learned-vote versus zero-offset result. The reference labels still occupy only part of the measured surfaces, particularly near inter-instance boundaries.
- **Readiness.** Calibration guard failure and held SP recall below 90% leave the representation unsuitable for sacrum-anchored vertebral counting. The largest remaining historical-validation SP error in the diagnostic is absence of a physically matched center. Assignment also fails around competing structures when centers match.

### 2.5 Files

`d1_development.json`, `d2_decision.json`, `selection.json`, `freeze.json`, `predictions` and `evaluation.json`.

## 3. Actor and evaluator export — are the measured results inspectable?

`stage1_landmark_v91_review` renders the frozen predictions and offline measurements in separate standalone HTML files.

**Criterion.** Verify every original measured coordinate and numerical index in NPZ, CSV and PLY. Verify real Chromium WebGL interaction and isolate actor HTML from reference information.

### 3.1 Method

Center modes distinguish accepted and rejected candidates. Instance colors identify anonymous TP, SAP and SP clusters. The evaluator separately shows the preexisting measured reference identities, misses, duplicates and multi-reference predicted clusters. Measured comparison figures emphasize SAP and SP. The inherited WebGL rendering grid displays measured coordinates with 0.1 mm quantization. The numerical exports preserve exact source XYZ and indices.

### 3.2 Setup

Run `bash hpg/jobs/stage1_landmark_v91_review.sbatch RUNTIME RELEASE V9_RUN OUT BROWSER_RUNTIME`. The selected D1 arm determines the anonymous numeric export. All 14 sessions remain available in both viewers.

### 3.3 Results

**Verdict.** All 124 regression tests passed. The final Slurm job 54474077 verified both HTML files with native Chromium WebGL 1.0 and ANGLE SwiftShader. It exercised all 14 scenes, anonymous cluster selection, accepted and rejected center markers, evaluator overlays, rotation, pan and zoom. WebGL reported zero errors. Exact original XYZ and indices were checked against all 159,902 measured vertices in NPZ, CSV and PLY. The actor HTML physically omits the evaluator arrays.

The two-core development job took 29 seconds after 2 minutes 52 seconds in queue. The two-core final job took 1 minute 37 seconds after 2 minutes 51 seconds of eligible queue time. First submission to final completion took 7 minutes 51 seconds. No GPU was used. The complete Slurm accounting, native browser receipt, reproduction commands and per-file digests accompany the review ZIP. Large artifacts stay at `/blue/lampotan/share/vinhnguyen1/cssalt-sonogym/artifacts/stage1-model-b-v9-1-20261206/run`.

### 3.4 Reading it

- Named vertebral references in the evaluator belong to the V8.2 qualified masks.
- The selected actor exports measured anatomical part instances and unresolved measurements.

### 3.5 Files

`anatomical_instance_centers_actor.html`, `anatomical_instance_centers.html`, `maps`, `viewer_test.json`, `review_manifest.json`, measured comparison figures and ZIP checksums.

Clinical validation remains `NOT_ESTABLISHED`. Phase 1 stays open. Phase 2 stays outside this experiment.
