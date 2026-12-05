# Model B V7 anatomical identification of measured spinal surfaces

V7 directly labels observed anatomical regions with part, side and absolute level using the sacrum and repeated posterior structures. It uses the frozen measured ultrasound clouds and V5.1 weights. Clinical validation remains NOT_ESTABLISHED.

## Result

**The principal R2-61 map identifies some measured lumbar surfaces directly and fails the new calibration gate.** On s1365 4/1,244 (0.3%) lumbar joint-reference points were correct. In the three retrospective sessions the frozen C3 decoder identified 686/2,667 (25.7%) lumbar joint-reference points and 157/285 downstream right-sided points. Both target SAP groups scored zero. These retrospective anatomies have informed prior design.

| Check | Observed result | Decision |
|---|---|---|
| Measured sacral class and edge | s1365 Sacrum 1,652/1,698 (97.3%), edge error 56.5 mm | Sacrum semantics are insufficient to validate the transition |
| Direct calibration | 0/5 levels meet the six-point joint support requirement | Gate failed |
| Observed regions | Heterogeneous ownership purity and systematic counting errors | Prioritize anchor and alignment diagnostics |
| Review | Ten measured maps with original vertex indices, two independent HTML modes and five publication panels | Research package |

## 1. Anatomical evidence — are region observations and the sacral edge adequate?

`workflows.multi_anatomy.stage1_landmark_v7_study calibrate` verifies frozen data and computes calibration-side evidence.

**Criterion.** Preserve measured vertex identity and the prior anatomy partition. Require at least four fitting scans with enough observed sacral and lumbar support for the soft longitudinal reference. Quantify mixed-region fractions on fitting and calibration only.

### 1.0 Quantities

| Quantity | Notation entry |
|---|---|
| C0–C3 | [V7 direct anatomical identification arms](../notation.md#model-b-v7-direct-anatomical-identification-arms) |
| Joint identity and coverage | [Measured anatomical identity accuracy](../notation.md#measured-anatomical-identity-accuracy) |
| Dominant-owner purity | [Observed proposal ownership purity](../notation.md#observed-proposal-ownership-purity) |

### 1.1 Method

- Verify the V6 ownership receipt, nested Model A dependency digest, R2-61 and E1-61 checkpoint hashes, fitting and calibration roles, and the V4 shared orientation receipt. The public setup uses robot −X cranial, +Y right and +Z posterior. Patient-specific transforms remain outside actor inference. The reference v1.0 SHA-256 is `fb402b21569c04a0b0ec868a81104d9a87378f9cde9d9b509aebda16a736ea71`. The five fitting clouds without archived V5.1 scores are rescored with each unchanged frozen checkpoint on CPU.
- Use connected components within 4 mm on the confident top semantic class (≥0.60) with ≥6 vertices. Preserve whole proposals, robust marginal bounds between the 10th and 90th percentiles, median coordinates, pooled scores and exact measured membership. Link measured points to original frame and lane membership by the archived 1.5 mm fusion rule. The E1 Other class represents limited lamina supervision.
- Select a broad high-scoring Sacrum component using the longitudinal extent times square root of vertex count. Require Sacrum score ≥0.75, at least 40 vertices, 12 mm longitudinal and lateral extents and 12 vertices in the cranial edge band. The axial origin is its 95th longitudinal percentile. The edge band starts 6 mm caudal to that percentile. Evaluate this endpoint against the same statistic on verified sacral returns, so even zero error would describe an observed surface edge.
- Fit the near-edge lateral median and high-confidence SP bands using a robust straight line. Use the lower and upper lateral bounds of each region relative to the line with a 4 mm minimum clearance plus residual and extrapolation terms. Retain unknown side when a region straddles that clearance or the sacral component fails. SP carries a midline prediction only where its measured region is consistent with the estimated line.
- Audit semantic regions with ≥6 verified lumbar vertices. Assign descriptive dominant-owner bins below 60%, 60–80%, 80–90%, 90–95% and 95–100%. This is a region characterization using measured ownership and plays no role in the actor.
- Treat S1 as unresolved in the references and audit assignments on it independently. The simulator uses labels L1–L5 for the authorized cohort. The study does not establish transitional variants or full lumbosacral coverage.

### 1.2 Setup

```bash
root=/blue/lampotan/share/vinhnguyen1/cssalt-sonogym
rt="$root-runtime"
src="$root/artifacts/stage1-3d-landmark-detection-20261204"
v51="$root/artifacts/stage1-model-b-v5-1-20261204"
v6="$root/artifacts/stage1-model-b-v6-20261204"
v62="$root/artifacts/stage1-model-b-v6-2-20261205"
campaign="$root/artifacts/stage1-model-b-v7-20261205"
out="$(mktemp -d "$root/artifacts/stage1-model-b-v7-replay.XXXXXX")"
cd "$campaign/checkout"
cal=$(sbatch --parsable --job-name=sg-v7-cal --qos=anest-dept-b --cpus-per-task=4 --mem=12G --time=00:12:00 \
  --output="$out/calibration-%j.log" hpg/jobs/multi_anatomy_stage1_cpu.sbatch "$rt" \
  -m workflows.multi_anatomy.stage1_landmark_v7_study "$src" "$v51" "$v6" "$v62" "$out" calibrate)
```

Six fitting anatomies (s0010, s0878, s0461, s1361, s0058, s1391) and the single calibration anatomy s1365. All sessions and reference denominators are retained.

### 1.3 Results

The six fitting anatomies provide all five longitudinal median references for both representations. The fitted R2 distances from the predicted sacral edge for L5 to L1 are 4.2, 33.9, 68.2, 102.6, 127.1 mm. The corresponding E1 values are 10.8, 41.1, 75.4, 105.2, 133.6 mm. The wide between-model difference near L5 reflects the anchor estimate and the different predicted support.

| Partition and part · R2-61 | Evaluable | Mixed | Below 60% | 60–80% | 80–90% | 90–95% | 95–100% |
|---|---:|---:|---:|---:|---:|---:|---:|
| Fitting TP | 114 | 4 | 0 | 0 | 1 | 1 | 112 |
| Fitting SAP | 44 | 27 | 16 | 8 | 2 | 0 | 18 |
| Fitting SP | 105 | 11 | 6 | 5 | 0 | 0 | 94 |
| Calibration TP | 25 | 3 | 0 | 0 | 1 | 0 | 24 |
| Calibration SAP | 10 | 5 | 4 | 1 | 0 | 0 | 5 |
| Calibration SP | 13 | 3 | 1 | 1 | 0 | 0 | 11 |

The mixed indicator gives equal weight to a single competing vertex and a nearly split proposal. The histogram shows both cases. Whole proposals with minor contamination are retained. C4 was deferred because a large measured anchor displacement and the alignment intervention provide more direct evidence for the numbering failures. There was no validated benefit warranting broad splitting in this campaign.

| Session | R2 sacral class recall | R2 cranial edge absolute error (mm) | E1 cranial edge absolute error (mm) | R2 transition accepted |
|---|---:|---:|---:|---|
| s0010 | 2,816/2,832 (99.4%) | 8.40 | 4.56 | True |
| s1365 | 1,652/1,698 (97.3%) | 56.54 | 17.40 | True |
| s1336 | 2,636/2,763 (95.4%) | 33.37 | 24.79 | True |
| s1082 | 796/875 (91.0%) | 2.63 | 6.35 | True |
| s1082_recovery | 1,889/1,948 (97.0%) | 17.45 | 3.27 | True |

**Verdict: measured semantic evidence is present. The cranial edge is unreliable under the tested transition criterion.** The s1365 error is comparable to roughly two observed inter-level spacings.

### 1.4 Reading it

- Sacrum classification and cranial edge placement depend on different evidence. A small false-positive connected tail can move the upper percentile far along the axis.
- Point classification and region formation leave some measurements unresolved, and one observed structure can produce multiple proposals.
- The target population is measured posterior bone surface. Unlabelled and S1 observations contribute to coverage and safety diagnostics.

### 1.5 Files

`calibration.json`, `calibration.sha256`, V6 and V5.1 provenance, and the frozen protocol.

## 2. Direct absolute identification — can ordered structures tolerate missing evidence?

`stage1_landmark_v7_study infer` uses frozen actor information. `score` joins reference labels, preserving absolute level rather than permuting predictions.

**Criterion.** Rank by total joint point accuracy, then assigned joint accuracy and number of levels with correct joint support on s1365. The V7 engineering gate requires at least 50% total joint accuracy, 80% among assigned observations and at least four correctly numbered levels with six joint-correct points apiece. The V6.2 3/5 anonymous IoU gate remains a separate historical result.

### 2.1 Method

- Represent TP and SAP independently on each side, plus SP. Consolidate nearby same-sequence fragments under a 6 mm maximal representative longitudinal gap, 12 mm lateral gap and 7 mm nearest measured-surface gap. Opposite sides remain separate. Wide patches with >26 mm robust longitudinal extent do not drive matching.
- Derive soft sacrum-relative observed-surface medians on the six fitting anatomies for each of the five possible lumbar labels. These are location priors behind monotone matching. A slot is emitted only when measured evidence is accepted. Dynamic programming allows skipping an observed proposal or a possible level and maximizes confidence-weighted longitudinal compatibility. The base distance tolerance is 15 mm. Alternative assignments must trail accepted ones by 0.12 in the evidence score.
- C0 matches each sequence independently and requires its own supported L5 association. C1 seeds refinement with the stronger TP side. C2 can seed from any sequence, refines with distinct agreeing sequences and permits another sequence to take precedence. Refine by at most 7 mm and preserve the longitudinal order. Complementary sequences can fill a slot missed by the primary. In C1–C3, accept the starting slot with a valid measured sacral component and either two supporting sequences at evidence ≥0.38 or a single observation ≥0.62. C3 subtracts fitting-only V6.2 part offsets and combines part spread with the base tolerance in quadrature, with the spread capped at 7 mm. Confidence is an evidence score with no probability calibration.
- Coherent regions with unknown side or E1 Other can inherit the unique supported nearby level at ≤8 mm when the alternative is at least 5 mm worse and the region span is ≤18 mm. Fused points outside proposals retain UNKNOWN. Whole proposals may contain boundary contamination. C4 was conditional on an identifiable benefit from additional geometry corrections.
- Evaluate R2 as principal and E1 separately with no probability fusion. Fit the sacrum-relative priors per representation. Keep the broader joint denominator and report the lumbar-only joint count because Sacrum contributes many vertices. Group verified reference vertices by level, part and side, then form 4 mm observed components. Score one-to-one correctly named matched regions with ≥6 shared points and ≥25% reference coverage, plus a separate dominant-region identity score. Both retain boundary contamination in point metrics. The 285 historical right targets are now scored by exact identity. Historical anonymous ownership and secondary anonymous IoU are separate.
- Make five evaluator-only interventions. Reference regions supply same-source verified semantic components with actor anchor. Reference edge uses verified sacral returns and the fitting edge-relative prior corresponding to that measurement. Fragment consolidation merges verified same-owner evidence within each sequence. Reference alignment gives high-purity regions their measured dominant level only when the actor opens the transition gate. Reference side supplies the verified side of a region when same-part support is sufficient.
- Re-extract regions and rerun the frozen encoder for missing bands, density reduction, lane dropout, an observed lateral half and removal of cranial sacral returns. Independent proposal perturbations remove one strongly supported TP, SAP or SP region, fragment one region or transfer a small measured patch between proposals. Record changed and lost numbering among retained previously numbered vertices. These are controlled variants of the same three retrospective scans.

### 2.2 Setup

```bash
inf=$(sbatch --parsable --dependency="afterok:$cal" --job-name=sg-v7-infer --qos=anest-dept-b \
  --cpus-per-task=4 --mem=12G --time=00:15:00 --output="$out/inference-%j.log" \
  hpg/jobs/multi_anatomy_stage1_cpu.sbatch "$rt" -m workflows.multi_anatomy.stage1_landmark_v7_study \
  "$src" "$v51" "$v6" "$v62" "$out" infer)
sc=$(sbatch --parsable --dependency="afterok:$inf" --job-name=sg-v7-score --qos=anest-dept-b \
  --cpus-per-task=4 --mem=12G --time=00:12:00 --output="$out/score-%j.log" \
  hpg/jobs/multi_anatomy_stage1_cpu.sbatch "$rt" -m workflows.multi_anatomy.stage1_landmark_v7_study \
  "$src" "$v51" "$v6" "$v62" "$out" score)
```

The selected configuration and its algorithm digest are sealed before retrospective prediction. Score s1336, s1082 original and s1082 recovery. Both s1082 sessions belong to the same anatomy. These sessions are diagnostic development observations.

### 2.3 Results

| Model and arm | Calibration joint | Calibration lumbar joint | Correct calibration levels | Retrospective joint | Retrospective lumbar joint |
|---|---:|---:|---:|---:|---:|
| R2-61 C0 | 1,652/2,942 (56.2%) | 0/1,244 (0.0%) | 0/5 | 5,960/8,253 (72.2%) | 639/2,667 (24.0%) |
| R2-61 C1 | 1,652/2,942 (56.2%) | 0/1,244 (0.0%) | 0/5 | 6,015/8,253 (72.9%) | 694/2,667 (26.0%) |
| R2-61 C2 | 1,652/2,942 (56.2%) | 0/1,244 (0.0%) | 0/5 | 6,015/8,253 (72.9%) | 694/2,667 (26.0%) |
| R2-61 C3 | 1,656/2,942 (56.3%) | 4/1,244 (0.3%) | 0/5 | 6,007/8,253 (72.8%) | 686/2,667 (25.7%) |
| E1-61 C0 | 1,661/2,942 (56.5%) | 0/1,244 (0.0%) | 0/5 | 5,442/8,253 (65.9%) | 236/2,667 (8.8%) |
| E1-61 C1 | 1,676/2,942 (57.0%) | 15/1,244 (1.2%) | 1/5 | 5,568/8,253 (67.5%) | 362/2,667 (13.6%) |
| E1-61 C2 | 1,676/2,942 (57.0%) | 15/1,244 (1.2%) | 1/5 | 5,568/8,253 (67.5%) | 362/2,667 (13.6%) |
| E1-61 C3 | 1,923/2,942 (65.4%) | 262/1,244 (21.1%) | 4/5 | 5,550/8,253 (67.2%) | 344/2,667 (12.9%) |

The calibration rank is C3, C0, C1, C2. R2 C3 yields 1,656/1,885 (87.9%) among assigned evaluable vertices. Its zero levels with six correct joint points fail the combined gate. E1 C3 reaches four on this same anatomy as a separate comparison. Its retrospective lumbar joint result is 344/2,667 (12.9%).

| R2 C3 session | Semantic | Absolute level | Laterality | Joint (total) | Joint (assigned) | Dominant region identity | Unresolved of all measured |
|---|---:|---:|---:|---:|---:|---:|---:|
| s0010 | 4,172/4,275 (97.6%) | 1,342/4,224 (31.8%) | 1,102/1,364 (80.8%) | 3,448/4,196 (82.2%) | 3,448/3,574 (96.5%) | 15/30 (50.0%) | 3,589/12,141 (29.6%) |
| s0058 | 2,988/3,005 (99.4%) | 623/2,395 (26.0%) | 773/861 (89.8%) | 2,324/3,005 (77.3%) | 2,324/2,350 (98.9%) | 9/22 (40.9%) | 3,619/7,665 (47.2%) |
| s0461 | 3,978/4,063 (97.9%) | 1,147/4,207 (27.3%) | 314/959 (32.7%) | 3,224/4,006 (80.5%) | 3,224/3,241 (99.5%) | 8/28 (28.6%) | 4,658/12,198 (38.2%) |
| s0878 | 5,178/5,314 (97.4%) | 1,502/4,450 (33.8%) | 1,076/1,189 (90.5%) | 4,463/5,232 (85.3%) | 4,463/4,463 (100.0%) | 9/20 (45.0%) | 4,561/14,002 (32.6%) |
| s1082 | 1,138/1,241 (91.7%) | 205/934 (21.9%) | 2/366 (0.5%) | 798/1,241 (64.3%) | 798/808 (98.8%) | 1/10 (10.0%) | 2,672/5,395 (49.5%) |
| s1082_recovery | 2,882/3,041 (94.8%) | 619/4,278 (14.5%) | 171/1,032 (16.6%) | 2,009/2,980 (67.4%) | 2,009/2,021 (99.4%) | 6/21 (28.6%) | 7,118/14,540 (49.0%) |
| s1336 | 3,857/4,103 (94.0%) | 1,162/4,030 (28.8%) | 1,221/1,269 (96.2%) | 3,200/4,032 (79.4%) | 3,200/3,211 (99.7%) | 19/32 (59.4%) | 3,476/11,001 (31.6%) |
| s1361 | 4,779/4,871 (98.1%) | 1,881/4,439 (42.4%) | 375/1,580 (23.7%) | 3,532/4,815 (73.4%) | 3,532/3,534 (99.9%) | 8/18 (44.4%) | 4,849/11,420 (42.5%) |
| s1365 | 2,782/2,975 (93.5%) | 182/4,643 (3.9%) | 768/1,244 (61.7%) | 1,656/2,942 (56.3%) | 1,656/1,885 (87.9%) | 6/25 (24.0%) | 4,918/9,710 (50.6%) |
| s1391 | 2,757/2,843 (97.0%) | 277/3,201 (8.7%) | 398/865 (46.0%) | 1,963/2,782 (70.6%) | 1,963/1,963 (100.0%) | 2/12 (16.7%) | 4,085/9,053 (45.1%) |

Retrospective level accuracy is 1,986/9,242 (21.5%) over verified lumbar points and 1,986/2,587 (76.8%) among assigned verified lumbar points. Laterality is 1,394/2,667 (52.3%) overall and 1,394/1,403 (99.4%) among those assigned. Total unresolved coverage is 13,266/30,936 (42.9%). The two s1082 sessions share one anatomy. Pooling their joint counts and weighting s1082 equally with s1336 gives 72.9% total joint anatomy-macro accuracy.

| Retrospective R2 C3 absolute level | Verified lumbar points correct / total | Joint points correct / ref |
|---|---:|---:|
| L1 | 142/376 (37.8%) | 81/91 (89.0%) |
| L2 | 290/1,420 (20.4%) | 89/422 (21.1%) |
| L3 | 336/1,939 (17.3%) | 162/705 (23.0%) |
| L4 | 849/2,840 (29.9%) | 266/820 (32.4%) |
| L5 | 369/2,667 (13.8%) | 88/629 (14.0%) |

| Absolute right target · R2 C3 | Correct / reference | Target reference retained |
|---|---:|---|
| L4_TP_R | 100/115 (87.0%) | s1336, s1082_recovery |
| L4_SAP_R | 0/64 (0.0%) | s1336, s1082_recovery |
| L5_TP_R | 57/58 (98.3%) | s1336 |
| L5_SAP_R | 0/48 (0.0%) | s1336, s1082_recovery |

The exact right identity result is 157/285. V6.2 H3 reported 188/285 under anonymous strict-instance ownership. The reference points coincide. The scoring objectives differ.

| Selected R2 sequence, across the three sessions | Proposed groups | Accepted level-session slots | Evaluable reference slots | Slots with ≥6 correct joint points |
|---|---:|---:|---:|---:|
| TP_R | 18 | 9 | 8 | 6 |
| TP_L | 15 | 7 | 13 | 4 |
| SAP_R | 7 | 4 | 5 | 1 |
| SAP_L | 7 | 3 | 8 | 2 |
| SP | 79 | 12 | 9 | 2 |

| R2 C3 region scoring · retrospective | Count |
|---|---:|
| Correct dominant identity | 26/63 (41.3%) |
| Wrong / unresolved predominant identity among evaluable proposals | 1 / 36 |
| Missing reference components / duplicate correct-identity candidate proposals | 48 / 0 |
| One-to-one matched reference components | 26/74 |
| Numbered S1 / unlabelled vertices | 28 / 1615 |

The complete per-identity data include both sides, all five lumbar levels, SP and Sacrum. Laterality references require supported sides for TP/SAP, while verified SP evaluates as midline. Points lacking either side or joint reference remain visible in the map. The Other comparison is limited to reviewed lamina labels. The references validate neither full Other coverage nor a general vertebral subtype.

| Offline intervention · R2 C3 | Δ calibration joint | Δ calibration correct levels (points) | Δ retrospective joint | Δ retrospective correct levels (points) |
|---|---:|---:|---:|---:|
| reference fragment consolidation | -4 | -12 | +65 | +840 |
| reference laterality | +115 | +193 | +468 | +622 |
| reference sacral edge | +72 | +392 | +37 | +81 |
| reference semantic regions | +198 | -18 | +1035 | -500 |
| reference sequence alignment | +239 | +1499 | +277 | +2814 |

| R2 C3 perturbation | Sessions | Previously numbered retained | Changed / lost numbers | Correct joint / retained reference |
|---|---:|---:|---:|---:|
| fragment one region | 3 | 4,281 | 0 / 0 | 6,007/8,253 (72.8%) |
| incomplete cranial sacrum | 3 | 4,281 | 611 / 3,162 | 5,353/8,070 (66.3%) |
| lane dropout | 3 | 3,636 | 8 / 1,550 | 5,163/7,183 (71.9%) |
| minor region contamination | 3 | 4,281 | 0 / 123 | 5,971/8,253 (72.3%) |
| missing band | 3 | 3,955 | 2,804 / 1,151 | 4,599/7,221 (63.7%) |
| reduced density | 3 | 1,586 | 0 / 443 | 1,736/2,706 (64.2%) |
| remove SAP region | 3 | 4,281 | 0 / 0 | 6,007/8,253 (72.8%) |
| remove SP region | 3 | 4,281 | 0 / 173 | 5,873/8,253 (71.2%) |
| remove TP region | 3 | 4,281 | 0 / 367 | 5,901/8,253 (71.5%) |
| unilateral | 3 | 2,255 | 2 / 886 | 2,810/4,413 (63.7%) |

**Verdict: individual TP regions can be named directly. The principal configurations fail operational calibration and do not establish robust counting under missing coverage.**

### 2.4 Reading it

- The test supports direct identification of selected measured structures without solving complete instance segmentation. Two right TP regions in s1336 recover their absolute identity, while the secondary anonymous match is only 2/15 across the retrospective sessions at IoU ≥0.50. This establishes feasibility for some regions. It leaves reliable numbering over the observed spine unresolved.
- In R2, C2 selects SP on s1365 and both s1082 sessions, while C1 uses TP. C1 and C2 have identical joint totals on calibration and retrospective cases. C3 improves the calibration joint count by four and reduces the retrospective count by eight versus C2. The observed offset estimates are insufficient to resolve the broad sacral-edge error.
- Region purity shows two distinct cases. Most TP proposals retain near-pure ownership. Of 10 evaluable calibration SAP proposals, five mixed proposals fall below 80% purity, and the other five are near-pure. The five mixed SAP proposals are substantial in this session. The oracle fragment and reference region interventions have different outcomes. They do not establish that broadly splitting SAP boundaries would correct the start or the numbering.
- Of 47 evaluable retrospective lumbar proposals, 15 have the correct dominant joint identity. Adding Sacrum gives 26/63. A predicted identity can be retrieved by manifest key even when offline reference support is absent or contradictory. All four right target names occur among the actor maps across the retrospective sessions. Only L4_TP_R and L5_TP_R overlap correct right-target references. The s1082 original scan supplies zero evaluable right-target points.
- Removing one proposal per class does not shift accepted numbers in these tests. Removing one SP or TP proposal causes abstention on 173 or 367 previously numbered vertices. Removing measured bands or cranial Sacrum can shift many retained vertices while the tested transition rule still accepts. Local gap handling is useful and transition reliability is insufficient.
- The independent E1 comparison propagates a supported level to 14/22 Other proposals, covering 998/1,559 Other-class measured vertices across the three retrospective sessions. These are partial identities with an unresolved subtype. The limited lamina reference does not establish general Other recognition or the correctness of all propagated numbers.
- The oracle alignment intervention improves correct level assignments by 1,499 points on s1365 and 2,814 on retrospective sessions, so a more accurate anchor cannot be the entire remedy. Correcting the measured sacral edge yields 392 and 81 additional correct levels respectively. Reference semantic regions improve joint recognition while decreasing level-only totals under the same actor anchor and alignment. Their sparse support changes the proposed sequences, so these are marginal interventions on the existing decoder.
- Next, verify a lumbosacral transition criterion on observed measurements and test it with a fixed proposal set, followed by an ordered alignment test that preserves competing numbering hypotheses. Seek independent anatomy and better calibrated right SAP coverage before claiming completion. The present evidence gives no reason to make complete vertebral instance segmentation a prerequisite for limited region identification. Clinical validation remains NOT_ESTABLISHED.


### 2.5 Files

`predictions.json` and hashes, `actor/*` and `evaluation.json`. The evaluation file includes identity, region coverage, reference availability, per-vertebra classification, secondary anonymous IoU, perturbations and evaluator-only interventions.

## 3. Anatomical map — can the owner inspect and retrieve the measured surfaces?

`stage1_landmark_v7_review` extends the original V5.1 semantic review with instance-independent surface identities.

**Criterion.** Export every measured vertex of every authorized session with original coordinates, original index and source cloud digest. Test the browser and verify the complete archive.

### 3.1 Method

- Reuse `semantic_recovery.html` data and the existing WebGL cameras and point selection. Show raw measured geometry, frozen semantic colors, level, side, joint identity, evidence and unknowns. Toggle labels and leader lines, rotate, pan with Shift-drag, zoom, filter by contributing frame or lane and inspect region and sequence decisions. Independent evaluator layers supply measured identities and errors. The actor-only document physically omits those arrays and offline CT layers.
- Export CSV, NPZ and binary PLY with measured robot-base millimetres. The JSON `identity_index` maps each exact identity string to all matching regions, whose records preserve original vertex indices and evidence. The viewer quantizes a copy of XYZ to 0.1 mm. Research-use predictions carry the calibration decision in each manifest.
- Build white-background figures for s0010, s1365, s1336, s1082 original and s1082 recovery. Each includes posterior, lateral and oblique views of geometry, frozen semantics, sequence evidence, level, annotated surfaces and measured-reference errors.

### 3.2 Setup

```bash
sbatch --dependency="afterok:$sc" --output="$out/review-%j.log" hpg/jobs/stage1_landmark_v7_review.sbatch \
  "$rt" "$src" "$v51" "$v6" "$v62" "$out" "$campaign/browser_runtime"
```

The last argument supplies the review-only Chromium Headless Shell 131.0.6778.85 ZIP and Node.js v22.14.0. The ZIP SHA-256 is `a39e418d96afbc982cfd36432c775b9cbc2ae9a34703db6b0310326cb366057c`. The review job can omit it for exports on hosts without a browser. The implementation, protocol, frozen outcomes and report are versioned in Git. Large data, renders and logs stay in `artifacts/stage1-model-b-v7-20261205/`.

### 3.3 Results

**Verdict: the review artifacts passed the engineering checks.** The calibration, actor inference, scoring and two review jobs completed on `anest-dept` with four CPUs and zero GPUs. Job IDs are 54303665, 54303749, 54303752, 54304102 and 54304394. The final native Chromium run uses WebGL 1.0 through ANGLE/SwiftShader and reports zero GL errors. It opens all ten scenes, clicks measured-region labels, verifies frame/lane rendering changes, rotates and zooms with browser mouse events, inspects the s1336 L4 right TP readout and checks evaluator and blinded visibility. The browser evidence includes the actual screenshot and document digests.

Nine Python tests passed, including retained V6.2 checks. CSV, NPZ and PLY preserve 107,125 measured coordinates and indices across ten sessions. The final ZIP includes the two viewers, five figures, ten indexed maps and reproduced receipts. Integrity, payload hashes and the separate ZIP SHA-256 were verified.


### 3.4 Reading it

- Region colors and overlaid labels expose the actor decision. The evaluator modes expose reference agreement directly.
- An exact identity lookup returns a proposed measured region for analysis. The gate and evidence fields qualify what can be inferred from that lookup.

### 3.5 Files

`anatomical_spine_map.html`, `anatomical_spine_map_actor.html`, `maps/<session>/`, `*_anatomical_panels.png`, `regression.txt`, `viewer_test.json`, `MODEL_B_V7_REVIEW.zip` and `MODEL_B_V7_REVIEW.zip.sha256`.
