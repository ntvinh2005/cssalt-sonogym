# Phase 1 Model B V29 — Joint anatomical reconstruction and reasoning

V29 makes fixed lumbar part–level–side identity the primary endpoint and compares geometric side, local partition revision, and partial anatomical template assignment using frozen ultrasound-derived observations. The campaign uses 44 development-exposed anatomies and leaves measured coordinates, original qualification and all network weights frozen.

## Result

**Geometric side alone improves the primary representation from 19,276 to 22,375 / 28,138 fixed lumbar joint bins. The template loses substantial previously correct support. No arm meets complete-pipeline promotion.**

| Experiment | Criterion | Measured | Verdict |
|---|---|---|---|
| Fixed baseline replay | Exact published counts and original physical denominator | Seven sealed baselines, all 44 scenes | Pass |
| Geometric side | Improve actual joint and lower tail with frozen part and level | +3,099 bins relative to V27 and +2,696 relative to E0 | Research component improves |
| Local partition and semantics | Useful change in actual joint with instance quality measured | A2 ties A1, strict instance recovery declines | No incremental benefit |
| Joint template | Improve emitted joint and preserve strong cases | A3 −5,629, A4 −6,566 versus V27. The guard accepts zero replacements | Fail |
| Promotion | At least 99% preservation in both scopes and other fixed criteria | A1 retains 98.745% fixed lumbar versus V27 and 88.829% versus E0 on shared support | Fail |

Retain Model A V3 A2, archived E0 and official R2/G0 under their respective protocols. Clinical validation remains `NOT_ESTABLISHED`. Phase 1 remains open and Phase 2 is outside scope.

## 1. Fixed-domain replay — what is the current joint identity ceiling?

`stage1_landmark_v29_evaluate.py` replays sealed actor maps and verifies their original measured correspondence masks. The unit of the primary score is an eligible fixed lumbar physical bin.

**Criterion.** Recover all requested baselines, including the published E0, R2, V27 and V28 J-Long joint counts and their cohort denominators.

### 1.0 Quantities

| Quantity | Definition |
|---|---|
| Fixed joint | Within 2 mm, same part, same side and same level. The fixed lumbar domain includes all 28,138 bins |
| Fixed full | Original fixed identity with separate unnumbered Sacrum convention on 82,788 bins |
| Native level | Correct level on qualified measured lumbar vertices. E0 uses its own reconstruction domain |
| Matched conditional accuracy | Fixed component count divided by matched lumbar bins |
| Joint unit oracle | Allow a single best part–level–side identity per eligible measured cluster or superpoint |
| Joint pool oracle | Best fixed lumbar joint score among the complete maps in the relevant actor pool |
| Lower tail | Mean of the lowest 11 anatomy joint scores |
| Strict threshold | Integer comparison `100 * correct > threshold * denominator` |

### 1.1 Method

- Recompute nearest vertices on the sealed clouds using the 2 mm tolerance and assert equality with the archived indices. Check reconstructed XYZ, vertex IDs and raw-to-fused correspondence. Verify sealed candidate fingerprints.
- Score part, side and level independently on the same denominator. Treat SP as midline, leave the Sacrum unnumbered, and count a missing or unresolved field as failure. Compare point-side labels against transferred and fixed-domain identities separately as an agreement audit.
- Compute perfect matched-bin identity, all six single and paired field repairs, joint partition ceilings and joint pool ceilings. The waterfall is order-dependent. The eight independent bit signatures use exact order **part, level, side**.

### 1.2 Setup

| Input | Resolved value |
|---|---|
| Base revision | `0944a276bf16bf0536b72e4fd0b1c1457e2de738` |
| `ROOT` | `/blue/lampotan/share/vinhnguyen1/cssalt-sonogym/artifacts` |
| `OUT` | `/orange/lampotan/shared/vinhnguyen1/sonogym-v29` |
| Fixed reference | `$ROOT/stage1-model-b-v17-20261211/evaluation/s*.npz` |
| Frozen controls | `$ROOT/stage1-model-b-v18`, `$OUT/../sonogym-v25-1/actor`, `$OUT/../sonogym-v26/held`, `$OUT/../sonogym-v28/traces/held` |
| Verification | `55688747_0–3`, `55688997` |

```bash
python -m workflows.multi_anatomy.stage1_landmark_v29_evaluate "$ROOT" "$OUT" baseline --workers 4 --shard "$SHARD"
python -m workflows.multi_anatomy.stage1_landmark_v29_evaluate "$ROOT" "$OUT" baseline-summary --workers 1 --shard 0
```

Attempted 44 anatomies across seven controls. All included. Fixed lumbar counts are 17,592 D28, 2,998 calibration and 7,548 retrospective.

### 1.3 Results

| Readout | Native level | Fixed lumbar joint | Matched | Correct part | Correct side | Joint cluster ceiling | Joint pool ceiling |
|---|---|---|---|---|---|---|---|
| E0 | 48,065/54,147 (88.77%) | 19,679/28,138 (69.94%) | 27,610 | 26,561 | 22,186 | 26,410 | 20,727 |
| R2 | 46,939/56,717 (82.76%) | 18,870/28,138 (67.06%) | 27,966 | 26,289 | 22,259 | 26,190 | 20,537 |
| V25.1 | 47,893/56,717 (84.44%) | 19,275/28,138 (68.50%) | 27,966 | 26,289 | 22,357 | 26,423 | 20,769 |
| V27 | 47,898/56,717 (84.45%) | 19,276/28,138 (68.51%) | 27,966 | 26,289 | 22,357 | 26,423 | 21,277 |
| E4 | 45,761/56,717 (80.68%) | 18,054/28,138 (64.16%) | 27,966 | 26,376 | 22,161 | 26,495 | 20,479 |
| JLong | 47,207/56,717 (83.23%) | 17,742/28,138 (63.05%) | 27,966 | 26,880 | 21,735 | 26,840 | 19,962 |
| JLong-V28 | 47,332/56,717 (83.45%) | 17,792/28,138 (63.23%) | 27,966 | 26,880 | 21,735 | 26,840 | 20,056 |

On D28, R2 reproduces 17,482 → 16,419 → 13,744 → 11,479 through matched, part, part and side, joint. On the correct-part subset, 1,003 reversals and 1,672 unresolved predictions account for all 2,675 excluded bins. Of the unresolved predictions, 81 lack G0 membership. Its 3,647 side disagreements among all matched bins include 1,014 reversals in a cluster, 1,648 unresolved in a cluster, 643 unresolved without a cluster and 342 midline/lateral disagreements. Across the correct-part subset of V27, 1,264 reversals and 2,862 unresolved sides account for the 4,126-bin waterfall loss. Of the unresolved cases, 30 lack G0 membership.

**Verdict.** Baseline and physical denominators reproduce. Side failure includes both reversals and abstention.

### 1.4 Reading it

- Mixed-side membership is an overlapping attribute. The evaluator counts it separately rather than adding it to the mutually exclusive side categories.
- A fixed bin and the transferred reference of its nearest measured vertex agree in all three fields for 22,571 V27 lumbar bins. Of the side errors, 4,355 occur on this subset, so transfer disagreement cannot explain all side errors. The remaining 1,254 side errors include mismatched or unavailable transfer labels and do not establish which reference is correct.
- Both geometries use the same patient orientation convention already verified by V132. The transform tests isolate coordinate misapplication. No evaluated-specific CT mesh or pose correction enters the actor.

### 1.5 Files

[Per-anatomy replay](PHASE1_MODEL_B_V29_PER_ANATOMY.csv), [cohort table](PHASE1_MODEL_B_V29_PER_COHORT.csv), [error intersections and confusion](PHASE1_MODEL_B_V29_ERROR_DECOMPOSITION.csv). [Correct-part side breakdown](PHASE1_MODEL_B_V29_BASELINE_SIDE.csv). Exact masks are in `baseline/` in the archive.

## 2. Coordinates and revisable partitions — can side improve without changing numbering?

`stage1_landmark_v29_geometry.py` fits a local frame in the existing patient-oriented acquisition basis.

**Criterion.** Increase actual joint accuracy with frozen part and level. Assess a local partition change with strict instance recovery, fragmentation and actual joint identity.

### 2.1 Method

- Compare V132 with B1 robust SP and measured Sacrum centerline, and B2 with mutual geometric bilateral witnesses. Use 4 mm Huber residuals, quadratic regularization and a maximum slope of 0.24. With sparse coverage, fall back to a linear or constant lateral estimate. Independent patient orientation sets the sign, with a local projected right direction and posterior direction derived from the tangent.
- Require multiple lanes for SP and bilateral evidence. Keep SP midline. Emit a lateral side only beyond the supported uncertainty band, including extrapolation uncertainty. The sign follows the original registration coordinate basis `[-1, 1, 1]`.
- Fit candidate partitions from 4 mm physical links and frozen eight-dimensional embeddings. Split cross-side support or substantial disconnected components. Each measured vertex keeps one partition ID. Retain tiny residual groups explicitly and prevent them from becoming template seeds. Core pieces require at least eight points and 18% of the parent.
- A2P changes partition while preserving A1 semantics and numbers. A2 permits unique context-supported reassignment or admission under the frozen seed compatibility checks. The test requires original semantic alternatives, an embedding distance within 0.30, a measured neighbor within 4 mm, and a 1.5 mm lead over a competing cluster. Measured Sacrum stays reserved.
- Use raw Model B scores as relative evidence. No probability calibration, neural fitting or client anatomy rule is introduced.

### 2.2 Setup

| Item | Resolved value |
|---|---|
| Rules and limits | [V29 method lock](PHASE1_MODEL_B_V29_METHOD_LOCK.json) |
| Side selection | `55689312_0–3`, `55689427` |
| Actor routes | 16 inner routes on 14 distinct anatomies, then 88 held/historical model routes |
| Fit-only selection | B2 selected in all four folds and in the historical route by inner mean fixed lumbar joint score |

```bash
python -m workflows.multi_anatomy.stage1_landmark_v29 "$ROOT" "$OUT" fit-actors --workers 4 --shard "$SHARD"
python -m workflows.multi_anatomy.stage1_landmark_v29_evaluate "$ROOT" "$OUT" select-frames --workers 1 --shard 0
```

### 2.3 Results

| Primary arm | Fixed bins | Within 2 mm | Correct part | Correct part and side | Correct joint |
|---|---|---|---|---|---|
| A0 | 28138 | 27,966 | 26,289 | 22,163 | 19,276 |
| A1 | 28138 | 27,966 | 26,289 | 25,493 | 22,375 |
| A2 | 28138 | 27,966 | 26,289 | 25,493 | 22,375 |
| A3 | 28138 | 27,966 | 26,289 | 26,030 | 13,647 |
| A4 | 28138 | 27,966 | 26,289 | 26,064 | 12,710 |
| A4G | 28138 | 27,966 | 26,289 | 22,163 | 19,276 |

With A1 side, V27 gains 3,341 newly correct and damages 242 previously correct lumbar bins. Improvement occurs on 32 anatomies, with no new fixed-lumbar catastrophes against V27. All primary native level counts, semantic labels and selected anchors are identical to A0. The number of reversals on correct-part matched bins drops from 1,264 to zero, and unresolved side falls from 2,862 to 796. Only 2 of the 796 lack previous G0 membership. B1 provides 21,683 joint bins and bilateral witnesses add a further 692 under B2.

| Primary arm | Joint unit oracle | Joint pool oracle | Strict 50 / 75 | Fragments | Clusters | Tiny |
|---|---|---|---|---|---|---|
| A0 | 26,423 | — | 795 / 758 | 7 | 2184 | 215 |
| A1 | 26,423 | — | 795 / 758 | 7 | 2184 | 215 |
| A2 | 26,508 | — | 782 / 694 | 85 | 2943 | 433 |
| A3 | 23,589 | 16,400 | 710 / 683 | 5 | 1011 | 13 |
| A4 | 23,803 | 16,834 | 707 / 630 | 72 | 1291 | 41 |

**Verdict.** Measured side improves actual joint identity. Local revision improves the unconstrained joint partition ceiling by 85 bins and produces no change in actual identity. No context transfer passes the frozen support rule on either representation.

### 2.4 Reading it

- The primary A2 partition adds 759 units, 218 tiny units and 78 fragmented references relative to A1. Strict coverage-50 and coverage-75 matches fall by 13 and 64.
- Primary pooled qualified-native TP, SAP, SP and Sacrum F1 remain 96.64%, 85.81%, 93.93% and 98.60%. These counts use pooled qualified-native confusion and differ from historical anatomy-macro F1.
- The A1 evaluator's one-component repair ceiling is 22,499 with perfect part, 23,055 with perfect side and 25,493 with perfect level. The values include interactions and cannot be summed. The biggest remaining single-component opportunity after side correction is level.

### 2.5 Files

[Frame selection](PHASE1_MODEL_B_V29_FRAME_SELECTION.json), [lineage](PHASE1_MODEL_B_V29_LINEAGE.json), [point and side diagnostic counts](PHASE1_MODEL_B_V29_DIFFICULT_CASES.csv). The archive includes the measured local frames, assignment arrays and all five templates.

## 3. Partial template — can the constrained objective recover actual joint identity?

`stage1_landmark_v29_template.py` alternates an observation-supported partial assignment with bounded parameter updates. A3 uses original clusters and fixed semantic families. A4 uses revisable units and keeps the strongest admissible semantic options.

**Criterion.** Improve emitted fixed joint identity on multiple anatomies and improve the lower tail. For promotion require at least +25 same-representation bins, at least two improved anatomies, improved lower tail and a positive paired E0 lower bound. Require ≥99% preservation in both scopes, zero new catastrophe at 20%, zero historical joint loss, and no loss above two percentage points on previously ≥75% anatomies. Sacrum protection includes no measured Sacrum consumption, no lost selected anchors, and ≤2 mm increased selected-anchor error versus the arm-local baseline.

### 3.1 Method

- Fit one 25-slot prior per fold using 17 authorized fitting cases, with a 28-case final template for historical evaluation. Fit medians and robust scale floors from qualified measured surface patches. Pool family offsets when level-specific support is sparse. Record measured morphology and principal orientation summaries. Centroid and censored-extent costs enter the fit. Orientation is available for inspection, with pose handled by the local frame.
- Slot state is one of five anatomical families at L1–L5, or null. A3 retains original cluster semantics. A4 can revise the part when normalized original semantic support and local geometry allow an alternative. Sacrum remains a protected measured region.
- With a fixed frame and template, solve sparse integral assignments with up to three compatible fragments per slot, pair incompatibility for distant fragments, and a signed-relative term on a measured E2 forest with one representative per original parent. Relative hyperparameters stay fixed. Evidence is normalized by units and capped within original parents.
- Minimize bounded semantic negative log score, robust geometry, topology, anchor and deformation costs. Instance compatibility constrains assignment rather than duplicating an auxiliary likelihood. Template registration uses a 1-second MILP bound and five alternating updates per start, with at most four starts. Scale is in [0.85, 1.15], L5-origin translation is bounded to 10 mm around the measured start and per-level spacing deviations to 3 mm. World orientation and curvature are provided by the prefit measured coordinate frame.
- Use measured Sacrum hypotheses, one eligible frozen L5/S1 association when compatible, and an explicit null start. Abstain from absolute identity when the null has better evidence or competing anchors support substantial contradictory levels. The guarded arm A4G retains the complete A0 hypothesis if support would be removed or affirmative measured evidence does not justify replacement.
- Compare raw emitted maps, selectable candidate ceilings and A4G separately. Fitting diagnostics evaluate pairs of anchored template solutions by fixed joint utility without selecting a score based on held data.

### 3.2 Setup

| Item | Resolved value |
|---|---|
| Prior | `$OUT/priors/{fold-0,fold-1,fold-2,fold-3,final}.json`, job `55689301_0–3` |
| Method and side lock | `55689300`, `55689427` |
| Held actors and scoring | `55689432_0–7`, `55689437_0–7` |
| Aggregation and case audit | `55690005`, `55690129`, `55690382` |

```bash
python -m workflows.multi_anatomy.stage1_landmark_v29 "$ROOT" "$OUT" lock --workers 1 --shard 0
python -m workflows.multi_anatomy.stage1_landmark_v29 "$ROOT" "$OUT" fit --workers 4 --shard "$SHARD"
python -m workflows.multi_anatomy.stage1_landmark_v29 "$ROOT" "$OUT" actor --workers 8 --shard "$SHARD"
python -m workflows.multi_anatomy.stage1_landmark_v29_evaluate "$ROOT" "$OUT" score --workers 8 --shard "$SHARD"
python -m workflows.multi_anatomy.stage1_landmark_v29_evaluate "$ROOT" "$OUT" summary --workers 1 --shard 0
python -m workflows.multi_anatomy.stage1_landmark_v29_cases "$ROOT" "$OUT"
```

Fitting surfaces remain separate from inner validation and each outer fold's held scenes. Archived E4 and J-Long have earlier D28 exposure, and we use J-Long as a diagnostic control. Frozen E2, V27 and Model C inherited dependencies are linked in the lineage record. All 44 cases retain project development exposure.

### 3.3 Results

| Representation | Arm | Joint fixed lumbar | Fixed full | Part | Side | Native level | Macro | Median | Bottom quartile | Worst | >90% | <20% |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Selected | A0 | 19,276/28,138 (68.51%) | 72,452 | 26,289 | 22,357 | 47,898/56,717 (84.45%) | 67.24% | 78.17% | 25.16% | 0.00% | 10 | 5 |
| Selected | B1 | 21,683/28,138 (77.06%) | 74,859 | 26,289 | 24,970 | 47,898/56,717 (84.45%) | 76.23% | 89.25% | 34.75% | 0.00% | 21 | 4 |
| Selected | A1 | 22,375/28,138 (79.52%) | 75,551 | 26,289 | 25,741 | 47,898/56,717 (84.45%) | 78.41% | 90.98% | 38.42% | 0.00% | 23 | 4 |
| Selected | A2P | 22,375/28,138 (79.52%) | 75,551 | 26,289 | 25,741 | 47,898/56,717 (84.45%) | 78.41% | 90.98% | 38.42% | 0.00% | 23 | 4 |
| Selected | A2 | 22,375/28,138 (79.52%) | 75,551 | 26,289 | 25,741 | 47,898/56,717 (84.45%) | 78.41% | 90.98% | 38.42% | 0.00% | 23 | 4 |
| Selected | A3 | 13,647/28,138 (48.50%) | 66,823 | 26,289 | 26,287 | 28,214/56,717 (49.75%) | 47.98% | 58.68% | 0.00% | 0.00% | 13 | 20 |
| Selected | A4 | 12,710/28,138 (45.17%) | 65,886 | 26,289 | 26,321 | 26,082/56,717 (45.99%) | 45.36% | 61.64% | 0.00% | 0.00% | 10 | 21 |
| Selected | A4G | 19,276/28,138 (68.51%) | 72,452 | 26,289 | 22,357 | 47,898/56,717 (84.45%) | 67.24% | 78.17% | 25.16% | 0.00% | 10 | 5 |
| JLong | A0 | 17,792/28,138 (63.23%) | 70,792 | 26,880 | 21,735 | 47,332/56,717 (83.45%) | 62.72% | 65.12% | 20.49% | 0.00% | 9 | 7 |
| JLong | B1 | 21,185/28,138 (75.29%) | 74,185 | 26,880 | 25,433 | 47,332/56,717 (83.45%) | 75.12% | 90.31% | 30.11% | 0.00% | 22 | 4 |
| JLong | A1 | 22,052/28,138 (78.37%) | 75,052 | 26,880 | 26,346 | 47,332/56,717 (83.45%) | 77.80% | 91.63% | 32.01% | 0.00% | 27 | 4 |
| JLong | A2P | 22,052/28,138 (78.37%) | 75,052 | 26,880 | 26,346 | 47,332/56,717 (83.45%) | 77.80% | 91.63% | 32.01% | 0.00% | 27 | 4 |
| JLong | A2 | 22,052/28,138 (78.37%) | 75,052 | 26,880 | 26,346 | 47,332/56,717 (83.45%) | 77.80% | 91.63% | 32.01% | 0.00% | 27 | 4 |
| JLong | A3 | 17,443/28,138 (61.99%) | 70,443 | 26,880 | 26,890 | 36,265/56,717 (63.94%) | 61.27% | 89.12% | 0.44% | 0.00% | 22 | 13 |
| JLong | A4 | 16,461/28,138 (58.50%) | 69,461 | 26,880 | 26,929 | 34,179/56,717 (60.26%) | 56.41% | 83.41% | 0.00% | 0.00% | 18 | 15 |
| JLong | A4G | 17,792/28,138 (63.23%) | 70,792 | 26,880 | 21,735 | 47,332/56,717 (83.45%) | 62.72% | 65.12% | 20.49% | 0.00% | 9 | 7 |

| Cohort | Fixed lumbar denominator | E0 joint | V27 A0 | V27 A1 | V27 A3 | V27 A4 | J-Long A1 |
|---|---|---|---|---|---|---|---|
| D28 | 17592 | 12,607 | 11,645 | 13,372 | 9,284 | 8,846 | 13,434 |
| calibration | 2998 | 2,198 | 2,314 | 2,757 | 1,358 | 583 | 2,785 |
| retrospective | 7548 | 4,874 | 5,317 | 6,246 | 3,005 | 3,281 | 5,833 |
| all | 28138 | 19,679 | 19,276 | 22,375 | 13,647 | 12,710 | 22,052 |

The primary A1 retrospective result is 6,246 / 7,548, up 929 with zero loss versus V27 on that cohort. Across all 44 its paired anatomy-bootstrap joint gain is **+6.90 to +15.32 percentage points** versus V27 and **+1.54 to +16.47 pp** versus E0. A1 raises the counts strictly above 70%, 75%, 80%, 85% and 90% to 37 / 36 / 30 / 26 / 23 respectively. Worst case remains zero.

For the primary, A4 loses 14 selected anchors, with 12 measured-anchor conflicts against the relative fit and two ambiguous competing groups. On the other 30 cases the guard still rejects A4 for removing support. Across all 88 A4 maps, the guard rejects 66 for removed assigned support and 22 for absolute ambiguity or unavailable identity. Primary native assigned support falls from 53,895 to 31,955. The best legal uniform level shift of that output reaches 29,455 native correct, still far below A0's 47,898. Primary A4's joint template pool ceiling is 16,834. Adding the separately scored old pool yields a 23,087 joint union ceiling, which is an evaluator diagnostic. Across 10 fitting anchored comparisons, two have equal fixed utility and four of eight non-ties favor the more accurate map.

**Verdict.** A1 passes the research improvement test. It preserves 99.666% full and 98.745% lumbar shared correct labels against A0, and 95.830% full and 88.829% lumbar against E0. The failures against E0 include s1123 and s1379, which were already below 20% in the V27 baseline. A1 still damages successful s1364, s1374 and s0928 against A0 beyond the declared 2 pp tolerance. A2 adds fragmentation without actual improvement. Neither template arm advances. The guarded map stays exact A0.

### 3.4 Reading it

- The strongest measured gain comes from patient-oriented point-side geometry. Improving native numbering is a separate remaining problem.
- The J-Long level-capacity control still has the best joint G0 ceiling, 26,840 bins, and lower actual joint output than A1 in the principal representation.
- Template spacing priors range from 26.71 to 28.60 mm across routes, and measured L5-to-Sacrum gaps range from 29.05 to 34.65 mm. The fit does not localize the absolute origin reliably enough to replace existing labels.
- Restricting membership and allowing null assignments trades support for plausible local geometry. Retained relative edges cannot establish the missing absolute level, and insufficient correct grouping also survives when absolute evidence is available.

### 3.5 Files

[Registration and solver receipts](PHASE1_MODEL_B_V29_TEMPLATE_SOLVES.csv), [joint candidate utility](PHASE1_MODEL_B_V29_JOINT_CANDIDATES.csv), [fitting discrimination](PHASE1_MODEL_B_V29_FITTING_DISCRIMINATION.csv), [preservation](PHASE1_MODEL_B_V29_PRESERVATION.csv), [advancement](PHASE1_MODEL_B_V29_ADVANCEMENT.json).

## 4. Difficult cases and verification — what limits the next measurable gain?

`stage1_landmark_v29_cases.py` traces per-bin correspondence, part, side and level and independently evaluates relative-offset correctness and legal uniform translations. Pipeline Replay exposes the same measured indices and the actor maps for both representations.

**Criterion.** Preserve all 44 measured scenes, independently load reference labels, pass regression and Chromium, and verify the offline archive. Diagnose the strongest contributors to residual failure before proposing further changes.

### 4.1 Method

- Record gain and damage in each fixed scope. Evaluate coverage, shifts and reference relative offsets only after actor sealing. Relative pair counts describe within-anatomy agreement and are not independent samples.
- Compare case-local A0, A1, A3, A4 and the A4 pool. In the review, the frame overlay shows centerline and anatomical right/left rays. Candidate views show matched and missing template slots and separately fetched evaluator errors.
- Use bootstrap resampling of 44 anatomies with 10,000 draws and seed 29. Technical regression checks cover rotation with the patient frame, missing orientation and bilateral pairing, joint identity, exact vertex order, partial capacity, conflicting anchors and actor/evaluator boundaries.

### 4.2 Setup

```bash
RUNTIME=/blue/lampotan/share/vinhnguyen1/cssalt-sonogym-runtime
sbatch hpg/jobs/stage1_model_b_v29.sbatch "$RUNTIME" "$ROOT" "$OUT" tests
sbatch hpg/jobs/stage1_model_b_v29.sbatch "$RUNTIME" "$ROOT" "$OUT" viewer
sbatch hpg/jobs/stage1_model_b_v29.sbatch "$RUNTIME" "$ROOT" "$OUT" package
```

### 4.3 Results

All cells below count fixed joint bins for the primary representation. Gain and damage are A4 versus A0.

| Anatomy | Bins | A0 | A1 | A3 | A4 | A4 pool | Gained | Damaged | A4 anchor |
|---|---|---|---|---|---|---|---|---|---|
| s1372 | 623 | 1 | 1 | 32 | 32 | 32 | 32 | 1 | Unique qualifying measured anchor |
| s1391 | 414 | 0 | 0 | 71 | 0 | 384 | 0 | 0 | Competing absolute anchors on shared support |
| s1123 | 687 | 0 | 0 | 2 | 2 | 2 | 2 | 0 | Unique qualifying measured anchor |
| s1379 | 938 | 106 | 106 | 0 | 0 | 1 | 0 | 106 | Competing absolute anchors on shared support |
| s1233 | 745 | 476 | 567 | 29 | 29 | 29 | 29 | 476 | Unique qualifying measured anchor |
| s1395 | 502 | 246 | 400 | 0 | 0 | 0 | 0 | 246 | Measured anchor conflicts with the relative fit |
| s0762 | 760 | 407 | 607 | 0 | 0 | 317 | 0 | 407 | Measured anchor conflicts with the relative fit |
| s1405 | 782 | 258 | 375 | 0 | 0 | 216 | 0 | 258 | Measured anchor conflicts with the relative fit |
| s1374 | 713 | 573 | 537 | 583 | 583 | 583 | 10 | 0 | Unique qualifying measured anchor |
| s0928 | 753 | 648 | 621 | 0 | 0 | 0 | 0 | 648 | Measured anchor conflicts with the relative fit |
| s0727 | 549 | 376 | 422 | 84 | 421 | 421 | 47 | 2 | Unique qualifying measured anchor |
| s0358 | 332 | 48 | 134 | 0 | 0 | 37 | 0 | 48 | Measured anchor conflicts with the relative fit |
| s1029 | 306 | 85 | 63 | 0 | 0 | 0 | 0 | 85 | Unique qualifying measured anchor |
| s1287 | 442 | 179 | 368 | 0 | 0 | 216 | 0 | 179 | Unique qualifying measured anchor |
| s0461 | 495 | 247 | 454 | 413 | 414 | 414 | 175 | 8 | Unique qualifying measured anchor |
| s0344 | 748 | 709 | 730 | 0 | 0 | 0 | 0 | 709 | Unique qualifying measured anchor |
| s1364 | 695 | 617 | 514 | 0 | 0 | 0 | 0 | 617 | Measured anchor conflicts with the relative fit |

- On s1391 a template candidate achieves 384 / 414. Competing anchors prevent emission. On s1123 the template ceiling is two fixed joint bins despite otherwise adequate geometry. On s1372 the pool reaches just 32 / 623, so a better selector on this pool would leave most of the error.
- On s0344 the map with the best measured A4 objective gives zero joint bins despite a usable selected anchor. On s1233 A1 preserves the prior recovery and adds 91 bins, while the A4 map loses most previously correct labels. On s1364 A1 loses 103 joint bins, demonstrating how its uncertainty interval can leave well-numbered support without side.
- A1 on s1287 improves from 179 to 368 and on s0461 from 247 to 454. The original side failures hide stronger native numbering on these scenes.

Across both held representations the solver evaluates 452 starts and 1,506 assignment iterations. All have an incumbent, 1,500 are solved to numerical zero gap and none reach the time limit. The sum of solver call times is 24.0 seconds. The 88 actor runs take 33 seconds wall time at four CPUs and scoring 23 seconds. This certifies the individual fixed-template assignment solves. The alternating nonlinear fit remains a bounded local search.

Regression job `55690006` passes 469 tests, including ten new V29 cases. Chromium job `55690007` takes 2:46 and verifies all 44 cases, 88 V29 reconstruction views, six maps per view, exact original vertex alignment and separate fixed-domain evaluator requests. The Scan suite verifies final point fusion, 37,405 frame slots and calibrated B-mode playback on desktop and mobile. The offline package job verifies the archive entries and checks the generated SHA-256 against a second read.

**Verdict.** Retain the geometric side component for research and diagnose its uncertainty-induced losses. The main remaining gap after A1 is measured evidence for absolute level and stable relative grouping that retains existing assigned support. The V29 template does not justify extending the search or increasing factor weights. Clinical validation remains unestablished.

### 4.4 Reading it

- Reaching the 80% milestone requires another 136 pooled joint bins from A1. Reaching strictly above 90% requires another 2,950.
- The worst actual joint scores remain heavily concentrated among cases with inadequate level assignments. Retrospective development evidence cannot establish performance on previously unseen anatomies.
- The complete released map remains under E0 and the official R2/G0 protocol.

### 4.5 Files

[Primary heatmap](PHASE1_MODEL_B_V29_HEATMAP_PRIMARY.png), [J-Long heatmap](PHASE1_MODEL_B_V29_HEATMAP_JLONG.png), [diagnostic case tables](PHASE1_MODEL_B_V29_DIFFICULT_CASES.csv), [job receipts](PHASE1_MODEL_B_V29_JOBS.psv), [browser audit](PHASE1_MODEL_B_V29_BROWSER.json). The offline archive entry point is `viewer/index.html`.
