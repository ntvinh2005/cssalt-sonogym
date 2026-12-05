# Model B V6.1 region association on measured posterior bone surfaces

This study tests anonymous vertebral grouping from frozen measured geometry and semantic probabilities. The medical-technical reference v1.0 digest is `fb402b21569c04a0b0ec868a81104d9a87378f9cde9d9b509aebda16a736ea71`. Clinical validation remains NOT_ESTABLISHED.

## Result

**Geometry improved strict instance recovery by one retrospective match while losing right-target coverage. Calibration-selected G2 recovered 2/5 strict instances on s1365 and 9/15 retrospectively, compared with 0/5 and 8/15 for I0-S.** The engineering gate is 3/5 on calibration, so the campaign leaves operational readiness unresolved. Calibration-selected L1-geometry reached 2/5 and 9/15. The observed reference remains retrospective and anatomy-disjoint generalization requires independent confirmation.

## 1. Foreground and proposals — what evidence can a grouping method recover?

`workflows.multi_anatomy.stage1_landmark_v61_audit` reproduces I0 and I0-S. The calibration stage of `stage1_landmark_v61_study` inventories the candidate region support.

**Criterion.** Reproduce the historical masks, per-vertex assignments and matching results. Require at least 4/5 strict calibration matches under the dominant-owner proposal oracle before considering L1. Retain all 15 observed retrospective instances, including the 15-point s1082 instance.

### 1.0 Quantities

| Quantity | Notation entry |
|---|---|
| G1, G2, G3 and L1 | [V6.1 region association arms](../notation.md#model-b-v61-region-association-arms) |
| IoU, instance F1 and PQ | [Observed-instance metrics](../notation.md#observed-instance-metrics) |

### 1.1 Method

- Verify the V6 dataset and prediction seals, frozen E1 and R2 digests, original historical decoder settings, and the V4 signed orientation receipt. The measured setup axes are cranial robot −X, lateral robot +Y and posterior robot +Z. The historical offline orientation check resolves the shared simulator convention. Actor computations use that common basis and measured centring. Apply REF-03/06, OBS-01/03, INFO-01/04/05 and MET-05/06.
- Use common E1 non-sacral score ≥0.55. Report verified lumbar, verified sacral, S1 and unknown classes separately in the evaluator. Compare the historical assignments after perfect foreground exclusion, rerun the historical raw-density partitions on the perfect foreground, and test nearest true longitudinal medians as an explicit evaluator-only slice diagnostic.
- Form 4 mm same-part connected components for TP/SAP/SP/Other and retain pieces with at least six vertices. Recursively split components with a longitudinal span above 14 mm, preferring a gap near the midpoint and verifying connectivity again. The unsplit ablation keeps the other settings identical. Compute XYZ, bounding extent, covariance, pooled class probabilities, confidence quantiles, representative surface samples, and original raw-frame and lane counts from geometrically reproduced 1.5 mm measured fusion membership. Other retains the original lamina-only training limitations.
- Evaluable proposal purity requires six verified lumbar points. The denominator includes verified sacral points. A mixed proposal has more than one verified lumbar owner. The dominant-owner oracle assigns each evaluable whole proposal to its dominant owner. The pure-pair oracle restricts those assignments to proposals with ≥0.85 purity. Evaluator foreground experiments preserve measured vertices and use actual frozen semantics.

### 1.2 Setup

```bash
root=/blue/lampotan/share/vinhnguyen1/cssalt-sonogym
runtime="$root-runtime"
source="$root/artifacts/stage1-3d-landmark-detection-20261204"
v51="$root/artifacts/stage1-model-b-v5-1-20261204"
v6="$root/artifacts/stage1-model-b-v6-20261204"
out="$root/artifacts/stage1-model-b-v6-1-20261204"
cd "$out/checkout"
sbatch --job-name=sg-v61-baseline --qos=anest-dept-b --cpus-per-task=2 --mem=8G --time=00:07:00 \
  --output="$out/baseline-%j.log" hpg/jobs/multi_anatomy_stage1_cpu.sbatch "$runtime" \
  -m workflows.multi_anatomy.stage1_landmark_v61_audit "$source" "$v51" "$v6" "$out"
```

Job 54290437 ran this step. Use a new output directory to repeat. The proposal audit is recorded in the calibration and scoring stages in §2 and §3.

### 1.3 Results

| Session | Actor lumbar retained | Lumbar excluded | Sacrum retained | S1 retained | Unknown retained | Split proposals | Mixed split / evaluable | Mixed unsplit / evaluable | Whole oracle at 0.50 | Split oracle at 0.50 |
|---|---|---|---|---|---|---|---|---|---|---|
| s0010 | 3,886/4,224 (92.0%) | 338 | 30/2832 | 41 | 1905 | 149 | 14/111 (12.6%) | 6/73 (8.2%) | 5 | 5 |
| s1082 | 913/934 (97.8%) | 21 | 110/875 | 45 | 1451 | 56 | 9/26 (34.6%) | 6/16 (37.5%) | 5 | 5 |
| s1082_recovery | 3,849/4,278 (90.0%) | 429 | 84/1948 | 142 | 3990 | 173 | 24/109 (22.0%) | 12/54 (22.2%) | 5 | 5 |
| s1336 | 3,472/4,030 (86.2%) | 558 | 131/2763 | 79 | 1464 | 129 | 13/87 (14.9%) | 8/56 (14.3%) | 5 | 5 |
| s1365 | 3,762/4,643 (81.0%) | 881 | 33/1698 | 103 | 1708 | 129 | 19/103 (18.4%) | 10/58 (17.2%) | 3 | 5 |

| Evaluator intervention | s1365 strict | Retrospective strict |
|---|---|---|
| Fixed proposals, oracle owner and foreground | 5/5 | 15/15 |
| Actor assignment, perfect membership filter | 2/5 | 9/15 |
| Rebuild and run geometry on perfect foreground | 0/5 | 12/15 |
| Unsplit proposals with actual association | 2/5 | 7/15 |
| Perfect pair association on pure proposals | 5/5 | 15/15 |
| Dominant verified owner of every evaluable split proposal | 5/5 | 15/15 |

| Session | Actor peak count | Actor G2 strict | Verified medians, fixed proposals | Verified medians and membership filter |
|---|---|---|---|---|
| s0010 | 4 | 4/5 | 5/5 | 5/5 |
| s1082 | 5 | 2/5 | 4/5 | 4/5 |
| s1082_recovery | 5 | 3/5 | 4/5 | 4/5 |
| s1336 | 6 | 4/5 | 4/5 | 4/5 |
| s1365 | 6 | 2/5 | 3/5 | 3/5 |

With fixed measured proposals and the G2 association rule, replacing only the peak positions with verified longitudinal medians raises s1365 from 2/5 to 3/5 and the retrospective total from 9/15 to 12/15. This evaluator intervention isolates peak placement as one contributor. Remaining failures persist even with verified longitudinal seeds.

| Part | Retrospective proposals | Evaluable | Mixed / evaluable |
|---|---|---|---|
| TP | 105 | 73 | 4/73 (5.5%) |
| SAP | 90 | 60 | 31/60 (51.7%) |
| SP | 121 | 60 | 6/60 (10.0%) |
| Other | 42 | 29 | 5/29 (17.2%) |

The historical s1365 I0-S foreground retains 3,762/4,643 (81.0%) reliable lumbar vertices. I0-S produced five slices, four merges and four fragmented reference instances. Removing all non-lumbar and unverified points from the existing groups leaves 0/5 strict matches. Rebuilding the density profile from perfect foreground gives 1/5. Nearest verified longitudinal medians on perfect foreground give 5/5 as an offline diagnostic. Boundaries and peak placement are a direct measured contributor alongside foreground exclusion and overlap.

For s1365, split proposal coverage is 3,583/4,643 (77.2%) of reliable lumbar points. This includes some mixed-owner proposals, particularly SAP. Splitting raises the s1365 dominant-owner ceiling from 3/5 to 5/5. Full owner assignments use complete measured regions and retain contamination on the original mask. This ceiling applies to the tested proposal assignment and measured reference.

**Verdict.** The frozen historical outputs reproduce exactly. Reliable region support passes the conditional learning ceiling, with substantial confusion at SAP boundaries and measurable foreground limitations.

### 1.4 Reading it

- The foreground is an actor reliability signal. S1 and unknown regions can pass it and remain unresolved reference classes.
- Scope covers only measured posterior surfaces and the frozen observed ownership mask.

### 1.5 Files

`baseline.json`, `fitting_proposals.json`, `proposal_evaluation.json` and their SHA-256 receipts.

## 2. Calibration — can the available proposals support a strict operating point?

**Criterion.** Require at least 3/5 instances on s1365 at IoU 0.50. Consider L1 only if geometric G2/G3 fall short or exceed two merges and the proposal ceiling is ≥4/5. Require at least four admissible fitting anatomies. Retain the original Model A dependency boundary.

### 2.1 Method

- G1 sums separate TP/SAP/SP/Other proposal profiles on the shared longitudinal axis. Give sublinear point support and cap each pre-split parent's total influence. Weight the part channels 1.0, 0.8, 1.2 and 0.25. Detect separated peaks with 2 mm bins and ≥12 mm peak separation. Use score and alternative margin to make a variable count and allow abstention.
- G2 uses the same profile and adds fitting-estimated median relative part offsets, part-pair scales and geometry compatibility. The scales are medians over fitting anatomies of same-owner positive-pair 75th percentiles. Pair geometry retains longitudinal, lateral and posterior offsets, centroid distance, bounding and robust sampled surface distance, extent overlap, absolute orientation agreement, extent difference and confidence. G2's sign uses the first three geometric terms. L1 uses the wider symmetric feature set. Check every existing group member for a pair veto. The final assignments can overlap longitudinally.
- G3 permits a split for a large region-centre gap and negative mean cross score. It permits merges for sufficiently close complementary groups with positive average and no strongly contradictory pair. Refine only unproposed foreground points when three neighbors within 3 mm agree on both semantic class and instance. Subtract these assignments for the refinement ablation.
- L1 fits balanced logistic regression with regularization C=1 and up to 400 iterations. Restrict training to region pairs with six verified lumbar points per proposal and purity ≥0.85, centroid longitudinal separation ≤45 mm and Euclidean separation ≤100 mm. Balance anatomy, class direction, owner pairs and hard relationship categories. L1-geometry fits the geometric features alone. L1 adds pooled E1 probabilities symmetrically. Both use G3 grouping constraints. The logistic output expresses fit-side discrimination on sampled region pairs.
- Test 3.5/5 mm smoothing, 0.10/0.20 peak prominence, 13/19 mm longitudinal radius, pair veto −0.80/−0.45 and 0.08/0.20 assignment margin. Closely competing or weak regions stay unassigned. Require ≥48 measured vertices in each emitted instance. Rank configurations on s1365 by strict PQ, then relaxed F1 and fewer merges. Select a geometry arm and a learned arm separately before the retrospective actor run. The calibration job audited the fixed proposals after its initial geometric sweeps and before opening the conditional learning gate.

### 2.2 Setup

```bash
sbatch --job-name=sg-v61-calibration --qos=anest-dept-b --cpus-per-task=4 --mem=14G --time=00:18:00 \
  --output="$out/calibration-%j.log" hpg/jobs/multi_anatomy_stage1_cpu.sbatch "$runtime" \
  -m workflows.multi_anatomy.stage1_landmark_v61_study "$source" "$v51" "$v6" "$out" calibrate
```

Calibration job 54290656 consumed s0010, s0058, s0461, s0878, s1361 and s1391 for fitting, and s1365 for configuration selection. Frozen E1 probabilities were replayed on CPU for the five fitting cases that lacked stored semantic outputs. No semantic model was trained.

### 2.3 Results

| Arm | Strict on s1365 | PQ at 0.50 | Relaxed on s1365 | Merges | Splits | Calibration gate |
|---|---|---|---|---|---|---|
| I0 | 1/5 | 12.7% | 3/5 | 3 | 2 | FAIL |
| I0-S | 0/5 | 0.0% | 5/5 | 4 | 4 | FAIL |
| G1-raw-density | 1/5 | 17.4% | 2/5 | 2 | 0 | FAIL |
| G1 | 2/5 | 22.1% | 5/5 | 3 | 3 | FAIL |
| G2 | 2/5 | 23.0% | 5/5 | 1 | 1 | FAIL |
| G3 | 2/5 | 20.9% | 5/5 | 1 | 1 | FAIL |
| L1-geometry | 2/5 | 25.1% | 5/5 | 3 | 3 | FAIL |
| L1 | 2/5 | 25.1% | 5/5 | 3 | 3 | FAIL |

| Arm | Smoothing mm | Prominence | Search mm | Veto | Margin | Trials |
|---|---|---|---|---|---|---|
| G1 | 5.0 | 0.1 | 19.0 | -0.8 | 0.08 | 16 |
| G2 | 5.0 | 0.1 | 19.0 | -0.8 | 0.08 | 32 |
| G3 | 5.0 | 0.1 | 19.0 | -0.8 | 0.08 | 32 |
| L1 | 5.0 | 0.1 | 19.0 | -0.8 | 0.08 | 32 |
| L1-geometry | 5.0 | 0.1 | 19.0 | -0.8 | 0.08 | 32 |

The L1 trial used 3,833 positive and 5,516 negative fitting pairs across 6 anatomies. These pairs are correlated measurements within anatomy. G2 and G3 fell below the strict calibration gate while the proposal oracle reached 5/5, admitting this bounded CPU comparison.

**Verdict.** G2 and L1-geometry remain below the operational gate. Freeze the selected settings and retain the retrospective measurements as diagnostic comparisons.

### 2.4 Reading it

- Fitting-side geometry and pair analyses are non-independent diagnostics under the frozen semantic dependency graph.
- The single calibration anatomy limits operational conclusions.

### 2.5 Files

`protocol.json`, `fitting_semantics/*.npy`, `fitting_proposals.json`, `calibration.json` and the frozen logistic coefficients when the gate admits them.

## 3. Matched predictions — does association improve strict instance recovery?

**Criterion.** Preserve the V6 reference denominator and permutation-invariant scoring. Compare I0-S and the new arms on the same measured surfaces. An improved retrospective count still needs the calibration gate for operational readiness.

### 3.1 Method

- Seal measured-index actor outputs before joining V6 references. Retain unknown and unresolved metadata. Reuse the V6 Hungarian matching and scoring at IoU 0.25/0.50, including verified sacral contamination. Scores use two anatomy groups with repeated s1082 sessions pooled inside one group.
- As a frozen diagnostic for the profile contribution, substitute raw-point density for proposal evidence in G1 using exactly the G1 proposals, role, foreground, smoothing, separation, prominence and assignment settings. Run the retained perturbation studies with actual frozen E1 inference and the selected decoders. Rotation re-expresses coordinates and the same public orientation consistently. Remove actor-predicted SP evidence for one perturbation.
- In the review viewer, group IDs remain anonymous. Select individual proposals, profiles, links, alternative scores, initial groups and corrections. The evaluator mode enables owner multiplicity and offline error coloring. The HTML archive includes both views. The five static comparisons use the same measured geometry.

### 3.2 Setup

```bash
infer=$(sbatch --parsable --job-name=sg-v61-inference --qos=anest-dept-b --cpus-per-task=4 --mem=14G --time=00:18:00 \
  --output="$out/inference-%j.log" hpg/jobs/multi_anatomy_stage1_cpu.sbatch "$runtime" \
  -m workflows.multi_anatomy.stage1_landmark_v61_study "$source" "$v51" "$v6" "$out" infer)
score=$(sbatch --parsable --dependency="afterok:$infer" --job-name=sg-v61-score --qos=anest-dept-b --cpus-per-task=4 --mem=12G --time=00:12:00 \
  --output="$out/score-%j.log" hpg/jobs/multi_anatomy_stage1_cpu.sbatch "$runtime" \
  -m workflows.multi_anatomy.stage1_landmark_v61_study "$source" "$v51" "$v6" "$out" score)
sbatch --dependency="afterok:$score" --output="$out/review-%j.log" hpg/jobs/stage1_landmark_v61_review.sbatch "$runtime" "$source" "$v6" "$out"
```

Run after calibration completes. Jobs 54293134, 54294874 and 54296130 produced the staged inference, scoring and review respectively. Job 54296370 reran the evaluator-only peak intervention after scoring using the same sealed inputs. The six CPU jobs all exited with code 0. Principal inference including perturbations elapsed 71 seconds. The experiment used no GPU.

### 3.3 Results

| Arm | Strict / 15 | Relaxed / 15 | Macro precision | Macro recall | Macro F1 | Macro PQ | Matched IoU macro | Right-target vertices | Merges | Splits |
|---|---|---|---|---|---|---|---|---|---|---|
| I0 | 3 | 6 | 25.0% | 15.0% | 18.8% | 15.0% | 39.9% | 0/285 | 5 | 2 |
| I0-S | 8 | 11 | 51.7% | 45.0% | 47.5% | 32.2% | 63.6% | 156/285 | 6 | 4 |
| G1-raw-density | 10 | 10 | 100.0% | 60.0% | 73.0% | 46.3% | 62.1% | 250/285 | 5 | 3 |
| G1 | 8 | 12 | 59.5% | 50.0% | 53.5% | 34.0% | 61.2% | 112/285 | 6 | 5 |
| G2 | 9 | 11 | 69.0% | 65.0% | 65.8% | 42.0% | 64.6% | 110/285 | 4 | 3 |
| G3 | 8 | 11 | 55.6% | 60.0% | 57.4% | 36.5% | 65.4% | 70/285 | 4 | 3 |
| L1-geometry | 9 | 12 | 62.5% | 60.0% | 60.6% | 40.3% | 65.9% | 111/285 | 5 | 5 |
| L1 | 10 | 11 | 76.2% | 70.0% | 71.7% | 46.6% | 65.2% | 111/285 | 5 | 4 |

| Session | Arm | Strict matches | Scored / all instances | ARI | Same-owner pair P / R | Assigned sacrum | Assigned unknown plus S1 |
|---|---|---|---|---|---|---|---|
| s1082 | I0-S | 4/5 | 5/5 | 0.776 | 85.4% / 81.3% | 107 | 1402 |
| s1082 | G2 | 2/5 | 3/4 | 0.525 | 84.7% / 48.2% | 97 | 835 |
| s1082 | L1-geometry | 2/5 | 3/4 | 0.467 | 80.2% / 43.5% | 97 | 745 |
| s1082_recovery | I0-S | 3/5 | 5/5 | 0.462 | 60.8% / 55.8% | 84 | 4036 |
| s1082_recovery | G2 | 3/5 | 4/5 | 0.380 | 75.9% / 34.0% | 10 | 2215 |
| s1082_recovery | L1-geometry | 4/5 | 5/6 | 0.526 | 74.8% / 52.5% | 63 | 2836 |
| s1336 | I0-S | 1/5 | 3/3 | 0.339 | 54.3% / 49.4% | 34 | 1350 |
| s1336 | G2 | 4/5 | 6/6 | 0.384 | 75.5% / 37.2% | 74 | 943 |
| s1336 | L1-geometry | 3/5 | 6/6 | 0.387 | 73.8% / 38.4% | 80 | 1047 |

| Arm | Kept disconnected pairs | Kept bilateral pairs | Kept TP/SP pairs | False adjacent accepts | Adjacent assigned / available | False same-part adjacent accepts | Same-part assigned / available |
|---|---|---|---|---|---|---|---|
| I0-S | 1,112,787/1,997,614 (55.7%) | 856,433/1,630,328 (52.5%) | 56,190/119,477 (47.0%) | 649/753 (86.2%) | 753/960 | 563/1,519 (37.1%) | 1519/1623 |
| G2 | 724,787/1,997,614 (36.3%) | 592,096/1,630,328 (36.3%) | 55,204/119,477 (46.2%) | 460/462 (99.6%) | 462/960 | 221/1,000 (22.1%) | 1000/1623 |
| L1-geometry | 958,317/1,997,614 (48.0%) | 754,445/1,630,328 (46.3%) | 58,542/119,477 (49.0%) | 508/515 (98.6%) | 515/960 | 293/1,093 (26.8%) | 1093/1623 |

| Part reference subgroup | I0-S | G2 | L1-geometry |
|---|---|---|---|
| L4_TP_R | 15/115 (13.0%) | 14/115 (12.2%) | 14/115 (12.2%) |
| L4_SAP_R | 38/64 (59.4%) | 26/64 (40.6%) | 26/64 (40.6%) |
| L5_TP_R | 58/58 (100.0%) | 56/58 (96.6%) | 57/58 (98.3%) |
| L5_SAP_R | 45/48 (93.8%) | 14/48 (29.2%) | 14/48 (29.2%) |

| Arm and session | Initial strict | After split/merge | After refinement | Refined points |
|---|---|---|---|---|
| G3 s1365 | 2 | 2 | 2 | 3 |
| G3 s1082 | 2 | 2 | 2 | 1 |
| G3 s1082_recovery | 3 | 2 | 2 | 6 |
| G3 s1336 | 4 | 4 | 4 | 6 |
| L1-geometry s1365 | 2 | 2 | 2 | 3 |
| L1-geometry s1082 | 2 | 2 | 2 | 1 |
| L1-geometry s1082_recovery | 4 | 4 | 4 | 11 |
| L1-geometry s1336 | 3 | 3 | 3 | 5 |

| Arm | Calibration pair precision | Pair recall | Pair F1 | Brier score on sampled pairs |
|---|---|---|---|---|
| G2 | 80.0% | 43.6% | 56.4% | — |
| L1-geometry | 73.7% | 60.2% | 66.3% | 0.163 |
| L1 | 69.7% | 61.8% | 65.5% | 0.168 |

| G2 rerun observed PQ / unchanged on retained vertices | s1082 | s1082_recovery | s1336 |
|---|---|---|---|
| SP_evidence_removed | 46.9% / 45.6% | 58.5% / 41.2% | 43.1% / 51.7% |
| lane_dropout | 60.9% / 46.2% | 38.5% / 41.5% | 52.3% / 63.2% |
| missing_band | 38.1% / 45.3% | 39.5% / 39.1% | 29.1% / 42.1% |
| random_dropout | 56.6% / 45.6% | 37.3% / 38.0% | 57.4% / 43.1% |
| reduced_density | 39.4% / 44.3% | 0.0% / 38.5% | 10.1% / 41.0% |
| reduced_longitudinal | 0.0% / 0.0% | 0.0% / 0.0% | 0.0% / 0.0% |
| rotation | 45.3% / 45.3% | 38.5% / 38.5% | 42.4% / 42.4% |
| translation | 45.3% / 45.3% | 38.5% / 38.5% | 42.4% / 42.4% |
| unilateral | 37.0% / 44.1% | 53.8% / 26.1% | 36.8% / 26.0% |

| L1-geometry rerun observed PQ / unchanged on retained vertices | s1082 | s1082_recovery | s1336 |
|---|---|---|---|
| SP_evidence_removed | 45.6% / 44.9% | 62.9% / 52.3% | 55.1% / 51.8% |
| lane_dropout | 60.1% / 44.8% | 55.4% / 52.3% | 63.4% / 63.4% |
| missing_band | 32.3% / 44.0% | 38.2% / 38.6% | 28.8% / 32.3% |
| random_dropout | 57.0% / 44.3% | 40.3% / 50.3% | 48.4% / 33.8% |
| reduced_density | 39.4% / 42.9% | 35.7% / 51.6% | 10.1% / 31.9% |
| reduced_longitudinal | 0.0% / 0.0% | 0.0% / 59.4% | 0.0% / 0.0% |
| rotation | 44.0% / 44.0% | 50.5% / 50.5% | 32.9% / 32.9% |
| translation | 44.0% / 44.0% | 50.5% / 50.5% | 32.9% / 32.9% |
| unilateral | 37.0% / 42.5% | 57.5% / 44.1% | 33.9% / 26.4% |

G2 reduced counted merge clusters from 6 to 4, and assigned both points in fewer of the closest adjacent pairs. Of the 462 pairs it did assign, 460 still merged. The reduction in the absolute count therefore includes abstention. One inspected s1082 recovery example joined a verified same-owner TP/SP proposal pair separated by 23.4 mm. The same figure shows neighboring owners merged and same-owner proposals split. G2 also reduced disconnected same-owner pair recovery from 55.7% to 36.3%. G3 split a recoverable s1082 recovery group and lost one strict match. No tested correction added a strict retrospective match.

L1-geometry increased calibration pair F1 from 56.4% to 66.3%, while strict matches stayed at 2/5 on calibration and 9/15 retrospectively. The separate L1 semantic arm reached 10/15 retrospectively, but ranked below L1-geometry on calibration. It retained only 111/285 right-target vertices. Both classifiers were logistic regressions and used the frozen E1 encoder.

The archived E1 and R2 probabilities are bitwise unchanged in all five primary review sessions. Frozen checkpoint CPU replay on s1365 is summarized below.

| Semantic checkpoint | Same class / measured | Maximum absolute probability difference |
|---|---|---|
| E1-61 | 9710/9710 | 1.1e-05 |
| R2-61 | 9710/9710 | 1e-05 |

**Verdict.** Calibration-selected G2 remains below the strict calibration gate. G1 with proposal weighting reached 8/15 strict retrospectively versus 10/15 with raw density in the matched diagnostic. The separate whole-pipeline historical comparator remains I0-S at 8/15.

### 3.4 Reading it

- The measured support is adequate for studying relationships among regions. Region ownership remains unreliable near adjacent SAPs and on incomplete posterior surfaces.
- Keep anatomical midline, laterality, sacral counting, landmark localization and Phase 2 outside the operational pipeline. The scores establish neither an anatomical level nor an independently verified anchor.
- Run one controlled comparison on the archived measurements between raw-density peak positions and peaks verified jointly by spatially distinct anatomical proposals. Hold the G2 association rule fixed. The fixed-proposal oracle peak intervention raises calibration to 3/5, so improving the actual hypothesis positions has a measured rationale. Preserve an independent anatomy for confirmation if a compatible archive exists.
- Frozen Model A, semantic checkpoints and historical references were reused without retraining. No new acquisition or point encoder ran.

### 3.5 Files

All 13 regression tests passed. JavaScript interaction was exercised on the actual exported scene payloads in a simulated DOM/WebGL harness. The test checked viewer modes, group selection, profiles and blinded export. Native browser and WebGL rendering were unavailable.

`peak_diagnostic.json`, `association_examples.json`, `prediction_seal.json`, `actor/*.npz`, `actor/*_regions.json`, `evaluation.json`, `region_association.html`, `*_region_comparison.png`, `*_profiles.png`, `regression.txt` and `slurm_accounting.psv`.
