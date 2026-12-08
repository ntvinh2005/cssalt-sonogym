# Model B V13.3 — Anatomy-Aware 3D Association and Catastrophic Failure Diagnosis

V13.3 diagnoses three severe vertebral labeling errors and tests 3D association, absolute-start ranking and selective propagation on frozen measured clusters. It uses D16 fitting, four calibration anatomies and the existing twelve development-exposed retrospective anatomies.

## Result

**V13.3 recovered s0344 with combined association and start ranking, but the frozen R2 comparison exposed new severe failures and no reliable overall gain. Retain V13.2 B4 as selected by calibration.**

| Retrospective comparison | Target correct / qualified | Correct / assigned | Numbered strict / 75% | Correct L5 | Systematic target shifts |
| --- | ---: | ---: | ---: | ---: | ---: |
| R2/B0, retained | 9,830/14,083 (69.8%) | 9,830/12,294 (80.0%) | 166/239 and 152/239 | 8/12 | 1/12 |
| R2/C2, shared margin | 9,826/14,083 (69.8%) | 9,826/11,083 (88.7%) | 166/239 and 152/239 | 8/12 | 0/11 |
| R2/C2, calibrated diagnostic | 8,494/14,083 (60.3%) | 8,494/9,572 (88.7%) | 145/239 and 132/239 | 7/12 | 0/10 |
| R2/C4, integrated | 9,817/14,083 (69.7%) | 9,817/11,079 (88.6%) | 167/239 and 158/239 | 8/12 | 1/11 |
| A0/C4 best-estimate, retrospective ablation | 11,361/14,083 (80.7%) | 11,361/12,581 (90.3%) | 182/239 and 167/239 | 11/12 | 1/12 |

A0/C4 best-estimate crossed the four numerical targets in the retrospective ablation. Its worst anatomy reached 10.4% target accuracy. This setting was outside the locked selection and requires independent confirmation. R2/C4 recovered 1,426 correct target labels on s0344 relative to B0, while the other eleven anatomies in aggregate lost 1,439 correct labels.

## 1. Baseline and failure mechanism — where is information lost?

The evaluator replays archived V13.2 and isolates evidence for the three prespecified cases. The measured case study includes both confusion matrices, candidate inventories, fitted anchor deviations and the qualified counterfactuals.

**Criterion.** Reproduce frozen V13.2 point maps and metrics for all twelve cases and four inputs. Establish the earliest supported failure separately for each case.

### 1.1 Method

- Verify V10.1, V11.1, targeted V12, V13, V13.1 and V13.2 source seals. Reload the released measured arrays and preserve XYZ, integer indices, cluster IDs, semantic classes and confidence. Keep all references in the evaluator.
- Recompute V13.2 B0, B2, B3, B4 and B4/best across A0, J0, JH and R2. In the V13.3 tables, B0 denotes the reproduced V13.2 B4. Anchor denotes the earlier V13.1 anchor-only comparator.
- Replay V13.2 descriptors, tracks, candidate groups, surviving relative paths, absolute rank and propagation. Check reference-compatible candidate feasibility and substantially wider bounded search without changing the benchmark. Trace the three specified anatomies and one fixed successful control. Run pure relabeling by one or two levels, the stated reference interventions and perfect one-level-per-cluster assignment.
- Keep diagnosis outside calibration. General design hypotheses were candidate grouping with all-pair compatibility, preservation of alternative starts until anchoring, and selective propagation when absolute or position support is weak.

### 1.2 Setup

| Item | Value |
| --- | --- |
| Base | `02e6ab0562b53d84ecbb6cd326247590dc8ab2d8` |
| Frozen measured and prediction inputs | `stage1-model-b-v10-1-20261207`, `stage1-model-b-v11-1-20261207`, `stage1-model-b-v12-20261207/with-target` |
| Prior releases | `stage1-model-b-v13-20261207`, `stage1-model-b-v13-1-20261207`, `stage1-model-b-v13-2-20261207` |
| Source verification and fitting job | `54583825` |
| Diagnostic replay | `54584168` |

```bash
project=/blue/lampotan/share/vinhnguyen1/cssalt-sonogym
runtime="$project-runtime"
root="$project/artifacts"
out="$root/stage1-model-b-v13-3-20261207"
cpu=hpg/jobs/multi_anatomy_stage1_cpu.sbatch
opts=(--account=anest-dept --qos=anest-dept-b --cpus-per-task=2 --mem=12G --time=00:20:00)
sbatch "${opts[@]}" "$cpu" "$runtime" -m workflows.multi_anatomy.stage1_landmark_v133_data "$root" "$out"
sbatch "${opts[@]}" "$cpu" "$runtime" -m workflows.multi_anatomy.stage1_landmark_v133_diagnose "$root" "$out"
```

### 1.3 Results

**Baseline reproduced. Case mechanisms differed.** The replay matched the archived point maps and metrics across all 240 combinations. The locked V13.2 R2/B4 reference is 9,830/14,083 correct targets, 166/239 numbered strict structures and 152/239 at 75% coverage. Only 160 of the 2,464 incorrect assigned target points came from outside the three diagnostic cases.

| Case | R2 strict clusters | V13.2 R2/B4 correct targets | Earliest established failure | Informative intervention |
| --- | ---: | ---: | --- | --- |
| s0344 | 23/23 | 4/1,462 | The correct relative chain survived. The shifted chain won after anchor cost. | Shift −1 gives 1,207 correct and 18/23 strict. Correct edge or start gives 1,430 and 23/23. |
| s1372 | 15/19 | 84/1,168 | All four qualified L3 representatives survived tracking. Every generated L3-bearing group mixed L2 and L3. | Anchor alone leaves 84 correct. Start gives 336, Relative gives 306, perfect reaches 1,051. |
| s1233 | 22/23 | 775/1,443 | Correct start and a pure alternative survived. The partially incorrect path ranked higher, including a reverse-verification advantage. | Anchor or Start leaves 775. Relative gives 1,293 and 22/23 strict. |

### 1.4 Reading it

- On s0344, the correct path had a higher relative score (15.185 versus 14.969), but anchor costs of 0.942 versus 0.416 put it outside the 0.25 final margin. The selected first position was actually L4. All 1,207 wrong assigned points were one level too high.
- On s1372, 406 assigned points were one level too high and 322 were two levels too high. A wider beam left the benchmark error unchanged. This case loses the clean L3 grouping before path ranking.
- On s1233, the pure alternative ranked 13th after anchoring. Its relative score, anchor cost and reverse penalty all contributed to the deficit. The error consists of a partial shift and includes 352 +1 and 17 −1 assignments.
- B3-to-B4 propagation added 175, 196 and 170 wrong assignments on the three cases, respectively, with 3, 24 and 64 newly correct points. It preserved all preexisting correct labels. The initial failures precede propagation.
- Oracle interventions affect overlapping components of inference. Their recovery differences do not form an additive causal decomposition.

### 1.5 Files

| File | Contents |
| --- | --- |
| `source_manifest.json` | Source and artifact hashes and approved roles |
| `failure_cases.json` | Sealed replay, per-case trace, measured evidence and counterfactuals |
| [Failure case study](PHASE1_MODEL_B_V13_3_FAILURE_CASES.md) | Per-case numerical tables, confusion matrices and mechanism interpretation |

## 2. Fitting geometry — does 3D separate neighboring structures?

`stage1_landmark_v133_priors.py` estimates robust displacement distributions on sixteen original fitting anatomies. The R2 scaffolding is represented by fitting J0 because frozen fitting R2 memberships are unavailable.

**Criterion.** Evaluate same-level versus adjacent-level discrimination on an excluded fitting anatomy. Compare the historical longitudinal radius and matched feature modes.

### 2.1 Method

- Compare bilateral TP and SAP, same- and opposite-side TP/SAP, TP/SP, SAP/SP and consecutive within-track relationships. Separate reference same-level, adjacent and distant cases. Use measured local longitudinal, midline-relative lateral and posterior coordinates. Reflect homologous sides and use robust variable scales with pooling where support is sparse.
- Weight each fitting anatomy equally in each modeled relation. Compare normalized robust diagonal densities for same-level and adjacent alternatives. Extent adds the logarithm of mean longitudinal spread. No full covariance is estimated. Audit duplicates separately from cross-track association.
- Apply leave-one-anatomy-out fitting and paired anatomy-level bootstrap. Keep fitting reference pairs and owner information in separate evaluator receipts. The actor scorer uses the fitted relation distributions and measured descriptors.

### 2.2 Setup

```bash
sbatch "${opts[@]}" "$cpu" "$runtime" -m workflows.multi_anatomy.stage1_landmark_v133_priors "$root" "$out"
```

The 16 fitting anatomies contributed 292 qualified J0 clusters and 2,722 pairs. These include 486 same-level, 1,015 adjacent and 1,221 distant relationships. The local cross-track comparison uses 483 same-level and 743 adjacent pairs. Fifteen held fitting anatomies contribute both classes.

### 2.3 Results

**Full 3D recovered more eligible pairs than the old radius. Modeled longitudinal scoring recovered a similar count at higher precision.**

| Local held-fitting comparison | True positives | False positives | True negatives | False negatives | Anatomy-macro ROC AUC |
| --- | ---: | ---: | ---: | ---: | ---: |
| Historical 9.5 mm radius | 449 | 0 | 743 | 34 | 0.9997 |
| Modeled longitudinal | 482 | 14 | 729 | 1 | 0.9996 |
| Longitudinal and lateral | 483 | 16 | 727 | 0 | 0.9996 |
| Full 3D | 482 | 18 | 725 | 1 | 0.9991 |
| Full 3D and extent | 482 | 20 | 723 | 1 | 0.9994 |

The full 3D minus modeled-longitudinal anatomy-macro ROC AUC difference was −0.00043, with a 95% paired anatomy-bootstrap interval from −0.00130 to +0.00024. Threshold-based accuracy and ranking answer separate questions.

### 2.4 Reading it

- The fitting population contains only qualified and represented pairs. Its strong discrimination gives limited guidance about ambiguous, weakly qualified or missing groups on retrospective scans.
- The median S1-to-L5 gaps were 33.75 mm for TP, 35.88 mm for SAP, 43.65 mm for SP and 35.66 mm for the consensus. Absolute-start ranking combines the latter fitting distributions with the previously verified spacing and edge uncertainty.
- Synthetic regression proves that 3D can reject a clearly incompatible near-longitudinal pair and admit a compatible pair beyond the historical radius. The measured aggregate determines advancement.

### 2.5 Files

| File | Contents |
| --- | --- |
| `priors.json` | Frozen 3D relations, anatomy-balanced profiles and start-gap priors |
| `fitting_relation_evidence.json` | Offline pair provenance, qualification and fitting evidence |
| `relation_discrimination.json` | Grouped leave-one-anatomy-out discrimination and paired intervals |

## 3. Controlled association and numbering — can the new rules preserve reliable cases?

**Criterion.** At least 80% correct over all qualified target points, 90% correct among assigned target points, 80% correct L5 starts, and at most 10% systematic shifts. Compare loss of previously correct labels and severity at the anatomy level.

### 3.1 Method

- C1 replaces grouping with bounded all-pair-compatible alternatives, while retaining V13.2 absolute ranking and propagation. It caps independent votes per track and anatomical family, allows missing tracks, and admits an uncertain-side observation without duplicating its family vote. Use at most two partners per track and retain five local alternatives per seed. Candidate radius is at most 0.60 of fitting spacing. Reject a pair if the same-level evidence falls below the declared floor or an active displacement component lies beyond 3.5 fitting scales. Compare longitudinal, longitudinal+lateral, 3D, 3D+extent and 3D+neighboring-track support on this generator.
- C2 uses the V13.2 grouping and propagation. Widen the search to ten paths per ending position and 80 top sequences, use the fitting level-specific anchor gaps, and penalize ignoring strong measured L5-region support. Keep the S1 edge, bidirectional relative verification and five-level constraint fixed. C3 combines C1 and C2.
- C4 adds selective propagation. Keep original sequence members. For remaining clusters, require compatibility with the proposed position. Weak one-family positions under uncertain absolute starts are also excluded. The best-estimate layer can use the strongest available hypothesis with explicit ambiguity. Cluster memberships stay unchanged.
- Primary C1–C4 and feature controls all use V13.2's 0.25 margin. Retain the 0.55 calibrated alternative as a separate map. Select only using R2 on s0885, s0915, s0928 and s1206. The advancement rule requires the engineering gates, both structure measures preserved, at most 4% damage to previously correct calibration labels and a gain in overall accuracy or the worst anatomy. Thresholds and case roles are in the sealed protocol.

### 3.2 Setup

```bash
sbatch --job-name=sg-v133-benchmark hpg/jobs/stage1_landmark_v133_benchmark.sbatch "$project" "$out"
```

Calibration retained B0. The best new diagnostic setting was C2 at 0.55. All four leave-one-calibration-anatomy-out choices retained B0 and selected the same diagnostic setting. C2 tied at both margins on the reported calibration counts, with the ranking deterministically preferring the larger margin. The retrospective diagnostic reveals sensitivity that the four calibration cases do not distinguish.

| R2 calibration | Correct / assigned / qualified targets | Numbered strict | Numbered at 75% | L5 |
| --- | ---: | ---: | ---: | ---: |
| B0 | 5,997 / 6,046 / 6,268 | 82/84 | 78/84 | 4/4 |
| C1 · 0.25 | 5,601 / 5,649 / 6,268 | 75/84 | 71/84 | 4/4 |
| C2 · 0.25 | 5,966 / 6,015 / 6,268 | 80/84 | 76/84 | 4/4 |
| C3 · 0.25 | 5,601 / 5,649 / 6,268 | 75/84 | 71/84 | 4/4 |
| C4 · 0.25 | 5,601 / 5,649 / 6,268 | 75/84 | 71/84 | 4/4 |
| C2 · 0.55 | 5,966 / 6,015 / 6,268 | 80/84 | 76/84 | 4/4 |

The 0.25 controlled comparisons and separately identified calibrated map were frozen before opening new retrospective outcomes. An initial run was stopped at actor serialization to keep the primary comparison at the archival margin. The same calibration decision was reproduced and the earlier selection receipt retained.

### 3.3 Results

**No new R2 arm met all four requirements.** Stronger 3D compatibility filtered adjacent-level errors without preserving sufficient whole-chain performance across cases.

| Frozen input | Numbering method | Target correct / assigned | Strict numbered | Numbered at 75% | L5 | Shifted / informative |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| A0 | Anchor | 7,804/9,677 | 128/239 | 120/239 | 9/12 | 1/10 |
| A0 | B3 | 6,682/8,149 | 109/239 | 96/239 | 8/12 | 1/10 |
| A0 | B0 | 7,867/9,555 | 128/239 | 114/239 | 9/12 | 1/10 |
| A0 | C1 | 11,265/12,314 | 181/239 | 167/239 | 11/12 | 1/12 |
| A0 | C2 | 9,250/10,145 | 148/239 | 133/239 | 10/12 | 0/10 |
| A0 | C3 | 11,251/12,314 | 181/239 | 167/239 | 11/12 | 1/12 |
| A0 | C4 | 11,251/12,314 | 181/239 | 167/239 | 11/12 | 1/12 |
| A0 | C2/calibrated | 7,751/8,587 | 126/239 | 112/239 | 9/12 | 0/9 |
| A0 | C4/best | 11,361/12,581 | 182/239 | 167/239 | 11/12 | 1/12 |
| J0 | Anchor | 8,904/9,899 | 139/239 | 129/239 | 8/12 | 0/9 |
| J0 | B3 | 8,569/10,995 | 144/239 | 135/239 | 8/12 | 1/12 |
| J0 | B0 | 9,727/12,260 | 162/239 | 150/239 | 8/12 | 1/12 |
| J0 | C1 | 9,766/12,526 | 163/239 | 151/239 | 8/12 | 1/12 |
| J0 | C2 | 9,722/10,675 | 162/239 | 150/239 | 8/12 | 0/11 |
| J0 | C3 | 9,766/12,494 | 163/239 | 151/239 | 8/12 | 1/12 |
| J0 | C4 | 9,766/12,494 | 163/239 | 151/239 | 8/12 | 1/12 |
| J0 | C2/calibrated | 9,550/10,101 | 160/239 | 148/239 | 8/12 | 0/11 |
| J0 | C4/best | 9,773/12,553 | 163/239 | 151/239 | 8/12 | 1/12 |
| JH | Anchor | 9,656/10,659 | 155/239 | 150/239 | 9/12 | 1/9 |
| JH | B3 | 8,500/9,864 | 143/239 | 136/239 | 9/12 | 2/11 |
| JH | B0 | 9,498/11,423 | 159/239 | 150/239 | 9/12 | 2/11 |
| JH | C1 | 10,081/12,517 | 166/239 | 156/239 | 10/12 | 2/12 |
| JH | C2 | 10,279/12,272 | 171/239 | 161/239 | 10/12 | 2/12 |
| JH | C3 | 10,068/12,502 | 166/239 | 156/239 | 10/12 | 2/12 |
| JH | C4 | 10,068/12,502 | 166/239 | 156/239 | 10/12 | 2/12 |
| JH | C2/calibrated | 8,770/10,631 | 145/239 | 141/239 | 8/12 | 2/10 |
| JH | C4/best | 10,387/12,960 | 168/239 | 158/239 | 10/12 | 2/12 |
| R2 | Anchor | 7,650/8,534 | 132/239 | 120/239 | 7/12 | 0/8 |
| R2 | B3 | 8,614/10,457 | 144/239 | 134/239 | 8/12 | 1/12 |
| R2 | B0 | 9,830/12,294 | 166/239 | 152/239 | 8/12 | 1/12 |
| R2 | C1 | 8,425/10,643 | 145/239 | 136/239 | 7/12 | 2/11 |
| R2 | C2 | 9,826/11,083 | 166/239 | 152/239 | 8/12 | 0/11 |
| R2 | C3 | 9,817/11,079 | 167/239 | 158/239 | 8/12 | 1/11 |
| R2 | C4 | 9,817/11,079 | 167/239 | 158/239 | 8/12 | 1/11 |
| R2 | C2/calibrated | 8,494/9,572 | 145/239 | 132/239 | 7/12 | 0/10 |
| R2 | C4/best | 10,573/12,393 | 178/239 | 168/239 | 8/12 | 1/12 |

| R2 association ablation | Correct / assigned target points | Candidate same pairs | Selected same / adjacent pairs |
| --- | ---: | ---: | ---: |
| B0 | 9,830/12,294 | 355/523 | 300 / 18 |
| C1/longitudinal | 8,503/9,333 | 386/523 | 266 / 15 |
| C1/lateral | 8,879/10,802 | 375/523 | 291 / 16 |
| C1/3d | 8,506/10,747 | 375/523 | 296 / 7 |
| C1/extent | 8,425/10,643 | 375/523 | 296 / 7 |
| C1/neighbor | 8,373/10,588 | 375/523 | 289 / 9 |

| R2 severity | Worst | Median | Below 20% | Below 50% | Below 80% | Assigned-only below 50% |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| B0 | 0.3% | 90.8% | 2/12 | 2/12 | 5/12 | 2/12 |
| C1 | 0.0% | 90.1% | 4/12 | 5/12 | 5/12 | 3/12 |
| C2 | 0.0% | 90.8% | 2/12 | 2/12 | 5/12 | 1/12 |
| C3 | 0.0% | 93.3% | 3/12 | 4/12 | 4/12 | 2/12 |
| C4 | 0.0% | 93.3% | 3/12 | 4/12 | 4/12 | 2/12 |
| C2/calibrated | 0.0% | 78.1% | 3/12 | 3/12 | 6/12 | 1/12 |
| C4/best | 0.5% | 94.8% | 2/12 | 2/12 | 4/12 | 2/12 |

| R2 anatomy | B0 correct / assigned | C2 calibrated correct / assigned | C4 correct / assigned | Target points | C4 strict |
| --- | ---: | ---: | ---: | ---: | ---: |
| s0344 | 4/1,211 | 0/0 | 1,430/1,449 | 1,462 | 23/23 |
| s0727 | 443/488 | 443/488 | 363/385 | 765 | 11/17 |
| s0912 | 1,246/1,247 | 0/0 | 1,246/1,247 | 1,310 | 20/21 |
| s0963 | 919/924 | 919/924 | 919/924 | 1,056 | 19/20 |
| s0965 | 905/906 | 905/906 | 905/906 | 942 | 22/22 |
| s1233 | 775/1,144 | 775/1,144 | 170/596 | 1,443 | 2/23 |
| s1287 | 870/890 | 870/890 | 872/892 | 904 | 15/17 |
| s1372 | 84/812 | 3/553 | 6/757 | 1,168 | 0/19 |
| s1383 | 1,635/1,647 | 1,635/1,647 | 1,635/1,646 | 1,715 | 20/21 |
| s1387 | 1,335/1,340 | 1,330/1,335 | 1,291/1,296 | 1,412 | 17/20 |
| s1395 | 634/704 | 634/704 | 0/0 | 916 | 0/17 |
| s1404 | 980/981 | 980/981 | 980/981 | 990 | 18/19 |

| R2 C4 qualified target level | Correct | Assigned | Total |
| --- | ---: | ---: | ---: |
| L1 | 1,022 | 1,416 | 1,622 |
| L2 | 2,073 | 2,515 | 2,960 |
| L3 | 2,497 | 2,818 | 3,611 |
| L4 | 1,995 | 2,088 | 2,838 |
| L5 | 2,230 | 2,242 | 3,052 |

### 3.4 Reading it

- On R2, C1 increased same-level pair candidate availability from 355/523 to 375/523. Among selected qualified pairs it reduced adjacent-level links from 18 to seven and increased precision from 94.3% to 97.7%. Same-level recall fell from 57.4% to 56.6%. Correct selected-pair classification increased from 1,239/1,480 to 1,246/1,480. Mixed selected groups fell from five to three. The 375 candidate pairs survived somewhere in the retained relative paths. This does not imply that a single compatible full chain survived.
- Lateral augmentation gave the highest R2 label count among the 3D-family C1 feature settings, 8,879 correct. Full 3D gave 8,506, extent 8,425 and neighboring support 8,373. All were below B0's 9,830. Feature effects depended on the frozen representation. A0/C1 reached 11,265/14,083, two correct points below the 80% target, while meeting the assigned-only, L5 and shift targets.
- At the shared margin, C2 preserved 9,826 of B0's 9,830 correct R2 labels. Its only change in correct counts was losing four correct labels on s0344 when it abstained on all 1,211 formerly assigned points there. Its zero-shift rate reflects a reduced informative denominator. The calibrated option also lost 1,336 formerly correct R2 assignments across the cohort.
- C3/C4 reversed the s0344 global error and recovered all 23 strict instances. On s1372 it reduced correctness from 84 to six and on s1233 from 775 to 170. It recovered 1,606/4,073 target points over the three cases versus 863/4,073 for B0. Over the other nine, it correctly labeled 8,211/10,010 versus 8,967/10,010. Those nine remain inside the primary benchmark.
- R2/C4 preserved 8,380 previously correct points, damaged 1,450, corrected 1,207 earlier incorrect assignments and rescued 230 previously unassigned points. It added 208 wrong assignments from unassigned observations and had 1,215 more unassigned points overall. R2 C3 and C4 had identical qualified-point assignment transitions. The additional selective propagation policy had no observable effect on this R2 benchmark.
- R2/C4 relative ordering was 1,426/1,616 versus 1,352/1,616 for B0, and same-vertebra association was 302/333 versus 292/333. Correct first represented identity stayed 8/12. Exact observed chains increased from 7/12 to 8/12. Better relative association coexisted with a new s1233 shift.
- R2/C4 points with correct part and level numbered 9,758/14,083. Correct part, strict-matched instance and level held on 9,454/14,083. Strict numbered recovery was TP 81/112, SAP 49/72 and SP 37/55. At 75% it was 77/112, 47/72 and 34/55. Among frozen matches it numbered 167/217 strict and 158/200 at 75%. The historical owner metric reached 22,324/48,624. Of 1,262 wrong assigned target points, 860 were off by one and 402 by more.
- R2/C4 versus B0 paired anatomy-macro target accuracy changed by −2.8 points, with a 95% interval from −21.9 to +20.1. The aggregate −13 correct points conceals divergent cases. A0/C4 best-estimate passed all four thresholds only in the development-exposed ablation. It remains an exploratory result outside the frozen selection.

### 3.5 Files

| File | Contents |
| --- | --- |
| `calibration.json`, `selection.json`, `selection_before_margin_matching.json` | Calibration, leave-one-case-out ranking, preserved decision and frozen configurations |
| `actor_freeze.json`, `actor/s*.json` | Actor-only labels, group and edge alternatives and geometry |
| `retrospective.json`, `levels_per_anatomy.csv` | Primary, ablation, pair, preservation and case-level metrics |

## 4. Remaining errors, Oracles and perturbations

**Criterion.** Report how much the frozen geometry can support with correct associations and starts. Measure actual label stability under missing evidence, inconsistent tracks and descriptor perturbations.

### 4.1 Method

The calibrated candidate receives separate reference anchor, start, anonymous reference-membership and relative-group interventions, and combined variants. A compatibility-only Oracle changes the pair admissibility decision when both memberships have qualified owners. It retains ordinary measured group rewards for surviving proposals. Where the candidate uses the legacy grouping, the compatibility Oracle is paired with an otherwise matched C3 control. Perfect labeling uses a majority qualified target level per frozen cluster.

Perturb measured fitting and calibration descriptors for missing tracks and end positions, duplicate and existing out-of-scope clusters, incorrect family, ambiguous side, lateral/posterior/longitudinal displacement, variable spacing and anchor displacement. Use fitting J0 and calibration R2. The descriptor perturbations add no measured XYZ.

### 4.2 Setup

```bash
sbatch "${opts[@]}" "$cpu" "$runtime" -m workflows.multi_anatomy.stage1_landmark_v133_robustness "$root" "$out"
```

### 4.3 Results

**The frozen-membership ceiling remains high.** The calibrated candidate uses C2 at 0.55. All Oracle scores below are evaluator-only.

| R2 offline setting | Target correct / qualified | Numbered strict | Numbered at 75% |
| --- | ---: | ---: | ---: |
| A | 9,919/14,083 | 171/239 | 157/239 |
| Start | 11,501/14,083 | 195/239 | 181/239 |
| C | 11,082/14,083 | 190/239 | 190/239 |
| Relative | 11,622/14,083 | 198/239 | 184/239 |
| A+Relative | 11,626/14,083 | 198/239 | 184/239 |
| Start+Relative | 11,911/14,083 | 198/239 | 190/239 |
| Compatibility control | 8,281/14,083 | 143/239 | 134/239 |
| Compatibility | 9,576/14,083 | 163/239 | 151/239 |
| Perfect | 13,241/14,083 | 217/239 | 200/239 |

Development robustness used job `54584850`. Changes apply to previously numbered measured descriptors still considered after removal. Cases without a comparable baseline remain outside the informative denominator.

| C4 perturbation | Informative anatomies | Changed retained labels | Lost labels | Complete shifts | Collapses |
| --- | ---: | ---: | ---: | ---: | ---: |
| Remove one track | 20 | 9 | 37 | 0 | 1 |
| Remove multiple tracks | 20 | 0 | 18 | 0 | 1 |
| Remove all tracks at an internal position | 20 | 18 | 21 | 0 | 0 |
| Remove first-position observations | 20 | 141 | 30 | 4 | 1 |
| Remove cranial observations | 20 | 13 | 47 | 1 | 1 |
| Remove a correlated majority | 20 | 15 | 47 | 0 | 0 |
| Add a duplicate descriptor | 20 | 0 | 0 | 0 | 0 |
| Restore existing caudal outlier | 20 | 0 | 3 | 0 | 0 |
| Restore existing cranial outlier | 15 | 0 | 13 | 0 | 0 |
| Incorrect family descriptor | 20 | 0 | 22 | 0 | 0 |
| Ambiguous side | 20 | 0 | 5 | 0 | 0 |
| Longitudinal displacement | 20 | 0 | 8 | 0 | 0 |
| Lateral displacement | 20 | 0 | 0 | 0 | 0 |
| Posterior displacement | 20 | 0 | 1 | 0 | 0 |
| Variable local spacing | 20 | 8 | 36 | 0 | 0 |
| Sacrum +4 mm | 20 | 20 | 20 | 0 | 1 |
| Sacrum −4 mm | 20 | 13 | 4 | 0 | 0 |
| Sacrum −28.8 mm | 20 | 347 | 98 | 0 | 1 |

The calibrated C2 alternative had eighteen informative baseline cases. Losing the first position shifted three complete retained sequences and collapsed one. Removing an internal position changed 15 surviving cluster labels and lost 33. A one-spacing caudal edge displacement changed 302 surviving cluster labels. The full per-anatomy records also include ±8 mm edges and both profile options.

### 4.4 Reading it

- The matched C3 control at the diagnostic margin recovered 8,281 points. Changing only the admission of qualified pair relationships raised it by 1,295 points to 9,576 with actor-style candidate rewards. s1233 rose from 67 to 1,272 in that comparison. s0344 remained at zero and s1372 remained at three. Correct edge and correct relative grouping have partially overlapping effects.
- Perfect frozen-cluster levels reach 13,241/14,083 (94.0%) and 217/239 strict. R2/C4 is 3,424 points and 50 strict structures below this ceiling. At s1372, perfect reaches 1,051/1,168 and 15/19 even though the new actor still fails. This supports improving identification of observed evidence before adding generic clustering training.
- s0344 demonstrates that a plausible measured anchor can favor the wrong absolute identity. s1372 shows loss of an unmixed candidate. s1233 exposes a ranking error among available candidates. The three mechanisms require separate checks.

### 4.5 Files

| File | Contents |
| --- | --- |
| `evaluator_oracles.json` | Matched offline interventions and actor geometry links |
| `robustness.json` | Development-only perturbations and exact assignment changes |

## 5. Exact review and research decision

**Criterion.** Export the preserved measured XYZ, indices and memberships for the four calibration and twelve retrospective anatomies. Verify actor, evaluator and dedicated case pages in native Chromium WebGL.

### 5.1 Method

Reuse indexed measured views and add track hypotheses, selectable accepted and rejected 3D edges, pair costs, group evidence and alternative starts. The evaluator-only failure pages compare original clusters, V13.2 labels, V13.3 integrated labels, Oracle Start, Oracle Relative and qualified reference levels, with the replay-derived confusion matrices.

### 5.2 Setup

```bash
sbatch --job-name=sg-v133-review hpg/jobs/stage1_landmark_v133_review.sbatch "$project" "$out"
sbatch "${opts[@]}" "$cpu" "$runtime" -m experiments.multi_anatomy.stage1_model_b_v13_3.package_review "$out"
```

### 5.3 Results

**All measured exports and native-browser verification passed.** The review contains 210,962 measured vertices, 1,728 verified NPZ, CSV and PLY outputs and 56 selectable views per anatomy. All 275 landmark regression tests passed.

Native Chromium WebGL verified both separate roles on calibration s0885, successful control s1404 and failure cases s0344, s1372 and s1233. It checked indexed loading, exact coordinates and indices, interactive rotation, pan, zoom, group and edge inspection and calibrated-map selection. Each dedicated six-way page passed native rendering and synchronized rotation. Render and first browser receipts came from `54585362`. The final s1233 receipt came from browser-only job `54585982` on the same sealed HTML.

### 5.4 Reading it

- Retain V13.2 R2/B4 under the locked decision. C4 is useful for failure analysis, and the retrospective A0 best-estimate result warrants independent review if selected in a future approved protocol.
- Existing frozen memberships support most measured target points under the offline ceiling. The experiment establishes a numbering and association bottleneck and no specific need for additional clustering training.
- Acceptance requires an independently confirmed and preregistered choice that controls catastrophic starts and preserves accurate cases, plus research-owner approval. These anatomies were previously development-exposed.
- Phase 1 remains open. Phase 2 is outside scope. Clinical validation is `NOT_ESTABLISHED`.

### 5.5 Files

| File | Contents |
| --- | --- |
| `review/actor/index_actor.html`, `review/evaluator/index.html` | Physically separate measured review pages |
| `review/maps/` | Exact-index NPZ, CSV and PLY maps |
| `review/review_manifest.json`, `review/browser_*.json` | Output and native WebGL verification |
| `MODEL_B_V13_3_REVIEW.zip`, `.zip.sha256` | Checksummed review archive |

```powershell
scp "vinhnguyen1@hpg.rc.ufl.edu:/blue/lampotan/share/vinhnguyen1/cssalt-sonogym/artifacts/stage1-model-b-v13-3-20261207/MODEL_B_V13_3_REVIEW.zip" "$env:USERPROFILE\Downloads\MODEL_B_V13_3_REVIEW.zip"
```
