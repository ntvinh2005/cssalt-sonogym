# Phase 1 Model B V13.9

V13.9 isolates the contribution of additive hard views from increased optimizer updates in two matched joint anatomical trainings. It evaluates the new neural predictions with the archived G0 decoder, frozen R2 graph and measured-only S2 numbering.

**J-Long-R2/S2 has the highest D28 point accuracy among new configurations at 30,095/34,023 (88.5%). The locked retention decision is R2/G0.** The strongest J-Mixed configuration, J-Mixed/S2, reaches 27,881/34,023 (81.9%). It damages 2,924 previously correct R2/G0 labels out of 28,358 (10.3%).

## 1. Match the upstream training

`stage1_landmark_v139_train` audits the archived observations and runs the two new joint training schedules.

**Criterion.** Preserve the original 576 D16 updates and append 90 slots with the same parent order, initialization, objective and optimization in both runs.

### 1.1 Method

The 16 original observations contain 199,498 measured points. The V12 admission manifest includes five hard views with 17,733 measured points. The admitted parents are s0519, s0703, s0812, s1364 and s1374. Each contributes one hard view. The previously acquired s0513 view lacked the required qualified measurements and stayed outside training.

| Observations | Parent anatomies | Views | Qualified TP · SAP · SP · Sacrum semantic points | Qualified TP · SAP · SP · Sacrum instance points |
| --- | --- | --- | --- | --- |
| Original | 16 | 16 | 8,406 · 2,613 · 7,309 · 45,790 | 8,406 · 2,613 · 7,309 · 0 |
| Hard | 5 of the same 16 | 5 | 395 · 371 · 2,044 · 1,008 | 395 · 371 · 2,044 · 0 |

J-Hard replaced five original views on each even epoch. J-Mixed retains every original observation and appends the matching hard view immediately after a parent on each even epoch. J-Long fills these same extra slots with the parent observation. The actual traces agree on all 666 epoch, parent and role entries. Gradient balancing on the common original observations gives an instance coefficient of 4.0 in both new arms. The verified J0, J-Control and J-Hard receipts also record 4.0. J0 and J-Control share the original input hashes and schedule. Their archived tensors have a maximum absolute difference of 0.01916. The J0 control below uses its own sealed predictions.

The joint objective adds semantic loss to four times the archived pull, push, regularization and hard-pair instance loss. AdamW uses semantic learning rate 0.0003, instance learning rate 0.0005 and weight decay 0.0001. The original feature dropout, center jitter and sampled keep masks are preserved.

### 1.2 Setup

| Item | Value |
| --- | --- |
| Base commit | `01153cd0e1a933c816d0a3485cd11af67edfdcbe` |
| Training inputs | `stage1-model-b-v12-20261207/with-target/joint/JH` under the HiPerGator artifact root |
| Admission | `stage1-model-b-v12-20261207/with-target/D16-Hard.json` |
| Frozen initialization | `stage1-model-b-v11-1-20261207/split.json` R2 and M1 entries |
| Seed and epochs | 61 and 36 |
| Training jobs | `54676019_0` and `54676019_1`, one L4 and two CPUs each on `anest-dept` |
| Framework | Archived SonoGym runtime with Python 3.10.22 and PyTorch 2.5.1+cu121 |
| Reproduction | [Entry points and resolved commands](../../experiments/multi_anatomy/stage1_model_b_v13_9/REPRODUCE.md) |

### 1.3 Results

**Verdict: matched training completed.**

| New checkpoint | Updates per module | Measured forward point exposures | Qualified semantic exposures | Sampled instance exposures | Runtime | Peak CUDA allocated |
| --- | --- | --- | --- | --- | --- | --- |
| J-Long | 666 | 8,422,740 | 2,686,122 | 722,550 | 58.0 s | 2.60 GiB |
| J-Mixed | 666 | 7,501,122 | 2,376,972 | 653,424 | 54.4 s | 2.61 GiB |

Both started at an epoch-1 mean joint loss of 0.34144. The final training losses are 0.03771 for J-Long and 0.05946 for J-Mixed on their own observations.

| Checkpoint | SHA-256 |
| --- | --- |
| J-Long | `98589a0bfdf64c3c02cf90f60403def461c7136d28a104c05b1f25c30ea8fe24` |
| J-Mixed | `9262c10469de4a45411125c7bbd837c2aa3b5ef6b611ceb8c0f1a3141b44d2e4` |

### 1.4 Reading it

- The hard views add observations from existing parents. They contribute no independent anatomy identities.
- Equal optimizer steps leave different measured point exposures because the hard views contain fewer points than their paired original clouds.
- Scientific attribution uses held anatomy metrics from the matched arms. The training loss curves have different observation mixtures.

### 1.5 Files

| File | Contents |
| --- | --- |
| `training_audit.json` | Verified base checkpoints, initialization and observation hashes |
| `models/*/J1/training.json`, `updates.json` | Checkpoint hashes, loss terms, gradient norms and exact observation traces |
| `loss.csv`, `loss_curves.png` | Training curves |

## 2. Measure structure, semantic and Sacrum changes

`stage1_landmark_v139_run predict` scores the four new neural and graph combinations while reusing the archived J0, JH, R2 and JH-R2 actors.

**Criterion.** Compare J-Mixed with J-Long under the same G0 and frozen R2 policies. Measure whether P/R/F1, structure recovery and valid measured Sacrum evidence improve jointly.

### 2.1 Method

Cache each new semantic prediction and embedding once per measured cloud. Apply the exact V12 R2 head and V11.2 graph partition to those arrays. Verify the decoder foreground, protected Sacrum and Other masks, and original measured geometry. Measure semantic correctness, qualified structural matches and Perfect Oracle membership on the fixed evaluator masks. Record raw and S1-corrected anchor edge errors and measured support across the original threshold profiles.

### 2.2 Setup

| Item | Value |
| --- | --- |
| Decoder | V9.1 G0, checked against the original V11.1 split |
| Graph | Targeted V12 `heads/hard.npz` with the V11.2 graph and partition settings |
| Evaluation cohorts | D28, four calibration and twelve retrospective anatomies |
| Resource | Four CPU workers on `anest-dept-b` |
| Historical timing | Graph and numbering results follow the measured D28 decision seal |

### 2.3 Results

**Verdict: additive hard views improve strict and high-coverage clustering on D28.** Relative to J-Long, J-Mixed gains nine strict matches with G0 and two with frozen R2. Relative to replacement-based JH, J-Mixed gains six strict and 16 high-coverage matches before graph refinement. The mixed model has a lower point-level Perfect Oracle than J-Long in both graph settings.

| Representation | Strict / 526 | At 75% / 526 | Perfect Oracle points / 34,023 |
| --- | ---: | ---: | ---: |
| J0 | 506 | 489 | 33,206 |
| R2 | 511 | 491 | 33,254 |
| JH | 510 | 480 | 33,300 |
| JH-R2 | 514 | 487 | 33,365 |
| J-Long | 507 | 491 | 33,509 |
| J-Long-R2 | 516 | 495 | 33,577 |
| J-Mixed | 516 | 496 | 33,338 |
| J-Mixed-R2 | 518 | 498 | 33,413 |

With G0, J-Mixed has F1 of 98.0% for TP, 89.8% for SAP, 96.8% for SP and 99.2% for Sacrum. J-Long has 98.2%, 89.6%, 96.9% and 99.1%, respectively. The paired results show small classwise changes without a consistent semantic gain. J-Mixed has lower SAP F1 than JH at 91.1%. Measured Sacrum anchors are valid on all 28 D28 anatomies for J-Long and on 27 for J-Mixed. The missing mixed anchor is on s1379. Adding R2 preserves each parent's measured Sacrum support exactly.

The fold-fitted S1 correction reduces mean absolute edge error from 22.03 to 9.18 mm for J-Mixed and from 21.55 to 9.07 mm for J-Long among anatomies with valid actor and reference edges.

### 2.4 Reading it

- The graph cannot add new Sacrum evidence because those measured labels and probabilities are protected.
- D16 contributed to original neural fitting. D12-Graph contributes no new neural training and has prior graph-development exposure.

### 2.5 Files

| File | Contents |
| --- | --- |
| `<representation>/graph/*/prediction.npz` | Measured outputs with exact coordinates and indices |
| `<representation>/graph/*/actor.json` | Semantic protection, graph operations and checkpoint provenance |
| `<representation>/graph/*/evaluation.json`, `perfect.npz` | Evaluator scores and exact membership Oracle |

## 3. Test the unified numbering representation

`stage1_landmark_v139_run fold` fits the retained V13.5-A measured-only S2 model using the original D28 splits.

**Criterion.** Increase D28 micro and macro accuracy over R2/G0, preserve its strict and 75%-coverage numbered structures and at least 99% of its correct labels, and meet the four engineering targets.

### 3.1 Method

Use 21 outer fitting parents and seven held parents per fold. Recompute per-representation anatomical priors and the raw-score scale from fitting anatomy. Preserve the same S2 coefficients' fit procedure, V13.5-A candidate generator and cautious propagation. The archived three 14/7 inner splits choose from zero, 0.25 and 0.75 times the raw-score gap. Compare J-Mixed directly with its J-Long control under each graph setting. The fixed anatomical Oracle chooses R2/G0 or JH/G0 independently for each measured anatomy in the evaluator. It does not train a selector.

After D28 selection, fit the historical numbering priors on D28 and score the earlier four calibration and twelve retrospective anatomies. Historical JH/G0 is the previously verified averaged-head diagnostic. An exact matched J0/S2 numbering run was outside this targeted comparison. Archived J0 still supplies an anatomical control.

### 3.2 Setup

| Item | Value |
| --- | --- |
| CPU evaluation | `54677104`, 11 min 12 s with four CPUs, including D28, historical numbering and review exports. Resumes D28 actors sealed by `54676331` |
| Numbering targets | Overall ≥80%, assigned-only ≥90%, L5 ≥80%, systematic shifts ≤10% |
| Preservation | Exact original-vertex intersection with the retained baseline |
| Uncertainty | 10,000 paired anatomy-bootstrap draws, seed 6139 |
| Report inputs | `selection.json`, `results.json`, `per_anatomy.csv` |

### 3.3 Results

**Verdict: retain R2/G0.** Graph refinement adds 110 correct points to J-Long on D28 and removes 1,751 from J-Mixed.

| D28 method | Correct / qualified | Correct / assigned | Strict · 75% | L5 starts | Shifts | Previously correct R2 labels damaged |
| --- | --- | --- | --- | --- | --- | --- |
| R2/G0 | 28,358/34,023 (83.3%) | 28,358/31,083 (91.2%) | 443/526 · 427/526 | 23/28 | 3/27 | — |
| R2/S2 | 28,140/34,023 (82.7%) | 28,140/30,848 (91.2%) | 439/526 · 423/526 | 22/28 | 3/27 | — |
| JH/S2 | 27,038/34,023 (79.5%) | 27,038/31,587 (85.6%) | 433/526 · 409/526 | 23/28 | 3/28 | — |
| JH-R2/S2 | 27,540/34,023 (80.9%) | 27,540/31,371 (87.8%) | 439/526 · 419/526 | 25/28 | 3/28 | — |
| J-Long/S2 | 29,985/34,023 (88.1%) | 29,985/31,811 (94.3%) | 465/526 · 453/526 | 25/28 | 2/28 | 904 |
| J-Long-R2/S2 | 30,095/34,023 (88.5%) | 30,095/32,115 (93.7%) | 474/526 · 458/526 | 25/28 | 2/28 | 817 |
| J-Mixed/S2 | 27,881/34,023 (81.9%) | 27,881/29,827 (93.5%) | 452/526 · 437/526 | 25/28 | 2/27 | 2,924 |
| J-Mixed-R2/S2 | 26,130/34,023 (76.8%) | 26,130/29,903 (87.4%) | 428/526 · 414/526 | 25/28 | 3/27 | 4,662 |

J-Mixed/S2 minus J-Long/S2 is -6.18 pp, paired anatomy 95% interval -17.67 to +0.77 pp. J-Mixed-R2/S2 minus J-Long-R2/S2 is -11.65 pp, paired anatomy 95% interval -25.96 to -0.29 pp.

The evaluator-only existing two-representation Oracle reaches 30,551/34,023 (89.8%). J-Mixed/S2 is 2,670 correct points below it, and J-Long-R2/S2 is 456 below it. For J-Mixed/S2, the Perfect Oracle is 33,338 points, the raw and propagated Candidate-Pool Oracles reach 28,970 and 29,214, and raw ranking regret is 1,435 points.

| Retrospective method | Correct / qualified | Correct / assigned | Strict · 75% | L5 starts | Shifts | Previously correct R2 labels damaged |
| --- | --- | --- | --- | --- | --- | --- |
| R2/G0 | 11,633/14,083 (82.6%) | 11,633/13,107 (88.8%) | 195/239 · 181/239 | 9/12 | 0/12 | — |
| J-Long/S2 | 11,609/14,083 (82.4%) | 11,609/12,990 (89.4%) | 189/239 · 182/239 | 11/12 | 0/12 | 432 |
| J-Long-R2/S2 | 10,986/14,083 (78.0%) | 10,986/12,830 (85.6%) | 178/239 · 171/239 | 11/12 | 2/12 | 1,060 |
| J-Mixed/S2 | 11,329/14,083 (80.4%) | 11,329/12,611 (89.8%) | 185/239 · 178/239 | 11/12 | 0/12 | 671 |
| J-Mixed-R2/S2 | 10,788/14,083 (76.6%) | 10,788/12,677 (85.1%) | 182/239 · 172/239 | 10/12 | 1/12 | 1,156 |

The four historical calibration anatomies yield 6,014/6,268 (95.9%) for R2/G0, 5,928/6,268 (94.6%) for J-Long/S2, 5,916/6,268 (94.4%) for J-Long-R2/S2, 5,948/6,268 (94.9%) for J-Mixed/S2, 5,945/6,268 (94.8%) for J-Mixed-R2/S2.

| Anatomy | Qualified | R2/G0 | JH/G0 | J-Long/S2 | J-Long-R2/S2 | J-Mixed/S2 | J-Mixed-R2/S2 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| s0344 | 1462 | 1430 | 1419 | 1437 | 1433 | 1355 | 1424 |
| s0703 | 1575 | 1531 | 795 | 1468 | 1463 | 1338 | 1337 |
| s0720 | 783 | 511 | 768 | 766 | 766 | 633 | 213 |
| s1029 | 561 | 0 | 548 | 543 | 543 | 550 | 550 |
| s1123 | 1125 | 0 | 0 | 0 | 0 | 0 | 0 |
| s1233 | 1443 | 878 | 854 | 770 | 620 | 668 | 747 |
| s1372 | 1168 | 86 | 69 | 104 | 225 | 8 | 107 |
| s1373 | 1358 | 0 | 1293 | 1301 | 1302 | 1282 | 1284 |
| s1379 | 1916 | 1827 | 1 | 1858 | 1863 | 0 | 0 |
| s1391 | 885 | 0 | 0 | 0 | 0 | 125 | 82 |

### 3.4 Reading it

- **s1029 and s1373.** J-Mixed with G0 labels 550/561 and 1,282/1,358 points correctly. J-Long with G0 also recovers both cases at 543 and 1,301. The result on s1373 coincides with valid measured Sacrum support in both new checkpoints.
- **s1379.** J-Mixed yields zero correctly numbered points with either decoder policy. Its unchanged cluster memberships within each policy permit 1,886/1,916 correct points under the Perfect Oracle. The actor rejects the measured Sacrum anchor for inconsistent support profiles and emits no numbering candidates. J-Long-R2 has a valid anchor and reaches 1,863/1,916.
- **s0720 and s0703.** J-Mixed-R2 on s0720 selects a raw candidate correct at 213 points despite an available candidate correct at 661. J-Mixed and J-Mixed-R2 both lag J-Long on s0703. The unrefined mixed pool reaches 1,524 on s0703, with 1,338 correct after ranking and emission. Its refined pool reaches 1,337. Ranking and candidate availability contribute at different steps.
- **s1123 and s1391.** s1123 keeps a numerically valid but displaced measured Sacrum edge. The raw edge error is between +136 and +138 mm in the new checkpoints. No candidate labels a qualified point correctly, despite Perfect Oracles above 1,100/1,125. On s1391, the raw J-Mixed pool can label 841/885 points correctly. Ranking selects a 43-correct map and the final output reaches 125. J-Long has an 884-correct candidate and emits zero correct points.
- On the original D16 fitting subset, mixed G0 labels 15,646/18,328 points correctly and long G0 labels 15,634. On D12-Graph, the same comparison is 12,235/15,695 versus 14,351. D12-Graph accounts for essentially the entire G0 deficit. The same direction holds after graph refinement, with 11,916 for mixed and 14,319 for long on D12-Graph.
- J-Mixed with G0 gains 843 correct points over replacement-based JH using matched S2 numbering. The 666-update parent-replay control gains 2,947. J-Long-R2 meets all four engineering targets, but damages 817/28,358 previously correct points (2.9%). Its improvement over R2/G0 is +5.11 pp with a paired 95% interval of −1.09 to +14.79 pp. None of the four new configurations meets the 1% preservation guard.
- Matched comparisons use S2. R2/G0 retains its S5-K50 history.
- The D28 comparison and historical outcomes retain prior development exposure. Independent confirmation remains outside the campaign.
- R2/H0 remains the scientific reference. Phase 1 is open and clinical validation is `NOT_ESTABLISHED`.

The first CPU evaluation stopped when the shared training source no longer matched the archived whole-file graph checksum. The replay verifies that the archived source passes its checksum and that every nontraining top-level node matches the current source. A second CPU attempt sealed the 112 D28 actors, then stopped at a missing NPZ reader import. Job `54677104` resumed those actors after the import fix. The review ZIP retains the failed logs and the final result receipts. All 318 Stage 1 landmark tests passed. The review validator checks the measured XYZ and exact vertex indices in ten actor and evaluator viewer pairs.

### 3.5 Files

| File | Contents |
| --- | --- |
| `selection.json` | D28 decision before historical scoring |
| `per_anatomy.csv`, `results.json` | Per-anatomy results, metrics and failure diagnostics |
| `review/actor/index_actor.html`, `review/evaluator/index.html` | Before-and-after measured numbered maps |
| `MODEL_B_V13_9_REVIEW.zip.sha256` | ZIP checksum |

[Per-anatomy comparison and supporting tables](PHASE1_MODEL_B_V13_9_PER_ANATOMY.md)
