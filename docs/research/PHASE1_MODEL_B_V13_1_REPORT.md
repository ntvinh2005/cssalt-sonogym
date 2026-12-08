# Model B V13.1 — Joint Sacral Anchoring and Vertebral Sequence Optimization

V13.1 labels the original measured lumbar instances with rules for the sacral edge and vertebral sequence. The comparison uses four frozen clustering inputs, sixteen fitting anatomies, four calibration anatomies, and twelve development-exposed retrospective anatomies.

## Result

**Bias correction materially improves vertebral numbering. The calibration-selected joint method fails the Phase 1 engineering targets on the development-exposed retrospective cohort.** Preserve the frozen clustering inputs for research and withhold an absolute-numbering freeze.

| Question | V13 baseline | V13.1 result | Verdict |
| --- | --- | --- | --- |
| Does bias correction improve J0/R2 Sacrum edges? | +22.1 mm median signed error, 1/12 within 10 mm | +2.4 mm signed error, 4.98 mm median absolute error, 10/12 within 10 mm | Improved |
| Does the locked J0 method number more structures? | J0/B0 20/239 strict | J0/B3-SAP 105/239 strict, 100/239 at 75% coverage | Improved, insufficient |
| How accurate are the locked target labels? | J0/B0 1,239/14,083 correct overall | 6,276/14,083 (44.6%) overall, 6,276/9,446 (66.4%) assigned-only | Below 80% and 90% targets |
| What performed best retrospectively? | V13 R2/B0 21/239 strict | JH/B1 155/239 strict, 150/239 at 75% coverage | Anchor-only comparator. No change to the calibration selection. |
| Could perfect labels on the frozen clusters reach the owner target? | 80% criterion | Best attainable 34,952/48,624 (71.9%) on JH | Structurally unreachable in this scope |

## 1. Frozen inputs and V13 reproduction

`workflows.multi_anatomy.stage1_landmark_v13_data baseline` repeats V8 matching from the sealed V12 actor maps. `stage1_landmark_v131_run seal_actors` also checks every regenerated B0 point-wise numbering field against the V13 C1 receipt.

**Criterion.** Reproduce the published V12 matching counts and V13 R2/C1 numbering using the original references, coordinates, indices, semantic probabilities and memberships.

### 1.1 Method

The four clustering inputs are A0 archived G0, J0 V11.1 J1-D16 with G0, JH V12 J-Hard with G0, and R2 V12 targeted-supervision graph refinement. R2 retains J0 semantic probabilities, decoder eligibility, Sacrum and Other masks. Its archived graph output includes measured changes among target classes. Source and actor hashes are verified before use.

The calibration anatomies are s0885, s0915, s0928 and s1206. The V10.1 graph-training cohort, protected reserved anatomies and unused confirmation sources are excluded. The retrospective results revisit the same twelve anatomies already opened by V11.1–V13.

### 1.2 Setup

| Item | Value |
| --- | --- |
| Base commit | `9140ab3da1f2814c2fc4853cb39475bae5d4daf0` |
| Fitting and calibration release | `artifacts/stage1-model-b-v10-1-20261207` |
| Retrospective acquisition and reference release | `artifacts/stage1-model-b-v11-1-20261207` |
| Clustering release | `artifacts/stage1-model-b-v12-20261207/with-target` |
| V13 baseline | `artifacts/stage1-model-b-v13-20261207` |
| Output | `artifacts/stage1-model-b-v13-1-20261207` |
| Source and clustering reconciliation jobs | `54557446`, `54557447` |

Run from the V13.1 checkout on HiPerGator.

```bash
project=/blue/lampotan/share/vinhnguyen1/cssalt-sonogym
runtime="$project-runtime"
artifacts="$project/artifacts"
out="$artifacts/stage1-model-b-v13-1-20261207"
cpu=hpg/jobs/multi_anatomy_stage1_cpu.sbatch
args=(--account=anest-dept --qos=anest-dept-b --cpus-per-task=2 --mem=10G --time=00:15:00)
sbatch "${args[@]}" "$cpu" "$runtime" -m workflows.multi_anatomy.stage1_landmark_v131_data "$artifacts" "$out"
sbatch "${args[@]}" "$cpu" "$runtime" -m workflows.multi_anatomy.stage1_landmark_v13_data baseline "$artifacts" "$out"
```

### 1.3 Results

**Frozen clustering reproduced.** Counts below come from the verified memberships with 85% reference purity. The previous V12 per-anatomy table sorted the retrospective arm columns independently of the header. The reconciled CSV, JSON and Markdown use explicit arm names and verify the per-anatomy and per-class sums.

| Input | Calibration strict | Calibration 75% coverage | Retrospective strict | Retrospective 75% coverage |
| --- | ---: | ---: | ---: | ---: |
| A0 | 78/84 | 69/84 | 196/239 | 179/239 |
| J0 | 83/84 | 77/84 | 213/239 | 197/239 |
| JH | 79/84 | 74/84 | 211/239 | 198/239 |
| R2 | 83/84 | 79/84 | 217/239 | 200/239 |

### 1.4 Reading it

- All sixteen calibration and retrospective anatomies have all four archived clustering inputs.
- JH fitting maps were regenerated from the sealed V12 checkpoint on the original full D16 clouds. R2 fitting memberships were unavailable. R2 uses the fitting J0 anchor statistic, which is supported by identical probabilities and Sacrum/Other masks on the calibration and retrospective maps.
- Model A, upstream checkpoints, measured clouds, cluster memberships and matching definitions remain frozen.

### 1.5 Files

| File | Contents |
| --- | --- |
| `source_manifest.json` and `fitting_actor.json` | Source hashes, partition members, existing V13 receipts and JH fitting checkpoint lineage |
| `v12_reconciled.csv`, `.json`, `.md` | Checked cohort, class and anatomy-level recovery counts |

## 2. Sacral anchoring and sequence hypotheses

`stage1_landmark_v131_anchor.py` derives actor-compatible sacral candidates. `stage1_landmark_v131_rules.py` compares ordered hypotheses and emits only consensus levels for measured clusters.

**Criterion.** Reduce absolute measured-edge error on fitting-side leave-one-anatomy-out checks and calibration. Assess measured edge error, starting identity, partial numbering and useful coverage separately.

### 2.1 Method

The original observed-edge statistic uses Sacrum probability and robust support profiles. In the cranial coordinate, a positive bias is an edge displaced toward the head. S1 subtracts the fitting median predicted-minus-reference bias. S2 subtracts the same bias from the reference-domain gap prior while retaining the predicted edge. Both interventions yield the same expected starting location. Calibration verifies identical B1 point maps when applying the two parameterizations separately.

The geometric estimator considers spatially connected, caudally sustained support with robust lateral width, posterior profile, probability and distinct lane evidence. It can offer two geometric edges plus the fitting-bias candidate. Actor-only costs penalize weak candidate support. The measured edge describes an observed surface boundary.

The candidate sequence enumerates five possible lumbar slots with missing observations allowed. TP and SAP hypotheses use only their own measured clusters during independent construction. Fitting medians give spacing and between-family offsets. Bilateral evidence can support one position while original instance IDs remain separate. Interquartile support and bounded penalties address broad clusters. SP supplies weighted corroboration and can support an interior position after agreement at two primary positions. Candidate lattices combine five fitting-centered spacing scales and supported observed positions. SP alone cannot propose the absolute lattice.

The joint score combines capped per-family support, cross-family alignment, missing-level and spacing costs, and sacral compatibility. A fixed null score and calibration-selected margin govern partial absolute assignment. Competing hypotheses can disagree about a local cluster or shift the whole chain. Only per-cluster consensus produces L1–L5. Alternative labels, relative position and reasons for abstention remain available.

### 2.2 Setup

| Settings | Values |
| --- | --- |
| Anatomical priors carried from V13 fitting | 28.84 mm median spacing, 38.46 mm edge-to-L5 gap, 5.57 mm robust gap scale |
| Orientation | Cranial `−X`, lateral `Y`, posterior `Z` |
| Spacing proposal multiplier | 0.86, 0.93, 1.00, 1.07, 1.14 |
| Independent proposals per family | At most eight |
| Calibration grid | S1 and geometric anchor hypotheses, margins 0.30/0.65/1.15, four evidence choices |
| Fitting and recovered benchmark jobs | `54557720`, `54558584` |
| Held artifact | `selection.json` records code, protocol, fitting and calibration hashes |

```bash
module=workflows.multi_anatomy.stage1_landmark_v131_run
sbatch "${args[@]}" "$cpu" "$runtime" -m "$module" fit "$artifacts" "$out"
sbatch "${args[@]}" "$cpu" "$runtime" -m "$module" select "$artifacts" "$out"
```

### 2.3 Results

| Input | Paired fitting anatomies | Original median signed error | Fitting leave-one-out median absolute error after S1 | After S1 within 10 mm |
| --- | ---: | ---: | ---: | ---: |
| A0 | 16 | +23.0 mm | 6.6 mm | 11/16 |
| J0 | 16 | +19.8 mm | 4.5 mm | 14/16 |
| JH | 16 | +19.0 mm | 4.7 mm | 14/16 |
| R2 | J0 transfer | +19.8 mm | 4.5 mm | 14/16 |

**S1 improved the edge estimate.** On calibration J0 and R2, the signed median changed from +18.6 mm to −1.1 mm, median absolute error fell from 18.6 mm to 3.5 mm, and the count within 10 mm increased from 0/4 to 3/4. The geometry-first B1 candidate selected boundaries too far caudally, with a 43.9 mm median absolute error and zero assignments on all four inputs. Allowing this estimator into the joint search did not justify selecting it. Calibration selected J0 with S1, a 0.30 margin and SAP hypotheses. This candidate assigned 4,431/6,268 qualified target points and correctly labeled 4,415 (70.4% overall, 99.6% assigned-only), recovered 59/84 numbered strict structures, and identified the L5 start on 3/4 anatomies. The selection records one owner-domain shift and misses the full engineering gate.

### 2.4 Reading it

- V13 could internally accept tightly agreeing probability-threshold profiles even when the support was displaced cranially. With a reference-edge gap prior, a cranial actor edge shifts the preferred L5 location. V13 then compares the first position of one preselected TP lattice with that gap and can abstain on the entire sequence.
- A fitting-only median correction materially reduces absolute edge error. Residual error still varies by anatomy.
- Alternate starting levels are evaluated through skipped caudal slots. Missing observations remain latent positions and add zero measured vertices.

### 2.5 Files

| File | Contents |
| --- | --- |
| `fitting_statistics.json` | Fitting-only bias, shape settings and leave-one-anatomy-out estimates |
| `fitting_root_causes.json`, `calibration_root_causes.json` | Original support overlap, edge error, chain positions, start candidates and rejection reasons |
| `selection.json`, `calibration.json` | Calibration grid, selection score and sealed input dependencies |

## 3. Locked numbering and comparison domains

The principal B0–B3 comparisons fix the TP evidence used by archived V13 C1 to isolate the anchor and sequence interventions. B3 also has separate TP, SAP, TP/SAP and TP/SAP/SP variants.

**Criterion.** At least 90% accuracy over assigned qualified observations, 80% correct over all qualified owner observations including abstentions, 80% correct L5 starts where eligible, and at most 10% global shifts. Apply the first two thresholds separately to the qualified target domains and report attainable ceilings.

### 3.1 Method

| Arm | Anchor | Association |
| --- | --- | --- |
| B0 | Original V13 | Original V13 C1 |
| B1 | Calibration-selected correction | Original V13 C1 |
| B2 | Original V13 | Joint hypotheses, TP evidence |
| B3 | Calibration-selected correction | Joint hypotheses, TP evidence |
| B3 family variants | Calibration-selected correction | Same joint procedure using the stated family evidence |

Domain 1 includes all qualified lumbar-owner points. Domain 2 includes qualified TP, SAP and SP points with a lumbar owner. Domain 3 requires complete qualified instance identity and supports joint part/level and part/instance/level scoring. Domain 4 uses all eligible V8 structures at 85% purity and 50% or 75% coverage. Domain 5 restricts to structures recovered by the frozen clustering before numbering. Numbered structure counts require correct level and one-to-one V8 matching. Relative ordering uses recovered reference instances. A global shift is a dominant signed error under the original V13 convention.

The selector gives priority to candidates clearing target-domain accuracy and start/shift guards. It then ranks target points correctly labeled minus target points incorrectly labeled and a fixed penalty of 250 per shifted case. Tie-breaks use numbered structure counts, L5 starts and the margin. Before opening retrospective reference arrays, the run writes and verifies all sixteen actor JSON and selection seals.

### 3.2 Setup

```bash
sbatch "${args[@]}" "$cpu" "$runtime" -m "$module" seal_actors "$artifacts" "$out"
sbatch "${args[@]}" "$cpu" "$runtime" -m "$module" evaluate "$artifacts" "$out"
```

Paired uncertainty uses 10,000 bootstrap draws of the twelve matched anatomy IDs with seed 6131. The primary paired summaries use anatomy-macro rates. The tables retain the structure-micro and point denominators.

### 3.3 Results

**Improved coverage. Advancement failed.** The locked setup is J0/B3-SAP with S1 and margin 0.30. All B0 absolute, relative, laterality and flags arrays reproduced on sixteen reviewed anatomies. R2/B0 repeated exactly 3,015/48,624 correct, 3,015/3,396 assigned accuracy, 21/239 numbered strict and one correct L5 start.

| Frozen input | Method | Owner correct / assigned | Target correct / assigned | Strict numbered | Numbered at 75% | L5 start | Owner shift anatomy |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A0 | B0 | 2,966/3,371 | 1,210/1,215 | 20/239 | 19/239 | 1/12 | 0/12 |
| A0 | B1 | 18,205/27,409 | 7,804/9,677 | 128/239 | 120/239 | 9/12 | 1/12 |
| A0 | B2 | 3,477/21,588 | 1,383/8,222 | 20/239 | 19/239 | 1/12 | 10/12 |
| A0 | B3 | 20,683/31,647 | 9,300/11,578 | 151/239 | 140/239 | 9/12 | 1/12 |
| J0 | B0 | 2,872/3,268 | 1,239/1,240 | 20/239 | 20/239 | 1/12 | 0/12 |
| J0 | B1 | 19,251/26,399 | 8,904/9,899 | 139/239 | 129/239 | 8/12 | 0/12 |
| J0 | B2 | 3,523/21,922 | 1,487/8,459 | 25/239 | 25/239 | 2/12 | 9/12 |
| J0 | B3 | 14,781/26,797 | 6,289/9,402 | 111/239 | 102/239 | 6/12 | 4/12 |
| JH | B0 | 3,106/3,606 | 1,296/1,302 | 21/239 | 20/239 | 1/12 | 0/12 |
| JH | B1 | 22,510/29,484 | 9,656/10,659 | 155/239 | 150/239 | 9/12 | 1/12 |
| JH | B2 | 3,966/22,717 | 1,647/8,712 | 27/239 | 27/239 | 2/12 | 10/12 |
| JH | B3 | 15,098/26,857 | 6,233/9,357 | 109/239 | 103/239 | 7/12 | 4/12 |
| R2 | B0 | 3,015/3,396 | 1,289/1,290 | 21/239 | 21/239 | 1/12 | 0/12 |
| R2 | B1 | 18,084/24,595 | 7,650/8,534 | 132/239 | 120/239 | 7/12 | 0/12 |
| R2 | B2 | 3,311/19,930 | 1,425/7,814 | 23/239 | 23/239 | 1/12 | 9/12 |
| R2 | B3 | 16,202/28,368 | 7,111/10,186 | 126/239 | 118/239 | 5/12 | 3/12 |

All rows have 48,624 qualified owner points, 14,083 qualified target points and 239 eligible structures. The target-semantic and complete-identity masks coincide in these frozen references.

| Retrospective anatomy, J0/B3-SAP | Owner correct / qualified | Target correct / assigned / qualified | Strict numbered | Numbered at 75% |
| --- | ---: | ---: | ---: | ---: |
| s0344 | 51/4,995 | 2/1,206/1,462 | 0/23 | 0/23 |
| s0727 | 620/2,927 | 301/342/765 | 4/17 | 1/17 |
| s0912 | 2,839/4,562 | 1,159/1,160/1,310 | 17/21 | 17/21 |
| s0963 | 2,291/3,985 | 1,028/1,038/1,056 | 20/20 | 20/20 |
| s0965 | 2,939/4,409 | 901/902/942 | 22/22 | 21/22 |
| s1233 | 194/4,070 | 106/702/1,443 | 1/23 | 1/23 |
| s1287 | 1,596/3,325 | 766/768/904 | 12/17 | 12/17 |
| s1372 | 192/4,881 | 86/908/1,168 | 1/19 | 0/19 |
| s1383 | 1/5,363 | 0/0/1,715 | 0/21 | 0/21 |
| s1387 | 1,890/4,340 | 1,023/1,027/1,412 | 13/20 | 13/20 |
| s1395 | 5/2,063 | 1/489/916 | 0/17 | 0/17 |
| s1404 | 2,096/3,704 | 903/904/990 | 15/19 | 15/19 |

| Part, J0/B3-SAP | Numbered strict | Numbered at 75% |
| --- | ---: | ---: |
| TP | 52/112 | 50/112 |
| SAP | 33/72 | 32/72 |
| SP | 20/55 | 18/55 |

| Owner reference level, J0/B3-SAP | Correct / qualified | Assigned |
| --- | ---: | ---: |
| L1 | 805/5,729 | 3,548 |
| L2 | 2,680/8,984 | 5,976 |
| L3 | 3,760/10,377 | 7,254 |
| L4 | 3,372/10,794 | 6,402 |
| L5 | 4,097/12,740 | 4,142 |

| Evidence, J0 with S1 | Correct target / assigned | Strict numbered | Correct anatomy-level positions |
| --- | ---: | ---: | ---: |
| TP | 6,289/9,402 | 111/239 | 33 |
| SAP | 6,276/9,446 | 105/239 | 31 |
| TP-SAP | 6,826/9,479 | 120/239 | 35 |
| TP-SAP-SP | 6,780/11,235 | 117/239 | 35 |

### 3.4 Reading it

- V13 B0 rejected the first position as inconsistent with the sacral gap in eleven of twelve anatomies on each clustering input. The anchor itself passed its internal support check. J0/R2 edge bias fell from +22.1 to +2.4 mm after S1, with P90 absolute error falling from 29.1 to 13.5 mm. Six corrected edges were within 5 mm. The translated support intervals covered 0/12 reference edges and remain unsuitable for calibrated uncertainty.
- The locked J0/B3-SAP assigned some owner points on 12/12 anatomies and some target points on 11/12. On six it correctly labeled at least half of the qualified target points. It correctly identified L5 on 6/12 and the exact observed chain on 2/12. It produced owner-domain shifts on 4/12 and target-domain shifts on 3/12.
- Owner coverage was 27,322/48,624 (56.2%) with 14,714/48,624 correct (30.3%) and 14,714/27,322 assigned-only correct (53.9%). The target mask had 9,446/14,083 assigned (67.1%), with 2,710 one-level errors and 460 larger errors. Correct part and level held on 6,207/14,083 (44.1%), and correct part, level and strict-matched instance held on 5,902/14,083 (41.9%).
- Of 213 J0 strict matches before numbering, 157 received a level and 105 were correct. At 75% coverage, 150/197 received a level and 100 were correct. Relative order was 1,057/1,574 and same-level association was 240/321. Paired anatomy-macro target accuracy versus J0/B0 improved by 40.8 points (95% bootstrap interval +17.6 to +65.2); numbered strict recovery improved by 36.1 points (+13.5 to +60.4). These estimates revisit exposed anatomies.
- J0 TP/SAP fusion recovered four positions missed by TP alone. SAP alone already identified those four, and fusion lost two TP-only positions. The paired target-macro change versus TP was +5.7 points (95% interval −3.0 to +20.8). SP added zero correct positions on J0 and the numbered strict count fell from 120 to 117. SP added two positions on A0, alongside a lower assigned-only target accuracy.
- B2 issued labels on all twelve anatomy clouds, with owner-domain shifts on nine or ten per input. Correcting the edge alone outperformed full TP joint inference on J0, JH and R2 for strict numbering. A0 improved under the full TP procedure. The paired J0 target-macro difference for B3 minus B1 was −10.5 points (95% interval −37.6 to +16.4). The retrospectively strongest comparator was JH/B1, with 22,510/48,624 (46.3%) correct owner points, 9,656/14,083 (68.6%) correct target points and 9/12 correct L5 starts. Its assigned-only target accuracy of 9,656/10,659 (90.6%) clears one target. R2 had the best frozen cluster recovery and weaker downstream labeling.
- Across the registered margins 0.30/0.65/1.15, the selected pipeline assigned 9,446/8,195/4,785 target points and correctly labeled 6,276/5,853/3,689. Higher margins increased assigned-only accuracy to 77.1% at the cost of fewer correct assignments.

### 3.5 Files

| File | Contents |
| --- | --- |
| `actor_freeze.json`, `actor/s*.json` | Selection receipt and per-cluster actor-only geometry, hypotheses and labels |
| `retrospective.json` | Case-level domains, parts, levels, matching, intervals and complementarity |
| `levels_per_anatomy.csv` | Per-arm per-anatomy counts |

## 4. Oracle and perturbation diagnostics

**Criterion.** Compare partial-reference Oracle interventions against actor inference on the same measured evidence. Evaluate perturbation stability where at least one original cluster was numbered.

### 4.1 Method

Oracle A provides the qualified observed sacral edge. C supplies measured qualified instance membership under anonymous IDs. AC provides both. Start constrains the first supported measured TP/SAP reference position and level, and AC + Start adds that intervention on the reference-membership route. The frozen-membership ceiling chooses the majority qualified owner for each original disjoint cluster. The separate structure ceiling counts the strict matches that perfect per-cluster level assignment can preserve.

Perturbations remove a TP or SAP instance, a unilateral TP chain, family observations from one position, both families from one position, or measured sacral support. Additional cases test a duplicate hypothesis, restoration of an existing outlier, ±4 mm and ±8 mm edge shifts, alternate primary evidence, and a larger ambiguity margin. Only descriptor or support availability changes.

### 4.2 Setup

```bash
sbatch "${args[@]}" "$cpu" "$runtime" -m "$module" diagnose "$artifacts" "$out"
sbatch "${args[@]}" "$cpu" "$runtime" experiments/multi_anatomy/stage1_model_b_v13_1/diagnose_fusion.py "$artifacts" "$out"
```

### 4.3 Results

**Remaining limitations include start ambiguity and relative association.** The original 80% broad-owner target lies above every frozen-membership ceiling. The target-only 80% threshold is attainable in principle on all four inputs. The partial-reference interventions leave substantial room below those ceilings.

| Input | Owner points in a cluster | Maximum correct owner points | Target points in a cluster | Maximum correct target points | Strict / 75% numbered ceilings |
| --- | ---: | ---: | ---: | ---: | ---: |
| A0 | 38,691/48,624 | 33,204/48,624 (68.3%) | 13,340/14,083 | 12,825/14,083 (91.1%) | 196/239 and 179/239 |
| J0 | 39,124/48,624 | 34,498/48,624 (70.9%) | 13,449/14,083 | 13,217/14,083 (93.9%) | 213/239 and 197/239 |
| JH | 40,004/48,624 | 34,952/48,624 (71.9%) | 13,609/14,083 | 13,398/14,083 (95.1%) | 211/239 and 198/239 |
| R2 | 39,213/48,624 | 34,826/48,624 (71.6%) | 13,468/14,083 | 13,241/14,083 (94.0%) | 217/239 and 200/239 |

| Offline intervention, J0 with locked evidence family | Target correct / assigned | Numbered strict | Numbered at 75% |
| --- | ---: | ---: | ---: |
| A | 8,503/10,603 | 138/239 | 130/239 |
| C | 4,047/6,186 | 67/239 | 67/239 |
| AC | 7,957/8,276 | 121/239 | 121/239 |
| Start | 8,913/11,265 | 142/239 | 132/239 |
| AC_start | 8,569/8,900 | 130/239 | 130/239 |

- With perfect J0 labeling the frozen clustering still leaves 26/239 structures unrecoverable, 26 of the 134 structures missed by the selected end-to-end run (19.4%). The remaining gap of 108 structures sits below that ceiling. The ceiling assumes a correct level per original cluster and gives a structural bound, while the Oracle changes the evidence available to the optimizer.
- The reference edge and correct start improved selected J0 strict numbers from 105 to 138 and 142, respectively. Supplying anonymous reference memberships changed shape, support and observed fragments. Oracle AC reached 121, and Oracle AC + Start reached 130. This experiment gives separate evidence for unresolved absolute starts, sequence association and incomplete observation.
- On twenty fitting and calibration cases with baseline assignments, ±4 mm edge shifts changed 0/3 retained cluster labels and lost 71/69 labels, respectively. ±8 mm changed 34/18 and lost 145/121. No ±4 or ±8 mm test shifted all compared labels or collapsed a whole case. Removing cranial sacral support changed 217 retained labels and lost 93. Removing a single SAP changed four surviving cluster labels and lost 39 across seventeen informative cases. Removing one SAP position collapsed one of seventeen cases. Duplicating an existing cluster caused zero changes across twenty cases.
- Most isolated TP-removal perturbations are controls for the calibration-selected SAP procedure. In the separate measured TP/SAP stress test, removing one TP or SAP changed zero surviving labels and lost 43 or 8 labels across 20 or 19 informative cases, respectively. Removing a full TP or SAP position lost 69 or 55 labels, and SAP removal collapsed 1/18 cases. Removing the cranial portion of measured Sacrum support changed 217 surviving labels, lost 108 and caused one complete retained-label shift across twenty cases. Synthetic multimodal tests also cover missing evidence, bilateral support, duplicate handling, elongated mixed support and a competing global shift.

### 4.4 Reading it

- Oracle C and AC expose only qualified reference-instance memberships and have a smaller measured membership domain. The complete-identity and structural denominators are comparable with the actor results.
- Each Oracle addresses a specific limitation in the frozen measured data. Their score is a diagnostic.
- A perturbation with no original numbered cluster is uninformative for label stability.

### 4.5 Files

| File | Contents |
| --- | --- |
| `evaluator_oracles.json` | Offline interventions with separate numbering and score fields |
| `robustness.json`, `robustness_TP_SAP.json` | Per-anatomy changes under the selected family and TP/SAP fusion |
| `review/accuracy_coverage.png` | Accuracy–coverage curves for the three registered margins |

## 5. Exact measured output and research decision

**Criterion.** Preserve exact measured XYZ, original vertex indices and frozen cluster memberships in the numerical exports. Verify independent actor and evaluator pages through a real Chromium WebGL context.

### 5.1 Method

The indexed viewers load one anatomy at a time. They display the original point cloud, numbered instance labels, original and revised Sacrum support, alternate anchors and family chains. The actor views contain actor evidence only. The evaluator views add reference overlays and Oracle comparisons.

### 5.2 Setup

```bash
sbatch --job-name=sg-v131-review hpg/jobs/stage1_landmark_v131_review.sbatch "$project" "$out"
python3 experiments/multi_anatomy/stage1_model_b_v13_1/package_review.py "$out"
```

### 5.3 Results

**Export and browser checks passed.** The review covers 210,962 measured vertices on all sixteen anatomies. The 816 NPZ, CSV and PLY files round-trip exact coordinates, vertex indices and frozen instance membership. Each page offers 32 combinations of inputs, numbering arms and evidence variants. Numerical maps cover the principal B0–B3 methods plus the calibration-selected SAP variant on J0.

All 238 landmark regression tests passed. Chromium WebGL 1.0 with SwiftShader loaded the separate actor and evaluator pages through each index for s0885 (calibration, 12,927 points) and s0344 (retrospective, 15,383 points). Both roles passed rotation, pan, zoom, arm and layer switching, cluster evidence inspection, payload isolation and exact index/XYZ checks. The render job was `54559312`. The final browser verification was `54560440`. Robustness jobs were `54558817` and `54560240`.

### 5.4 Reading it

- Preserve the current measured cluster representations and the V13.1 maps for audit. The evidence does not support freezing the absolute-labeling module or choosing a new clustering reference from retrospective numbering ranks.
- The remaining blockers are stable early-level identity, correct sequence association across anatomies, and broad owner coverage unavailable under one level per frozen target cluster. Phase 1 acceptance requires a preregistered independent anatomical confirmation with adequate target coverage, controlled shifts and research-owner approval.
- Phase 1 remains open. Phase 2 is outside scope. Clinical validation is `NOT_ESTABLISHED`.

### 5.5 Files

| File | Contents |
| --- | --- |
| `review/actor/index_actor.html`, `review/evaluator/index.html` | Physically separate measured viewers |
| `review/maps/` | Exact-index measured NPZ, CSV and PLY files |
| `review/review_manifest.json`, `review/browser_*.json` | Export and native Chromium verification |
| `MODEL_B_V13_1_REVIEW.zip`, `MODEL_B_V13_1_REVIEW.zip.sha256` | Review archive and outer SHA-256 |

```powershell
scp "vinhnguyen1@hpg.rc.ufl.edu:/blue/lampotan/share/vinhnguyen1/cssalt-sonogym/artifacts/stage1-model-b-v13-1-20261207/MODEL_B_V13_1_REVIEW.zip" "$env:USERPROFILE\Downloads\MODEL_B_V13_1_REVIEW.zip"
```
