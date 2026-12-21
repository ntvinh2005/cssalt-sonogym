# Retrospective downstream detector and verifier assay

Replay the archived V16.4 P2 actor on measured simulations using two detector checkpoints and a learned verifier. The official V34 44-anatomy domain remains an independent archived control.

## Result

**The real-adapted detector, real candidate verifier and full learned chain all reduce fixed joint correctness on the locked retrospective simulation subset.**

| Assay | Same 7,548 fixed lumbar bins | Paired change from frozen V4 A P2 | Native joint |
|---|---:|---:|---:|
| Archived E0 P2, separate historical control | 4,874 | Separate original detector and operating point | — |
| Archived V34, separate historical control | 5,746 | Incumbent repair on original cloud | — |
| Frozen V4 A P2 | 4,956 (65.66%) | Matched reference | 9,884 / 14,868 |
| E2, A3 full fine-tune fold 0 + P2 | 3,473 (46.01%) | −19.65 pp [−32.37, −9.58] | 6,323 / 13,155 |
| E3, frozen V4 A + B2.3 + P2 | 2,445 (32.39%) | −33.27 pp [−53.72, −14.22] | 4,449 / 11,585 |
| E8, A3 + B2.3 + C2R + D | 1,625 (21.53%) | −44.13 pp [−61.53, −27.27] | 2,872 / 10,805 |
| E2 replay, A4 λ=1 fold 1 + P2 | 4,700 (62.27%) | −3.39 pp [−12.52, +4.71] | 9,438 / 14,789 |

Intervals use paired resampling by anatomy. These are transfer diagnostics of specific real outer-fold checkpoints on 12 historical cases. The complete original 44-anatomy V34 benchmark remains separate.

## 1. Matched retrospective P2 scope

Run `run.sbatch`. It verifies the archive, checks exact changed-cloud P2 parity once against a sealed V3 E1 actor, and reruns the frozen actor on new measured points.

**Criterion.** Every evaluated anatomy is excluded from the fitting and downstream tuning lineage, the historical P2 behavior passes exact replay, and the paired reference subset and physical matching tolerance are identical.

### 1.1 Method

- Exclude D28. The frozen V4 A checkpoint used all 28 D28 anatomies for pretraining, so real-only outer-fold separation cannot remove that inherited simulation fitting exposure. The V13.9 J-Long checkpoint also fits a subset of D28.
- Exclude the four historical calibration anatomies, because the older V12 pipeline evaluated candidates and recorded a selection using that calibration set. Include all 12 archived retrospective anatomies. They are explicit held cases in both the V16.2 relation fitting record and the historical J-Long S2 fit. The V16.3 historical H2 gate uses four D28 development evaluations. The V4 A fit uses a frozen 18-epoch protocol and no retrospective anatomy for its parameter fitting.
- Compare the same exact V3 normalized registered B-mode frames and calibrated original poses using V4 A and its V40 full fine-tune fit from real outer fold 0, fixed before simulation comparison. Both arms use a .45 mass threshold, a 1 mm local probability window, one return per column with mass above NONE, original measured pixel projection and 1.5 mm voxel fusion.
- Recompute P2 on each new measured cloud, using only the unchanged J-Long semantic/instance checkpoint, decoder fields, S2, relation, graph and candidate rules. Hash and seal all predictions before reconstructing any evaluator geometry or reading test ownership. The native qualification evaluator reproduces the archived per-reconstruction CT and ray method in its separate process.
- Score the same existing V17 fixed points in the retrospective subset, with the original physical 2 mm nearest match, unchanged part, side and level criteria and archived E0 P2 and V34 controls. Use 10,000 paired anatomy resamples with seed 40907.
- The existing V34 repair generates level proposals on the E0-S1 incumbent and preserves its original xyz, vertex and membership arrays. Its official evaluator requires identical E0-S1 support. A newly reconstructed cloud cannot be passed into that published exact release. These paired points therefore measure detector or verifier changes with common frozen P2 downstream. They do not constitute a replacement on the independent 44-anatomy V34 domain.

### 1.2 Setup

| Input | Identifier |
|---|---|
| Historic images and poses | Blue `stage1-model-a-v3-20261211/supervision`, sealed dataset manifest |
| P2 fit receipts | Blue V13.9 J-Long J1, V11.1 decoder split, historical V13.9 J-Long S2, V16.2 retrospective fitting, V16.0/V16.1/V16.3 protocols |
| Checkpoints | V4 A SHA-256 `536bb09a3fa942b2035d69b86c0ad2ddafd00ad7a8f226aa85b36bfed53a8c19`. Fine-tuned fold 0 SHA-256 `b47fb0a5f9d2e0b81f107a94e00769948108add84cefd0d79b790f6acf55c0fb` |
| Paired data | 12 retrospective anatomies and 9,859 normalized registered raster frames per arm |
| E2 Slurm | 56196125 after A6/retention job 56195278 |
| Output | `artifacts/stage1-v40/retrospective_p2` |

```bash
sbatch --dependency=afterany:56195278 experiments/multi_anatomy/stage1_v40/integration/retrospective_p2/run.sbatch
```

### 1.3 Results

E2 completed 56196125, exit 0, in 250 allocated L4 seconds. Exact archived changed-cloud P2 parity passed for world coordinates, vertex indices, semantic part, membership, level, side and measured raw-to-fused mapping before new actor replay.

The real-adapted arm gains 191 and damages 1,674 correct frozen V4 A bins. Eleven of 12 cases deteriorate. Shared prior-correct preservation is 3,282 / 4,785 (68.59%). Adaptation admits 1,263,876 raw returns versus 1,071,490, and fuses to 222,346 vertices versus 154,914. The number of matched lumbar bins still drops from 7,500 to 7,285. The on-support level abstentions increase from 448 to 1,439. Across the unchanged 23,485-bin full domain it scores 18,069 versus 20,302. The new detector introduces many returns without restoring compatible measured support.

**Verdict.** This trained real-adapted checkpoint reduces simulated joint anatomical correctness with unchanged P2.

### 1.4 Reading it

- The V40 real checkpoint retains the V4 training union, which limits fair replay comparison to the retrospective simulation subset.
- P2 is recomputed before any reference assets enter the evaluator. New measured instances and anchor evidence arise from the observed cloud.
- The retrospective subset estimates transfer behavior on historical development simulations.

### 1.5 Files

| File | Content |
|---|---|
| [run.py](run.py) | Archive eligibility, frozen inference, P2, and separate scoring |
| `artifacts/stage1-v40/retrospective_p2/lineage.json` | Verified source and actor parity receipts |
| `artifacts/stage1-v40/retrospective_p2/per_anatomy.csv` | Private fixed/native paired metrics |

## 2. Matched verifier assay

Run `verifier.sbatch` only after the E2 actor and scorer have completed successfully.

**Criterion.** Hold V4 A, the archived acquisition, P2, qualified fixed references and retrospective comparison membership constant.

### 2.1 Method

- Apply B2.3 from real outer fold 0 using its sealed real inner-validation threshold. The actor never loads that fold's test metrics. Keep the previously defined B2.3 physical patches and candidate feature extraction, including the three separately scored peaks and abstention.
- Use the exact same nominal calibrated aperture and selected candidate physical row-to-world conversion as E2. Recompute frozen P2, including the signed graph, absolute anchor and point numbering, on the fresh cloud.
- Compare with the locked V4 A P2 actor from E2 rather than deriving a different control cloud. The detector weights and retrospective cases are shared. The verifier changes candidate selection and admission.

### 2.2 Setup

| Input | Identifier |
|---|---|
| V4 A matched control | E2 actor lock |
| B2.3 verifier | Real outer fold 0 fusion checkpoint and verified validation-only selector at .90 |
| Slurm | 56196388 afterok 56196125 |
| Output | `artifacts/stage1-v40/retrospective_p2_verifier` |

```bash
sbatch --dependency=afterok:56196125 experiments/multi_anatomy/stage1_v40/integration/retrospective_p2/verifier.sbatch
```

### 2.3 Results

E3 completed 56196388, exit 0, in 101 allocated L4 seconds. At the unchanged validation-selected verifier threshold of .90, it recovers 259 and damages 2,770 frozen V4 correct bins. Shared prior-correct preservation is 2,186 / 4,271 (51.18%). Ten cases deteriorate, two improve. Measured lumbar support falls from 7,500 to 6,520, and full-domain correctness from 20,302 to 15,034.

**Verdict.** The selected real verifier at its frozen operating point reduces simulated joint anatomy with unchanged P2. We retain the real inner-validation operating point.

### 2.4 Reading it

- This is a cross-domain assay of the fixed real verifier. No simulated anatomy selects the pose, peak admission threshold or fit checkpoint.

### 2.5 Files

| File | Content |
|---|---|
| [verifier.py](verifier.py) | Separate actor and scoring stages against sealed E2 control |
| `artifacts/stage1-v40/retrospective_p2_verifier/actor_lock.json` | Candidate verifier and baseline control provenance |

## 3. Complete learned chain on newly measured geometry

Run `complete.sbatch` after the verified E3 assay.

**Criterion.** Evaluate the complete chain on the identical fixed and native comparison, with each anatomy excluded from applicable network fitting, actor generation sealed before opening references and a fresh measured cloud at every stage.

### 3.1 Method

Use A3 full real fine-tune fold 0, B2.3 fusion fold 0, the held-anatomy C2R checkpoint, and the corresponding held D transition checkpoint. The raw calibrated pose arrays admitted are frame, lane, origin and basis. From selected candidate returns, rebuild 1.5 mm fused points. Recompute frozen J-Long part predictions and geometric side descriptors from those new observations. Use the exact V40-C compounding process on fresh measurements to regenerate both views, support, confidence and Sacrum channels. The actor checks that the C2R checkpoint, D transition checkpoint and fitted relative spacing all come from the same historical held fold. It rejects any case included in its fit or validation.

Anonymous center and boundary membership count only new measured points. The learned sacrum and adjacent-event pair number the measured groups using the frozen geometric association, relative ordering and the independently fitted spacing. Retain measured point membership and distinct stage probability and provenance traces. The actor abstains when the anchor association fails.

### 3.2 Setup

| Input | Identifier |
|---|---|
| Detector and B checkpoint | Verified E2 A3 fold 0 and E3 B2.3 fold 0 |
| C2R and D weights | Five already completed anatomical folds. Sha-256 hashes individually rechecked against checkpoint metadata. |
| New measured evidence | Same 9,859 calibrated B-mode/pose frames |
| Slurm and output | 56196655 afterok 56196388, `artifacts/stage1-v40/retrospective_complete` |

```bash
sbatch --dependency=afterok:56196388 experiments/multi_anatomy/stage1_v40/integration/retrospective_p2/complete.sbatch
```

### 3.3 Results

E8 completes in 102 allocated L4 seconds. It numbers seven scans and leaves five unresolved because the measured anchor pair is unavailable. There are 3,178 on-support lumbar level abstentions out of 6,433 matched bins. The relative comparison with E2 A3 P2 is −24.48 pp [−40.97, −9.77] and with E3 V4 A+B2.3 P2 is −10.86 pp [−24.58, +4.46]. The compound chain gains 307 and damages 3,638 previously correct bins versus the paired V4 A P2 baseline. It preserves 1,318 / 4,194 correct bins on shared support.

**Verdict.** Composing the trained components on genuinely new measured geometry is technically feasible. On this ported operating point it gives worse fixed and native end-to-end anatomy than the original paired controls.

### 3.4 Reading it

- Fitting-time geometry used the original measured observation distribution. Fresh A3 and verifier outputs change point density, position and part evidence before learned grouping. Numbering also loses five scans to an unresolved anchor pair.
- Each component is held with respect to the evaluated anatomy or its simulation pretraining scope. The resulting retrospective cases were historically exposed to project diagnostics. There is no independent confirmation.
- E2, E3 and E8 use 453 allocated L4-seconds before the matched replay recovery. These allocation totals include CPU scoring inside the GPU job.

### 3.5 Files

| File | Content |
|---|---|
| [complete.py](complete.py) | Geometry rebuild, checkpoint fold locks, actor and scorer |
| `artifacts/stage1-v40/retrospective_complete/actor_lock.json` | Per-case stage and checkpoint checksums |
| `artifacts/stage1-v40/retrospective_complete/paired_masks_per_anatomy.csv` | Local fixed-domain preservation and support differences |

## 4. Mixed replay recovery on existing P2

Run `replay.sbatch` with the separately preselected A4 λ=1 fold 1 checkpoint.

**Criterion.** Compare mixed-domain replay with frozen V4 A on the same 12 held simulated anatomies, original P2 and physical endpoints. Preserve the E2 actor and measured reference scope.

### 4.1 Method

Confirm the trained checkpoint matches A4 fold 1, λ=1, the same declared real pretraining ancestry and the V4 A initialization. Both training domains received 11,264 exposures for this completed fold. All 28 replay simulation fitting anatomies are outside the 12 evaluated cases. Fix the same .45 detector threshold and recompute every actor step. Reuse the previously measured frozen V4 A point cloud and per-case result as the paired comparator. The real-adapted E2 fold 0 is a descriptive comparison because this replay uses fold 1.

### 4.2 Setup

| Input | Identifier |
|---|---|
| Replay training and checkpoint | 56195262, SHA-256 `309f715e21be5bd290f4819dd40c3132f857d5438559fc8eb5f13aec0c0481fe` |
| Evaluation | 56197583, completed exit 0 in 92 allocated L4-seconds |
| Paired baseline | Completed E2 archive and matched V4 P2 point bank |
| Output | `artifacts/stage1-v40/retrospective_replay` |

```bash
sbatch experiments/multi_anatomy/stage1_v40/integration/retrospective_p2/replay.sbatch
```

### 4.3 Results

The replay checkpoint reaches 4,700 / 7,548 lumbar joint bins, close to the V4 A baseline of 4,956. The paired difference is −3.39 percentage points [−12.52, +4.71]. It gains 391 and damages 647 correctness bins. Shared preservation is 4,309 / 4,939 (87.24%). Matched lumbar support is 7,475 versus 7,500. There are 773 level abstentions versus 448. Native results are 9,438 / 14,789 versus 9,884 / 14,868, and full fixed correctness 19,949 / 23,485 versus 20,302 / 23,485. Three anatomies improve, six deteriorate and three are unchanged.

**Verdict.** This matched comparison places mixed replay closer to frozen V4 reconstruction and joint accuracy than the separate A3 fold-0 probe. The paired comparison leaves possible decline and gain relative to V4. A same-fold replay attribution at the joint endpoint remains unevaluated.

### 4.4 Reading it

- Stable skin-to-bone reconstruction support in the separate clean-simulation probe motivates this transfer test. Domain replay still leaves more numbering unresolved than the frozen P2 control.
- The final four inference/evaluation allocations total 545 L4-seconds (0.1514 GPU-hours) and 1,090 allocated CPU-seconds (0.3028 CPU-hours). Each Slurm allocation completed with exit 0.

### 4.5 Files

| File | Content |
|---|---|
| [replay.py](replay.py) | Independent λ=1 replay actor and matched 2 mm scorer |
| [aggregate results](evidence/results.json) | E2, E3, E8 and replay comparison. No participant or case identifiers. |
| [scheduler accounting](evidence/slurm.psv) | Completed allocation measurements |
