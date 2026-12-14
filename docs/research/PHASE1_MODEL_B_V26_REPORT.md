# Phase 1 Model B V26 — Checkpoint reassessment and targeted fine-tuning

V26 compares four archived Model B checkpoint routes on A2 geometry and conditionally fine-tunes one lineage-compatible initialization. The acquisition, Model A V3 A2, Model C, 74,648-parameter J-Long architecture, attribution protocol, two confidence routes, E2 graph construction and frozen S2/P2 reasoning remain fixed.

## Result

No checkpoint and routing pair passed the locked end-to-end gate against R2 or E0. E4/S1 produced the highest retrospective cluster oracle at 14,347/14,797 (96.96%) and emitted 10,981 correct points (74.21%). JointTarget/S1 produced the highest retrospective actual result at 12,728/14,797 (86.02%). It lost 771 D28 fixed lumbar bins, lowered D28 lumbar preservation to 88.78% and crossed the catastrophe threshold on s1029 relative to R2.

Retain Model A V3 A2, archived E0 and official R2/G0. Keep V25.1/S1 and E4/S0 as experimental comparisons. Clinical validation remains `NOT_ESTABLISHED`. Phase 1 remains open.

## 1. Checkpoint reassessment — does an existing route suffice?

**Criterion.** Before held evaluation, select only a checkpoint whose direct and inherited dependencies exclude the seven held anatomies in every fold. A no-training alternative must improve fitting-side native and fixed lumbar numbering across at least two anatomies with at least 25 lumbar bins, positive lower paired bound, fixed full preservation, at least 99% shared preservation and the Sacrum safeguard. Rank engineering alternatives by equal-anatomy fixed lumbar, native, then fixed full correctness. Average repeated inner appearances within anatomy for ranking.

### 1.0 Quantities

| Quantity | Definition |
|---|---|
| S0, S1 | Original 0.60 admission and archived V25 confidence-only route at 0.50 |
| Cluster oracle | Maximum number of measured qualified lumbar points with correct levels over one level per measured cluster |
| Candidate Oracle | Correct native points in the best single complete actor-generated map |
| Native | Correct level on the original qualified measured lumbar vertices |
| Fixed full / lumbar | Correct part, level and side on sealed physical bins, including Sacrum only in full |
| Preservation | Previously correct bins preserved on the relevant shared measurement support |
| Strict instance | V24 one-to-one match with ≥85% purity and ≥50% coverage. Coverage-75 uses 75% |

### 1.1 Method

Use each fold's 17/4/7 fitting, inner and outer-held split. Compare archived J-Long, E3, E4 and the V17 fitting-selected route. Recompute frozen four-class probabilities and eight-dimensional embeddings on the split-compatible A2 inner geometry. S0 and S1 use the original V9.1 density decoder and bandwidth, with original class score weights. Rebuild G0, E2, Sacrum profiles, signed probabilities, complete A1/H2/H3 inventories and P2 separately for each unique checkpoint and route. A bit-identical checkpoint alias uses its own measured replay once. Receive the fixed coordinates and true labels from the pre-existing CT-derived reference bundle, then compute nearest measured vertices independently on the fitting-side geometry at the established 2 mm limit. Scores from any held or historical route are absent from fitting.

J-Long's direct and inherited dependencies and E4's historical D0 Model A geometry dependencies are recorded per fold. Both are development-exposed controls where their inherited dependencies overlap an outer-held set. E4's outer training still used the originally authorized 17 scenes. Its D0 geometry dependency prevents selecting it as a clean cross-fold V26 initializer in this experiment. J-Long's separate clean inner subset excludes its direct and inherited dependencies. None of J-Long, final E3 or final E4 has the 16 historical anatomies in its audited Model A or Model B dependencies.

### 1.2 Setup

| Item | Value |
|---|---|
| Revision | `541e2a346d5a80de64c3dd6f47af776ba1fcd3ef` |
| `ROOT` | `/blue/lampotan/share/vinhnguyen1/cssalt-sonogym/artifacts` |
| `OUT` | `/orange/lampotan/shared/vinhnguyen1/sonogym-v26` |
| Source weights and targets | `$ROOT/stage1-model-b-v17-20261211/{fits,targets,plan.json}` and `$ROOT/stage1-model-b-v13-9-20261208` |
| Original physical archives | `$ROOT/stage1-model-b-v17-20261211/evaluation` |
| Stage A | Lock `55624367`, replay `55624368_0–3`, decision `55624369` |

```bash
python -m workflows.multi_anatomy.stage1_landmark_v26 "$ROOT" "$OUT" lock
python -m workflows.multi_anatomy.stage1_landmark_v26 "$ROOT" "$OUT" reassess --workers 4 --shard "$SHARD"
python -m workflows.multi_anatomy.stage1_landmark_v26_evaluate "$ROOT" "$OUT" reassess
```

Sixteen inner scenes represent 14 distinct anatomy IDs. All 16 are retained for the diagnostic comparisons. The archived J-Long clean subset consists of seven scenes on six anatomy IDs. The inherited Model A dependencies are explicit in `lineage.json`.

### 1.3 Results

| Weights | Route | Cluster oracle | Candidate Oracle | Actual native | Fixed full | Fixed lumbar | Lumbar → Sacrum | Strict instances |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Archived J-Long | S0 | 20,067 | 19,928 | 15,374 | 23,688 | 5,415 | 175 | 295 |
| Archived J-Long | S1 | 20,141 | 19,889 | 15,152 | 23,650 | 5,377 | 175 | 289 |
| E3 | S0 | 19,581 | 18,658 | 13,414 | 22,990 | 4,787 | 466 | 290 |
| E3 | S1 | 19,822 | 18,610 | 15,117 | 23,547 | 5,344 | 466 | 291 |
| E4 | S0 | 19,612 | 19,085 | 13,558 | 23,152 | 4,923 | 509 | 291 |
| E4 | S1 | 19,815 | 18,956 | 13,612 | 23,203 | 4,974 | 509 | 291 |
| V17 selected | S0 | 19,765 | 19,590 | 13,651 | 23,107 | 4,885 | 398 | 291 |
| V17 selected | S1 | 19,925 | 19,029 | 15,224 | 23,669 | 5,447 | 398 | 295 |

The archived J-Long S0 clean inner subset has 8,406 native and 2,947 fixed lumbar correct. Its S1 has 8,383 and 2,919. Full archived J-Long S0 retains 90.69% of the V17 selected S0's correct inner lumbar labels. V17 selected S1 retains 98.28%. Neither is eligible to skip training. E3/S1 is the highest-ranked existing clean E3 route, but its own routing/anchor trade-off does not pass the preservation safeguards.

**Stage A decision.** Start matched E3 semantic-head fine-tuning. E3 is the only training initialization clean of held exposure in all four folds. The prior representation retains its status.

### 1.4 Reading it

- An archived checkpoint can improve representation and still lose fixed lumbar preservation.
- A checkpoint's inherited geometry route and training exposure both affect the comparisons. The study does not isolate training geometry as a causal variable.
- E3/E4 initial checkpoints were previously chosen with V17 inner metrics. The current inner scenes provide fitting-side development evidence.

### 1.5 Files

| File | Contents |
|---|---|
| `protocol_lock.json`, `lineage.json` | Frozen policy, checkpoint hashes, dependencies and held exposure by fold |
| `reassess/evaluator/fold-*/s*.json` | Complete matched fitting-side measurements |
| `initialization.json` | Sealed initialization and no-training decision |

## 2. Qualification and matched objectives — which errors are eligible for additional weight?

**Criterion.** Keep all original supervision bit-identical. Additional hard weight requires the original valid boundary/conflict/unknown-label masks and a matching processed CT identity on at least two distinct registered raw frames at ≤1 mm measured surface distance. Do not admit altered labels, newly acquired data or protected anatomies.

### 2.1 Method

The sealed supervision is patient-derived CT, processed vertebral labels and existing CT nnU-Net subregions transferred through registered SonoGym/IsaacLab simulated ultrasound rays onto A2 measured points. It does not originate from Unity. The replay verifies the original ray/pixel owner correspondences, processed-volume and subregion sampling, registration, conflict rejection and fused owner qualification. Original part, level, side and anonymous instance arrays must reproduce exactly on the fitting geometry. Points excluded from additional weighting still follow their original supervision status. The extra QA measures reproducibility and concordant measured rays. It does not make the CT-derived masks clinically validated.

With the shared encoder and instance weights frozen, the original-loss control optimizes class-balanced four-way cross-entropy over every ordinary qualified point. The targeted arm adds region cross-entropy with weight 0.50. Compute the lumbar logit with log-sum-exp over TP/SAP/SP and the Sacrum logit directly. Balance the two regions by mean, and weight reliable initialization errors with score ≥0.75 at most 2× within the region term. Preserve and count both cross-region and within-lumbar wrong predictions. Recompute the complete semantic and embedding outputs at each evaluated checkpoint. The unchanged instance head takes semantic probabilities as inputs.

Joint fine-tuning, when activated, compares the matched original CE + 4× instance objective and the targeted 0.50 region term plus additional reliable pairs inside that same instance objective. Use the original random point mask, pull, push, regularization and hard-pair loss. Additional same-part adjacent-level negative pairs are at ≤8 mm and prioritize overlap in the initializer embedding. Additional reliable disconnected same-instance pairs use existing component definitions and prioritize distant embedding matches. Cap at four additions per instance pair and 96 per part, with duplicate pairs removed. Both joint arms restart from the same E3 checkpoint for causal control of this package of changes. Neither changes its initialization geometry or sees held labels. The joint gate is at least 0.5% residual lumbar-to-Sacrum rejection on targeted S1 inner scenes or a strict-match decline there.

AdamW uses semantic, encoder and instance learning rates of 1e-4, 3e-5 and 5e-5, with 1e-4 weight decay. One full scene per fitting anatomy per pass gives anatomy-balanced scene exposures. Use 12 matched passes with checkpoint saves at passes 6 and 12. Downstream comparison uses initialization and pass 12. E3 uses A2 views throughout. Differentiation is anonymous same-instance/different-instance supervision. Vertebral level only narrows a training pair stratum and has no prediction head.

### 2.2 Setup

```bash
python -m workflows.multi_anatomy.stage1_landmark_v26_train "$ROOT" "$OUT" train-lock
python -m workflows.multi_anatomy.stage1_landmark_v26_train "$ROOT" "$OUT" qc --workers 4 --shard "$SHARD"
python -m workflows.multi_anatomy.stage1_landmark_v26_train "$ROOT" "$OUT" fit-semantic --shard "$FOLD"
python -m workflows.multi_anatomy.stage1_landmark_v26 "$ROOT" "$OUT" semantic --workers 4 --shard "$SHARD"
python -m workflows.multi_anatomy.stage1_landmark_v26_evaluate "$ROOT" "$OUT" semantic
```

The first CPU job locks trainer and initialization hashes. The four CPU annotation shards verify target provenance before GPU training. GPU stages use at most two L4 devices concurrently, one CPU and one L4 per task. The final historical route fine-tunes on all 28 D28 cases using the original A2 out-of-fold geometry after the winning recipe is locked.

### 2.3 Results

The annotation job reproduced all 96 fitting scene routes, including the final D28 inputs. On the 28 final A2 scenes, ordinary qualified TP/SAP/SP/Sacrum counts are 17,555/4,900/12,946/87,076. The stricter eligibility mask retains 10,389/2,604/7,078/48,211 respectively. It gates hard-example weighting and does not change the ordinary training or evaluation arrays.

| Arm | Route | Cluster oracle | Candidate Oracle | Actual native | Fixed full | Fixed lumbar | Lumbar → Sacrum |
|---|---|---:|---:|---:|---:|---:|---:|
| SemanticControl | S0 | 19,616 | 18,254 | 14,765 | 23,598 | 5,381 | 451 |
| SemanticControl | S1 | 19,850 | 19,529 | 15,175 | 23,733 | 5,516 | 451 |
| SemanticTarget | S0 | 19,578 | 18,378 | 13,591 | 23,174 | 4,935 | 490 |
| SemanticTarget | S1 | 19,804 | 18,646 | 15,157 | 23,748 | 5,509 | 490 |
| JointControl | S0 | 19,617 | 18,491 | 15,030 | 23,773 | 5,507 | 535 |
| JointControl | S1 | 19,800 | 18,608 | 15,299 | 23,895 | 5,629 | 535 |
| JointTarget | S0 | 19,571 | 18,642 | 13,559 | 23,275 | 4,964 | 599 |
| JointTarget | S1 | 19,764 | 18,597 | 13,626 | 23,271 | 4,960 | 599 |

On the inner scenes, the semantic-only target branch leaves 490 of 20,548 lumbar points routed to Sacrum (2.38%), compared with 466 for E3 and 451 for the matched control. It also reduces strict recovery from 291 to 288 at S1. The preregistered criterion activates joint fine-tuning. Under the joint experiment the targeted package has lower S1 native and fixed lumbar correctness than the matched original-loss control and routes 599 lumbar points to Sacrum versus 535. Lower optimized loss is not evidence of corrected misrouting.

JointControl/S1 has the best fitting-side anatomy-weighted lumbar/native ranking, with 5,629 total fixed lumbar points versus 5,447 for replayed V17 selected/S1. Its largest selected anchor error increase against the matched E3/S1 parent is 4.23 mm. All eight trained fitting comparisons miss at least one diagnostic safeguard. JointControl/S1 is therefore locked as the leading held diagnostic with JointTarget as its matched control. This choice does not advance a representation or relax the final gate.

| Outer-fold training arm | Updates | Qualified semantic point exposures | Sampled instance exposures | Hard-weighted exposures | Trainable parameters |
|---|---:|---:|---:|---:|---:|
| SemanticControl | 816 | 3,573,996 | 0 | 0 | 228 |
| SemanticTarget | 816 | 3,573,996 | 0 | 7,020 | 228 |
| JointControl | 816 | 3,573,996 | 949,246 | 0 | 74,648 |
| JointTarget | 816 | 3,573,996 | 949,246 | 7,020 | 74,648 |

CPU QC `55624660` preceded semantic training `55624842`, inner scoring `55624843` and gate `55624844`. Joint matches used `55625507`, score `55625508` and held lock `55625509`. The final matched fit uses `55625510`. Measured elapsed trainer time across the four folds is 116.7/104.2/134.9/127.2 seconds for SemanticControl, SemanticTarget, JointControl and JointTarget, including geometry and hard-pair preparation. Fold, loss component, sample, gradient and checkpoint receipts are given separately.

The final historical routes each ran 336 updates and used 1,469,724 qualified semantic point exposures and 390,921 sampled instance exposures. JointTarget applied additional weights on 1,224 reliable hard-example exposures. The final NVIDIA L4 job used PyTorch 2.5.1+cu121 and completed in 2:00 wall time. The elapsed trainer time, including preparation, was 56.2 seconds for JointControl and 52.7 seconds for JointTarget.

| Final historical checkpoint | SHA-256 |
|---|---|
| JointControl | `c8a07fe6bdb4464ffe93a752180fca6eca228e90a85ccba21d508726842efba5` |
| JointTarget | `60dee4856b25136171f70780e8fda3d1b37ff085ea41d0bc7bd06f1df621189c` |

All fold and final checkpoint hashes, initializers, anatomy partitions, exposures and gradient samples are in [training receipts](PHASE1_MODEL_B_V26_TRAINING.csv). The [loss curves](PHASE1_MODEL_B_V26_TRAINING_CURVES.csv) report the total, semantic, region and instance terms, including pull, push, center regularization and hard-pair loss.

**Verdict — the targeted package does not improve the fitting-side endpoint over matched additional optimization.** The leading original-loss diagnostic and its targeted control continue to held evaluation as authorized.

### 2.4 Reading it

- Additional weighting amplifies reliable supervised errors. The original supervision and evaluation denominators stay intact.
- The targeted joint arm evaluates a bundled change to region loss and pair sampling. The matched original-loss arm bounds additional optimization.
- Local 4/8/16 mm neighborhoods and global mean and maximum context continue to produce the shared 56-dimensional representation.

### 2.5 Files

| File | Contents |
|---|---|
| `quality/fold/domain/s*.{json,npz}` | Matched CT transfer, hard reliability and published annotation support |
| `training/fold/arm/fit.json`, `pass-{6,12}.pt` | Matched losses, exposures, gradients, optimizer schedule and hashes |
| `semantic_decision.json`, `held_lock.json` | Fitting-only gates and selected recipe |

## 3. Held evaluation — do trained routes advance final numbering?

**Criterion.** Require D28 native improvement over R2, at least 25 additional fixed lumbar bins across at least two anatomies with a positive lower paired 95% bound, fixed full and lumbar preservation of at least 99%, zero new catastrophes, and no historical fixed or native regression. Assess E0 separately on fixed and shared domains. A catastrophe crosses from at least 20% to below 20% fixed lumbar correctness. Allow a 0.25 percentage-point Sacrum precision/recall/F1 drop at most, no lost raw or selected anchors, at most 2 mm raw shift and 2 mm increase in selected anchor error. The official R2/G0 protocol remains separate. In the parallel CPU replay, the original checkpoints are evaluated with CPU inference, alongside the sealed results generated with GPU inference. Use the sealed V25.1 correctness masks as the preservation comparators.

### 3.1 Method

Seal the learned recipe and routing choice using inner evidence before scoring any held cases. Evaluate selected and matched training arms on both routed admissions. Keep immutable original V25.1 S0/R2, V25.1 S1 and archived E0 as comparators. Recompute all actor outputs independently. A comparison against fixed E0 on different native reconstruction must use shared measured coverage. Bootstrap paired anatomy cases with 10,000 draws, seed 61. Report representation, generation and selection gaps separately. Retain the original qualification and do not remove difficult points. Analyze local L2/L3 overlaps around s1372 and candidate transmission on s1233 after freezing all choices.

### 3.2 Setup

```bash
python -m workflows.multi_anatomy.stage1_landmark_v26_evaluate "$ROOT" "$OUT" lock-final
python -m workflows.multi_anatomy.stage1_landmark_v26_train "$ROOT" "$OUT" fit-final
python -m workflows.multi_anatomy.stage1_landmark_v26 "$ROOT" "$OUT" held --workers 12 --shard "$SHARD"
python -m workflows.multi_anatomy.stage1_landmark_v26_evaluate "$ROOT" "$OUT" held
```

Use all 28 D28, four calibration and 12 retrospective anatomy cases. Native denominators are 35,401, 6,519 and 14,797 on unchanged A2. The fixed full and lumbar denominators are 51,113/17,592, 8,190/2,998 and 23,485/7,548.

### 3.3 Results

The 12 held replay shards (`55625511_0–11`) completed in 19:50 elapsed across four concurrent CPUs. The aggregate job `55625512` exited successfully. All 44 anatomy scenes share A2 vertex IDs, coordinates and qualification domains across the V26 arms. The pooled A2 native denominator is 56,717. Archived E0 uses 33,796/6,268/14,083 native points across D28/calibration/retrospective, for 54,147 total. Fixed physical denominators are shared.

In the table, N, F and L are correct native points, fixed full bins and fixed lumbar bins. Published rows use the sealed comparator outputs. The Selected rows are independent CPU replays.

| Checkpoint / route | D28 N / F / L | Calibration N / F / L | Retrospective N / F / L | All 44 N / F / L |
| --- | ---: | ---: | ---: | ---: |
| Archived E0 | 30,506 / 45,058 / 12,607 | 5,934 / 7,221 / 2,198 | 11,625 / 20,103 / 4,874 | 48,065 / 72,382 / 19,679 |
| Published R2 / S0 | 28,652 / 43,920 / 11,479 | 6,079 / 7,393 / 2,262 | 12,208 / 20,733 / 5,129 | 46,939 / 72,046 / 18,870 |
| Published V25.1 / S1 | 29,064 / 44,086 / 11,645 | 6,168 / 7,445 / 2,314 | 12,661 / 20,920 / 5,316 | 47,893 / 72,451 / 19,275 |
| E3 / S0 | 27,565 / 43,000 / 10,528 | 6,077 / 7,392 / 2,261 | 12,217 / 20,733 / 5,129 | 45,859 / 71,125 / 17,918 |
| E3 / S1 | 28,005 / 43,141 / 10,669 | 6,168 / 7,445 / 2,314 | 12,642 / 20,916 / 5,312 | 46,815 / 71,502 / 18,295 |
| E4 / S0 | 27,810 / 43,402 / 11,014 | 5,679 / 6,934 / 1,842 | 12,300 / 20,651 / 5,211 | 45,789 / 70,987 / 18,067 |
| E4 / S1 | 28,432 / 43,674 / 11,286 | 6,348 / 7,197 / 2,105 | 10,981 / 20,103 / 4,663 | 45,761 / 70,974 / 18,054 |
| JLong / S0 | 27,442 / 42,794 / 10,226 | 6,296 / 7,424 / 2,352 | 12,240 / 20,303 / 4,943 | 45,978 / 70,521 / 17,521 |
| JLong / S1 | 28,825 / 43,192 / 10,624 | 6,190 / 7,334 / 2,262 | 12,192 / 20,216 / 4,856 | 47,207 / 70,742 / 17,742 |
| JointControl / S0 | 28,295 / 43,126 / 10,539 | 6,226 / 7,463 / 2,339 | 12,066 / 20,636 / 5,053 | 46,587 / 71,225 / 17,931 |
| JointControl / S1 | 27,001 / 42,494 / 9,907 | 6,166 / 7,421 / 2,297 | 12,022 / 20,627 / 5,044 | 45,189 / 70,542 / 17,248 |
| JointTarget / S0 | 26,216 / 42,584 / 9,928 | 6,170 / 7,152 / 2,026 | 12,634 / 20,921 / 5,306 | 45,020 / 70,657 / 17,260 |
| JointTarget / S1 | 28,702 / 43,364 / 10,708 | 6,145 / 7,133 / 2,007 | 12,728 / 20,969 / 5,354 | 47,575 / 71,466 / 18,069 |
| Selected / S0 | 28,652 / 43,923 / 11,482 | 6,077 / 7,392 / 2,261 | 12,217 / 20,733 / 5,129 | 46,946 / 72,048 / 18,872 |
| Selected / S1 | 29,053 / 44,081 / 11,640 | 6,168 / 7,445 / 2,314 | 12,642 / 20,916 / 5,312 | 47,863 / 72,442 / 19,266 |

The S0 replay differs from the published S0/R2 benchmark by 0/−2/+9 native points across D28/calibration/retrospective. Its fixed full differences are +3/−1/0 and fixed lumbar differences are +3/−1/0. The corresponding S1 native differences are −11/0/−19. In s0015, for example, the checkpoint hash, XYZ and vertex IDs match exactly, with maximum semantic-probability difference 0.0101 and embedding-coordinate difference 0.00361 from the archived GPU arrays. Admission and clustering are sensitive to these changes. Published masks remain authoritative for preservation and advancement.

#### Representation capacity and transmission

| Checkpoint / route | Retrospective cluster / candidate / actual | Representation / generation / selection gaps | Unclustered / mixed | Lumbar→Sacrum / ≥0.90 | Strict-50 / Strict-75 |
| --- | ---: | ---: | ---: | ---: | ---: |
| E3 / S0 | 13,897 / 12,870 / 12,217 | 900 / 1,027 / 653 | 615 / 285 | 432 / 259 | 222 / 210 |
| E3 / S1 | 13,991 / 13,290 / 12,642 | 806 / 701 / 648 | 511 / 295 | 432 / 259 | 222 / 210 |
| E4 / S0 | 14,264 / 13,117 / 12,300 | 533 / 1,147 / 817 | 380 / 153 | 222 / 104 | 226 / 219 |
| E4 / S1 | 14,347 / 13,179 / 10,981 | 450 / 1,168 / 2,198 | 293 / 157 | 222 / 104 | 225 / 219 |
| JLong / S0 | 14,169 / 12,847 / 12,240 | 628 / 1,322 / 607 | 330 / 298 | 154 / 82 | 218 / 211 |
| JLong / S1 | 14,316 / 13,125 / 12,192 | 481 / 1,191 / 933 | 256 / 225 | 154 / 82 | 218 / 211 |
| JointControl / S0 | 13,925 / 12,916 / 12,066 | 872 / 1,009 / 850 | 571 / 301 | 398 / 245 | 218 / 209 |
| JointControl / S1 | 14,006 / 12,977 / 12,022 | 791 / 1,029 / 955 | 478 / 313 | 398 / 245 | 219 / 210 |
| JointTarget / S0 | 13,906 / 13,255 / 12,634 | 891 / 651 / 621 | 607 / 284 | 427 / 263 | 220 / 210 |
| JointTarget / S1 | 13,992 / 13,353 / 12,728 | 805 / 639 / 625 | 507 / 298 | 427 / 263 | 220 / 208 |
| Selected / S0 | 13,897 / 12,870 / 12,217 | 900 / 1,027 / 653 | 615 / 285 | 432 / 259 | 222 / 210 |
| Selected / S1 | 13,991 / 13,290 / 12,642 | 806 / 701 / 648 | 511 / 295 | 432 / 259 | 222 / 210 |

E4/S1 falls seven points short of a 97% retrospective cluster oracle and 155 short of 98%. E4/S0 recovers 366 oracle points over published R2/S0, with a larger gain in correctable representation than in emitted numbering. The E4/S1 gap from Candidate Oracle to output is 2,198 points. E4/S1 has 222 lumbar-to-Sacrum errors compared with 432 in the E3 replay. Its retrospective nearby-pair embedding AUROC is 0.8435, compared with 0.8376 for E3 and 0.8228 for J-Long. Mixed-geometry training and the resulting checkpoint differ together. The experiment does not identify which historical training change produced these differences.

JointTarget/S1 reaches the best retrospective candidate ceiling of 13,353, 409 short of 93%, and an actual result of 12,728, 590 short of 90%. Its gain over published R2/S0 is 94 cluster-oracle points, 513 Candidate Oracle points and 520 actual points. The retrospective gains over published V25.1/S1 shrink to 6, 55 and 67 points respectively. It gains 225 fixed lumbar bins against R2 on that cohort, with 364 gains and 139 previously correct bins damaged. JointControl/S1 improves retrospective nearby embedding AUROC to 0.8650. JointTarget/S1 reaches 0.8635 with 427 lumbar-to-Sacrum errors, of which 263 are at confidence 0.90 or higher. The E3 replay has 432 and 259 respectively. The targeted package therefore shows no convincing improvement in high-confidence routing errors or in pair separation beyond matched joint optimization despite a larger retrospective candidate pool.

#### Preservation and Sacrum safeguards

| Arm | Cohort | R2 full / lumbar | E0 full / lumbar | New catastrophes vs R2 | Paired fixed lumbar Δ vs R2, 95% interval |
|---|---|---:|---:|---|---|
| JointControl/S1 | D28 | 94.854% / 81.723% | 91.030% / 72.320% | s0720, s1374, s1029, s0058 | -18.87 to -0.91 pp |
| JointControl/S1 | calibration | 99.364% / 98.276% | 96.560% / 89.599% | None | +0.19 to +2.23 pp |
| JointControl/S1 | retrospective | 98.886% / 96.257% | 96.956% / 90.234% | None | -3.74 to +1.02 pp |
| JointTarget/S1 | D28 | 96.767% / 88.780% | 92.939% / 78.753% | s1029 | -10.49 to +0.75 pp |
| JointTarget/S1 | calibration | 95.563% / 85.765% | 92.870% / 77.418% | None | -29.08 to +1.76 pp |
| JointTarget/S1 | retrospective | 99.214% / 97.290% | 97.444% / 91.920% | None | -0.53 to +8.03 pp |
| E4/S1 | D28 | 98.085% / 94.259% | 93.454% / 82.316% | None | -3.88 to +1.45 pp |
| E4/S1 | calibration | 93.223% / 79.929% | 95.478% / 86.953% | None | -30.84 to +14.49 pp |
| E4/S1 | retrospective | 94.294% / 81.985% | 94.889% / 83.717% | s0344 | -25.27 to +6.76 pp |
| Selected/S1 | D28 | 99.736% / 98.998% | 94.179% / 84.574% | None | -0.46 to +2.41 pp |
| Selected/S1 | calibration | 99.959% / 99.867% | 96.671% / 89.781% | None | +0.26 to +4.07 pp |
| Selected/S1 | retrospective | 99.494% / 97.953% | 97.385% / 91.797% | None | -1.02 to +7.73 pp |

The retrospective JointTarget/S1 lumbar interval is −0.53 to +8.03 percentage points. It preserves 97.29% of R2's previously correct lumbar labels and 98.72% of the published S1's. On D28 the same arm loses 771 fixed lumbar bins and produces a new catastrophe on s1029 relative to R2. JointControl/S1 loses 1,572 D28 fixed lumbar bins with a paired interval of −18.87 to −0.91 percentage points and four new catastrophes. The individual E0 catastrophe lists and all 12 comparisons are in the gate receipt.

Retrospective Sacrum macro precision/recall/F1 are 98.89/98.67/98.77% for the E3 replay, 99.42/97.88/98.65% for E4, 98.97/98.54/98.75% for JointControl and 98.90/98.68/98.78% for JointTarget. JointControl and JointTarget change the raw cranial edge by up to 8.55 and 13.45 mm on D28 and each loses one raw D28 anchor. Their maximum selected-anchor error increases are 16.01 and 19.30 mm on D28. Retrospective raw edge shifts reach 0.19 and 3.30 mm respectively. The selected-anchor error increases reach 0.11 mm for both on that cohort.

The representation-only advantage of E4 is real on retrospective geometry. The largest joint-training advantage on retrospective numbering comes with mixed cohort results, inadequate preservation and anchor regressions. JointTarget/S1 and E4/S0 remain useful diagnostic comparisons. Subsequent scientific work can use the archived E4 checkpoint as a retrospective representation control and should validate changes in embeddings as well as semantic routing, candidate availability and anchor stability.


### Difficult cases

Each entry gives cluster oracle, Candidate Oracle, actual native and fixed lumbar correct counts, in that order. All comparisons share the same A2 geometry.

| Anatomy | R2/S0 | V25.1/S1 | E4/S0 | JointControl/S1 | JointTarget/S1 |
|---|---:|---:|---:|---:|---:|
| s1372 | 1,028 / 614 / 83 / 41 | 1,039 / 621 / 2 / 1 | 1,119 / 515 / 13 / 9 | 1,052 / 629 / 9 / 4 | 1,048 / 626 / 8 / 4 |
| s1233 | 1,332 / 779 / 697 / 286 | 1,345 / 1,198 / 1,198 / 476 | 1,424 / 905 / 617 / 206 | 1,324 / 788 / 457 / 199 | 1,320 / 1,179 / 1,179 / 466 |
| s0727 | 753 / 717 / 717 / 372 | 766 / 706 / 706 / 376 | 847 / 845 / 845 / 400 | 755 / 744 / 744 / 383 | 746 / 735 / 735 / 383 |
| s1395 | 832 / 799 / 795 / 241 | 843 / 809 / 809 / 246 | 846 / 840 / 835 / 267 | 852 / 824 / 824 / 252 | 860 / 825 / 825 / 257 |
| s1383 | 1,686 / 1,685 / 1,685 / 789 | 1,691 / 1,690 / 1,689 / 789 | 1,708 / 1,707 / 1,702 / 800 | 1,698 / 1,696 / 1,694 / 790 | 1,691 / 1,688 / 1,687 / 788 |
| s1123 | 1,170 / 86 / 0 / 0 | 1,193 / 178 / 0 / 0 | 1,133 / 197 / 0 / 0 | 1,193 / 644 / 0 / 0 | 1,178 / 523 / 23 / 4 |
| s1379 | 1,932 / 1,928 / 4 / 1 | 1,944 / 1,629 / 208 / 106 | 1,942 / 1,942 / 2 / 0 | 1,951 / 1,940 / 209 / 107 | 1,945 / 1,934 / 209 / 107 |
| s1391 | 888 / 887 / 2 / 0 | 893 / 891 / 2 / 0 | 888 / 888 / 2 / 0 | 893 / 893 / 2 / 0 | 888 / 871 / 2 / 0 |
| s1405 | 1,321 / 898 / 898 / 302 | 1,342 / 1,075 / 805 / 258 | 1,322 / 899 / 899 / 302 | 1,324 / 826 / 739 / 238 | 1,309 / 805 / 725 / 229 |
| s0344 | 1,504 / 1,493 / 1,493 / 707 | 1,513 / 1,500 / 1,500 / 709 | 1,504 / 1,504 / 1,489 / 607 | 1,512 / 1,498 / 1,498 / 695 | 1,511 / 1,498 / 1,498 / 705 |

- **s1372.** The original 65 Sacrum-routed lumbar omissions fall to 57 for JointControl/S1 and 58 for JointTarget/S1. Both retain cross-level mixing, with 92 minority points overall in each arm. Both beat the published S1 candidate ceiling of 621. JointControl/S1 still selects only 9 correct points. Its cluster oracle of 1,052 remains below archived J-Long/S0 at 1,116 and E4/S0 at 1,119. The E4 replay emits 13 points, one above the prior E4 GPU record. The dominant mixed cluster changes from 71 L2 / 64 L3 points in E3/S0 to 68 / 64 in each trained S1 arm. E4/S0's dominant mixed cluster has 69 / 2. All within-cluster positive and negative pair combinations give embedding AUROC 0.947 for E3/S0 and 0.952 for each trained arm, with XYZ AUROC about 0.989. This within-cluster calculation uses a different pair population than V24's nearby hard-negative audit. It shows that modest aggregate separation changes do not prevent G0 from retaining the same L2/L3 mixture.
- **s1233.** JointTarget/S1 recovers most of V25.1/S1's numbering gain for this case with 1,179 correct native points and 466 lumbar bins. JointControl/S1 falls to 457 and 199. The untrained E4/S0 representation reaches an oracle of 1,424 and emits 617 native correct points, illustrating the downstream gap.
- **s0727, s1395 and s1383.** E4/S0 improves all three ceilings and actual numbering over R2/S0 on these cases. JointControl/S1 improves actual native numbering on all three. The available gain varies across representation, candidate generation and selection.
- **s1123.** The candidate ceiling increases from 86 to 644 under JointControl/S1 while emitted correctness stays zero. The same arm produces a strong candidate on **s1379** and emits 209 of 1,940 achievable points. On **s1391**, 893 correct points are available to JointControl/S1 and 2 reach the final map.
- **s1405 and control s0344.** The two trained S1 variants lose fixed lumbar correctness on both cases relative to R2/S0. On s1405 their candidate ceilings also fall. On s0344 the two trained candidate ceilings both exceed R2/S0.

### 3.4 Reading it

- All 44 anatomy cases are development-exposed. Retrospective results cannot establish genuinely unseen performance.
- The 90% retrospective native aspiration requires 13,318 correct points. An oracle alone cannot satisfy it.
- No new topology, candidate-ranking policy or threshold is fitted in V26.

### 3.5 Files

| File | Contents |
|---|---|
| [Per-anatomy CSV](PHASE1_MODEL_B_V26_PER_ANATOMY.csv), [cohort CSV](PHASE1_MODEL_B_V26_PER_COHORT.csv) | Matched domains, confusion, instance quality, gaps, anchor protection and preservation |
| [Retrospective heatmap](PHASE1_MODEL_B_V26_RETROSPECTIVE_HEATMAP.png) | Actual native, Candidate Oracle and Perfect Cluster Oracle for the 12 retrospective anatomies |
| [Difficult cases](PHASE1_MODEL_B_V26_DIFFICULT_CASES.json), [gate receipt](PHASE1_MODEL_B_V26_DECISION.json) | Local measured mixing and end-to-end gate |

## 4. Replay and artifacts — do the graphs and labels remain arm-local?

**Criterion.** Verify all 44 scene indices, actual actor graph, candidate and Sacrum display, calibrated B-mode, and separate reference loading. Run regression, Chromium and ZIP verification.

### 4.1 Method

Extend the existing Reconstruction selector with frozen controls and model–routing combinations. Use each arm's measured membership, graph, candidate and numbered assignment. Display recovered support relative to V25.1 S0. Actor predictions exclude evaluator labels. Reference loads the oracle and spatial labels separately.

### 4.2 Setup

```bash
bash hpg/jobs/stage1_model_b_v26.sbatch "$RUNTIME" "$ROOT" "$OUT" tests
bash hpg/jobs/stage1_model_b_v26.sbatch "$RUNTIME" "$ROOT" "$OUT" viewer
python -m workflows.multi_anatomy.stage1_landmark_v26_review "$ROOT" "$OUT" package
```

`RUNTIME=/blue/lampotan/share/vinhnguyen1/cssalt-sonogym-runtime`.

### 4.3 Results

The regression job `55625058` passed 450 tests. This includes 438 landmark, evaluation and routing tests and 12 Model A regression tests. The export and Chromium job `55625623` completed successfully in 3:25. Export validated exact measured arrays in 440 unique case payloads and 12 checkpoint and routing choices per case, including the Selected alias. The static check verified all 44 final clouds and 37,405 frame slots. Chromium loaded all 44 V26 default cases and all 12 V26 choices on s1372, exercised the measured graph and recovery display, and verified separate evaluator requests. The calibrated B-mode checks covered five recorded cases, native atlas pixel equality, physical ticks, native and trapezoid modes, desktop and mobile display, playback and scrubbing. Heatmap regeneration job `55628183` completed successfully.

The offline release is `/orange/lampotan/shared/vinhnguyen1/sonogym-v26/MODEL_B_V26_TARGETED_FINE_TUNING_REVIEW.zip`. Its adjacent `.zip.sha256` receipt pairs the stable filename with the verified digest. The release includes the viewer, reference layers, raw per-arm receipts, all training curves, weights, and the recursive SHA-256 manifest.

### 4.4 Reading it

- Entry point `viewer/index.html`.
- The full reproducibility bundle, checkpoint weights and current metrics are preserved on Orange.

### 4.5 Files

| File | Contents |
|---|---|
| `MODEL_B_V26_TARGETED_FINE_TUNING_REVIEW.zip` | Offline Pipeline Replay and receipts |
| `review/manifest.json`, `verification/browser-audit.json` | Geometry alignment and browser coverage |
| [Job receipts](PHASE1_MODEL_B_V26_JOBS.psv) | Slurm state, runtime, exit status and allocated resources |
