# V40-A real-supervised surface adaptation

The study uses nested leave-one-subject-out (LOSO) validation on previously exposed Cavalcanti participants. Physical surface precision, recall and F1 are measured against available cortical traces. Predictions and participant-level research measurements stay in the ignored cluster artifacts.

## 1. Data qualification — can the historical annotation archive support adapted fits?

`data.py` uses the archived V39 calibration, raster adapter and MetaImage frame join.

**Criterion.** Every used archive must match its catalogue checksum. All records belonging to the outer held participant stay outside fitting, calibration and inner validation.

### 1.1 Method

- Use the annotation-embedded scanner images, joined by the native archive frame keys. The existing adapter reverses MetaImage rows once and uses the fixed 780 × 390 pixel viewport with modality-specific pixel spacing. Paired image and trace coordinates are converted through the same scanner geometry.
- Retain the fixed 200 × 150 model lattice at 0.5 mm, bilinear grayscale sampling, native valid-raster mask and original per-image percentile normalization. Keep the superficial gel-pad pixels as image input and preserve the original cropping rule.
- Interpret mask code 2 as the reference trace. Allow every trace depth within 0.5 mm of a model depth center assigned to the corresponding lateral ray. Preserve disjoint depths as a set. Record raw reference coordinates for physical scoring, including multiple marked pixels in a single ray.
- The archive has zero confirmed-negative rays. Rays without mark support remain unknown during training and are omitted from the loss. Trace-free frames are omitted from the physical score, as in the locked evaluator. A predicted point away from the trace reduces agreement with the available annotation. Unknown-coverage caveats remain when interpreting precision.
- Build nine deterministic LOSO folds immediately after verifying archive coverage of all nine subjects. Sort the nine native identifiers. Fold i is test and the index (i+1) modulo nine is validation. The other seven participants supply fitting data. Group every person's handheld and robotic acquisitions in the same partition. Normalize per image without fitting population statistics. Choose checkpoints and thresholds only on the inner subject.
- Balance sampling by participant, then modality within a participant, then scan and frame. Use fixed training seed 40025 plus 100 times the fold index, ratio-preserving balanced sampling and no test-side augmentations.

### 1.2 Setup

| Item | Value |
|---|---|
| Source | Cavalcanti, KU Leuven RDR V10, DOI 10.48804/3XPCAE, inherited catalog and local bundles verified against catalogue checksums |
| Annotation reader | V39 `model_a/depth_candidates.py` and archived V4 evaluator, published V39 commit `72cf1dd9acaf26737048ebfb39fdc4dd5e05a766` |
| Commands | `bash experiments/multi_anatomy/stage1_v40/model_a_adaptation/runtime.sh data` and `bash experiments/multi_anatomy/stage1_v40/model_a_adaptation/runtime.sh test_supervision` |
| Prep job | Slurm 56193451, 2 CPUs, 8 GB, time limit 20 min, actual 9 min 49 s |
| Output | `artifacts/stage1-v40/model_a_adaptation/cache/manifest.json`, SHA-256 `7a213f3ee6f16c05a551a7c98068168c8d25a3cfc61dbcb3392afb0deeafda8d` |
| Physical metric | V39 bidirectional nearest physical distances from admitted predictions to cortical reference points, evaluated at 0.5, 1, 2, 3 and 5 mm |

### 1.3 Results

| Item | Count |
|---|---:|
| Catalog label bundles | 18 |
| Verified available bundles | 17 |
| Participants retained | 9 |
| Positive-reference frames / archived frames | 5,707 / 5,874 |
| Ray columns with positive support | 144,912 |
| Positive columns with disjoint marked depth intervals | 998 |
| Valid model-depth alternatives | 645,945 |
| Marked reference pixels inside frozen viewport | 9,418,691 |
| Additional marked pixels outside the frozen viewport | 189,714 |

**Verdict.** The available archive supports nine outer subject folds. All 16 historically scored model-input arrays exactly match the archived V39 normalized float16 digest. One handheld pilot bundle remains unavailable and its missing scan is retained explicitly in the private manifest. Both publisher download URL variants returned a 9,409-byte login HTML response, which failed checksum verification. Training therefore uses only the 17 verified archives. The pilot participant's verified robotic sweep remains eligible.

### 1.4 Reading it

- The supervised cohort is project-level development data. The folds estimate internal cross-validation performance. Independent confirmation requires prospectively unused participants.
- Fold 0 has no accessible handheld sweep. The other missing modalities follow the verified acquisition inventory. Metrics retain all eligible held-out observations within the reported protocol.
- Verify checkpoint initialization and restrictions using the fit ledger. Replay uses original synthetic observations from the V4 fit-28 list only.

### 1.5 Files

| File | Contents |
|---|---|
| [data.py](data.py) | Checksum-verified archive join and private immutable split |
| [test_supervision.py](test_supervision.py) | Set-valued target, unknown-ray gradient and split regressions |
| [runtime.sh](runtime.sh) | Pinned cross-version adapter and environment setup |

## 2. Adaptation — does simulation initialization improve held-out surface agreement?

`train.py` runs the model and saves one immutable fit receipt and frozen evaluation per completed fold. `report.py` aggregates by protocol and participant.

**Criterion.** Compare with V4 A at its frozen operating point. Five percentage points is the minimum meaningful real F1 change and ten is the primary research objective. Verify the precision–recall trade and keep deployment promotion separate.

### 2.1 Method

- The scratch and pretrained methods use the 46,382-parameter WideSurfaceUNet family with identical positive set supervision. The categorical objective is the log mass of all valid depth and NONE categories minus the log mass of the marked-depth set. Use only supported rays and preserve the NONE competitor.
- Train with AdamW, 16 real frames per update, 1,024 balanced real exposures per epoch, weight decay 0.0001, cosine decay, BF16 forward passes on L4, float32 loss and gradient clipping at 10. Record numerical checks, LR, accepted updates and real/sim exposure counts.
- Evaluate every fourth positive frame in the inner person for checkpoint selection and all positive frames in that person for threshold selection. Macro-average the modalities present in the inner person. Freeze the selected threshold before the outer score.
- The dense alternative uses the same compact 2D feature architecture with independent sigmoid depth-map logits. The dense loss uses masked BCE and Dice in the observed axial trace neighborhoods. BCE compares marked pixels with the local complement along the same ray within 2 mm of a mark. This local discrimination objective does not qualify unmarked rays, crop areas or distant depths. The fixed decoding rule extracts the strongest valid local depth per column at the inner-calibrated probability threshold.
- Replay arms append one simulated frame per real frame in the same update, using frozen visible-surface and NONE labels where qualified by the simulation dataset. A4 runs the exact number of real exposures realized by A3 on that fold and uses the same initial schedule. Every replay fit checks exposure equality explicitly while doubling the total processed examples.
- The extra gradual, replay and efficiency arms use predeclared availability-selected outer folds 1, 2 and 6, each with both primary modalities. They compare the same inner and test people as their matched full-LOSO controls. A6 preselects the V4 A full fine-tuning architecture, chooses nested 1/2/4-subject subsets using fixed seeded order on the other seven subjects, and retains the same real-exposure target budget.
- The frozen detector controls retain their operating points. Adjusted test-set threshold curves and precision at historical recall are retrospective diagnostics. They never choose an outer operating point.
- Sim retention uses 48 evenly spaced frames each from the first four original held and four additional held V4 anatomy IDs, comparing archived V4 A against trained folds selected before seeing outcomes. Preserve the archived simulation POSITIVE/NONE/IGNORE scorer and show both .45 and the real-selected operating point.

### 2.2 Setup

| Arm | Architecture and initialization | Epochs / patience | Fitting LR | Outer evaluation planned |
|---|---|---|---|---|
| Scratch categorical | Wide U-Net random | 50 / 8 | 0.001 | 9 |
| Full fine-tune | Wide U-Net V4 A | 30 / 6 | encoder 0.00003, decoder 0.0003 | 9 |
| Gradual | V4 A, first two encoder blocks initially frozen, release after three and six epochs | 30 / 6 | same as full | 3 |
| Dense | Wide U-Net sigmoid map random | 40 / 8 | 0.0003 | 9 |
| Replay λ0.25 / λ1 | V4 A plus original matched synthetic fitting examples | A3 realized per fold | same as full | 3 each |
| Data efficiency 1/2/4 | V4 A full fine-tune, predeclared nested fit subsets | 30 / 6 | same as full | 3 each |

```bash
base=experiments/multi_anatomy/stage1_v40/model_a_adaptation
sbatch "$base/fit.sbatch" scratch --save-distribution
sbatch "$base/fit.sbatch" finetune --save-distribution
sbatch "$base/fit.sbatch" dense --save-distribution
sbatch "$base/fit.sbatch" gradual --fold 1 --fold 2 --fold 6
sbatch "$base/fit.sbatch" replay025 --fold 1 --fold 2 --fold 6
sbatch "$base/fit.sbatch" replay100 --fold 1 --fold 2 --fold 6
sbatch "$base/efficiency.sbatch"
```

The actual account schedule is serial within each 2-CPU / 1-L4 lane. Use the existing job receipts and dependencies to reproduce a resource-safe schedule. The frozen controls use `bash "$base/runtime.sh" train --method controls --device cpu`. The initial pilot and controls failed while an archived V4 module imported an adaptation file with the same flat module name. The runtime launcher repaired source ordering before either recovered job fit a model. The original jobs 56193711 and 56193978 produced no model. Recovered pilot 56194911 and controls 56194912 provide those measurements. Full scratch 56193712 waits on the recovered pilot, full fine-tune 56193713 follows scratch. Dense 56194951 runs on the second lane after Sacrum refinement 56194922. Gradual 56195260 occurs after integration 56195210. A4 jobs 56195261 and 56195262 run sequentially after the completed A3 folds and the prior variant. A6 and simulation retention are in 56195278 after the replay chain.

### 2.3 Results

| Complete nine-fold model | Perpendicular robot P / R / F1 | Handheld P / R / F1 | Robot Δ F1 [paired 95% CI] | Handheld Δ F1 [paired 95% CI] |
|---|---:|---:|---:|---:|
| Frozen V4 A | 20.64 / 59.62 / 30.49% | 20.82 / 67.58 / 31.66% | reference | reference |
| Real-only categorical | 62.85 / 73.39 / 67.11% | 57.74 / 78.60 / 66.29% | +36.62 [30.72, 42.38] pp | +34.62 [27.84, 40.38] pp |
| Full V4 A fine-tune | 58.58 / 82.11 / 68.32% | 53.08 / 82.17 / 64.36% | +37.83 [33.10, 42.73] pp | +32.69 [27.37, 37.20] pp |
| Real-only dense | 39.20 / 86.31 / 53.14% | 32.44 / 88.84 / 47.30% | +22.65 [16.34, 29.01] pp | +15.64 [11.08, 20.20] pp |

Seven subjects contribute perpendicular robot results and six handheld results in the full accessible cohort. The historical 16-scan cohort independently reproduces V4 A F1 of 31.79% robot and 31.66% handheld. On that subset the scratch and full fine-tune reach 66.09% and 68.06% on robot. Handheld scientific comparisons are unchanged by that protocol filter. The nine subjects contribute at least one eligible sweep across all protocols.

Matched fine-tuning versus scratch is +1.21 pp [−1.33, 3.86] robot and −1.93 pp [−4.29, 0.23] handheld on the full cohort. Fine-tuning favors recall. The observed precision advantage of scratch exceeds the advantage of dense when comparing the same subset. Both categorical methods clear the desired +10 pp on each modality while improving recall versus V4 A.

**Verdict.** Real supervision clears the research target on internal cross-validation, including scratch. The matched pretrained comparison does not establish a F1 advantage over scratch. Dense produces a higher-recall alternative with lower precision and F1 at its selected operating point.

### 2.4 Reading it

- Public tables use aggregate subject groups and avoid participant, scan and native study identifiers. Private folds, original scan counts, prediction arrays and visual examples remain in cluster artifacts.
- The full adapted controls use checksum-identified source weights. Different optimization budgets realized by early stopping remain visible.
- The secondary three-fold results must be read as bounded matched experiments. They neither substitute for nine-fold primary comparisons nor constitute independent confirmation.

### 2.5 Files

| File | Contents |
|---|---|
| [train.py](train.py) | Nested LOSO fitting, frozen control re-evaluation and fold-sealed checkpoints |
| [report.py](report.py) | Paired bootstrap (10,000 participant resamples), metrics and subgroup records |
| [represent.py](represent.py) | Private outer-prediction panels and participant-aggregate curves |
| [simulation_audit.py](simulation_audit.py) | Preselected held-simulator surface retention |
| [calibration.py](calibration.py) | Proxy ECE/Brier for trace agreement on qualified annotated rays |
| [results/real_operating.csv](results/real_operating.csv) | Macro/pooled real surface outcomes at the fitted operating points |
| [results/real_paired.csv](results/real_paired.csv) | Paired uncertainty and leave-one-subject-out sensitivity |
| [results/real_matched_pr.csv](results/real_matched_pr.csv) | Retrospective finite-grid precision–recall comparisons |
| [results/fit_ledger.csv](results/fit_ledger.csv) | Checkpoint, manifest and initialization hashes |
| `artifacts/stage1-v40/model_a_adaptation` | Internal checkpoints, fold manifests, distributions, histograms, subject metrics and image overlays |

## 3. Multi-domain retention and real annotation efficiency

`simulation_audit.py` measures what remains on V4 held anatomy after adapting. `efficiency.sbatch` compares prespecified nested fitting subject subsets and evaluates the sim retention sample.

**Criterion.** Compare real performance on the identical three availability-selected test folds. Compare clean-simulation retention at the same 0.45 decoder threshold, reporting real-calibrated operation separately.

### 3.1 Method

The secondary comparison intentionally holds evaluation participants and calibration folds fixed. Simulation replay has the same realized number of real examples, real batches and optimizer steps as the corresponding A3 fit. It adds equally many simulated examples from the frozen V4 fitting list. A6 matches the same architecture, initialization, folds and real epoch exposure budgets while limiting the eligible fitting participants. Run one prespecified nested subject ordering per outer fold.

### 3.2 Setup

| Item | Identifier |
|---|---|
| A6 and simulation retention | Slurm 56195278, `sbatch .../efficiency.sbatch`, after both replay variants |
| A3.2 | Slurm 56195260, gradual 3 fits |
| A4 | Slurm 56195261 and 56195262, 3 fits each, 39,936 real plus 39,936 simulated exposures and 2,496 updates per lambda |
| Dominant simulated condition | Four V4 independent-held development anatomies × 48 fixed archived frames with the qualified visible-surface and NONE target mask |
| Other simulation control | Four V4 historical-held anatomies × 48 fixed archived frames |
| Thresholds | Fixed 0.45 versus the already selected real inner operating point |
| Compute | 45 completed fits, 0.4433 allocated L4-hours, 1.3078 allocated CPU-core-hours across Model A jobs including two short recovered launcher failures |

### 3.3 Results

| Three real folds with both modalities | Robot F1@1 mm | Handheld F1@1 mm |
|---|---:|---:|
| Full V4 A fine-tune | 67.65% | 66.37% |
| Gradual unfreezing | 67.51% | 67.13% |
| Mixed replay λ=0.25 | 68.24% | 66.92% |
| Mixed replay λ=1 | 67.23% | 66.62% |
| Fine-tune with one subject | 63.63% | 62.02% |
| Fine-tune with two subjects | 65.89% | 63.83% |
| Fine-tune with four subjects | 67.19% | 65.84% |
| Fine-tune with all seven fitting subjects | 67.65% | 66.37% |

| Fixed four-anatomy V4 independent-held simulation sample | Fixed .45 F1@1 mm | Real validation-selected F1@1 mm | NONE false-positive rate at .45 |
|---|---:|---:|---:|
| V4 A | 98.87% | 98.87% | 0.86% |
| Scratch, fold 1 | 34.29% | 8.13% | 32.89% |
| Full fine-tune, fold 1 | 77.27% | 78.77% | 64.42% |
| Mixed λ=.25, same fold 1 | 97.83% | 96.51% | 1.02% |
| Mixed λ=1, same fold 1 | 98.73% | 97.81% | 0.43% |

The prespecified fold 0 also shows clean-simulation loss for scratch (50.24% at .45), fine-tune (76.33%) and dense (38.37%). At the same .45 rule, mixed λ=1 recovers the fold 1 fine-tune retention loss to a residual −0.14 pp against the frozen V4 A, with a paired four-anatomy interval [−0.26, −0.02] pp. At the separately selected real threshold the loss is 1.06 pp. On the three matched real folds, λ=.25 changes F1 by +0.58 pp robot and +0.55 handheld, and λ=1 by −0.42 pp and +0.25 pp. The paired comparisons remain too small for an independent claim.

Among the original-six-per-protocol controls, the threshold-grid diagnostic gives scratch precision 60.71% robot and 57.74% handheld at or above V4 A recall 63.03% and 67.58%. Fine-tuning reaches 58.26% and 53.08%. At or above V4 A precision 21.42% and 20.82%, scratch recall reaches 87.54% and 91.71%, and fine-tuning reaches 91.98% and 92.47%. Every subject reaches each individual baseline on the finite threshold grid. Those values are descriptive test curves. Actual outer deployment estimates use the fixed inner-calibrated cutoff.

**Verdict.** Replay preserves much more of the sampled clean-simulation surface behavior with little change in the three-fold real comparison. The A6 point estimates rise with more real subjects. Their comparison does not isolate the benefit of pretraining at low annotation counts because all A6 arms use the same V4 A initialization.

### 3.4 Reading it

- A relatively large real gain can coexist with a severe clean-simulation loss. The real archive lacks qualified NONE ray labels. On the sim sample, the categorical real-only objective changes the separation of strong surfaces and explicit NONE, especially at the original operating cutoff.
- The dense loss only contrasts pixels within short trace neighborhoods. It has the highest real recall at its selected cutoff with lower precision than the categorical alternatives, and its clean-simulation false positives are especially pronounced.
- ECE10 and Brier are defined for agreement to a marked trace within an annotated ray. They do not establish calibration of absolute bone presence in unannotated image regions. On the three-fold subset, A3 ECE was 0.030 robot and 0.016 handheld. λ=.25 gave 0.032 and 0.014. λ=1 gave 0.038 and 0.020.
- Subject-level resampling gives conditional internal-study paired uncertainty. With three subjects, even a narrow interval cannot establish external validity. The additional V4 simulation anatomies are previously evaluated V4 data, not new independent V40 cases.

### 3.5 Files

| File | Contents |
|---|---|
| [results/training_budget.csv](results/training_budget.csv) | Aggregate fit counts, training exposures, updates and measured validation/evaluation wall time |
| [results/slurm.psv](results/slurm.psv) | Successful and recovered scheduling ledger |
| [results/frozen_checkpoint_hashes.json](results/frozen_checkpoint_hashes.json) | Frozen A2 and V4 A control weights |
| [results/simulation_retention.csv](results/simulation_retention.csv) | Held simulated anatomy macro, paired uncertainty and NONE errors |
| [results/candidate_calibration.csv](results/candidate_calibration.csv) | Proxy calibrated surface agreement on marked rays |
| [results/training_curves.png](results/training_curves.png) | Mean fitting and inner-validation trajectories across the nine outer folds of each primary fit family |
| `artifacts/stage1-v40/model_a_adaptation/examples_private` | Held success/failure examples rendered from actual outer predictions |
| [results/executed_sources.csv](results/executed_sources.csv) | Batch-time hashes of the executed V40-A source files |
