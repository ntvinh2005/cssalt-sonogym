# V41-A1 real annotation efficiency

The experiment tests whether simulation initialization and replay change the real annotation requirement. This is internal LOSO on the 17 checksum-qualified V40 bundles from nine previously exposed subjects.

## 1. Matched fitting and annotation cost

`engine.py` keeps the V40 calibrated scanner raster, set-valued marked-depth objective, WideSurfaceUNet and physical 1 mm surface scorer.

**Criterion.** Compare held-subject macro F1 among scratch, V4 A initialization and V4 A plus 50/50 simulation replay at λ=1. An exploratory noninferiority finding requires the paired lower bound above −2 percentage points against the prespecified comparator. Report fitting and validation participants separately.

### 1.1 Method

- Preserve all nine outer and distinct V40 inner-validation subjects. Inner validation chooses the epoch and operating threshold.
- Allocate three prespecified nested subsets of 1, 2 and 4 fitting participants. Every subset starts with a distinct participant with both modalities, and the pairs and quartets also differ across repeats. The same all-seven fit serves as the high-dose reference per arm and fold. Report 2, 3, 5 and 8 labeled participants after counting the additional inner validator.
- Sample 768 real images per epoch at batch 16 for eight epochs, using subject then modality then scan balancing. The optimized real exposure sequence is identical within each matched fold and subset across all arms. Replay adds exactly the same number of simulated images from the original V4 fit-28 bank. All arms use 384 steps. A fixed cosine schedule starts at 0.0003. At seven fitting subjects the role-specific ablation uses historical V40 scratch 0.001 versus pretrained encoder 0.00003 and head 0.0003 while retaining the same eight-epoch budget.
- Score checkpoints at epochs 2, 4, 6 and 8 on every fourth inner positive frame. Recalibrate the selected checkpoint across all positive inner frames on a fixed nine-point threshold grid. Outer full-frame admission uses the selected threshold, valid raster and NONE competitor.
- The physical scorer uses exact correspondence within 1 mm. The native cortical trace sets prove what falls within the Euclidean radius of each possible model column. The parity test reproduces V40 cKD counts on 12 robot and handheld frames at all nine thresholds before fitting. Unknown unmarked rays are excluded from training.
- Pool counts per subject and protocol, then average F1 within subject across the three repeats. Bootstrap 10,000 paired subject draws. Repeated folds and frames supply no additional subjects.

### 1.2 Setup

| Item | Value |
|---|---|
| Frozen cache | V40 `artifacts/stage1-v40/model_a_adaptation/cache/manifest.json`, SHA-256 `7a213f3ee6f16c05a551a7c98068168c8d25a3cfc61dbcb3392afb0deeafda8d` |
| Scope | 270 primary fits across nine folds and 27 full-seven role-specific schedule fits |
| Optimizer | Fused AdamW, 0.0001 weight decay, BF16 forward/float32 loss, norm clipping 10 |
| Allocation | `anest-dept`, one L4 and two CPU cores per job |
| Outputs | `artifacts/stage1-v41/data_efficiency`. Native identifiers, images and checkpoints remain internal. |
| Job sequence | 56206173, 56205300, 56205301, 56205302 |
| Recovered launcher | 56205299 aborted in preflight due to short integer test indices. The retry cast indices to long and passed before fitting. |

```bash
base=experiments/multi_anatomy/stage1_v41/data_efficiency
sbatch "$base/fit.sbatch" --only-fold 0 --only-fold 1 --only-fold 2
sbatch "$base/fit.sbatch" --only-fold 3 --only-fold 4 --only-fold 5
sbatch "$base/fit.sbatch" --only-fold 6 --only-fold 7 --only-fold 8
sbatch "$base/fit.sbatch" --schedule role_specific --without-small-sizes
```

Serial Slurm dependencies enforce the account limit. The recorded job-start logs contain source hashes. The parity and cache checksum gates must pass on every shard.

### 1.3 Results

All 270 primary fits and all 27 schedule ablation fits completed and were evaluated. The primary split, exposure budget and all checkpoint digests passed [the plan audit](results/plan_audit.json). The measured perpendicular robot macro uses seven held subjects and the handheld macro uses six. The study retains all nine outer folds and separately reports other robot sweeps.

| Fitting subjects | Labeled subjects including validation | Scratch robot / handheld F1 | V4 A initialization | V4 A plus λ1 replay |
|---:|---:|---:|---:|---:|
| 1 | 2 | 64.24 / 62.17% | 61.09 / 59.38% | 59.17 / 56.64% |
| 2 | 3 | 66.62 / 63.88% | 64.61 / 61.40% | 62.95 / 59.78% |
| 4 | 5 | 67.76 / 63.83% | 67.05 / 63.61% | 65.71 / 61.92% |
| 7 | 8 | 67.33 / 67.22% | 68.38 / 66.16% | 68.40 / 64.96% |

One-subject pretrained F1 is lower than matched scratch by 3.15 pp on robot (paired 95% CI [−6.41, −0.60]) and 2.79 pp on handheld ([−4.90, −0.59]). Relative to all-seven scratch, four-subject scratch is +0.43 pp [−1.18, +2.26] on perpendicular robot and −3.40 pp [−6.40, −0.46] handheld. Four-subject scratch clears the exploratory −2 pp lower-bound criterion for the robot subset. The handheld comparison and all reduced-dose pretrained or replay comparisons fail the same cross-modality criterion.

| Full-seven role-specific schedule | Perpendicular robot F1 | Handheld F1 |
|---|---:|---:|
| Scratch | 70.25% | 66.22% |
| V4 A initialization | 68.10% | 64.91% |
| V4 A plus λ1 replay | 67.93% | 64.13% |

At equal full-dose exposure, using the V40 scratch learning rate changes scratch relative to common-schedule scratch by +2.92 pp [0.76, 5.22] robot and −1.00 pp [−2.15, −0.13] handheld. Within that ablation the pretrained-minus-scratch effects are −2.14 pp [−3.89, −0.81] and −1.31 pp [−2.64, +0.41]. The direction depends on protocol and optimization regime. The limited ablation keeps all seven fitting subjects and does not estimate a learning-rate-by-dose interaction.

**Verdict.** The tested simulation initialization and replay do not reduce the real annotation requirement on both protocols. Fit budget and annotation labels include the additional validator. The large real gains over frozen V4 A are consistent with the independently repeated V40 supervised comparison within the same available cohort.

### 1.4 Reading it

- A reduction in fitting annotations still uses the labeled inner validator. One-subject fitting groups start from a person with both acquisition modalities, so the one-subject estimate applies to that annotation strategy. Outer evaluation labels stay out of fitting and calibration.
- Held-subject differences estimate internal protocol generalization. An independent prospective study is still required.
- Replay processes additional simulation cases while matching real examples and optimizer steps exactly.

### 1.5 Files

| File | Contents |
|---|---|
| [engine.py](engine.py) | Fixed LOSO fitting and physical surface scoring |
| [fit.sbatch](fit.sbatch) | Serialized training entry point |
| [aggregate.py](aggregate.py) | Participant-level statistics, label-cost accounting and paired intervals |
| [results/label_efficiency.png](results/label_efficiency.png) | Dose curves and participant-level bootstrap intervals |
| [results/operating.csv](results/operating.csv) | Macro F1, precision, recall and cohort distribution summaries |
| [results/paired.csv](results/paired.csv) | Paired differences, leave-one-subject sensitivity and exploratory noninferiority |
| [results/fit_budget.csv](results/fit_budget.csv) | Actual real and replay exposures, updates, and annotation pools including validation |
| [results/weights_manifest.csv](results/weights_manifest.csv) | Model and input manifest hashes without native subject identifiers |
| [V41-A2](../model_a_architectures/README.md) | Matched categorical architecture comparison |
| [results/slurm.psv](results/slurm.psv) | Executed A1/A2 Slurm jobs, including the initial failed preflight |
| [results/executed_sources.csv](results/executed_sources.csv) | Batch-time executable source SHA-256 values |

Across A1 and A2, 327 optimization fits were executed, of which 324 had outer tests and three were architecture-screen fits using inner validation only. Total allocated compute was 1.1858 L4-hours and 2.3717 CPU-core-hours, including the recovered initial runner failure. Computation outside the allocation was limited to source checks and read-only evaluation summaries.

## 2. One-participant sensitivity with a fixed operating rule

`no_validation.py` repeats A1's one-fitting-subject r0 memberships without using the inner validator's annotations for selecting weights or a cutoff. The held subjects, fitting subjects, initialization seeds and real exposure sequence match the corresponding r0 conditions.

**Criterion.** Measure performance under a protocol that uses labels from one fitting subject and requires no labeled inner validator. Compare real-only and simulation-initialized models and their original paired r0 conditions.

### 2.1 Method

Train both arms to final epoch 8 on the common AdamW schedule with 6,144 real examples and 384 optimizer updates in each fit. Emit the final weights and use fixed cutoff 0.45. The held participant's annotations enter only physical outcome evaluation. No inner-validation score is computed by this sensitivity. Roster safeguards keep the former validation subject outside the fitting set, so the comparison uses the exact same one-person membership as A1.

### 2.2 Setup

| Item | Value |
|---|---|
| Job | 56211797, completed 0:0 |
| Compute | 155 allocated L4 seconds and 310 allocated CPU-core seconds |
| Fitting inputs | Existing A1 one-person repeat 0 across nine held subjects |
| Annotation budget | One fitting person. Mean archived annotation frames 706 across the robot comparison folds and 691 across the handheld comparison folds |
| Control | Original matched r0 with the same one person plus a distinct labeled inner validator |
| Private outputs | `artifacts/stage1-v41/data_efficiency_no_validation` |

```bash
base=experiments/multi_anatomy/stage1_v41/data_efficiency
art=artifacts/stage1-v41
sbatch "$base/no_validation.sbatch"
python "$base/no_validation_report.py" "$art/data_efficiency" "$art/data_efficiency_no_validation" \
  ../cssalt-sonogym-v40/artifacts/stage1-v40/model_a_adaptation/cache/manifest.json "$base/results/no_validation"
```

### 2.3 Results

All 18 fits and their checkpoint hashes were verified. The robot-macro uses seven subjects and the handheld-macro uses six, with all nine folds represented across protocols.

| Matched policy and initialization | Robot P / R / F1 at 1 mm | Handheld P / R / F1 at 1 mm |
|---|---:|---:|
| One-person scratch, fixed epoch and cutoff | 43.85 / 81.94 / 56.62% | 38.03 / 82.58 / 51.39% |
| One-person pretrained, fixed epoch and cutoff | 35.81 / 87.28 / 50.55% | 32.70 / 88.47 / 47.55% |
| Same scratch fit cohort with inner validator | 59.65 / 70.99 / 64.20% | 53.38 / 75.14 / 62.12% |
| Same pretrained fit cohort with inner validator | 49.34 / 80.61 / 61.01% | 47.45 / 81.97 / 59.97% |

Under the fixed rule, pretraining changes F1 versus scratch by −6.06 pp [−6.99, −5.21] robot and −3.84 pp [−5.21, −2.50] handheld. The fixed-policy changes versus the matched inner-selected controls are −7.58 pp [−9.82, −5.46] and −10.73 pp [−15.20, −6.25] for scratch, and −10.45 pp [−11.73, −9.14] and −12.42 pp [−14.77, −9.84] for pretrained.

**Verdict.** The locked one-person operating rule raises recall while precision falls relative to inner-selected controls. This sensitivity preserves the disadvantage of simulation initialization under the tested one-person budget. Its change jointly removes epoch selection and threshold calibration, so it does not isolate a causal contribution of the validator annotation itself.

### 2.4 Reading it

- The archived r0 control adds a second annotated person to select the epoch and cutoff. Its mean total annotated frame counts are approximately 1,398 robot and 1,323 handheld.
- Held-subject paired intervals use the same acquisition qualification as the A1 primary comparison. They describe the exposed cohort.

### 2.5 Files

| File | Contents |
|---|---|
| [results/no_validation/operating.csv](results/no_validation/operating.csv) | Physical precision, recall, F1 and aggregate annotation costs |
| [results/no_validation/paired.csv](results/no_validation/paired.csv) | Nine-fold sensitivity comparisons across matched subjects |
| [results/no_validation/checkpoint_ledger.csv](results/no_validation/checkpoint_ledger.csv) | Verified fixed-epoch checkpoint hashes and execution receipts |
| [results/no_validation/slurm.psv](results/no_validation/slurm.psv) | Scheduled resource accounting for both arms |
