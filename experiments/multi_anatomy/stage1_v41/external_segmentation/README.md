# V41 external dense surface comparisons

## Result

The compact lumbar BCDU-Net adaptation gives the highest external-family F1 in this experiment. It remains below the subject-separated V40 categorical full fine-tune on both main protocols. ImageNet and UltraBones initialization improve handheld F1 relative to the same FPN trained from scratch. The supplied historical segmentation archives remain unscored because their physical pixel mapping could not be verified.

## 1. Released weights and matched dense adaptation

`run.py` evaluates the released UltraBones100k weights in a physically defined common frame and fits five dense controls with identical real splits and update opportunities.

**Criterion.** Compare subject-macro physical surface F1 at 1 mm on the two primary protocols. Report paired uncertainty against the same-architecture scratch FPN and the V40 controls.

### 1.1 Method

- Reuse the 17 checksum-qualified Cavalcanti archives, the same nine outer folds, seven fitting subjects and one distinct inner-validation subject per fold. That yields 5,707 qualified positive frames across all protocols, with 2,353 perpendicular robot frames from seven subjects and 2,031 handheld frames from six subjects. Qualification follows the archived V40 reference support, including the missing pilot handheld bundle.
- Use the calibrated 200 × 150 lattice at 0.5 mm. Sample scanner intensities on this lattice and divide by 255. Apply the released FPN intensity mean 0.17475836 and standard deviation 0.16475940 to every dense arm, resize to 256 × 256, and interpolate logits back to the same calibrated lattice. Scanner validity constrains prediction eligibility.
- Use a ResNet34-FPN with 23,149,121 parameters for all FPN arms. The released UltraBones weights are frozen at cutoff 0.50 in one arm. The trained variants use random weights, ImageNet encoder weights with RGB stem channels summed for grayscale, the released UltraBones weights, or SonoGym simulation pretraining. No rate or threshold is selected on an outer test subject.
- Train one compact 549,121-parameter BCDU-Net inspired by the lumbar segmentation architecture. It has densely concatenated bottleneck blocks and bidirectional convolutional LSTM skip fusion. It uses random initialization and the common V41 recipe. This qualifies as an independently implemented architecture adaptation. The released FPN is the sole external network checkpoint evaluated in this experiment.
- Train eight epochs with 24 attempts per epoch, eight real frames per attempt, standard AdamW at 0.0003, weight decay 0.0001, cosine decay to 0.00003, automatic mixed precision and gradient norm clipping at 5. BCE plus Dice uses marked positive depth support and nearby within-ray contrast up to 2 mm from marked cells. Regions outside this support receive no target in the real loss. One surface candidate per column is extracted from the strongest valid sigmoid response.
- Select the checkpoint and cutoff by 1 mm F1 on every sixth positive frame of the inner validation subject, averaging its scan scores. Use the fixed cutoff grid 0.05, 0.10, 0.20, 0.35, 0.50, 0.65 and 0.80. Score every qualified outer frame after selection.
- SonoGym pretraining uses the original 28 V4 fitting render banks, 10 epochs, 1,920 sampled simulation frames and 237 of 240 successful optimizer updates. Unlike the real loss, its source supervision explicitly includes qualified no-surface rays. Carry the resulting model into each real training fold.
- Pool surface-hit counts within a subject and protocol before computing subject-macro precision, recall and F1. Evaluate symmetric nearest-surface matching at 0.5, 1, 2, 3 and 5 mm. The paired interval uses 10,000 resamples of the matched held subjects, with leave-one-subject sensitivity included in the evidence.

### 1.2 Setup

| Item | Identifier |
|---|---|
| Held evaluator and split | V40 cache SHA-256 `7a213f3ee6f16c05a551a7c98068168c8d25a3cfc61dbcb3392afb0deeafda8d` |
| External source | UltraBones100k commit `9d29d6c0e8bb71feeee10e806037009ec778caff` |
| Released UltraBones checkpoint | SHA-256 `a0e82a14605e6100b344baf4841ef011680ceb2218ebe1f017f55b299027be12`, then strict portable state extraction and forward agreement check |
| ImageNet anchor | SHA-256 `b627a593bcbe140c234610266fe4f8ae95ea42fc881d091c9b6052e6b1d0590f` |
| Simulation checkpoint | SHA-256 `1be71f01474f6a363f3b50659b672d0d4e6f0b4f53dd7f871ea98d1c10ef8dc3` |
| Environment | Existing SonoGym runtime, segmentation-models-pytorch 0.4.0 and timm 1.0.13 |
| Jobs | 56206360 native preparation, 56206408 simulation training and failed first frozen receipt, 56208994 recovered complete real evaluation |
| Compute | 0.1981 allocated L4-hours and 0.5022 allocated CPU-core-hours, including preparation and the failed receipt writer |
| Private outputs | `artifacts/stage1-v41/external_segmentation` |

```bash
base=experiments/multi_anatomy/stage1_v41/external_segmentation
sbatch --partition=hpg-default "$base/run.sbatch" prepare --device cpu
sbatch --partition=hpg-turin --gres=gpu:l4:1 "$base/run.sbatch" full
```

To regenerate and verify only public-safe evidence from the completed receipts, run the following from the V41 checkout.

```bash
base=experiments/multi_anatomy/stage1_v41/external_segmentation
python experiments/multi_anatomy/stage1_v41/statistics/evidence.py external \
  --artifacts artifacts/stage1-v41 --public experiments/multi_anatomy/stage1_v41 \
  --v40 ../cssalt-sonogym-v40/artifacts/stage1-v40
python "$base/verify.py" artifacts/stage1-v41/external_segmentation \
  ../cssalt-sonogym-v40/artifacts/stage1-v40/model_a_adaptation/cache/manifest.json \
  artifacts/stage1-v41/external_source ../cssalt-sonogym-model-a-v4/artifacts/model-a-v4/cohort.json \
  --public "$base/evidence"
```

Run both evidence commands before staging. Verification omits per-fold held-frame counts from the public checkpoint ledger.

The training commands require the pinned source archive, ImageNet weights, V4 banks and V40 cache at the paths in `env.sh`. Use a serial dependency between preparation and fitting. In the executed campaign, 56206408 completed simulation pretraining, then a duplicate frame-count keyword prevented recording the first frozen score. The fixed 56208994 `fit` job reused the sealed simulation weights and completed nine frozen per-fold records plus 45 trained evaluations. No weights were substituted for the failed receipt.

### 1.3 Results

| Model | Real fits / evaluated folds | Robot P / R / F1 at 1 mm | Handheld P / R / F1 at 1 mm |
|---|---:|---:|---:|
| Released UltraBones FPN, frozen | 0 / 9 | 42.24 / 47.67 / 44.69% | 31.44 / 36.12 / 32.72% |
| FPN scratch | 9 / 9 | 31.54 / 68.64 / 42.68% | 22.56 / 63.62 / 33.17% |
| FPN ImageNet initialization | 9 / 9 | 36.27 / 73.04 / 46.04% | 27.20 / 73.76 / 37.96% |
| FPN UltraBones fine-tune | 9 / 9 | 31.08 / 78.57 / 44.35% | 24.66 / 75.19 / 36.94% |
| FPN SonoGym initialization | 9 / 9 | 28.21 / 77.30 / 41.19% | 23.31 / 73.24 / 35.23% |
| Compact lumbar BCDU-Net | 9 / 9 | 63.47 / 65.90 / 60.50% | 43.01 / 74.90 / 52.65% |

| Paired F1 change at 1 mm | Robot, seven subjects | Handheld, six subjects |
|---|---:|---:|
| Released FPN versus frozen V4 A on matched scans | +14.20 pp [5.85, 23.16] | +1.06 pp [−7.93, 10.47] |
| ImageNet FPN versus FPN scratch | +3.37 pp [−2.51, 9.52] | +4.79 pp [1.59, 7.96] |
| UltraBones fine-tune versus FPN scratch | +1.68 pp [−3.74, 9.66] | +3.77 pp [1.81, 6.00] |
| SonoGym FPN versus FPN scratch | −1.48 pp [−8.05, 7.11] | +2.07 pp [−3.20, 8.29] |
| BCDU-Net versus FPN scratch | +17.82 pp [6.14, 28.97] | +19.48 pp [13.63, 25.31] |
| BCDU-Net versus V40 dense | +7.36 pp [−1.02, 15.68] | +5.34 pp [−1.40, 14.65] |
| BCDU-Net versus V40 categorical full fine-tune | −7.82 pp [−15.19, −2.02] | −11.71 pp [−17.85, −3.56] |

**Verdict.** The dense controls add architecture and initialization evidence. They provide no basis to replace the V40 categorical detector. The BCDU-Net is substantially above the trained scratch FPN and below the stronger V40 categorical model. ImageNet and UltraBones improve the trained FPN handheld score. The local SonoGym pretraining regime shows no clear advantage over FPN scratch in either protocol.

### 1.4 Reading it

- Verified initialization for all five fitted families and exact checkpoint hashes for all 45 fits. Each family sampled 13,824 real exposures. The realized update totals were 1,700 scratch, 1,698 ImageNet, 1,696 UltraBones, 1,709 SonoGym and 1,726 BCDU-Net out of 1,728 attempted per family.
- Median per-frame scan latency was approximately 1.16–1.19 ms for FPN and 4.19 ms for BCDU-Net under this run's shared hardware, batch size and decoder.
- The released FPN's original participant training overlap is unknown. A checkpoint transfer result on these known participants cannot establish external confirmation. All fine-tuned real comparisons are internal LOSO.

### 1.5 Files

| File | Contents |
|---|---|
| [evidence/aggregate_operating.csv](evidence/aggregate_operating.csv) | Subject-macro and pooled physical surface metrics |
| [evidence/paired_bootstrap.csv](evidence/paired_bootstrap.csv) | Cohort-level paired intervals and leave-one-subject checks |
| [evidence/verification.json](evidence/verification.json) | Fold, exposure, state and historical archive audit counts |
| [evidence/checkpoint_ledger.csv](evidence/checkpoint_ledger.csv) | Execution resource and checkpoint hashes without scan or participant keys |
| [evidence/weight-provenance.json](evidence/weight-provenance.json) | Pinned external weight provenance |
| [evidence/sonogym_pretraining.json](evidence/sonogym_pretraining.json) | Actual simulation training curve and state hash |
| [evidence/slurm.psv](evidence/slurm.psv) | Preparation, simulation fit and recovered real fit accounting |

## 2. Historical supplied segmentation archives

`historical.py` audits the output packages alongside the new frozen checkpoint evaluation.

**Criterion.** Score a historical output only after establishing a participant-independent physical transformation from its mask pixels to the same calibrated coordinates and frames as the manual references.

### 2.1 Method

Verify the 17 locally available packages against the release metadata and match annotation frame keys. Independently inspect image dimensions and available spatial metadata. Keep the supplied archive scoring gate separate from the released UltraBones100k model weights.

### 2.2 Setup

| Item | Value |
|---|---|
| Source | Published Cavalcanti historical segmentation output packages |
| Receipt | `artifacts/stage1-v41/external_segmentation/historical_audit.json` |
| Metadata | See the [literature audit](../literature/README.md) for source verification. |

```bash
base=experiments/multi_anatomy/stage1_v41/external_segmentation
archive="${CAVALCANTI_DATA:-$HOME/sonogym-sim2real/experiments/multi_anatomy/cavalcanti_zero_shot/data}"
python "$base/historical.py" --source "$archive" \
  --reference ../cssalt-sonogym-v40/artifacts/stage1-v40/model_a_adaptation/cache \
  --output artifacts/stage1-v41/external_segmentation/historical_audit.json
```

### 2.3 Results

All 17 acquired packages match the published MD5. There are 54,776 supplied mask PNGs at 800 × 800, and all 5,874 annotated frame identifiers, including 5,707 positive-reference frames, have an exact filename key match. No independent crop-origin, resize or orientation transformation was verified for the supplied raster.

**Verdict.** The supplied historical baseline remains ineligible for a physical surface F1 score. The frozen external network scores in section 1 are measured from new inference with known coordinates.

### 2.4 Reading it

- A frame filename match establishes correspondence at acquisition-frame level and leaves the raster's physical coordinates unresolved.
- A score-maximizing transform chosen using the manual traces would compromise the comparison.

### 2.5 Files

| File | Contents |
|---|---|
| [historical.py](historical.py) | Historical output frame and archive audit |
| [evidence/verification.json](evidence/verification.json) | Public-safe aggregate historical archive counts |

### Matched low-data FPN

Job 56211775 completed all 72 planned low-dose fits. The four FPN initializations use the same predefined first A1 subset in each of nine outer folds at each dose, the original 1,536 real exposures, and one additional calibration subject. The single subset per dose limits inference about fitting-subject sensitivity.

| Fitting people | Scratch robot / handheld | ImageNet | UltraBones | SonoGym |
|---:|---:|---:|---:|---:|
| 1 | 38.84 / 29.30% | 44.81 / 34.87% | 49.63 / 44.33% | 41.78 / 34.58% |
| 4 | 35.68 / 33.09% | 41.98 / 35.21% | 47.41 / 36.77% | 39.91 / 35.26% |
| 7 | 42.68 / 33.17% | 46.04 / 37.96% | 44.35 / 36.94% | 41.19 / 35.23% |

Relative to scratch, SonoGym adds +5.29 pp [1.60, 10.27] handheld with one fitter and +4.23 pp [0.64, 7.90] robot with four. Against UltraBones it loses −7.85 pp [−14.00, −1.60] robot and −9.75 pp [−11.46, −8.20] handheld at dose one, and −7.50 pp [−13.09, −1.29] robot at dose four. The best small-dose source results are exploratory. The categorical detector is a separate architecture and budget.

Reproduce with `sbatch experiments/multi_anatomy/stage1_v41/external_segmentation/dose.sbatch` after validated A1 and FPN pretraining receipts exist. [One-person paired results](evidence/dose_1/paired_bootstrap.csv), [four-person paired results](evidence/dose_4/paired_bootstrap.csv), [checkpoint verification](evidence/dose_verification.json).
