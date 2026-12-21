# Real surface detection and simulation replay

The V42 [comparison protocol](../coordinator/PROTOCOL.md) prespecifies model enrollment, sampling, calibration and the two primary real contrasts. This implementation uses the original nine leave-one-person-out roles, 17 verified bundles and 5,707 positive-reference frames. The independent physical score job joins by held identity and the complete fitting/calibration identity tuple, checks protocol and native frame identities, validates all model and prediction hashes and recomputes the counts from saved rows, admission scores and no-return probabilities. The fixed physical metric is exact directional matching at 1 mm on the V41 viewport and lattice. Both complete archived Wide controls are reloaded and scored at their originally sealed operating cutoffs.

## Architecture and exposure

Dual Wide shares the encoder and decoder. Only its categorical depth and no-return output layers are cloned. The initial functions are identical to a Wide initialized at the same seed. Known perpendicular and other robot protocol records route to the robot readout. Handheld uses the handheld readout. Reject unknown acquisition metadata. Every batch contains six perpendicular, six handheld and four other robotic observations, sampled uniformly by eligible fitting person and uniformly by scan and frame within protocol. Replicate the same streams for all arms under each seed. The historical natural-sampling controls preserve their original sampling and cutoffs.

The replay arms start from V4 A and share identical real and simulated sample traces. Simulated inputs and targets come from the sealed V4 fit bank. Distillation adds teacher-to-student temperature-2 KL with 0.25 weight after temperature-squared scaling. Skip unknown simulation rays while preserving known no-return samples. Teacher logits are evaluated on the exact student input for each simulation example. There is no teacher-cache remapping and no teacher call at inference.

BCDU-Net uses the compact V41 lumbar architecture and original intensity scaling. Resize from the calibrated 200×150 lattice to 256×256, then map dense logits back to the calibrated lattice. Use the largest valid per-column surface probability as the directional matching point. V42 uses the common protocol-balanced sampling and calibration opportunities. The 6,144 versus 1,536 observation comparison also differs in sampler and calibration grid because the original V41 run is preserved.

## Run and reproduce

Execute from the V42 repository root after its protocol commit. Keep one L4 and two CPU cores for this serialized lane, including retries.

```sh
base=experiments/multi_anatomy/stage1_v42/real
bash "$base/runtime.sh" test_lane
sbatch "$base/fit.sbatch" --arms single_balanced dual_role --seeds 41017 42017 43017
sbatch --dependency=afterok:<dual_job> "$base/fit.sbatch" --arms dual_equal --seeds 41017
sbatch --dependency=afterok:<equal_job> "$base/fit.sbatch" --arms replay replay_kl --seeds 41017 42017 43017
sbatch --dependency=afterok:<replay_job> "$base/fit.sbatch" --arms bcdu --seeds 41017
sbatch --dependency=afterok:<bcdu_job> "$base/score.sbatch"
```

The seven-person label policy uses a separately held calibration participant. Report missing calibration protocols by count. Use epoch 2, 4, 6 or 8 with the best arithmetic mean calibration F1 across available protocols, breaking score ties in favor of the earliest epoch. Recalibrate the saved weights on all eligible calibration frames. Threshold ties use distance to .45 then the lower cutoff. Held scores never enter this procedure.

Keep predictions, checkpoints, calibration values and realized per-person exposure logs under the ignored `artifacts/stage1-v42/real` directory. For paired inference, pool scan counts by person and protocol, compute the metrics, and average repeat-level effects per person before resampling people. Store the exact sign-flip p-values for campaign-level Holm correction. The `training_ledger.csv`, `operating.csv` and `paired.csv` provide release-safe evidence.

## Measured results

| Policy | Completed fits | Robot perpendicular F1 at 1 mm | Handheld F1 at 1 mm |
|---|---:|---:|---:|
| V4 A frozen | 0 | 30.53% | 31.73% |
| V41 natural Wide .0003 | 9 archived | 67.33% | 67.22% |
| V41 natural Wide .001 | 9 archived | 70.25% | 66.22% |
| V41 common replay | 9 archived | 68.40% | 64.96% |
| V42 balanced single | 27 | 69.87% | 65.42% |
| V42 dual-head primary | 27 | 68.63% | 64.53% |
| V42 dual with equal head rates | 9 | 68.41% | 65.83% |
| V42 matched replay | 27 | 67.93% | 64.22% |
| V42 matched replay with KL | 27 | 67.27% | 63.95% |
| V41 BCDU 1,536 real observations | 9 archived | 60.50% | 52.65% |
| V42 BCDU 6,144 real observations | 9 | 54.07% | 48.93% |

Relative to the matched balanced single-head detector, the primary dual arm changes robot F1 by **−1.24 pp** with paired 95% CI **[−1.84, −0.43]** and handheld F1 by **−0.89 pp** with CI **[−5.62, +2.60]**. Exact two-sided paired p-values are .046875 and .96875 before campaign-level Holm correction. The worst paired changes are −2.18 and −11.68 pp. Robot precision falls 2.85 pp while recall rises 1.30 pp. Handheld precision rises 6.57 pp while recall falls 8.09 pp. The respective target shortfalls are 6.37 and 8.47 pp.

Distillation changes replay by −0.66 pp [−0.99, −0.32] robot and −0.27 pp [−0.50, +0.01] handheld. It adds 165,888 teacher forward examples to the matched 165,888 real and 165,888 simulated exposures per arm. Total fit and validation time across 27 fits rises from 491.94 to 557.88 seconds. See retrospective P2 for the separate downstream comparison. The higher-dose BCDU comparison is descriptive because the archived sampler and calibration schedule differ.

The independent scorer reproduced all 27 archived Wide scratch/replay receipt count arrays exactly and confirmed all 126 new fits from sealed prediction arrays. It re-evaluated the nine frozen V4 A held roles using the original frozen decode rule. Fresh V4 A inference gives 30.531% and 31.734%, versus the archived 30.49% and 31.66%. The scan, protocol, eligible-frame counts and qualified reference-point counts agree for all 17 bundles. Prediction or matched-point counts differ on all 17. Sixteen archived comparisons sourced stored predictions; one was regenerated. The exact numerical cause of the changes remains unresolved. Report both versions without changing any V42 score. The two archived natural Wide controls reproduce the V41 values to two decimal places. Four focused CPU contracts passed. Every fitting job verified the fast physical scorer against exact distance-tree scoring on both real modalities before fitting.

| Slurm | Work | Exit |
|---|---|---|
| 56232666 | 54 balanced single and dual fits | 0:0 |
| 56232667 | 9 dual equal-rate fits | 0:0 |
| 56232668 | 54 replay and replay-KL fits | 0:0 |
| 56232669 | 9 extended BCDU fits | 0:0 |
| 56232795 | 126 new rescored fits, 27 archived replays, 9 frozen held records | 0:0 |

Lane A allocated 0.6553 L4 hours and 1.3106 CPU-core-hours. Report export uses the SonoGym Python interpreter for its strict zip contract. [Operating scores](evidence/operating.csv), [paired contrasts](evidence/paired.csv), [checkpoint ledger](evidence/training_ledger.csv), [score audit](evidence/audit.json), [Slurm accounting](evidence/scheduler.psv).
