# Matched detector transfer and structural integration

The unchanged retrospective P2 stack is calibrated to the historical 12-anatomy cohort. It differs from the 44-case V34 benchmark. The evaluator verifies the archived V4 fitting membership, the downstream checkpoint/rules, both matched scanner observations and physical ray records, and every V41 checkpoint and split. No figure or score pools these two denominators.

The surface retention experiment uses 96 evenly spaced acquired frames per anatomy and all nine outer real fold definitions. After pooling predictions of the identical test anatomy across trained folds, interval estimation resamples 12 anatomy units. NONE false-positive rate uses known NONE columns within frames carrying a qualified reference trace. [Surface results](evidence/surface_paired.csv).

![Matched simulator surface retention](evidence/surface_retention.png)

P2 integrates all tracked frames on the same 12 anatomies and real folds 0, 4 and 8, with point admission .45 and 1.5 mm fusion. Report pooled fixed numbers over model–anatomy runs and paired bootstrap changes over the anatomy means. The no-training V4 original is scored once, then paired with each model.

| Detector | Fixed P2 joint | Native measured joint | Shared V4 correctness retained | Paired macro change vs V4 (95% CI) |
|---|---:|---:|---:|---:|
| Frozen V4 Arm A | 4,956 / 7,548 (65.66%) | 66.48% | 100% | Reference |
| Real fine-tune | 10,066 / 22,644 (44.45%) | 46.83% | 65.93% | −22.52 pp [−35.57, −11.68] |
| Replay | 14,503 / 22,644 (64.05%) | 65.44% | 91.42% | −2.14 pp [−9.48, 3.24] |
| Nested residual categorical | 7,302 / 22,644 (32.25%) | 42.46% | 59.13% | −33.94 pp [−47.43, −20.66] |
| Five-frame temporal | 11,245 / 22,644 (49.66%) | 51.97% | 73.17% | −17.03 pp [−28.12, −7.50] |

Replay recovers simulated surfaces and most of the mean retrospective anatomical performance lost by fine-tuning. Shared prior correctness and the paired interval do not qualify anatomical preservation. Neither newer detector alone produces a downstream improvement. A3 temporal windows use neighboring native simulation frames within the same acquisition lane. The independent check reviewed 39,436 offsets on 9,859 frames and found no invalid context joins. [P2 per-anatomy evidence](evidence/p2_per_anatomy.csv), [P2 aggregate](evidence/p2_summary.json).

On the separate 44-case domain the B5 learned grouping plus V41 learned Sacrum reaches 16,036 without fallback and 20,700 with fallback. Requiring the local model and B5 to agree on the changed level retains the same 15 gains as local utility alone. This is a conditional legacy-input composition. [Structural integration](evidence/structural_summary.json).

## Reproduction

```sh
sbatch experiments/multi_anatomy/stage1_v41/integration/retention.sbatch
sbatch experiments/multi_anatomy/stage1_v41/integration/structure.sbatch
```

Stage 56207242 found a duplicate frame-count key before writing any surface evidence. Recovered job 56209752 completed all scoring using the same input frames and checkpoints. Structure job 56209489 evaluated E11/E12 and generated the simulation illustrations. Real scans and underlying detected point archives are retained in ignored internal paths.
