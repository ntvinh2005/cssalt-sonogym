# V41 A4 Nested adapted-candidate verification

## Fold isolation

The outer test and inner calibration participants are excluded from source detector and verifier weight fitting. To prepare training candidates, hold out each of the seven remaining people in turn and apply a detector trained on the other six. These fixed A3 fine-tunes share the frozen V4 A initialization, train for six epochs at 512 real exposures per epoch and use a fixed cosine schedule. Equivalent training sets share the same sealed fit. The nested generators use no early stopping or candidate-score decisions based on their OOF participant.

A separate fixed-schedule seven-person detector predicts the inner calibration and outer test participants. The controls are that detector and the cross-fit historical V40 B2.3 verifier for the matching fold. The three new verifiers are image-only 10 mm context, multiscale image-plus-detector scalar features, and listwise candidate-plus-NONE. Sampling balances observed fitting strata. A trace-matching candidate must fall within 1 mm on a model ray with a trace. A proposal at least 3 mm from all traced surfaces on such a ray provides relative disagreement. Untraced rays and ambiguous distances remain unknown. A listwise NONE target requires every proposal on a supported ray to be inconsistent. If a proposal agrees, the qualified agreeing depths form the positive set. Unknown-only and ambiguous missed rays supply no listwise label.

Thresholds are calibrated exclusively on the inner validation participant. The same physical 1 mm evaluator measures all outer outputs. Held matched-precision and matched-recall curves describe ranking capacity at the adapted detector baseline. Use 10,000 paired participant resamples. Previously inspected participants provide internal cross-validation rather than independent confirmation.

## Reproduce

```bash
work=experiments/multi_anatomy/stage1_v41/adapted_verifier
bash "$work/runtime.sh" test
sbatch "$work/fit.sbatch"
python3 experiments/multi_anatomy/stage1_v41/temporal_detector/report.py verifier \
  --run artifacts/stage1-v41/adapted_verifier --public "$work/evidence"
```

The scheduled nested verifier batch is 56206404, after the temporal batch. Detector provenance, candidate lineage, held outputs, image data, weights, and participant-specific rows stay in ignored project storage. Only aggregates and hashes are included for publication.

## Completed training and evaluation

Batch 56206404 completed 63 unique A3 source fits (54 six-person and nine seven-person) and 27 learned verifier fits across all nine outer folds. The post-run audit verifies all 63 source checkpoint hashes and the full ancestry of the seven OOF target people for each outer fold. It confirms held and calibration exclusions and verifies that validation selection was written before outer scoring. The job used 489 allocated L4-seconds (0.1358 GPU-hours).

| Method | Robot perpendicular n=7 precision / recall / F1 | Handheld n=6 precision / recall / F1 |
|---|---:|---:|
| Fixed A3 schedule, original detector | 58.38 / 80.96 / **67.67%** | 54.59 / 79.07 / 64.36% |
| V40 frozen-candidate B2.3 | 58.73 / 65.15 / 61.09% | 50.78 / 64.35 / 56.49% |
| Nested 10 mm CNN | 44.33 / 60.16 / 50.74% | 45.58 / 58.77 / 50.67% |
| Nested multiscale | 57.55 / 76.06 / 64.76% | 57.14 / 75.11 / **64.64%** |
| Nested listwise plus NONE | 54.23 / 69.30 / 60.22% | 53.49 / 73.97 / 61.95% |

Multiscale reaches the best new verifier F1, with paired differences of −2.91 pp [−4.54, −1.41] robot and +0.28 pp [−3.75, +3.85] handheld relative to the matched detector. At the tested matched-recall points it provides 52.18% and 53.39% precision on all subjects in the respective protocols, below the matching detector precision of 58.38% and 54.59%. Explicit listwise NONE loses 7.45 pp robot and 2.41 pp handheld at the validation operating point. Only three participants per protocol reach the stand-alone detector's recall on that held curve. The global learned verifier promotion gate fails on this study. The strongest paired handheld estimate retains appreciable uncertainty. The results do not isolate whether shifted candidate distributions, local input information, or partial traces explain the shortfall.

The B2.3 comparison preserves the earlier frozen-candidate model. The baseline A3 model is retrained on the same fixed schedule with only the seven permitted fitting people. The earlier V40 A3 operating figures are a historical comparator with a different training schedule. The nested design isolates transfer to cross-fit adapted candidates without tuning on the outer subjects.

- [Held metrics and matched PR](evidence/results.csv)
- [Paired effect plot](evidence/held_effects.png)
- [Verified fit and candidate split audit](evidence/nested_split_audit.json)
- [Weight hashes and actual optimizer updates](evidence/training_receipts.json)
- [Slurm accounting](evidence/scheduler.psv)
