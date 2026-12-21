# V41 A3 Native temporal ultrasound

## Design

Supervise only the annotated center. Use neighboring frames from the same raw stream by native PNG ID, with a verified numeric chain and exact normalized center agreement to the V40 cache. When replayed calibrated tracking is valid, enforce the pose timestamp gap gate, with consecutive intervals at most three times the scan's median. Other streams establish index adjacency and lack qualification for physical timing or pose conditioning. The pose variant uses calibrated relative probe translation in millimeters and local rotation vectors. It uses zero motion channels when motion is unavailable.

A residual contextual encoder takes signed image differences and masks. A missing window reduces exactly to the same architecture's center detector. The center, symmetric three, symmetric five, causal five, repeated center, shuffled five, symmetric nine and pose-conditioned five comparisons have the same parameter count, initialization, patient split, center targets, optimization protocol and exposure budget. Fixed capacity is 12 epochs at 512 center exposures per epoch and batch size 16, with an early stopping patience of five. The objective remains set-valued masked depth. The only per-fold calibration uses the inner validation person. Neither neighboring frames nor their predictions cross subject membership.

## Verified native-stream coverage

Job 56205265 joined 17 annotation bundles. Two robotic bundles lack a local raw frame archive and use center fallback. Across 15 recoverable raw streams, 5,229 / 5,874 annotated centers reproduce the frozen normalized image exactly. The native frame chain supports complete windows of 3, 5 and 9 images on 5,221, 5,214 and 5,202 centers respectively. Ten streams qualify for pose timestamps and calibrated motion, covering 3,518 annotated centers. The other five raw streams establish index adjacency. Counts include annotated centers outside the trace-bearing evaluation subset. [Coverage and input hashes](cache_aggregate.json)

## Reproduce

Run the source in the HiPerGator runtime using the V41 checkout. Raw and intermediate medical inputs stay in ignored project storage. The local fit directory contains checkpoints and private held sweep curves. The reporter exports participant-aggregated operating and matched PR outcomes with 10,000 paired resamples.

```bash
work=experiments/multi_anatomy/stage1_v41/temporal_detector
bash "$work/runtime.sh" test
sbatch "$work/prepare.sbatch"
sbatch "$work/fit.sbatch" --epochs 12 --exposure 512 --variants center native3 native5 causal5 repeat5 shuffle5 native9 pose5
python3 "$work/report.py" temporal --run artifacts/stage1-v41/temporal_detector --public "$work/evidence"
```

The scheduled model batch is 56206403 after the lane 2 raster case. The raw stream test fixtures verify consecutive IDs, pose gap filtering and exact missing-context fallback.

## Completed training and evaluation

All 72 fits and matched held folds completed under 56206403 on an NVIDIA L4, with 1,331 allocated GPU-seconds. The fitted comparison has seven robot-perpendicular and six handheld participants. All nine outer folds were evaluated. The missing-raw fallback remains in the primary analysis.

| Learned mode | Robot perpendicular F1 at 1 mm | Handheld F1 at 1 mm |
|---|---:|---:|
| Matched center only | 68.06% | 65.62% |
| Native symmetric three | 67.96% | 65.54% |
| Native symmetric five | 67.78% | 65.64% |
| Native causal five | 67.88% | 65.67% |
| Repeated center | 67.73% | 65.55% |
| Shuffled five | 67.78% | 65.56% |
| Native symmetric nine | 67.89% | 65.55% |
| Pose-aware five | 67.76% | 65.56% |

Native five changed F1 by −0.28 pp on robot [95% paired interval −0.66, −0.00] and +0.03 pp on handheld [−0.06, +0.11]. The paired restriction to frames with a qualified native-five neighbor gives similarly small results (−0.28 pp robot and +0.03 pp handheld). Pose5 with missing-pose fallback changed F1 by −0.30 pp [−0.67, −0.04] and −0.06 pp [−0.22, +0.08]. These comparisons favor the simpler single-frame approach. The controls offer no meaningful native timing or physical pose benefit at the tested temporal scales.

The published held PR comparisons evaluate the nine frozen threshold values. This coarse grid describes threshold reachability and may overstate an apparent precision change when a small change in recall moves a subject to an adjacent threshold. Operating-point paired F1, precision and recall are directly measured at the inner-selected settings. [Held effects](evidence/held_effects.png) · [Operating and grid-supported matched PR results](evidence/results.csv) · [Checkpoint and optimizer evidence](evidence/training_receipts.json)

The simulation retention interface is independently validated on the nominal 0.5 mm raster with actual executed lane/frame joins. The fixed native5 fold-zero checkpoint and 0.90 real inner validation threshold are sealed for the integration workstream. The main simulation comparison may use a fixed matched override defined by its integration protocol. [Simulation actor selector](native5_selector.json)

Private center, temporal and adjacent-frame illustrations from deterministic held sample frames were generated under `artifacts/stage1-v41/temporal_detector/visualizations_private` using the runtime's illustrate command. Only aggregate effects plots are published. [Scheduler receipts](evidence/scheduler.psv)
