# V40-D Learned Sacrum and transition evidence

Three models each completed five anatomy-separated fits. Global boundary learning improved edge MAE with incumbent fallback. Reassigning numbers reduced the primary endpoint.

## Result

| Arm | Held edge coverage | Edge MAE | Joint / 28,138 | Gains / damage vs V34 |
|---|---:|---:|---:|---:|
| V34 geometric anchor | 44/44 | 6.292 mm | 23,272 | 0 / 0 |
| Learned boundary only | 35/44 | 6.046 mm | 16,682 | 206 / 6,796 |
| Learned boundary with fallback | 44/44 | 5.561 mm | 22,839 | 206 / 639 |
| Learned boundary and transition | 40/44 | 6.462 mm | 19,434 | 0 / 3,838 |
| Learned boundary and transition with fallback | 44/44 | 6.374 mm | 22,912 | 0 / 360 |
| Bounded residual correction, original numbering | 44/44 | 6.236 mm | 23,272 | 0 / 0 |
| Bounded residual correction with reassociation | 44/44 | 6.236 mm | 23,054 | 605 / 823 |

## 1. Global and residual models — can learned physical anchor evidence improve absolute numbering?

**Criterion.** Lower measured edge error with comparable coverage, increase joint correctness, then pass the unchanged preservation constraints.

### 1.1 Method

Use the calibrated V40-C coronal and sagittal measured ultrasound and support. The boundary network uses coronal inputs for extent and edge. The joint model fuses both views and adds an adjacent observable lumbar center and midpoint transition proxy. Use qualified V17 native measured points to construct fitting targets with 3–4 mm event widths. Unknown support is masked. The actor requires measured echo support for the anchor and associates the next group using the relative longitudinal sequence. Validation selects the output threshold per fold.

The materially justified revision predicts a bounded 12 mm sub-grid correction and adjacent gap around the preexisting measured anchor. The constrained model uses local B-mode and registered evidence instead of moving freely through the full longitudinal axis. Inner validation selects a correction blend, including zero. Only fitting cases enter optimization. Held predictions are saved before opening the fixed-bin evaluator.

### 1.2 Setup

| What | Value |
|---|---|
| Input | `artifacts/stage1-v40/global_vertebra/cache`, five folds over 44 measured anatomies |
| Targets | Verified V17 E0 native measured Sacrum and adjacent ownership, protected evaluator cache |
| Global fitting | Fresh `AnchorNet`, AdamW, LR 0.0003, WD 0.0001, batch 4, max 80 epochs, patience 12 |
| Residual fitting | Fresh `Residual`, AdamW, LR 0.0003, WD 0.0001, batches near 4, max 65 epochs, patience 12 |
| Seeds | 40093 + fold global, 40111 + fold residual |
| Slurm | 56193800 global, 56193959 CPU scoring recovery after an aggregate JSON type error, 56194922 trained residual |
| Checks | Finite forward/backward and 24-step overfit for global fitting, finite gradients in residual fitting |

```bash
mkdir -p artifacts/stage1-v40/sacrum_transition
sbatch experiments/multi_anatomy/stage1_v40/sacrum_transition/run.sbatch
sbatch experiments/multi_anatomy/stage1_v40/sacrum_transition/residual.sbatch
```

Serialize against active project allocations. The residual script requires the global run's qualified supervision.

### 1.3 Results

The boundary fallback loses 433 joint bins, −1.54 pp with paired CI [−4.42, 0.00]. The transition fallback loses 360, −1.28 pp [−4.05, 0.00]. The residual reassociation loses 218, −0.775 pp [−5.11, +3.55]. Two residual folds prefer an unchanged edge. The prespecified s0014 and s1405 diagnostics in the internal ledger expose cases of displacement or association damage.

**Verdict.** Lower edge MAE under the boundary model does not carry through to correct first-group association. Keep the geometric incumbent. No new acquisition was run because sufficient observed evidence coexisted with grouping and association errors.

### 1.4 Reading it

- Standalone edge comparisons expose coverage. The global strict models abstain on 9 and 4 qualified edge targets respectively.
- The original V35 route benchmark remains separate. Its 19 archived maps did not change, and its acquisition cases differ from the current 44-anatomy raster comparison.
- The learned outputs represent relative geometry and measured anchor evidence. They do not predict absolute vertebral classes.

### 1.5 Files

| File | Contents |
|---|---|
| [Pairwise summary](evidence/summary.json) | Global held results and uncertainty |
| `artifacts/stage1-v40/sacrum_transition/preservation.csv` | Historical controls by anatomy and domain |
| [Residual summary](evidence/residual_summary.json) | Held revised method |
| [Checkpoints and folds](evidence/checkpoints_and_folds.json) | Parameter counts, membership, seeds, hashes, epochs and update counts |
| [Curves](evidence/training_curves.json) · `artifacts/stage1-v40/sacrum_transition/review_internals/sacrum_learning_and_edges.png` | Histories and measured examples |
