# V41-A2 categorical representations

The comparison preserves the row-depth plus NONE competing categorical outputs and the marked-depth objective. The reference is the A1 WideSurfaceUNet shared-schedule fit at seven participants, with V40 as historical context.

## 1. Categorical context architectures

`detector_architectures.py` implements three representations and `../data_efficiency/architectures.py` runs the fixed screening and adapted evaluation.

**Criterion.** Compare held real 1 mm F1 under matching exposure and optimizer budgets, with architecture decisions based on inner validation only.

### 1.1 Method

- The residual categorical U-Net uses residual blocks and widths 16/32/48, with the original column depth and NONE interface.
- The two-stack hourglass uses two recursively fused multi-resolution cores. Its intermediate categorical loss has weight 0.5 against the final loss.
- The ResNet18-FPN uses four stages of two residual blocks at widths 64/128/256/512, group normalization and top-down fusion. Random initialization avoids external feature source ambiguity.
- All architectures share the fitting subjects, exposure budgets, raw normalized image and set-valued positive trace supervision.
- The preselected fold-1 screen uses its inner validation subject and sets execution order. To prevent use of other outer participants for architecture choice, each of the nine outer folds fits all three predefined architectures. The nested policy selects independently in each outer fold using only that fold's inner validation. Fixed architecture outcomes remain available for comparison against the matched WideSurfaceUNet.

### 1.2 Setup

| Item | Identifier |
|---|---|
| Job | 56206174 after A1 schedule job 56205302 |
| Prespecified initial development screen | For outer fold 1, use its separate inner validator |
| Design | 768 real exposures per epoch, eight epochs, AdamW and 0.0003 cosine, as in the A1 wide control |
| Output | `artifacts/stage1-v41/model_a_architectures` |

```bash
sbatch experiments/multi_anatomy/stage1_v41/model_a_architectures/fit.sbatch
```

### 1.3 Results

All three development-screen fits and all 27 held-fit experiments completed. Residual was first in the private inner-only screen and was also selected independently by every outer fold's own inner validator. The nested output therefore equals the residual arm. The audit verifies that the three screen runs made no outer predictions, and that the selected outer models exported predictions for all 17 eligible sweeps.

| Categorical model | Parameters | Robot P / R / F1@1 mm | Handheld P / R / F1@1 mm |
|---|---:|---:|---:|
| Matched WideSurfaceUNet scratch, A1 all seven | 46,382 | 60.85 / 76.94 / 67.33% | 59.31 / 78.23 / 67.22% |
| Residual / nested selected | 128,514 | 60.17 / 77.80 / 67.70% | 54.83 / 79.36 / 64.38% |
| Two-stack hourglass | 881,796 | 55.46 / 83.59 / 66.66% | 49.58 / 80.72 / 61.26% |
| ResNet18-FPN | 11,264,986 | 54.24 / 70.86 / 61.26% | 53.92 / 71.65 / 61.39% |

| Matched difference from WideSurfaceUNet | Robot, seven subjects | Handheld, six subjects |
|---|---:|---:|
| Residual / nested | +0.37 pp [−1.77, +3.02] | −2.84 pp [−5.06, −0.63] |
| Two-stack hourglass | −0.67 pp [−3.22, +1.73] | −5.96 pp [−9.24, −2.27] |
| ResNet18-FPN | −6.06 pp [−7.45, −4.82] | −5.84 pp [−6.45, −5.16] |

**Verdict.** Keep the WideSurfaceUNet. The residual representation gives a small uncertain robotic effect and loses handheld accuracy. Two-stack hourglass increases recall with lower precision. The tested FPN loses on both protocols under the matched budget. These comparisons describe the recorded, previously exposed cohort.

### 1.4 Reading it

- The matched exposures and gradient updates permit different FLOPs across representations.
- Coordinate bins retain the scanner validity mask. Test annotation never changes the crop.

### 1.5 Files

| File | Contents |
|---|---|
| [detector_architectures.py](detector_architectures.py) | Residual, two-stack SHN and FPN categorical models |
| [fit.sbatch](fit.sbatch) | Serialized training job |
| [results/architecture_audit.json](results/architecture_audit.json) | Source-split, checkpoint and nested selection parity |
| [verify.py](verify.py) | Reproducible independent audit of the held prediction exports |
| [visualize_private.py](visualize_private.py) | Lowest and highest held-scan overlay in each modality, saved internally |
| [Combined A1/A2 results](../data_efficiency/results/operating.csv) | Per-protocol aggregates and confidence intervals |
