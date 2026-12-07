# Model B V11 — Joint Semantic and Anatomical Instance Learning

V11 compares sequential and joint fine-tuning of R2-61 and M1 on D12.
Every arm produces the final G0 partition of its measured cloud.

## Result

**J1 improved internal-test recovery and failed the frozen merge
guard. G0 remains the reference pipeline.** J1 recovered 63/69
structures strictly and 59/69 at 75% coverage, compared with 60/69
and 55/69 for B0 and 62/69 and 58/69 for B2. All three trained
checkpoints and their final G0 partitions are delivered.

## 1. Dataset and baseline — can the comparison preserve the exact measured support?

`workflows.multi_anatomy.stage1_landmark_v11_run prepare` verifies the
ordered V10.1 partition, model lineage and baseline before training.

**Criterion.** Preserve D16 and its D12 prefix, exact XYZ and original
indices. Reproduce the frozen G0 decoding on all 16 analyzed anatomies.

### 1.1 Method

- Keep the original D12 ordered prefix and its four remaining D16 cases
  as the internal test. Treat each anatomy as one independent unit.
  Use no V10.1 calibration or held cohort for this campaign.
- Reuse V8.2 and V10.1 qualified masks. Semantic targets cover TP, SAP,
  SP and Sacrum. Mask uncertain semantic observations and qualified
  Other during optimization. Evaluate Other contamination separately.
- Reuse the V8 anatomical identity tuple. Its integer ID is scene
  local and groups disconnected measured fragments of the same part.
  Keep valid small instances in training. Evaluation requires six
  qualified reference vertices. Ownership enters the audit only.
- Verify R2-61 against its archived six fitting anatomies and s1365
  selection. Verify the M1 60-epoch checkpoint against its eight
  fitting anatomies and s1365 selection. Every internal test ID is
  outside those recorded roles and the prior source dependency list.
- Replay G0 from the original class probabilities and encoding.
  Recheck the R2 probabilities and re-encoded M1 features within
  numerical tolerances on the eight historical scenes with cached
  embeddings. Verify exact G0 membership throughout. Compare the
  archived centers exactly where stored. Reconstruct the V10.1
  density peaks and candidate centers through the same frozen decoder.

### 1.2 Setup

| Item | Value |
|---|---|
| Base | `5ee727147bc75f966ebf7175a2006d1ae4dd0bb0` |
| Implementation | `341f2b4dea8ebf38a4102e317a819065a01efa3b` |
| Training | s0010, s0878, s0461, s1361, s0058, s1391, s0014, s0015, s1374, s0703, s0812, s0513 |
| Internal test | s1364, s0519, s0358, s1123 |
| R2-61 SHA-256 | `0864801b6e65bb255ec118797d7772cec25b2a5d1e2d7510cf6b1f9405d56386` |
| M1 SHA-256 | `1b57231feef5e0accbf294a59970b544fe9c037ed97ae34f96263456031c2a18` |
| G0 | Archived V9.1 D1-M1, bandwidth factor 1.0, minimum foreground probability 0.60 |
| Protocol | `experiments/multi_anatomy/stage1_model_b_v11/protocol.json` |

```bash
project=/blue/lampotan/share/vinhnguyen1/cssalt-sonogym
runtime="${project}-runtime"
data="$project/artifacts/stage1-model-b-v10-1-20261207"
out="$project/artifacts/stage1-model-b-v11-20261207"
sbatch --cpus-per-task=2 --mem=8G --time=00:15:00 \
  hpg/jobs/multi_anatomy_stage1_cpu.sbatch "$runtime" \
  -m workflows.multi_anatomy.stage1_landmark_v11_run prepare "$data" "$out"
```

### 1.3 Results

| Partition | Anatomies | Measured points | Complete instance labels | Reliable lumbar ownership |
|---|---:|---:|---:|---:|
| D12 | 12 | 152,938 | 14,103 | 49,793 |
| Internal test | 4 | 46,560 | 4,225 | 18,348 |
| D16 | 16 | 199,498 | 18,328 | 68,141 |

**Verdict.** The split and baseline checks passed on all 16 measured
anatomies. D8 reproduced 133/145 strict and 129/145 at 75% coverage.
Membership and eligibility matched exactly for all 16. The eight
historical archives also supplied exact center outputs for comparison.
V11 recomputed and sealed centers for the remaining eight anatomies
from the same actor inputs.

The successful preparation job 54503315 took 60 seconds. The
two parallel GPU jobs took 56 and 52 seconds of Slurm wall time.
CPU job 54503362 ran the regression, inference, scoring and export
stages in 2 minutes 22 seconds.

### 1.4 Reading it

- The internal test is exploratory. These cases were measured and
  evaluated in the V10.1 development campaign.
- The upstream acquisition and reconstruction remain frozen.
  Unknown cross-source aliases are outside the available lineage evidence.

### 1.5 Files

| File | Contents |
|---|---|
| `split.json` | Ordered partitions, source manifests, counts and initialization SHA-256 |
| `training_inputs.json` | D12 semantic and instance masks, hard pairs and B0 reproduction receipt |
| `checkpoint_freeze.json` | Sealed checkpoint, split, decoder and scoring-code receipts |

## 2. Training — do both objectives reach the shared encoder?

`stage1_landmark_v11_model.train` uses archived R2 and M1 weights for
all three new arms.

**Criterion.** Complete the predeclared schedule for each arm. Confirm
finite, nonzero instance-loss and semantic-loss gradients in the shared
R2 feature encoder of J1.

### 2.1 Method

| Arm | Training procedure |
|---|---|
| B0 | Exact frozen R2 and M1 |
| B1 | Frozen R2, train the M1 head on D12 |
| B2 | Train R2 on D12 semantics, freeze it, then train M1 on D12 |
| J1 | Train the full R2 and M1 together on the same D12 scenes |

- Use complete measured scenes and the original radius-neighborhood
  backbone with 4, 8 and 16 mm radii. M1 receives 56 R2 features, four
  probabilities and XYZ centered and scaled by 24 mm. It retains the
  eight-dimensional embedding and the normalized XYZ residual skip.
- Reuse R2's mean cross entropy over supported classes and M1's
  pull, push, hard-pair and regularization losses. Draw the same
  disconnected-positive and nearby-negative examples directly from
  the qualified instance membership. Each anatomy contributes one
  optimizer update per epoch for each scheduled module.
- Use the original M1 centering jitter, feature dropout and 92% loss
  point retention in each arm with M1 updates. Keep measured
  neighborhood inputs fixed and apply the same semantic supervision to
  B2 and J1. M1 probabilities and features remain differentiable during
  J1 training.
- Use AdamW, weight decay 0.0001, 36 epochs, seed 61, R2 learning rate
  0.0003 and M1 learning rate 0.0005. Only the final epoch is eligible.
  Use unit instance weight if the median shared gradient norm ratio
  falls between 0.25 and 4. Otherwise use that ratio clipped to the
  same interval. The gradient diagnostics use the twelve fitting
  anatomies before any updates.

### 2.2 Setup

```bash
# Submit after preparation, with at most two 2-CPU, 1-L4 jobs.
sbatch hpg/jobs/stage1_landmark_v11_train.sbatch "$runtime" "$data" "$out" B1 B2
sbatch hpg/jobs/stage1_landmark_v11_train.sbatch "$runtime" "$data" "$out" J1
```

### 2.3 Results

| Arm | R2 updates | M1 updates | Run seconds | Peak allocated GPU GiB | First → final semantic loss | First → final instance loss |
| --- | --- | --- | --- | --- | --- | --- |
| B1 | 0 | 432 | 5.3 | 0.09 | — | 0.0354 → 0.0295 |
| B2 | 432 | 432 | 37.6 | 1.43 | 0.2093 → 0.0071 | 0.0358 → 0.0265 |
| J1 | 432 | 432 | 41.8 | 2.56 | 0.2008 → 0.0146 | 0.0322 → 0.0063 |

| J1 gradient check | Shared R2 from semantic | Shared R2 from instance |
| --- | --- | --- |
| Initialization, median of 12 scenes | 1.6777 | 0.3180 |
| Epoch 1, s1361 | 0.3767 | 0.3931 |
| Epoch 18, s1391 | 0.2837 | 0.0532 |
| Epoch 36, s0703 | 1.9204 | 0.3051 |

**Verdict.** All three training arms completed, and both task losses
reached the shared encoder. The R2 module has 65,744 parameters and
M1 has 8,904, for a total of 74,648 in each arm. Jobs 54503316 and
54503317 used one NVIDIA L4 each with two CPU cores.

### 2.4 Reading it

- The ratio of the median initial shared gradient norms was 5.28.
  The fitting-only rule clipped the instance weight to 4.0.
- The final unweighted J1 instance loss was 0.0063, compared with
  0.0265 for sequential B2. Compare the unweighted task terms since
  the joint objective applies the instance weight.
- B2 and J1 spent the same number of updates on each module.
  Mean semantic loss at the final epoch was 0.0071 in B2 and
  0.0146 in J1.
- D12 supplied 6,843 TP, 1,918 SAP, 5,342 SP and 38,748 Sacrum
  semantic targets. Its 14,103 instance points covered 226 observed
  scene-local identities. Training sampled 2,056 disconnected
  positives and 404 nearby negatives from them.

### 2.5 Files

| File | Contents |
|---|---|
| `checkpoints/{B1,B2,J1}/checkpoint.pt` | Trained parameter arrays |
| `checkpoints/{B1,B2,J1}/training.json` | Loss histories, gradients, resolved budgets and timing |
| `review/training_curves.png` | Semantic and instance loss curves |

## 3. G0 recovery — does joint optimization improve the anatomical partition?

`stage1_landmark_v11_run predict` evaluates each representation through
one unchanged G0 decoder. The scoring stage opens internal test
references after all actor predictions have been sealed.

**Criterion.** Preserve strict overall and TP recovery and overall
recovery at 75% coverage. Require a SAP or SP gain in recovery or
grouping. Allow zero additional fragmented references, merged
predictions or pure duplicates in either SAP or SP. Treat a per-class
increase in unsupported clusters above the larger of five or 20% as
substantial. J1 must also preserve B2's strict and high-coverage totals.
Prefer J1 if it passes, then the best passing separate arm by strict and
high-coverage counts. Otherwise retain G0. The provisional strict target
is 90% in each class.

### 3.1 Method

- Use V8 one-to-one matching with at least 85% qualified purity.
  Score at 50% and 75% measured-reference coverage. Report micro
  and anatomy-macro results, including class availability.
- Keep actor probabilities, embeddings, initial density peaks,
  candidate centers and the final G0 membership apart from reference
  arrays. Preserve all unassigned measured points.
- Use the existing V9.1 alternating-query diagnostics to separate
  representation geometry, approximate physical center discovery and
  point assignment. The embedding query uses held reference points
  and is evaluator-only. An unmatched physical center is a diagnostic,
  since the measured cluster need not have a central surface.
- Retrieve first-visible and qualified measured support from V10.1
  references. Unobserved identities and sparse references remain
  outside the matching denominator.

### 3.2 Setup

```bash
sbatch hpg/jobs/stage1_landmark_v11_finish.sbatch "$runtime" "$data" "$out" \
  "$project/artifacts/stage1-model-b-v7-20261205/browser_runtime"
```

### 3.3 Results

| Cohort | Arm | Strict micro | At 75% micro | Strict anatomy macro | At 75% anatomy macro | Unassigned measured points |
| --- | --- | --- | --- | --- | --- | --- |
| training | B0 | 193/216 (89.4%) | 179/216 (82.9%) | 89.5% | 84.1% | 84748 |
| training | B1 | 194/216 (89.8%) | 180/216 (83.3%) | 90.1% | 84.4% | 84583 |
| training | B2 | 213/216 (98.6%) | 207/216 (95.8%) | 97.1% | 94.8% | 83818 |
| training | J1 | 215/216 (99.5%) | 214/216 (99.1%) | 97.9% | 97.5% | 83422 |
| internal test | B0 | 60/69 (87.0%) | 55/69 (79.7%) | 85.3% | 78.2% | 24661 |
| internal test | B1 | 57/69 (82.6%) | 53/69 (76.8%) | 80.5% | 74.7% | 24652 |
| internal test | B2 | 62/69 (89.9%) | 58/69 (84.1%) | 88.4% | 83.2% | 24806 |
| internal test | J1 | 63/69 (91.3%) | 59/69 (85.5%) | 90.1% | 84.2% | 24677 |

#### Training anatomical structure metrics

| Part | Arm | Anatomies | Strict micro | Strict anatomy macro | At 75% micro | Largest cluster coverage | Qualified purity | Fragmented | Merged | Pure duplicates | Unsupported |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| TP | B0 | 12 | 85/90 (94.4%) | 95.4% | 83/90 (92.2%) | 97.3% | 93.2% | 0 | 0 | 0 | 98 |
| TP | B1 | 12 | 85/90 (94.4%) | 95.4% | 83/90 (92.2%) | 97.4% | 93.4% | 0 | 0 | 0 | 100 |
| TP | B2 | 12 | 89/90 (98.9%) | 99.1% | 88/90 (97.8%) | 99.8% | 97.1% | 1 | 0 | 1 | 130 |
| TP | J1 | 12 | 90/90 (100.0%) | 100.0% | 89/90 (98.9%) | 99.6% | 93.4% | 0 | 0 | 0 | 154 |
| SAP | B0 | 11 | 63/72 (87.5%) | 89.9% | 58/72 (80.6%) | 90.2% | 89.6% | 0 | 2 | 0 | 65 |
| SAP | B1 | 11 | 62/72 (86.1%) | 89.0% | 57/72 (79.2%) | 90.2% | 90.7% | 0 | 4 | 0 | 61 |
| SAP | B2 | 11 | 71/72 (98.6%) | 98.7% | 71/72 (98.6%) | 99.4% | 98.2% | 0 | 0 | 0 | 70 |
| SAP | J1 | 11 | 72/72 (100.0%) | 100.0% | 72/72 (100.0%) | 99.5% | 97.8% | 0 | 0 | 0 | 69 |
| SP | B0 | 12 | 45/54 (83.3%) | 78.3% | 38/54 (70.4%) | 86.4% | 89.4% | 8 | 8 | 5 | 173 |
| SP | B1 | 12 | 47/54 (87.0%) | 81.7% | 40/54 (74.1%) | 87.7% | 90.9% | 9 | 6 | 3 | 162 |
| SP | B2 | 12 | 53/54 (98.1%) | 91.7% | 48/54 (88.9%) | 92.8% | 96.9% | 5 | 3 | 2 | 109 |
| SP | J1 | 12 | 53/54 (98.1%) | 91.7% | 53/54 (98.1%) | 97.6% | 98.8% | 0 | 0 | 2 | 104 |

#### Internal test anatomical structure metrics

| Part | Arm | Anatomies | Strict micro | Strict anatomy macro | At 75% micro | Largest cluster coverage | Qualified purity | Fragmented | Merged | Pure duplicates | Unsupported |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| TP | B0 | 4 | 24/26 (92.3%) | 91.0% | 23/26 (88.5%) | 93.6% | 87.1% | 0 | 0 | 0 | 43 |
| TP | B1 | 4 | 24/26 (92.3%) | 91.0% | 23/26 (88.5%) | 94.0% | 87.2% | 0 | 0 | 0 | 43 |
| TP | B2 | 4 | 24/26 (92.3%) | 91.0% | 23/26 (88.5%) | 96.0% | 88.9% | 0 | 2 | 0 | 45 |
| TP | J1 | 4 | 24/26 (92.3%) | 91.0% | 24/26 (92.3%) | 96.2% | 90.8% | 0 | 1 | 0 | 52 |
| SAP | B0 | 4 | 20/24 (83.3%) | 81.2% | 19/24 (79.2%) | 90.1% | 93.5% | 0 | 2 | 0 | 30 |
| SAP | B1 | 4 | 20/24 (83.3%) | 81.2% | 18/24 (75.0%) | 89.7% | 93.4% | 0 | 1 | 0 | 30 |
| SAP | B2 | 4 | 22/24 (91.7%) | 90.6% | 19/24 (79.2%) | 91.3% | 95.8% | 0 | 0 | 0 | 23 |
| SAP | J1 | 4 | 23/24 (95.8%) | 93.8% | 20/24 (83.3%) | 92.8% | 97.3% | 0 | 1 | 0 | 26 |
| SP | B0 | 4 | 16/19 (84.2%) | 82.5% | 13/19 (68.4%) | 77.3% | 86.8% | 4 | 0 | 4 | 60 |
| SP | B1 | 4 | 13/19 (68.4%) | 67.5% | 12/19 (63.2%) | 71.5% | 85.7% | 5 | 1 | 5 | 51 |
| SP | B2 | 4 | 16/19 (84.2%) | 82.5% | 16/19 (84.2%) | 82.4% | 80.6% | 3 | 3 | 4 | 24 |
| SP | J1 | 4 | 16/19 (84.2%) | 82.5% | 15/19 (78.9%) | 92.8% | 85.7% | 0 | 1 | 0 | 30 |

#### Internal test by anatomy

| Anatomy | Qualified TP / SAP / SP | B0 | B1 | B2 | J1 |
| --- | --- | --- | --- | --- | --- |
| s0358 | 5 / 4 / 4 | 9 | 9 | 10 | 10 |
| s0519 | 8 / 7 / 5 | 20 | 19 | 20 | 19 |
| s1123 | 4 / 5 / 5 | 12 | 10 | 12 | 13 |
| s1364 | 9 / 8 / 5 | 19 | 19 | 20 | 21 |

#### Internal test grouping diagnostics

| Part | Arm | Near-neighbor separation | Consecutive-level separation | Disconnected consolidation |
| --- | --- | --- | --- | --- |
| TP | B0 | 0/0 of 0 | 17/17 of 20 | 14/15 of 17 |
| TP | B1 | 0/0 of 0 | 17/17 of 20 | 14/15 of 17 |
| TP | B2 | 0/0 of 0 | 17/17 of 20 | 16/17 of 17 |
| TP | J1 | 0/0 of 0 | 19/19 of 20 | 15/15 of 17 |
| SAP | B0 | 0/0 of 1 | 16/16 of 17 | 6/10 of 12 |
| SAP | B1 | 0/0 of 1 | 16/16 of 17 | 6/10 of 12 |
| SAP | B2 | 0/0 of 1 | 16/16 of 17 | 9/11 of 12 |
| SAP | J1 | 0/0 of 1 | 16/16 of 17 | 9/11 of 12 |
| SP | B0 | 5/7 of 8 | 9/11 of 15 | 12/13 of 16 |
| SP | B1 | 3/7 of 8 | 9/13 of 15 | 11/12 of 16 |
| SP | B2 | 4/6 of 8 | 10/13 of 15 | 15/15 of 16 |
| SP | J1 | 8/8 of 8 | 15/15 of 15 | 15/15 of 16 |

#### Four-class semantics and qualified Other routing

Cells for TP/SAP/SP/Sacrum give precision / recall / F1 on the four-class qualified mask.

| Cohort | Arm | TP | SAP | SP | Sacrum | Macro F1 | Correct foreground routing | Qualified Other routed | All measured points routed |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| training | B0 | 95.8% / 97.8% / 96.8% | 87.6% / 91.1% / 89.3% | 95.2% / 96.0% / 95.6% | 99.4% / 98.7% / 99.0% | 95.2% | 13504/14103 | 7286/11232 | 69973/152938 |
| training | B1 | 95.8% / 97.8% / 96.8% | 87.6% / 91.1% / 89.3% | 95.2% / 96.0% / 95.6% | 99.4% / 98.7% / 99.0% | 95.2% | 13504/14103 | 7286/11232 | 69973/152938 |
| training | B2 | 98.6% / 100.0% / 99.3% | 98.4% / 99.9% / 99.1% | 99.3% / 99.9% / 99.6% | 100.0% / 99.6% / 99.8% | 99.4% | 14093/14103 | 7381/11232 | 70816/152938 |
| training | J1 | 98.2% / 99.8% / 99.0% | 97.2% / 99.9% / 98.5% | 99.1% / 99.8% / 99.4% | 100.0% / 99.4% / 99.7% | 99.2% | 14056/14103 | 7624/11232 | 71253/152938 |
| internal test | B0 | 92.5% / 94.8% / 93.6% | 91.8% / 90.1% / 90.9% | 94.7% / 92.1% / 93.4% | 97.3% / 97.7% / 97.5% | 93.8% | 3905/4225 | 3638/5687 | 22387/46560 |
| internal test | B1 | 92.5% / 94.8% / 93.6% | 91.8% / 90.1% / 90.9% | 94.7% / 92.1% / 93.4% | 97.3% / 97.7% / 97.5% | 93.8% | 3905/4225 | 3638/5687 | 22387/46560 |
| internal test | B2 | 95.3% / 96.6% / 96.0% | 94.4% / 92.1% / 93.2% | 94.7% / 96.2% / 95.5% | 98.5% / 98.0% / 98.2% | 95.7% | 4022/4225 | 3548/5687 | 22265/46560 |
| internal test | J1 | 95.6% / 97.2% / 96.4% | 93.9% / 92.8% / 93.3% | 94.7% / 94.8% / 94.7% | 98.3% / 98.0% / 98.2% | 95.7% | 4006/4225 | 3685/5687 | 22366/46560 |

#### Internal test quality gate

| Arm | Verdict | Failed guards |
| --- | --- | --- |
| B1 | Fail | overall · strict · lower than B0, overall · coverage 75 · lower than B0, SP · fragmented · higher than B0, SP · merged · higher than B0, SP · duplicate pure predictions · higher than B0 |
| B2 | Fail | SP · merged · higher than B0 |
| J1 | Fail | SP · merged · higher than B0 |

**Verdict.** All four arms produced exact-index G0 partitions.
The three new arms failed the predefined quality gate.

### 3.4 Reading it

- **B0 to B1.** Fine-tuning M1 on D12 reduced strict recovery from
  60/69 to 57/69 and at-75% recovery from 55/69 to 53/69. All three
  lost strict matches were SP. The semantic arrays and routing were
  identical. This measures the tested D12 fine-tuning schedule on the
  existing checkpoint.
- **B1 to B2.** Retraining R2 then M1 raised four-class macro F1 from
  93.8% to 95.7%, strict recovery from 57/69 to 62/69 and at-75%
  recovery from 53/69 to 58/69. All four anatomies gained at least
  one strict match. B2 added three merged SP predictions over B0.
- **B2 to J1.** Joint training gained one strict and one at-75% match.
  Strict paired anatomy-macro recovery increased by 1.7 percentage
  points with a 95% interval from −2.6 to +5.8. F1 was 95.7% to one
  decimal for both models. J1 recovered one more SAP, tied TP and SP
  strict counts, and reduced fragmented SP references from three to
  zero. The four-case comparison leaves superiority unresolved.
- **B0 to J1.** J1 added three strict and four at-75% matches. TP tied
  at 24/26 and SAP rose from 20/24 to 23/24. SP stayed at 16/19
  strict, improved from 13/19 to 15/19 at 75% coverage and increased
  largest-cluster coverage from 77.3% to 92.8%. SP fragmentation and
  pure duplicates each dropped from four to zero. The strict paired
  anatomy-macro difference was +4.7 points with a 95% interval from
  −1.8 to +8.6. TP and SAP cleared 90% strict micro recall in J1.
- **The decisive merge.** On s0358, one J1 SP cluster contained
  five qualified L3 SP points and three qualified L4 left SAP points.
  Its 62.5% purity and two substantial identities triggered the
  unchanged merge rule. This was cross-part contamination. J1
  separated 8/8 scored close SP neighbors, compared with 5/7 for G0.
  The additional merge still triggered the predeclared veto.
- **Specific repair and damage.** On s1123, J1 consolidated L4 SP from
  145/306 points in the largest B0 cluster to 274/306 at 99.6% purity.
  It recovered L5 left TP and lost L2 left TP when the largest
  TP-predicted cluster included three qualified right SAP points.
  On s0519, J1 assigned 93/104 L5 SP points to a cluster with 79.5%
  qualified purity, below the 85% threshold.
- **Remaining failure modes.** Seventeen of 100 source target identities
  lacked first-visible source-part returns, 76 had transferred
  references and 69 met eligibility. Among J1's six strict misses,
  two failed semantic support, two overlapped a substantial merge,
  one lacked a matched physical center and one failed assignment or
  purity. Qualified Other routing rose from 3,638/5,687 for B0 to
  3,685/5,687 for J1. Unsupported predictions remain unverified.
- **Representation and decoder.** The reference-assisted embedding
  diagnostic improved from 2,071/2,090 to 2,082/2,090 held reference
  queries with J1. Among eligible queries with matched centers, J1
  assigned 1,353/1,369 correctly, compared with 1,438/1,556 for B0.
  J1 had more unmatched physical centers, 20/69 versus 15/69.
  The diagnostic records residual center discovery and assignment
  problems on the same measured support.
- **Independent confirmation.** Preserve J1 as research evidence.
  The extra merge and four-anatomy exploratory scope leave it short
  of the predefined requirement for advancement. G0 remains the
  reference. No thresholds changed after testing.

#### Exact transitions and failure decomposition

| Comparison | Previously correct preserved | New strict matches | Previous strict matches lost |
| --- | --- | --- | --- |
| B1-B0 | 57 | None | s0519 L2_SP · s1123 L3_SP, L5_SP |
| B2-B1 | 56 | s0358 L2_SAP_L · s0519 L2_SP · s1123 L3_SP, L5_SP, L5_TP_L · s1364 L5_SAP_L | s1123 L2_TP_L |
| J1-B2 | 61 | s1123 L4_SP · s1364 L2_SAP_R | s0519 L5_SP |
| J1-B0 | 58 | s0358 L2_SAP_L · s1123 L4_SP, L5_TP_L · s1364 L2_SAP_R, L5_SAP_L | s0519 L5_SP · s1123 L2_TP_L |

| Arm | Missing matched centers / reference centers | Correct instances among eligible queries at matched centers | Embedding prototype queries correct | Semantic class misses | Confidence misses | Merge misses | Fragment misses | Missing center | Assignment or purity misses |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| B0 | 15/69 | 1438/1556 | 2071/2090 | 5 | 0 | 1 | 1 | 0 | 2 |
| B1 | 16/69 | 1413/1585 | 2069/2090 | 5 | 0 | 1 | 4 | 0 | 2 |
| B2 | 12/69 | 1615/1757 | 2063/2090 | 0 | 1 | 2 | 1 | 1 | 2 |
| J1 | 20/69 | 1353/1369 | 2082/2090 | 2 | 0 | 2 | 0 | 1 | 1 |

### 3.5 Files

| File | Contents |
|---|---|
| `prediction_freeze.json` | Physically separate exact-index actor predictions for all arms and both cohorts |
| `evaluation.json` | Per-class confusion, Other routing, per-anatomy scores, exact transition identities and gate |
| `center_diagnostics.json` | Measured center correspondence and reference-assisted query results |
| `review/` | Diagnostic figures and exact-index NPZ, CSV and PLY maps for all four test cases and arms |

## 4. Review and integrity — which measured outputs are ready for handoff?

The review stage exports each internal test anatomy and renders interactive
actor and evaluator pages when a newly trained arm passes section 3.

**Criterion.** Preserve exact XYZ and indices in every exported format.
Keep evaluator arrays physically separate. Verify any generated interactive
viewer pair in actual Chromium WebGL.

### 4.1 Method

Review actual measured predictions and preserve anonymous actor identities.

### 4.2 Setup

Use the verification and packaging commands in the review ZIP.

### 4.3 Results

**Verdict.** Evaluation and exports passed. The gate selected
diagnostic figures and numerical maps, so interactive rendering and
native Chromium verification did not apply to this release.

- Slurm 54503362 passed 196 landmark regression checks, including
  five V11 tests. It sealed 64 G0 prediction files on 199,498
  measured vertices per arm.
- All four internal test anatomies exported four partitions each.
  The sixteen maps preserve exact XYZ and original indices in
  NPZ, CSV and colored PLY. The test dataset has 46,560 points.
- The static review uses actual measured predictions. Inspect
  `s1123_comparison.png` for SP consolidation and
  `s0358_comparison.png` for the mixed SP-predicted region.
  Reference identities remain in evaluator records.

### 4.4 Reading it

Phase 1 remains open. Clinical validation is `NOT_ESTABLISHED`.

### 4.5 Files

`MODEL_B_V11_REVIEW.zip` and `MODEL_B_V11_REVIEW.zip.sha256` are stored in
`/blue/lampotan/share/vinhnguyen1/cssalt-sonogym/artifacts/stage1-model-b-v11-20261207/`.

```powershell
scp "vinhnguyen1@hpg.rc.ufl.edu:/blue/lampotan/share/vinhnguyen1/cssalt-sonogym/artifacts/stage1-model-b-v11-20261207/MODEL_B_V11_REVIEW.zip" "$env:USERPROFILE\Downloads\MODEL_B_V11_REVIEW.zip"
```

### Preparation retries

| Job | Defect | Effect |
|---|---|---|
| 54503168 | Reference-version lookup eagerly evaluated a legacy fallback on an expanded-only V8.2 row | Preparation stopped before training |
| 54503241 | V10.1 B0 records retain memberships but lack legacy embedding and center fields | Preparation stopped before training. The replacement uses the recorded fields and reruns the archived R2/M1 and G0 path for those cases |
