# V40 Scientific results

**Real supervision materially improves held-subject surface detection. Trained vertebral and Sacrum models improve selected intermediate measurements. The fixed simulation endpoint still favors V34.**

## 1. Real adaptation — does supervision reduce the sim-to-real gap?

**Criterion.** Increase paired held-subject surface F1 by at least five points and preferably ten while reporting precision and recall.

### 1.1 Method

Leave one participant out, use a different inner validator and train on the remaining seven in each full fold. Group every participant's robot and handheld sweeps. Tune only with inner validation and mark sets of permissible depths along manually traced rays. Untraced rays stay unknown. Preserve calibrated geometry and the 1 mm surface metric.

### 1.2 Setup

Seventeen checksum-verified bundles span nine people, 5,874 frames and 5,707 qualified positive-reference frames. The missing pilot handheld archive returned login HTML from its available publisher endpoints. The matched robot group includes seven people and the handheld group six. [Model A commands and provenance](model_a_adaptation/)

### 1.3 Results

| Nine-fold model | Robot F1@1 mm | Handheld F1@1 mm | Change from matched frozen V4 A |
|---|---:|---:|---:|
| Frozen V4 A | 30.49% | 31.66% | Reference |
| Real-only categorical depth | 67.11% | 66.29% | +36.62 / +34.62 pp |
| Full fine-tune from V4 A | 68.32% | 64.36% | +37.83 / +32.69 pp |
| Real-only dense surface map | 53.14% | 47.30% | +22.65 / +15.64 pp |

Scratch gains have paired 95% intervals [30.72, 42.38] pp robot and [27.84, 40.38] handheld. Fine-tune minus scratch is +1.21 pp [−1.33, 3.86] and −1.93 pp [−4.29, 0.23].

**Verdict.** Both categorical adaptation methods exceed the real target internally. Matched folds leave the relative benefit of simulated initialization unresolved.

### 1.4 Reading it

- Scratch precision/recall are 62.85/73.39% robot and 57.74/78.60% handheld. Fine-tune retains more reference returns at 82.11% and 82.17% recall.
- This is internal cross-validation on previously inspected participants. The historical 16-sweep zero-shot benchmark remains frozen at 31.79% and 31.66% V4 A F1. The new matched robot cohort includes the original engineering pilot.
- Clinical effectiveness and external anatomical identity are outside the available real reference.

### 1.5 Files

[Adaptation evidence and provenance](model_a_adaptation/). Native participant rows and raw image panels stay in the ignored cluster output.

## 2. Learned verifier — can an independent model resolve false echoes?

**Criterion.** Improve the same endpoint and precision at baseline recall, then test transfer to adapted detector predictions.

### 2.1 Method

Fit a confidence-feature model, an image-context CNN and their fusion. Qualify candidate labels by agreement or clear disagreement with a traced depth on the same physical ray. Keep unannotated regions outside the candidate labels. Fit and select using the same nested participant roles as adaptation.

### 2.2 Setup

Twenty-seven principal fits on nine outer folds. Select thresholds on inner held-validation participants. Use the fixed forensic calibration and surface metric on outer subjects. [Verification and composition commands](surface_verifier/)

### 2.3 Results

| V4 A candidate method | Robot F1@1 mm | Handheld F1@1 mm |
|---|---:|---:|
| Frozen detector | 30.48% | 31.66% |
| Learned scalar confidence | 33.43% | 37.72% |
| Image CNN | 50.40% | 48.19% |
| Image and confidence fusion | 50.88% | 48.81% |

At matched historical recall, the held curve puts fusion precision at 45.97% robot versus 20.63%. On the four reachable handheld subjects, paired precision rises 20.45% to 39.18%. The other two handheld curves do not reach that recall. The held curve is descriptive and supplies no deployment threshold.

E7 transfers the learned verifier to A3 predictions and reaches 61.74% and 57.00%, losing 6.57 pp [−9.20, −4.20] and 7.35 pp [−11.46, −3.66] compared with matched full fine-tuning.

**Verdict.** The frozen-detector verifier improves precision and surface F1. Its fixed composition with A3 damages the principal endpoint.

### 2.4 Reading it

- Frozen-input operating recall falls from 59.63% to 53.03% robot and 67.58% to 57.55% handheld. Matched-recall curves expose a different operating tradeoff.
- B2.3 candidate AUROC is 0.969 robot and 0.963 handheld on qualified marked-ray candidates. This measures discrimination against the specified trace, rather than against all anatomy in an image.

### 2.5 Files

[Verifier reports, training evidence and public curves](surface_verifier/).

## 3. Simulation anatomy — do trained representations carry through to joint correctness?

**Criterion.** Improve the fixed lumbar endpoint. Consider 85% the minimum meaningful milestone and retain 90% as the primary target.

### 3.1 Method

Compare single and multi-view registered global representations plus a revised measured-Sacrum-negative objective. Cross-fit the spatial anchor and transition models and a bounded local anchor revision. Use measured Sacrum association and anonymous grouping for levels. Freeze measured point identities in the controlled C/D integration.

### 3.2 Setup

Fifteen C fits and fifteen D fits over five anatomy folds. V34 holds 23,272/28,138 (82.71%). V39 side and local evidence reaches 23,320/28,138. All measures so far are on the original 44 development-exposed cases. Two stages of evaluator-only recovery repaired a JSON integer serialization issue in D and a coordinate convention and empty-list issue in C. Trained checkpoints and held heatmaps remained sealed.

### 3.3 Results

C2R improves center F1 by 13.85 pp [8.65, 18.98] and boundary F1 by 6.90 pp [2.25, 11.63] over C2. The standalone revised decoder reaches 20,099/28,138; an evaluator-only best assignment over its measured groups tops out at 22,674/28,138. The C2R and learned Sacrum composition reaches 20,457/28,138 with incumbent fallback. The boundary model with fallback lowers edge MAE 6.29→5.56 mm with 433 fewer correct joint bins. The bounded residual reassociation reaches 23,054/28,138 and likewise falls short.

**Verdict.** Improved intermediate localization is supported. Neither global partitioning nor anchor refinement improves fixed joint accuracy under the tested integration.

### 3.4 Reading it

- Extra/spurious center proposals and ownership partition quality remain binding constraints. Higher center precision alone does not establish a better group map.
- The 12 metadata candidates reserved in V39 remain unopened after a provenance recheck. Patient aliases and blinded scanner coverage remain unqualified.
- No targeted additional acquisition ran. Observable grouping and association errors outweighed a demonstrated need for additional coverage.

### 3.5 Files

[Global anatomy](global_vertebra/README.md) · [Sacrum training and failures](sacrum_transition/REPORT.md) · [Simulation integration](integration/REPORT.md)

## 4. Data efficiency, mixed replay and verification refinements

A completed **45 actual fits**. The secondary training runs use the same three availability-selected outer folds and remain separate from nine-fold results.

| A experiment on three matched folds | Robot F1@1 mm | Handheld F1@1 mm |
|---|---:|---:|
| Full real fine-tune with all seven fitting people | 67.65% | 66.37% |
| Gradual unfreezing | 67.51% | 67.13% |
| Replay with simulation loss weight 0.25 | 68.24% | 66.92% |
| Replay with simulation loss weight 1.0 | 67.23% | 66.62% |
| Fine-tune with one real fitting participant | 63.63% | 62.02% |
| Fine-tune with two real fitting participants | 65.89% | 63.83% |
| Fine-tune with four real fitting participants | 67.19% | 65.84% |

Each replay arm used 39,936 exposures in each domain across the three folds. Both retained the exact real exposure and update budgets of the matched A3 fits. Replay weight 1.0 retained 98.73% F1 at frozen threshold 0.45 on the prespecified four-anatomy V4 additional-held clean simulation sample, compared with 98.87% frozen V4 A and 77.27% matched fold-1 real-only fine-tuning. The 0.25 arm reached 97.83%. At real-calibrated thresholds the corresponding fine-tune, 0.25 and 1.0 values are 78.77%, 96.51% and 97.81%. Scratch reaches 50.24% at 0.45 and 13.89% at its real-calibrated threshold on that sample. The simulation retention comparison uses archived, project-exposed cases excluded from the applicable detector fit.

The limited sample supports a simulator retention effect from replay. It does not establish a F1 advantage for replay on real data or sample efficiency of simulated initialization versus scratch. The pretrained data-efficiency curve isolates the number of real fitting participants under one initialization.

The 10 mm only B context ablation adds nine genuine fits, reaching **52.51% robot and 51.75% handheld F1** on the frozen V4 A input. The corresponding paired gains against frozen V4 A are +22.02 pp [18.86, 25.04] and +20.09 [14.63, 24.97]. At frozen recall, its held descriptive precision is 46.22% across all seven robot subjects and 40.59% across five of six reachable handheld subjects. The secondary scratch+B2.3 composition also loses F1, reaching 59.80% robot and 58.98% handheld across the same nine folds.

[Adaptation budgets, curves and retention](model_a_adaptation/) · [Context ablation and both verifier integrations](surface_verifier/)

## 5. Fresh-cloud integration on the retrospective simulation subset

V34 repair uses frozen incumbent and donor vertex identities. The changed-cloud experiment runs original V16.4 P2 on fresh reconstructed geometry after exact archive parity. Twelve retrospective anatomies pass the frozen upstream and downstream fitting/selection ancestry checks. This subset retains its original 7,548 reference bins and does not replace the 44-case official V34 domain.

| Arm on 12 retrospective scans | Correct / 7,548 | Change vs frozen V4 A + P2 |
|---|---:|---:|
| Archived E0 P2 | 4,874 | −1.09 pp |
| Frozen V4 A with fresh P2 | 4,956 | Reference |
| Archived V34 | 5,746 | +10.47 pp |
| E2 fine-tuned A3 fold 0 with fresh P2 | 3,473 | −19.65 pp [−32.37, −9.58] |
| E3 frozen V4 A with B2.3 and fresh P2 | 2,445 | −33.27 pp [−53.72, −14.22] |
| E8 A3 + B2.3 + fresh C2R/D | 1,625 | −44.13 pp [−61.53, −27.27] |

The full learned pipeline compounds fresh calibrated observations, computes geometric side and applies only C2R and D checkpoints whose fitting/validation rosters exclude each anatomy. It numbers seven scans and abstains on anchor association in five. Compared with V4 A P2, measured support falls from 7,500 to 6,433 lumbar bins, with 3,178 further on-support abstentions. Gains/damage are 307/3,638. Real surface improvements therefore coexist with substantial simulated anatomical regression in the tested compositions.

[Exact changed-cloud procedures, native metrics and split provenance](integration/retrospective_p2/README.md)

### Matched replay recovery

Replay weight 1.0 from predeclared real fold 1 reaches **4,700/7,548 lumbar bins** with fresh P2 on the same eligible retrospective simulation subset. The matched frozen V4 A + P2 reaches 4,956. The change is −3.39 pp [−12.52, +4.71], with 391 gained and 647 damaged bins. Measured support is 7,475 versus 7,500, with 773 versus 448 on-support abstentions. The result is closer to the frozen pipeline than A3 fold 0's 3,473 correct bins. The different real folds prevent causal attribution of their joint accuracy difference to replay. The matched clean surface retention comparison tests that mechanism separately.

## Research decision and execution

V40 completed **111 trained fits**. A contributed 45, B contributed 36, and C and D each contributed 15. E2, E3, E7, E8 and retrospective replay are inference and evaluation using saved checkpoints. The 32 Slurm allocations include 28 completed runs and four recovered engineering failures, with 6,886 allocated CPU-seconds and 2,487 allocated L4-seconds. Peak concurrency was four CPUs and two GPUs. [Execution notes and accounting](coordinator/README.md)

The study supports internal real surface improvement from supervised fitting, a verifier gain on its frozen candidate distribution, improved intermediate localization under the C2R objective, and conditional retention with mixed replay. The learned replacements did not clear the fixed simulation joint milestone or promotion safeguards.

The optional 3D CNN was not fitted. The qualified registered cache supports projection models and their controlled revision. No separate simulation-only, tracked or listwise verifier was fitted. The completed candidate objectives used qualified real traces, and transferring the frozen verifier directly to adapted predictors harmed accuracy. No shared C/D encoder or targeted acquisition was run. The completed independent heads and E8 found partition and association failures with existing observations. Independent human and anatomy confirmation remains open.

[Historical V39](../stage1_v39/REPORT.md) · [Slurm allocation ledger](coordinator/evidence/scheduler.psv)
