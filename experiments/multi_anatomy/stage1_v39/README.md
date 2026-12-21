# V39 End-to-end anatomical accuracy and sim-to-real generalization

V39 tests what can improve measured anatomical localization and real-ultrasound surface detection. This directory contains isolated diagnostics and experimental actors. Archived inference, acquisition, training, and evaluators remain available at their original revisions.

[Read the scientific decision and measured results](REPORT.md) · [Code and data audit](DEFECTS.md)

## Evidence and scope

| Workstream | Evidence boundary | Entry point |
|---|---|---|
| A | Frozen checkpoints and locked Cavalcanti comparison. Candidate diagnostics on previously inspected subjects are exploratory. | [model_a](model_a/) |
| B | Archived point clouds, source observations and fixed-mask replays. Measured and inferred layers remain distinguishable. | [reconstruction](reconstruction/) |
| C | Frozen V34 domain, evaluator-only capacity, actor-only geometry pilots, and historical controls. | [structure](structure/) · [laterality](coordinator/laterality.py) |
| D | Archived observations and Model C route maps. Simulator acquisition requires evidence of a change in downstream decisions. | [acquisition](acquisition/) |
| E | Reference reconciliation, anatomy exposure, paired uncertainty, and integration decisions. | [coordinator](coordinator/) |

The experimental branch starts at V38. V38 and V4 diverge at the published Model A V3 commit. The V4 tree contains the V4 experiment and imports from the earlier domain-randomization tree. V38 includes the later anatomical evidence and Model C experiments. Their histories stay separate. Historical V4 training and evaluation are replayed using the pinned runtime and source archive through V39 entry points. This preserves the production actor and avoids replacing V38 with V4 experiment dependencies.

| Branch | Pinned archive revision |
|---|---|
| `experiment/model-b-v38-anatomical-evidence` | `4720aad3fdf007614a0ac093d5acd97d20ea7c2e` |
| `experiment/model-b-v37-hierarchical` | `5e987d8a444b67388d23314b13d1253cc781b434` |
| `experiment/model-c-v35` | `6ef66a46c9c4a624361c83a28a0eb8366810e98e` |
| `experiment/v36-surface-connectivity` | `690f66622ec51e073f40727b04f95090e0a6aeb2` |
| `experiment/pre-v36-feasibility` | `17c3022544ce1c83e40ae9a1b9430c4e8097c7c2` |
| `experiment/stage1-model-b-v34` | `80bd34b7ed39aaeafee7e49898e972c9625b9c6f` |
| `experiment/stage1-model-a-v3` | `1ef1df2e486066d0fbf23551c363484d539d4706` |
| `review/model-a-domain-randomization` | `f9aa14d017e5b5501168e9a48ad4793e7687bb90` |
| `review/model-a-v4-anatomy-scaling` | `55db57845ff916d18aafaca0ae8df5246f287401` |

## Reproduction

The jobs run from the root of the V39 checkout. The existing SonoGym environment and data remain read-only. HiPerGator Slurm scripts resolve the historical artifacts from sibling project directories on Orange and the canonical project on Blue. Result directories live under `artifacts/stage1-v39` in the V39 checkout. Source revisions, content hashes and scheduler records are needed together to reproduce the run.

```bash
git merge-base 4720aad3fdf007614a0ac093d5acd97d20ea7c2e 55db57845ff916d18aafaca0ae8df5246f287401
git diff --name-status 1ef1df2e486066d0fbf23551c363484d539d4706 55db57845ff916d18aafaca0ae8df5246f287401 -- experiments/multi_anatomy
bash -n experiments/multi_anatomy/stage1_v39/coordinator/laterality.sbatch
bash -n experiments/multi_anatomy/stage1_v39/coordinator/inventory.sbatch
```

Submit the scripts for the selected diagnostic with the recorded dependencies and account. A live allocation check precedes submissions. Historical images, model weights, raw logs and patient-level source artifacts stay on the cluster.

## Decisions frozen before scoring

- Keep all 44 historical anatomies development-exposed. Score the unchanged 28,138-bin lumbar and 82,788-bin full reference domains with a 2 mm correspondence tolerance. Preserve the reference mask, case inclusion and cohort identities.
- Use the published V32/V34 correctness safeguards for structural promotion. Include support, matched reference anchor, 99% correctness preservation, per-cohort and per-domain historical effects, protection of strong cases, and catastrophic-regression checks.
- Archive evaluator-only ceilings as separate rows. The 90% target is 25,325 correct lumbar bins. The intermediate target is 23,918. The stretch target is 26,000.
- Actor geometry uses images, measured poses, surface coordinates, and frozen predictions. Reference arrays are read only after actor outputs are sealed. Absolute numbering requires measured Sacrum association. Relative alternatives and abstentions remain distinct.
- Compare real operating metrics with the frozen 0.45 detector and original preprocessor, annotation support and subject aggregates. Report localized candidates separately from a single deployed output. The two real improvement targets are 10 percentage points above the corresponding exploratory V4 A result. Paired intervals resample subjects. Fixed-domain paired intervals resample anatomies.
- Novel fitting requires a mechanism and a successful preceding diagnostic. Prioritize frozen inference and archived evidence. Match simulation and real changes to the corresponding endpoint before integration.

## Human-supervised feasibility

All nine currently annotated Cavalcanti participants have appeared in engineering or exploratory evaluation, including the reserved engineering participant. The released thin cortical bands support surface localization. Acquiring TP, SAP, SP, Sacrum, side or level references would require separate expert labels and independent anatomical association.

A future approved study would first freeze an untouched, subject-separated confirmation cohort. Prefer newly annotated, eligible participants outside the currently inspected annotation set, with tracking and the same acquisition protocol recorded independently. Before assignment, verify participant overlap, annotation completeness, motion and acquisition coverage without looking at detector predictions. Use participant-level grouping for all robot and handheld scans. Within a disjoint development cohort, reserve subjects for adaptation and validation before revealing evaluation labels. Preserve unknown and out-of-coverage pixels as unknown.

| Arm | Fitting observations |
|---|---|
| R0 | Frozen V4 A |
| R1 | Same architecture trained only on the approved real adaptation subjects |
| R2 | Frozen V4 A initialization, fine-tuned on the approved real adaptation subjects |
| R3 | Same fine-tuning with paired simulated replay from already eligible simulator fitting anatomies |

The current campaign permits feasibility work. An adaptation study using previously held subjects requires separate approval. The frozen zero-shot benchmark stays preserved and any reuse for comparison remains exploratory.
