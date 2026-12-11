# Phase 1 Model A V3

## Decision

V3 A2 passed the reconstruction gate on D28, calibration and retrospective. The retained end-to-end pipeline stays with archived Model A and V16.4 P2. On D28, stronger reconstruction coincided with a 2,264-sample loss in fixed identity correctness and three new lumbar catastrophes. On retrospective, the +200 fixed-identity samples came with 96.56% shared-label preservation and a paired 95% interval spanning zero. E4 improved retrospective lumbar identity by 109 fixed samples and preserved 99.67% of shared correct labels there. Its D28 and calibration regressions preclude retention.

All 44 scans have development exposure. The final full-D28 models reserve calibration and retrospective anatomies for evaluation only.

## Data and training

The 44-anatomy archive contains 37,405 synchronized frames. D28 supplies 23,942 frames, 2,198,608 POSITIVE columns, 992,181 NONE columns and 400,511 IGNORE columns.

Each epoch traversed all distinct fitting frames once. The masked categorical cross-entropy weighted each anatomy inversely by its frame count.

The original U-Net has 23,570 parameters. The wider V2 U-Net has 46,382 parameters. Scratch learning rate began at 0.001 and transfer began at 0.0002. AdamW used identical image normalization and the same per-column target. Learning rates halved after epochs 12 and 24.

The inner 17-anatomy fits used two separate selection and calibration anatomies. Their held predictions are scored on each outer fold's seven omitted anatomies. Split-local fits were carried through to the outer comparison so both scratch architectures use matched data exposure.

Transfer lineage is disjoint from each inner split and outer holdout. Fold 3's fitting-side holdouts were reassigned before evaluation to leave all F7 dependencies in the fit. Fine-tuning is unavailable on folds 1 and 2.

Fitting curves were checked at every six passes. Extension from 18 to 36 required the frozen incremental F1 or echo-coverage criterion. The final model schedule and operating threshold came from D28 cross-fitted evidence, then both final models used all 28 D28 anatomies. Threshold transfer from cross-fitted models to the final weights adds uncertainty.

| Stage | Arm | Fit anatomies | Frames per pass | Passes | Examples | Updates | Init | Threshold |
|---|---|---:|---:|---:|---:|---:|---|---:|
| final | A2 | 28 | 23,942 | 18 | 430,956 | 26,932 | Scratch | 0.45 |
| final | A3 | 28 | 23,942 | 21 | 502,782 | 31,421 | F7 | 0.45 |
| fold-0 | A1 | 17 | 14,002 | 36 | 504,072 | 31,518 | Scratch | 0.53 |
| fold-0 | A2 | 17 | 14,002 | 18 | 252,036 | 15,758 | Scratch | 0.53 |
| fold-0 | A3 | 17 | 14,002 | 18 | 252,036 | 15,758 | F4 | 0.53 |
| fold-1 | A1 | 17 | 14,844 | 36 | 534,384 | 33,391 | Scratch | 0.35 |
| fold-1 | A2 | 17 | 14,844 | 18 | 267,192 | 16,694 | Scratch | 0.25 |
| fold-2 | A1 | 17 | 14,360 | 36 | 516,960 | 32,311 | Scratch | 0.60 |
| fold-2 | A2 | 17 | 14,360 | 36 | 516,960 | 32,310 | Scratch | 0.45 |
| fold-3 | A1 | 17 | 14,557 | 18 | 262,026 | 16,371 | Scratch | 0.53 |
| fold-3 | A2 | 17 | 14,557 | 18 | 262,026 | 16,369 | Scratch | 0.53 |
| fold-3 | A3 | 17 | 14,557 | 36 | 524,052 | 32,745 | F7 | 0.53 |

## Reconstruction

Echo coverage samples are shared across reconstructions. Preserved support uses the set of echo bins covered by the archived reconstruction. First-hit, full-surface and lumbar-qualified metrics and per-case results are in the CSVs.

| Cohort | Arm | Cases | Echo F1 | Covered at 2 mm | Baseline support preserved | Outliers >5 mm | Qualified lumbar coverage |
|---|---|---:|---:|---|---:|---:|---:|
| D28 | MA0 | 28 | 94.57% | 99,226/101,691 | 100.00% | 5.46% | 98.16% |
| D28 | A1 | 28 | 98.07% | 100,787/101,691 | 99.69% | 1.77% | 99.22% |
| D28 | A2 | 28 | 98.47% | 100,970/101,691 | 99.76% | 1.25% | 99.37% |
| D28 | A3 | 14 | 95.84% | 50,641/51,440 | 99.37% | 3.42% | 98.57% |
| D28 | A4 | 28 | 94.64% | 99,372/101,691 | 100.00% | 5.43% | 98.27% |
| D28 | Scratch | 28 | 98.47% | 100,970/101,691 | 99.76% | 1.25% | 99.37% |
| calibration | MA0 | 4 | 96.98% | 16,635/16,975 | 100.00% | 1.32% | 98.30% |
| calibration | A2 | 4 | 98.99% | 16,860/16,975 | 99.80% | 0.17% | 99.57% |
| calibration | A3 | 4 | 98.31% | 16,831/16,975 | 99.77% | 0.44% | 99.27% |
| calibration | A4 | 4 | 97.00% | 16,644/16,975 | 100.00% | 1.32% | 98.37% |
| calibration | Scratch | 4 | 98.99% | 16,860/16,975 | 99.80% | 0.17% | 99.57% |
| retrospective | MA0 | 12 | 95.04% | 44,725/45,750 | 100.00% | 4.91% | 97.97% |
| retrospective | A2 | 12 | 98.52% | 45,463/45,750 | 99.81% | 0.73% | 99.35% |
| retrospective | A3 | 12 | 97.68% | 45,327/45,750 | 99.77% | 1.52% | 98.99% |
| retrospective | A4 | 12 | 95.07% | 44,768/45,750 | 100.00% | 4.88% | 98.11% |
| retrospective | Scratch | 12 | 98.52% | 45,463/45,750 | 99.81% | 0.73% | 99.35% |

Cross-fitted D28 evidence selected **A2** for the full-D28 scratch fit.

28 D28 anatomies supplied enough complementary scratch support to screen the additive rule. The rule yielded material new support in 13 anatomies. Downstream additive reconstruction was enabled.

The additive rule accepts otherwise-unmeasured candidate rays only with calibrated independent-lane corroboration. It appends only previously unoccupied voxels and retains archived raw returns and fused representatives.

## End-to-end

E0 is the exact archived routing and V16.4 P2. E1 is selected V3 scratch, E3 is V3 fine-tuning where compatible, and E4 is the conditional additive arm. J-Long, G0, A1, E2, signed relations, H2/H3, S2 and P2 were held fixed. The A1 fallback and R2/G0 comparison on each new cloud were recomputed on that cloud.

| Cohort | Arm | Cases | Native correct / qualified | Fixed identity | Fixed lumbar identity | Shared gain | Shared damage | Shared preservation | New lumbar failures |
|---|---|---:|---|---|---|---:|---:|---:|---|
| D28 | E0 | 28 | 30,506/33,796 | 45,058/51,113 | 12,607/17,592 | 0 | 0 | 100.00% | — |
| D28 | E1 | 28 | 27,442/35,401 | 42,794/51,113 | 10,226/17,592 | 744 | 3,316 | 92.63% | s0519;s1123;s1379 |
| D28 | E3 | 14 | 15,164/18,717 | 21,522/25,314 | 6,252/9,548 | 415 | 1,382 | 93.81% | s1379 |
| D28 | E4 | 28 | 29,567/34,024 | 44,508/51,113 | 12,060/17,592 | 178 | 739 | 98.36% | s0058;s1123 |
| calibration | E0 | 4 | 5,934/6,268 | 7,221/8,190 | 2,198/2,998 | 0 | 0 | 100.00% | — |
| calibration | E1 | 4 | 6,296/6,519 | 7,424/8,190 | 2,352/2,998 | 260 | 109 | 98.49% | — |
| calibration | E3 | 4 | 6,217/6,417 | 7,400/8,190 | 2,352/2,998 | 246 | 105 | 98.54% | — |
| calibration | E4 | 4 | 5,893/6,301 | 6,951/8,190 | 1,923/2,998 | 23 | 296 | 95.90% | — |
| retrospective | E0 | 12 | 11,625/14,083 | 20,103/23,485 | 4,874/7,548 | 0 | 0 | 100.00% | — |
| retrospective | E1 | 12 | 12,240/14,797 | 20,303/23,485 | 4,943/7,548 | 708 | 690 | 96.56% | — |
| retrospective | E3 | 12 | 11,924/14,596 | 19,952/23,485 | 4,604/7,548 | 544 | 854 | 95.75% | — |
| retrospective | E4 | 12 | 11,819/14,176 | 20,215/23,485 | 4,983/7,548 | 170 | 67 | 99.67% | — |

Original R2/G0 native counts are 28,358/34,023, 6,014/6,268 and 11,633/14,083 for D28, calibration and retrospective.

| Cohort | Reconstruction | Official native correct / qualified | Official fixed identity | Scratch or transfer fixed difference vs matched archived P2 (95% interval) |
|---|---|---|---|---|
| D28 | E1 | 26,773/35,401 | 42,730/51,113 | -4.43 [-8.34, -1.34] pp |
| D28 | E3 | 11,841/18,717 | 20,120/25,314 | -3.49 [-10.17, +0.26] pp |
| D28 | E4 | 28,406/34,024 | 44,149/51,113 | -1.08 [-3.32, +0.12] pp |
| calibration | E1 | 6,291/6,519 | 7,364/8,190 | +2.48 [+0.95, +4.01] pp |
| calibration | E3 | 6,203/6,417 | 7,523/8,190 | +2.19 [+0.98, +3.62] pp |
| calibration | E4 | 6,072/6,301 | 7,431/8,190 | -3.30 [-9.27, +0.32] pp |
| retrospective | E1 | 12,121/14,797 | 20,521/23,485 | +0.85 [-1.24, +3.21] pp |
| retrospective | E3 | 12,286/14,596 | 20,486/23,485 | -0.64 [-2.36, +1.46] pp |
| retrospective | E4 | 11,525/14,176 | 20,141/23,485 | +0.48 [+0.01, +1.10] pp |

Anatomy-paired bootstrap intervals are reported with the cohort tables. A catastrophic change is a fixed lumbar accuracy crossing below 20% from at least 20%. Partial transfer coverage is evaluated on its matched subset.

## Difficult cases

| Anatomy | Arm | Fixed identity | Fixed lumbar | Selected native correct | Candidate oracle | Cluster oracle | Shared damage |
|---|---|---|---|---:|---:|---:|---:|
| s1372 | E0 | 1390/2045 | 49/623 | 104 | 548 | 1077 | 0 |
| s1372 | E1 | 1406/2045 | 41/623 | 103 | 507 | 1116 | 35 |
| s1372 | E3 | 1336/2045 | 3/623 | 7 | 599 | 1070 | 96 |
| s1372 | E4 | 1387/2045 | 48/623 | 105 | 430 | 1083 | 4 |
| s1233 | E0 | 1558/2066 | 253/745 | 770 | 836 | 1337 | 0 |
| s1233 | E1 | 1500/2066 | 186/745 | 689 | 830 | 1410 | 99 |
| s1233 | E3 | 1540/2066 | 229/745 | 766 | 870 | 1421 | 60 |
| s1233 | E4 | 1625/2066 | 320/745 | 863 | 863 | 1343 | 5 |
| s0727 | E0 | 1335/1709 | 279/549 | 548 | 551 | 623 | 0 |
| s0727 | E1 | 1438/1709 | 322/549 | 803 | 803 | 815 | 66 |
| s0727 | E3 | 1500/1709 | 394/549 | 778 | 786 | 786 | 33 |
| s0727 | E4 | 1334/1709 | 274/549 | 553 | 553 | 626 | 15 |
| s1395 | E0 | 1306/1678 | 203/502 | 684 | 748 | 783 | 0 |
| s1395 | E1 | 1326/1678 | 237/502 | 792 | 792 | 805 | 53 |
| s1395 | E3 | 1329/1678 | 234/502 | 783 | 783 | 796 | 53 |
| s1395 | E4 | 1321/1678 | 222/502 | 736 | 736 | 776 | 13 |
| s1391 | E0 | 750/1204 | 0/414 | 0 | 864 | 864 | 0 |
| s1391 | E1 | 766/1204 | 0/414 | 0 | 916 | 917 | 13 |
| s1391 | E4 | 750/1204 | 0/414 | 0 | 868 | 868 | 2 |
| s1123 | E0 | 437/936 | 211/687 | 368 | 934 | 1111 | 0 |
| s1123 | E1 | 248/936 | 0/687 | 0 | 447 | 1214 | 209 |
| s1123 | E3 | 422/936 | 203/687 | 369 | 938 | 1057 | 20 |
| s1123 | E4 | 296/936 | 70/687 | 128 | 688 | 1122 | 211 |
| s1405 | E0 | 1835/2406 | 258/782 | 763 | 773 | 1327 | 0 |
| s1405 | E1 | 1796/2406 | 232/782 | 823 | 924 | 1385 | 98 |
| s1405 | E4 | 1841/2406 | 264/782 | 785 | 831 | 1338 | 1 |
| s0720 | E0 | 1313/1374 | 415/462 | 766 | 768 | 768 | 0 |
| s0720 | E1 | 1175/1374 | 266/462 | 542 | 833 | 835 | 160 |
| s0720 | E3 | 1267/1374 | 363/462 | 715 | 715 | 814 | 67 |
| s0720 | E4 | 1317/1374 | 417/462 | 781 | 781 | 783 | 3 |
| s0058 | E0 | 1367/1461 | 445/512 | 789 | 804 | 861 | 0 |
| s0058 | E1 | 1427/1461 | 483/512 | 911 | 911 | 911 | 13 |
| s0058 | E4 | 924/1461 | 0/512 | 0 | 830 | 900 | 446 |
| s1379 | E0 | 1909/2072 | 825/938 | 1858 | 1858 | 1876 | 0 |
| s1379 | E1 | 1085/2072 | 0/938 | 1 | 1953 | 1955 | 845 |
| s1379 | E3 | 1094/2072 | 3/938 | 4 | 1951 | 1951 | 836 |
| s1379 | E4 | 1910/2072 | 828/938 | 1863 | 1863 | 1882 | 2 |

The interpretations below compare measured availability, representation, candidate availability and realized selection. They do not assign causation when stages remain confounded.

- **s1372**. Qualified lumbar echo cover 610 → 622. Fixed lumbar identity 49 → 41. The largest native oracle gap is candidate availability (609 points).

- **s1233**. Qualified lumbar echo cover 731 → 738. Fixed lumbar identity 253 → 186. The largest native oracle gap is candidate availability (580 points).

- **s0727**. Qualified lumbar echo cover 509 → 536. Fixed lumbar identity 279 → 322. The largest native oracle gap is cluster representation (74 points).

- **s1395**. Qualified lumbar echo cover 495 → 498. Fixed lumbar identity 203 → 237. The largest native oracle gap is cluster representation (155 points).

- **s1391**. Qualified lumbar echo cover 408 → 412. Fixed lumbar identity 0 → 0. The emitted numbering has a systematic -1 shift. The largest native oracle gap is candidate selection (916 points).

- **s1123**. Qualified lumbar echo cover 640 → 678. Fixed lumbar identity 211 → 0. The emitted numbering has a systematic -2 shift. The largest native oracle gap is candidate availability (767 points).

- **s1405**. Qualified lumbar echo cover 762 → 775. Fixed lumbar identity 258 → 232. The largest native oracle gap is candidate availability (461 points).

- **s0720**. Qualified lumbar echo cover 453 → 461. Fixed lumbar identity 415 → 266. The largest native oracle gap is candidate selection (291 points).

- **s0058**. Qualified lumbar echo cover 495 → 502. Fixed lumbar identity 445 → 483. The largest native oracle gap is cluster representation (17 points).

- **s1379**. Qualified lumbar echo cover 935 → 937. Fixed lumbar identity 825 → 0. The emitted numbering has a systematic -1 shift. The largest native oracle gap is candidate selection (1952 points).

## Interpretation

The D28 scratch detector reached 98.47% echo F1 against 94.57% for the archived routing and 99.29% fixed echo coverage against 97.58%. V2 detector arms reached 87.93–91.14% echo F1 with 510 updates per D28 fit. The V3 curves expose when added optimization improves fitting-side performance. Differences also include unique full-frame exposure and the prespecified learning-rate schedule.

The prespecified scratch reconstruction gate passed. The fixed D28 full-identity scratch difference was -4.43 percentage points.

Clinical validation remains NOT_ESTABLISHED. Phase 1 remains open and Phase 2 is outside scope.

### Preservation decision

The joint gate checks fixed reconstruction coverage, echo preservation, outlier tolerance, lumbar coverage, matched F1, fixed full-identity improvement and at least 99% shared-label preservation without a new lumbar catastrophe.

- **E1**. Joint gate did not pass.

- **E3**. Joint gate did not pass.

- **E4**. Joint gate did not pass.

Retain the archived Model A routing with V16.4 P2. The official R2/G0 configuration and V14.1 A1 fallback remain in place.

Additive geometry retains every original measured observation and voxel representative. Downstream semantic and numbering inference may still change because the whole cloud is processed together.

## Frozen graph admission on new geometry

The original V16.4 inventory assertion stopped an initial actor shard. During the resumed run, one hypothesis was recorded and excluded by the exact existing graph admission predicates before assembly. Ranking, thresholds and the original A1 fallback were unchanged. Previously sealed actor outputs were reused.

## How additive geometry affects the frozen Model B

Original coordinates and index order were verified for 44 additive maps. The largest fixed lumbar decline was s0058 (-445 bins). That run added 293 points and changed semantic predictions at 229 original points. The global pipeline also changed 3,313 original point levels. The additive audit records embedding distance, cluster and graph counts, anchor displacement and candidate counts for each case.

## Optimization controls on matched D28 anatomy folds

All entries use the same 0.53 column threshold. V2 selected checkpoints are drawn from the six-epoch campaign. V3 at 6 and 18 epochs uses the same full-frame training recipe, so the change between those rows isolates training duration within V3.

| Detector | Epoch | Anatomy-macro F1 | Pooled F1 |
|---|---:|---:|---:|
| MA1 | 6 | 87.43% | 88.77% |
| MA3 | 6 | 90.47% | 90.94% |
| A1 | 6 | 95.63% | 95.99% |
| A1 | 18 | 98.05% | 98.13% |
| A2 | 6 | 97.39% | 97.55% |
| A2 | 18 | 98.46% | 98.54% |

## Runtime and release

| Stage | Slurm job | Verified disposition |
|---|---:|---|
| D28 folds 0 and 1 | 55273791 | Completed in 31m10s |
| D28 folds 3 and 2 | 55273792 | Completed in 37m32s |
| OOF calibration lock, all-D28 training and historical inference | 55274314 | Completed in 21m40s |
| Original Model B/P2 actor job | 55274315 | Initial shard stopped on one H3 hypothesis |
| Model B/P2 actor resume | 55290500 | Completed in 4m07s |
| Fixed-domain evaluation | 55274316 | All 44 cases sealed |
| Regression | 55290613 | 42 passed |
| Tables and viewer export | 55286710 | Calibrated Pipeline Replay with per-cloud vertex ordering |

The full-D28 A2 checkpoint SHA-256 is `0bc0c3bd8f95e2e6ca1bec69a06e8bf690e09ca17537c5d81313fb4f6761cdee`. It processed 430,956 frame exposures. The A3 checkpoint SHA-256 is `f4b98bdebef5810155a278137b8a1c34d0a9052e4be3fcba89dfb71e4ae8d98f`. It processed 502,782 exposures. Both used one NVIDIA L4 in the final training job. The original six archived cross-fitted anatomy cases retain their F1–F6 assignments. The remaining 38 retain F7 in E0.

The V3 review opens at `review/viewer/index.html`. Each selectable cloud retains its own point index and prediction files. The B-mode scan frames and corrected contact-referenced depth ruler use the existing Pipeline Replay assets. Fine-tuning is available for 30 anatomies, including all 16 historical anatomies. A4 and scratch each have 44 predictions. The thresholds were locked before access to historical V3 evaluation outcomes.

## Research recommendation

Retain A2 as a reconstruction experiment and keep archived Model A + V16.4 P2 as the numbering champion. The largest remaining bottleneck is the sensitivity of the frozen numbering pipeline to changed geometry. Better visible surface support does not resolve all candidate generation gaps. The large separation between the candidate oracle and the emitted map on s1391 and s1379 also isolates incorrect absolute numbering or candidate choice. A subsequent controlled investigation should test those two failure stages with the sealed V3 clouds and the same fixed lumbar and shared-support domains. Additional Model A optimization alone is unlikely to address this observed bottleneck.
