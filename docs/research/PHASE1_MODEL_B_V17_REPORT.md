# Phase 1 Model B V17 — Full-D28 training and reconstruction adaptation

## Decision

**RETAIN ARCHIVED CHAMPION**

Model A V3 A2 stayed frozen. All 44 anatomies have development exposure. Clinical validation remains NOT_ESTABLISHED. Phase 1 remains open. Phase 2 stayed outside scope.

## Baseline and lineage

E0 and E1 reuse the sealed V3 actors. The evaluator reproduced their native and fixed-domain scores from the original vertex arrays case by case. Each outer fold used 17 Model B fitting cases, four inner cases and seven outer-held cases. Its A2 checkpoint learned from the same 17 fitting cases and used the same four inner cases for checkpoint and confidence selection. Fitting scenes therefore have in-sample upstream A2 geometry. The seven held cases are excluded from all these upstream dependencies. The final model trained on all 28 D28 anatomies using their A2 out-of-fold reconstructions. Historical actors used the frozen full-D28 A2 checkpoint. D0 retains archived F1–F7 geometry and its dependency overlaps. D0 and mixed cross-validation are development-exposed pipeline controls. Neither historical cohort contributed new fitting data.

Full-D28 Model A A2 checkpoint SHA-256 **0bc0c3bd8f95e2e6ca1bec69a06e8bf690e09ca17537c5d81313fb4f6761cdee**.

## Model B architecture and schedule

The 74,648-parameter J-Long implementation retained 4, 8 and 16 mm physical neighborhoods, a 96-channel local representation, global average and maximum contexts, the 288→96→56 context MLP, four classes and eight embedding dimensions. AdamW used 0.0003 in the encoder and 0.0005 in the instance head. The established loss uses class-balanced semantic cross-entropy and four times the qualified instance objective with pull, push, center regularization and hard pairs. E2, E3 and E4 use the same scratch initialization policy and update budget. Mixed training alternates full measured scenes, with one variant per fitting anatomy per pass.

| Stage | E2 selected pass / updates | E3 selected pass / updates | E4 selected pass / updates |
|---|---:|---:|---:|
| fold-0 | 108 / 1,836 | 108 / 1,836 | 72 / 1,836 |
| fold-1 | 108 / 1,836 | 96 / 1,836 | 108 / 1,836 |
| fold-2 | 84 / 1,836 | 84 / 1,836 | 108 / 1,836 |
| fold-3 | 72 / 1,836 | 108 / 1,836 | 84 / 1,836 |
| final | 102 / 2,856 | 102 / 2,856 | 102 / 2,856 |

The historical recipe selected **E3** from the mean fitting-side representation score and used 2,856 updates over 102 full-D28 passes in 2.0 GPU minutes. Checkpoint SHA-256 **af0cb711ad94a5e2d787107e24fab23e6006d175c2f157b28432c1cdfc925370**. Fitting curves, dataset counts, scene exposures and resource receipts are included. Archived-to-new comparisons change data and optimization together. The within-arm learning curves hold data constant across update counts.

## Representation metrics

E2 trained on archived clouds. E3 trained on A2. E4 mixed both under the matched schedule. X2, X3 and X4 are inference-only cross-domain controls. All arms use the frozen G0 decoder.

| Cohort | Arm | TP F1 | SAP F1 | SP F1 | Sacrum F1 | Strict | High coverage | Fragmented / merged |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| D28 | E0 | 97.92% | 87.63% | 92.65% | 99.14% | 892/924 | 863/924 | 44/24 |
| D28 | E1 | 97.02% | 86.14% | 91.21% | 98.86% | 882/934 | 850/934 | 67/30 |
| D28 | E2 | 94.68% | 80.90% | 87.00% | 97.98% | 840/924 | 758/924 | 91/38 |
| D28 | E3 | 95.36% | 82.59% | 87.21% | 98.17% | 864/934 | 808/934 | 71/34 |
| D28 | E4 | 95.28% | 82.36% | 86.85% | 97.93% | 868/934 | 813/934 | 72/30 |
| D28 | E5 | 95.75% | 82.82% | 87.31% | 98.23% | 870/934 | 831/934 | 71/37 |
| D28 | E-selected-frozen | 95.75% | 82.82% | 87.31% | 98.23% | 870/934 | 831/934 | 71/37 |
| D28 | X2 | 95.17% | 81.98% | 86.93% | 97.82% | 854/934 | 791/934 | 71/31 |
| D28 | X3 | 94.19% | 79.28% | 85.73% | 97.98% | 837/924 | 769/924 | 84/41 |
| D28 | X4 | 94.88% | 80.68% | 86.21% | 98.15% | 848/924 | 783/924 | 83/34 |
| calibration | E0 | 97.44% | 91.17% | 97.47% | 98.90% | 144/148 | 137/148 | 8/4 |
| calibration | E1 | 97.36% | 92.43% | 97.99% | 98.93% | 146/148 | 139/148 | 16/12 |
| calibration | E2 | 98.14% | 95.35% | 97.27% | 98.89% | 146/148 | 138/148 | 9/6 |
| calibration | E3 | 98.21% | 95.04% | 96.11% | 98.68% | 145/148 | 138/148 | 6/2 |
| calibration | E4 | 97.99% | 93.63% | 98.24% | 99.11% | 144/148 | 134/148 | 10/7 |
| calibration | E5 | 98.21% | 95.04% | 96.11% | 98.68% | 145/148 | 138/148 | 6/2 |
| calibration | E5-control | 97.36% | 92.43% | 97.99% | 98.93% | 146/148 | 139/148 | 16/12 |
| calibration | E-selected-frozen | 98.21% | 95.04% | 96.11% | 98.68% | 145/148 | 138/148 | 6/2 |
| calibration | X2 | 98.10% | 95.25% | 96.59% | 98.72% | 144/148 | 140/148 | 11/7 |
| calibration | X3 | 98.67% | 95.24% | 95.31% | 98.62% | 144/148 | 141/148 | 4/2 |
| calibration | X4 | 98.24% | 93.41% | 97.17% | 99.10% | 140/148 | 133/148 | 11/6 |
| retrospective | E0 | 92.65% | 77.47% | 86.60% | 98.22% | 379/423 | 361/423 | 38/28 |
| retrospective | E1 | 93.76% | 80.12% | 88.44% | 98.36% | 388/429 | 375/429 | 40/34 |
| retrospective | E2 | 92.63% | 82.07% | 91.59% | 98.54% | 383/423 | 370/423 | 38/22 |
| retrospective | E3 | 94.94% | 82.18% | 91.45% | 98.78% | 394/429 | 374/429 | 37/25 |
| retrospective | E4 | 94.88% | 86.91% | 89.09% | 98.65% | 400/429 | 387/429 | 34/18 |
| retrospective | E5 | 94.94% | 82.18% | 91.45% | 98.78% | 394/429 | 374/429 | 37/25 |
| retrospective | E5-control | 93.76% | 80.12% | 88.44% | 98.36% | 388/429 | 375/429 | 40/34 |
| retrospective | E-selected-frozen | 94.94% | 82.18% | 91.45% | 98.78% | 394/429 | 374/429 | 37/25 |
| retrospective | X2 | 94.44% | 85.90% | 91.40% | 98.74% | 401/429 | 383/429 | 28/23 |
| retrospective | X3 | 90.92% | 76.19% | 88.27% | 98.40% | 367/423 | 339/423 | 49/27 |
| retrospective | X4 | 92.18% | 82.66% | 86.51% | 98.34% | 385/423 | 355/423 | 38/27 |

## Numbering and preservation

The frozen arms regenerate measured Sacrum, A1, E2 edges, signed predictions, H2/H3, S2 and P2. Fixed-domain bins retain missing reconstructions and unresolved labels in the denominator. Shared physical support intersects reconstructed bins within 2 mm. Native results use the eligible vertices of each cloud. The paired bootstrap resamples anatomies on common physical domains.

| Cohort | Arm | Full fixed identity | Lumbar fixed identity | Native numbering | Shared gain / damage vs E0 | Preservation | New catastrophic lumbar cases |
|---|---|---:|---:|---:|---:|---:|---|
| D28 | E0 | 45,058/51,113 | 12,607/17,592 | 30,506/33,796 | 0 / 0 | 100.00% | None |
| D28 | E1 | 42,794/51,113 | 10,226/17,592 | 27,442/35,401 | 744 / 3,316 | 92.63% | s0519;s1123;s1379 |
| D28 | E2 | 43,434/51,113 | 11,107/17,592 | 27,840/33,796 | 1,466 / 3,090 | 93.14% | s1123 |
| D28 | E3 | 42,997/51,113 | 10,526/17,592 | 27,572/35,401 | 1,145 / 3,523 | 92.17% | s0058;s1123;s1379 |
| D28 | E4 | 43,386/51,113 | 10,997/17,592 | 27,747/35,401 | 1,284 / 3,282 | 92.71% | s0720;s1123;s1379 |
| D28 | E5 | 42,191/51,113 | 9,750/17,592 | 24,672/35,401 | 1,282 / 4,447 | 90.12% | s0058;s0519;s1123;s1379;s1403 |
| D28 | E-selected-frozen | 43,920/51,113 | 11,479/17,592 | 28,652/35,401 | 1,350 / 2,815 | 93.74% | s1123;s1379 |
| D28 | X2 | 42,896/51,113 | 10,426/17,592 | 27,714/35,401 | 1,134 / 3,611 | 91.97% | s0720;s1123;s1379 |
| D28 | X3 | 41,425/51,113 | 9,256/17,592 | 25,127/33,796 | 1,032 / 4,665 | 89.65% | s0058;s0720;s1123;s1373;s1379 |
| D28 | X4 | 42,494/51,113 | 10,323/17,592 | 26,926/33,796 | 1,092 / 3,656 | 91.89% | s0058;s0720;s1123 |
| calibration | E0 | 7,221/8,190 | 2,198/2,998 | 5,934/6,268 | 0 / 0 | 100.00% | None |
| calibration | E1 | 7,424/8,190 | 2,352/2,998 | 6,296/6,519 | 260 / 109 | 98.49% | None |
| calibration | E2 | 7,261/8,190 | 2,191/2,998 | 6,024/6,268 | 247 / 207 | 97.13% | None |
| calibration | E3 | 7,393/8,190 | 2,262/2,998 | 6,079/6,519 | 403 / 286 | 96.03% | None |
| calibration | E4 | 6,934/8,190 | 1,842/2,998 | 5,674/6,519 | 239 / 569 | 92.11% | s0928 |
| calibration | E5 | 7,392/8,190 | 2,261/2,998 | 6,079/6,519 | 403 / 287 | 96.02% | None |
| calibration | E5-control | 6,863/8,190 | 1,791/2,998 | 5,058/6,519 | 186 / 585 | 91.89% | s0915 |
| calibration | E-selected-frozen | 7,393/8,190 | 2,262/2,998 | 6,079/6,519 | 403 / 286 | 96.03% | None |
| calibration | X2 | 6,953/8,190 | 1,855/2,998 | 6,203/6,519 | 252 / 569 | 92.11% | None |
| calibration | X3 | 7,317/8,190 | 2,233/2,998 | 5,927/6,268 | 342 / 246 | 96.59% | None |
| calibration | X4 | 7,291/8,190 | 2,227/2,998 | 6,046/6,268 | 374 / 304 | 95.79% | None |
| retrospective | E0 | 20,103/23,485 | 4,874/7,548 | 11,625/14,083 | 0 / 0 | 100.00% | None |
| retrospective | E1 | 20,303/23,485 | 4,943/7,548 | 12,240/14,797 | 708 / 690 | 96.56% | None |
| retrospective | E2 | 20,510/23,485 | 5,109/7,548 | 11,910/14,083 | 929 / 522 | 97.40% | None |
| retrospective | E3 | 20,733/23,485 | 5,129/7,548 | 12,208/14,797 | 990 / 547 | 97.27% | None |
| retrospective | E4 | 20,643/23,485 | 5,203/7,548 | 12,291/14,797 | 875 / 520 | 97.41% | None |
| retrospective | E5 | 20,708/23,485 | 5,104/7,548 | 12,148/14,797 | 968 / 550 | 97.26% | None |
| retrospective | E5-control | 20,073/23,485 | 4,713/7,548 | 11,895/14,797 | 661 / 862 | 95.71% | s0727 |
| retrospective | E-selected-frozen | 20,733/23,485 | 5,129/7,548 | 12,208/14,797 | 990 / 547 | 97.27% | None |
| retrospective | X2 | 20,784/23,485 | 5,249/7,548 | 12,474/14,797 | 916 / 420 | 97.91% | None |
| retrospective | X3 | 20,360/23,485 | 4,928/7,548 | 11,681/14,083 | 985 / 728 | 96.38% | None |
| retrospective | X4 | 20,305/23,485 | 5,078/7,548 | 11,601/14,083 | 774 / 572 | 97.15% | None |

## Adaptation and attribution

E5 preserves G0, graph topology rules, H2/H3 algorithms, and the P2 acceptance rule. It uses established fitting code for family priors, Sacrum bias, signed classification and S2. Outer adaptation uses four omitted Model B actors. The full historical E5 fit uses 28 out-of-fold predictions. E5-control changes only downstream parameters of the archived Model B on A2 for the 16 historical cases. It fits on the 12 D28 cases omitted from J-Long training. The source receipts include all inherited R2/M1 dependencies and the historical selection case outside the 44-case roster. Each D28 held fold overlaps archived J-Long lineage, so the split-isolated control is historical only. Differences between fitted cases and upstream procedures limit factorial attribution. E-selected-frozen uses the exact Model B weights used by E5 with frozen numbering. The official R2/G0 controls are in official_controls.csv on their respective native domains.

| Stage | Upstream B | Fit count | Geometry | Anchor | Relations | Ranker |
|---|---|---:|---|---|---|---|
| fold-0 | E3 | 4 | Kept frozen offsets and spacing because the established estimator requires five independent anatomy observations | Refitted existing robust Sacrum bias correction on fitting anatomy residuals | Refitted existing signed classifier with frozen penalty, temperature and forest threshold | Refitted existing S2 on candidates generated with leave-one-anatomy-out adapted parameters |
| fold-1 | E4 | 4 | Kept frozen offsets and spacing because the established estimator requires five independent anatomy observations | Refitted existing robust Sacrum bias correction on fitting anatomy residuals | Refitted existing signed classifier with frozen penalty, temperature and forest threshold | Refitted existing S2 on candidates generated with leave-one-anatomy-out adapted parameters |
| fold-2 | E4 | 4 | Kept frozen offsets and spacing because the established estimator requires five independent anatomy observations | Refitted existing robust Sacrum bias correction on fitting anatomy residuals | Refitted existing signed classifier with frozen penalty, temperature and forest threshold | Refitted existing S2 on candidates generated with leave-one-anatomy-out adapted parameters |
| fold-3 | E3 | 4 | Kept frozen offsets and spacing because the established estimator requires five independent anatomy observations | Refitted existing robust Sacrum bias correction on fitting anatomy residuals | Refitted existing signed classifier with frozen penalty, temperature and forest threshold | Refitted existing S2 on candidates generated with leave-one-anatomy-out adapted parameters |
| final | E3 | 28 | Refitted existing offsets, spacing, pair distributions and start profiles | Refitted existing robust Sacrum bias correction on fitting anatomy residuals | Refitted existing signed classifier with frozen penalty, temperature and forest threshold | Refitted existing S2 on candidates generated with leave-one-anatomy-out adapted parameters |
| final | E1 | 12 | Refitted existing offsets, spacing, pair distributions and start profiles | Refitted existing robust Sacrum bias correction on fitting anatomy residuals | Refitted existing signed classifier with frozen penalty, temperature and forest threshold | Refitted existing S2 on candidates generated with leave-one-anatomy-out adapted parameters |

### Matched effect estimates

| Cohort | Comparison | Fixed full delta | Fixed lumbar delta |
|---|---|---:|---:|
| D28 | E-selected-frozen vs E1 | +1,126 | +1,253 |
| D28 | E5 vs E-selected-frozen | -1,729 | -1,729 |
| D28 | E5 vs E0 | -2,867 | -2,857 |
| calibration | E-selected-frozen vs E1 | -31 | -90 |
| calibration | E5 vs E-selected-frozen | -1 | -1 |
| calibration | E5-control vs E1 | -561 | -561 |
| calibration | E5 vs E0 | +171 | +63 |
| retrospective | E-selected-frozen vs E1 | +430 | +186 |
| retrospective | E5 vs E-selected-frozen | -25 | -25 |
| retrospective | E5-control vs E1 | -230 | -230 |
| retrospective | E5 vs E0 | +605 | +230 |

| E5 vs E0 | Fixed outcome | Difference and anatomy-bootstrap 95% CI (percentage points) |
|---|---|---:|
| D28 | full_identity | -5.61 [-10.47, -1.69] |
| D28 | lumbar_correct | -16.24 [-28.60, -4.75] |
| calibration | full_identity | +2.09 [-0.07, +4.80] |
| calibration | lumbar_correct | +2.10 [-6.44, +10.55] |
| retrospective | full_identity | +2.58 [+1.08, +4.32] |
| retrospective | lumbar_correct | +3.05 [-1.06, +7.82] |

## Oracle decomposition

Oracle comparisons use each arm's native measured vertices. These successive gaps do not establish independent causal effects. The evaluator also records ideal translations of the predicted relative groups and compares them to their measured translations.

| Cohort | Arm | Representation gap | Generation gap | Selection gap | Signed offsets correct / qualified |
|---|---|---:|---:|---:|---:|
| D28 | E0 | 514 | 992 | 1,784 | 953/970 |
| D28 | E1 | 708 | 1,635 | 5,616 | 970/998 |
| D28 | E2 | 2,063 | 1,889 | 2,004 | 856/868 |
| D28 | E3 | 1,726 | 2,108 | 3,995 | 870/885 |
| D28 | E4 | 1,766 | 1,706 | 4,182 | 888/903 |
| D28 | E5 | 1,446 | 2,676 | 6,607 | 886/904 |
| calibration | E0 | 171 | 160 | 3 | 164/172 |
| calibration | E1 | 187 | 27 | 9 | 159/160 |
| calibration | E2 | 234 | 0 | 10 | 173/174 |
| calibration | E3 | 332 | 23 | 85 | 158/161 |
| calibration | E4 | 182 | 181 | 482 | 159/161 |
| calibration | E5 | 332 | 10 | 98 | 157/160 |
| calibration | E5-control | 187 | 29 | 1,245 | 163/164 |
| retrospective | E0 | 655 | 1,160 | 643 | 390/415 |
| retrospective | E1 | 628 | 1,322 | 607 | 410/435 |
| retrospective | E2 | 812 | 965 | 396 | 385/397 |
| retrospective | E3 | 899 | 1,058 | 632 | 414/426 |
| retrospective | E4 | 535 | 1,155 | 816 | 417/434 |
| retrospective | E5 | 899 | 1,054 | 696 | 413/425 |
| retrospective | E5-control | 628 | 1,289 | 985 | 408/435 |

## Difficult cases

| Anatomy | E1 actual / candidate / cluster | E3 | E4 | E5 | E5 fixed lumbar |
|---|---:|---:|---:|---:|---:|
| s0519 | 0 / 1,305 / 1,305 | 1,279 / 1,279 / 1,279 | 1,107 / 1,288 / 1,288 | 3 / 1,288 / 1,288 | 1/672 |
| s1379 | 1 / 1,953 / 1,955 | 4 / 1,928 / 1,932 | 2 / 1,942 / 1,942 | 2 / 1,236 / 1,932 | 0/938 |
| s1391 | 0 / 916 / 917 | 3 / 861 / 861 | 2 / 887 / 888 | 2 / 887 / 888 | 0/414 |
| s1123 | 0 / 447 / 1,214 | 0 / 86 / 1,170 | 0 / 196 / 1,134 | 50 / 86 / 1,170 | 27/687 |
| s1372 | 103 / 507 / 1,116 | 83 / 614 / 1,028 | 12 / 515 / 1,119 | 71 / 614 / 1,028 | 35/623 |
| s1233 | 689 / 830 / 1,410 | 697 / 779 / 1,332 | 617 / 905 / 1,424 | 649 / 779 / 1,332 | 267/745 |
| s0727 | 803 / 803 / 815 | 717 / 717 / 753 | 845 / 845 / 847 | 717 / 717 / 753 | 372/549 |
| s1395 | 792 / 792 / 805 | 795 / 799 / 832 | 834 / 839 / 845 | 795 / 803 / 832 | 241/502 |
| s1405 | 823 / 924 / 1,385 | 711 / 782 / 1,243 | 898 / 898 / 1,321 | 887 / 887 / 1,321 | 298/782 |
| s0720 | 542 / 833 / 835 | 804 / 806 / 807 | 39 / 737 / 775 | 757 / 805 / 807 | 395/462 |
| s0058 | 911 / 911 / 911 | 4 / 794 / 865 | 878 / 878 / 882 | 7 / 808 / 882 | 0/512 |
| s0344 | 1,395 / 1,395 / 1,491 | 1,493 / 1,493 / 1,504 | 1,489 / 1,504 / 1,504 | 1,493 / 1,493 / 1,504 | 707/748 |
| s0763 | 1,299 / 1,302 / 1,303 | 1,278 / 1,278 / 1,282 | 1,295 / 1,298 / 1,300 | 1,295 / 1,300 / 1,300 | 422/656 |

- **s0519**. E5 reconstructed 668/672 fixed lumbar bins. The native cluster-to-candidate gap was 0. The selected map trailed the best admitted candidate by 1285 points. That candidate's S2 rank was 22. Selected decision was exact A1. H2 ideal and measured translations recovered 1288 and 1288 points, respectively.
- **s1379**. E5 reconstructed 937/938 fixed lumbar bins. The native cluster-to-candidate gap was 696. The selected map trailed the best admitted candidate by 1234 points. That candidate's S2 rank was 29. Selected decision was exact A1. H2 ideal and measured translations recovered 208 and 208 points, respectively.
- **s1391**. E5 reconstructed 412/414 fixed lumbar bins. The native cluster-to-candidate gap was 1. The selected map trailed the best admitted candidate by 885 points. That candidate's S2 rank was 12. Selected decision was exact A1. H2 ideal and measured translations recovered 819 and 819 points, respectively.
- **s1123**. E5 reconstructed 678/687 fixed lumbar bins. The native cluster-to-candidate gap was 1084. The selected map trailed the best admitted candidate by 36 points. That candidate's S2 rank was 45. Selected decision was fill-only support. H2 ideal and measured translations recovered 50 and 50 points, respectively.
- **s1372**. E5 reconstructed 622/623 fixed lumbar bins. The native cluster-to-candidate gap was 414. The selected map trailed the best admitted candidate by 543 points. That candidate's S2 rank was 3. Selected decision was exact A1. H2 ideal and measured translations recovered 480 and 0 points, respectively.
- **s1233**. E5 reconstructed 738/745 fixed lumbar bins. The native cluster-to-candidate gap was 553. The selected map trailed the best admitted candidate by 130 points. That candidate's S2 rank was 5. Selected decision was fill-only support. H2 ideal and measured translations recovered 670 and 670 points, respectively.
- **s0727**. E5 reconstructed 536/549 fixed lumbar bins. The native cluster-to-candidate gap was 36. The selected map trailed the best admitted candidate by 0 points. That candidate's S2 rank was 1. Selected decision was exact A1. H2 ideal and measured translations recovered 632 and 0 points, respectively.
- **s1395**. E5 reconstructed 498/502 fixed lumbar bins. The native cluster-to-candidate gap was 29. The selected map trailed the best admitted candidate by 8 points. That candidate's S2 rank was 5. Selected decision was exact A1. H2 ideal and measured translations recovered 727 and 727 points, respectively.
- **s1405**. E5 reconstructed 775/782 fixed lumbar bins. The native cluster-to-candidate gap was 434. The selected map trailed the best admitted candidate by 0 points. That candidate's S2 rank was 1. Selected decision was exact A1. H2 ideal and measured translations recovered 809 and 0 points, respectively.
- **s0720**. E5 reconstructed 461/462 fixed lumbar bins. The native cluster-to-candidate gap was 2. The selected map trailed the best admitted candidate by 48 points. That candidate's S2 rank was 5. Selected decision was exact A1. H2 ideal and measured translations recovered 804 and 804 points, respectively.
- **s0058**. E5 reconstructed 502/512 fixed lumbar bins. The native cluster-to-candidate gap was 74. The selected map trailed the best admitted candidate by 801 points. That candidate's S2 rank was 14. Selected decision was exact A1. H2 ideal and measured translations recovered 81 and 81 points, respectively.
- **s0344**. E5 reconstructed 745/748 fixed lumbar bins. The native cluster-to-candidate gap was 11. The selected map trailed the best admitted candidate by 0 points. That candidate's S2 rank was 1. Selected decision was exact A1. H2 ideal and measured translations recovered 556 and 556 points, respectively.
- **s0763**. E5 reconstructed 653/656 fixed lumbar bins. The native cluster-to-candidate gap was 0. The selected map trailed the best admitted candidate by 5 points. That candidate's S2 rank was 22. Selected decision was exact A1. H2 ideal and measured translations recovered 1298 and 1298 points, respectively.

## Observation update

The s0058 audit added the archived A4 observations to the same original coordinates and reused each checkpoint across the two point sets. The receipts trace shared-point embedding changes, cluster correspondence, Sacrum motion, graph size and candidate decisions. They also count correctly rejoined and newly fragmented same-instance pairs, repaired and introduced cross-instance overlaps, and center errors against a fixed reference. These are comparative observations with the complete J-Long model.

| Weights | Added points | Changed original semantic labels | Changed original levels | Correct levels gained / damaged |
|---|---:|---:|---:|---:|
| E2 | 293 | 239 | 2247 | 397 / 69 |
| E4 | 293 | 260 | 285 | 0 / 0 |
| archived | 293 | 229 | 3313 | 0 / 789 |

## Advancement

E5 must improve both fixed domains on D28, preserve at least 99% of previously correct shared labels in each cohort, avoid historical cohort declines, and cause zero new lumbar catastrophes. A catastrophe crosses below 20% fixed lumbar correctness from at least 20%.

| Cohort | E5 full delta | E5 lumbar delta | Preservation | New catastrophes |
|---|---:|---:|---:|---|
| D28 | -2,867 | -2,857 | 90.12% | s0058;s0519;s1123;s1379;s1403 |
| calibration | +171 | +63 | 96.02% | None |
| retrospective | +605 | +230 | 97.26% | None |

## Hypothesis outcomes

| Hypothesis | Controlled observation |
|---|---|
| H1 expanded Model B supervision | E2 vs E0 on archived D28 geometry changed fixed lumbar correctness by -1,500 bins. The contrast includes scratch initialization and a larger optimization budget. |
| H2 adaptation to A2 geometry | E3 vs X2 on identical A2 geometry changed SAP macro F1 from 81.98% to 82.59% and strict matched instances from 854 to 864. |
| H3 mixed geometry | E4 vs E3 on identical A2 geometry changed SAP macro F1 by -0.23 points and fixed lumbar correctness by +471 bins. See X3 and X4 for archived-cloud transfer. |
| H4 optimization budget | E2 88.78% at 612 updates and 92.92% at the selected checkpoints. E3 90.07% at 612 updates and 93.42% at the selected checkpoints. E4 89.39% at 612 updates and 93.41% at the selected checkpoints. These are inner model-selection measurements. |
| H5 representation to numbering | New Model B with frozen numbering changed the D28 native candidate ceiling from 33,058 to 32,040 and selected correct points from 27,442 to 28,652 on the same A2 domain. |
| H6 downstream adaptation | E5 vs the same V17 checkpoints with frozen numbering changed D28 fixed lumbar correctness by -1,729 bins. The historical E5-control gives the archived Model B contrast. |

## Recommendation

The largest remaining D28 E5 diagnostic gap is selection gap at 6,607 points. The next bounded experiment should test independent measured evidence for competing absolute assignments. Replacing official R2/G0 requires its separate promotion protocol.

The review ZIP contains learning curves, all point-aligned actor and evaluator receipts, the calibrated offline viewer and the SHA-256 inventory. Open viewer/index.html after extraction.
