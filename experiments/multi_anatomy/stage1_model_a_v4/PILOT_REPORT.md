# V4 pre-training integrity and historical discrepancy

## Why the V3 matched CONTROL needs a separate comparator

Prior frozen evaluation held the operating threshold at 0.45. Historical A2 achieved 26.70% robotic perpendicular F1 and 26.45% handheld F1. V3 CONTROL achieved 12.29% and 20.98%, respectively, despite near-equal clean simulated F1 (98.88% and 98.83%). The V3 CONTROL fit introduced a 50% replay fraction and visibility-derived supervision. It therefore provides a matched intervention control within that campaign rather than a substitute for the historical detector.

The new read-only audit paired 672 normalized archive/replay images across all 28 fitting anatomies. Mean absolute normalized pixel change was 0.04043. Average contrast, shadow proxy and depth profiles remained close. NONE geometry was identical across the full 23,942 paired poses. There were 94,404 newly visible positive ray labels and 93,816 archive-positive labels that became unqualified. Among 2,104,792 shared positives the median depth change was 0 mm and P95 was 1 mm. This rules out identical supervision as an explanation of the two fits' provenance.

On archived perpendicular robotic predictions, mean per-scan median NONE confidence increased from 0.246 to 0.438, accepted column fraction decreased from 45.9% to 41.5%, and mean per-scan median accepted depth changed from 16.25 mm to 6.83 mm. Precision fell from 17.8% to 8.0% and recall fell from 54.7% to 27.8%. The mean per-scan reference-to-prediction median rose from 0.86 mm to 2.42 mm. These findings point to shallower returns and weaker agreement with marked bone. Image content and supervision changed together in the prior control so the audit does not isolate a causal factor. Real-image distribution measurements used 24 engineering-pilot frames only. The previously inspected cohort contributed existing prediction receipts rather than raw images for the audit.

## V4 renderer pilot

Slurm 55998451 completed with 128 same-pose samples across four of the original fitting anatomies. TGC, PSF and the combined profile passed. The median measured layer-to-first-interface localization proxy remained 0.5 mm after all three interventions. The mean absolute normalized differences versus baseline were 0.00758 for TGC, 0.02524 for PSF, and 0.02527 for the combined change. Baseline reflection kernel L2-squared energy was 27.775. Across the stratified PSF draws it ranged from 8.358 to 29.631, with an unchanged 11 × 11 support raster. Full per-pose echo width, contrast, shadow and profile reports are sealed in the local artifact ledger.

The released neural renderer produced finite aligned-grid images with empirically different appearance. Its visible-bone positive label retention ranged from 24.0% to 51.3% across the four fitting anatomies. This failed the predeclared 65% per-anatomy gate. The 56-anatomy mixed-renderer arm and quantitative alternative-renderer comparison are excluded. The neural checkpoint and source histograms were only used in the engineering pilot. The published SonoGym provenance identifies real ultrasound from seven ex vivo spine specimens in generator training. [SonoGym paper](https://openreview.net/pdf?id=SRStCEJ0Qu#page=5)

The first inventory attempt halted when it encountered a CT incompatible with the native-grid converter. The retry records these candidates as geometry exclusions and continues drawing from the prespecified metadata strata. It preserves the CT-grid checks.

The pilot and A2 discrepancy audit are complete. Full acquisition, corpus checks, matched and full training, and outcome evaluation are separate dependent stages. Their current job state is recorded in the accompanying manifest.

## Pilot image statistics

Image summaries average the per-pose statistics on the common normalized fitting raster support.

| Condition | Echo thickness proxy mm | Bone contrast | Shadow contrast | Lag-1 lateral speckle difference |
| --- | ---: | ---: | ---: | ---: |
| BASE | 3.4375 | 0.2802 | 0.1320 | 0.0185 |
| TGC | 3.4958 | 0.2818 | 0.1330 | 0.0187 |
| PSF | 3.2563 | 0.3037 | 0.1210 | 0.0197 |
| ENHANCED | 3.2854 | 0.3072 | 0.1221 | 0.0199 |
| LEARNED | 0.9750 | 0.0180 | 0.1458 | 0.0260 |

## End-to-end bank and new raster checks

The fitting-bank smoke test verified 904 existing poses across 15 lanes, with all eight acoustic profile slots used. Each condition produced 1,808 distinct replay images. BASE replay labels counted 142,010 POSITIVE, 106,804 NONE and 22,386 IGNORE. ENHANCED replay labels counted 145,026 POSITIVE, 106,804 NONE and 19,370 IGNORE.

The source inventory screened 77 release scans and locked 44 eligible candidates after selective transfer of 1.87 GB. The first sealed new raster contained 915 valid poses across 15 lanes. Twelve uniformly spaced original frames passed the independent public/private pose and supervision reconstruction check with 1,064 POSITIVE, 578 NONE and 158 IGNORE columns. Another early candidate failed the frozen physical homing gate and is excluded unless a valid acquisition is later available.
