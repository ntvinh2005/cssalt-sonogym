# Detector retention and anatomical integration

## Same-case retrospective surface and P2 measurements

The 12 historical retrospective anatomies have 7,548 fixed lumbar bins. This cohort is separate from the 44-case V34 endpoint. The comparison verifies image and tracked ray hashes and uses the same 96 surface frames from each anatomy and all 9,859 tracked frames for each P2 policy. Each adapted surface row uses the nine complete participant-role tuples; each adapted P2 row uses canonical roles 0, 4 and 8. One initial seed was prespecified for the integrated experiment. The frozen V4 A control is scored once. Pairing repeats it against each adapted real fit, with uncertainty computed over anatomy, not over folds or frames. [Same-seed real metrics](../coordinator/evidence/retrospective_seed_real.json).

| Detector | Surface F1 fixed .45 / real-calibrated | Joint P2 at .45 | Joint P2 at calibration | Calibration shared retention / all V4 correct retention |
|---|---:|---:|---:|---:|
| V4 A | 98.62 / 98.62% | 4,956/7,548 (65.66%) | 4,956/7,548 (65.66%) | 100 / 100% |
| V41 scratch .0003 | 32.25 / 13.29% | 7,505/22,644 (33.14%) | 593/22,644 (2.62%) | 8.89 / 2.66% |
| V41 scratch .001 | 37.09 / 18.61% | 7,884/22,644 (34.82%) | 1,021/22,644 (4.51%) | 11.90 / 4.90% |
| V41 replay | 98.14 / 97.53% | 14,502/22,644 (64.04%) | 13,579/22,644 (59.97%) | 82.24 / 80.58% |
| V42 dual role | 37.95 / 16.46% | 6,894/22,644 (30.45%) | 1,352/22,644 (5.97%) | 14.58 / 5.39% |
| V42 replay | 98.14 / 97.57% | 14,327/22,644 (63.27%) | 14,065/22,644 (62.11%) | 85.79 / 84.37% |
| V42 replay plus KL | 98.38 / 97.96% | 14,456/22,644 (63.84%) | 15,373/22,644 (67.89%) | 88.94 / 87.78% |

V42 replay plus KL at its real-calibrated threshold is the highest adapted retrospective P2 point estimate. Relative to frozen V4 A, 2,322 bins were gained and 1,817 harmed, for +505 net over the three adapted model runs. Its paired anatomy-macro difference is +1.25 pp [−10.05, +11.99], so the comparative gain is uncertain and correctness retention falls below 99%. It leaves 461 fixed lumbar bins unmatched and 1,659 matched bins unnumbered across those runs. Its full joint count is 60,792/70,455 versus 60,906/70,455 for the repeated frozen control, a 114-bin decrease. With the same integrated seed the real F1 is 67.34% robot and 64.12% handheld. The 44-case clean anatomy test is reported separately.

At .45 the added teacher gains 129 bins versus replay alone, +0.44 pp anatomy-macro [−1.44,+2.40]. The real-calibrated policies differ by +1,308 bins and +5.96 pp [+0.90,+12.06]. This contrast includes each model's independently selected calibration threshold. Holding the teacher checkpoint fixed, moving from .45 to calibration removes 239,566 admitted raw points and adds 917 correct fixed lumbar bins, +3.92 pp [+0.23,+8.42]. The effects are specific to this retrospective P2 scope. At the calibrated dual operating point 13,488 lumbar bin-runs lack a correspondence, explaining much of the downstream collapse. High confidence does not guarantee good coverage.

V4 A reproducibly reaches 4,956/7,548. Current V41 replay differs from its older archived 14,503/22,644 by one net bin. The two affected case-runs use identical weight hashes. Exactly one admitted raw point differs in one case and one depth differs at an admitted ray in the other. The parity retry exactly reproduced both sets of admitted coordinates and both affected P2 scores when it restored their original batch partitions. V41 divides each sweep into near-equal batches; V42 uses fixed batches of 32 with a remainder. The measured V42 comparison retains its common batch execution across all arms and reports archived replay independently. [Surface summary](../coordinator/evidence/retrospective_surface.json), [P2 scores](../coordinator/evidence/retrospective_p2.json), [threshold and KL contrasts](../coordinator/evidence/retrospective_p2_operating.json).

## Execution

Jobs 56233044 and 56233269 generated the archive and V42 actor predictions. Job 56233270 recomputed both policy scores from sealed arrays. Simulated rasters use the known perpendicular-robot route for dual. Matching is 2 mm on the fixed domain and fusion is 1.5 mm. The check of the one-bin archive discrepancy is an isolated diagnosis. It cannot alter the prospective policy, inclusions or targets. [Runner](retrospective.sbatch), [archive comparison diagnostics](parity.py), [recomputed parity receipt](../coordinator/evidence/retrospective_archive_parity.json).

The clean 2×2 uses regeneration and independent scoring, including the same learned policy across detectors. [Clean factorial runner](../anatomy/factorial.sbatch).
