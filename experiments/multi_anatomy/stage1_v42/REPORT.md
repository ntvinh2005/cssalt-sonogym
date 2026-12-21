# V42 integrated generalization report

The primary protocol-routed detector misses both real-surface targets. The primary anatomy policy does not change the matched incumbent on the regenerated observations and misses the fixed lumbar target. Retain historical V34. The highest adapted retrospective P2 point estimate comes from replay plus KL with its preselected real calibration, and it damages too many historical correct bins to qualify.

## Prespecified decisions

| Endpoint | Paired control | Candidate | Paired difference and 95% interval | Target and decision |
|---|---:|---:|---:|---|
| Perpendicular robot surface F1 at 1 mm | Balanced single 69.87% | Role-specific dual 68.63% | −1.24 pp [−1.84, −0.43] | 75%. Miss by 6.37 pp. |
| Handheld surface F1 at 1 mm | Balanced single 65.42% | Role-specific dual 64.53% | −0.89 pp [−5.62, +2.60] | 73%. Miss by 8.47 pp. |
| Fixed lumbar correctness | Matched regenerated incumbent 12,343/28,138 | Strict guarded policy 12,343/28,138 | 0 bins. Paired macro CI [0, 0] pp. | 23,918 bins. Miss by 11,575. |

The paired tests use 7 robot people, 6 handheld people and 44 anatomies. The paired point estimates and 10,000 resamples treat all seed repeats within one person as one cluster. The robot and handheld exact sign-flip p-values are 0.046875 and 0.96875. Holm p-values over all three primary endpoints are 0.140625, 1 and 1. The experiment does not establish a statistically significant primary improvement. The robot precision loss is 2.85 pp with a 1.31 pp recall gain. Handheld precision gains 6.57 pp while recall falls 8.09 pp. Worst person F1 differences are −2.18 pp robot and −11.68 pp handheld. The robot leave-one-out range is [−1.59, −1.08] pp; handheld is [−2.05, +1.27] pp. [Primary inference](coordinator/evidence/primary_comparisons.json), [all paired real contrasts](real/evidence/paired.csv).

## Real training, controls and calibration

The frozen population contains 17 verified annotated bundles with 5,707 positive-reference frames. Nine LOSO outer models exclude all the held person's modalities and retain a distinct calibration person. Inputs use the original physical viewport and the 0.5 mm grid. Unknown unmarked rays do not supply negative fitting labels. All selection uses held-out calibration subjects, and the mean gives each available named protocol equal weight. Other robot scans are tabulated separately. The same 384 updates and 6,144 real images are used in each matched fit. Exact participant-level data and physician annotation files remain internal.

| Real policy | Robot F1 | Handheld F1 | Scope |
|---|---:|---:|---|
| Wide V41 scratch .0003 | 67.33% | 67.22% | Exact recovered archive control |
| Wide V41 scratch .001 | 70.25% | 66.22% | Exact recovered archive control |
| V41 replay | 68.40% | 64.96% | Exact recovered archive control |
| Frozen V4 A | 30.53% | 31.73% | Fresh frozen decoder re-score |
| Balanced single | 69.87% | 65.42% | Three prespecified seeds |
| Role-specific dual | 68.63% | 64.53% | Three prespecified seeds |
| Equal-rate dual | 68.41% | 65.83% | Same balanced observations, one prespecified seed |
| Replay | 67.93% | 64.22% | Three prespecified seeds |
| Replay plus KL | 67.27% | 63.95% | Three prespecified seeds |
| BCDU-Net, 6,144 exposures | 54.07% | 48.93% | Matched V42 folds and validation opportunities |
| BCDU-Net, 1,536 exposures | 60.50% | 52.65% | V41 archive with different sampling/calibration |

The stronger per-protocol archive values are 70.25% robot and 67.22% handheld. They come from two separate complete policies. The independent physical scorer recomputed all 126 V42 fits and 27 archived trained models, with exact archive count parity for both Wide seeds and replay. The frozen V4 A comparison is separately isolated from the earlier 30.49/31.66% archive. All 17 scans match in identity, protocol, eligible frames and reference-point counts; prediction/match counts differ. The numerical cause of that frozen-decoder discrepancy is unresolved.

KL changes F1 versus replay by −0.66 pp [−0.99, −0.32] robot and −0.27 pp [−0.50, +0.01] handheld. Each paired regime consumes 165,888 real examples and 165,888 aligned simulated examples. KL adds 165,888 frozen teacher forwards and about 66 seconds summed fitting time. The classic output is a 201-bin depth/no-return distribution. The BCDU-Net adapted physical readout returns a peak per qualified image column and projects at the original pixel spacing. Its longer-budget F1 differences from the V41 baseline are −6.43 pp [−14.84, +2.48] and −3.72 pp [−13.89, +4.16]. Additional exposures and other protocol changes are confounded in that archival contrast. UltraBones used released weights with an adapted CSSALT evaluation. Gao's V41 result used adapted landmarks and does not serve as joint-accuracy evidence. [Real training and receipts](real/README.md), [V41 source adaptation details](../stage1_v41/literature/README.md).

## Anatomy and historical preservation

V34 reproduces at 23,272/28,138 and centered PointNet at 20,113/28,138 on frozen observations. In the separately labeled legacy-input experiment, guarded selection made zero changes. Inner-val global candidates were present. The few positive utility estimates did not translate into positive calibrated gain, and none of 56 local segments had both admissible span and reliable flanking groups. This distinguishes guard rejection from a missing actor proposal. The original PointNet's 1,299 gains and 4,458 damage produce five retrospective case wins; no selected case keys enter training.

The regenerated stream fits a scratch detector on the expansion-only 28-anatomy bank. Exact CT and canonical L5 fingerprints show no collision with the 44 benchmark anatomies. The unavailable provider-level patient crosswalk limits this to exact study and fingerprint separation. Rebuilt measured clouds follow the same acquisition frames, threshold and 1.5 mm fusion. Nested J-Long and E2 exclude protected fitting and evaluation roles recursively. The V34-like clean incumbent uses regenerated measured anchors and E2; the full historical donor-bank policy has no verified anchor equivalence on these clouds and remains a separate historical control.

| Fixed 44-case arm | Lumbar | Full of 82,788 | Gain / damage vs matched baseline |
|---|---:|---:|---:|
| Historical V34 | 23,272 | 75,975 | Reference |
| Historical guarded candidate | 23,272 | 75,975 | 0 / 0 |
| Scratch-regenerated incumbent | 12,343 | 60,032 | Reference for regenerated comparison |
| Scratch-regenerated strict guard | 12,343 | 60,032 | 0 / 0 |
| Scratch-regenerated retention-only diagnostic | 12,782 | 60,471 | 512 / 73 |
| Scratch-regenerated attachment-only | 13,656 | 61,345 | 3,317 / 2,004 |
| Scratch-regenerated PointNet | 13,776 | 61,465 | 3,641 / 2,208 |
| Scratch-regenerated embedding joint always apply | 9,618 | 57,307 | 2,427 / 5,152 |

The strict result retains 100% of the matched regenerated incumbent. Against the historical 23,272 correct bins it retains 11,656 (50.09%), loses 11,616 versus the allowed 232, and gains 687. This is a −10,929-bin lumbar change and −15,943 full-domain correct bins. Of the clean error increase, lost correspondence adds 3,388, laterality errors after correct part add 3,616, and wrong level after correct part/side adds 3,121. Sixteen clean anatomies are under 20% versus two historical. The 1,944 measured unnumbered lumbar bins include bins already failing another component. No clean combination of the strict historical guards qualified. The retention-only diagnostic adds 439 bins net (99.41% matched retention), with +1.14 pp anatomy-macro [0.00,+3.41]. The gain comes from one anatomy and drops to zero when it is omitted. This diagnostic does not satisfy the historical guard.

Clean PointNet wins 15 cases with 3,641 gained and 2,208 harmed bins. Its absolute labels are evaluation-only. A binwise oracle union on the same observations reaches 15,984/28,138 and is reported only to quantify complementarity. The official R2/G0, original E0 and E0+S1 guards are preserved in the analysis. [Clean and historical evidence](coordinator/evidence/), [lineage evidence and ancestry restrictions](lineage/README.md).

## Actual P2 policy and its regressions

The highest-scoring adapted retrospective policy is replay plus KL with calibration thresholds from the same archived real roles and seed. It gives 67.34/64.12% robot/handheld for the exact matched integrated seed, 97.96% retrospective surface F1 and 15,373/22,644 (67.89%) retrospective P2. The same 12-anatomy V4 A actor reaches 4,956/7,548 (65.66%). The anatomy-paired macro change is +1.25 pp [−10.05,+11.99]. The adapted policy retains 88.94% of shared historical correctness, 87.78% of all prior correct bins and loses 114 full-correct bins over the three model replays. At fixed .45 the matched KL gain versus replay is only +0.44 pp [−1.44,+2.40]. Thus high-confidence filtering matters, and this integrated recipe is not qualified for replacement. [Same-input retrospective analysis](integration/README.md).


## Clean 2×2

Both streams use exactly 37,405 archived frames and verify identical image and pose hashes by case. The scratch detector is fit on the expansion simulator bank. The alternate detector is the fixed random-initialized V42 real dual checkpoint with the prespecified seed and held-role tuple. Both regenerate point geometry, semantic features and E2 ancestry under the same five folds. The alternate stream uses the same frozen learned anatomy weights and policy as the scratch stream in the new-anatomy column.

| Detector | Clean incumbent lumbar / full | Guarded anatomy lumbar / full |
|---|---:|---:|
| Scratch simulator | 12,343 / 60,032 | 12,343 / 60,032 |
| Real dual | 10,465 / 47,202 | 10,465 / 47,202 |

Relative to scratch, the dual stream gains 4,038 previously incorrect lumbar bins and damages 5,916, for a net −1,878. Paired anatomy-macro change is −5.35 pp [−15.72, +4.57]. The dual stream has 6,880 unmatched and 3,551 matched but unnumbered lumbar bins, versus 3,916 and 1,944 for scratch. Full correctness falls 12,830 bins. Against historical V34 the dual stream retains 9,499 of 23,272 correct lumbar bins (40.82%), gains 966 and damages 13,773. Against the full historical domain it gains 1,458 bins and damages 30,231. Fifteen dual anatomies are below 20%; the worst anatomy-level change against V34 is −97.14 pp. The frozen guarded anatomy policy changes neither map, so the measured detector–anatomy interaction is zero, paired interval [0, 0]. It provides no protection from the degraded alternate measurements. [2×2 evidence](coordinator/evidence/clean_factorial.json).

## Execution and remaining qualification

V42 trained 126 real-domain models, one expansion-only scratch detector, 150 nested J-Long fits, 110 E2 fits, 100 fragment-relation fits and five clean centered-PointNet models. Learned risk and local fallback regressions were fit where inner proposals supported them. Frozen P2 grading, retained controls and factorial transfer use existing V42 weights and are separate from training counts. The 27 Slurm allocations include 23 successful and four failed-and-recovered runs. They used 2.511 allocated L4-hours and 6.528 allocated CPU-core-hours, peaking at two GPU and four CPU cores. [Scheduler records](coordinator/scheduler.psv), [allocation accounting](coordinator/resources.json). Checkpoint SHA-256s and split receipts are linked from each component.

Recovered job errors were missing fused frame metadata in native qualification, a missing import in E2, an obsolete function call in the batch-parity diagnosis, and a NumPy scalar in the historical guard JSON export. Repairs preserve the locked training comparisons. Near-equal V41 batch partitioning reproduces the exact admitted coordinates and joint score in both cases that differed by one net replay bin under the common V42 batching. This explains the archive delta and leaves the measured V42 comparison unchanged.

The upstream V34 donor bank and its original anchor checkpoints remain historical controls; an equivalent clean donor/anchor policy was unavailable. The rebuilt anatomy control measures a linked clean stream rather than replacing historical V34 with a changed denominator. Original R2/G0 guard decisions remain intact. No actor reads held CT or reference ownership. The fixed evaluator supports development claims on these measurements.

V42 uses previously reviewed cohorts for internal development. This report leaves real vertebral numbering unmeasured. No human acquisition occurred, and the 12 anatomy reserves were never opened.
