# Nested observation lineage for V42

V41 inherited J-Long and E2 actors that had used members of the V42 outer folds in fitting. The V42 study generates the geometry again from native B-mode and physical poses. A checksum-verified Wide simulator model is trained from random weights using 28 V4 expansion-only cases and used with fixed 0.45 admission and the historical 1.5 mm fusion. The second stream uses the frozen real-only dual model selected by its full human participant-role tuple and routes the simulator scans through the robot-perpendicular output. It uses the same measured image and pose ledger. The experiment neither reuses a historical fitted pose offset nor accesses the twelve reserved images.

The expansion provenance records direct anatomy IDs plus CT byte and L5 shape fingerprints against the known prior training ledger. This cannot rule out a different acquisition of an unlinked repeat patient. Each expansion-case native source passed the V4 prior eligibility and derivative fingerprint checks. Public manifests carry aggregate checks and hashes. The full source identities and ancestry receipts remain in the ignored run tree.

For each outer fold, use four balanced inner blocks from the canonical sorted fitting roster. Both outer test and reserved validation are outside all anatomy fits. A semantic model held for a block excludes it in fitting. A relation model held for one or two blocks learns from candidate semantics that separately held each source block and excluded all target blocks. Fitting direct models excludes both outer held roles from the upstream fold. Signed E2 models use the frozen statistical method with L2 .05, temperature 1, a confidence gate of .65, and outside-neighbor pair weight .30. Failures to estimate an E2 fit are recorded and use the fold-local geometric decoder when the geometry prior is available.

The **matched regenerated incumbent** uses J-Long R2/M1 learned from scratch, the original semantic instance decoder with the fixed unfitted bandwidth multiplier 1, measured anchor geometry and conservative E2 assignment for unresolved fragments. It matches the new learned candidate's input arrays, side convention, evaluator and 2 mm support. Historical V34 retains its original donor bank and scores. The original learned selector, inherited R2/G0 and donor maps are part of the legacy lineage and are unavailable as independent matched inputs. This comparison is carried as a regenerated incumbent rather than an exact V34 reproduction on the new geometry.

```sh
sbatch experiments/multi_anatomy/stage1_v42/lineage/observations.sbatch scratch
sbatch --partition=hpg-dev,hpg-default --dependency=afterok:OBS experiments/multi_anatomy/stage1_v42/lineage/semantic.sbatch qualify scratch
sbatch --partition=hpg-turin --gpus=l4:1 --dependency=afterok:QUAL experiments/multi_anatomy/stage1_v42/lineage/semantic.sbatch semantic scratch
sbatch --dependency=afterok:JLONG experiments/multi_anatomy/stage1_v42/lineage/relations.sbatch scratch
```

Run the same stages with `dual` after the real-only detector receipt is sealed. Maintain one lane with two CPU cores and at most one L4. Measured observations, native per-vertex reference arrays, model checkpoints and subject lineage stay under `artifacts/stage1-v42/lineage`.

## Verified scratch outcomes

Job 56232734 completed 384 detector updates and reconstructed 44 cases. Target qualification first failed in 56232983 because the fused representative map omitted frame and pixel keys required by the archived reference projector. Job 56233052 regenerated the archive's exact voxel representatives and verified pointwise XYZ equality. It qualified all 44 cases. Job 56232984 completed 75 random-init J-Long fits with 38,016 optimizer updates. E2 job 56233273 failed before fitting because the original graph seal reader had not been imported. Recovery 56238279 completed all 55 E2 fits and 748 actor outputs. The lineage audit in 56239334 verified each checkpoint, actor SHA and recursive held-case exclusions. [Scratch provenance](evidence/scratch_provenance.json).

| Fixed lumbar classification | Historical V34 | Matched regenerated scratch incumbent | Change |
|---|---:|---:|---:|
| Missing measured correspondence | 528 | 3,916 | +3,388 |
| Part error among matches | 1,049 | 2,068 | +1,019 |
| Side error after correct part | 684 | 4,300 | +3,616 |
| Unnumbered after correct part and side | 763 | 548 | −215 |
| Wrong assigned level after correct part and side | 1,842 | 4,963 | +3,121 |
| Joint correct | 23,272 | 12,343 | −10,929 |

These categories partition 28,138 fixed bins. The regenerated scratch incumbent scores 60,032/82,788 on the full domain, compared with 75,975/82,788 historical V34. Geometry and fitted ancestry changed between these rows. The matched learned anatomical contrast compares policies within each regenerated geometry stream. [Stage-count receipt](evidence/scratch_stage_breakdown.json).

Both detector streams read 37,405 tracked frames. The scratch detector provides 475,360 fused vertices with 164,241 qualifying for native reference transfer. The dual detector provides 643,422 fused vertices with 96,502 qualifying. A larger point cloud can carry less anatomically qualified evidence. This native label transfer check does not replace the fixed-domain score.

## Two-detector completion

The dual route completed observations in 56233521 and reference qualification in 56233522. Dual J-Long trained 75 models with 38,016 optimizer updates on the regenerated geometry in 56233523. The 55 independently fitted signed E2 models and 748 nested actor outputs completed in 56233524. Final joint audit 56239525 confirmed that both streams used identical raw image and pose hashes on all 44 anatomies, each stage had the required held exclusion, and every fitted semantic and emitted actor hash matched. [Two-detector ancestry](evidence/two_detector_provenance.json).

| Fixed lumbar result against historical V34 | Scratch regenerated incumbent | Dual regenerated incumbent |
|---|---:|---:|
| Joint correct | 12,343 | 10,465 |
| Correct bins gained | 687 | 966 |
| Correct bins damaged | 11,616 | 13,773 |
| Historical correct bins retained | 11,656 (50.09%) | 9,499 (40.82%) |
| Anatomies below 20% | 16 | 15 |
| Worst anatomy regression (pp) | −93.55 | −97.14 |
| Full-domain correct | 60,032 | 47,202 |
| Full-domain gains / damage | 1,358 / 17,301 | 1,458 / 30,231 |

The dual incumbent misses correspondence at 6,880 lumbar bins, versus 3,916 for the scratch incumbent. It also has 3,150 part errors after correspondence, versus 2,068. Two downstream error categories shrink because fewer bins pass the preceding gates. Neither stream passes the historical 232-loss guard. [Fixed stage breakdown](evidence/two_detector_stage_breakdown.json).

With identical frozen observations and an evaluated model re-fit for each detector, the full factorial's scratch cells each score 12,343 and its dual cells each score 10,465. The learned risk policy leaves both matched incumbents in place. Replacing the detector loses 1,878 lumbar bins and 12,830 full bins. The paired anatomy-macro contrast is −5.35 pp [−15.72, +4.57]. The interpreted historical contrast is conditioned on reconstructed input differences, while the within-detector comparison holds the measured observations fixed.
