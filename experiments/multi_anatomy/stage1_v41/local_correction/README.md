# Learned local utility on historical observations

The geometry and image-conditioned MLPs estimate separate counts of recovered and damaged fixed lumbar bins for each local operation. Candidate regions use measured fragment membership, longitudinal separation, order and geometric side evidence. Separate models fit direct Sacrum association and joint association/boundary correction. All four fit across the same five folds. Held actions require a qualified measured anchor where relevant, and conflicting local edits are excluded.

## Measured outcome

| Arm | Correct of 28,138 | Recovered | Damaged | Paired fixed joint change and 95% CI (pp) |
|---|---:|---:|---:|---:|
| V34 | 23,272 | 0 | 0 | 0.00 |
| Geometry local utility | 23,287 | 15 | 0 | +0.053 [0.000, +0.166] |
| Image local utility | 23,287 | 15 | 0 | +0.053 [0.000, +0.166] |
| Direct Sacrum association | 23,272 | 0 | 0 | 0.00 |
| Joint anchor | 23,272 | 0 | 0 | 0.00 |

The 15 gains occur in one anatomy and come from the same measured-side edits in both MLPs. The new B-mode context has no demonstrated additional value. No anatomical milestone or preservation promotion follows from this result. The measured V39 overlay remains stronger at 23,320.

Exact evaluator overlap reproduces 48 gains from V39, 1,113 from V40 C2R centers with the geometric anchor and fallback, and 605 from V40 residual Sacrum. C2R and residual Sacrum overlap on 506 bins. The combined gain union covers 1,260 bins. If every historically observed correction could be applied without damage and without additional error, the resulting conditional ceiling would be 24,532/28,138 (87.18%). This is capacity on archived evaluated outcomes.

## Ancestry and disposition

A follow-up split audit found that the frozen observation ancestry mixes legacy detector, semantic and E2 training across outer folds. The new models excluded their assigned test anatomies, but the archived features are unsuitable for a strict end-to-end stacking claim. Treat the measured table as a conditioned engineering comparison. No B1.4 replacement selector was fitted from those potentially exposed features. The independently scheduled fixed-epoch B2 candidate export is an unstacked diagnostic only. The same legacy caveat applies to the conditioned E11/E12 integrations.

## Reproduction

The actual CPU training and evaluation job is 56206545. The launcher hashes the source and separates the held actor seal from evaluator scoring. [Run script](run.sbatch). Use [shared fit and scoring code](fitting.py), the frozen V34 output, and the V39 and V40 archives.
