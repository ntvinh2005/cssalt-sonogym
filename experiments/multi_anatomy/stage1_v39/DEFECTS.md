# V39 code and data audit

## Confirmed defects

| Finding | Mechanism and effect | V39 coverage |
|---|---|---|
| V4 report manifest reader | Published `results.py` bound the legacy module from `evaluation_module()` in the evaluator position. Its manifest call prevented the original final report export. The actual repaired reader was used for the archived result. Checkpoint decisions and saved scores were separate from this reader. | The frozen report metrics are re-aggregated from verified scan receipts. The archived local repair and original job are recorded in [Model A](model_a/). |
| V4 column-exposure total | V4 multiplied the last epoch's column counts by 18, despite changes in the sampled frames. All realized epochs are included in the recount. The count was a report field and the verified loss/update path did not use it. | [Contract regression](model_a/test_contracts.py) · Exact per-epoch counts remain as receipts. |
| Chained tissue substitutions | The original sequential in-place reclassification collapses source labels 1–9 to output label 2. An immutable simultaneous lookup returns 12, 6, 6, 12, 11, 12, 12, 12, 12 for those source labels. | Controlled old/corrected rendering and [lookup regression](model_a/test_contracts.py). Historical assets stay preserved. |
| V38 missing E2 priority | `public.get(edge, 0.5)` ranked absent E2 alongside maximally uncertain measured E2. All 144 selected initial edges lack E2. Zero qualify for the reference-paired ranking diagnostic. | Historical source remains pinned. Replacement actor represents absence explicitly, with [a missing-versus-observed regression](structure/test_structure.py). |

The tissue audit measures changed voxels and rays on four fitting anatomies. It establishes an appearance effect and changed tissue transitions. Forty-eight matched corrected-renderer pairs preserved the 4,186 positive supervised columns. These runs did not measure an end-to-end improvement from correction.

## Active-path limitations

| Finding | Verified interpretation |
|---|---|
| CT reflection incidence | The explicit cosine is computed and ignored in the active CT path. A phantom still shows incidence dependence through the gradient and renderer path, so directly multiplying by cosine has no established physical justification. |
| PSF randomization | Reflection PSF width changes energy under the historical kernel convention, confounding smearing and gain. TGC and PSF appearance comparisons preserved geometry, and labeling is assessed separately. |
| IGNORE contract | The frozen 2D scorer excludes unknown IGNORE columns. Reconstruction accepted 338,914 / 400,511 D28 IGNORE columns at the historical operating threshold. Evaluator-only omission changes measured support and fusion representatives. The set contains unknown observations and cannot be assigned a uniform correctness label. |
| V34 incumbent repair | It repairs previously unresolved levels by design. Existing wrong assignments can remain frozen even when adjacent measured evidence disagrees. |
| V37 grouping | One or more ordinal steps are allocated between separated groups. Fragmentation can exhaust the five-slot component and cause abstention. A single fragmented component is possible. This is a capacity restriction of the historical decoder. |
| Real raster padding | The calibrated conversion passes physical round-trip tests. The same frozen input lattice pads 62.53% of robot and 64.47% of handheld pixels. This changes whole-image intensity statistics. A causal effect on real F1 was not isolated by the coordinate audit. |
| Absolute numbering from geometry | For identical pose, visibility and physical geometry, pure renaming yields the same predicted echo observations. Sacrum association and chain order supply the separate evidence needed for absolute identity. |

Preserved archived controls are addressed in [the branch and source ledger](README.md). Measurement denominators, cohorts, calibration frames, and model operating thresholds were not changed.
