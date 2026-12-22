# Technical recovery after the frozen evaluation

The original V43 scoring is preserved and remains the primary evaluation. All six learned arms emitted no correct joint lumbar bins. Their decoded semantics almost entirely selected Sacrum or background despite widespread measured support. The supervised source encodes L5 as 5, while the initial anchor objective treated level 1 as the first lumbar structure cranial to Sacrum. Correcting that index restores the intended supervision independently of an outer score or case.

Run the following diagnostic repairs on all five original anatomy folds at seed 43043:

1. F with only the corrected adjacency target. Compare to the first-seed frozen F arm.
2. F and G with the same corrected target and equal contribution by present qualified semantic classes. Reduce the original categorical part loss by the mean of per-class means, including background. Preserve candidate validity, unknown masks, original part labels, and the other loss terms. Compare F/G with the same initialization, observations, sampled windows and optimizer schedule.

The balancing intervention follows the fitting-target distribution. It is separate from the anchor correction. No outer data determine the class weights, thresholds, or checkpoint choice. Preserve the original validation patience rule, the 0.45 admission, 1.5 mm fusion, 2 mm scoring, fixed domains and promotion safeguards. Retain abstention. These post-evaluation comparisons are development diagnostics.

For the real track, refit only mixed F with the combined objective across the original nine LOSO roles. Reuse the archived Wide replay fits with verified role, checkpoint, exposure and trace parity. Retain the same whole-policy scoring, physical units and separate calibration subject. Keep the original held scores and 17 scan bundles. Direct real anatomy metrics remain unavailable.

Store repaired fits and actors in a separate ignored run root. Label all secondary metrics as technical recovery and keep the original primary outcomes. The same two serial resource lanes apply.
