# V41 protocol

V41 starts from V40 revision `5e173ef85a2ab918bf7b014857a84672ded980ba`. Keep models, predictions, participant data and source archives in ignored artifacts.

- Score real bone-surface F1 at 1 mm using the fixed scanner viewport, 0.5 mm lattice and annotated depth support. Nine LOSO folds share 17 bundles and 5,707 qualified positive-reference frames. The protocol groups contain seven perpendicular robot participants and six handheld participants. Unmarked rays are unknown.
- Reserve one test subject and one calibration subject. Compare the same nested fitting subsets with matched real exposures. Smaller doses use three repeats. Account for calibration annotations separately. Primary contrasts are pretraining versus random initialization, replay versus fine-tuning, and native temporal context versus the center control.
- Use 10,000 resamples over participants or anatomies. Average matched subset differences within held subject. The exploratory annotation noninferiority margin is two percentage points. Compare its negative value to the lower paired interval bound.
- Measure simulation joint correctness at 2 mm across the same 28,138 lumbar and 82,788 full bins. Keep native measured-domain results distinct. Primary inference uses measured Sacrum, geometric laterality and exclusive SAP memberships. PointNet's direct absolute prediction is a separate research comparator.
- Use the five historical cross-fits and document inherited observation ancestry. Disallow outer-test anatomy leakage in stacked training. Keep independent candidates sealed while identity and lineage remain unresolved.
- Match V4 original, V41 real fine-tune, replay, nested architecture and native-five on the same retrospective simulation observations and human fold definitions. P2 uses folds 0, 4 and 8, .45 point admission and 1.5 mm fusion.
- Run two serial two-CPU lanes, at most one L4 each, on `anest-dept`. Verify the cap against the actual scheduler intervals. Preserve historical artifacts and keep all research acquisition simulated.
