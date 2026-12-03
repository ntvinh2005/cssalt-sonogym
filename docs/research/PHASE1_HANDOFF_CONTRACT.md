# Phase 1 longitudinal handoff

The interface represents the estimated vertebral landmarks along the executed Home-relative scan axis.
The consumer can query the relation of a 3D point to the inferred L4/L5 boundary when measured robot-base poses support the coordinate mapping.

## Inputs and provenance

- The actor reads B-mode, calibrated image geometry, executed poses and scan history.
- The learned components supply per-patch image evidence. The seven-level map uses the original ordered inference. An exploratory lower-lumbar map separately requires an S1, L5 and L4 event in order.
- Patient and session identities identify the receipt. The patient identity selects neither the learned model nor the reference at inference.
- Reference masks, CT, vertebral centroids, and labels remain in the evaluator.
- The acquisition scope marks inherited anatomy-assisted placement under INFO-02. Clinical target validation is NOT_ESTABLISHED.

## Output

The schema is [PHASE1_HANDOFF_SCHEMA.json](../../experiments/multi_anatomy/stage1_generalization/PHASE1_HANDOFF_SCHEMA.json).
The original actor prediction fields remain available alongside the handoff in each sealed prediction receipt.

- A landmark is an observation-supported estimate. Its score is the spatial evidence quantile used by Group A. The interval spans the supported peak region after the frozen coordinate offset. Coverage is measured offline, and the interval has no nominal confidence level.
- Source hash lists preserve the nearby observations used for directional support and separately identify observations above the model's confidence threshold.
- The sacrum anchors the full order. S1 anchors the three-level diagnostic. If no valid order is available, the interface emits abstention with a reason.
- The optional axis fits the measured robot-base trajectory against executed Home-relative longitudinal displacement. Query registration requires ≥30 mm observed span, fitted scale in [0.8, 1.2], and ≤3 mm along-axis residual RMS. These are engineering constraints for this representation.
- The inferred ambiguous boundary spans the midpoints of the L4 and L5 support interval endpoints, padded by half the acquisition step and, when registered, the along-axis residual RMS. The interpretation domain spans the two landmark intervals with that padding.

## Query semantics

Call `query_robot_base(handoff, point_mm)` from `workflows.multi_anatomy.stage1_handoff`.
The point must be expressed in the same robot-base frame and millimetres as the handoff.
The projection may fall outside the inferred domain, on one side of the boundary, or inside the ambiguous band.
The query abstains without a valid map and registration or when outside the domain.

The representation describes longitudinal position. Estimating the anatomical identity of an oblique-slice pixel would also require image-local evidence tied to that pixel, scan-plane geometry, and evidence for competing structures.
`calibrated_probability` remains null. Scan-direction counts establish observation support under the original rule.
The software contract is available for further research. Deployment readiness depends on independent validation.

The first multi-anatomy assessment produced zero registered robot-base queries on sweeps with an emitted map.
The recorder's legacy Home-relative coordinate lagged the synchronized ultrasound snapshot.
Future acquisition should compute odometry and calibrated contact position from the same public pose snapshot as B-mode.
See [the campaign report](PHASE1_MULTI_ANATOMY_REPORT.md) for the measured timing error and its effect on the handoff.

The recovery experiment adds a versioned robot-base projection from synchronized contact snapshots.
It preserves Home, the bounded query, the uncalibrated evidence interval and explicit abstention.
The longitudinal projection cannot resolve candidate identity in overlapping vertebral extents.
See [the recovery report](PHASE1_RECOVERY_REPORT.md) for archival and fresh validation scope.
