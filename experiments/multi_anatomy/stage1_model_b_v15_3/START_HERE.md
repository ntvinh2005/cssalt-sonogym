# V15.3 review

1. Read `docs/research/PHASE1_MODEL_B_V15_3_REPORT.md` for the controlled comparisons and development decision.
2. Open `anatomy_heatmap.png`. The left panel shows emitted maps and the right panel shows evaluator ceilings. Reference-landmark emissions are oracle-conditioned. They use the reference transition center for generation or verification.
3. Use `diagnostics.csv` for the six original generation failures and the s1391 control. Track maxima use independently chosen starts, so their sum need not be jointly realizable. The per-stage JSON receipts contain the actual starts, cluster assignments and residuals.
4. Use `per_anatomy.csv` for raw and completed ceilings, emitted scores, counts, runtimes and peak worker memory. `results.json` includes aggregate accuracy, label preservation and paired-anatomy intervals. `detector_reproduction.json` records the exact seven-anatomy V15.2 C1/U3 replay.
5. Open `map_panels/` for views of affected anatomies. The paired NPZ files in `maps/` retain the original measured coordinates, vertex indices and memberships. The `_evaluator.npz` files contain ceiling maps and reference labels. Level 0 is unassigned.
6. Check `protocol.json`, `development.json`, Slurm records and `SHA256SUMS` for the frozen settings, decision and provenance.

All evaluated anatomies have prior development exposure. Reference-derived landmark centers and candidate ceilings are diagnostic. Clinical validation is `NOT_ESTABLISHED`.
