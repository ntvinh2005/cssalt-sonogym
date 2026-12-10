# V15.4 review

1. Start with `docs/research/PHASE1_MODEL_B_V15_4_REPORT.md` for the observability result, matched comparisons and training decision.
2. Open `review/fitting_bmode.png` and `review/diagnostic_bmode.png`. The second column shows evaluator-only margin annotations. Nearby frames and ambiguous views remain separate. The short segments are local posterior margins.
3. Open `anatomy_heatmap.png` for results on all 44 exposed anatomies. The left panel contains emitted maps and the right panel contains evaluator ceilings. B1 and B2 are oracle-conditioned scenarios. Neither is an inference run with an expanded detector.
4. Find `*_ordinary_3d.png` in `review/` for anonymous local pairs, with frozen measured clusters where the corresponding map is exported. Use `map_panels/` for the evaluator comparison and `maps/study/` for exact XYZ, membership and vertex indices. Reference labels and oracle maps are in the separate `_evaluator.npz` files.
5. Use `observability_by_transition.csv`, `observability_by_anatomy.csv`, `ceilings.csv` and `emissions.csv` for the exact frame and point counts. `association_audit_evaluator.csv` checks the geometry-only association against evaluator transition identities after scoring.
6. Use `protocol.json`, `observation_freeze.json`, `development.json`, `reproduction.json`, `slurm.psv` and `SHA256SUMS` for the scope, constraints, receipts and checksums.

The reference annotations are simulator-derived proxies. The 44 anatomies have prior development exposure. Clinical validation is `NOT_ESTABLISHED`.
