# Model B V16.0 review

Open `review/figures/all_44.png` to compare the 44 exposed anatomies. The first two columns show archived emitted maps. The other columns show evaluator-only oracles.

- `review/figures/s1405_graph.png` shows how evaluator-qualified signed relationships break into components on the frozen measured graph.
- `review/figures/s1372_maps.png` compares the archived emission, the relative oracle using measured Sacrum evidence, and the relative oracle with one ideal absolute start per component.
- `review/figures/s1233_maps.png` shows a retrospective case where correct local relationships and measured Sacrum evidence recover more of the spine.
- `oracle_maps_evaluator/` contains the original measured coordinates, cluster membership and vertex indices for the diagnostic cases. Each label array covers exactly those vertices. A zero is unassigned.
- `graph/` contains actor-visible cluster descriptors and edge inventories. `oracle_evaluator/` contains results that depend on reference ownership.
- `per_anatomy.csv` and `cohort_metrics.csv` give point counts, edge coverage, the independent absolute-anchor comparison and the preserved baselines.
- `oracle_gate.json` records the D28 decision. `detector_reproduction.json` verifies the unchanged C1/U3 pilot.
- `reproduction/docs/research/PHASE1_MODEL_B_V16_0_REPORT.md` gives exact commands and the decision rationale. `SHA256SUMS` verifies package contents.
