# V16.1 review

Extract the entire ZIP and open `review/viewer/index.html`. The viewer supports all 44 development-exposed anatomies. Start with s1405 for graph connectivity, s1372 and s1233 for grouping, or s0703 for the acquisition replay comparison.

- The actor view loads original measured Model A points, J-Long predictions, G0 clusters, A1 levels and actor-defined edges. Select a cluster to see its anatomical part, level, side, measured point count and degree.
- Enable **Open evaluator data** to load the registered reference surface and first-hit samples, inspect reference-based cluster diagnostics, show center shifts and extents, and compare the graph and descriptor oracles.
- The full and first-hit views use representative points in 3 mm display bins. The complete surface faces and unchanged measured vertices are in `geometry_maps_evaluator/`.
- `review/figures/all_44_accuracy.png` separates the A1 actor results from oracle outputs.
- `cohort_graph.csv`, `descriptor.csv` and `integrated.csv` contain the principal comparisons. `information_loss.csv`, `lanes.csv` and `archived_replays.csv` give the corresponding scan and reconstruction evidence.
- The report in `reproduction/docs/research/` explains the source archives, structure and point denominators, and reproduction commands. Verify package files with `SHA256SUMS`.
