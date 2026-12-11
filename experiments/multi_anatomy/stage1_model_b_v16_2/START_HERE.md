# V16.2 review

Extract the entire ZIP and open `review/viewer/index.html`. It has 44 development-exposed cases. Drag to rotate, scroll to zoom and select a measured cluster or an E2 edge.

- Switch **Point map** between the frozen A1 baseline, the V16.2 actor arms and R3's relative components.
- Use **Learned edges** to inspect signed offsets, confidence and forest acceptance. The edge menu shows both probability distributions and measured features.
- Open **Evaluator data** to access reference levels, points gained and damaged, and ideal translations. The evaluator payload loads separately.
- Start with s1391 for a component with correct qualified edge offsets and no admissible absolute map. Compare s1405 for lost A1 labels and s0519 for a gain from an admissible alternative.
- The report and exact reproduction instructions are under `reproduction/docs/research/`. The study tables, actor and evaluator receipts, point arrays and test logs are alongside the viewer.
- `SHA256SUMS` lists the digest of every file in this package.
