# Review V15.1

Open `docs/research/PHASE1_MODEL_B_V15_1_REPORT.md` for the scientific comparison. `cohort_metrics.csv` and `per_anatomy.csv` contain all uncertainty conditions. Each row identifies the signed center displacement, uncertainty and oracle eligibility scenario. The paired intervals resample anatomies.

Open `review/displacement_vs_uncertainty.png` for the principal longitudinal experiment. `review/diagnostic_candidate_curves.png` shows the gain and maximum cost of the same frozen candidate across radii. A change is eligible only when gain is at least 0.5 and maximum cost is at most 2.5, in addition to the applicable support rules.

Open `review/verification.html` to compare A1 with the existing completed candidates chosen in any setting. `review/evaluator.html` adds the qualified vertebral reference overlay. Level colors use the same measured vertices in every layer. `review/measured/*.npz` holds original XYZ, indices, memberships and the plotted labels. The evaluator-only NPZs also hold the point reference. The verification HTML contains geometry and numbered predictions from the reference-region intervention, with no evaluator point labels.

`selection/` records choices and support using frozen measured evidence and the declared oracle location. `evaluator/` records outcomes after all choices were sealed. The join is by anatomy and zero-based candidate index. Figures and the per-anatomy CSV display one-based rank. A null choice means the exact archived A1 map. `comparisons.json` pairs robust and point choices within each anatomy.

All results are diagnostic on exposed simulator cases.
