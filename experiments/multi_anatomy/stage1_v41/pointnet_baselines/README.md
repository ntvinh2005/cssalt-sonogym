# Point-based published-task and anonymous comparators

The two direct arms use a shared point MLP and global max context to predict the five labels on measured cortical returns, following the published task. The first uses measured world XYZ. The second subtracts the per-cloud coordinate-wise median. The anonymous arms regress fitting-supervised center offsets, find variable-count spatial peaks, then use the measured Sacrum and relative order to number groups. The new hierarchical alternatives use two learned local point set abstractions and inverse-distance feature propagation. They compare XYZ, XYZ with detector confidence, and those features with colocated B-mode, density and lane support. No learned laterality is used.

Original Gafencu weights and a paper-specific training implementation were unavailable. These are adapted reimplementations that use matched historical CSSALT observations instead of VerSe20 ray-cast supervision and omit shape completion. [Primary article](https://arxiv.org/html/2508.08923v1), [comparison fidelity](../literature/README.md).

| Arm | Correct of 28,138 | Decision |
|---|---:|---|
| V34 | 23,272 | Historical control |
| World-coordinate direct | 19,631 | Below V34, vulnerable to shift |
| Translation-normalized direct | 20,113 | Best direct comparator, below V34 |
| Anonymous global | 14,567 | Incomplete anonymous-to-absolute assignment |
| Anonymous with handcrafted local context | 14,970 | Highest measured anonymous PointNet result |
| Hierarchical XYZ | 13,264 | No gain over anonymous local comparator |
| Hierarchical XYZ and detector confidence | 13,186 | No measurable confidence gain |
| Hierarchical XYZ, confidence, ultrasound and observed support | 13,410 | Remains under incumbent |

A physically plausible coordinate translation reduced the world-coordinate model to 7,832 correct bins. Translation normalization retained 20,113 on the same shifted input. The normalized model had zero anatomies below 20%, versus two with V34, but damaged 4,458 correct bins and gained 1,299. Its pooled joint result was 71.48%, a −11.23 pp change with anatomy-paired bootstrap CI [−15.87, −6.50] pp. Its native measured-owner count improved over V34, so native ownership and fixed joint accuracy give different conclusions. Without measured Sacrum, the anonymous alternatives abstain from absolute numbering.

Job 56205325 fitted 20 checkpoints. The first score used the legacy cranial-positive coordinate without converting its sign before association. Job 56206356 corrected the coordinate by reusing V40's conversion and rescored the same sealed checkpoints. The original output is retained internally and does not represent a model failure. Job 56207397 trained all 15 hierarchical variants on the same five folds, sampled points and targets. The unchanged measured observation lineage may inherit development exposure as detailed in the master report. [Initial runner](run.sbatch), [coordinate rescore](rescore.sbatch), [hierarchical runner](hierarchy.sbatch).
