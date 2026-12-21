# V40 Learned anatomical inference and real-supervised adaptation

V40 starts at V39 commit `72cf1dd9acaf26737048ebfb39fdc4dd5e05a766`. The [scientific report](REPORT.md) summarizes measured results and decisions.

| Workstream | Code and evidence |
|---|---|
| A | [Subject-separated real adaptation](model_a_adaptation/) |
| B | [Learned bone-surface verification](surface_verifier/) |
| C | [Global anonymous vertebral representation](global_vertebra/README.md) |
| D | [Sacrum and transition localization](sacrum_transition/REPORT.md) |
| E | [Controlled integration](integration/REPORT.md) |

Jobs use `anest-dept` in the isolated checkout. The original checkpoint, official V34 evaluation and V39 outputs remain archived. Supervised adaptation uses separate manifests and subject-separated folds. Actor inputs and reference arrays stay separate. The fixed V34 domain and scoring definitions are unchanged.

The public branch contains results, code, digests, training curves and permitted simulation figures. Real images, participant rows, inference caches and checkpoint binaries remain under `artifacts/stage1-v40` on the cluster.
