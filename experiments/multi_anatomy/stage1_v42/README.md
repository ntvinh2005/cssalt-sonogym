# V42 integrated generalization

V42 starts at V41 `3b9d4cf178fdcac8c35052a928097681d6a18677`. The prespecification is commit `58f8c520ce6a1b4da45ed59bdbb2f9bbb11adad9`. [Frozen protocol](coordinator/PROTOCOL.md), [manifest and numeric settings](coordinator/protocol.json).

All commands assume the isolated branch root on HiPerGator. Keep checkpoints, label/image files, prediction arrays, manifest identities and unit-level scores under the ignored `artifacts/stage1-v42` tree. Use the pinned HiPerGator SonoGym runtime and sibling verified V39–V41 archives. Never open the 12 confirmation-reserve acquisitions. The scheduler policy uses two serialized two-core lanes. Request one L4 for each GPU training or inference job. Schedule CPU preprocessors and retry allocations inside the same lanes.

## Reproduce the components

| Stage | Primary launcher or evaluator | Dependencies |
|---|---|---|
| Real fitting and ablations | [real/fit.sbatch](real/fit.sbatch) | Pinned V40 real bank and V41 native BCDU bank, protocol-major matching and actual fit hashes |
| Real held rescoring | [real/score.sbatch](real/score.sbatch) | Qualified fit receipts and original V41 exact checkpoints |
| Clean simulated front end | [lineage/observations.sbatch](lineage/observations.sbatch) | V4 expansion samples, sealed V3 image and pose artifacts |
| Clean semantic model | [lineage/semantic.sbatch](lineage/semantic.sbatch) | Scratch or dual measurements, matched supervision files |
| Nested clean relation ancestors | [lineage/relations.sbatch](lineage/relations.sbatch) | Semantic split checkpoint and prediction seals |
| Historical and clean anatomy | [anatomy/run.sbatch](anatomy/run.sbatch) | Separate observation roots, paired fixed-domain reference masks |
| Matched 12-case simulation and P2 | [integration/retrospective.sbatch](integration/retrospective.sbatch) | Original rosters and P2 lineage, exact human-role fit receipts |
| Clean same-policy integration | [anatomy/factorial.sbatch](anatomy/factorial.sbatch) | Scratch and dual input streams and frozen clean anatomy policy |
| Release | [coordinator/release.py](coordinator/release.py) | Recomputed anonymous summaries |

Real source weights and label rasters stay in the existing permitted internal stores. The original V34 and V41 benchmarks remain separate. [Retrospective results](integration/README.md). Score the fixed 44-case joint endpoint and the retrospective P2 endpoint independently. Unit-level internal outputs are available at the job output paths. The public score tables are aggregate.

## Check scientific and engineering scope

- [Shared identity and manifest checks](coordinator/contracts.py), [paired bootstrap and Holm](coordinator/statistics.py), and [focused coordinator tests](coordinator/test_contracts.py).
- Keep CT labels and ownership in qualified supervision and evaluation. Actors use measured images, ray poses, clouds, geometry and landmark probabilities. Classifiers may fit anatomical parts and pair relations; absolute numbering is attached to measured Sacrum.
- Compare both complete V41 scratch references and the matched V42 balanced single. Identify all protocol and physical calibration policies. The attribution contrast for replay is same-exposure replay with versus without distillation.
- Match the actual observed raw acquisition before comparing any detector and anatomy combination. The released checkpoint and measured cloud hash records remain traceable in internal manifests.
