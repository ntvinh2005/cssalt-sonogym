# V40 research controls and execution

| Item | Frozen study boundary |
|---|---|
| Starting checkout | `72cf1dd9acaf26737048ebfb39fdc4dd5e05a766`, V39 |
| Worktree | Isolated Orange checkout on `experiment/v40-learned-generalization` |
| Simulation | 44 development-exposed anatomical cases, one outer held prediction per model and case, same V34 domain |
| Human data | 17 MD5-verified annotation bundles across nine known participants, subject-separated folds, frozen zero-shot benchmark untouched |
| Retrospective P2 reflow | 12 cases selected by fit/selection provenance, 7,548 fixed lumbar bins. This subset does not replace the 44-case benchmark |
| Confirmation reserve | 12 V39 metadata candidates verified against the original index and absent from the V40 registered actor cache. Images remain unopened. Alias/non-overlap and blinded acquisition coverage need verification |
| Execution cap | `anest-dept`, at most four concurrent CPUs and two GPUs |
| Public boundary | Aggregate metrics, simulation-neutral curves, part-specific checksum manifests and reproducible source. Native participant rows, real images, checkpoints and detailed per-anatomy artifacts remain local |

## Recovery history

- Initial A pilot and frozen controls reached an import conflict in the inherited flat-module loader before optimization. The isolated launcher was corrected, the pilot and control job retried, and the pending training dependency rebound to the successful pilot.
- The global D job completed ten trained checkpoints and held predictions before hitting a NumPy integer error during JSON export. The CPU integration job re-scored the sealed output after a serialization-only correction.
- Initial C evaluation hit an empty-index defect, then a legacy/world longitudinal sign mismatch in anchor-dependent scoring. Corrected evaluation reads the same 15 fitted checkpoints and independently published held predictions. Preservation uses the corrected records. Earlier evaluator receipts stay in ignored storage.
- Every selected checkpoint on the 44 scope is evaluated only on the matching held fold. Real models and verifiers share inner and outer subject roles. Numeric anatomy and participant identifiers are never deployed features.

## Accounting

The [scheduler allocation export](evidence/scheduler.psv) and [summed allocations](evidence/resources.json) were checked using [accounting.py](accounting.py). Allocation totals are wall time multiplied by the assigned resource counts. The campaign used 1.913 CPU-core-hours and 0.691 L4-hours across 32 jobs. Four launched jobs required or were covered by recovery. Unaccepted submission attempts did not create allocations.
