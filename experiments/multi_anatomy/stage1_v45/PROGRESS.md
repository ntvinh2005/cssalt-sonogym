# V45 execution ledger

Base 28deb98. One coordinator. Private runtime under artifacts/stage1-v45.
The referenced sonogym-hpg skill is absent in the checkout and local skill catalog.
Execution uses the checked-in V43 environment and V44.1 Slurm conventions.

Current stage is nested F7 preparation. No outer mask results have been opened.
Resume a failed fold with job.sh prepare FOLD. Completed fits are checksummed and reused.
Run A with job.sh baseline FOLD, and B/C with job.sh train FOLD.
A, B and C must share outer observation hashes.

F7 uses the original architecture, 18-epoch objective and calibration procedure.
The 5 original full fits are reused. Additional upstream fits exclude both blocks
needed by nested J-Long training. No held anatomy enters any fitted ancestor.

Historical distinction:
V6/V6.2 proposed regions then clustered; V9/V11 learned part embeddings and G0;
V29/V30 changed geometric association/laterality; V34 repaired emitted maps;
V37 and V40 voted centers/anonymous ordinal positions; V41 used affinity edges
or absolute PointNet labels; V42 learned fragment relations; V43/V43.1/V44
used parallel task heads followed by discrete group construction.
V44.1 transferred Dual-trained semantics to F7. V45 A fixes this domain mismatch.
B/C directly predict whole-vertebra masks with permutation-invariant fitting.

Verification passed B and C at 400 updates on 160 training-only synthetic points.
Both emitted two masks, united disconnected regions, separated the adjacent owner,
and classified parts with 100% accuracy. Query permutation changed loss by zero.
The initial attention query initialization failed mask separation. Orthogonal
queries with smaller common context repaired this on the same set.
Verification ran as step 56450688.1 inside an existing allocation, using its
otherwise unused CPU and assigned L4. No third GPU allocation was made.
The first step lacked SLURM_SUBMIT_DIR and exited before fitting; the second passed.
A redundant pending verification job 56451114 was cancelled after the passing
receipt, and dependent jobs were routed to the existing verified result.

Two preparation jobs originally failed because the reused full F7 directory had
test outputs but no validation outputs. Frozen inference now fills those outputs.
The completed full checkpoints were preserved and were never re-fitted.

Active lane chains
- 56450391 -> 56451000 -> 56467178 -> 56467186
- 56450688 -> 56451001 -> 56467179

Resume with the failed stage only. Do not resubmit live jobs.

## Current continuation

Four outer folds finished A, B and C, with 8 completed mask fits. Outer test
scores remain unopened until all five selections are complete.

Fold 4 uses 56467186 and 56484608 to share independent F7 families through
exclusive filesystem locks. After 56484608, job 56486274 fits B/C while
56467186 fits A. Per-arm locks prevent duplicate fits if both coordinators
reach the same mask stage. This changes scheduling only.

Scoring job 56470488 and fresh-timing job 56477654 depend on termination of
both lanes and the mask helper. Maximum allocation remains two L4/four CPUs.
A failed shared F7 family may be recovered by its peer after the lock releases.

Watch logs under artifacts/stage1-v45. After both final jobs terminate:
- Run job.sh receipts with every V45 job ID, including failures/cancellations.
- Run job.sh figures and job.sh write_report.
- Check all denominators, input identity, gain minus damage, and private-data
  exclusions before commit/push.
- Verify the remote SHA. No production merge is authorized.

A metadata inspection found window-relative real tracking caches. No real
input has been qualified against the V45 anatomical coordinate frame here.
Real qualitative inference remains unexecuted; it does not block simulation.

## Completed

All five-fold A/B/C fits, held predictions, fixed-domain scoring, paired
10,000-anatomy bootstrap and fresh timing are complete. No mandatory arm remains
queued or untrained. Actual lumbar counts are A=16161, B=12517, C=12458.
Historical V34 remains 23272. No promotion gate passes.

Final inference replay has zero numbering differences on all 44 cases for each
arm. CPU/GPU resource accounting includes the failed/recovered setup and
verification jobs. Private per-anatomy records, masks and weights stay under
artifacts/stage1-v45. Release files contain aggregate data and simulation figures.
The release formatting preserves the executed Python AST.
