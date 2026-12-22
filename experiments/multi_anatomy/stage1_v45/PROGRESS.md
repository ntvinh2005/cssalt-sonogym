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
