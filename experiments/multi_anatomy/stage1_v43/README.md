# V43 SonoFormer

V43 tests whether several plausible bone depths and their local image features give calibrated ultrasound views enough information to correct a depth choice. The frozen comparisons test top-one versus three candidates, image features versus geometry, attention versus pooling, and joint versus detached anatomy gradients.

The five simulation folds contain 44 development anatomies. The real study contains nine leave-one-person-out folds with a separate calibration person in each. Each fold excludes the corresponding held and calibration identities from fitting. The 12 reserved confirmation anatomies remain sealed.

- [Frozen protocol](coordinator/PROTOCOL.md) and [machine-readable parameters](coordinator/protocol.json)
- [Model and gradient tests](hybrid/README.md) and [data flow](coordinator/DATA_FLOW.md)
- [Projection and label audit](simulation_data/PREPARATION.md) and [fitting-side peak reach](simulation_data/CANDIDATE_REACH.md)
- [Held real evaluation](real/RESULTS.md) and [eligibility-restricted retrospective P2](integration/RESULTS.md)
- [Verified checkpoint and fitting receipts](coordinator/evidence/fit_receipts.json)

## Reproduction

Run from the V43 worktree on HiPerGator with the archived SonoGym runtime, the read-only simulator and real scan archives, and the V42 ancestry receipts. Use `coordinator/protocol.json` to validate source hashes. The launchers place private products in ignored `artifacts/stage1-v43`. The source archives and private products require the project storage permissions.

Use one active allocation per lane. Submit the next command after successful completion, or use `sbatch --dependency=afterok:<jobid>` while the predecessor is still registered with Slurm. Use the authorized anest-dept allocation and at most two CPUs and one L4 per allocation.

```bash
study=experiments/multi_anatomy/stage1_v43

sbatch "$study/simulation_data/prepare.sbatch"
sbatch "$study/simulation_data/reach.sbatch"
sbatch --mem=12G "$study/simulation/train.sbatch" --pilot --seeds 43043 --fold-list 0 --arms F G
sbatch --mem=12G "$study/simulation/train.sbatch" --seeds 43043 43143 43243
sbatch --mem=12G "$study/simulation/score.sbatch"
sbatch --mem=10G "$study/simulation/evaluate.sbatch"
```

The real lane can start after simulator label preparation. The real held predictions use the policy selected on each separate calibration person. Run physical rescoring on the CPU after the fits. Use the [integration runtime](integration/runtime.sh) for the eligible retrospective subset.

```bash
sbatch --mem=16G "$study/real/train.sbatch"
bash "$study/real/runtime.sh" report --verify-predictions --out artifacts/stage1-v43/real/evidence_candidate.json
sbatch --mem=12G "$study/integration/retrospective.sbatch"
bash "$study/integration/runtime.sh" breakdown
```

Simulation arm A and historical V34 are verified replays of archived predictions. The released evidence describes fitting, inference and scoring as distinct stages. Raw ultrasound, frame predictions, anatomy identity manifests and weights stay in internal storage.

## Completed evidence

- [V43 report](REPORT.md)
- [Technical recovery report](repair/RESULTS.md)
- [Slurm accounting](coordinator/evidence/slurm.json)
- [Frozen primary decisions](coordinator/evidence/primary.json)

The optional technical recovery reproduces the documented L5 adjacency fix and class-balancing comparison. Run `repair/simulation.sbatch` and `repair/real.sbatch` in their respective serial lanes after archiving the frozen primary outputs. For the repaired retrospective run, use `STAGE1_V43_ARTIFACTS` pointed at the private repair directory, including a read-only link to the original prepared simulator data.
