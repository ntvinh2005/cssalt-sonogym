# V44 offline SonoFormer-MT

The locked recipe is in [protocol.json](protocol.json). The development cohorts and thresholds carry over from V43.1. This experiment estimates a bundled change. Data volume, initialization, context and architecture all change together. The fitted unit is a tracked acquisition. A complete sweep is required to compute the offline memory. No participant acquisition or confirmation-set access is required.

## Private runbook

Run at the worktree root on HiPerGator. The inherited environment script locates the sibling V4, V40, V41, V42, V43 and V43.1 worktrees and the authorized historical and runtime roots. The training source records resolved dependency hashes inside each private run. Keep each line within a free serialized lane and use Slurm afterok dependencies. Include other project jobs before assigning the two available lanes. Check the output before moving to a dependent stage.

```bash
d=experiments/multi_anatomy/stage1_v44
p=artifacts/stage1-v44
umask 077
mkdir -p "$p"
sbatch -J sf44labels "$d/job.sh" inventory
sbatch --gpus=0 --time=01:00:00 -J sf44cache "$d/job.sh" cache
sha256sum "$p/manifest.json" > "$p/manifest.sha256"
sbatch -J sf44sim "$d/job.sh" train 0 1 2
sbatch -J sf44sim "$d/job.sh" train 3 4
sbatch -J sf44score "$d/job.sh" evaluate 0 1 2
sbatch -J sf44score "$d/job.sh" evaluate 3 4
sbatch -J sf44real "$d/job.sh" real_fit 0 5 1 6 2
sbatch -J sf44real "$d/job.sh" real_fit 3 8 4 7
sbatch --gpus=0 -J sf44stats "$d/job.sh" aggregate sim real
python3 -m experiments.multi_anatomy.stage1_v44.ledger
```

Generate and seal the manifest only once, after verifying the cache job. Reuse its hash on resume. Two concurrent real jobs require the first to have finished the shared raw cache. Repeat only interrupted jobs with the original fold arguments. The simulation trainer resumes every 200 updates and continues only if the input, model, trace and protocol hashes match. A complete fit or outer receipt skips that stage. A stopped or failed fit is never scored as a completed fit.

## Input scope and inference

Before training, check the study ID, source CT, normalized CT, Sacrum and L5 fingerprints and available derivative lineage. Patient crosswalks are unavailable. The historical simulator role split is hashed. V4 detector ancestors already saw 28 of the added studies. The extra semantic targets use conservative same-ray transfers and exclude conflicted assignments. Labels with no reliable ownership are unknown. The extra bank uses canonical L5=5. Two failed synchronized preflights and one L5 mask overlap failure above the historical 1% limit do not qualify. No reserve volumes are read.

A 200×150 raster with 0.5 mm spacing enters Wide. Three masked peaks and multiscale features are fused in 2 mm cells. Each 32-frame neighborhood sends up to 16 compact spatial groups to a memory formed from all observed B-mode frames. Memory uses fixed, nonlearned patch statistics on an 8×8×8 grid, masks empty cells, and recomputes the trainable encoder every update. Four branches exchange gated summaries. Residual logits preserve the original CNN when the correction is zero. Simulated sweeps use overlapping windows and emit each frame once. Final point admission and decoding reuse the geometric side, exclusive SAP, 1.5 mm cloud fusion and measured Sacrum rules of V43.1. On real scans only eligible centers use the spatial path. Unknown rays have no supervised target.

The human comparison uses the historical center stream, validation roles and calibration opportunities. The replay anatomy bank, simulator pretraining and 32-frame replay sampling differ from Wide. The historical V34 check uses its own original evidence lineage. Only aggregated comparisons may leave the restricted worktree.

## Actual job dependencies

The first two subregion outputs were written before the resampling fix and have the initial native-grid receipt schema. The third input needed orthogonal resampling. The retry verified existing hashes and skipped the first two. The simulation score retry kept the first completed prediction and its checkpoint receipt. An unsealed partial prediction was regenerated. No model was refitted.

| Job | Task | Predecessor for executed job |
|---|---|---|
| 56301935 | Subregions, stopped at incompatible CT header | Available lane |
| 56302070 | Resume subregions with grid restoration | 56301935 ended |
| 56302046 | Supervision cache, CPU | 56302070 |
| 56303056 | Simulation fits 0, 1, 2 | Manifest locked after 56302046 |
| 56303174 | Simulation scoring, stopped at overwritten metadata variable | 56303056 |
| 56306361 | Retry scoring 0, 1, 2 | 56303174 ended |
| 56303194 | Real roles 0, 5, 1, 6, 2 | 56306361 |
| 56303173 | Simulation fits 3, 4 | V43.1 verification 56293856 |
| 56303193 | Score 3, 4 | 56303173 |
| 56308092 | Real roles 3, 8, 4, 7 | 56303193 and verified shared cache |
| 56308097 | Pooled and paired statistics, CPU | 56303194 and 56308092 |

After all jobs terminate, run the ledger command and then
`python3 -m experiments.multi_anatomy.stage1_v44.release` in the internal worktree.
The two predecessor jobs with failed attempts were replaced using
`scontrol update JobId=DEPENDENT Dependency=afterok:RETRY`. Public results omit individual scan and participant records. Coverage counters in the simulation fit receipt include inner validation windows. The simulation exposure counters cover training only. The pair counters are a first-update diagnostic.
