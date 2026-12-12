# Reproduce the V18 absolute identity audit

Run from this branch. `ROOT` is the project `artifacts` directory, `OUT` is a
fresh V18 results directory under `ROOT`, and `RUNTIME` is the existing
SonoGym runtime directory passed to the project's HiPerGator CPU wrapper.
The protocol is locked in `protocol.json` beside this file. The evaluator
reads the sealed V17 native truth and 2 mm physical correspondences only
after the actor outputs exist. V18 uses the existing actor inventories.
C1 inference is loaded from the sealed V15.2 held archive.

```bash
sbatch --partition=hpg-dev --cpus-per-task=1 --time=00:25:00 \
  --output="$OUT/audit-%j.log" hpg/jobs/multi_anatomy_stage1_cpu.sbatch \
  "$RUNTIME" -m workflows.multi_anatomy.stage1_landmark_v18 "$ROOT" "$OUT"

sbatch --partition=hpg-dev --cpus-per-task=1 --time=00:25:00 \
  --output="$OUT/replay-s0519-%j.log" hpg/jobs/multi_anatomy_stage1_cpu.sbatch \
  "$RUNTIME" -m workflows.multi_anatomy.stage1_landmark_v18_replay "$ROOT" "$OUT" s0519

sbatch --partition=hpg-dev --cpus-per-task=1 --time=00:25:00 \
  --output="$OUT/replay-s1403-%j.log" hpg/jobs/multi_anatomy_stage1_cpu.sbatch \
  "$RUNTIME" -m workflows.multi_anatomy.stage1_landmark_v18_replay "$ROOT" "$OUT" s1403
```

After the actor audit completes, evaluate all cases. Both replay jobs and the
evaluator must finish before producing the report and viewer.

```bash
sbatch --partition=hpg-dev --cpus-per-task=1 --time=00:20:00 \
  --output="$OUT/evaluate-%j.log" hpg/jobs/multi_anatomy_stage1_cpu.sbatch \
  "$RUNTIME" -m workflows.multi_anatomy.stage1_landmark_v18_evaluate "$ROOT" "$OUT"

sbatch --output="$OUT/review-%j.log" hpg/jobs/stage1_model_b_v18_cpu.sbatch \
  "$RUNTIME" "$ROOT" "$OUT" review
```

The wrapper uses one CPU for each job and the existing SonoGym Python
environment. It sets BLAS and OpenMP threads to one. If a viewer service
occupies one CPU, the three independent jobs fit within the four-CPU
project allocation. For a parallel actor audit, use exactly two jobs with
`--shard 0 --shards 2` and `--shard 1 --shards 2` while respecting the same
allocation limit.

The final audit ran in 55345703. The two controlled replays ran in
55345702 and 55345704. The final reference scoring ran in 55345911.
Job receipts and tests are shipped in the review archive. Extract the ZIP
and open `viewer/index.html`. The default V18 selection denotes V0 fallback
on R2 because the frozen discrimination gate closed.
