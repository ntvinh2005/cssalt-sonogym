# Reproduce V13

Run from the V13 checkout. The run uses existing V10.1, V11.1 and
targeted V12 releases. Use the `anest-dept` account with the CPU
QoS `anest-dept-b`. Use no more than two concurrent two-CPU jobs.

```bash
project=/blue/lampotan/share/vinhnguyen1/cssalt-sonogym
artifacts="$project/artifacts"
runtime="$project-runtime"
out="$artifacts/stage1-model-b-v13-20261207"
cpu=hpg/jobs/multi_anatomy_stage1_cpu.sbatch
args=(--account=anest-dept --qos=anest-dept-b --cpus-per-task=2 --mem=8G --time=00:24:00)
mkdir -p "$out"
sbatch "${args[@]}" "$cpu" "$runtime" -m workflows.multi_anatomy.stage1_landmark_v13_data fit "$artifacts" "$out"
sbatch "${args[@]}" "$cpu" "$runtime" -m workflows.multi_anatomy.stage1_landmark_v13_data baseline "$artifacts" "$out"
```

After the fitting and baseline jobs finish, run calibration. Preserve
its seal before scheduling the two independent measurement jobs.

```bash
sbatch "${args[@]}" "$cpu" "$runtime" -m workflows.multi_anatomy.stage1_landmark_v13_run select "$artifacts" "$out"
# Wait for the calibration receipt.
sbatch "${args[@]}" "$cpu" "$runtime" -m workflows.multi_anatomy.stage1_landmark_v13_run evaluate "$artifacts" "$out"
sbatch "${args[@]}" "$cpu" "$runtime" -m workflows.multi_anatomy.stage1_landmark_v13_run diagnose "$artifacts" "$out"
# After measured and Oracle results are present.
sbatch hpg/jobs/stage1_landmark_v13_review.sbatch "$project" "$out"
```

The scientific report is `docs/research/PHASE1_MODEL_B_V13_REPORT.md`.
The V12 table correction on this branch preserves its sealed
numerical artifacts and published aggregate counts.
