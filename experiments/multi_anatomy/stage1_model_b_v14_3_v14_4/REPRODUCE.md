# Reproduce V14.3 and V14.4

Use the report revision in the experiment worktree. Archived V13.9, V14.1, and V14.2 receipts supply the held actor maps and the split-local numerical priors.

```bash
project=/blue/lampotan/share/vinhnguyen1/cssalt-sonogym
root="$project/artifacts"
out="$root/stage1-model-b-v14-3-v14-4-20261208"
runtime="$project-runtime"
cd "$out/checkout"
exp=experiments/multi_anatomy/stage1_model_b_v14_3_v14_4
mod=experiments.multi_anatomy.stage1_model_b_v14_3_v14_4
run=hpg/jobs/multi_anatomy_stage1_cpu.sbatch
sbatch --account=anest-dept --qos=anest-dept-b --partition=hpg-default --cpus-per-task=4 \
  --mem=8G --time=00:14:00 --job-name=sg-v143 --output="$out/verify-%j.log" \
  "$exp/verify.sbatch" "$runtime" "$root" "$out"
```

After the V14.3 development selection and historical results are sealed, run the offline pilot. Each case uses a fixed five-lane holdout and at most 32 supplementary station attempts. The actor receives only released measurements and nominal plans. The archived Model A cache is reused across all arms.

```bash
SG143_ROOT="$root" SG143_OUT="$out" bash "$run" "$runtime" "$exp/diagnose.py"
sbatch --account=anest-dept --qos=anest-dept-b --partition=hpg-default --cpus-per-task=3 \
  --mem=9G --time=00:07:00 --job-name=sg-v144-replay --output="$out/replay-%j.log" \
  "$exp/replay.sbatch" "$runtime" "$root" "$out"
```

Summarize the offline gate and package the measured views after the jobs complete.

```bash
bash "$run" "$runtime" -m unittest discover -s tests -p 'test_stage1_landmark*.py'
bash "$run" "$runtime" -m "$mod.report" "$out"
bash "$run" "$runtime" -m "$mod.review" viewer "$root" "$out"
sbatch --account=anest-dept --qos=anest-dept-b --cpus-per-task=1 --mem=4G --time=00:07:00 \
  --output="$out/package-%j.log" "$run" "$runtime" -m "$mod.review" package "$root" "$out"
```

Read `replay_decision.json` before considering live acquisition. Actor and evaluator maps are stored separately, and the replay NPZ files contain actual measured coordinates and stable raw-return IDs.
