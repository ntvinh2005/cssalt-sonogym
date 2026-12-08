# Reproduce V14.2

Check out the report revision and use the archived HiPerGator runtime and V13.9/V14.1 releases.

```bash
project=/blue/lampotan/share/vinhnguyen1/cssalt-sonogym
root="$project/artifacts"
out="$root/stage1-model-b-v14-2-20261208"
runtime="$project-runtime"
cd "$out/checkout"
exp=experiments/multi_anatomy/stage1_model_b_v14_2
mod=experiments.multi_anatomy.stage1_model_b_v14_2
run=hpg/jobs/multi_anatomy_stage1_cpu.sbatch
bash "$run" "$runtime" -m workflows.multi_anatomy.stage1_landmark_v142 audit "$root" "$out"
sbatch --account=anest-dept --qos=anest-dept-b --partition=hpg-default --cpus-per-task=4 \
  --mem=8G --time=00:18:00 --job-name=sg-v142-eval --output="$out/evaluate-%j.log" \
  "$exp/evaluate.sbatch" "$runtime" "$root" "$out"
```

Once the held and historical scoring completes, write the numerical tables and export the four measured review anatomies.

```bash
bash "$run" "$runtime" -m unittest discover -s tests -p 'test_stage1_landmark*.py'
bash "$run" "$runtime" -m "$mod.report" "$out"
bash "$run" "$runtime" -m "$mod.review" viewer "$root" "$out"
sbatch --account=anest-dept --qos=anest-dept-b --cpus-per-task=1 --mem=4G --time=00:06:00 \
  --output="$out/package-%j.log" "$run" "$runtime" -m "$mod.review" package "$root" "$out"
```
