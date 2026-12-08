# Reproduce V14.1

Check out the V14.1 branch at the report revision. Reuse the pinned HiPerGator runtime and V13.9 artifacts. Run the case evidence audit first, then submit the matched CPU evaluation.

```bash
project=/blue/lampotan/share/vinhnguyen1/cssalt-sonogym
root="$project/artifacts"
out="$root/stage1-model-b-v14-1-20261208"
runtime="$project-runtime"
cd "$out/checkout"
exp=experiments/multi_anatomy/stage1_model_b_v14_1
mod=experiments.multi_anatomy.stage1_model_b_v14_1
run=hpg/jobs/multi_anatomy_stage1_cpu.sbatch
V141_ROOT="$root" V141_OUT="$out" bash "$run" "$runtime" "$exp/audit.py"
sbatch --account=anest-dept --qos=anest-dept-b --partition=hpg-default --cpus-per-task=4 \
  --mem=8G --time=00:20:00 --job-name=sg-v141-eval --output="$out/evaluate-%j.log" \
  "$exp/evaluate.sbatch" "$runtime" "$root" "$out"
```

After the V14.1 ablation completes, run the caudal addendum from the sealed region inventory.

```bash
sbatch --account=anest-dept --qos=anest-dept-b --partition=hpg-default --cpus-per-task=4 \
  --mem=6G --time=00:08:00 --job-name=sg-v141-caudal --output="$out/caudal-%j.log" \
  "$exp/caudal.sbatch" "$runtime" "$root" "$out"
```

Once both historical evaluations and the addendum have finished, publish the measured diagnostic views and archive the results. The viewer's A0 map is also P0.

```bash
bash "$run" "$runtime" -m unittest discover -s tests -p 'test_stage1_landmark*.py'
bash "$run" "$runtime" -m "$mod.report" "$root" "$out"
bash "$run" "$runtime" -m "$mod.caudal" report "$root" "$out"
bash "$run" "$runtime" -m "$mod.review" viewer "$root" "$out"
sbatch --account=anest-dept --qos=anest-dept-b --cpus-per-task=1 --mem=4G --time=00:10:00 \
  --output="$out/package-%j.log" "$run" "$runtime" -m "$mod.review" package "$root" "$out"
```
