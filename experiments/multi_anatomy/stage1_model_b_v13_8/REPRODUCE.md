# Reproduce V13.8 on HiPerGator

Evaluate the same authorized 44 anatomies using V12, V13.4-B, V13.5-A and V13.6-B receipts under the artifact root. The V13.6-B files supply already sealed comparison labels and metrics.

```bash
project=/blue/lampotan/share/vinhnguyen1/cssalt-sonogym
root="$project/artifacts"
out="$root/stage1-model-b-v13-8-20261208"
runtime="$project-runtime"
cd "$out/checkout"
dir=experiments/multi_anatomy/stage1_model_b_v13_8
mod=experiments.multi_anatomy.stage1_model_b_v13_8
run=hpg/jobs/multi_anatomy_stage1_cpu.sbatch
common=(--parsable --account=anest-dept --qos=anest-dept-b --mem=6G --time=00:12:00)
graph=$(sbatch "${common[@]}" --cpus-per-task=1 --array=0-3%4 --output="$out/graph-%A-%a.log" \
  "$dir/graph.sbatch" "$runtime" "$root" "$out")
transfer=$(sbatch "${common[@]}" --cpus-per-task=1 --array=0-3%4 --dependency="afterok:$graph" \
  --output="$out/transfer-%A-%a.log" "$dir/number.sbatch" "$runtime" "$root" "$out")
sbatch --parsable --account=anest-dept --qos=anest-dept-b --mem=8G --time=00:20:00 --cpus-per-task=4 \
  --dependency="afterok:$transfer" --output="$out/finish-%j.log" "$dir/finish.sbatch" "$runtime" "$root" "$out"
```

The finish job evaluates the measured D28 transfer for point-micro and anatomy-macro improvement over R2/G0, at most 1% correct-label damage, preservation of strict and high-coverage counts, no increase in severe or blank cases, and the existing engineering targets. A failed transfer triggers one measured-only S2 refit across the four frozen folds. A single archived JH S2 penalty is reused per fold. Its raw-score gap scale is fit inside each split. The three cautious policy margins are 0, 0.25 and 0.75 times that scale. The archived three anatomy-grouped inner splits select the policy. The historical refit uses all D28 and modal fold settings after locking the D28 result.

After the finish job, generate tables and insert them in the report before packaging.

```bash
bash "$run" "$runtime" -m "$mod.report" "$root" "$out"
bash "$run" "$runtime" -m unittest discover -s tests -p 'test_stage1_landmark*.py' > "$out/regression.txt" 2>&1
sbatch "${common[@]}" --cpus-per-task=1 --output="$out/package-%j.log" "$run" "$runtime" -m "$mod.package" "$out"
```

Open the separate indexes at `review/actor/index_actor.html` and `review/evaluator/index.html`. The published ZIP and every extracted member have SHA-256 receipts.
