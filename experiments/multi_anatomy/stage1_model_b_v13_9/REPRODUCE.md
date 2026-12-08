# Reproduce V13.9 on HiPerGator

The authorized training uses the sealed V11.1 and V12 observations and runtime. The two GPU tasks together request two L4s and four CPU cores on `anest-dept`. The later evaluation uses four CPU cores.

```bash
project=/blue/lampotan/share/vinhnguyen1/cssalt-sonogym
root="$project/artifacts"
out="$root/stage1-model-b-v13-9-20261208"
runtime="$project-runtime"
cd "$out/checkout"
dir=experiments/multi_anatomy/stage1_model_b_v13_9
mod=experiments.multi_anatomy.stage1_model_b_v13_9
run=hpg/jobs/multi_anatomy_stage1_cpu.sbatch
bash "$run" "$runtime" -m workflows.multi_anatomy.stage1_landmark_v139_train audit "$root" "$out"
training=$(sbatch --parsable --array=0-1%2 --job-name=sg-v139-train --output="$out/train-%A-%a.log" \
  "$dir/train.sbatch" "$runtime" "$root" "$out")
sbatch --parsable --account=anest-dept --qos=anest-dept-b --partition=hpg-default \
  --cpus-per-task=4 --mem=10G --time=00:25:00 --dependency="afterok:$training" \
  --job-name=sg-v139-eval --output="$out/evaluate-%j.log" "$dir/evaluate.sbatch" "$runtime" "$root" "$out"
```

The CPU job caches actor predictions and evaluates D28 first. It writes `selection.json` before loading the historical evaluation references. Both representations and both graph policies use the original D28 outer and inner folds, the V13.5-A measured-only S2 model, per-split fitting priors and the V13.8 three-point cautious margin calibration. The L4 jobs use one pretrained initialization, one seed and a common instance weight determined before the first update.

Generate the report tables and loss curves once the historical evaluation is complete, and package after the measured viewer and both reports are available.

```bash
bash "$run" "$runtime" -m "$mod.report" "$root" "$out"
bash "$run" "$runtime" -m unittest discover -s tests -p 'test_stage1_landmark*.py' > "$out/regression.txt" 2>&1
sbatch --parsable --account=anest-dept --qos=anest-dept-b --cpus-per-task=1 --mem=6G --time=00:15:00 \
  --output="$out/package-%j.log" "$run" "$runtime" -m "$mod.package" "$out"
```

The evaluator viewer has a separate index from the actor viewer. Switch representations to compare the archived G0 maps and both new checkpoints before and after the frozen graph. Check the ZIP sidecar and the extracted `SHA256SUMS` file.
